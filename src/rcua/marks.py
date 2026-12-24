"""Element detection, set-of-marks overlay and re-find by role + label.

- ``UIAMarker``     reads interactive page elements of the Chrome window from
                    Windows UI Automation (Chrome runs with
                    ``--force-renderer-accessibility``). One cached ``FindAll``
                    on the page document: ~10 ms, versus seconds for a
                    node-by-node tree walk.
- ``build_marks()`` UIA element list for a frame; traces ``marks_empty`` when
                    UIA yields nothing (there is no fallback detector).
- ``draw_marks()``  numbered boxes, tags sized so they stay readable after the
                    frame is downscaled to ``marks_legible_px`` (default 512).
- ``refind()``      locate an element in a newer element list by role + label,
                    nearest to its old position; never by mark number alone.

All rectangles are physical screen pixels (the process is per-monitor DPI
aware), the same space as ``Frame.rect`` and as click coordinates.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, replace
from typing import Iterable, Sequence

import cv2
import numpy as np

from rcua import trace
from rcua.capture import Frame, Rect, clip_rect, set_dpi_aware
from rcua.config import Settings, get_settings

# --------------------------------------------------------------------------- types


@dataclass(frozen=True)
class Element:
    mark: int
    role: str
    label: str
    rect: Rect  # screen px
    source: str = "uia"

    @property
    def center(self) -> tuple[int, int]:
        return self.rect.left + self.rect.width // 2, self.rect.top + self.rect.height // 2

    def prompt_item(self) -> tuple[int, str, str]:
        return self.mark, self.role, self.label


@dataclass
class MarkedFrame:
    """A captured frame plus the element list the model is shown with it."""

    frame: Frame
    elements: list[Element]
    source: str = "uia"

    def element(self, mark: int) -> Element | None:
        for e in self.elements:
            if e.mark == mark:
                return e
        return None

    def prompt_elements(self) -> list[tuple[int, str, str]]:
        return [e.prompt_item() for e in self.elements]


@dataclass(frozen=True)
class RawNode:
    """One UI Automation element, as read from the cache (pure data)."""

    control_type: int
    name: str
    rect: tuple[int, int, int, int]  # left, top, right, bottom (screen px)
    offscreen: bool = False


# UIA ControlType ids -> role names shown to the model.
ROLES: dict[int, str] = {
    50000: "button",
    50002: "checkbox",
    50003: "combobox",
    50004: "textbox",
    50005: "link",
    50007: "option",      # ListItem
    50011: "menuitem",
    50013: "radio",
    50015: "slider",
    50016: "spinbutton",
    50019: "tab",
    50024: "treeitem",
    50031: "button",      # SplitButton
}
_DOCUMENT = 50030

_WS = re.compile(r"\s+")


def clean_label(text: str, max_len: int = 80) -> str:
    return _WS.sub(" ", text or "").strip()[:max_len]


def _label_key(text: str) -> str:
    """Match key for labels: case and whitespace ignored (tolerates spacing differences)."""
    return _WS.sub("", text).casefold()


# --------------------------------------------------------------------------- numbering


def number_marks(elements: Iterable[Element], row_px: int = 8) -> list[Element]:
    """Renumber 1..N in reading order (rows top to bottom, then left to right)."""
    ordered = sorted(elements, key=lambda e: (e.rect.top // row_px, e.rect.left, e.rect.top))
    return [replace(e, mark=i) for i, e in enumerate(ordered, 1)]


def elements_from_nodes(
    nodes: Iterable[RawNode], clip: Rect, settings: Settings | None = None
) -> list[Element]:
    """Interactive, on-screen nodes inside ``clip`` -> numbered elements."""
    s = settings or get_settings()
    seen: set[tuple] = set()
    out: list[Element] = []
    for n in nodes:
        role = ROLES.get(n.control_type)
        if role is None or n.offscreen:
            continue
        l, t, r, b = n.rect
        rect = clip_rect(Rect(l, t, r - l, b - t), clip) if r > l and b > t else None
        if rect is None or min(rect.width, rect.height) < s.marks_min_size_px:
            continue
        label = clean_label(n.name)
        key = (role, label, rect)
        if key in seen:
            continue
        seen.add(key)
        out.append(Element(0, role, label, rect, "uia"))
    return number_marks(out)[: s.marks_max_elements]


# --------------------------------------------------------------------------- UI Automation


class UIAMarker:
    """Reads the page elements of one Chrome window through UI Automation.

    The page document element is looked up once per thread and reused; it is
    looked up again if a read fails (navigation, tab switch).
    """

    def __init__(self, hwnd: int, settings: Settings | None = None) -> None:
        self.hwnd = hwnd
        self.s = settings or get_settings()
        self._local = threading.local()
        set_dpi_aware()

    def _client(self):
        loc = self._local
        if getattr(loc, "ia", None) is None:
            import comtypes
            import uiautomation  # noqa: F401  (registers the COM wrappers)
            import uiautomation.uiautomation as uia_mod

            try:
                comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            except OSError:
                pass  # already initialised in this thread
            loc.ia = uia_mod._AutomationClient.instance().IUIAutomation
            loc.doc = None
            loc.cache = None
        return loc

    def _document(self, loc):
        from uiautomation import PropertyId

        if loc.doc is None:
            win = loc.ia.ElementFromHandle(self.hwnd)
            cond = loc.ia.CreatePropertyCondition(PropertyId.ControlTypeProperty, _DOCUMENT)
            doc = win.FindFirst(4, cond)  # TreeScope_Descendants; Chrome: the page document
            if not doc:
                raise LookupError("no page document in UI Automation (accessibility off?)")
            cr = loc.ia.CreateCacheRequest()
            for pid in (
                PropertyId.ControlTypeProperty,
                PropertyId.NameProperty,
                PropertyId.BoundingRectangleProperty,
                PropertyId.IsOffscreenProperty,
            ):
                cr.AddProperty(pid)
            loc.doc, loc.cache = doc, cr
        return loc.doc

    def read(self) -> tuple[Rect, list[RawNode]]:
        """(document rect, raw nodes) from one cached FindAll."""
        loc = self._client()
        for attempt in (0, 1):
            try:
                doc = self._document(loc)
                r = doc.CurrentBoundingRectangle
                doc_rect = Rect(r.left, r.top, r.right - r.left, r.bottom - r.top)
                arr = doc.FindAllBuildCache(4, loc.ia.CreateTrueCondition(), loc.cache)
                nodes = []
                for i in range(arr.Length):
                    e = arr.GetElement(i)
                    br = e.CachedBoundingRectangle
                    nodes.append(RawNode(
                        int(e.CachedControlType), e.CachedName or "",
                        (br.left, br.top, br.right, br.bottom), bool(e.CachedIsOffscreen),
                    ))
                return doc_rect, nodes
            except Exception:
                loc.doc = None  # stale document handle; look it up again once
                if attempt:
                    raise
        raise AssertionError("unreachable")

    def elements(self, frame: Frame) -> list[Element]:
        doc_rect, nodes = self.read()
        clip = clip_rect(doc_rect, frame.rect)
        if clip is None:
            return []
        return elements_from_nodes(nodes, clip, self.s)


# --------------------------------------------------------------------------- build


def build_marks(
    frame: Frame,
    uia: UIAMarker | None = None,
    settings: Settings | None = None,
) -> MarkedFrame:
    """Element list for ``frame`` from UI Automation.

    No fallback: if UIA yields no elements (or fails) a ``marks_empty`` event
    is traced and the list is empty.
    """
    s = settings or get_settings()
    t0 = trace.now_ns()
    elements: list[Element] = []
    uia_error = None
    if uia is not None:
        try:
            elements = uia.elements(frame)
        except Exception as e:  # COM errors, window gone, accessibility off
            uia_error = f"{type(e).__name__}: {e}"
    ms = round((trace.now_ns() - t0) / 1e6, 2)
    if elements:
        trace.event("marks_built", frame_id=frame.frame_id, source="uia", n=len(elements), ms=ms)
    else:
        trace.event("marks_empty", frame_id=frame.frame_id, ms=ms, uia_error=uia_error)
    return MarkedFrame(frame, elements[: s.marks_max_elements], "uia" if elements else "none")


# --------------------------------------------------------------------------- re-find


def refind(old: Element, current: Sequence[Element]) -> Element | None:
    """The element in ``current`` with the same role + label, nearest to ``old``.

    Returns None when no element matches; the caller treats that as stale.
    """
    key = _label_key(old.label)
    cands = [e for e in current if e.role == old.role and _label_key(e.label) == key]
    if not cands:
        return None
    ox, oy = old.center
    return min(cands, key=lambda e: (e.center[0] - ox) ** 2 + (e.center[1] - oy) ** 2)


# --------------------------------------------------------------------------- overlay

# Dark, saturated tag colours (BGR); white text on each has contrast >= 4.5:1.
PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 0, 200),      # red
    (160, 60, 0),     # blue
    (130, 0, 130),    # purple
    (0, 100, 0),      # green
    (0, 70, 160),     # brown/orange
    (90, 90, 0),      # teal
)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
TAG_TEXT_PX = 10  # digit height at marks_legible_px


@dataclass(frozen=True)
class Tag:
    mark: int
    rect: Rect  # image px
    color: tuple[int, int, int]


def _overlaps(a: Rect, b: Rect) -> bool:
    return a.left < b.right and b.left < a.right and a.top < b.bottom and b.top < a.bottom


def _overlap_area(a: Rect, b: Rect) -> int:
    w = min(a.right, b.right) - max(a.left, b.left)
    h = min(a.bottom, b.bottom) - max(a.top, b.top)
    return w * h if w > 0 and h > 0 else 0


def draw_marks(
    image: np.ndarray,
    elements: Sequence[Element],
    origin: tuple[int, int] = (0, 0),
    legible_px: int | None = None,
) -> tuple[np.ndarray, list[Tag]]:
    """Copy of ``image`` (BGR) with a box and a numbered tag per element.

    ``origin`` is the screen position of the image's top-left pixel
    (``frame.rect.left, frame.rect.top``). Tags are scaled by
    long_side / ``legible_px`` so the digits are ~11 px tall once the image
    is downscaled to ``legible_px``. Each tag goes in the corner spot around
    its box that hides the least page content (edge pixels), never on top
    of another tag, preferring not to cover neighbouring elements.
    """
    legible_px = legible_px or get_settings().marks_legible_px
    img = image[:, :, :3].copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    k = max(1.0, max(h, w) / legible_px)
    font_scale = TAG_TEXT_PX * k / cv2.getTextSize("0", _FONT, 1.0, 1)[0][1]
    thick = max(1, round(1.4 * k))
    box_thick = max(1, round(1.0 * k))
    pad = max(1, round(1.5 * k))
    # "ink" map of the page: tags go where they hide the least content
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 50, 150)
    ink = cv2.integral((edges > 0).astype(np.uint8))
    ox, oy = origin
    boxes = [Rect(e.rect.left - ox, e.rect.top - oy, e.rect.width, e.rect.height) for e in elements]
    for i, b in enumerate(boxes):
        cv2.rectangle(img, (b.left, b.top), (b.right - 1, b.bottom - 1), PALETTE[i % len(PALETTE)], box_thick)

    def ink_under(r: Rect) -> int:
        return int(ink[r.bottom, r.right] - ink[r.top, r.right] - ink[r.bottom, r.left] + ink[r.top, r.left])

    tags: list[Tag] = []
    for i, (e, b) in enumerate(zip(elements, boxes)):
        color = PALETTE[i % len(PALETTE)]
        text = str(e.mark)
        (tw, th), base = cv2.getTextSize(text, _FONT, font_scale, thick)
        tag_w, tag_h = tw + 2 * pad, th + base + 2 * pad
        # candidates in order of preference: hugging the box's corners
        spots = [
            (b.left, b.top - tag_h), (b.left - tag_w, b.top), (b.left, b.top),
            (b.right - tag_w, b.top), (b.right, b.top), (b.right - tag_w, b.top - tag_h),
            (b.left, b.bottom), (b.left - tag_w, b.bottom - tag_h),
        ]
        best, best_cost = None, None
        for rank, (tx, ty) in enumerate(spots):
            tx = min(max(tx, 0), w - tag_w)
            ty = min(max(ty, 0), h - tag_h)
            r = Rect(tx, ty, tag_w, tag_h)
            cost = ink_under(r) + rank  # ties go to the earlier spot
            if any(_overlaps(r, t.rect) for t in tags):
                cost += 1_000_000
            # element interiors hold labels even when they have few edges
            # (light text on a light button): prefer the gaps between elements
            cost += sum(_overlap_area(r, ob) for ob in boxes) // 8
            if best_cost is None or cost < best_cost:
                best, best_cost = r, cost
        chosen = best
        cv2.rectangle(img, (chosen.left, chosen.top), (chosen.right - 1, chosen.bottom - 1), color, -1)
        cv2.putText(img, text, (chosen.left + pad, chosen.top + pad + th), _FONT, font_scale,
                    (255, 255, 255), thick, cv2.LINE_AA)
        tags.append(Tag(e.mark, chosen, color))
    return img, tags


def render_marked(mf: MarkedFrame, legible_px: int | None = None) -> np.ndarray:
    """The frame with its marks drawn: what the model is sent."""
    img, _ = draw_marks(mf.frame.image, mf.elements, (mf.frame.rect.left, mf.frame.rect.top), legible_px)
    return img
