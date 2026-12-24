import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from rcua import trace
from rcua.capture import Frame, Rect, downscale
from rcua.config import Settings
from rcua.marks import (
    PALETTE,
    Element,
    MarkedFrame,
    RawNode,
    build_marks,
    draw_marks,
    elements_from_nodes,
    number_marks,
    refind,
    render_marked,
)
from rcua.prompt import build_user_text

FIX = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(FIX))
import make_frames  # noqa: E402

S = Settings(_env_file=None)
FULL = Rect(0, 0, 1280, 800)


def page_elements(dx=0, dy=0, origin=(0, 0)):
    ox, oy = origin
    els = [Element(0, role, label, Rect(x + ox, y + oy, w, h))
           for role, label, (x, y, w, h) in make_frames.layout(dx, dy)]
    return number_marks(els)


def marked(img=None, dx=0, frame_id=1):
    img = make_frames.page(dx) if img is None else img
    return MarkedFrame(Frame(frame_id, 0, img, FULL), page_elements(dx))


@pytest.fixture
def trace_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    trace.configure(p)
    yield p
    trace.close()


def read_events(path):
    trace.close()
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------- element list


def test_marks_drawn_on_fixture_and_list_has_role_and_label():
    mf = marked()
    img, tags = draw_marks(mf.frame.image, mf.elements, legible_px=512)
    assert len(tags) == len(mf.elements) == 16
    assert {t.mark for t in tags} == set(range(1, 17))
    # every element got a box: its outline pixels changed
    base = mf.frame.image
    for e in mf.elements:
        top_edge = (slice(e.rect.top, e.rect.top + 1), slice(e.rect.left, e.rect.right))
        assert np.any(img[top_edge] != base[top_edge]), e
    # element list carries role + label, in reading order
    items = mf.prompt_elements()
    assert items[0] == (1, "textbox", "Name")
    assert items[6] == (7, "button", "Button 3")
    assert all(role and label for _, role, label in items)
    text = build_user_text("click Button 3", items)
    assert '[7] button "Button 3"' in text


def test_render_marked_respects_frame_origin():
    origin = (300, 200)
    mf = MarkedFrame(Frame(1, 0, make_frames.page(), Rect(*origin, 1280, 800)),
                     page_elements(origin=origin))
    _, tags = draw_marks(mf.frame.image, mf.elements, origin)
    t7 = next(t for t in tags if t.mark == 7)
    e7 = mf.element(7)
    # tag sits inside the element in *image* coordinates, not screen coordinates
    cx, cy = t7.rect.left + t7.rect.width // 2, t7.rect.top + t7.rect.height // 2
    assert e7.rect.left - origin[0] <= cx < e7.rect.right - origin[0]
    assert e7.rect.top - origin[1] <= cy < e7.rect.bottom - origin[1]
    assert render_marked(mf).shape == (800, 1280, 3)


def test_elements_from_uia_nodes_filters_and_orders():
    doc = Rect(9, 109, 1584, 884)
    nodes = [
        RawNode(50020, "Account settings", (19, 135, 344, 180)),        # Text: not interactive
        RawNode(50000, "Continue", (19, 285, 105, 313)),
        RawNode(50004, "  Name\n ", (77, 207, 290, 235)),                # label cleaned
        RawNode(50005, "Pricing", (19, 262, 81, 285)),
        RawNode(50000, "Offscreen", (19, 900, 100, 930), offscreen=True),
        RawNode(50000, "Zero", (0, 0, 0, 0)),
        RawNode(50000, "Toolbar", (1235, 58, 1423, 101)),               # browser UI, above doc
        RawNode(50000, "Half visible", (1500, 980, 1700, 1040)),       # clipped to doc
        RawNode(50000, "Continue", (19, 285, 105, 313)),                # duplicate
        RawNode(50002, "Remember me", (90, 264, 107, 281)),
    ]
    els = elements_from_nodes(nodes, doc, S)
    assert [(e.mark, e.role, e.label) for e in els] == [
        (1, "textbox", "Name"),
        (2, "link", "Pricing"),
        (3, "checkbox", "Remember me"),
        (4, "button", "Continue"),
        (5, "button", "Half visible"),
    ]
    assert els[-1].rect == Rect(1500, 980, 93, 13)
    assert all(e.source == "uia" for e in els)


# --------------------------------------------------------------------------- build_marks


class FakeUIA:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    def elements(self, frame):
        if self.error:
            raise self.error
        return self.result


def test_build_marks_from_uia(trace_file):
    f = Frame(1, 0, make_frames.page(), FULL)
    mf = build_marks(f, FakeUIA(page_elements()), S)
    assert mf.source == "uia" and len(mf.elements) == 16
    ev = [e for e in read_events(trace_file) if e["event"] == "marks_built"]
    assert ev[0]["source"] == "uia" and ev[0]["n"] == 16 and ev[0]["frame_id"] == 1


@pytest.mark.parametrize("uia", [FakeUIA(error=LookupError("no document")), FakeUIA(result=[]), None])
def test_build_marks_empty_when_uia_gives_nothing(trace_file, uia):
    mf = build_marks(Frame(3, 0, make_frames.page(), FULL), uia, S)
    assert mf.elements == [] and mf.source == "none"
    ev = read_events(trace_file)
    assert not any(e["event"] == "marks_built" for e in ev)
    empty = next(e for e in ev if e["event"] == "marks_empty")
    assert empty["frame_id"] == 3
    if uia is not None and uia.error:
        assert "LookupError" in empty["uia_error"]


# --------------------------------------------------------------------------- re-find


def test_refind_after_element_moves_100px():
    old = marked().element(11)  # Button 7
    assert old.label == "Button 7"
    moved = page_elements(dx=100)
    new = refind(old, moved)
    assert new is not None and new.label == "Button 7"
    assert new.center == (old.center[0] + 100, old.center[1])


def test_refind_matches_role_and_label_not_mark_number():
    old = Element(5, "button", "Save", Rect(100, 100, 80, 30))
    current = [
        Element(5, "button", "Cancel", Rect(100, 100, 80, 30)),  # same mark, different element
        Element(9, "link", "Save", Rect(100, 100, 80, 30)),      # same label, different role
        Element(2, "button", "Save", Rect(400, 300, 80, 30)),
        Element(3, "button", "save ", Rect(120, 140, 80, 30)),   # nearest, case/space-insensitive
    ]
    assert refind(old, current).mark == 3
    assert refind(old, current[:2]) is None
    # spacing differences in labels still match
    assert refind(Element(1, "button", "Button 6", FULL), [Element(4, "button", "Button  6", FULL)])


# --------------------------------------------------------------------------- legibility at 512 px


def _luminance(bgr):
    c = np.asarray(bgr[::-1], np.float64) / 255  # -> RGB
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def test_palette_contrast_with_white_text():
    for color in PALETTE:
        ratio = (1.0 + 0.05) / (_luminance(color) + 0.05)
        assert ratio >= 4.5, (color, ratio)


def _tag_crop(small, rect, k):
    """Inside of a tag in the downscaled image (1 px in from its edges)."""
    x0, y0 = int(np.ceil(rect.left * k)) + 1, int(np.ceil(rect.top * k)) + 1
    x1, y1 = int(rect.right * k) - 1, int(rect.bottom * k) - 1
    return small[y0:y1, x0:x1]


def _digits(crop):
    """Tight binary mask of the white digits in a tag crop."""
    m = (crop.min(axis=2) > 160).astype(np.uint8) * 255
    ys, xs = np.nonzero(m)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _glyph(n, height):
    """Number ``n`` rendered sharply, natively at the small size (the reference)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = height / cv2.getTextSize("0", font, 1.0, 1)[0][1]
    out = []
    for thick in (1, 2):
        (tw, th), base = cv2.getTextSize(str(n), font, fs, thick)
        g = np.zeros((th + base + 4, tw + 4), np.uint8)
        cv2.putText(g, str(n), (2, th + 2), font, fs, 255, thick, cv2.LINE_AA)
        ys, xs = np.nonzero(g)
        out.append(g[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    return out


def test_mark_tags_legible_after_downscale_to_512():
    mf = marked()
    img, tags = draw_marks(mf.frame.image, mf.elements, legible_px=512)
    small = downscale(img, 512)
    k = small.shape[1] / img.shape[1]
    assert max(small.shape[:2]) == 512

    # tags are inside the image and never cover each other
    rects = [t.rect for t in tags]
    for i, a in enumerate(rects):
        assert 0 <= a.left and a.right <= img.shape[1] and 0 <= a.top and a.bottom <= img.shape[0]
        for b in rects[i + 1:]:
            assert not (a.left < b.right and b.left < a.right and a.top < b.bottom and b.top < a.bottom)

    # each tag lies inside its own element: centre within the element's rect,
    # top-left corner placement, never in a gap between elements
    by_mark = {e.mark: e for e in mf.elements}
    for t in tags:
        e = by_mark[t.mark]
        cx, cy = t.rect.left + t.rect.width / 2, t.rect.top + t.rect.height / 2
        assert e.rect.left <= cx < e.rect.right and e.rect.top <= cy < e.rect.bottom, t
        assert e.rect.left < t.rect.left < e.rect.left + e.rect.width // 2, t  # left side, inset
        for other in mf.elements:
            if other.mark != t.mark:
                o = other.rect
                assert not (o.left <= cx < o.right and o.top <= cy < o.bottom), (t, other.label)

    # tags stay in the left half of their box, so the right half of every
    # button label (where "Button 6" differs from "Button 7") is untouched
    base = mf.frame.image
    for t in tags:
        e = by_mark[t.mark]
        assert t.rect.right <= e.rect.left + e.rect.width // 2, t
        if e.role == "button":
            r = e.rect
            right = (slice(r.top + 4, r.bottom - 4), slice(r.left + r.width // 2, r.right - 4))
            text_px = base[right].min(axis=2) > 200
            assert text_px.any() and np.all(img[right] == base[right], axis=2)[text_px].all(), e.label

    # at 512 px: digits >= 9 px tall, and each tag is read as its own number by
    # matching against sharp natively-rendered references for every mark 1..N
    n = len(tags)
    refs = {m: _glyph(m, 10) for m in range(1, n + 1)}
    wrong = []
    for t in tags:
        d = _digits(_tag_crop(small, t.rect, k)).astype(np.float32)
        assert d.shape[0] >= 9, (t.mark, d.shape)
        scores = {}
        for m, gs in refs.items():
            scores[m] = max(
                float(cv2.matchTemplate(
                    d, cv2.resize(g.astype(np.float32), (d.shape[1], d.shape[0]),
                                  interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)[0][0])
                for g in gs
            )
        best = max(scores, key=scores.get)
        if best != t.mark:
            wrong.append((t.mark, best))
    assert not wrong


def test_tag_for_element_smaller_than_tag_is_centred_on_it():
    tiny = [Element(1, "checkbox", "Remember me", Rect(300, 300, 16, 16)),
            Element(2, "button", "OK", Rect(400, 300, 200, 50))]
    _, tags = draw_marks(make_frames.page(), tiny, legible_px=512)
    t = tags[0]
    cx, cy = t.rect.left + t.rect.width / 2, t.rect.top + t.rect.height / 2
    assert 300 <= cx < 316 and 300 <= cy < 316
    assert tags[1].rect.left > 400 and tags[1].rect.top > 300  # inset in the big box
