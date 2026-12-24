"""Validate, staleness-check, resolve marks and fire input into the Chrome window.

For each command:

1. ``valid()``   schema/action check, known mark, bounded arguments, and the
                 target point must lie inside the target window.
2. age           commands older than ``max_cmd_age_ms`` are dropped.
3. resolve       the mark is looked up in the frame the model saw, then
                 re-found by role + label in the *current* frame.
4. staleness     a ``crop_size_px`` crop around the target in the current
                 frame is compared with the same crop in the frame the model
                 saw; above ``crop_diff_threshold`` the click is dropped.
5. clip          the point must be inside the window and the window must be
                 the one under the point (not covered); keys/typing need the
                 window in the foreground.
6. fire          through an ``InputBackend``: clicks and scrolls as one atomic
                 SendInput call (move + button/wheel), keys via pynput.

Coordinates are physical screen pixels: the process is per-monitor DPI
aware, so UI Automation rects, mss pixels and cursor positions agree at any
display scaling.
"""

from __future__ import annotations

import re

import ctypes
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable, Protocol

import cv2
import numpy as np

from rcua import trace
from rcua.capture import Rect, set_dpi_aware, window_rect
from rcua.config import Settings, get_settings
from rcua.marks import Element, MarkedFrame, refind
from rcua.parser import Command
from rcua.prompt import validate_command

# --------------------------------------------------------------------------- keys

MODIFIERS = ("ctrl", "shift", "alt", "win")
_ALIASES = {
    "control": "ctrl", "cmd": "win", "meta": "win", "super": "win", "option": "alt",
    "return": "enter", "escape": "esc", "del": "delete", "pgup": "page_up",
    "pageup": "page_up", "pgdn": "page_down", "pagedown": "page_down",
    "arrowup": "up", "arrowdown": "down", "arrowleft": "left", "arrowright": "right",
    "spacebar": "space", "bksp": "backspace", "ins": "insert",
}
NAMED_KEYS = {
    "enter", "tab", "esc", "backspace", "delete", "space", "up", "down", "left", "right",
    "home", "end", "page_up", "page_down", "insert", *(f"f{i}" for i in range(1, 13)),
}


def parse_combo(combo: str) -> list[str] | None:
    """'Ctrl+Shift+T' -> ['ctrl', 'shift', 't']; None if any key is unknown.

    At most one non-modifier key, and it comes last.
    """
    parts = [p.strip().lower() for p in combo.replace(" ", "").split("+")]
    if not parts or any(not p for p in parts):
        return None
    keys = [_ALIASES.get(p, p) for p in parts]
    *mods, main = keys
    if any(m not in MODIFIERS for m in mods) or len(set(mods)) != len(mods):
        return None
    if main in MODIFIERS or main in NAMED_KEYS or (len(main) == 1 and main.isprintable()):
        return keys
    return None


# --------------------------------------------------------------------------- input backends


class InputBackend(Protocol):
    def click(self, x: int, y: int, count: int = 1) -> None: ...
    def type_text(self, text: str) -> None: ...
    def key(self, keys: list[str]) -> None: ...
    def scroll(self, x: int, y: int, dx_notches: int, dy_notches: int) -> None: ...


# Win32 SendInput structures (sizes match the 64-bit ABI: INPUT is 40 bytes).
_ULONG_PTR = ctypes.c_size_t


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", _ULONG_PTR)]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", _ULONG_PTR)]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
WHEEL_DELTA = 120
_MOVE_ABS = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK


def _send_input(n: int, arr, size: int) -> int:
    """user32.SendInput; a module-level hook so tests can record calls."""
    return ctypes.windll.user32.SendInput(n, arr, size)


def _virtual_screen() -> Rect:
    gsm = ctypes.windll.user32.GetSystemMetrics  # physical px once DPI aware
    return Rect(gsm(76), gsm(77), gsm(78), gsm(79))  # SM_[XY]VIRTUALSCREEN, SM_C[XY]VIRTUALSCREEN


def _absolute(x: int, y: int, screen: Rect) -> tuple[int, int]:
    """Screen px -> 0..65535 normalised over the virtual desktop.

    Windows maps an absolute value ``a`` back to pixel floor(a * size / 65536),
    so aim at the pixel's centre: that round-trips exactly for every pixel.
    """
    nx = ((x - screen.left) * 65536 + 32768) // max(1, screen.width)
    ny = ((y - screen.top) * 65536 + 32768) // max(1, screen.height)
    return min(max(nx, 0), 65535), min(max(ny, 0), 65535)


def _mouse(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> INPUT:
    inp = INPUT(type=INPUT_MOUSE)
    inp.u.mi = _MOUSEINPUT(dx, dy, ctypes.c_uint32(data).value, flags, 0, 0)
    return inp


def _send(events: list[INPUT]) -> None:
    """All events in ONE SendInput call: Windows inserts them into the input
    stream back to back, so nothing (e.g. a physical mouse move) can land
    between the move and the button events."""
    arr = (INPUT * len(events))(*events)
    sent = _send_input(len(events), arr, ctypes.sizeof(INPUT))
    if sent != len(events):
        raise OSError(f"SendInput inserted {sent}/{len(events)} events "
                      f"(error {ctypes.get_last_error() if sent == 0 else 0})")


def click_events(x: int, y: int, count: int, screen: Rect) -> list[INPUT]:
    """Absolute move to (x, y), then ``count`` x (left down, left up)."""
    ax, ay = _absolute(x, y, screen)
    events = [_mouse(_MOVE_ABS, ax, ay)]
    for _ in range(count):
        events += [_mouse(MOUSEEVENTF_LEFTDOWN), _mouse(MOUSEEVENTF_LEFTUP)]
    return events


def scroll_events(x: int, y: int, dx_notches: int, dy_notches: int, screen: Rect) -> list[INPUT]:
    """Absolute move to (x, y), then wheel. Schema: positive dy scrolls down,
    so the vertical wheel turns towards the user (negative delta)."""
    ax, ay = _absolute(x, y, screen)
    events = [_mouse(_MOVE_ABS, ax, ay)]
    if dy_notches:
        events.append(_mouse(MOUSEEVENTF_WHEEL, data=-dy_notches * WHEEL_DELTA))
    if dx_notches:
        events.append(_mouse(MOUSEEVENTF_HWHEEL, data=dx_notches * WHEEL_DELTA))
    return events


class Win32Backend:
    """Mouse via one atomic SendInput call per action; keyboard via pynput.

    Needs per-monitor DPI awareness (set here) so coordinates are physical px.
    """

    def __init__(self) -> None:
        set_dpi_aware()
        from pynput import keyboard

        self._kb_mod = keyboard
        self.kb = keyboard.Controller()

    def _key(self, name: str):
        K = self._kb_mod.Key
        special = {"ctrl": K.ctrl, "shift": K.shift, "alt": K.alt, "win": K.cmd, "esc": K.esc}
        if name in special:
            return special[name]
        if len(name) == 1:
            return name
        return getattr(K, name)

    def click(self, x: int, y: int, count: int = 1) -> None:
        _send(click_events(x, y, count, _virtual_screen()))

    def scroll(self, x: int, y: int, dx_notches: int, dy_notches: int) -> None:
        _send(scroll_events(x, y, dx_notches, dy_notches, _virtual_screen()))

    def type_text(self, text: str) -> None:
        self.kb.type(text)

    def key(self, keys: list[str]) -> None:
        objs = [self._key(k) for k in keys]
        for o in objs:
            self.kb.press(o)
        for o in reversed(objs):
            self.kb.release(o)



# --------------------------------------------------------------------------- window guard


class WindowGuard:
    """Keeps input inside one top-level window."""

    _GA_ROOT = 2

    def __init__(self, hwnd: int) -> None:
        self.hwnd = hwnd
        set_dpi_aware()

    def rect(self) -> Rect:
        return window_rect(self.hwnd)

    def owns_point(self, x: int, y: int) -> bool:
        """True if the window under (x, y) belongs to our window (not covered)."""
        user32 = ctypes.windll.user32
        user32.WindowFromPoint.restype = wintypes.HWND
        user32.WindowFromPoint.argtypes = [wintypes.POINT]
        user32.GetAncestor.restype = wintypes.HWND
        under = user32.WindowFromPoint(wintypes.POINT(x, y))
        if not under:
            return False
        return int(user32.GetAncestor(under, self._GA_ROOT) or 0) == self.hwnd

    def is_foreground(self) -> bool:
        return ctypes.windll.user32.GetForegroundWindow() == self.hwnd

    def ensure_foreground(self) -> bool:
        """Bring the window to the front.

        A background process may not take the foreground (Windows' foreground
        lock), so plain SetForegroundWindow usually fails when the user is in
        another app. Attaching to the current foreground thread's input
        queue for the duration of the call lifts that restriction.
        """
        user32, k32 = ctypes.windll.user32, ctypes.windll.kernel32
        if self.is_foreground():
            return True
        if user32.IsIconic(self.hwnd):
            user32.ShowWindow(self.hwnd, 9)  # SW_RESTORE
        if user32.SetForegroundWindow(self.hwnd) and self.is_foreground():
            return True
        fg = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        me = k32.GetCurrentThreadId()
        attached = bool(fg_tid and fg_tid != me and user32.AttachThreadInput(me, fg_tid, True))
        try:
            user32.BringWindowToTop(self.hwnd)
            user32.SetForegroundWindow(self.hwnd)
            user32.SetFocus(self.hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(me, fg_tid, False)
        for _ in range(20):  # the switch lands asynchronously
            if self.is_foreground():
                trace.event("window_foreground", hwnd=self.hwnd, attached=attached)
                return True
            time.sleep(0.01)
        trace.event("window_not_foreground", hwnd=self.hwnd, foreground=int(fg or 0))
        return False


# --------------------------------------------------------------------------- staleness


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)


def crop_at(img: np.ndarray, x: int, y: int, size: int) -> np.ndarray:
    """``size`` x ``size`` crop centred on image point (x, y), shifted to stay inside."""
    h, w = img.shape[:2]
    cw, ch = min(size, w), min(size, h)
    x0 = min(max(x - cw // 2, 0), w - cw)
    y0 = min(max(y - ch // 2, 0), h - ch)
    return img[y0:y0 + ch, x0:x0 + cw]


def crop_diff(
    seen: MarkedFrame, seen_el: Element, current: MarkedFrame, cur_el: Element, size: int
) -> float:
    """Mean abs gray diff (0..1) between the target crop as seen and as it is now."""
    sx, sy = seen_el.center
    cx, cy = cur_el.center
    a = crop_at(_gray(seen.frame.image), sx - seen.frame.rect.left, sy - seen.frame.rect.top, size)
    b = crop_at(_gray(current.frame.image), cx - current.frame.rect.left, cy - current.frame.rect.top, size)
    if a.shape != b.shape:
        return 1.0
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))) / 255.0


# --------------------------------------------------------------------------- counterfactual


# --------------------------------------------------------------------------- action policy

# Actions that only look: they may run on a partial transcript.
READ_ONLY_ACTIONS = frozenset({"scroll", "wait"})
# Labels whose click commits something that cannot simply be undone (PRD:
# submit, send, delete, purchase, closing a tab). Matched as whole words.
IRREVERSIBLE_WORDS = frozenset({
    "submit", "send", "delete", "remove", "purchase", "buy", "pay", "checkout", "order",
    "confirm", "close", "discard", "erase", "transfer", "publish", "post", "unsubscribe",
    "sign out", "log out", "logout",
})
IRREVERSIBLE_COMBOS = frozenset({"enter", "ctrl+w", "ctrl+f4", "alt+f4", "ctrl+shift+w", "delete"})


def is_irreversible(cmd: Command, seen: MarkedFrame | None) -> bool:
    """Would ``cmd`` commit something (submit, send, delete, buy, close a tab)?

    Unknown is treated as irreversible: a click on a mark that is not in
    ``seen`` counts, since nothing says what it would hit."""
    if cmd.action in _MARK_ACTIONS:
        el = seen.element(cmd.args.get("mark")) if seen is not None else None
        if el is None:
            return True
        label = " ".join(re.findall(r"[a-z]+", el.label.lower()))
        return any(re.search(rf"\b{w}\b", label) for w in IRREVERSIBLE_WORDS)
    if cmd.action == "key":
        keys = parse_combo(cmd.args.get("combo", ""))
        if keys is None:
            return True
        norm = "+".join(str(cmd.args["combo"]).lower().replace(" ", "").split("+"))
        return norm in IRREVERSIBLE_COMBOS or norm.endswith("+enter")
    if cmd.action == "type":
        return "\n" in str(cmd.args.get("text", ""))
    return False


def raw_coordinate_target(seen_el: Element, current: MarkedFrame) -> str | None:
    """Label of the element that now sits at the mark's *original* centre.

    The counterfactual for a naive agent that clicks raw model-frame
    coordinates: on the moving-target task this is the decoy. "role:label",
    or None when nothing interactive is there any more.
    """
    x, y = seen_el.center
    for e in current.elements:
        r = e.rect
        if r.left <= x < r.right and r.top <= y < r.bottom:
            return f"{e.role}:{e.label}"
    return None


# --------------------------------------------------------------------------- executor


@dataclass
class ExecResult:
    status: str  # fired | dropped | done | waited
    action: str
    reason: str | None = None
    point: tuple[int, int] | None = None
    element: Element | None = None
    diff: float | None = None
    raw_target: str | None = None  # what the mark's original coordinates hit now

    @property
    def stale(self) -> bool:
        """Dropped because the screen moved on: the caller should re-plan."""
        return self.status == "dropped" and bool(self.reason) and self.reason.startswith("stale")


_MARK_ACTIONS = ("click", "double_click")


class Executor:
    def __init__(
        self,
        guard: WindowGuard,
        backend: InputBackend | None = None,
        settings: Settings | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.s = settings or get_settings()
        self.guard = guard
        self.backend = backend if backend is not None else Win32Backend()
        self.sleep = sleep

    # ------------------------------------------------------------------ checks

    def point_in_window(self, x: int, y: int, rect: Rect | None = None) -> bool:
        r = rect or self.guard.rect()
        return r.left <= x < r.right and r.top <= y < r.bottom

    def valid(self, cmd: Command, seen: MarkedFrame) -> str | None:
        """None if ``cmd`` may run against ``seen``, else the reason it may not."""
        reason = validate_command({"action": cmd.action, **cmd.args})
        if reason:
            return reason
        a = cmd.args
        if cmd.action in _MARK_ACTIONS:
            el = seen.element(a["mark"])
            if el is None:
                return f"unknown mark {a['mark']}"
            if not self.point_in_window(*el.center):
                return f"mark {a['mark']} at {el.center} is outside the target window"
        elif cmd.action == "key":
            if parse_combo(a["combo"]) is None:
                return f"unknown key combo {a['combo']!r}"
        elif cmd.action == "type":
            if not a["text"]:
                return "type: empty text"
            if len(a["text"]) > self.s.exec_type_max_chars:
                return "type: text too long"
        elif cmd.action == "scroll":
            if max(abs(a["dx"]), abs(a["dy"])) > self.s.exec_scroll_max_px:
                return "scroll: too far"
        elif cmd.action == "wait":
            if not 0 <= a["ms"] <= self.s.exec_wait_max_ms:
                return "wait: ms out of range"
        return None

    def resolve(self, mark: int, seen: MarkedFrame, current: MarkedFrame) -> tuple[Element, Element] | None:
        """(element as seen, same element in the current frame) or None."""
        old = seen.element(mark)
        if old is None:
            return None
        new = refind(old, current.elements)
        return (old, new) if new is not None else None

    # ------------------------------------------------------------------ run

    def _drop(self, cmd: Command, reason: str, **kw) -> ExecResult:
        trace.event("exec_drop", action=cmd.action, index=cmd.index, reason=reason,
                    **{k: v for k, v in kw.items() if k in ("diff", "mark", "raw_coordinate_target")})
        return ExecResult("dropped", cmd.action, reason, diff=kw.get("diff"))

    def execute(self, cmd: Command, seen: MarkedFrame, current: MarkedFrame,
                now_ns: int | None = None) -> ExecResult:
        reason = self.valid(cmd, seen)
        if reason:
            return self._drop(cmd, f"invalid: {reason}")
        age_ms = ((now_ns or trace.now_ns()) - cmd.t_ns) / 1e6
        if age_ms > self.s.max_cmd_age_ms:
            return self._drop(cmd, f"too_old: {age_ms:.0f} ms")

        a = cmd.args
        if cmd.action == "done":
            trace.event("exec_done", index=cmd.index)
            return ExecResult("done", "done")
        if cmd.action == "wait":
            self.sleep(a["ms"] / 1000)
            return ExecResult("waited", "wait")

        win = self.guard.rect()
        point: tuple[int, int]
        el = diff = None
        raw = None
        if cmd.action in _MARK_ACTIONS:
            pair = self.resolve(a["mark"], seen, current)
            if pair is None:
                return self._drop(cmd, "stale: element not found", mark=a["mark"])
            old, el = pair
            raw = raw_coordinate_target(old, current)
            diff = crop_diff(seen, old, current, el, self.s.crop_size_px)
            if diff > self.s.crop_diff_threshold:
                return self._drop(cmd, f"stale: crop changed ({diff:.3f})", diff=round(diff, 4),
                                  raw_coordinate_target=raw,
                                  mark=a["mark"])
            point = el.center
        else:
            point = (win.left + win.width // 2, win.top + win.height // 2)

        if not self.point_in_window(*point, win):
            return self._drop(cmd, f"outside_window: {point}")
        if cmd.action in ("type", "key"):
            if not self.guard.ensure_foreground():
                return self._drop(cmd, "not_foreground")
        elif not self.guard.owns_point(*point):
            return self._drop(cmd, f"occluded: {point}")

        t0 = trace.now_ns()
        if cmd.action in _MARK_ACTIONS:
            self.backend.click(*point, count=2 if cmd.action == "double_click" else 1)
        elif cmd.action == "type":
            self.backend.type_text(a["text"])
        elif cmd.action == "key":
            self.backend.key(parse_combo(a["combo"]) or [])
        elif cmd.action == "scroll":
            n = self.s.scroll_px_per_notch
            to_notches = lambda px: 0 if px == 0 else (1 if px > 0 else -1) * max(1, round(abs(px) / n))
            self.backend.scroll(*point, to_notches(a["dx"]), to_notches(a["dy"]))
        t1 = trace.now_ns()
        trace.event(
            "exec_fire", action=cmd.action, index=cmd.index, x=point[0], y=point[1],
            mark=a.get("mark"), label=el.label if el else None, diff=diff,
            raw_coordinate_target=raw,
            seen_frame=seen.frame.frame_id, current_frame=current.frame.frame_id,
            age_ms=round(age_ms, 2), input_ms=round((t1 - t0) / 1e6, 2),
        )
        return ExecResult("fired", cmd.action, point=point, element=el, diff=diff, raw_target=raw)
