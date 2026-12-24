import json
import sys
import time
from pathlib import Path

import cv2
import pytest

from rcua import trace
from rcua.capture import Frame, Rect
from rcua.config import Settings
from rcua.executor import Executor, crop_diff, parse_combo
from rcua.marks import Element, MarkedFrame, number_marks
from rcua.parser import Command

FIX = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(FIX))
import make_frames  # noqa: E402

S = Settings(_env_file=None)


# --------------------------------------------------------------------------- fakes


class FakeBackend:
    def __init__(self):
        self.calls = []

    def click(self, x, y, count=1):
        self.calls.append(("click", x, y, count))

    def type_text(self, text):
        self.calls.append(("type", text))

    def key(self, keys):
        self.calls.append(("key", keys))

    def scroll(self, x, y, dx, dy):
        self.calls.append(("scroll", x, y, dx, dy))


class FakeGuard:
    def __init__(self, rect, covered=(), foreground=True):
        self._rect, self.covered, self.foreground = rect, set(covered), foreground

    def rect(self):
        return self._rect

    def owns_point(self, x, y):
        return (x, y) not in self.covered

    def ensure_foreground(self):
        return self.foreground


def marked(img=None, dx=0, origin=(0, 0), scale=1.0, frame_id=1):
    img = make_frames.page(dx) if img is None else img
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ox, oy = origin
    els = [Element(0, r, l, Rect(round(x * scale) + ox, round(y * scale) + oy,
                                 round(w * scale), round(h * scale)))
           for r, l, (x, y, w, h) in make_frames.layout(dx)]
    h, w = img.shape[:2]
    return MarkedFrame(Frame(frame_id, 0, img, Rect(ox, oy, w, h)), number_marks(els))


def cmd(action, t_ns=None, **args):
    return Command(action, args, 0, trace.now_ns() if t_ns is None else t_ns, "")


def make(rect=Rect(0, 0, 1280, 800), **guard_kw):
    backend = FakeBackend()
    sleeps = []
    ex = Executor(FakeGuard(rect, **guard_kw), backend, S, sleep=sleeps.append)
    return ex, backend, sleeps


@pytest.fixture
def trace_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    trace.configure(p)
    yield p
    trace.close()


def read_events(path):
    trace.close()
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------- valid()


def test_valid_rejects_unknown_actions_and_bad_args():
    ex, _, _ = make()
    seen = marked()
    assert ex.valid(cmd("click", mark=7), seen) is None
    assert "unknown action" in ex.valid(cmd("explode"), seen)
    assert "unexpected fields" in ex.valid(cmd("click", mark=7, x=10), seen)
    assert ex.valid(cmd("click", mark=99), seen) == "unknown mark 99"
    assert "unknown key combo" in ex.valid(cmd("key", combo="ctrl+banana"), seen)
    assert ex.valid(cmd("key", combo="Ctrl+Shift+T"), seen) is None
    assert "too long" in ex.valid(cmd("type", text="x" * 501), seen)
    assert "too far" in ex.valid(cmd("scroll", dx=0, dy=99999), seen)
    assert "out of range" in ex.valid(cmd("wait", ms=-5), seen)


def test_valid_rejects_coordinates_outside_target_window():
    # window only covers the top half of the page: buttons (y >= 460) are outside it
    ex, backend, _ = make(rect=Rect(0, 0, 1280, 400))
    seen = marked()
    assert ex.valid(cmd("click", mark=1), seen) is None  # Name field, y=190
    reason = ex.valid(cmd("click", mark=7), seen)
    assert reason and "outside the target window" in reason
    r = ex.execute(cmd("click", mark=7), seen, seen)
    assert r.status == "dropped" and r.reason.startswith("invalid") and not backend.calls


@pytest.mark.parametrize("combo,keys", [
    ("enter", ["enter"]), ("Ctrl+A", ["ctrl", "a"]), ("ctrl + shift + t", ["ctrl", "shift", "t"]),
    ("Escape", ["esc"]), ("PageDown", ["page_down"]), ("f5", ["f5"]), ("cmd+l", ["win", "l"]),
])
def test_parse_combo(combo, keys):
    assert parse_combo(combo) == keys


@pytest.mark.parametrize("combo", ["", "ctrl+", "a+ctrl", "ctrl+ctrl+a", "hyper+x", "f13"])
def test_parse_combo_rejects(combo):
    assert parse_combo(combo) is None


# --------------------------------------------------------------------------- resolve + fire


def test_click_resolves_mark_in_current_frame_after_100px_move(trace_file):
    ex, backend, _ = make()
    seen = marked(frame_id=1)                 # what the model saw
    current = marked(dx=100, frame_id=2)      # buttons shifted right by 100 px
    old = seen.element(11)
    assert old.label == "Button 7"
    r = ex.execute(cmd("click", mark=11), seen, current)
    assert r.status == "fired", r.reason
    assert r.point == (old.center[0] + 100, old.center[1])
    assert backend.calls == [("click", old.center[0] + 100, old.center[1], 1)]
    ev = next(e for e in read_events(trace_file) if e["event"] == "exec_fire")
    assert ev["label"] == "Button 7" and ev["seen_frame"] == 1 and ev["current_frame"] == 2


def test_double_click_and_screen_offset():
    origin = (300, 200)                       # window not at the screen origin
    ex, backend, _ = make(rect=Rect(*origin, 1280, 800))
    mf = marked(origin=origin)
    r = ex.execute(cmd("double_click", mark=7), mf, mf)
    x, y, w, h = make_frames.layout()[6][2]   # Button 3, image px
    assert r.status == "fired"
    assert backend.calls == [("click", origin[0] + x + w // 2, origin[1] + y + h // 2, 2)]


@pytest.mark.parametrize("scale", [1.25, 1.5])
def test_coordinates_stay_physical_at_display_scaling(scale):
    """At 125%/150% the window, frame and UIA rects are all physical px; the
    click lands on the element centre with no DIP conversion in between."""
    ex, backend, _ = make(rect=Rect(0, 0, round(1280 * scale), round(800 * scale)))
    mf = marked(scale=scale)
    el = mf.element(11)
    r = ex.execute(cmd("click", mark=11), mf, mf)
    assert r.status == "fired" and r.point == el.center
    x, y, w, h = make_frames.layout()[10][2]
    cx, cy = el.center
    assert x * scale <= cx < (x + w) * scale and y * scale <= cy < (y + h) * scale


# --------------------------------------------------------------------------- staleness


def test_staleness_drops_click_when_crop_changed(trace_file):
    ex, backend, _ = make()
    seen = marked()
    covered = marked(img=make_frames.with_modal(make_frames.page()), frame_id=2)
    r = ex.execute(cmd("click", mark=11), seen, covered)
    assert r.status == "dropped" and r.stale and r.diff > S.crop_diff_threshold
    assert not backend.calls
    ev = next(e for e in read_events(trace_file) if e["event"] == "exec_drop")
    assert ev["reason"].startswith("stale: crop changed")


def test_staleness_drops_when_element_is_gone():
    ex, backend, _ = make()
    seen = marked()
    current = marked()
    current.elements = [e for e in current.elements if e.label != "Button 7"]
    r = ex.execute(cmd("click", mark=11), seen, current)
    assert r.stale and r.reason == "stale: element not found" and not backend.calls


def test_crop_threshold_separates_benign_from_covering_changes():
    """CROP_DIFF_THRESHOLD = 0.10 tuned on the fixture: hover/focus changes stay
    below it, a modal or recoloured target goes above it."""
    seen = marked()
    el = seen.element(11)
    x, y, w, h = make_frames.layout()[10][2]

    def diff(img):
        cur = marked(img=img)
        return crop_diff(seen, el, cur, cur.element(11), S.crop_size_px)

    focus = make_frames.page()
    cv2.rectangle(focus, (x - 3, y - 3), (x + w + 2, y + h + 2), (200, 100, 20), 2)
    dark = make_frames.page()
    cv2.rectangle(dark, (x, y), (x + w - 1, y + h - 1), (40, 40, 40), -1)
    assert diff(make_frames.page()) == 0.0
    assert diff(focus) < S.crop_diff_threshold
    assert diff(dark) > S.crop_diff_threshold
    assert diff(make_frames.with_modal(make_frames.page())) > S.crop_diff_threshold


def test_old_commands_are_dropped():
    ex, backend, _ = make()
    mf = marked()
    old = cmd("click", t_ns=trace.now_ns() - int((S.max_cmd_age_ms + 50) * 1e6), mark=7)
    r = ex.execute(old, mf, mf)
    assert r.status == "dropped" and r.reason.startswith("too_old") and not backend.calls


# --------------------------------------------------------------------------- clipping to the window


def test_click_dropped_when_window_is_covered_at_point():
    mf = marked()
    ex, backend, _ = make(covered={mf.element(7).center})
    r = ex.execute(cmd("click", mark=7), mf, mf)
    assert r.status == "dropped" and r.reason.startswith("occluded") and not backend.calls


def test_keys_need_foreground_window():
    mf = marked()
    ex, backend, _ = make(foreground=False)
    assert ex.execute(cmd("type", text="hi"), mf, mf).reason == "not_foreground"
    assert ex.execute(cmd("key", combo="enter"), mf, mf).reason == "not_foreground"
    assert not backend.calls


def test_type_key_scroll_wait_done():
    ex, backend, sleeps = make(rect=Rect(100, 50, 1280, 800))
    mf = marked()
    assert ex.execute(cmd("type", text="Asha"), mf, mf).status == "fired"
    assert ex.execute(cmd("key", combo="Ctrl+A"), mf, mf).status == "fired"
    assert ex.execute(cmd("scroll", dx=0, dy=300), mf, mf).status == "fired"
    assert ex.execute(cmd("scroll", dx=-30, dy=0), mf, mf).status == "fired"
    assert ex.execute(cmd("wait", ms=250), mf, mf).status == "waited"
    assert ex.execute(cmd("done"), mf, mf).status == "done"
    assert backend.calls == [
        ("type", "Asha"),
        ("key", ["ctrl", "a"]),
        ("scroll", 740, 450, 0, 3),     # at the window centre, 100 px per notch
        ("scroll", 740, 450, -1, 0),    # small scrolls still move one notch
    ]
    assert sleeps == [0.25]


# --------------------------------------------------------------------------- live


@pytest.mark.live
def test_live_click_lands_on_right_element():
    """Launches the dedicated Chrome profile on a local page, marks it from UI
    Automation and clicks "Button 7". Run once at 125% and once at 150%
    display scaling (Settings > Display > Scale) to cover both."""
    import ctypes

    from rcua import capture
    from rcua.executor import PynputBackend, WindowGuard
    from rcua.marks import UIAMarker, build_marks

    capture.set_dpi_aware()
    assert capture.is_dpi_aware()
    capture.launch_chrome(url=(FIX / "click_page.html").resolve().as_uri())
    hwnd = capture.find_chrome_window(title_contains="RCUA click test", timeout_s=15)
    time.sleep(1.5)
    dpi = ctypes.windll.user32.GetDpiForWindow(hwnd)
    guard = WindowGuard(hwnd)
    guard.ensure_foreground()
    cap = capture.WindowCapture.for_hwnd(hwnd)
    try:
        mf = build_marks(cap.grab(), UIAMarker(hwnd))
        assert mf.source == "uia", "UI Automation gave no elements"
        target = next(e for e in mf.elements if e.role == "button" and e.label == "Button 7")
        r = Executor(guard, PynputBackend()).execute(cmd("click", mark=target.mark), mf, mf)
        assert r.status == "fired", r.reason
        title = ""
        for _ in range(30):
            title = capture._list_top_windows()
            title = next((t for h, _, _, t in title if h == hwnd), "")
            if "clicked" in title:
                break
            time.sleep(0.1)
        print(f"\nscale={dpi / 96:.0%} point={r.point} title={title!r}")
        assert "clicked Button 7" in title
    finally:
        cap.close()
        ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE


def test_raw_coordinate_target_names_what_the_old_coordinates_hit_now(trace_file):
    """T4 shape: Button 3 and Button 4 swap places. The click goes to Button 3
    where it is now; the counterfactual records that clicking the mark's
    original coordinates would have hit Button 4."""
    ex, backend, _ = make()
    seen = marked()
    swapped = marked(frame_id=2)
    els = swapped.elements
    b3 = next(e for e in els if e.label == "Button 3")
    b4 = next(e for e in els if e.label == "Button 4")
    swapped.elements = [e for e in els if e.label not in ("Button 3", "Button 4")] + [
        Element(b3.mark, b3.role, b3.label, b4.rect), Element(b4.mark, b4.role, b4.label, b3.rect)]
    img = make_frames.page()
    (x3, y3, w, h), (x4, y4, _, _) = make_frames.layout()[6][2], make_frames.layout()[7][2]
    a, b = img[y3:y3 + h, x3:x3 + w].copy(), img[y4:y4 + h, x4:x4 + w].copy()
    img[y3:y3 + h, x3:x3 + w], img[y4:y4 + h, x4:x4 + w] = b, a
    swapped.frame.image = img
    r = ex.execute(cmd("click", mark=7), seen, swapped)
    assert r.status == "fired", r.reason
    assert r.point == Element(0, "button", "", b4.rect).center  # Button 3 where it is now
    assert r.raw_target == "button:Button 4"
    ev = next(e for e in read_events(trace_file) if e["event"] == "exec_fire")
    assert ev["label"] == "Button 3" and ev["raw_coordinate_target"] == "button:Button 4"


def test_raw_coordinate_target_on_static_page_is_the_target_itself():
    ex, _, _ = make()
    mf = marked()
    assert ex.execute(cmd("click", mark=7), mf, mf).raw_target == "button:Button 3"
