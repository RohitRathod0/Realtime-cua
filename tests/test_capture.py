import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from rcua import capture, trace
from rcua.capture import ChangeGate, Rect, WindowCapture, clip_rect, downscale
from rcua.config import Settings

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings():
    return Settings(_env_file=None)


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(FIX / f"{name}.png"))
    assert img is not None, f"missing fixture {name}.png (run tests/fixtures/make_frames.py)"
    return img


@pytest.fixture(autouse=True)
def _trace_to_tmp(tmp_path):
    trace.configure(tmp_path / "trace.jsonl")
    yield
    trace.close()


# ----------------------------------------------------------------- change gate (acceptance)


def gate_after(base: np.ndarray, settings: Settings) -> ChangeGate:
    g = ChangeGate(settings)
    assert g.check(base) == (True, 1.0)  # first frame always accepted
    return g


def test_identical_frame_rejected(settings):
    g = gate_after(load("page"), settings)
    ok, d = g.check(load("page"))
    assert not ok and d == 0.0


def test_cursor_only_change_rejected(settings):
    g = gate_after(load("page"), settings)
    ok, d = g.check(load("page_cursor"))
    assert not ok
    assert 0 < d < settings.frame_diff_threshold


def test_caret_blink_rejected(settings):
    g = gate_after(load("page"), settings)
    ok, _ = g.check(load("page_caret"))
    assert not ok


def test_modal_opened_accepted(settings):
    g = gate_after(load("page"), settings)
    ok, d = g.check(load("page_modal"))
    assert ok and d > settings.frame_diff_threshold


def test_gate_compares_against_last_accepted_not_last_seen(settings):
    """Slow drift below the threshold per frame still trips the gate once it accumulates."""
    base = load("page").astype(np.int16)
    g = gate_after(base.astype(np.uint8), settings)
    results = []
    for step in range(1, 30):
        img = np.clip(base - step * 2, 0, 255).astype(np.uint8)  # each step ~0.008 darker
        results.append(g.check(img)[0])
    assert not results[0]  # one step alone is under threshold
    assert any(results)  # but the accumulated drift is accepted


def test_gate_accepts_bgra_from_mss(settings):
    bgra = cv2.cvtColor(load("page"), cv2.COLOR_BGR2BGRA)
    g = gate_after(load("page"), settings)
    assert g.check(bgra) == (False, 0.0)


@pytest.mark.parametrize("fixture, expected", [
    ("page", False), ("page_cursor", False), ("page_caret", False), ("page_modal", True),
])
def test_presample_stride_does_not_change_decisions(fixture, expected):
    for stride in (1, 2, 4):
        g = gate_after(load("page"), Settings(_env_file=None, gate_presample_stride=stride))
        assert g.check(load(fixture))[0] is expected, f"stride={stride}"


def test_gate_threshold_comes_from_config():
    strict = Settings(_env_file=None, frame_diff_threshold=0.00001)
    g = gate_after(load("page"), strict)
    assert g.check(load("page_cursor"))[0]  # cursor now crosses the (tiny) threshold


# ----------------------------------------------------------------- crop to window (acceptance)


class FakeMSS:
    """Stands in for mss: records grab regions, returns a BGRA array of that size."""

    def __init__(self, screen=(0, 0, 1920, 1080), frames=None):
        l, t, w, h = screen
        self.monitors = [{"left": l, "top": t, "width": w, "height": h}]
        self.regions = []
        self.frames = frames  # optional callable(region, n) -> image

    def grab(self, region):
        self.regions.append(dict(region))
        if self.frames:
            return self.frames(region, len(self.regions))
        return np.zeros((region["height"], region["width"], 4), np.uint8)


def test_grab_is_cropped_to_window_rect():
    sct = FakeMSS()
    cap = WindowCapture(lambda: Rect(100, 50, 1280, 800), sct=sct)
    f = cap.grab()
    assert sct.regions == [{"left": 100, "top": 50, "width": 1280, "height": 800}]
    assert f.image.shape[:2] == (800, 1280)
    assert f.rect == Rect(100, 50, 1280, 800)


def test_grab_follows_window_when_it_moves():
    sct = FakeMSS()
    rects = iter([Rect(0, 0, 800, 600), Rect(300, 200, 800, 600)])
    cap = WindowCapture(lambda: next(rects), sct=sct)
    a, b = cap.grab(), cap.grab()
    assert (a.rect.left, b.rect.left) == (0, 300)
    assert b.frame_id == a.frame_id + 1


def test_grab_clips_window_partly_off_screen():
    sct = FakeMSS(screen=(0, 0, 1920, 1080))
    cap = WindowCapture(lambda: Rect(1600, -8, 1280, 800), sct=sct)
    f = cap.grab()
    assert f.rect == Rect(1600, 0, 320, 792)


def test_grab_raises_when_window_off_screen():
    cap = WindowCapture(lambda: Rect(5000, 5000, 100, 100), sct=FakeMSS())
    with pytest.raises(capture.WindowNotCapturable):
        cap.grab()


@pytest.mark.parametrize(
    "r, expected",
    [
        (Rect(10, 10, 100, 100), Rect(10, 10, 100, 100)),
        (Rect(-50, -50, 100, 100), Rect(0, 0, 50, 50)),
        (Rect(150, 150, 100, 100), Rect(150, 150, 50, 50)),
        (Rect(300, 0, 10, 10), None),
    ],
)
def test_clip_rect(r, expected):
    assert clip_rect(r, Rect(0, 0, 200, 200)) == expected


def test_downscale_long_side():
    img = np.zeros((800, 1280, 3), np.uint8)
    assert downscale(img, 1024).shape[:2] == (640, 1024)
    assert downscale(img, 2000) is img  # never upscales


# ----------------------------------------------------------------- Chrome launcher


def test_chrome_args_use_dedicated_profile_with_accessibility(tmp_path):
    s = Settings(_env_file=None, chrome_profile_dir=tmp_path / "prof",
                 chrome_window_width=1024, chrome_window_height=700)
    args = capture.chrome_args(Path("chrome.exe"), s, url="http://localhost:8000/t1")
    assert args[0] == "chrome.exe"
    assert "--force-renderer-accessibility" in args
    assert f"--user-data-dir={(tmp_path / 'prof').resolve()}" in args
    assert "--window-size=1024,700" in args
    assert args[-1] == "http://localhost:8000/t1"


def test_find_chrome_honours_configured_path(tmp_path):
    exe = tmp_path / "chrome.exe"
    exe.write_bytes(b"")
    assert capture.find_chrome(Settings(_env_file=None, chrome_path=exe)) == exe
    with pytest.raises(FileNotFoundError):
        capture.find_chrome(Settings(_env_file=None, chrome_path=tmp_path / "nope.exe"))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_set_dpi_aware():
    assert capture.set_dpi_aware() is True
    assert capture.is_dpi_aware()


# ----------------------------------------------------------------- timed run + trace


def test_run_capture_traces_captured_vs_accepted(tmp_path):
    base, modal = load("page"), load("page_modal")

    def frames(region, n):  # page for 5 grabs, modal for 5, cursor for the rest
        img = base if n <= 5 else modal if n <= 10 else load("page_cursor")
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

    s = Settings(_env_file=None, capture_fps=60)
    cap = WindowCapture(lambda: Rect(0, 0, 1280, 800), sct=FakeMSS(frames=frames))
    st = capture.run_capture(cap, seconds=1.5, settings=s)  # >=0.5 s margin for the per-second event
    trace.close()

    events = [json.loads(l) for l in (tmp_path / "trace.jsonl").read_text().splitlines()]
    frames_ev = [e for e in events if e["event"] == "frame"]
    assert len(frames_ev) == st.captured > 20
    # first frame, then the modal, then back to a page that differs from the modal
    assert st.accepted == 3
    assert [e["frame_id"] for e in frames_ev if e["accepted"]] == [1, 6, 11]
    assert any(e["event"] == "capture_fps" for e in events)
    summary = [e for e in events if e["event"] == "capture_summary"][-1]
    assert summary["captured"] == st.captured and summary["accepted"] == 3
    assert summary["captured_fps"] <= 60 * 1.05  # paced, not a busy loop


# ----------------------------------------------------------------- live


@pytest.mark.live
def test_live_10s_capture_of_dedicated_chrome(tmp_path):
    proc = capture.launch_chrome(Settings(chrome_profile_dir=tmp_path / "prof"))
    try:
        hwnd = capture.find_chrome_window(pid=proc.pid)
        rect = capture.window_rect(hwnd)
        cap = WindowCapture.for_hwnd(hwnd)
        f = cap.grab()
        assert f.image.shape[:2] == (f.rect.height, f.rect.width)
        assert clip_rect(rect, Rect(f.rect.left, f.rect.top, f.rect.width, f.rect.height)) == f.rect
        st = capture.run_capture(cap, seconds=10)
        cap.close()
        print(f"captured {st.captured_fps:.1f} fps, accepted {st.accepted_fps:.2f} fps")
        assert st.captured_fps > 10
        assert st.accepted < st.captured
    finally:
        proc.terminate()
