"""Screen capture cropped to the target Chrome window, plus the change gate.

Pieces, each usable on its own:

- ``set_dpi_aware()``      per-monitor DPI awareness, so window rects, capture
                           pixels and (later) click coordinates are all physical px.
- ``chrome_args()`` / ``launch_chrome()``
                           start the dedicated profile with
                           ``--force-renderer-accessibility``.
- ``find_chrome_window()`` locate the target window by pid or title.
- ``WindowCapture``        grab only the window's rectangle with mss.
- ``ChangeGate``           64x36 grayscale mean-abs-diff vs the last *accepted* frame.
- ``run_capture()``        a timed loop that traces captured vs accepted FPS
                           (``python -m rcua.capture --seconds 10``).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from rcua import trace
from rcua.config import Settings, get_settings

# --------------------------------------------------------------------------- types


@dataclass(frozen=True)
class Rect:
    """Screen rectangle in physical pixels."""

    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def as_mss(self) -> dict[str, int]:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


@dataclass
class Frame:
    frame_id: int
    t_ns: int
    image: np.ndarray  # H x W x 4 (BGRA) from mss, or H x W x 3 (BGR) from fixtures
    rect: Rect  # where the image sits on screen
    meta: dict[str, Any] = field(default_factory=dict)


class WindowNotCapturable(RuntimeError):
    """Target window is gone, minimised or entirely off-screen."""


def clip_rect(r: Rect, bounds: Rect) -> Rect | None:
    """Intersect ``r`` with ``bounds``; None if they do not overlap."""
    left, top = max(r.left, bounds.left), max(r.top, bounds.top)
    right, bottom = min(r.right, bounds.right), min(r.bottom, bounds.bottom)
    if right <= left or bottom <= top:
        return None
    return Rect(left, top, right - left, bottom - top)


# --------------------------------------------------------------------------- DPI

_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)


def set_dpi_aware() -> bool:
    """Make this process per-monitor DPI aware (v2). Safe to call repeatedly.

    Returns True if the process is per-monitor aware afterwards. No-op off Windows.
    """
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    try:
        if user32.SetProcessDpiAwarenessContext(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
            return True
    except AttributeError:  # pre-1703 Windows 10
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except (AttributeError, OSError):
        pass
    return is_dpi_aware()


def is_dpi_aware() -> bool:
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    try:
        ctx = user32.GetThreadDpiAwarenessContext()
        # 2 = DPI_AWARENESS_PER_MONITOR_AWARE
        return user32.GetAwarenessFromDpiAwarenessContext(ctypes.c_void_p(ctx)) == 2
    except AttributeError:
        return False


# --------------------------------------------------------------------------- Chrome launcher

_CHROME_CANDIDATES = (
    Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google/Chrome/Application/chrome.exe",
    Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Google/Chrome/Application/chrome.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
)


def find_chrome(settings: Settings | None = None) -> Path:
    s = settings or get_settings()
    if s.chrome_path is not None:
        if not s.chrome_path.is_file():
            raise FileNotFoundError(f"RCUA_CHROME_PATH does not exist: {s.chrome_path}")
        return s.chrome_path
    for p in _CHROME_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError("chrome.exe not found; set RCUA_CHROME_PATH")


def chrome_args(chrome: Path, settings: Settings | None = None, url: str | None = None) -> list[str]:
    """Command line for the dedicated profile. Pure: no side effects."""
    s = settings or get_settings()
    return [
        str(chrome),
        f"--user-data-dir={s.chrome_profile_dir.resolve()}",
        "--force-renderer-accessibility",  # page elements in UI Automation with role + label
        "--no-first-run",
        "--no-default-browser-check",
        "--new-window",
        "--window-position=0,0",
        f"--window-size={s.chrome_window_width},{s.chrome_window_height}",
        url or s.chrome_start_url,
    ]


def launch_chrome(settings: Settings | None = None, url: str | None = None) -> subprocess.Popen:
    s = settings or get_settings()
    args = chrome_args(find_chrome(s), s, url)
    s.chrome_profile_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(args)
    trace.event("chrome_launched", pid=proc.pid, args=args)
    return proc


# --------------------------------------------------------------------------- window lookup (Win32)

_CHROME_CLASS = "Chrome_WidgetWin_1"  # shared by every Chromium/Electron app (VS Code too)
_CHROME_EXE = "chrome.exe"
_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _process_exe(pid: int) -> str:
    """Lower-case executable name of ``pid``, or '' if it cannot be read."""
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        n = wintypes.DWORD(len(buf))
        if not k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            return ""
        return Path(buf.value).name.lower()
    finally:
        k32.CloseHandle(h)


def _list_top_windows() -> list[tuple[int, int, str, str]]:
    """(hwnd, pid, class, title) of visible, non-minimised top-level windows."""
    user32 = ctypes.windll.user32
    out: list[tuple[int, int, str, str]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n == 0:
            return True
        title = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, title, n + 1)
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        out.append((int(hwnd), pid.value, cls.value, title.value))
        return True

    user32.EnumWindows(cb, 0)
    return out


def find_chrome_window(
    pid: int | None = None,
    title_contains: str | None = None,
    timeout_s: float | None = None,
) -> int:
    """Return the hwnd of the target Chrome window, polling until ``timeout_s``.

    Prefers the window owned by ``pid`` (the launched browser process); falls
    back to ``title_contains``. Raises WindowNotCapturable on timeout.
    """
    s = get_settings()
    title_contains = title_contains if title_contains is not None else s.target_window_title
    timeout_s = timeout_s if timeout_s is not None else s.window_find_timeout_s
    if pid is None and not title_contains:
        raise ValueError("need a pid or a title to find the target window")
    deadline = time.monotonic() + timeout_s
    while True:
        for hwnd, wpid, cls, title in _list_top_windows():
            if cls != _CHROME_CLASS:
                continue
            hit = (pid is not None and wpid == pid) or (title_contains and title_contains in title)
            if hit and _process_exe(wpid) == _CHROME_EXE:
                trace.event("window_found", hwnd=hwnd, pid=wpid, title=title)
                return hwnd
        if time.monotonic() >= deadline:
            raise WindowNotCapturable(f"no Chrome window for pid={pid} title={title_contains!r}")
        time.sleep(0.1)


def window_rect(hwnd: int) -> Rect:
    """Visible frame of ``hwnd`` in physical px (excludes the invisible resize border)."""
    user32 = ctypes.windll.user32
    if not user32.IsWindow(hwnd):
        raise WindowNotCapturable(f"window {hwnd} no longer exists")
    if user32.IsIconic(hwnd):
        raise WindowNotCapturable(f"window {hwnd} is minimised")
    r = wintypes.RECT()
    hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
        wintypes.HWND(hwnd), _DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r)
    )
    if hr != 0:
        user32.GetWindowRect(hwnd, ctypes.byref(r))
    return Rect(r.left, r.top, r.right - r.left, r.bottom - r.top)


# --------------------------------------------------------------------------- capture


def _new_mss():
    import mss

    return mss.MSS() if hasattr(mss, "MSS") else mss.mss()


class WindowCapture:
    """Grabs only the target window's rectangle.

    ``rect_fn`` is re-evaluated every grab so moving/resizing the window is
    followed. The rect is clipped to the virtual screen. One instance per
    thread (mss handles are not thread-safe).
    """

    def __init__(self, rect_fn: Callable[[], Rect], sct: Any = None) -> None:
        set_dpi_aware()
        self._rect_fn = rect_fn
        self._sct = sct if sct is not None else _new_mss()
        m = self._sct.monitors[0]  # union of all monitors
        self._screen = Rect(m["left"], m["top"], m["width"], m["height"])
        self._next_id = 0

    @classmethod
    def for_hwnd(cls, hwnd: int) -> "WindowCapture":
        return cls(lambda: window_rect(hwnd))

    def grab(self) -> Frame:
        rect = clip_rect(self._rect_fn(), self._screen)
        if rect is None:
            raise WindowNotCapturable("target window is off-screen")
        t0 = trace.now_ns()
        shot = self._sct.grab(rect.as_mss())
        img = np.asarray(shot)  # BGRA, zero-copy view over mss buffer
        t1 = trace.now_ns()
        self._next_id += 1
        return Frame(self._next_id, t1, img, rect, {"grab_ms": (t1 - t0) / 1e6})

    def close(self) -> None:
        close = getattr(self._sct, "close", None)
        if close:
            close()


def downscale(img: np.ndarray, max_px: int) -> np.ndarray:
    """Shrink so the long side is at most ``max_px`` (never upscales)."""
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side <= max_px:
        return img
    scale = max_px / long_side
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- change gate


def gate_image(img: np.ndarray, width: int, height: int, stride: int = 1) -> np.ndarray:
    """Downscale to ``width`` x ``height`` grayscale float32 in [0, 1].

    ``stride`` > 1 point-samples every Nth pixel first: ~10x cheaper on a
    full-HD frame and still averages dozens of samples per gate cell.
    """
    if stride > 1 and img.shape[0] >= height * stride and img.shape[1] >= width * stride:
        img = np.ascontiguousarray(img[::stride, ::stride])
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    small = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


class ChangeGate:
    """Accepts a frame only if it differs enough from the last *accepted* frame.

    Comparing against the last accepted frame (not the previous capture) means
    a slow drift still accumulates until it crosses the threshold.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        s = settings or get_settings()
        self.threshold = s.frame_diff_threshold
        self.size = (s.gate_width, s.gate_height)
        self.stride = s.gate_presample_stride
        self._last: np.ndarray | None = None

    def check(self, img: np.ndarray) -> tuple[bool, float]:
        """Return (accepted, diff). The first frame is always accepted."""
        g = gate_image(img, *self.size, stride=self.stride)
        if self._last is None:
            self._last = g
            return True, 1.0
        d = float(np.mean(np.abs(g - self._last)))
        if d > self.threshold:
            self._last = g
            return True, d
        return False, d


# --------------------------------------------------------------------------- timed run


@dataclass
class CaptureStats:
    seconds: float
    captured: int
    accepted: int

    @property
    def captured_fps(self) -> float:
        return self.captured / self.seconds if self.seconds else 0.0

    @property
    def accepted_fps(self) -> float:
        return self.accepted / self.seconds if self.seconds else 0.0


def run_capture(cap: WindowCapture, seconds: float, settings: Settings | None = None) -> CaptureStats:
    """Capture at up to ``capture_fps`` for ``seconds``, gating every frame.

    Traces one ``frame`` event per capture and one ``capture_fps`` event per
    second with captured vs accepted counts, then a ``capture_summary``.
    """
    s = settings or get_settings()
    gate = ChangeGate(s)
    period_ns = int(1e9 / s.capture_fps)
    start = trace.now_ns()
    end = start + int(seconds * 1e9)
    captured = accepted = win_cap = win_acc = 0
    win_start = start
    next_tick = start
    while (now := trace.now_ns()) < end:
        frame = cap.grab()
        t0 = trace.now_ns()
        ok, d = gate.check(frame.image)
        gate_ms = (trace.now_ns() - t0) / 1e6
        captured += 1
        win_cap += 1
        if ok:
            accepted += 1
            win_acc += 1
        trace.event(
            "frame", frame_id=frame.frame_id, accepted=ok, diff=round(d, 5),
            grab_ms=round(frame.meta["grab_ms"], 3), gate_ms=round(gate_ms, 3),
            w=frame.rect.width, h=frame.rect.height,
        )
        if now - win_start >= 1_000_000_000:
            trace.event("capture_fps", captured=win_cap, accepted=win_acc)
            win_start, win_cap, win_acc = now, 0, 0
        next_tick += period_ns
        sleep_ns = next_tick - trace.now_ns()
        if sleep_ns > 0:
            time.sleep(sleep_ns / 1e9)
        else:
            next_tick = trace.now_ns()  # running behind: don't try to catch up
    elapsed = (trace.now_ns() - start) / 1e9
    stats = CaptureStats(elapsed, captured, accepted)
    trace.event(
        "capture_summary", seconds=round(elapsed, 3), captured=captured, accepted=accepted,
        captured_fps=round(stats.captured_fps, 2), accepted_fps=round(stats.accepted_fps, 2),
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Capture the target Chrome window and report FPS.")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--launch", action="store_true", help="launch the dedicated Chrome profile first")
    ap.add_argument("--url", default=None, help="start URL when launching")
    ap.add_argument("--title", default=None, help="attach to a Chrome window whose title contains this")
    ap.add_argument("--trace", default=None, help="trace file (default: config trace_path)")
    a = ap.parse_args(argv)

    trace.configure(a.trace)
    set_dpi_aware()
    pid = launch_chrome(url=a.url).pid if a.launch else None
    hwnd = find_chrome_window(pid=pid, title_contains=a.title)
    cap = WindowCapture.for_hwnd(hwnd)
    try:
        st = run_capture(cap, a.seconds)
    finally:
        cap.close()
        trace.close()
    print(
        f"{st.seconds:.1f}s  captured {st.captured} ({st.captured_fps:.1f} fps)  "
        f"accepted {st.accepted} ({st.accepted_fps:.2f} fps)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
