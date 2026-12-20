"""JSONL event logger with monotonic nanosecond timestamps.

Usage::

    from rcua import trace
    trace.configure("traces/run.jsonl")
    trace.event("frame_accepted", frame_id=12, diff=0.031)

Each call writes one line: ``{"t_ns": ..., "event": "...", **fields}``.

``t_ns`` comes from ``time.perf_counter_ns()``: monotonic and high resolution
on every platform. (``time.monotonic_ns()`` ticks at ~15.6 ms on Windows
before Python 3.13, too coarse for a sub-second latency budget.) Values are
only comparable within one process, which is all the benchmark needs.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import IO, Any


def now_ns() -> int:
    """The clock used for every trace timestamp."""
    return time.perf_counter_ns()


class Tracer:
    """Appends one JSON object per line; safe to call from threads and tasks."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: IO[str] | None = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def event(self, name: str, /, **fields: Any) -> int:
        """Write one event and return its timestamp (ns)."""
        t = now_ns()
        record = {"t_ns": t, "event": name, **fields}
        line = json.dumps(record, default=str, separators=(",", ":"))
        with self._lock:
            if self._fh is None:
                raise RuntimeError(f"tracer for {self.path} is closed")
            self._fh.write(line + "\n")
            self._fh.flush()
        return t

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None


_tracer: Tracer | None = None


def configure(path: str | Path | None = None) -> Tracer:
    """Point the module-level tracer at ``path`` (default: config trace_path)."""
    global _tracer
    if path is None:
        from rcua.config import get_settings

        path = get_settings().trace_path
    if _tracer is not None:
        _tracer.close()
    _tracer = Tracer(path)
    return _tracer


def event(name: str, /, **fields: Any) -> int:
    """Write one event via the module-level tracer, configuring it on first use."""
    tracer = _tracer if _tracer is not None else configure()
    return tracer.event(name, **fields)


def close() -> None:
    global _tracer
    if _tracer is not None:
        _tracer.close()
        _tracer = None
