"""Shared state of the pipelined agent (``AgentState``).

The four loops talk only through this object; none awaits another's work.

| field           | writer          | readers          |
| latest          | observe         | infer, execute   |  single slot, overwritten
| intent          | listen / inject | infer, execute   |  text, version, is_final
| state_changed   | observe, listen, execute (stale drop) | infer |
| inflight        | infer           | infer            |  the running stream task
| actions         | infer           | execute          |  commands tagged frame + intent version
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from rcua import trace
from rcua.intent import Intent, IntentTracker
from rcua.marks import MarkedFrame
from rcua.parser import Command


@dataclass
class QueuedCommand:
    cmd: Command
    seen: MarkedFrame  # the frame the model was shown
    intent_version: int
    stream: int  # which model stream produced it


@dataclass
class Counters:
    captured: int = 0
    accepted: int = 0
    skipped_empty: int = 0
    frames_sent: int = 0
    streams: int = 0
    max_inflight: int = 0
    stale_drops: int = 0
    version_drops: int = 0
    fired: int = 0


class AgentState:
    def __init__(self) -> None:
        self.latest: MarkedFrame | None = None
        self.tracker = IntentTracker()
        self.state_changed = asyncio.Event()
        self.intent_changed = asyncio.Event()
        self.inflight: asyncio.Task | None = None
        self.inflight_count = 0
        self.actions: asyncio.Queue[QueuedCommand] = asyncio.Queue()
        self.counters = Counters()

    @property
    def intent(self) -> Intent:
        return self.tracker.intent

    def set_frame(self, mf: MarkedFrame) -> None:
        """Overwrite the single slot (older frames are dropped by design)."""
        self.latest = mf
        self.state_changed.set()

    def set_intent(self, text: str, is_final: bool) -> bool:
        _, bumped = self.tracker.update(text, is_final)
        if bumped:
            self.intent_changed.set()
            self.state_changed.set()
        return bumped

    def clear_intent(self) -> None:
        self.tracker.clear()
        self.intent_changed.set()

    def stream_opened(self, stream: int) -> None:
        self.inflight_count += 1
        self.counters.streams += 1
        self.counters.max_inflight = max(self.counters.max_inflight, self.inflight_count)
        trace.event("stream_open", stream=stream, inflight=self.inflight_count)

    def stream_closed(self, stream: int, outcome: str) -> None:
        self.inflight_count -= 1
        trace.event("stream_close", stream=stream, inflight=self.inflight_count, outcome=outcome)

    def drain_actions(self) -> int:
        n = 0
        while not self.actions.empty():
            self.actions.get_nowait()
            n += 1
        return n
