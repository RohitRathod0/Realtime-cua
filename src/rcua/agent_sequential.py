"""Sequential baseline: capture -> full model response -> execute, in a plain loop.

Same capture, marks, prompt, model client, parser and executor as the
pipelined agent; the only difference is that nothing overlaps:

    while not finished:
        frame   = grab();  marks = build_marks(frame);  image = render_marked(marks)
        cmds    = [every command of the model's *complete* response]
        for cmd in cmds: refresh the view if the command targets a mark, execute

Each step traces ``step_capture``, ``step_model`` and ``step_execute`` with
their own timings, then ``step_end``. ``run_start`` marks instruction
injection (the benchmark clock start for text tasks); the first input event
traces ``first_action`` with the latency from there.

Before each capture the target window is brought to the foreground (a
covered window captures the wrong pixels) and model calls are spaced by
``model_min_interval_s`` for the provider's token limit; a 429 is retried
once after its Retry-After. Neither wait is counted in any stage timing.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Iterable, Protocol

import numpy as np

from rcua import trace
from rcua.capture import Frame
from rcua.config import Settings, get_settings
from rcua.executor import ExecResult, Executor
from rcua.marks import MarkedFrame, build_marks, render_marked
from rcua.model_client import ModelAPIError
from rcua.parser import Command


class Model(Protocol):
    def stream(self, image: np.ndarray, instruction: str, elements: Iterable[Any] = (),
               request_id: Any = None, on_sent: Callable[[], None] | None = None
               ) -> AsyncIterator[Command]: ...


class ElementSource(Protocol):
    def elements(self, frame: Frame) -> list: ...


def _ms(t0: int, t1: int) -> float:
    return round((t1 - t0) / 1e6, 2)


@dataclass
class StepRecord:
    step: int
    frame_id: int
    n_elements: int
    capture_ms: float = 0.0
    model_ms: float = 0.0
    first_cmd_ms: float | None = None
    execute_ms: float = 0.0
    commands: list[str] = field(default_factory=list)
    results: list[tuple[str, str, str | None]] = field(default_factory=list)


@dataclass
class RunResult:
    reason: str  # done | stop_check | max_steps | error
    steps: list[StepRecord]
    model_calls: int
    first_action_ms: float | None
    total_ms: float
    error: str | None = None


_MARK_ACTIONS = ("click", "double_click")


class SequentialAgent:
    def __init__(
        self,
        grab: Callable[[], Frame],
        uia: ElementSource | None,
        model: Model,
        executor: Executor,
        settings: Settings | None = None,
        stop_check: Callable[[], bool] | None = None,
        on_model_request: Callable[[int], None] | None = None,
    ) -> None:
        self.grab = grab
        self.on_model_request = on_model_request  # harness hook, e.g. T4's moving target
        self.uia = uia
        self.model = model
        self.executor = executor
        self.s = settings or get_settings()
        self.stop_check = stop_check
        self._last_call_ns: int | None = None
        self.requests = 0  # model requests sent, including rate-limited ones

    def observe(self) -> MarkedFrame:
        return build_marks(self.grab(), self.uia, self.s)

    async def _pace(self, step: int) -> None:
        """Keep ``model_min_interval_s`` between calls (provider token limits).

        Runs before the step's capture, so the wait is not part of any stage
        timing and the frame sent is fresh.
        """
        if self._last_call_ns is None or self.s.model_min_interval_s <= 0:
            return
        wait = self.s.model_min_interval_s - (trace.now_ns() - self._last_call_ns) / 1e9
        if wait > 0:
            trace.event("rate_pace", step=step, wait_ms=round(wait * 1000, 1))
            await asyncio.sleep(wait)

    async def _call_model(self, image, instruction: str, elements, step: int,
                          rec: StepRecord) -> list[Command]:
        """Complete response for one request; one retry after a 429.

        The Retry-After wait is traced as ``rate_limited`` and excluded from
        the step's model time.
        """
        for attempt in (0, 1):
            cmds: list[Command] = []
            tm0 = trace.now_ns()
            self._last_call_ns = tm0
            self.requests += 1
            hook = (lambda: self.on_model_request(step)) if self.on_model_request else None
            try:
                async for cmd in self.model.stream(image, instruction, elements,
                                                   request_id=f"s{step}" if attempt == 0 else f"s{step}r",
                                                   on_sent=hook):
                    if not cmds:
                        rec.first_cmd_ms = _ms(tm0, trace.now_ns())
                    cmds.append(cmd)
            except ModelAPIError as e:
                wait = e.retry_after_s if e.retry_after_s is not None else 2.0
                if e.status != 429 or attempt or wait > self.s.model_max_retry_wait_s:
                    raise
                trace.event("rate_limited", step=step, wait_ms=round(wait * 1000, 1))
                await asyncio.sleep(wait + 0.25)
                continue
            rec.model_ms = _ms(tm0, trace.now_ns())
            return cmds
        raise AssertionError("unreachable")

    async def run(self, instruction: str, max_steps: int | None = None) -> RunResult:
        max_steps = max_steps or self.s.agent_max_steps
        t_run = trace.event("run_start", mode="sequential", instruction=instruction,
                            max_steps=max_steps)
        steps: list[StepRecord] = []
        requests_before = self.requests
        first_action_ms: float | None = None
        reason, error = "max_steps", None

        for n in range(1, max_steps + 1):
            await self._pace(n)
            t_step = trace.event("step_start", step=n)

            # the frame must show our window, not whatever covers it
            if not self.executor.guard.ensure_foreground():
                error, reason = "target window could not be brought to the foreground", "error"
                trace.event("run_error", step=n, error=error)
                break

            # 1. capture: grab + element marks + overlay
            t0 = trace.now_ns()
            frame = self.grab()
            t1 = trace.now_ns()
            seen = build_marks(frame, self.uia, self.s)
            t2 = trace.now_ns()
            image = render_marked(seen)
            t3 = trace.now_ns()
            rec = StepRecord(n, frame.frame_id, len(seen.elements), capture_ms=_ms(t0, t3))
            trace.event("step_capture", step=n, frame_id=frame.frame_id, n_elements=len(seen.elements),
                        grab_ms=_ms(t0, t1), marks_ms=_ms(t1, t2), render_ms=_ms(t2, t3),
                        ms=rec.capture_ms)
            if not seen.elements:
                # marks_empty was traced: nothing to point at, skip this frame
                trace.event("frame_skipped", step=n, frame_id=frame.frame_id, reason="marks_empty")
                steps.append(rec)
                await asyncio.sleep(self.s.empty_frame_retry_s)
                continue

            # 2. model: wait for the complete response
            try:
                cmds = await self._call_model(image, instruction, seen.prompt_elements(), n, rec)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"[:300]
                trace.event("run_error", step=n, error=error)
                reason = "error"
                steps.append(rec)
                break
            rec.commands = [c.action for c in cmds]
            trace.event("step_model", step=n, ms=rec.model_ms, first_cmd_ms=rec.first_cmd_ms,
                        commands=[{"action": c.action, **c.args} for c in cmds])

            # 3. execute, in order, against a fresh view for mark actions
            te0 = trace.now_ns()
            refresh_ms = 0.0
            done = False
            for cmd in cmds:
                current = seen
                if cmd.action in _MARK_ACTIONS:
                    tr = trace.now_ns()
                    current = self.observe()
                    refresh_ms += _ms(tr, trace.now_ns())
                r: ExecResult = self.executor.execute(cmd, seen, current)
                rec.results.append((cmd.action, r.status, r.reason))
                if r.status == "fired" and first_action_ms is None:
                    first_action_ms = _ms(t_run, trace.now_ns())
                    trace.event("first_action", step=n, action=cmd.action, latency_ms=first_action_ms)
                if r.status == "done":
                    done = True
                    break
                if r.status == "dropped":
                    break  # stale or invalid: re-plan from a new frame
            rec.execute_ms = _ms(te0, trace.now_ns())
            trace.event("step_execute", step=n, ms=rec.execute_ms, refresh_ms=round(refresh_ms, 2),
                        results=[{"action": a, "status": s, "reason": why} for a, s, why in rec.results])
            trace.event("step_end", step=n, ms=_ms(t_step, trace.now_ns()))
            steps.append(rec)

            if done:
                reason = "done"
                break
            if self.stop_check is not None and self.stop_check():
                reason = "stop_check"
                break

        total = _ms(t_run, trace.now_ns())
        calls = self.requests - requests_before
        trace.event("run_end", mode="sequential", reason=reason, steps=len(steps), model_calls=calls,
                    first_action_ms=first_action_ms, total_ms=total, error=error)
        return RunResult(reason, steps, calls, first_action_ms, total, error)
