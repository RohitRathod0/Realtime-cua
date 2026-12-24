"""Pipelined agent: observe / infer / execute run concurrently over AgentState.

    observe  capture at up to capture_fps; change gate vs the last accepted
             frame; on a meaningful change rebuild marks, draw them and
             JPEG-encode the result (so infer only sends bytes), overwrite the
             single ``latest`` slot, set ``state_changed``.
    infer    wait for ``state_changed``; with an active intent start ONE
             stream on the newest slot; each command is queued the moment
             its JSON closes, tagged with frame + intent version. A version
             bump cancels the stream. No second stream ever starts while one
             runs (``stream_open``/``stream_close`` trace the in-flight count).
    execute  pop commands as they arrive; drop old intent versions; for a
             click take a fresh grab + marks (the gate can miss a small local
             change, so the slot may lag the screen); run the executor
             (staleness check, resolve by role + label, window clipping); a
             stale drop abandons the rest of that stream and sets
             ``state_changed`` to re-plan.
    listen   (voice) partial transcripts update the intent; a version bump
             cancels the stream and drops older commands. Inference starts
             speculatively on a *stable* partial (same words twice running),
             or on the final transcript. Commands that change something are
             held until the final transcript (irreversible ones always;
             reversible clicks too unless exec_clicks_on_partial), then run
             if their version is still current. Only scroll/wait may run on
             a partial. The last model call of a run is kept for the final.
             Without voice, the instruction is injected as a final intent.

Capture and UI Automation run in one dedicated worker thread (mss and COM
objects stay in the thread that created them), so the event loop keeps
streaming tokens while frames are grabbed.

Per stream ("step") the trace carries step_capture (cost of producing the
frame that was sent, paid in the background), step_model, step_execute and
step_end, matching the sequential agent's events.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Protocol

from rcua import trace
from rcua.agent_sequential import Model
from rcua.capture import ChangeGate, Frame
from rcua.config import Settings, get_settings
from rcua.executor import READ_ONLY_ACTIONS, Executor, is_irreversible
from rcua.intent import normalise
from rcua.marks import MarkedFrame, build_marks, render_marked
from rcua.model_client import EncodedImage, ModelAPIError, encode_frame
from rcua.state import AgentState, QueuedCommand
from rcua.stt import SttEvent


class Grabber(Protocol):
    def grab(self) -> Frame: ...


def _ms(t0: int, t1: int) -> float:
    return round((t1 - t0) / 1e6, 2)


@dataclass
class PipelinedResult:
    reason: str  # done | stop_check | max_steps | timeout | error
    model_calls: int
    first_action_ms: float | None
    total_ms: float
    max_inflight: int
    stale_drops: int
    version_drops: int
    error: str | None = None
    final_to_first_action_ms: float | None = None  # voice: clock starts at stt_final
    eou_to_first_action_ms: float | None = None
    counters: dict[str, int] = field(default_factory=dict)


class PipelinedAgent:
    def __init__(
        self,
        make_grabber: Callable[[], Grabber],
        uia: Any,
        model: Model,
        executor: Executor,
        settings: Settings | None = None,
        stop_check: Callable[[], bool] | None = None,
        on_model_request: Callable[[int], None] | None = None,
    ) -> None:
        self.make_grabber = make_grabber
        self.uia = uia
        self.model = model
        self.executor = executor
        self.s = settings or get_settings()
        self.stop_check = stop_check
        self.on_model_request = on_model_request
        self.state = AgentState(self.s.stt_min_stable_partials)
        self._pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="observe")
        self._grabber: Grabber | None = None
        self._finished = asyncio.Event()
        self._reason = "timeout"
        self._error: str | None = None
        self._first_action_ms: float | None = None
        self._t_run = 0
        self._last_call_ns: int | None = None
        self._requests = 0
        self._stream_no = 0
        self._cancelled_streams: set[int] = set()
        self._step_exec: dict[int, dict[str, Any]] = {}
        self._voice = False
        self._t_eou: int | None = None
        self._t_final: int | None = None
        self._t_first_ns: int | None = None
        self._last_stream_version: int | None = None  # intent version the last stream planned for
        self._burst_used = False

    # ------------------------------------------------------------------ helpers

    async def _in_pool(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._pool, fn, *args)

    def _finish(self, reason: str, error: str | None = None) -> None:
        if not self._finished.is_set():
            self._reason, self._error = reason, error
            self._finished.set()

    def _fresh_view(self) -> MarkedFrame:
        """Grab + marks with no gate; runs in the observe thread."""
        frame = self._grabber.grab()
        self.state.counters.captured += 1
        return build_marks(frame, self.uia, self.s)

    def _observe_once(self, gate: ChangeGate) -> MarkedFrame | None:
        """Grab + gate (+ marks on acceptance); runs in the observe thread."""
        frame = self._grabber.grab()
        self.state.counters.captured += 1
        ok, diff = gate.check(frame.image)
        if not ok:
            return None
        t0 = trace.now_ns()
        mf = build_marks(frame, self.uia, self.s)
        t1 = trace.now_ns()
        frame.meta["marks_ms"] = _ms(t0, t1)
        frame.meta["diff"] = round(diff, 4)
        if mf.elements:
            self._prepare(mf, t1)
        return mf

    def _prepare(self, mf: MarkedFrame, t0: int | None = None) -> None:
        """Draw the marks and JPEG-encode now, so infer never does it on the
        critical path; the request body only needs the bytes."""
        t0 = t0 or trace.now_ns()
        img = render_marked(mf)
        t1 = trace.now_ns()
        jpeg, w, h = encode_frame(img, self.s.model_image_max_px, self.s.model_jpeg_quality)
        mf.encoded = EncodedImage(jpeg, w, h)
        mf.frame.meta["render_ms"] = _ms(t0, t1)
        mf.frame.meta["encode_ms"] = _ms(t1, trace.now_ns())

    # ------------------------------------------------------------------ loops

    async def observe(self) -> None:
        gate = ChangeGate(self.s)
        period = 1.0 / self.s.capture_fps
        guard = self.executor.guard
        while not self._finished.is_set():
            t0 = asyncio.get_running_loop().time()
            if not guard.is_foreground() and not guard.ensure_foreground():
                trace.event("observe_not_foreground")
                await asyncio.sleep(0.2)
                continue
            mf = await self._in_pool(self._observe_once, gate)
            if mf is not None:
                self.state.counters.accepted += 1
                if not mf.elements:
                    self.state.counters.skipped_empty += 1
                    trace.event("frame_skipped", frame_id=mf.frame.frame_id, reason="marks_empty")
                else:
                    trace.event("frame_accepted", frame_id=mf.frame.frame_id, n=len(mf.elements),
                                grab_ms=mf.frame.meta.get("grab_ms"), marks_ms=mf.frame.meta["marks_ms"],
                                diff=mf.frame.meta["diff"])
                    self.state.set_frame(mf)
            delay = period - (asyncio.get_running_loop().time() - t0)
            await asyncio.sleep(max(0.0, delay))

    def _superseded(self) -> bool:
        """The last stream planned for an intent version that is no longer current."""
        return self._last_stream_version is not None and self._last_stream_version != self.state.intent.version

    async def _pace(self) -> None:
        """Keep model_min_interval_s between calls, except once per burst when the
        last stream's plan was made for a superseded intent version: the
        speaker corrected themselves, whether that stream was cancelled
        mid-generation or had already finished (its commands are dropped
        either way), so the replacement call goes out at once. Two calls
        (~5.8k tokens) fit the 7k/min limit. A wait in progress ends early
        when the intent moves on."""
        if self._last_call_ns is None or self.s.model_min_interval_s <= 0:
            return
        traced = False
        while True:
            if self._superseded() and not self._burst_used:
                self._burst_used = True
                trace.event("rate_pace_skipped", step=self._stream_no + 1, reason="superseded",
                            last_version=self._last_stream_version, version=self.state.intent.version)
                return
            wait = self.s.model_min_interval_s - (trace.now_ns() - self._last_call_ns) / 1e9
            if wait <= 0:
                break
            if not traced:
                trace.event("rate_pace", step=self._stream_no + 1, wait_ms=round(wait * 1000, 1))
                traced = True
            self.state.intent_changed.clear()  # no stream is in flight while pacing
            try:
                await asyncio.wait_for(self.state.intent_changed.wait(), wait)
            except asyncio.TimeoutError:
                break
        self._burst_used = False  # a paced call: the next correction may skip again

    async def _stream(self, n: int, mf: MarkedFrame, image, instruction: str, version: int) -> None:
        """One model request; commands go to the queue as they close. One retry on 429."""
        for attempt in (0, 1):
            self._last_call_ns = trace.now_ns()
            self._requests += 1
            hook = (lambda: self.on_model_request(n)) if self.on_model_request else None
            try:
                async for cmd in self.model.stream(image, instruction, mf.prompt_elements(),
                                                   request_id=f"s{n}" if attempt == 0 else f"s{n}r",
                                                   on_sent=hook):
                    if n in self._cancelled_streams:
                        return
                    trace.event("cmd_queued", step=n, action=cmd.action, frame_id=mf.frame.frame_id,
                                intent_version=version)
                    self.state.actions.put_nowait(QueuedCommand(cmd, mf, version, n))
                return
            except ModelAPIError as e:
                wait = e.retry_after_s if e.retry_after_s is not None else 2.0
                if e.status != 429 or attempt or wait > self.s.model_max_retry_wait_s:
                    raise
                trace.event("rate_limited", step=n, wait_ms=round(wait * 1000, 1))
                await asyncio.sleep(wait + 0.25)

    async def infer(self, max_calls: int) -> None:
        st = self.state
        while not self._finished.is_set():
            await st.state_changed.wait()
            if self._finished.is_set():
                return
            if not st.intent.actionable or st.latest is None:
                st.state_changed.clear()
                continue
            if self._voice and not st.intent.is_final and self._stream_no >= max_calls - 1:
                st.state_changed.clear()  # the last call is kept for the final transcript
                trace.event("speculation_skipped", reason="last_call_reserved",
                            intent_version=st.intent.version)
                continue
            if self._stream_no >= max_calls:
                # out of model calls: let queued work finish, then stop
                await st.actions.join()
                self._finish("max_steps")
                return
            await self._pace()
            if self._finished.is_set():
                return
            if not st.intent.actionable:
                continue  # the intent moved on while pacing
            st.state_changed.clear()  # changes from here on trigger the next stream
            mf = st.latest
            intent = st.intent
            self._stream_no += 1
            n = self._stream_no

            t0 = trace.now_ns()
            if mf.encoded is None:  # not prepared by observe (should not happen): do it now
                await asyncio.get_running_loop().run_in_executor(None, self._prepare, mf)
            image = mf.encoded
            t1 = trace.now_ns()
            fm = mf.frame.meta
            trace.event("step_start", step=n, intent_version=intent.version,
                        speculative=not intent.is_final, text=intent.text)
            # capture stages ran in the background when the frame was accepted
            trace.event("step_capture", step=n, frame_id=mf.frame.frame_id, n_elements=len(mf.elements),
                        grab_ms=fm.get("grab_ms"), marks_ms=fm.get("marks_ms"),
                        render_ms=fm.get("render_ms"), encode_ms=fm.get("encode_ms"),
                        ms=round(sum(fm.get(k) or 0 for k in ("grab_ms", "marks_ms", "render_ms", "encode_ms")), 2),
                        frame_age_ms=_ms(mf.frame.t_ns, t1), prepare_on_path_ms=_ms(t0, t1))
            st.counters.frames_sent += 1
            self._step_exec[n] = {"ms": 0.0, "results": [], "t_open": t0}

            st.intent_changed.clear()
            self._last_stream_version = intent.version
            st.stream_opened(n)
            task = asyncio.create_task(self._stream(n, mf, image, intent.text, intent.version))
            st.inflight = task
            changed = asyncio.create_task(st.intent_changed.wait())
            outcome = "complete"
            try:
                done, _ = await asyncio.wait({task, changed}, return_when=asyncio.FIRST_COMPLETED)
                if task not in done:
                    # intent version moved: cancel the stream mid-generation
                    task.cancel()
                    outcome = "cancelled_intent"
                    await asyncio.gather(task, return_exceptions=True)
                elif task.exception() is not None:
                    e = task.exception()
                    outcome = f"error: {type(e).__name__}"
                    self._finish("error", f"{type(e).__name__}: {e}"[:300])
                elif n in self._cancelled_streams:
                    outcome = "cancelled_stale"
            except asyncio.CancelledError:
                outcome = "cancelled_run_end"
                raise
            finally:
                changed.cancel()
                if not task.done():
                    task.cancel()  # run ended mid-stream: close the HTTP stream too
                    await asyncio.gather(task, return_exceptions=True)
                st.inflight = None
                st.stream_closed(n, outcome)
            trace.event("step_model", step=n, ms=_ms(t1, trace.now_ns()), outcome=outcome,
                        commands=[])  # commands are traced as cmd_queued
            if self._stream_no >= max_calls and not self._finished.is_set():
                await st.actions.join()  # let the last plan finish executing
                self._finish("max_steps")
                return

    async def execute(self) -> None:
        st = self.state
        while not self._finished.is_set():
            q = await st.actions.get()
            try:
                await self._execute_one(q)
            finally:
                st.actions.task_done()

    async def _execute_one(self, q: QueuedCommand) -> None:
        st = self.state
        rec = self._step_exec.setdefault(q.stream, {"ms": 0.0, "results": [], "t_open": trace.now_ns()})
        if self._finished.is_set():
            return
        held_ns = await self._hold_until_final(q)
        if self._finished.is_set():
            return
        if q.intent_version != st.intent.version:
            st.counters.version_drops += 1
            trace.event("exec_drop", action=q.cmd.action, step=q.stream,
                        reason=f"old_intent: v{q.intent_version} < v{st.intent.version}")
            rec["results"].append({"action": q.cmd.action, "status": "dropped", "reason": "old_intent"})
            return
        if q.stream in self._cancelled_streams:
            trace.event("exec_drop", action=q.cmd.action, step=q.stream, reason="stale: stream re-planned")
            rec["results"].append({"action": q.cmd.action, "status": "dropped", "reason": "stream_replanned"})
            return
        t0 = trace.now_ns()
        current = st.latest or q.seen
        if q.cmd.action in ("click", "double_click"):
            # The change gate is tuned to save model calls and misses small local
            # changes (one button moving), so the slot can lag the screen. Clicks
            # are checked against a fresh view of the window, never the slot.
            current = await self._in_pool(self._fresh_view)
            st.latest = current
            rec["refresh_ms"] = rec.get("refresh_ms", 0.0) + _ms(t0, trace.now_ns())
        if not st.intent.is_final and is_irreversible(q.cmd, q.seen):
            # cannot happen after _hold_until_final; kept as the last line of defence
            trace.event("exec_drop", action=q.cmd.action, step=q.stream, reason="irreversible_before_final")
            rec["results"].append({"action": q.cmd.action, "status": "dropped", "reason": "irreversible_before_final"})
            return
        # time spent waiting for the speaker does not age the command
        r = self.executor.execute(q.cmd, q.seen, current, now_ns=trace.now_ns() - held_ns)
        rec["ms"] += _ms(t0, trace.now_ns())
        rec["results"].append({"action": q.cmd.action, "status": r.status, "reason": r.reason})
        if r.status == "fired":
            st.counters.fired += 1
            if self._first_action_ms is None:
                self._t_first_ns = trace.now_ns()
                t0 = self._t_final if self._voice else self._t_run
                self._first_action_ms = _ms(t0, self._t_first_ns) if t0 else None
                trace.event("first_action", step=q.stream, action=q.cmd.action,
                            latency_ms=self._first_action_ms,
                            clock="stt_final" if self._voice else "run_start",
                            eou_latency_ms=_ms(self._t_eou, self._t_first_ns) if self._t_eou else None)
            if self.stop_check is not None:
                ok = await asyncio.get_running_loop().run_in_executor(None, self.stop_check)
                if ok:
                    self._finish("stop_check")
        elif r.status == "done":
            st.clear_intent()  # idle until a new instruction
            self._finish("done")
        elif r.status == "dropped":
            if r.stale:
                st.counters.stale_drops += 1
            # the rest of this plan was made on the same view: re-plan from the newest frame
            self._cancelled_streams.add(q.stream)
            trace.event("replan", step=q.stream, reason=r.reason)
            st.state_changed.set()
        self._end_step(q.stream)

    def _needs_final(self, q: QueuedCommand) -> bool:
        if q.cmd.action in READ_ONLY_ACTIONS:
            return False
        if is_irreversible(q.cmd, q.seen):
            return True
        return not self.s.exec_clicks_on_partial

    async def _hold_until_final(self, q: QueuedCommand) -> int:
        """Park a command made on a partial transcript until the transcript is
        final (it then runs if its version is still current) or the version
        moves on (it is then dropped). Returns the time held, in ns."""
        st = self.state
        if st.intent.is_final or not self._needs_final(q):
            return 0
        t0 = trace.now_ns()
        st.counters.held += 1
        trace.event("exec_hold", action=q.cmd.action, step=q.stream, intent_version=q.intent_version,
                    irreversible=is_irreversible(q.cmd, q.seen))
        while (st.intent.version == q.intent_version and not st.intent.is_final
               and not self._finished.is_set()):
            st.intent_settled.clear()
            await st.intent_settled.wait()
        held = trace.now_ns() - t0
        trace.event("exec_release", action=q.cmd.action, step=q.stream, held_ms=round(held / 1e6, 1),
                    intent_version=q.intent_version, current_version=st.intent.version,
                    is_final=st.intent.is_final)
        return held

    async def listen(self, voice: AsyncIterator[SttEvent]) -> None:
        """Feed transcripts into the intent until the first non-empty final."""
        st = self.state
        async for ev in voice:
            if self._finished.is_set():
                return
            if ev.kind == "partial":
                st.set_intent(ev.text, is_final=False)
            elif ev.kind == "eou":
                self._t_eou = ev.t_ns
            elif ev.kind == "final":
                if not normalise(ev.text):
                    trace.event("voice_empty_final")
                    continue
                self._t_final = ev.t_ns
                st.set_intent(ev.text, is_final=True)
                trace.event("voice_final", text=ev.text, intent_version=st.intent.version)
                return

    def _end_step(self, n: int) -> None:
        rec = self._step_exec.get(n)
        if rec is None:
            return
        trace.event("step_execute", step=n, ms=round(rec["ms"], 2),
                    refresh_ms=round(rec.get("refresh_ms", 0.0), 2),
                    results=list(rec["results"]))
        trace.event("step_end", step=n, ms=_ms(rec["t_open"], trace.now_ns()))

    # ------------------------------------------------------------------ run

    async def wait_ready(self, timeout_s: float) -> None:
        """Warm up, start observing, wait until the slot holds a frame with marks."""
        self._grabber = await self._in_pool(self.make_grabber)
        warm = getattr(self.uia, "warm", None)
        if warm is not None:  # first UIA call is slow: pay it here, on the observe thread
            await self._in_pool(warm)
        self._observe_task = asyncio.create_task(self.observe())
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while self.state.latest is None:
            if loop.time() > deadline:
                raise TimeoutError("no frame with element marks before the deadline")
            await asyncio.sleep(0.05)

    async def run(self, instruction: str | None, max_steps: int | None = None,
                  timeout_s: float | None = None,
                  voice: AsyncIterator[SttEvent] | None = None) -> PipelinedResult:
        """Text: ``instruction`` is injected as a final intent. Voice: transcripts
        from ``voice`` drive the intent (``instruction`` is only traced)."""
        max_calls = max_steps or self.s.agent_max_steps
        timeout_s = timeout_s or self.s.pipelined_timeout_s
        if self._grabber is None:
            await self.wait_ready(self.s.page_ready_timeout_s)
        # instruction injection: the benchmark clock starts here
        self._voice = voice is not None
        self._t_run = trace.event("run_start", mode="pipelined", instruction=instruction,
                                  max_steps=max_calls, voice=self._voice)
        tasks = [asyncio.create_task(self.infer(max_calls)), asyncio.create_task(self.execute())]
        if voice is not None:
            tasks.append(asyncio.create_task(self.listen(voice)))
        else:
            self.state.set_intent(instruction, is_final=True)
        try:
            await asyncio.wait_for(self._finished.wait(), timeout_s)
        except asyncio.TimeoutError:
            self._finish("timeout")
        finally:
            self._finished.set()
            self.state.state_changed.set()  # wake infer so it can exit
            for t in [*tasks, self._observe_task]:
                t.cancel()
            await asyncio.gather(*tasks, self._observe_task, return_exceptions=True)
            aclose = getattr(voice, "aclose", None)
            if aclose is not None:
                await aclose()
            close = getattr(self._grabber, "close", None)
            if close:
                await self._in_pool(close)
            self._pool.shutdown(wait=False)
        c = self.state.counters
        total = _ms(self._t_run, trace.now_ns())
        f_lat = _ms(self._t_final, self._t_first_ns) if self._t_final and self._t_first_ns else None
        e_lat = _ms(self._t_eou, self._t_first_ns) if self._t_eou and self._t_first_ns else None
        trace.event("run_end", mode="pipelined", reason=self._reason, model_calls=self._requests,
                    first_action_ms=self._first_action_ms, total_ms=total, error=self._error,
                    max_inflight=c.max_inflight, stale_drops=c.stale_drops,
                    version_drops=c.version_drops, captured=c.captured, accepted=c.accepted,
                    frames_sent=c.frames_sent, held=c.held, voice=self._voice,
                    final_to_first_action_ms=f_lat, eou_to_first_action_ms=e_lat)
        return PipelinedResult(self._reason, self._requests, self._first_action_ms, total,
                               c.max_inflight, c.stale_drops, c.version_drops, self._error,
                               counters=dict(vars(c)), final_to_first_action_ms=f_lat,
                               eou_to_first_action_ms=e_lat)
