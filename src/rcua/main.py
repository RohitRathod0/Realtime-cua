"""CLI: run one benchmark task with one agent.

    python -m rcua.main --mode sequential --task t1
    python -m rcua.main --mode pipelined --task t5 --voice tests/fixtures/voice_correction.wav
    python -m rcua.main --mode pipelined --task t1 --voice mic

Starts the bench server (unless one is already up), opens the task page in
the dedicated Chrome profile, runs the agent with the task's text
instruction (or, with ``--voice``, with speech: a WAV fixture played as if
from the microphone, or the real microphone), checks success through the
server's ``/state`` and prints a per-step timing breakdown read back from
the trace. Voice runs time first action from the final transcript.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from rcua import trace
from rcua.config import Settings, get_settings

# --------------------------------------------------------------------------- tasks + server


def load_tasks(bench_dir: Path) -> dict[str, dict[str, Any]]:
    return json.loads((bench_dir / "tasks" / "tasks.json").read_text(encoding="utf-8"))


def bench_url(s: Settings, path: str = "") -> str:
    return f"http://{s.bench_host}:{s.bench_port}{path}"


def ensure_server(s: Settings):
    """Use a running bench server, or start bench/server.py in a thread."""
    try:
        httpx.get(bench_url(s, "/state"), timeout=0.5).raise_for_status()
        return None
    except httpx.HTTPError:
        pass
    spec = importlib.util.spec_from_file_location("bench_server", s.bench_dir / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    srv, _ = mod.serve_in_thread(s.bench_host, s.bench_port, s.bench_dir / "tasks")
    return srv


_client: httpx.Client | None = None


def _http() -> httpx.Client:
    """One keep-alive client for harness calls (a new client per call costs ~100s of ms)."""
    global _client
    if _client is None:
        _client = httpx.Client(timeout=2)
    return _client


def bench_state(s: Settings) -> dict[str, Any]:
    return _http().get(bench_url(s, "/state")).json()


def flag_set(s: Settings, flag: str, wait_s: float = 0.5) -> bool:
    """True once ``flag`` is set; polls briefly for the page's fetch to land."""
    deadline = time.monotonic() + wait_s
    while True:
        if bench_state(s)["flags"].get(flag):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def task_success(task: dict[str, Any], state: dict[str, Any]) -> bool:
    """Success flag set and no click on a failure target (e.g. T4's decoy)."""
    clicked = {e.get("target") for e in state["events"] if e.get("action") == "click"}
    return bool(state["flags"].get(task["success_flag"])) and not clicked & set(task.get("fail_targets", []))


# --------------------------------------------------------------------------- trace summary


def step_breakdown(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per step: capture / model / execute timings from the trace."""
    by_req: dict[str, dict[str, Any]] = {}
    for e in events:
        if e["event"] in ("request_sent", "first_token", "stream_end"):
            by_req.setdefault(str(e.get("req")), {}).update(
                {k: v for k, v in e.items() if k not in ("event", "t_ns", "seq")}
            )
    rows: dict[int, dict[str, Any]] = {}
    for e in events:
        n = e.get("step")
        if n is None:
            continue
        row = rows.setdefault(n, {"step": n})
        ev = e["event"]
        if ev == "step_capture":
            row.update(grab_ms=e["grab_ms"], marks_ms=e["marks_ms"], render_ms=e["render_ms"],
                       capture_ms=e["ms"], n_elements=e["n_elements"])
        elif ev == "step_model":
            req = by_req.get(f"s{n}", {})
            row.update(model_ms=e["ms"], encode_ms=req.get("encode_ms"), ttft_ms=req.get("ttft_ms"),
                       stream_ms=req.get("total_ms"), prompt_tokens=req.get("prompt_tokens"),
                       output_tokens=req.get("output_tokens"), commands=e["commands"])
        elif ev == "step_execute":
            row.update(execute_ms=e["ms"], refresh_ms=e["refresh_ms"], results=e["results"])
        elif ev == "step_end":
            row["step_ms"] = e["ms"]
    return [rows[k] for k in sorted(rows)]


def format_breakdown(rows: list[dict[str, Any]]) -> str:
    cols = [("step", "step"), ("elements", "n_elements"), ("grab", "grab_ms"), ("marks", "marks_ms"),
            ("render", "render_ms"), ("capture", "capture_ms"), ("encode", "encode_ms"),
            ("ttft", "ttft_ms"), ("model", "model_ms"), ("execute", "execute_ms"),
            ("step total", "step_ms")]
    def fmt(v):
        if v is None:
            return "-"
        return f"{v:.0f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(k)) for _, k in cols) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- run


def voice_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    """STT and speculation facts of a voice run, from the trace."""
    t0 = next((e["t_ns"] for e in events if e["event"] == "audio_source"), None)
    rel = lambda e: round((e["t_ns"] - t0) / 1e6) if t0 is not None else None  # noqa: E731
    partials = [(rel(e), e["audio_ms"], e["compute_ms"], e["text"]) for e in events
                if e["event"] == "stt_partial"]
    final = next((e for e in events if e["event"] == "stt_final"), None)
    eou = next((e for e in events if e["event"] == "stt_eou"), None)
    closes = [e for e in events if e["event"] == "stream_close"]
    starts = [e for e in events if e["event"] == "step_start"]
    first = next((e for e in events if e["event"] == "first_action"), None)
    return {
        "partials": partials,
        "eou_ms": rel(eou) if eou else None,
        "final_ms": rel(final) if final else None,
        "final_text": final["text"] if final else None,
        "final_compute_ms": final["compute_ms"] if final else None,
        "final_reused_partial": final.get("reused_partial") if final else None,
        "streams_started": len(starts),
        "speculative_streams": sum(1 for e in starts if e.get("speculative")),
        "streams_cancelled": sum(1 for e in closes if str(e["outcome"]).startswith("cancelled_intent")),
        "intent_versions": [(e["version"], e["text"], e["is_final"]) for e in events
                            if e["event"] == "intent_version"],
        "held": sum(1 for e in events if e["event"] == "exec_hold"),
        "version_drops": sum(1 for e in events if e["event"] == "exec_drop"
                             and str(e.get("reason", "")).startswith("old_intent")),
        "final_to_first_action_ms": first.get("latency_ms") if first else None,
        "eou_to_first_action_ms": first.get("eou_latency_ms") if first else None,
    }


class Voice:
    """Local streaming STT over a WAV fixture (paced like a mic) or the mic."""

    def __init__(self, spec: str, s: Settings) -> None:
        from rcua.stt import WhisperTranscriber

        self.spec, self.s = spec, s
        self.transcriber = WhisperTranscriber(s)
        self._task: asyncio.Task | None = None

    async def warm(self) -> None:
        await asyncio.get_running_loop().run_in_executor(None, self.transcriber.warm)

    def start(self):
        """Start listening; returns an async iterator of SttEvent."""
        from rcua.stt import SileroVAD, StreamingSTT, mic_source, wav_source

        q: asyncio.Queue = asyncio.Queue()
        stt = StreamingSTT(self.transcriber, SileroVAD(), q.put_nowait, self.s)
        src = mic_source() if self.spec == "mic" else wav_source(self.spec, realtime=True)
        self._task = asyncio.create_task(stt.run(src))

        async def events():
            while True:
                yield await q.get()

        return events()

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)


async def first_final(events) -> str:
    """The first non-empty final transcript (sequential mode waits for it)."""
    from rcua.intent import normalise

    async for ev in events:
        if ev.kind == "final" and normalise(ev.text):
            trace.event("voice_final", text=ev.text)
            return ev.text
    raise RuntimeError("audio ended without speech")


def inflight_from_trace(events: list[dict[str, Any]]) -> int:
    """Most model requests open at once, from request_sent / stream_end pairs."""
    level = peak = 0
    for e in sorted((e for e in events if e["event"] in ("request_sent", "stream_end")),
                    key=lambda e: e["t_ns"]):
        level += 1 if e["event"] == "request_sent" else -1
        peak = max(peak, level)
    return peak


async def run_task(task_id: str, mode: str, s: Settings, keep_open: bool = False,
                   max_steps: int | None = None, voice: str | None = None) -> dict[str, Any]:
    from rcua import capture
    from rcua.agent_pipelined import PipelinedAgent
    from rcua.agent_sequential import SequentialAgent
    from rcua.executor import Executor, Win32Backend, WindowGuard
    from rcua.marks import UIAMarker
    from rcua.model_client import ModelClient

    task = load_tasks(s.bench_dir)[task_id]
    capture.set_dpi_aware()
    listener = Voice(voice, s) if voice else None
    if listener is not None:
        await listener.warm()  # load whisper before the page opens (~17 s cold)
    ensure_server(s)
    _http().post(bench_url(s, "/reset"), json={"task": task_id})

    capture.launch_chrome(s, url=bench_url(s, f"/tasks/{task['page']}"))
    hwnd = capture.find_chrome_window(title_contains=task["title"], timeout_s=s.window_find_timeout_s)
    guard = WindowGuard(hwnd)
    guard.ensure_foreground()
    uia = UIAMarker(hwnd, s)
    model = ModelClient(s)
    shift_ms = task.get("shift_on_first_request_ms")

    def on_request(step: int) -> None:
        # moving-target tasks: the page moves its target N ms after the first frame is sent
        if shift_ms is not None and step == 1:
            r = _http().post(bench_url(s, "/control"), json={"shift_in_ms": shift_ms}).json()
            trace.event("target_shift_scheduled", in_ms=shift_ms, shift_at=r["shift_at"])

    stop = lambda: flag_set(s, task["success_flag"])  # noqa: E731
    executor = Executor(guard, Win32Backend(), s)
    cap = None
    try:
        if mode == "sequential":
            cap = capture.WindowCapture.for_hwnd(hwnd)
            deadline = time.monotonic() + s.page_ready_timeout_s
            while not uia.elements(cap.grab()):  # page ready: UIA sees its elements
                if time.monotonic() > deadline:
                    raise TimeoutError("task page never appeared in UI Automation")
                time.sleep(0.2)
            await model.warm()
            agent = SequentialAgent(cap.grab, uia, model, executor, s, stop_check=stop,
                                    on_model_request=on_request)
            instruction = task["instruction"]
            if listener is not None:  # sequential: act only on the final transcript
                instruction = await first_final(listener.start())
            result = await agent.run(instruction, max_steps or task.get("max_steps"))
        else:
            agent = PipelinedAgent(lambda: capture.WindowCapture.for_hwnd(hwnd), uia, model, executor, s,
                                   stop_check=stop, on_model_request=on_request)
            await agent.wait_ready(s.page_ready_timeout_s)
            await model.warm()
            result = await agent.run(task["instruction"], max_steps or task.get("max_steps"),
                                     voice=listener.start() if listener is not None else None)
        time.sleep(0.3)  # let the page's last fetch land
        state = bench_state(s)
        success = task_success(task, state)
        trace.event("task_result", task=task_id, mode=mode, success=success, reason=result.reason,
                    flags=state["flags"], clicks=[e.get("target") for e in state["events"]
                                                  if e.get("action") == "click"])
        return {"task": task_id, "mode": mode, "success": success, "result": result, "state": state}
    finally:
        if listener is not None:
            await listener.stop()
        await model.aclose()
        if cap is not None:
            cap.close()
        if not keep_open:
            ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one benchmark task with one agent.")
    ap.add_argument("--mode", choices=["sequential", "pipelined"], required=True)
    ap.add_argument("--task", required=True, help="task id from bench/tasks/tasks.json, e.g. t1")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--keep-open", action="store_true", help="leave the Chrome window open")
    ap.add_argument("--trace", type=Path, default=None)
    ap.add_argument("--voice", default=None, metavar="WAV|mic",
                    help="speak the instruction: a 16 kHz mono WAV played as if from the mic, or 'mic'")
    a = ap.parse_args(argv)
    if a.voice and a.voice != "mic" and not Path(a.voice).is_file():
        ap.error(f"no such WAV: {a.voice}")

    s = get_settings()
    if a.task not in load_tasks(s.bench_dir):
        ap.error(f"unknown task {a.task!r}")
    path = a.trace or Path("traces") / f"{a.mode}_{a.task}_{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    trace.configure(path)
    try:
        out = asyncio.run(run_task(a.task, a.mode, s, a.keep_open, a.max_steps, a.voice))
    finally:
        trace.close()

    events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    r = out["result"]
    print(format_breakdown(step_breakdown(events)))
    print(f"\ntask={a.task} mode={a.mode} success={out['success']} reason={r.reason} "
          f"model_calls={r.model_calls} first_action_ms={r.first_action_ms} total_ms={r.total_ms}")
    print(f"events={[(e.get('action'), e.get('target')) for e in out['state']['events']]}")
    drops = [e for e in events if e["event"] == "exec_drop"]
    print(f"stale_drops={sum(1 for e in drops if str(e.get('reason', '')).startswith('stale'))} "
          f"drops={[e.get('reason') for e in drops]}")
    opened = [e["inflight"] for e in events if e["event"] == "stream_open"]
    print(f"max_inflight_requests={inflight_from_trace(events)}"
          + (f" max_inflight_streams={max(opened)}" if opened else ""))
    if a.voice:
        for k, v in voice_summary(events).items():
            print(f"voice.{k}={v}")
    if r.error:
        print(f"error={r.error}")
    print(f"trace={path}")
    return 0 if out["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
