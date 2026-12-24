"""CLI: run one benchmark task with one agent.

    python -m rcua.main --mode sequential --task t1

Starts the bench server (unless one is already up), opens the task page in
the dedicated Chrome profile, runs the agent with the task's text
instruction, checks success through the server's ``/state`` and prints a
per-step timing breakdown read back from the trace.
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


def bench_state(s: Settings) -> dict[str, Any]:
    return httpx.get(bench_url(s, "/state"), timeout=2).json()


def flag_set(s: Settings, flag: str, wait_s: float = 0.5) -> bool:
    """True once ``flag`` is set; polls briefly for the page's fetch to land."""
    deadline = time.monotonic() + wait_s
    while True:
        if bench_state(s)["flags"].get(flag):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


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


async def run_task(task_id: str, mode: str, s: Settings, keep_open: bool = False,
                   max_steps: int | None = None) -> dict[str, Any]:
    from rcua import capture
    from rcua.agent_sequential import SequentialAgent
    from rcua.executor import Executor, PynputBackend, WindowGuard
    from rcua.marks import UIAMarker
    from rcua.model_client import ModelClient

    task = load_tasks(s.bench_dir)[task_id]
    capture.set_dpi_aware()
    ensure_server(s)
    httpx.post(bench_url(s, "/reset"), json={"task": task_id}, timeout=2)

    capture.launch_chrome(s, url=bench_url(s, f"/tasks/{task['page']}"))
    hwnd = capture.find_chrome_window(title_contains=task["title"], timeout_s=s.window_find_timeout_s)
    guard = WindowGuard(hwnd)
    guard.ensure_foreground()
    cap = capture.WindowCapture.for_hwnd(hwnd)
    uia = UIAMarker(hwnd, s)
    model = ModelClient(s)
    try:
        # page ready: UI Automation sees its elements
        deadline = time.monotonic() + s.page_ready_timeout_s
        while not uia.elements(cap.grab()):
            if time.monotonic() > deadline:
                raise TimeoutError("task page never appeared in UI Automation")
            time.sleep(0.2)
        await model.warm()

        agent = SequentialAgent(cap.grab, uia, model, Executor(guard, PynputBackend(), s), s,
                                stop_check=lambda: flag_set(s, task["success_flag"]))
        result = await agent.run(task["instruction"], max_steps or task.get("max_steps"))
        state = bench_state(s)
        success = bool(state["flags"].get(task["success_flag"]))
        trace.event("task_result", task=task_id, mode=mode, success=success,
                    reason=result.reason, flags=state["flags"],
                    clicks=[e.get("target") for e in state["events"]])
        return {"task": task_id, "mode": mode, "success": success, "result": result, "state": state}
    finally:
        await model.aclose()
        cap.close()
        if not keep_open:
            ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one benchmark task with one agent.")
    ap.add_argument("--mode", choices=["sequential"], required=True)
    ap.add_argument("--task", required=True, help="task id from bench/tasks/tasks.json, e.g. t1")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--keep-open", action="store_true", help="leave the Chrome window open")
    ap.add_argument("--trace", type=Path, default=None)
    a = ap.parse_args(argv)

    s = get_settings()
    if a.task not in load_tasks(s.bench_dir):
        ap.error(f"unknown task {a.task!r}")
    path = a.trace or Path("traces") / f"{a.mode}_{a.task}_{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    trace.configure(path)
    try:
        out = asyncio.run(run_task(a.task, a.mode, s, a.keep_open, a.max_steps))
    finally:
        trace.close()

    events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    r = out["result"]
    print(format_breakdown(step_breakdown(events)))
    print(f"\ntask={a.task} mode={a.mode} success={out['success']} reason={r.reason} "
          f"model_calls={r.model_calls} first_action_ms={r.first_action_ms} total_ms={r.total_ms}")
    print(f"clicks={[e.get('target') for e in out['state']['events']]}")
    if r.error:
        print(f"error={r.error}")
    print(f"trace={path}")
    return 0 if out["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
