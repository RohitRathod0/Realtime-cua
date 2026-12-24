"""Time-to-first-token probe: image size x JPEG quality, same model and prompt.

    python bench/ttft_probe.py [--runs 10]
    python bench/ttft_probe.py --resume --max-minutes 8   # continue an interrupted run

For each setting (long side 1024/768/512 x JPEG quality 85/60) it makes
``--runs`` calls with the live test instruction on tests/fixtures/page.png,
after warm() and one discarded warm-up call. Settings rotate call by call
(round r starts at setting r mod 6), so network drift hits every setting
equally. Calls are paced (--interval) to stay under the requests-per-minute
quota; a 429 is waited out and retried, and counted in rate_limited, since a
quota rejection is not a latency sample.

Pacing: Groq free tier for qwen/qwen3.8-27b allows 7,000 input tokens/min
(429 body; x-ratelimit-limit-tokens reports 8,000) and 100 requests/day
(x-ratelimit-limit-requests). One call is ~2,650 input tokens (image counts
as a fixed 2,048), so at most 2 calls fit in any rolling 60 s window
(3 calls 25 s apart left 326 of 8,000 tokens); default 31 s apart.

Writes:
  bench/ttft_probe_calls.csv  one row per call (raw data, errors included)
  bench/ttft_probe.csv        one row per setting (p50/p95 TTFT, tokens, accuracy)
  bench/traces/ttft_probe.jsonl  the full trace

A call is correct when its first click targets mark 7 ("Button 3").
p95 uses nearest rank: with 10 samples it is the slowest call.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import statistics
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from rcua import trace  # noqa: E402
from rcua.config import get_settings  # noqa: E402
from rcua.model_client import ModelAPIError, ModelClient  # noqa: E402

FRAME_PATH = ROOT / "tests/fixtures/page.png"
INSTRUCTION = "click Button 3"  # same as tests/test_model_client.py live test
ELEMENTS = [(1, "textbox", "Name"), (2, "textbox", "Email")] + [
    (4 + i, "button", f"Button {i}") for i in range(1, 13)
]
CORRECT_MARK = 7
SIZES = (1024, 768, 512)
QUALITIES = (85, 60)
OUT = ROOT / "bench"


def pct(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    v = sorted(values)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)]


def retry_delay_s(err: ModelAPIError, default: float) -> float:
    """Server-suggested wait from a 429's Retry-After header, else ``default``."""
    return err.retry_after_s + 1.0 if err.retry_after_s is not None else default


class QuotaExhausted(RuntimeError):
    """The server asks for a wait longer than --max-retry-wait (e.g. a daily quota)."""


async def call(mc: ModelClient, base, frame, size: int, quality: int, rid: str,
               max_rate_retries: int, backoff_s: float, max_wait_s: float) -> dict:
    """One measured call. A 429 is a quota rejection, not a latency sample:
    wait as the server asks and retry the same setting (counted in rate_limited)."""
    mc.s = base.model_copy(update={"model_image_max_px": size, "model_jpeg_quality": quality})
    cmds, error, attempt = [], "", 0
    while True:
        req = f"{rid}-a{attempt}"
        try:
            cmds = [c async for c in mc.stream(frame, INSTRUCTION, ELEMENTS, request_id=req)]
            break
        except ModelAPIError as e:
            if e.status == 429 and attempt < max_rate_retries:
                wait = retry_delay_s(e, backoff_s)
                if wait > max_wait_s:
                    raise QuotaExhausted(f"server asks to wait {wait:.0f}s: {e}"[:400]) from e
                attempt += 1
                await asyncio.sleep(wait)
                continue
            error = f"{type(e).__name__}: {e}"[:200]
            break
        except Exception as e:  # keep failed calls in the data
            error = f"{type(e).__name__}: {e}"[:200]
            break
    first_click = next((c.args["mark"] for c in cmds if c.action == "click"), None)
    return {"req": req, "size": size, "quality": quality, "rate_limited": attempt,
            "first_click": first_click, "correct": first_click == CORRECT_MARK,
            "commands": " ".join(c.action for c in cmds), "error": error}


def merge_trace(rows: list[dict], trace_path: Path) -> None:
    by_req: dict[str, dict] = {}
    for e in map(json.loads, trace_path.read_text(encoding="utf-8").splitlines()):
        if "req" in e:
            by_req.setdefault(e["req"], {})[e["event"]] = e
    for r in rows:
        ev = by_req.get(r["req"], {})
        r["ttft_ms"] = ev.get("first_token", {}).get("ttft_ms")
        r["total_ms"] = ev.get("stream_end", {}).get("total_ms")
        r["input_tokens"] = ev.get("stream_end", {}).get("prompt_tokens")
        r["output_tokens"] = ev.get("stream_end", {}).get("output_tokens")
        r["image_bytes"] = ev.get("request_sent", {}).get("image_bytes")
        r["image_w"] = ev.get("request_sent", {}).get("w")
        r["image_h"] = ev.get("request_sent", {}).get("h")


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for size, q in product(SIZES, QUALITIES):
        rs = [r for r in rows if r["size"] == size and r["quality"] == q]
        ok = [r for r in rs if not r["error"] and r["ttft_ms"] is not None]
        ttft = [r["ttft_ms"] for r in ok]
        toks = [r["input_tokens"] for r in ok if r["input_tokens"] is not None]
        out.append({
            "size": size, "quality": q, "calls": len(rs), "errors": len(rs) - len(ok),
            "rate_limited": sum(r["rate_limited"] for r in rs),
            "ttft_p50_ms": round(statistics.median(ttft), 1) if ttft else None,
            "ttft_p95_ms": round(pct(ttft, 95), 1) if ttft else None,
            "total_p50_ms": round(statistics.median([r["total_ms"] for r in ok]), 1) if ok else None,
            "input_tokens": round(statistics.median(toks)) if toks else None,
            "image_kb": round(statistics.median([r["image_bytes"] for r in rs if r["image_bytes"]]) / 1024, 1)
            if any(r["image_bytes"] for r in rs) else None,
            "correct": sum(r["correct"] for r in ok), "accuracy": f"{sum(r['correct'] for r in ok)}/{len(ok)}",
        })
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def print_table(summary: list[dict], model: str) -> None:
    cols = ["size", "quality", "ttft_p50_ms", "ttft_p95_ms", "total_p50_ms", "input_tokens",
            "image_kb", "accuracy", "errors", "rate_limited"]
    widths = [max(len(c), *(len(str(s[c])) for s in summary)) for c in cols]
    print(f"\nmodel: {model}")
    print("  ".join(c.rjust(w) for c, w in zip(cols, widths)))
    for s in summary:
        print("  ".join(str(s[c]).rjust(w) for c, w in zip(cols, widths)))


CALL_FIELDS = ["key", "req", "size", "quality", "round", "rate_limited", "first_click", "correct",
               "commands", "error", "ttft_ms", "total_ms", "input_tokens", "output_tokens",
               "image_bytes", "image_w", "image_h"]
_INT = {"size", "quality", "round", "rate_limited", "first_click", "input_tokens", "output_tokens",
        "image_bytes", "image_w", "image_h"}
_FLOAT = {"ttft_ms", "total_ms"}


def load_calls(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in _INT | _FLOAT:
                r[k] = None if r[k] in ("", None) else (int(r[k]) if k in _INT else float(r[k]))
            r["correct"] = r["correct"] == "True"
            rows.append(r)
    return rows


def append_call(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CALL_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


async def main(runs: int, interval_s: float, max_rate_retries: int, backoff_s: float,
               resume: bool, max_minutes: float, max_wait_s: float, report_only: bool) -> None:
    base = get_settings()
    frame = cv2.imread(str(FRAME_PATH))
    settings = list(product(SIZES, QUALITIES))
    calls_path = OUT / "ttft_probe_calls.csv"
    trace_path = OUT / "traces/ttft_probe.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    if not (resume or report_only):
        trace_path.write_text("")
        calls_path.unlink(missing_ok=True)
    rows = load_calls(calls_path)
    done = {r["key"] for r in rows}
    todo = []
    for r in range(runs):
        order = settings[r % len(settings):] + settings[: r % len(settings)]
        todo += [(r, size, q) for size, q in order if f"{size}-q{q}-r{r}" not in done]
    print(f"{len(done)} calls already recorded, {len(todo)} to go", flush=True)

    deadline = time.monotonic() + max_minutes * 60
    kw = dict(max_rate_retries=max_rate_retries, backoff_s=backoff_s, max_wait_s=max_wait_s)
    if todo and not report_only:
        trace.configure(trace_path)  # appends
        mc = ModelClient(base)
        try:
            await mc.warm()
            await call(mc, base, frame, *settings[0], rid=f"warmup-{int(time.time())}", **kw)  # discarded
            for r, size, q in todo:
                if time.monotonic() > deadline:
                    print("time budget reached; rerun with --resume to continue", flush=True)
                    break
                await asyncio.sleep(interval_s)  # stay under the requests-per-minute quota
                key = f"{size}-q{q}-r{r}"
                row = await call(mc, base, frame, size, q, rid=f"{key}-{int(time.time())}", **kw)
                row.update(key=key, round=r)
                merge_trace([row], trace_path)
                append_call(calls_path, row)  # saved now, so an interrupted run loses nothing
                rows.append(row)
                print(f"round {r + 1}/{runs}  {size:>4}px q{q}  first_click={row['first_click']}"
                      f"  ttft={row['ttft_ms']}"
                      + (f"  429x{row['rate_limited']}" if row["rate_limited"] else "")
                      + (f"  ERROR {row['error'][:60]}" if row["error"] else ""), flush=True)
        except QuotaExhausted as e:
            print(f"stopping: {e}\nrerun with --resume once the quota resets", flush=True)
        finally:
            await mc.aclose()
            trace.close()

    summary = summarise(rows)
    write_csv(OUT / "ttft_probe.csv", summary)
    print_table(summary, base.model_name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=10, help="calls per setting")
    ap.add_argument("--interval", type=float, default=31.0, help="seconds between calls (<= 2 calls per rolling minute)")
    ap.add_argument("--max-rate-retries", type=int, default=8, help="429 retries per call")
    ap.add_argument("--backoff", type=float, default=15.0, help="429 wait when the server gives none")
    ap.add_argument("--resume", action="store_true", help="keep recorded calls, run only the missing ones")
    ap.add_argument("--max-minutes", type=float, default=float("inf"), help="stop cleanly after this long")
    ap.add_argument("--max-retry-wait", type=float, default=120.0,
                    help="stop instead of waiting longer than this on a 429 (daily quota)")
    ap.add_argument("--report-only", action="store_true", help="summarise recorded calls, make no calls")
    a = ap.parse_args()
    asyncio.run(main(a.runs, a.interval, a.max_rate_retries, a.backoff, a.resume, a.max_minutes,
                     a.max_retry_wait, a.report_only))
