"""Quick provider sanity check: a few warm calls with the fixture frame.

Sends the fixture page with "click Button 3" (expected: click mark 7) and
reports image-input success, time to first token, mark accuracy and the
x-ratelimit headers the provider returns.

    python bench/groq_check.py --calls 3 --interval 31
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from rcua import trace  # noqa: E402
from rcua.config import Settings  # noqa: E402
from rcua.model_client import ModelClient  # noqa: E402

FRAME_PATH = ROOT / "tests" / "fixtures" / "page.png"
ELEMENTS = [(1, "textbox", "Name"), (2, "textbox", "Email")] + [
    (4 + i, "button", f"Button {i}") for i in range(1, 13)
]
INSTRUCTION = "click Button 3"
EXPECTED = ("click", {"mark": 7})


async def run(calls: int, interval: float, trace_path: Path) -> list:
    s = Settings()
    trace.configure(str(trace_path))
    frame = cv2.imread(str(FRAME_PATH))
    mc = ModelClient(s)
    results = []
    try:
        await mc.warm()
        for i in range(calls):
            if i:
                await asyncio.sleep(interval)
            try:
                cmds = [c async for c in mc.stream(frame, INSTRUCTION, ELEMENTS)]
                results.append([(c.action, c.args) for c in cmds])
            except Exception as e:  # report, keep going
                results.append(f"ERROR {type(e).__name__}: {e}")
    finally:
        await mc.aclose()
        trace.close()
    print(f"model={s.model_name} base={s.model_base_url} effort={s.model_reasoning_effort}")
    return results


def report(results: list, trace_path: Path) -> None:
    ev = [json.loads(l) for l in trace_path.read_text(encoding="utf-8").splitlines()]
    ttft = [e["ttft_ms"] for e in ev if e["event"] == "first_token"]
    ok = sum(1 for r in results if isinstance(r, list) and r[:1] == [EXPECTED])
    for i, r in enumerate(results, 1):
        print(f"call {i}: {r}")
    if ttft:
        print(f"ttft_ms {ttft}  median={statistics.median(ttft):.0f} "
              f"min={min(ttft):.0f} max={max(ttft):.0f}")
    print(f"mark accuracy {ok}/{len(results)}")
    for e in ev:
        if e["event"] == "http_response" and e.get("ratelimit"):
            print("ratelimit", e["http_version"], e["ratelimit"])
        if e["event"] == "stream_end":
            print("stream_end", {k: e.get(k) for k in
                                 ("outcome", "prompt_tokens", "output_tokens", "total_ms")})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--interval", type=float, default=31.0,
                    help="seconds between calls (Groq free tier: 8,000 tokens/min)")
    ap.add_argument("--trace", type=Path, default=ROOT / "traces" / "groq_check.jsonl")
    a = ap.parse_args()
    a.trace.parent.mkdir(parents=True, exist_ok=True)
    a.trace.unlink(missing_ok=True)
    report(asyncio.run(run(a.calls, a.interval, a.trace)), a.trace)


if __name__ == "__main__":
    main()
