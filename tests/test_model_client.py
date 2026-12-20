import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rcua import trace
from rcua.config import Settings
from rcua.model_client import ModelClient, _chunk_text, encode_frame
from rcua.prompt import SYSTEM_PROMPT

FIX = Path(__file__).parent / "fixtures"
FRAME = cv2.imread(str(FIX / "page.png"))
ELEMENTS = [(1, "textbox", "Name"), (2, "textbox", "Email")] + [
    (4 + i, "button", f"Button {i}") for i in range(1, 13)
]


# ------------------------------------------------------------------ fakes


def chunk(text="", thought=False, usage=None):
    part = SimpleNamespace(text=text, thought=thought)
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
        usage_metadata=usage,
    )


class FakeModels:
    """Mimics client.aio.models: records calls, streams scripted chunks."""

    def __init__(self, script):
        self.script = script  # list of (delay_s, chunk)
        self.calls = []
        self.closed = 0
        self.produced = 0

    async def generate_content_stream(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})

        async def gen():
            try:
                for delay, ch in self.script:
                    await asyncio.sleep(delay)
                    self.produced += 1
                    yield ch
            finally:
                self.closed += 1  # what the real SDK does: response.aclose()

        return gen()

    async def get(self, *, model):
        return SimpleNamespace(name=model)


def fake_client(script):
    models = FakeModels(script)
    return SimpleNamespace(aio=SimpleNamespace(models=models)), models


USAGE = SimpleNamespace(prompt_token_count=1980, cached_content_token_count=1024,
                        candidates_token_count=40, thoughts_token_count=0)


@pytest.fixture
def settings():
    return Settings(_env_file=None, gemini_api_key="unused")


@pytest.fixture
def trace_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    trace.configure(p)
    yield p
    trace.close()


def read_events(path):
    trace.close()
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


# ------------------------------------------------------------------ streaming + trace


async def test_stream_yields_commands_and_traces_lifecycle(settings, trace_file):
    client, models = fake_client([
        (0.01, chunk('{"action":"click","mark":1}\n{"action":"ty')),
        (0.01, chunk('pe","text":"Asha"}\n{"action":"done"}', usage=USAGE)),
    ])
    mc = ModelClient(settings, genai_client=client)
    cmds = [c async for c in mc.stream(FRAME, "type Asha in name", ELEMENTS)]
    assert [(c.action, c.args) for c in cmds] == [
        ("click", {"mark": 1}), ("type", {"text": "Asha"}), ("done", {})]

    ev = read_events(trace_file)
    names = [e["event"] for e in ev]
    assert names == ["request_sent", "first_token", "command_complete", "command_complete",
                     "command_complete", "stream_end"]
    sent, first, *_, end = ev
    assert first["ttft_ms"] > 0 and first["t_ns"] > sent["t_ns"]
    assert end["outcome"] == "complete" and end["commands"] == 3
    assert end["cache_hit"] is True and end["cached_tokens"] == 1024
    assert end["prompt_tokens"] == 1980 and end["output_tokens"] == 40
    assert models.closed == 1


async def test_cache_miss_is_logged(settings, trace_file):
    usage = SimpleNamespace(prompt_token_count=1980, cached_content_token_count=None,
                            candidates_token_count=5, thoughts_token_count=None)
    client, _ = fake_client([(0, chunk('{"action":"done"}', usage=usage))])
    [c async for c in ModelClient(settings, genai_client=client).stream(FRAME, "x")]
    end = read_events(trace_file)[-1]
    assert end["event"] == "stream_end" and end["cache_hit"] is False and end["cached_tokens"] == 0


async def test_command_is_yielded_before_the_stream_finishes(settings, trace_file):
    client, models = fake_client([
        (0.0, chunk('{"action":"click","mark":5}')),
        (0.5, chunk('\n{"action":"done"}')),
    ])
    gen = ModelClient(settings, genai_client=client).stream(FRAME, "click 5", ELEMENTS)
    t0 = time.perf_counter()
    first = await gen.__anext__()
    assert first.action == "click"
    assert time.perf_counter() - t0 < 0.3 and models.produced == 1  # second chunk not yet produced
    await gen.aclose()


async def test_request_uses_fixed_prefix_and_config(settings, trace_file):
    client, models = fake_client([(0, chunk('{"action":"done"}'))])
    mc = ModelClient(settings, genai_client=client)
    for instr in ("click Button 3", "open the profile page"):
        [c async for c in mc.stream(FRAME, instr, ELEMENTS)]
    a, b = models.calls
    assert a["config"] is b["config"]  # identical static prefix on every call
    assert a["config"].system_instruction == SYSTEM_PROMPT
    assert a["config"].thinking_config.thinking_level.value == settings.model_thinking_level
    assert a["config"].temperature == 0.0
    assert a["model"] == settings.model_name
    parts = a["contents"][0].parts
    assert parts[0].inline_data.mime_type == "image/jpeg"  # image after the static prefix
    assert "INSTRUCTION: click Button 3" in parts[1].text


async def test_thought_parts_are_not_parsed(settings, trace_file):
    client, _ = fake_client([
        (0, chunk('{"action":"click","mark":99}', thought=True)),
        (0, chunk('{"action":"done"}')),
    ])
    cmds = [c async for c in ModelClient(settings, genai_client=client).stream(FRAME, "x")]
    assert [c.action for c in cmds] == ["done"]


# ------------------------------------------------------------------ cancellation


async def test_cancel_mid_stream(settings, trace_file):
    client, models = fake_client(
        [(0.0, chunk('{"action":"click","mark":1}\n'))] + [(0.2, chunk('{"action":"wait","ms":1}\n'))] * 20
    )
    mc = ModelClient(settings, genai_client=client)
    got = []
    first_cmd = asyncio.Event()

    async def consume():
        async for c in mc.stream(FRAME, "click", ELEMENTS):
            got.append(c)
            first_cmd.set()

    task = asyncio.create_task(consume())
    await first_cmd.wait()
    t0 = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    cancel_ms = (time.perf_counter() - t0) * 1000

    assert cancel_ms < 50
    assert len(got) == 1 and models.produced < 20
    assert models.closed == 1  # underlying response closed
    end = read_events(trace_file)[-1]
    assert end["event"] == "stream_end" and end["outcome"] == "cancelled" and end["commands"] == 1


async def test_consumer_break_closes_stream(settings, trace_file):
    client, models = fake_client([(0, chunk('{"action":"click","mark":1}'))] + [(0.05, chunk(" "))] * 5)
    gen = ModelClient(settings, genai_client=client).stream(FRAME, "x")
    async for _ in gen:
        break
    await gen.aclose()
    assert models.closed == 1
    assert read_events(trace_file)[-1]["outcome"] == "closed"


async def test_error_is_traced_and_raised(settings, trace_file):
    class Boom:
        async def generate_content_stream(self, **kw):
            raise RuntimeError("503 UNAVAILABLE")

    mc = ModelClient(settings, genai_client=SimpleNamespace(aio=SimpleNamespace(models=Boom())))
    with pytest.raises(RuntimeError):
        [c async for c in mc.stream(FRAME, "x")]
    end = read_events(trace_file)[-1]
    assert end["outcome"].startswith("error: RuntimeError: 503")


# ------------------------------------------------------------------ helpers


def test_encode_frame_downscales_bgra_to_jpeg():
    bgra = cv2.cvtColor(cv2.resize(FRAME, (1920, 1200)), cv2.COLOR_BGR2BGRA)
    data, w, h = encode_frame(bgra, 1024, 85)
    assert (w, h) == (1024, 640)
    assert data[:2] == b"\xff\xd8"  # JPEG magic
    assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape == (640, 1024, 3)


def test_chunk_text_handles_empty_chunks():
    assert _chunk_text(SimpleNamespace(candidates=None)) == ""
    assert _chunk_text(SimpleNamespace(candidates=[])) == ""
    assert _chunk_text(chunk("")) == ""


def test_missing_key_is_an_error():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        ModelClient(Settings(_env_file=None, gemini_api_key=""))


# ------------------------------------------------------------------ live (real Gemini)


def live_settings():
    s = Settings()
    if not s.gemini_api_key.get_secret_value():
        pytest.skip("no Gemini key")
    return s


@pytest.mark.live
async def test_live_time_to_first_token(trace_file):
    mc = ModelClient(live_settings())
    try:
        await mc.warm()
        cmds = [c async for c in mc.stream(FRAME, "click Button 3", ELEMENTS)]
    finally:
        await mc.aclose()
    ev = read_events(trace_file)
    ttft = next(e["ttft_ms"] for e in ev if e["event"] == "first_token")
    end = next(e for e in ev if e["event"] == "stream_end")
    https = {e["http_version"] for e in ev if e["event"] == "http_response"}
    print(f"\nmodel={mc.s.model_name} ttft={ttft} ms total={end['total_ms']} ms "
          f"prompt={end['prompt_tokens']} cached={end['cached_tokens']} http={https}")
    assert end["outcome"] == "complete"
    assert https == {"HTTP/2"}
    assert [c.action for c in cmds][:1] == ["click"] and cmds[0].args == {"mark": 7}


@pytest.mark.live
async def test_live_cancel_mid_stream_and_reuse_connection(trace_file):
    mc = ModelClient(live_settings())
    long_task = ("fill every field: name Rohit, email rohit@example.com, phone 9999999999, "
                 "city Pune, then click buttons 1 through 12 in order")
    got = []
    first_cmd = asyncio.Event()

    async def consume():
        async for c in mc.stream(FRAME, long_task, ELEMENTS, request_id="cancel-me"):
            got.append(c)
            first_cmd.set()

    try:
        await mc.warm()
        task = asyncio.create_task(consume())
        await asyncio.wait_for(first_cmd.wait(), timeout=mc.s.model_timeout_s)
        t0 = time.perf_counter()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        cancel_ms = (time.perf_counter() - t0) * 1000
        # the connection survives the cancelled stream
        after = [c async for c in mc.stream(FRAME, "click Button 3", ELEMENTS, request_id="after")]
    finally:
        await mc.aclose()

    ev = read_events(trace_file)
    ends = {e["req"]: e for e in ev if e["event"] == "stream_end"}
    print(f"\ncancelled after {len(got)} command(s), cancel took {cancel_ms:.1f} ms")
    assert ends["cancel-me"]["outcome"] == "cancelled"
    assert ends["cancel-me"]["commands"] < 17  # stopped before the full plan
    assert cancel_ms < 100
    assert ends["after"]["outcome"] == "complete" and after
