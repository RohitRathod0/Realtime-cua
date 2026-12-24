import asyncio
import base64
import json
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from rcua import trace
from rcua.config import Settings
from rcua.model_client import ModelAPIError, ModelClient, encode_frame
from rcua.prompt import SYSTEM_PROMPT

FIX = Path(__file__).parent / "fixtures"
FRAME = cv2.imread(str(FIX / "page.png"))
ELEMENTS = [(1, "textbox", "Name"), (2, "textbox", "Email")] + [
    (4 + i, "button", f"Button {i}") for i in range(1, 13)
]


# ------------------------------------------------------------------ fake SSE server


def sse(content=None, reasoning=None, usage=None) -> bytes:
    delta = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning"] = reasoning
    event = {"choices": [{"index": 0, "delta": delta}] if delta else []}
    if usage is not None:
        event["usage"] = usage
    return f"data: {json.dumps(event)}\n\n".encode()


DONE = b"data: [DONE]\n\n"


class ScriptedStream(httpx.AsyncByteStream):
    """Response body that yields scripted SSE bytes with delays; records close."""

    def __init__(self, script):
        self.script = script  # list of (delay_s, bytes)
        self.produced = 0
        self.closed = False

    async def __aiter__(self):
        for delay, data in self.script:
            await asyncio.sleep(delay)
            self.produced += 1
            yield data

    async def aclose(self):
        self.closed = True


class FakeAPI:
    def __init__(self, script=(), status=200, body=b"", headers=None):
        self.script, self.status, self.body, self.headers = list(script), status, body, headers or {}
        self.requests: list[dict] = []
        self.streams: list[ScriptedStream] = []

    async def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        self.requests.append({"headers": dict(request.headers), "json": json.loads(request.content)})
        if self.status != 200:
            return httpx.Response(self.status, content=self.body, headers=self.headers)
        s = ScriptedStream(self.script)
        self.streams.append(s)
        return httpx.Response(200, stream=s, headers={"content-type": "text/event-stream"})


def client(api: FakeAPI, **overrides) -> ModelClient:
    s = Settings(_env_file=None, groq_api_key="test-key", **overrides)
    return ModelClient(s, transport=httpx.MockTransport(api.handler))


USAGE = {"prompt_tokens": 1900, "completion_tokens": 40,
         "prompt_tokens_details": {"cached_tokens": 1024},
         "completion_tokens_details": {"reasoning_tokens": 0}}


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


async def test_stream_yields_commands_and_traces_lifecycle(trace_file):
    api = FakeAPI([
        (0.01, sse(content="")),  # role-only / empty delta
        (0.01, sse(content='{"action":"click","mark":1}\n{"action":"ty')),
        (0.01, sse(content='pe","text":"Asha"}\n{"action":"done"}')),
        (0.0, sse(usage=USAGE)),
        (0.0, DONE),
    ])
    mc = client(api)
    cmds = [c async for c in mc.stream(FRAME, "type Asha in name", ELEMENTS)]
    await mc.aclose()
    assert [(c.action, c.args) for c in cmds] == [
        ("click", {"mark": 1}), ("type", {"text": "Asha"}), ("done", {})]

    ev = read_events(trace_file)
    assert [e["event"] for e in ev] == ["request_sent", "http_response", "first_token",
                                         "command_complete", "command_complete", "command_complete",
                                         "stream_end"]
    sent, resp, first, *_, end = ev
    assert resp["status"] == 200
    assert first["ttft_ms"] > 0 and first["t_ns"] > sent["t_ns"]
    assert end["outcome"] == "complete" and end["commands"] == 3
    assert end["prompt_tokens"] == 1900 and end["output_tokens"] == 40
    assert end["cached_tokens"] == 1024 and end["cache_hit"] is True
    assert api.streams[0].closed


async def test_cache_hit_is_null_when_api_does_not_report_it(trace_file):
    api = FakeAPI([(0, sse(content='{"action":"done"}')),
                   (0, sse(usage={"prompt_tokens": 10, "completion_tokens": 3})), (0, DONE)])
    mc = client(api)
    [c async for c in mc.stream(FRAME, "x")]
    await mc.aclose()
    end = read_events(trace_file)[-1]
    assert end["cache_hit"] is None and end["cached_tokens"] is None and end["prompt_tokens"] == 10


async def test_reasoning_text_is_not_parsed_or_counted_as_first_token(trace_file):
    api = FakeAPI([
        (0.05, sse(reasoning='thinking about {"action":"click","mark":99}')),
        (0.05, sse(content='{"action":"done"}')), (0, DONE),
    ])
    mc = client(api)
    cmds = [c async for c in mc.stream(FRAME, "x")]
    await mc.aclose()
    assert [c.action for c in cmds] == ["done"]
    first = next(e for e in read_events(trace_file) if e["event"] == "first_token")
    assert first["ttft_ms"] >= 90  # timed at the answer text, not the reasoning


async def test_command_is_yielded_before_the_stream_finishes(trace_file):
    api = FakeAPI([(0.0, sse(content='{"action":"click","mark":5}')),
                   (0.5, sse(content='\n{"action":"done"}')), (0, DONE)])
    mc = client(api)
    gen = mc.stream(FRAME, "click 5", ELEMENTS)
    t0 = time.perf_counter()
    first = await gen.__anext__()
    assert first.action == "click"
    assert time.perf_counter() - t0 < 0.3 and api.streams[0].produced == 1
    await gen.aclose()
    await mc.aclose()


async def test_request_body_static_prefix_and_settings(trace_file):
    api = FakeAPI([(0, sse(content='{"action":"done"}')), (0, DONE)])
    mc = client(api, model_name="vendor/some-vlm", model_max_output_tokens=256)
    for instr in ("click Button 3", "open the profile page"):
        [c async for c in mc.stream(FRAME, instr, ELEMENTS)]
    await mc.aclose()
    a, b = (r["json"] for r in api.requests)
    assert a["messages"][0] == b["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert a["model"] == "vendor/some-vlm" and a["stream"] is True
    assert a["max_tokens"] == 256 and a["temperature"] == 0.0
    assert a["stream_options"] == {"include_usage": True}
    assert a["reasoning_effort"] == "none"
    img, text = a["messages"][1]["content"]
    assert img["image_url"]["url"].startswith("data:image/jpeg;base64,")
    jpeg = base64.b64decode(img["image_url"]["url"].split(",", 1)[1])
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (640, 1024, 3)
    assert "INSTRUCTION: click Button 3" in text["text"]
    assert api.requests[0]["headers"]["authorization"] == "Bearer test-key"


async def test_reasoning_effort_can_be_omitted(trace_file):
    api = FakeAPI([(0, DONE)])
    mc = client(api, model_reasoning_effort=None)
    [c async for c in mc.stream(FRAME, "x")]
    await mc.aclose()
    assert "reasoning_effort" not in api.requests[0]["json"]


async def test_oversize_image_is_refused_before_sending(trace_file):
    api = FakeAPI([(0, DONE)])
    mc = client(api, model_max_request_image_bytes=1000)
    with pytest.raises(ValueError, match="over the provider limit"):
        [c async for c in mc.stream(FRAME, "x")]
    await mc.aclose()
    assert api.requests == []


def test_default_encoding_stays_far_under_groq_image_limit():
    s = Settings(_env_file=None)
    worst = cv2.resize(FRAME, (3840, 2160))  # 4K frame, max quality
    data, *_ = encode_frame(worst, s.model_image_max_px, 100)
    assert len(base64.b64encode(data)) < s.model_max_request_image_bytes / 10


async def test_rate_limit_headers_are_traced(trace_file):
    class Limited(FakeAPI):
        async def handler(self, request):
            r = await super().handler(request)
            r.headers.update({"x-ratelimit-limit-requests": "100", "x-ratelimit-remaining-tokens": "4963"})
            return r

    mc = client(Limited([(0, DONE)]))
    [c async for c in mc.stream(FRAME, "x")]
    await mc.aclose()
    resp = next(e for e in read_events(trace_file) if e["event"] == "http_response")
    assert resp["ratelimit"] == {"limit-requests": "100", "remaining-tokens": "4963"}


async def test_malformed_sse_lines_are_counted_not_fatal(trace_file):
    api = FakeAPI([(0, b": keep-alive\n\n"), (0, b"data: {not json\n\n"),
                   (0, sse(content='{"action":"done"}')), (0, DONE)])
    mc = client(api)
    cmds = [c async for c in mc.stream(FRAME, "x")]
    await mc.aclose()
    assert [c.action for c in cmds] == ["done"]
    assert read_events(trace_file)[-1]["bad_sse"] == 1


# ------------------------------------------------------------------ errors: no retries


async def test_http_error_raises_once_with_retry_after(trace_file):
    api = FakeAPI(status=429, body=b'{"title":"Too Many Requests"}', headers={"retry-after": "7"})
    mc = client(api)
    with pytest.raises(ModelAPIError) as ei:
        [c async for c in mc.stream(FRAME, "x")]
    await mc.aclose()
    assert ei.value.status == 429 and ei.value.retry_after_s == 7.0
    assert len(api.requests) == 1  # no automatic retry
    end = read_events(trace_file)[-1]
    assert end["outcome"].startswith("error: ModelAPIError: HTTP 429")


# ------------------------------------------------------------------ cancellation


async def test_cancel_mid_stream(trace_file):
    api = FakeAPI([(0.0, sse(content='{"action":"click","mark":1}\n'))]
                  + [(0.2, sse(content='{"action":"wait","ms":1}\n'))] * 20 + [(0, DONE)])
    mc = client(api)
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
    await mc.aclose()

    assert cancel_ms < 50
    assert len(got) == 1 and api.streams[0].produced < 20
    assert api.streams[0].closed  # response body closed -> HTTP/2 stream reset
    end = read_events(trace_file)[-1]
    assert end["event"] == "stream_end" and end["outcome"] == "cancelled" and end["commands"] == 1


async def test_consumer_break_closes_stream(trace_file):
    api = FakeAPI([(0, sse(content='{"action":"click","mark":1}'))] + [(0.05, b": ping\n\n")] * 5)
    mc = client(api)
    gen = mc.stream(FRAME, "x")
    async for _ in gen:
        break
    await gen.aclose()
    await mc.aclose()
    assert api.streams[0].closed
    assert read_events(trace_file)[-1]["outcome"] == "closed"


# ------------------------------------------------------------------ helpers


def test_encode_frame_downscales_bgra_to_jpeg():
    bgra = cv2.cvtColor(cv2.resize(FRAME, (1920, 1200)), cv2.COLOR_BGR2BGRA)
    data, w, h = encode_frame(bgra, 1024, 85)
    assert (w, h) == (1024, 640)
    assert data[:2] == b"\xff\xd8"  # JPEG magic


def test_missing_key_is_an_error():
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        ModelClient(Settings(_env_file=None, groq_api_key=""))


async def test_warm_hits_models_endpoint(trace_file):
    mc = client(FakeAPI())
    await mc.warm()
    await mc.aclose()
    assert any(e["event"] == "model_warm" for e in read_events(trace_file))


# ------------------------------------------------------------------ live (real API)


def live_settings():
    s = Settings()
    if not s.groq_api_key.get_secret_value():
        pytest.skip("no Groq key")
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
        waiter = asyncio.create_task(first_cmd.wait())
        await asyncio.wait({task, waiter}, timeout=mc.s.model_timeout_s,
                           return_when=asyncio.FIRST_COMPLETED)
        if task.done():  # failed (e.g. 429) or finished before we could cancel
            waiter.cancel()
            task.result()  # re-raise the real error
            pytest.fail("stream finished before the first command could be cancelled")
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


async def test_on_sent_runs_after_request_sent(trace_file):
    fired = []
    mc = client(FakeAPI())
    cmds = [c async for c in mc.stream(FRAME, "click Button 3", ELEMENTS,
                                       on_sent=lambda: fired.append(trace.event("hook")))]
    await mc.aclose()
    assert len(fired) == 1
    ev = read_events(trace_file)
    names = [e["event"] for e in ev]
    assert names.index("request_sent") + 1 == names.index("hook")  # right after the send
    assert names.index("hook") < names.index("stream_end")


async def test_pre_encoded_image_is_sent_as_is(trace_file):
    from rcua.model_client import EncodedImage

    jpeg, w, h = encode_frame(FRAME, 1024, 85)
    api = FakeAPI()
    mc = client(api)
    _ = [c async for c in mc.stream(EncodedImage(jpeg, w, h), "click Button 3", ELEMENTS)]
    await mc.aclose()
    body = json.dumps(api.requests[0]["json"])
    assert base64.b64encode(jpeg).decode() in body
    sent = next(e for e in read_events(trace_file) if e["event"] == "request_sent")
    assert sent["pre_encoded"] is True and (sent["w"], sent["h"]) == (w, h)
    assert sent["encode_ms"] < 2 and sent["image_bytes"] == len(jpeg)
