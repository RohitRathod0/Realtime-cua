"""Streaming multimodal model client for an OpenAI-compatible chat API
(Groq: https://api.groq.com/openai/v1).

Transport: plain ``httpx.AsyncClient(http2=True)``, no SDK. All calls share
one warm HTTP/2 connection (``warm()`` opens it before the first real
request). The SSE stream is parsed here; cancelling the task that iterates
``stream()`` exits the ``async with`` around the response, which closes it.
On HTTP/2 that resets only that stream, so the connection stays up for the
next request. There are no automatic retries anywhere: a failed call shows
up in the trace as a failure, not as one very slow request.

Caching: the static prefix (system message with schema and examples) comes
first and is byte-identical on every call, so any provider-side prefix cache
can reuse it. ``stream_end`` logs ``cached_tokens`` / ``cache_hit`` when the
API reports ``usage.prompt_tokens_details.cached_tokens``, otherwise null.

Rate limits: Groq reports them in x-ratelimit-* response headers; they are
logged on every http_response event.

Trace events per request: request_sent, http_response (headers in, with HTTP
version), first_token (first answer text, not reasoning), command_complete
(one per command), stream_end (outcome: complete | cancelled | closed |
error; token counts; cache hit).
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
from dataclasses import dataclass
from typing import Any, AsyncIterator, Iterable, Mapping, Sequence, Callable

import cv2
import httpx
import numpy as np

from rcua import trace
from rcua.capture import downscale
from rcua.config import Settings, get_settings
from rcua.parser import Command, CommandParser
from rcua.prompt import SYSTEM_PROMPT, build_user_text


class ModelAPIError(RuntimeError):
    """Non-200 response from the model API."""

    def __init__(self, status: int, body: str, retry_after_s: float | None = None) -> None:
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body
        self.retry_after_s = retry_after_s


def encode_frame(img: np.ndarray, max_px: int, quality: int) -> tuple[bytes, int, int]:
    """Downscale to ``max_px`` long side and JPEG-encode. Returns (bytes, w, h)."""
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    img = downscale(img, max_px)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encode failed")
    h, w = img.shape[:2]
    return buf.tobytes(), w, h


@dataclass(frozen=True)
class EncodedImage:
    """A frame already downscaled and JPEG-encoded (e.g. ahead of time by observe)."""

    jpeg: bytes
    w: int
    h: int


def _ms(t0: int, t1: int) -> float:
    return round((t1 - t0) / 1e6, 2)


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return float(resp.headers["retry-after"])
    except (KeyError, ValueError):
        return None


class ModelClient:
    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.s = settings or get_settings()
        key = self.s.groq_api_key.get_secret_value()
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")
        self._http = httpx.AsyncClient(
            base_url=self.s.model_base_url,
            http2=True,
            transport=transport,  # tests inject httpx.MockTransport
            timeout=httpx.Timeout(self.s.model_timeout_s),
            headers={"Authorization": f"Bearer {key}", "Accept": "text/event-stream"},
            event_hooks={"response": [self._on_response]},
        )
        self.system_message = {"role": "system", "content": SYSTEM_PROMPT}  # static prefix
        self._ids = itertools.count(1)

    @staticmethod
    async def _on_response(response: httpx.Response) -> None:
        limits = {k[len("x-ratelimit-"):]: v for k, v in response.headers.items()
                  if k.startswith("x-ratelimit-")}
        trace.event("http_response", http_version=response.http_version,
                    status=response.status_code, ratelimit=limits or None)

    async def warm(self) -> None:
        """Open the TLS + HTTP/2 connection with a free metadata call."""
        t0 = trace.now_ns()
        r = await self._http.get("/models")
        if r.status_code != 200:
            raise ModelAPIError(r.status_code, r.text, _retry_after(r))
        trace.event("model_warm", ms=_ms(t0, trace.now_ns()))

    def build_body(self, jpeg: bytes, instruction: str,
                   elements: Iterable[Mapping[str, Any] | Sequence[Any]]) -> dict[str, Any]:
        image_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        if len(image_url) > self.s.model_max_request_image_bytes:
            raise ValueError(f"encoded image is {len(image_url)} bytes, over the provider limit "
                             f"of {self.s.model_max_request_image_bytes}")
        body: dict[str, Any] = {
            "model": self.s.model_name,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self.s.model_temperature,
            "max_tokens": self.s.model_max_output_tokens,
            "messages": [
                self.system_message,
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": build_user_text(instruction, elements)},
                ]},
            ],
        }
        if self.s.model_reasoning_effort is not None:
            body["reasoning_effort"] = self.s.model_reasoning_effort
        return body

    async def stream(
        self,
        image: np.ndarray | EncodedImage,
        instruction: str,
        elements: Iterable[Mapping[str, Any] | Sequence[Any]] = (),
        request_id: Any = None,
        on_sent: Callable[[], None] | None = None,
    ) -> AsyncIterator[Command]:
        """Yield each command the moment its JSON object closes.

        ``on_sent`` runs right after the request is encoded and traced as
        sent (the benchmark's moving-target trigger hangs off it).
        Cancel the consuming task to abort generation mid-stream.
        """
        rid = request_id if request_id is not None else next(self._ids)
        t_enc = trace.now_ns()
        pre_encoded = isinstance(image, EncodedImage)
        if pre_encoded:
            jpeg, w, h = image.jpeg, image.w, image.h
        else:
            jpeg, w, h = encode_frame(image, self.s.model_image_max_px, self.s.model_jpeg_quality)
        body = self.build_body(jpeg, instruction, elements)
        t_sent = trace.event(
            "request_sent", req=rid, model=self.s.model_name, image_bytes=len(jpeg),
            w=w, h=h, encode_ms=_ms(t_enc, trace.now_ns()), pre_encoded=pre_encoded,
        )
        if on_sent is not None:
            on_sent()

        parser = CommandParser(self.s, stream_id=rid)
        usage: dict[str, Any] | None = None
        outcome = "complete"
        n_cmds = 0
        bad_sse = 0

        def complete(cmd: Command) -> Command:
            nonlocal n_cmds
            n_cmds += 1
            trace.event("command_complete", req=rid, index=cmd.index, action=cmd.action,
                        args=cmd.args, since_sent_ms=_ms(t_sent, cmd.t_ns))
            return cmd

        try:
            async with self._http.stream("POST", "/chat/completions", json=body) as resp:
                if resp.status_code != 200:
                    text = (await resp.aread()).decode("utf-8", "replace")
                    raise ModelAPIError(resp.status_code, text, _retry_after(resp))
                first = True
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue  # blank separators, ": keep-alive" comments
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        bad_sse += 1
                        continue
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event.get("choices") or ():
                        text = (choice.get("delta") or {}).get("content") or ""
                        if not text:
                            continue  # role-only deltas and any reasoning field
                        if first:
                            first = False
                            trace.event("first_token", req=rid, ttft_ms=_ms(t_sent, trace.now_ns()))
                        for cmd in parser.feed(text):
                            yield complete(cmd)
            for cmd in parser.close():
                yield complete(cmd)
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except GeneratorExit:
            outcome = "closed"  # consumer stopped iterating
            raise
        except Exception as e:
            outcome = f"error: {type(e).__name__}: {e}"[:300]
            raise
        finally:
            u = usage or {}
            details = u.get("prompt_tokens_details") or {}
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
            trace.event(
                "stream_end", req=rid, outcome=outcome, total_ms=_ms(t_sent, trace.now_ns()),
                commands=n_cmds, malformed=parser.malformed, bad_sse=bad_sse,
                prompt_tokens=u.get("prompt_tokens"), output_tokens=u.get("completion_tokens"),
                reasoning_tokens=reasoning,
                cached_tokens=cached, cache_hit=None if cached is None else cached > 0,
            )

    async def aclose(self) -> None:
        await self._http.aclose()
