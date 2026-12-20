"""Streaming multimodal model client (Gemini via the official google-genai SDK).

Transport: the SDK is given our own ``httpx.AsyncClient(http2=True)``, so all
calls share one warm HTTP/2 connection (``warm()`` opens it before the first
real request). Cancelling the task that iterates ``stream()`` raises
CancelledError inside the SDK's response iterator, whose ``finally`` closes
the httpx response: on HTTP/2 that resets only that stream, and the
connection stays up for the next request.

Caching: the static prefix (system prompt + action schema + examples) comes
first and is byte-identical on every call, so Gemini's implicit caching can
reuse it. Each ``stream_end`` event logs ``cached_tokens`` and ``cache_hit``
from the response's usage metadata.

Trace events per request: request_sent, http_response (headers in, with
HTTP version), first_token, command_complete (one per command), stream_end
(outcome: complete | cancelled | closed | error; token counts; cache hit).
"""

from __future__ import annotations

import asyncio
import itertools
from typing import Any, AsyncIterator, Iterable, Mapping, Sequence

import cv2
import httpx
import numpy as np
from google import genai
from google.genai import types

from rcua import trace
from rcua.capture import downscale
from rcua.config import Settings, get_settings
from rcua.parser import Command, CommandParser
from rcua.prompt import SYSTEM_PROMPT, build_user_text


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


def _chunk_text(chunk: Any) -> str:
    """Answer text of one streamed chunk, skipping thought parts."""
    try:
        parts = chunk.candidates[0].content.parts or []
    except (AttributeError, IndexError, TypeError):
        return ""
    return "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))


def _ms(t0: int, t1: int) -> float:
    return round((t1 - t0) / 1e6, 2)


class ModelClient:
    def __init__(self, settings: Settings | None = None, genai_client: Any = None) -> None:
        self.s = settings or get_settings()
        self._http: httpx.AsyncClient | None = None
        if genai_client is None:
            key = self.s.gemini_api_key.get_secret_value()
            if not key:
                raise RuntimeError("RCUA_GEMINI_API_KEY is not set")
            self._http = httpx.AsyncClient(
                http2=True,
                timeout=self.s.model_timeout_s,
                event_hooks={"response": [self._on_response]},
            )
            genai_client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    httpx_async_client=self._http,
                    timeout=int(self.s.model_timeout_s * 1000),
                    # No hidden SDK retries: a failed call must show up in the
                    # trace as a failure, not as one very slow request.
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        self._client = genai_client
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.s.model_temperature,
            max_output_tokens=self.s.model_max_output_tokens,
            thinking_config=types.ThinkingConfig(thinking_level=self.s.model_thinking_level),
        )
        self._ids = itertools.count(1)

    @staticmethod
    async def _on_response(response: httpx.Response) -> None:
        trace.event("http_response", http_version=response.http_version, status=response.status_code)

    async def warm(self) -> None:
        """Open the TLS + HTTP/2 connection with a free metadata call."""
        t0 = trace.now_ns()
        await self._client.aio.models.get(model=self.s.model_name)
        trace.event("model_warm", ms=_ms(t0, trace.now_ns()))

    async def stream(
        self,
        image: np.ndarray,
        instruction: str,
        elements: Iterable[Mapping[str, Any] | Sequence[Any]] = (),
        request_id: Any = None,
    ) -> AsyncIterator[Command]:
        """Yield each command the moment its JSON object closes.

        Cancel the consuming task to abort generation mid-stream.
        """
        rid = request_id if request_id is not None else next(self._ids)
        t_enc = trace.now_ns()
        jpeg, w, h = encode_frame(image, self.s.model_image_max_px, self.s.model_jpeg_quality)
        contents = [types.Content(role="user", parts=[
            types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
            types.Part.from_text(text=build_user_text(instruction, elements)),
        ])]
        t_sent = trace.event(
            "request_sent", req=rid, model=self.s.model_name, image_bytes=len(jpeg),
            w=w, h=h, encode_ms=_ms(t_enc, trace.now_ns()),
        )

        parser = CommandParser(self.s, stream_id=rid)
        usage = None
        outcome = "complete"
        n_cmds = 0
        sdk_stream = None
        try:
            # The SDK sends the request lazily, on the first iteration below.
            sdk_stream = await self._client.aio.models.generate_content_stream(
                model=self.s.model_name, contents=contents, config=self.config,
            )
            first = True
            async for chunk in sdk_stream:
                if getattr(chunk, "usage_metadata", None) is not None:
                    usage = chunk.usage_metadata
                text = _chunk_text(chunk)
                if not text:
                    continue
                if first:
                    first = False
                    trace.event("first_token", req=rid, ttft_ms=_ms(t_sent, trace.now_ns()))
                for cmd in parser.feed(text):
                    n_cmds += 1
                    trace.event("command_complete", req=rid, index=cmd.index, action=cmd.action,
                                args=cmd.args, since_sent_ms=_ms(t_sent, cmd.t_ns))
                    yield cmd
            for cmd in parser.close():
                n_cmds += 1
                trace.event("command_complete", req=rid, index=cmd.index, action=cmd.action,
                            args=cmd.args, since_sent_ms=_ms(t_sent, cmd.t_ns))
                yield cmd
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
            aclose = getattr(sdk_stream, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()  # closes the httpx response -> HTTP/2 RST_STREAM
                except Exception:
                    pass
            cached = getattr(usage, "cached_content_token_count", None) or 0
            trace.event(
                "stream_end", req=rid, outcome=outcome, total_ms=_ms(t_sent, trace.now_ns()),
                commands=n_cmds, malformed=parser.malformed,
                prompt_tokens=getattr(usage, "prompt_token_count", None),
                cached_tokens=cached, cache_hit=cached > 0,
                output_tokens=getattr(usage, "candidates_token_count", None),
                thoughts_tokens=getattr(usage, "thoughts_token_count", None),
            )

    async def aclose(self) -> None:
        sdk_close = getattr(getattr(self._client, "aio", None), "aclose", None)
        if sdk_close is not None:
            await sdk_close()
        if self._http is not None:
            await self._http.aclose()
