"""Incremental parser: model token stream -> complete commands.

Feed it text (or raw bytes, split anywhere, even inside a UTF-8 character).
It tracks brace depth outside JSON strings, and the moment a top-level
``{...}`` closes it parses, validates and returns that command, without
waiting for the rest of the stream.

Anything between objects (whitespace, newlines, commas, ``[``/``]``, code
fences, stray prose) is ignored, so the output format can drift slightly
without breaking the stream. Objects that are not valid JSON, fail the action
schema, never close, or grow past ``parser_max_object_chars`` are dropped and
traced as ``command_malformed``.
"""

from __future__ import annotations

import codecs
import json
from dataclasses import dataclass, field
from typing import Any

from rcua import trace
from rcua.config import Settings, get_settings
from rcua.prompt import validate_command


@dataclass
class Command:
    action: str
    args: dict[str, Any]
    index: int  # position among valid commands in this stream
    t_ns: int  # when its closing brace was parsed
    raw: str = field(repr=False)

    @classmethod
    def from_obj(cls, obj: dict[str, Any], index: int, t_ns: int, raw: str) -> "Command":
        args = {k: v for k, v in obj.items() if k != "action"}
        return cls(obj["action"], args, index, t_ns, raw)


class CommandParser:
    def __init__(self, settings: Settings | None = None, stream_id: Any = None) -> None:
        s = settings or get_settings()
        self.max_chars = s.parser_max_object_chars
        self.stream_id = stream_id
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf: list[str] = []  # chars of the current top-level object
        self._buf_len = 0
        self._depth = 0
        self._in_str = False
        self._esc = False
        self._skipping = False  # oversize object: discard until it closes
        self.emitted = 0
        self.malformed = 0

    # ------------------------------------------------------------------ public

    def feed(self, chunk: str | bytes) -> list[Command]:
        """Consume a chunk; return the commands completed inside it, in order."""
        text = self._decoder.decode(chunk) if isinstance(chunk, (bytes, bytearray)) else chunk
        out: list[Command] = []
        for ch in text:
            cmd = self._step(ch)
            if cmd is not None:
                out.append(cmd)
        return out

    def close(self) -> list[Command]:
        """End of stream: flush the decoder and report an unclosed object."""
        out = self.feed(self._decoder.decode(b"", final=True))
        if self._depth > 0:
            self._malformed("truncated: stream ended inside an object", "".join(self._buf))
            self._reset()
        return out

    # ------------------------------------------------------------------ internals

    def _step(self, ch: str) -> Command | None:
        if self._depth == 0:
            if ch == "{":
                self._depth = 1
                self._append(ch)
            return None  # everything between objects is ignored

        self._append(ch)
        if self._in_str:
            if self._esc:
                self._esc = False
            elif ch == "\\":
                self._esc = True
            elif ch == '"':
                self._in_str = False
            return None
        if ch == '"':
            self._in_str = True
        elif ch == "{":
            self._depth += 1
        elif ch == "}":
            self._depth -= 1
            if self._depth == 0:
                return self._finish()
        return None

    def _append(self, ch: str) -> None:
        if self._skipping:
            return
        self._buf.append(ch)
        self._buf_len += 1
        if self._buf_len > self.max_chars:
            self._malformed(f"object longer than {self.max_chars} chars", "".join(self._buf))
            self._buf, self._buf_len, self._skipping = [], 0, True

    def _finish(self) -> Command | None:
        raw = "".join(self._buf)
        skipped = self._skipping
        self._reset()
        if skipped:
            return None
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            self._malformed(f"invalid json: {e.msg}", raw)
            return None
        reason = validate_command(obj)
        if reason:
            self._malformed(reason, raw)
            return None
        cmd = Command.from_obj(obj, self.emitted, trace.now_ns(), raw)
        self.emitted += 1
        return cmd

    def _reset(self) -> None:
        self._buf, self._buf_len = [], 0
        self._depth, self._in_str, self._esc, self._skipping = 0, False, False, False

    def _malformed(self, reason: str, raw: str) -> None:
        self.malformed += 1
        trace.event("command_malformed", stream=self.stream_id, reason=reason, raw=raw[:200])
