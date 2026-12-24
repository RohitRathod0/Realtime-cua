"""The user's current instruction and the rule for when its version bumps.

``intent.version`` must change when the instruction's meaning changes, not
on every streamed token, because a bump cancels the in-flight model stream
and drops every queued command of the older version.

Rule (``IntentTracker.update``):

- text is normalised: lower case, punctuation dropped, filler words removed
  ("um", "uh", ...), whitespace collapsed;
- on a partial transcript the last word may still be growing ("conti" ->
  "continue"), so only the *complete* words (all but the last) count;
  on a final transcript every word counts;
- the version bumps when the counted words differ from those of the
  current version, or when the transcript becomes final with different
  words. Case, punctuation, fillers and a growing last word never bump.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rcua import trace

FILLERS = frozenset({"um", "uh", "erm", "er", "hmm", "mm", "uhm"})
_PUNCT = re.compile(r"[^\w\s']+")
_WS = re.compile(r"\s+")


def _tokens(text: str) -> list[str]:
    words = _WS.sub(" ", _PUNCT.sub(" ", text.lower())).strip().split()
    return [w.strip("'") for w in words if w.strip("'")]


def _meaningful(tokens: list[str]) -> list[str]:
    return [w for w in tokens if w not in FILLERS]


def normalise(text: str) -> list[str]:
    """Words of ``text`` that carry meaning, lower-cased."""
    return _meaningful(_tokens(text))


def committed_words(text: str, is_final: bool) -> tuple[str, ...]:
    """Complete meaningful words: on a partial the last raw token may still be
    growing, so it is held back *before* fillers are removed."""
    tokens = _tokens(text)
    return tuple(_meaningful(tokens if is_final else tokens[:-1]))


@dataclass
class Intent:
    text: str = ""
    version: int = 0
    is_final: bool = False
    t_ns: int = 0
    words: tuple[str, ...] = field(default=(), repr=False)

    @property
    def active(self) -> bool:
        """There are complete words to act on."""
        return bool(self.words)


class IntentTracker:
    """Holds the current intent and applies the version-bump rule."""

    def __init__(self) -> None:
        self.intent = Intent()

    def update(self, text: str, is_final: bool) -> tuple[Intent, bool]:
        """Feed a (partial or final) transcript; returns (intent, bumped)."""
        words = committed_words(text, is_final)
        cur = self.intent
        bumped = words != cur.words
        version = cur.version + 1 if bumped else cur.version
        self.intent = Intent(text, version, is_final, trace.now_ns(), words if bumped else cur.words)
        if bumped:
            trace.event("intent_version", version=version, text=text, is_final=is_final)
        return self.intent, bumped

    def clear(self) -> Intent:
        """No active instruction (e.g. after ``done``); bumps so queued work is dropped."""
        self.intent = Intent("", self.intent.version + 1, True, trace.now_ns(), ())
        trace.event("intent_version", version=self.intent.version, text="", is_final=True)
        return self.intent
