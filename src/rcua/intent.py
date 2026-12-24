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
- a partial that repeats the previous partial's words exactly
  (``min_stable`` partials in a row) is *stable*: the speaker paused, so
  every word counts, the last one included; speculative inference may
  start on it;
- the version bumps when the counted words differ from those of the
  current version, or when the transcript becomes final with different
  words. Case, punctuation, fillers and a growing last word never bump,
  and a final that says what the stable partial said does not either.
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
    stable: bool = False  # the same partial came back min_stable times in a row

    @property
    def actionable(self) -> bool:
        """Inference may start: final, or a stable partial (speculative)."""
        return self.active and (self.is_final or self.stable)

    @property
    def active(self) -> bool:
        """There are complete words to act on."""
        return bool(self.words)


class IntentTracker:
    """Holds the current intent and applies the version-bump rule."""

    def __init__(self, min_stable: int = 2) -> None:
        self.intent = Intent()
        self.min_stable = min_stable
        self._last_partial: tuple[str, ...] | None = None
        self._repeats = 0

    def update(self, text: str, is_final: bool) -> tuple[Intent, bool]:
        """Feed a (partial or final) transcript; returns (intent, bumped)."""
        full = tuple(normalise(text))
        if is_final:
            stable, words = True, full
            self._last_partial, self._repeats = None, 0
        else:
            self._repeats = self._repeats + 1 if full == self._last_partial else 1
            self._last_partial = full
            stable = self._repeats >= self.min_stable and bool(full)
            words = full if stable else committed_words(text, False)
        cur = self.intent
        bumped = words != cur.words
        version = cur.version + 1 if bumped else cur.version
        self.intent = Intent(text, version, is_final, trace.now_ns(),
                             words if bumped else cur.words, stable)
        if bumped:
            trace.event("intent_version", version=version, text=text, is_final=is_final,
                        stable=stable)
        return self.intent, bumped

    def clear(self) -> Intent:
        """No active instruction (e.g. after ``done``); bumps so queued work is dropped."""
        self._last_partial, self._repeats = None, 0
        self.intent = Intent("", self.intent.version + 1, True, trace.now_ns(), ())
        trace.event("intent_version", version=self.intent.version, text="", is_final=True)
        return self.intent
