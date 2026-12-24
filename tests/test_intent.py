import json

import pytest

from rcua import trace
from rcua.intent import IntentTracker, committed_words, normalise


@pytest.fixture(autouse=True)
def trace_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    trace.configure(p)
    yield p
    trace.close()


def test_normalise_drops_case_punctuation_fillers():
    assert normalise("Um, click the BLUE   Continue button!") == ["click", "the", "blue", "continue", "button"]
    assert normalise("uh... ") == []
    assert normalise("don't") == ["don't"]


def test_committed_words_hold_back_growing_last_word_on_partials():
    assert committed_words("click the conti", is_final=False) == ("click", "the")
    assert committed_words("click the conti", is_final=True) == ("click", "the", "conti")


def test_version_bumps_on_meaning_not_tokens(trace_file):
    t = IntentTracker()
    seq = [
        ("click", False, False),                       # only a growing word
        ("click the", False, True),                    # "click" complete
        ("click the", False, False),                   # same
        ("Click the,", False, False),                  # case/punctuation only
        ("click the blu", False, True),                # "the" complete
        ("click the blue", False, False),              # last word grew
        ("click the blue um", False, True),            # "blue" complete; filler ignored
        ("click the blue continue", True, True),       # final adds "continue"
        ("Click the blue Continue.", True, False),     # same words
    ]
    versions = []
    for text, final, expect in seq:
        _, bumped = t.update(text, final)
        assert bumped == expect, text
        versions.append(t.intent.version)
    assert versions == [0, 1, 1, 1, 2, 2, 3, 4, 4]
    assert t.intent.is_final and t.intent.active
    trace.close()
    ev = [json.loads(l) for l in trace_file.read_text(encoding="utf-8").splitlines()]
    assert [e["version"] for e in ev if e["event"] == "intent_version"] == [1, 2, 3, 4]


def test_correction_bumps_and_clear_deactivates():
    t = IntentTracker()
    t.update("open the settings", True)
    v = t.intent.version
    _, bumped = t.update("open the settings no open the profile", True)
    assert bumped and t.intent.version == v + 1
    t.clear()
    assert not t.intent.active and t.intent.version == v + 2


def test_inactive_until_a_word_is_complete():
    t = IntentTracker()
    t.update("cli", False)
    assert not t.intent.active
    t.update("click now", True)
    assert t.intent.active
