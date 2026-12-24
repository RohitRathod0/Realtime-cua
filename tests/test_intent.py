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
        ("click the", False, True),                    # repeated: stable, "the" counts too
        ("Click the,", False, False),                  # case/punctuation only
        ("click the blu", False, False),               # "blu" still growing: same words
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
    assert versions == [0, 1, 2, 2, 2, 2, 3, 4, 4]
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


def test_stable_partial_is_actionable_and_matching_final_does_not_bump():
    t = IntentTracker(min_stable=2)
    t.update("open the settings", False)
    assert not t.intent.stable and not t.intent.actionable
    assert t.intent.words == ("open", "the")
    _, bumped = t.update("Open the settings.", False)  # unchanged twice running
    assert bumped and t.intent.stable and t.intent.actionable
    assert t.intent.words == ("open", "the", "settings")
    v = t.intent.version
    _, bumped = t.update("open the settings", True)  # final says the same
    assert not bumped and t.intent.version == v and t.intent.is_final


def test_correction_after_stable_partial_bumps():
    t = IntentTracker(min_stable=2)
    t.update("open the settings", False)
    t.update("open the settings", False)
    v = t.intent.version
    _, bumped = t.update("open the settings no open the", False)
    assert bumped and t.intent.version == v + 1 and not t.intent.stable
    assert not t.intent.actionable  # speculation waits for stability again
    _, bumped = t.update("Open the settings, no, open the profile page.", True)
    assert bumped and t.intent.actionable
    assert t.intent.words[-2:] == ("profile", "page")


def test_min_stable_three_needs_three_repeats():
    t = IntentTracker(min_stable=3)
    for i in range(2):
        t.update("scroll down", False)
        assert not t.intent.stable
    t.update("scroll down", False)
    assert t.intent.stable


def test_fillers_and_case_do_not_break_stability():
    t = IntentTracker()
    t.update("click um the button", False)
    t.update("Click the button.", False)
    assert t.intent.stable
