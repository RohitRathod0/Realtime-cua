import json

import pytest

from rcua import prompt
from rcua.prompt import ACTIONS, SYSTEM_PROMPT, action_schema, build_user_text, validate_command


def test_action_set_matches_prd():
    assert set(ACTIONS) == {"click", "double_click", "type", "key", "scroll", "wait", "done"}
    assert ACTIONS["click"] == {"mark": int}  # marks, never raw coordinates
    assert ACTIONS["scroll"] == {"dx": int, "dy": int}


def test_schema_has_one_strict_variant_per_action():
    variants = action_schema()["oneOf"]
    assert [v["properties"]["action"]["const"] for v in variants] == list(ACTIONS)
    for v in variants:
        assert v["additionalProperties"] is False
        assert v["required"][0] == "action"


def test_system_prompt_embeds_schema_and_valid_examples():
    assert json.dumps(action_schema(), separators=(",", ":")) in SYSTEM_PROMPT
    for _, _, cmds in prompt._EXAMPLES:
        for c in cmds:
            assert validate_command(c) is None, c
            assert json.dumps(c, separators=(",", ":")) in SYSTEM_PROMPT


@pytest.mark.parametrize("obj", [
    {"action": "click", "mark": 3},
    {"action": "double_click", "mark": 0},
    {"action": "type", "text": ""},
    {"action": "key", "combo": "ctrl+shift+t"},
    {"action": "scroll", "dx": 0, "dy": -400},
    {"action": "wait", "ms": 300},
    {"action": "done"},
])
def test_valid_commands(obj):
    assert validate_command(obj) is None


@pytest.mark.parametrize("obj, reason", [
    ([], "not an object"),
    ({"mark": 3}, "unknown action None"),
    ({"action": "drag"}, "unknown action 'drag'"),
    ({"action": "click"}, "click: missing mark"),
    ({"action": "click", "mark": 1.5}, "click: mark must be integer"),
    ({"action": "click", "mark": True}, "click: mark must be integer"),
    ({"action": "click", "x": 10, "y": 20}, "unexpected fields ['x', 'y']"),
    ({"action": "done", "reason": "ok"}, "unexpected fields ['reason']"),
])
def test_invalid_commands(obj, reason):
    assert validate_command(obj) == reason


def test_user_text_format():
    text = build_user_text("  click continue ", [(14, "button", "Continue"), {"mark": 2, "role": "link", "label": 'Say "hi"'}])
    assert text == (
        'ELEMENTS:\n[14] button "Continue"\n[2] link "Say \\"hi\\""\n'
        "INSTRUCTION: click continue\nOUTPUT:"
    )


def test_user_text_without_elements():
    assert "ELEMENTS:\n(none)\n" in build_user_text("scroll down", [])


def test_system_prompt_warns_about_speech_to_text():
    line = ("The instruction comes from speech-to-text and may contain homophones or self-corrections; "
            "when the speaker corrects themselves, follow only the last instruction.")
    assert line in SYSTEM_PROMPT
