"""System prompt, action schema and per-request user parts.

One source of truth: ``ACTIONS`` defines every command's arguments. The JSON
Schema shown to the model and the validator used by the parser are both built
from it, so they cannot drift apart. Both agents use exactly this prompt.

Ordering matters for caching: the static text (system prompt with schema and
examples) is identical on every call and comes first; the screenshot, element
list and instruction come after it.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Sequence

# action -> {argument: python type}
ACTIONS: dict[str, dict[str, type]] = {
    "click": {"mark": int},
    "double_click": {"mark": int},
    "type": {"text": str},
    "key": {"combo": str},
    "scroll": {"dx": int, "dy": int},
    "wait": {"ms": int},
    "done": {},
}

_JSON_TYPES = {int: "integer", str: "string"}


def action_schema() -> dict[str, Any]:
    """JSON Schema for a single command object."""
    variants = []
    for name, args in ACTIONS.items():
        props: dict[str, Any] = {"action": {"const": name}}
        props.update({a: {"type": _JSON_TYPES[t]} for a, t in args.items()})
        variants.append({
            "type": "object",
            "properties": props,
            "required": ["action", *args],
            "additionalProperties": False,
        })
    return {"oneOf": variants}


def validate_command(obj: Any) -> str | None:
    """Return None if ``obj`` is a valid command, else a short reason."""
    if not isinstance(obj, dict):
        return "not an object"
    name = obj.get("action")
    if name not in ACTIONS:
        return f"unknown action {name!r}"
    spec = ACTIONS[name]
    extra = set(obj) - {"action", *spec}
    if extra:
        return f"unexpected fields {sorted(extra)}"
    for arg, typ in spec.items():
        if arg not in obj:
            return f"{name}: missing {arg}"
        val = obj[arg]
        if isinstance(val, bool) or not isinstance(val, typ):  # bool is an int subclass
            return f"{name}: {arg} must be {_JSON_TYPES[typ]}"
    return None


_EXAMPLES = [
    (
        '[3] textbox "Name"\n[4] textbox "Email"\n[7] button "Save"',
        "put Asha in the name field and email asha@example.com",
        [
            {"action": "click", "mark": 3},
            {"action": "type", "text": "Asha"},
            {"action": "click", "mark": 4},
            {"action": "type", "text": "asha@example.com"},
            {"action": "done"},
        ],
    ),
    (
        '[1] link "Home"\n[2] link "Pricing"',
        "click the sign up button",
        [{"action": "scroll", "dx": 0, "dy": 600}],
    ),
    (
        '[5] button "Continue"\n[6] button "Cancel"',
        "click the",
        [{"action": "wait", "ms": 300}],
    ),
]


def _render_examples() -> str:
    out = []
    for elements, instruction, cmds in _EXAMPLES:
        lines = "\n".join(json.dumps(c, separators=(",", ":")) for c in cmds)
        out.append(f"ELEMENTS:\n{elements}\nINSTRUCTION: {instruction}\nOUTPUT:\n{lines}")
    return "\n\n".join(out)


SYSTEM_PROMPT = f"""You operate a web browser for a user by emitting input commands.

Each request contains:
1. A screenshot of the browser window. Interactive elements are outlined and tagged with a number, their mark.
2. ELEMENTS: one line per mark, as [mark] role "label".
3. INSTRUCTION: what the user wants. It may be a partial transcript of their speech.
The instruction comes from speech-to-text and may contain homophones or self-corrections; when the speaker corrects themselves, follow only the last instruction.

Reply with the commands that move the page toward the instruction, in execution order, one JSON object per line.
Output nothing else: no prose, no markdown, no code fences, no array brackets.

Rules:
- Refer to elements only by a mark listed in ELEMENTS. Never output pixel coordinates.
- Plan only from what is visible now. If the target is not visible, scroll and stop; you will receive a new screenshot.
- To fill a field, click its mark, then type.
- key takes a combo such as "enter", "tab", "ctrl+a".
- scroll: positive dy scrolls down, positive dx scrolls right, in pixels.
- When the instruction is already satisfied, output {{"action":"done"}}.
- When the instruction is incomplete or ambiguous, output {{"action":"wait","ms":300}}.

Each line must match this JSON Schema:
{json.dumps(action_schema(), separators=(",", ":"))}

Examples:

{_render_examples()}"""


def build_user_text(instruction: str, elements: Iterable[Mapping[str, Any] | Sequence[Any]]) -> str:
    """ELEMENTS block + INSTRUCTION, sent after the screenshot.

    ``elements`` items are mappings with mark/role/label, or (mark, role, label).
    """
    lines = []
    for e in elements:
        mark, role, label = (e["mark"], e["role"], e["label"]) if isinstance(e, Mapping) else e
        lines.append(f"[{mark}] {role} {json.dumps(str(label), ensure_ascii=False)}")
    body = "\n".join(lines) if lines else "(none)"
    return f"ELEMENTS:\n{body}\nINSTRUCTION: {instruction.strip()}\nOUTPUT:"
