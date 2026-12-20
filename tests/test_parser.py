import json
import random
from pathlib import Path

import pytest

from rcua import trace
from rcua.config import Settings
from rcua.parser import CommandParser

FIX = Path(__file__).parent / "fixtures"
SEED = 20261220


def load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


@pytest.fixture
def settings():
    return Settings(_env_file=None)


@pytest.fixture
def trace_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    trace.configure(p)
    yield p
    trace.close()


def events(path, name):
    trace.close()
    return [e for e in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if e["event"] == name]


def pairs(cmds):
    return [[c.action, c.args] for c in cmds]


def stream_bytes(fx) -> bytes:
    text = "".join(fx["chunks"]) if "chunks" in fx else fx["text"]
    return text.encode("utf-8")


def random_split(data: bytes, rng: random.Random) -> list[bytes]:
    """Cut at random byte offsets, including inside multi-byte UTF-8 characters."""
    n_cuts = rng.randint(0, min(len(data) - 1, 60))
    cuts = sorted(rng.sample(range(1, len(data)), n_cuts))
    return [data[a:b] for a, b in zip([0, *cuts], [*cuts, len(data)])]


def parse_chunks(chunks, settings):
    p = CommandParser(settings)
    out = []
    for c in chunks:
        out += p.feed(c)
    out += p.close()
    return out, p


# ------------------------------------------------------------------ recorded stream


def test_recorded_stream_as_recorded(settings, trace_file):
    fx = load("stream_recorded.json")
    cmds, p = parse_chunks(fx["chunks"], settings)
    assert pairs(cmds) == fx["expected"]
    assert p.malformed == 0


@pytest.mark.parametrize("fixture", ["stream_recorded.json", "stream_adversarial.json"])
def test_random_byte_boundaries_give_identical_commands(fixture, settings, trace_file):
    fx = load(fixture)
    data = stream_bytes(fx)
    rng = random.Random(SEED)
    for trial in range(300):
        cmds, _ = parse_chunks(random_split(data, rng), settings)
        assert pairs(cmds) == fx["expected"], f"trial {trial}"


@pytest.mark.parametrize("fixture", ["stream_recorded.json", "stream_adversarial.json"])
def test_each_command_emitted_on_the_byte_that_closes_it(fixture, settings, trace_file):
    """Byte-by-byte feed: a command must come out on exactly its closing '}' byte."""
    data = stream_bytes(load(fixture))
    p = CommandParser(settings)
    for i in range(len(data)):
        for cmd in p.feed(data[i:i + 1]):
            raw = cmd.raw.encode("utf-8")
            assert data[i] == ord("}")
            assert data[: i + 1].endswith(raw), "emitted later than its closing brace"


def test_command_ready_before_rest_of_stream_arrives(settings, trace_file):
    p = CommandParser(settings)
    assert pairs(p.feed('{"action":"click","mark":3}\n{"action":"ty')) == [["click", {"mark": 3}]]
    assert pairs(p.feed('pe","text":"hi"}')) == [["type", {"text": "hi"}]]


# ------------------------------------------------------------------ malformed input


def test_malformed_objects_skipped_and_traced(settings, trace_file):
    fx = load("stream_adversarial.json")
    cmds, p = parse_chunks([fx["text"]], settings)
    assert pairs(cmds) == fx["expected"]
    assert p.malformed == fx["expected_malformed"]
    reasons = [e["reason"] for e in events(trace_file, "command_malformed")]
    assert len(reasons) == fx["expected_malformed"]
    assert any(r.startswith("invalid json") for r in reasons)
    assert "unknown action 'fly'" in reasons
    assert "click: mark must be integer" in reasons  # "14" and true
    assert any(r.startswith("unexpected fields") for r in reasons)
    assert any(r.startswith("truncated") for r in reasons)


def test_oversize_object_dropped_then_parser_recovers(trace_file):
    s = Settings(_env_file=None, parser_max_object_chars=50)
    p = CommandParser(s)
    junk = '{"action":"type","text":"' + "x" * 200 + '"}'
    cmds = p.feed(junk + '\n{"action":"done"}')
    assert pairs(cmds) == [["done", {}]]
    assert p.malformed == 1
    assert "longer than 50" in events(trace_file, "command_malformed")[0]["reason"]


def test_utf8_char_split_across_chunks(settings, trace_file):
    data = '{"action":"type","text":"नमस्ते"}'.encode("utf-8")
    cut = data.index("न".encode("utf-8")) + 1  # inside a 3-byte character
    p = CommandParser(settings)
    assert p.feed(data[:cut]) == []
    assert pairs(p.feed(data[cut:])) == [["type", {"text": "नमस्ते"}]]


def test_command_indices_and_timestamps(settings, trace_file):
    cmds, _ = parse_chunks(['{"action":"click","mark":1}{"action":"bad"}{"action":"done"}'], settings)
    assert [c.index for c in cmds] == [0, 1]  # index counts valid commands only
    assert cmds[0].t_ns <= cmds[1].t_ns
