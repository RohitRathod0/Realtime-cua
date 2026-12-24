"""Pipelined agent driven by voice: speculative inference, mid-sentence
correction, and the rule that irreversible actions wait for the final
transcript. The STT is a scripted event stream and the model a fake stream
(``ScriptedModel``), so these run offline and in well under a second each.
"""

import asyncio
import json

import pytest

from rcua import trace
from rcua.config import Settings
from rcua.executor import Executor, is_irreversible
from rcua.marks import Element, MarkedFrame
from rcua.capture import Frame, Rect
from rcua.parser import Command
from rcua.agent_pipelined import PipelinedAgent
from rcua.stt import SttEvent

from test_agent_pipelined import S, Backend, Grabber, Guard, Scene, SceneUIA, ScriptedModel

# Scene buttons relabelled as a small app; Button i has mark 4 + i.
LABELS = {"Button 3": "Settings", "Button 4": "Profile", "Button 5": "Delete"}
SETTINGS, PROFILE, DELETE = 7, 8, 9


class AppScene(Scene):
    def elements(self):
        return [Element(e.mark, e.role, LABELS.get(e.label, e.label), e.rect, e.source)
                for e in super().elements()]


@pytest.fixture
def trace_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    trace.configure(p)
    yield p
    trace.close()


def read_events(path):
    trace.close()
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def make(model, settings=S, stop_on=None):
    scene = AppScene()
    backend = Backend(scene)
    ex = Executor(Guard(), backend, settings, sleep=lambda s: None)
    stop = (lambda: stop_on in backend.clicks) if stop_on else None
    agent = PipelinedAgent(lambda: Grabber(scene), SceneUIA(scene), model, ex, settings,
                           stop_check=stop)
    return agent, backend


async def voice(script):
    """Scripted STT: (delay_s, kind, text) -> SttEvent, like StreamingSTT emits."""
    for seq, (delay, kind, text) in enumerate(script, 1):
        await asyncio.sleep(delay)
        t = trace.event(f"stt_{kind}", text=text, seq=seq)
        yield SttEvent(kind, text, t, 0.0, None, seq)


def first(ev, name, **match):
    return next(e for e in ev if e["event"] == name and all(e.get(k) == v for k, v in match.items()))


# --------------------------------------------------------------------------- correction


CORRECTION = [
    (0.00, "speech_start", ""),
    (0.05, "partial", "Open the settings"),
    (0.05, "partial", "Open the settings,"),          # unchanged twice: stable -> speculate
    (0.30, "partial", "Open the settings, no, open the"),  # correction: version bump
    (0.15, "eou", ""),
    (0.05, "final", "Open the settings, no, open the profile page."),
]


async def test_correction_cancels_speculative_stream_and_ends_on_corrected_target(trace_file):
    # stream 1 (speculative, "open the settings"): Settings click arrives at
    # once and is queued (held: not final), then the stream keeps generating
    model = ScriptedModel([[{"action": "click", "mark": SETTINGS}] + [{"action": "wait", "ms": 1}] * 20,
                           [{"action": "click", "mark": PROFILE}]], delay=0.05, first_delay=0.02)
    agent, backend = make(model, stop_on="Profile")
    r = await agent.run(None, max_steps=3, timeout_s=5, voice=voice(CORRECTION))
    assert r.reason == "stop_check"
    assert backend.clicks == ["Profile"]  # Settings never opened
    assert len(model.calls) == 2
    assert model.calls[0][0] == "Open the settings,"
    assert model.calls[1][0] == "Open the settings, no, open the profile page."
    ev = read_events(trace_file)
    closes = [e for e in ev if e["event"] == "stream_close"]
    assert closes[0]["outcome"] == "cancelled_intent"
    starts = [e for e in ev if e["event"] == "step_start"]
    assert starts[0]["speculative"] is True and starts[1]["speculative"] is False
    # the queued Settings click (older version) was dropped, never fired
    drop = first(ev, "exec_drop", step=1)
    assert drop["reason"].startswith("old_intent") and drop["action"] == "click"
    assert r.version_drops >= 1
    # the cancel happened right at the bump, while stream 1 was mid-generation
    bump = [e for e in ev if e["event"] == "intent_version"][-2]
    assert bump["text"] == "Open the settings, no, open the"
    assert closes[0]["t_ns"] - bump["t_ns"] < 50e6
    assert first(ev, "stream_end", req="s1")["t_ns"] < first(ev, "stt_final")["t_ns"]
    # latency is measured from stt_final
    fa = first(ev, "first_action")
    assert fa["clock"] == "stt_final" and fa["t_ns"] > first(ev, "stt_final")["t_ns"]
    assert r.final_to_first_action_ms is not None and r.final_to_first_action_ms > 0
    assert max(e["inflight"] for e in ev if e["event"] == "stream_open") == 1


async def test_no_speculation_on_unstable_partials(trace_file):
    model = ScriptedModel([[{"action": "click", "mark": PROFILE}]])
    agent, backend = make(model, stop_on="Profile")
    script = [(0.0, "partial", "open"), (0.05, "partial", "open the pro"),
              (0.05, "partial", "open the profile"), (0.05, "final", "open the profile page")]
    r = await agent.run(None, max_steps=3, timeout_s=5, voice=voice(script))
    assert r.reason == "stop_check" and backend.clicks == ["Profile"]
    assert len(model.calls) == 1 and model.calls[0][0] == "open the profile page"
    ev = read_events(trace_file)
    assert first(ev, "step_start")["speculative"] is False


async def test_last_call_is_reserved_for_the_final(trace_file):
    model = ScriptedModel([[{"action": "click", "mark": PROFILE}]])
    agent, backend = make(model, stop_on="Profile")
    script = [(0.0, "partial", "open the profile"), (0.05, "partial", "open the profile"),
              (0.2, "final", "open the profile page")]
    r = await agent.run(None, max_steps=1, timeout_s=5, voice=voice(script))
    assert backend.clicks == ["Profile"] and len(model.calls) == 1
    assert model.calls[0][0] == "open the profile page"
    ev = read_events(trace_file)
    assert any(e["event"] == "speculation_skipped" for e in ev)


async def test_replacement_call_after_correction_skips_pacing_once(trace_file):
    s = Settings(_env_file=None, model_min_interval_s=5, capture_fps=60)
    model = ScriptedModel([[{"action": "wait", "ms": 1}] * 30, [{"action": "click", "mark": PROFILE}]],
                          delay=0.05)
    agent, backend = make(model, settings=s, stop_on="Profile")
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    r = await agent.run(None, max_steps=3, timeout_s=5, voice=voice(CORRECTION))
    assert backend.clicks == ["Profile"] and loop.time() - t0 < 3  # no 5 s pace
    ev = read_events(trace_file)
    assert any(e["event"] == "rate_pace_skipped" for e in ev)


async def test_finished_then_superseded_stream_skips_pacing_once(trace_file):
    """Live T5 shape: the speculative stream finishes before the correction
    arrives; its held click is dropped by the bump, and the corrected call
    must not wait out model_min_interval_s."""
    s = Settings(_env_file=None, model_min_interval_s=5, capture_fps=60)
    model = ScriptedModel([[{"action": "click", "mark": SETTINGS}, {"action": "done"}],
                           [{"action": "click", "mark": PROFILE}]], delay=0.01, first_delay=0.01)
    agent, backend = make(model, settings=s, stop_on="Profile")
    script = [(0.0, "partial", "open the settings"), (0.05, "partial", "open the settings"),
              (0.3, "partial", "open the settings no open the"),  # stream 1 long finished
              (0.1, "final", "open the settings, no, open the profile page")]
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    r = await agent.run(None, max_steps=3, timeout_s=8, voice=voice(script))
    assert backend.clicks == ["Profile"] and loop.time() - t0 < 2  # no 5 s pace
    ev = read_events(trace_file)
    assert first(ev, "stream_close", stream=1)["outcome"] == "complete"
    assert first(ev, "exec_drop", step=1)["reason"].startswith("old_intent")
    skip = first(ev, "rate_pace_skipped")
    assert skip["reason"] == "superseded" and skip["last_version"] < skip["version"]
    assert len(model.calls) == 2 and r.final_to_first_action_ms < 1000


async def test_same_version_follow_up_is_still_paced(trace_file):
    s = Settings(_env_file=None, model_min_interval_s=0.6, capture_fps=60)
    model = ScriptedModel([[{"action": "wait", "ms": 1}], [{"action": "click", "mark": PROFILE}]])
    agent, backend = make(model, settings=s, stop_on="Profile")

    async def nudge():  # a page change after stream 1 asks for a second plan, same intent
        await asyncio.sleep(0.2)
        agent.state.state_changed.set()

    task = asyncio.create_task(nudge())
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await agent.run("open the profile page", max_steps=2, timeout_s=5)
    await task
    ev = read_events(trace_file)
    assert any(e["event"] == "rate_pace" for e in ev)
    assert not any(e["event"] == "rate_pace_skipped" for e in ev)
    assert loop.time() - t0 >= 0.55


# --------------------------------------------------------------------------- irreversible gating


async def test_irreversible_click_never_fires_before_final(trace_file):
    s = Settings(_env_file=None, model_min_interval_s=0, capture_fps=60, max_cmd_age_ms=200)
    model = ScriptedModel([[{"action": "click", "mark": DELETE}]], first_delay=0.01)
    agent, backend = make(model, settings=s, stop_on="Delete")
    script = [(0.0, "partial", "delete the file"), (0.02, "partial", "delete the file"),
              (0.5, "eou", ""), (0.05, "final", "delete the file")]  # held ~0.5 s > max age
    r = await agent.run(None, max_steps=2, timeout_s=5, voice=voice(script))
    assert backend.clicks == ["Delete"] and len(model.calls) == 1  # speculative plan reused
    ev = read_events(trace_file)
    final_t = first(ev, "stt_final")["t_ns"]
    click_t = first(ev, "backend_click")["t_ns"]
    assert click_t > final_t
    hold = first(ev, "exec_hold")
    assert hold["irreversible"] is True and hold["t_ns"] < final_t
    assert first(ev, "exec_release")["is_final"] is True
    assert r.counters["held"] == 1


async def test_irreversible_held_even_when_partial_clicks_are_allowed(trace_file):
    s = Settings(_env_file=None, model_min_interval_s=0, capture_fps=60, exec_clicks_on_partial=True)
    model = ScriptedModel([[{"action": "click", "mark": PROFILE}, {"action": "click", "mark": DELETE}]],
                          delay=0.02, first_delay=0.01)
    agent, backend = make(model, settings=s)
    seen_before_final = []

    async def script():
        async for ev in voice([(0.0, "partial", "open profile then delete"),
                               (0.02, "partial", "open profile then delete")]):
            yield ev
        await asyncio.sleep(0.4)
        seen_before_final.extend(backend.clicks)
        async for ev in voice([(0.0, "final", "open profile then delete")]):
            yield ev

    await agent.run(None, max_steps=2, timeout_s=2, voice=script())
    assert seen_before_final == ["Profile"]  # reversible ran on the partial, Delete waited
    assert backend.clicks == ["Profile", "Delete"]


async def test_held_command_dropped_when_speaker_changes_mind(trace_file):
    model = ScriptedModel([[{"action": "click", "mark": DELETE}], [{"action": "click", "mark": PROFILE}]],
                          first_delay=0.01)
    agent, backend = make(model, stop_on="Profile")
    script = [(0.0, "partial", "delete it"), (0.02, "partial", "delete it"),
              (0.3, "partial", "delete it no wait"), (0.05, "final", "no, open the profile")]
    await agent.run(None, max_steps=3, timeout_s=5, voice=voice(script))
    assert "Delete" not in backend.clicks and backend.clicks == ["Profile"]
    ev = read_events(trace_file)
    rel = first(ev, "exec_release")
    assert rel["current_version"] > rel["intent_version"]
    assert first(ev, "exec_drop", step=1)["reason"].startswith("old_intent")


async def test_read_only_actions_run_on_partials(trace_file):
    model = ScriptedModel([[{"action": "scroll", "dx": 0, "dy": 200}]], first_delay=0.01)
    agent, backend = make(model)
    scrolled = []
    agent.executor.backend.scroll = lambda x, y, dx, dy: scrolled.append(trace.now_ns())
    script = [(0.0, "partial", "scroll down a bit"), (0.02, "partial", "scroll down a bit"),
              (0.3, "final", "scroll down a bit")]
    await agent.run(None, max_steps=2, timeout_s=1, voice=voice(script))
    ev = read_events(trace_file)
    assert scrolled and scrolled[0] < first(ev, "stt_final")["t_ns"]
    assert not any(e["event"] == "exec_hold" for e in ev)


async def test_text_mode_unchanged_by_voice_gating(trace_file):
    model = ScriptedModel([[{"action": "click", "mark": DELETE}]])
    agent, backend = make(model, stop_on="Delete")
    r = await agent.run("click Delete", max_steps=1, timeout_s=5)
    assert backend.clicks == ["Delete"] and r.counters["held"] == 0


# --------------------------------------------------------------------------- policy


def mf(label):
    el = Element(1, "button", label, Rect(10, 10, 60, 40))
    return MarkedFrame(Frame(1, 0, None, Rect(0, 0, 100, 100), {}), [el])


@pytest.mark.parametrize("label, irreversible", [
    ("Submit", True), ("Send message", True), ("Delete", True), ("Buy now", True),
    ("Place order", True), ("Close tab", True), ("Sign out", True), ("Confirm", True),
    ("Settings", False), ("Profile", False), ("Continue", False), ("Next", False),
    ("Sender details", False),  # whole words only
])
def test_irreversible_click_labels(label, irreversible):
    assert is_irreversible(Command("click", {"mark": 1}, 0, 0, ""), mf(label)) is irreversible


@pytest.mark.parametrize("combo, irreversible", [
    ("enter", True), ("ctrl+w", True), ("alt+f4", True), ("ctrl+enter", True),
    ("tab", False), ("ctrl+c", False), ("page_down", False),
])
def test_irreversible_keys(combo, irreversible):
    assert is_irreversible(Command("key", {"combo": combo}, 0, 0, ""), None) is irreversible


def test_unknown_mark_and_read_only():
    assert is_irreversible(Command("click", {"mark": 99}, 0, 0, ""), mf("Help"))
    assert not is_irreversible(Command("scroll", {"dx": 0, "dy": 100}, 0, 0, ""), None)
    assert not is_irreversible(Command("type", {"text": "hello"}, 0, 0, ""), None)
    assert is_irreversible(Command("type", {"text": "hello\n"}, 0, 0, ""), None)
