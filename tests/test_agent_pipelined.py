import asyncio
import json
import sys
from pathlib import Path

import cv2
import pytest

from rcua import trace
from rcua.agent_pipelined import PipelinedAgent
from rcua.capture import Frame, Rect
from rcua.config import Settings
from rcua.executor import Executor
from rcua.marks import Element, number_marks
from rcua.parser import Command
from rcua.state import QueuedCommand

FIX = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(FIX))
import make_frames  # noqa: E402

S = Settings(_env_file=None, model_min_interval_s=0, capture_fps=60)
WIN = Rect(0, 0, 1280, 800)
B3 = 7  # mark of "Button 3" on the fixture page


class Scene:
    """What is on screen; tests move things around while the agent runs."""

    def __init__(self):
        self.dx = 0
        self.cover = False
        self.render()

    def render(self):
        img = make_frames.page(self.dx)
        if self.cover:  # target repainted: same label, different look
            x, y, w, h = make_frames.layout(self.dx)[6][2]
            cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (30, 30, 30), -1)
            cv2.putText(img, "Button 3", (x + 30, y + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
        self.img = img

    def move(self, dx):
        self.dx = dx
        self.render()

    def elements(self):
        return number_marks(Element(0, r, l, Rect(*b)) for r, l, b in make_frames.layout(self.dx))

    def label_at(self, x, y):
        for e in self.elements():
            if e.rect.left <= x < e.rect.right and e.rect.top <= y < e.rect.bottom:
                return e.label
        return None


class Grabber:
    def __init__(self, scene):
        self.scene, self.n = scene, 0

    def grab(self):
        self.n += 1
        return Frame(self.n, trace.now_ns(), self.scene.img, WIN, {"grab_ms": 1.0})


class SceneUIA:
    def __init__(self, scene):
        self.scene = scene

    def elements(self, frame):
        return self.scene.elements()


class ScriptedModel:
    """Each call yields its script, one command per ``delay`` seconds."""

    def __init__(self, scripts, delay=0.05, first_delay=None):
        self.scripts, self.delay = list(scripts), delay
        self.first_delay = delay if first_delay is None else first_delay
        self.calls = []
        self.images = []

    async def stream(self, image, instruction, elements=(), request_id=None, on_sent=None):
        self.calls.append((instruction, list(elements), request_id))
        self.images.append(image)
        trace.event("request_sent", req=request_id)
        if on_sent:
            on_sent()
        try:
            script = self.scripts.pop(0) if self.scripts else [{"action": "wait", "ms": 1}]
            for i, obj in enumerate(script):
                await asyncio.sleep(self.first_delay if i == 0 else self.delay)
                trace.event("command_complete", req=request_id, index=i)
                yield Command(obj["action"], {k: v for k, v in obj.items() if k != "action"},
                              i, trace.now_ns(), json.dumps(obj))
        finally:
            trace.event("stream_end", req=request_id)


class Backend:
    def __init__(self, scene):
        self.scene, self.clicks = scene, []

    def click(self, x, y, count=1):
        trace.event("backend_click", x=x, y=y)
        self.clicks.append(self.scene.label_at(x, y))

    def type_text(self, text):
        pass

    def key(self, keys):
        pass

    def scroll(self, x, y, dx, dy):
        pass


class Guard:
    def rect(self):
        return WIN

    def owns_point(self, x, y):
        return True

    def is_foreground(self):
        return True

    def ensure_foreground(self):
        return True


@pytest.fixture
def trace_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    trace.configure(p)
    yield p
    trace.close()


def read_events(path):
    trace.close()
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def make(model, scene=None, stop_on=None, on_request=None, settings=S):
    scene = scene or Scene()
    backend = Backend(scene)
    ex = Executor(Guard(), backend, settings, sleep=lambda s: None)
    stop = (lambda: stop_on in backend.clicks) if stop_on else None
    agent = PipelinedAgent(lambda: Grabber(scene), SceneUIA(scene), model, ex, settings,
                           stop_check=stop, on_model_request=on_request)
    return agent, backend, scene


def max_inflight(ev):
    level = peak = 0
    for e in ev:
        if e["event"] in ("request_sent", "stream_end"):
            level += 1 if e["event"] == "request_sent" else -1
            peak = max(peak, level)
    return peak


async def test_click_task_passes_with_one_stream(trace_file):
    model = ScriptedModel([[{"action": "click", "mark": B3}]])
    agent, backend, _ = make(model, stop_on="Button 3")
    r = await agent.run("click Button 3", max_steps=3, timeout_s=5)
    assert r.reason == "stop_check" and backend.clicks == ["Button 3"]
    assert r.model_calls == 1 and r.max_inflight == 1 and r.first_action_ms is not None
    ev = read_events(trace_file)
    assert max(e["inflight"] for e in ev if e["event"] == "stream_open") == 1
    names = [e["event"] for e in ev]
    for n in ("step_capture", "step_model", "step_execute", "step_end", "first_action", "run_end"):
        assert n in names
    assert next(e for e in ev if e["event"] == "step_capture")["marks_ms"] is not None


async def test_commands_execute_while_stream_is_still_generating(trace_file):
    model = ScriptedModel([[{"action": "click", "mark": B3}, {"action": "wait", "ms": 1},
                            {"action": "wait", "ms": 1}]], delay=0.1)
    agent, backend, _ = make(model)
    await agent.run("click Button 3", max_steps=1, timeout_s=5)
    ev = read_events(trace_file)
    click = next(e["t_ns"] for e in ev if e["event"] == "backend_click")
    last_cmd = max(e["t_ns"] for e in ev if e["event"] == "command_complete")
    end = next(e["t_ns"] for e in ev if e["event"] == "stream_end")
    assert click < last_cmd < end  # pipelined: acted before the response finished


async def test_only_one_stream_in_flight_while_frames_keep_changing(trace_file):
    model = ScriptedModel([[{"action": "wait", "ms": 1}] * 3, [{"action": "wait", "ms": 1}] * 3,
                           [{"action": "done"}]], delay=0.05)
    agent, _, scene = make(model)

    async def churn():  # the page keeps changing during every stream
        for i in range(40):
            scene.move((i % 2) * 150)  # large enough to pass the change gate
            await asyncio.sleep(0.02)

    churner = asyncio.create_task(churn())
    r = await agent.run("keep going", max_steps=3, timeout_s=5)
    churner.cancel()
    ev = read_events(trace_file)
    assert r.model_calls >= 2
    assert max_inflight(ev) == 1 and r.max_inflight == 1
    opens = [e["inflight"] for e in ev if e["event"] == "stream_open"]
    assert opens and max(opens) == 1
    # each stream opens only after the previous one closed
    seq = [e["event"] for e in ev if e["event"] in ("stream_open", "stream_close")]
    assert seq == ["stream_open", "stream_close"] * (len(seq) // 2)


async def test_intent_change_cancels_stream_and_drops_old_version(trace_file):
    model = ScriptedModel([[{"action": "wait", "ms": 1}] * 10, [{"action": "done"}]], delay=0.05)
    agent, _, _ = make(model)

    async def correct():
        await asyncio.sleep(0.2)
        agent.state.set_intent("do something else entirely", is_final=True)

    task = asyncio.create_task(correct())
    r = await agent.run("do the first thing", max_steps=2, timeout_s=5)
    await task
    ev = read_events(trace_file)
    closes = [e["outcome"] for e in ev if e["event"] == "stream_close"]
    assert closes[0] == "cancelled_intent"
    assert r.reason == "done" and model.calls[1][0] == "do something else entirely"
    assert max_inflight(ev) == 1


async def test_queued_command_with_old_intent_version_is_dropped(trace_file):
    model = ScriptedModel([])
    agent, backend, scene = make(model)
    await agent.wait_ready(2)
    agent.state.set_intent("click Button 3", True)
    seen = agent.state.latest
    old = agent.state.intent.version
    agent.state.set_intent("click Button 7 instead", True)
    await agent._execute_one(QueuedCommand(Command("click", {"mark": B3}, 0, trace.now_ns(), ""),
                                           seen, old, 1))
    agent._finished.set()
    agent._observe_task.cancel()
    assert not backend.clicks and agent.state.counters.version_drops == 1
    ev = read_events(trace_file)
    assert next(e for e in ev if e["event"] == "exec_drop")["reason"].startswith("old_intent")


async def test_moving_target_is_refound_and_clicked_at_new_position(trace_file):
    """T4 shape: the target moves 150 px after the frame is sent. The command
    refers to the old frame; the executor re-finds it by role + label in the
    current slot and clicks it where it is now (the decoy is never hit)."""
    scene = Scene()
    moved = []

    def on_request(step):
        if step == 1:
            async def shift():
                await asyncio.sleep(0.05)
                scene.move(150)
                moved.append(trace.now_ns())
            asyncio.get_running_loop().create_task(shift())

    model = ScriptedModel([[{"action": "click", "mark": B3}]], first_delay=0.3)
    agent, backend, _ = make(model, scene, stop_on="Button 3", on_request=on_request)
    r = await agent.run("click Button 3", max_steps=2, timeout_s=5)
    assert moved and backend.clicks == ["Button 3"] and r.reason == "stop_check"
    ev = read_events(trace_file)
    fire = next(e for e in ev if e["event"] == "exec_fire")
    x, y, w, h = make_frames.layout(150)[6][2]
    assert fire["x"] == x + w // 2 and fire["seen_frame"] < fire["current_frame"]


async def test_stale_target_is_dropped_then_replanned_and_succeeds(trace_file):
    """The target is repainted while the model generates (a change too small
    for the frame gate): the fresh view before the click shows it, the crop
    check drops the click, the stream is abandoned, infer re-plans."""
    scene = Scene()

    def on_request(step):
        if step == 1:
            async def repaint():
                await asyncio.sleep(0.05)
                scene.cover = True
                scene.render()
            asyncio.get_running_loop().create_task(repaint())

    model = ScriptedModel([[{"action": "click", "mark": B3}, {"action": "wait", "ms": 1}],
                           [{"action": "click", "mark": B3}]], first_delay=0.3)
    agent, backend, _ = make(model, scene, stop_on="Button 3", on_request=on_request)
    r = await agent.run("click Button 3", max_steps=3, timeout_s=5)
    assert r.stale_drops >= 1 and backend.clicks == ["Button 3"] and r.reason == "stop_check"
    assert r.model_calls == 2
    ev = read_events(trace_file)
    drop = next(e for e in ev if e["event"] == "exec_drop")
    assert drop["reason"].startswith("stale: crop changed")
    assert any(e["event"] == "replan" for e in ev)
    assert max_inflight(ev) == 1


async def test_no_intent_no_model_calls(trace_file):
    model = ScriptedModel([])
    agent, _, scene = make(model)
    await agent.wait_ready(2)
    for dx in (0, 40, 80, 120):  # the page changes, but nobody asked for anything
        scene.move(dx)
        await asyncio.sleep(0.05)
    assert agent.state.counters.accepted >= 2 and model.calls == []
    agent._finished.set()
    agent._observe_task.cancel()


async def test_timeout_and_max_steps(trace_file):
    model = ScriptedModel([[{"action": "wait", "ms": 1}]])
    agent, _, _ = make(model)
    r = await agent.run("wait", max_steps=1, timeout_s=3)
    assert r.reason == "max_steps" and r.model_calls == 1
    model2 = ScriptedModel([[{"action": "wait", "ms": 1}]], first_delay=2.0)
    agent2, _, _ = make(model2)
    r2 = await agent2.run("wait", max_steps=1, timeout_s=0.3)
    assert r2.reason == "timeout"


async def test_observe_pre_encodes_so_infer_never_encodes(trace_file, monkeypatch):
    from rcua import agent_pipelined
    from rcua.model_client import EncodedImage

    threads = []
    real = agent_pipelined.encode_frame

    def spy(*a, **kw):
        import threading
        threads.append(threading.current_thread().name)
        return real(*a, **kw)

    monkeypatch.setattr(agent_pipelined, "encode_frame", spy)
    model = ScriptedModel([[{"action": "click", "mark": B3}]])
    agent, backend, _ = make(model, stop_on="Button 3")
    await agent.wait_ready(2)
    slot = agent.state.latest
    assert isinstance(slot.encoded, EncodedImage) and slot.encoded.jpeg[:2] == b"\xff\xd8"
    assert max(slot.encoded.w, slot.encoded.h) == S.model_image_max_px
    r = await agent.run("click Button 3", max_steps=1, timeout_s=5)
    assert r.reason == "stop_check"
    # the model got the prepared bytes; every encode ran on the observe thread
    assert isinstance(model.images[0], EncodedImage)
    assert threads and all(t.startswith("observe") for t in threads)
    cap = next(e for e in read_events(trace_file) if e["event"] == "step_capture")
    assert cap["encode_ms"] is not None and cap["render_ms"] is not None
    assert cap["prepare_on_path_ms"] < 5


async def test_uia_warmed_on_observe_thread_before_first_timed_marks(trace_file):
    import threading
    import time as _time

    class WarmUIA(SceneUIA):
        def __init__(self, scene):
            super().__init__(scene)
            self.log = []

        def warm(self):
            _time.sleep(0.3)  # the slow first call
            self.log.append(("warm", threading.current_thread().name))

        def elements(self, frame):
            self.log.append(("elements", threading.current_thread().name))
            return super().elements(frame)

    scene = Scene()
    model = ScriptedModel([[{"action": "click", "mark": B3}]])
    backend = Backend(scene)
    uia = WarmUIA(scene)
    agent = PipelinedAgent(lambda: Grabber(scene), uia, model, Executor(Guard(), backend, S), S,
                           stop_check=lambda: "Button 3" in backend.clicks)
    r = await agent.run("click Button 3", max_steps=1, timeout_s=5)
    assert r.reason == "stop_check"
    assert uia.log[0][0] == "warm" and sum(1 for k, _ in uia.log if k == "warm") == 1
    assert {t for _, t in uia.log} == {uia.log[0][1]} and uia.log[0][1].startswith("observe")
    ev = read_events(trace_file)
    cap = next(e for e in ev if e["event"] == "step_capture")
    assert cap["marks_ms"] < 100  # the 300 ms warm-up is not inside any timed step
    run_start = next(e["t_ns"] for e in ev if e["event"] == "run_start")
    assert r.first_action_ms < 300 and run_start > 0
