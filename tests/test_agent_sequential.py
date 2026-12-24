import asyncio
import json
import sys
from pathlib import Path

import pytest

from rcua import trace
from rcua.agent_sequential import SequentialAgent
from rcua.capture import Frame, Rect
from rcua.config import Settings
from rcua.executor import Executor
from rcua.marks import Element, number_marks
from rcua.model_client import ModelAPIError
from rcua.parser import Command

FIX = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(FIX))
import make_frames  # noqa: E402

S = Settings(_env_file=None, model_min_interval_s=0)
WIN = Rect(0, 0, 1280, 800)


class FakeGrab:
    def __init__(self):
        self.n = 0
        self.img = make_frames.page()

    def __call__(self):
        self.n += 1
        return Frame(self.n, trace.now_ns(), self.img, WIN)


class FakeUIA:
    def elements(self, frame):
        return number_marks(Element(0, r, l, Rect(*b)) for r, l, b in make_frames.layout())


class ScriptedModel:
    """Yields scripted commands per call, with a delay between them.

    ``errors`` are raised by the first calls, in order (None = no error).
    """

    def __init__(self, script, delay=0.02, error=None, errors=()):
        self.script, self.delay, self.error = list(script), delay, error
        self.errors = list(errors)
        self.calls = []

    async def stream(self, image, instruction, elements=(), request_id=None, on_sent=None):
        self.calls.append((image.shape, instruction, list(elements), request_id))
        if on_sent:
            on_sent()
        trace.event("stream_end", req=request_id)  # stand-in for the client's own event
        if self.errors:
            err = self.errors.pop(0)
            if err:
                raise err
        if self.error:
            raise self.error
        for i, obj in enumerate(self.script.pop(0)):
            await asyncio.sleep(self.delay)
            trace.event("command_complete", req=request_id, index=i)
            yield Command(obj["action"], {k: v for k, v in obj.items() if k != "action"},
                          i, trace.now_ns(), json.dumps(obj))


class FakeBackend:
    def __init__(self):
        self.calls = []

    def click(self, x, y, count=1):
        trace.event("backend_click", x=x, y=y)
        self.calls.append(("click", x, y, count))

    def type_text(self, text):
        self.calls.append(("type", text))

    def key(self, keys):
        self.calls.append(("key", keys))

    def scroll(self, x, y, dx, dy):
        self.calls.append(("scroll", dx, dy))


class FakeGuard:
    def __init__(self, foreground=True):
        self.foreground = foreground

    def rect(self):
        return WIN

    def owns_point(self, x, y):
        return True

    def ensure_foreground(self):
        return self.foreground


@pytest.fixture
def trace_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    trace.configure(p)
    yield p
    trace.close()


def read_events(path):
    trace.close()
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def agent(model, stop_check=None, settings=S, guard=None):
    backend = FakeBackend()
    ex = Executor(guard or FakeGuard(), backend, settings, sleep=lambda s: None)
    return SequentialAgent(FakeGrab(), FakeUIA(), model, ex, settings, stop_check), backend


async def test_one_step_click_then_stop_check(trace_file):
    model = ScriptedModel([[{"action": "click", "mark": 7}]])
    a, backend = agent(model, stop_check=lambda: bool(backend.calls))
    r = await a.run("click Button 3", max_steps=3)
    assert r.reason == "stop_check" and r.model_calls == 1 and len(r.steps) == 1
    x, y, w, h = make_frames.layout()[6][2]
    assert backend.calls == [("click", x + w // 2, y + h // 2, 1)]
    # the model got the marked image and the element list with role + label
    shape, instruction, elements, req = model.calls[0]
    assert shape == (800, 1280, 3) and instruction == "click Button 3" and req == "s1"
    assert (7, "button", "Button 3") in elements
    assert r.first_action_ms is not None and r.first_action_ms > 0


async def test_trace_has_per_step_capture_model_execute_timings(trace_file):
    model = ScriptedModel([[{"action": "click", "mark": 7}], [{"action": "done"}]])
    a, _ = agent(model)
    r = await a.run("click Button 3, then finish", max_steps=3)
    assert r.reason == "done" and r.model_calls == 2
    ev = read_events(trace_file)
    names = [e["event"] for e in ev]
    for n in (1, 2):
        cap = next(e for e in ev if e["event"] == "step_capture" and e["step"] == n)
        mod = next(e for e in ev if e["event"] == "step_model" and e["step"] == n)
        exe = next(e for e in ev if e["event"] == "step_execute" and e["step"] == n)
        for k in ("grab_ms", "marks_ms", "render_ms", "ms"):
            assert cap[k] >= 0
        assert mod["ms"] > 0 and exe["ms"] >= 0
        # stages run strictly one after another
        assert cap["t_ns"] < mod["t_ns"] < exe["t_ns"]
    assert names[0] == "run_start" and names[-1] == "run_end"
    assert sum(1 for x in names if x == "first_action") == 1


async def test_sequential_executes_only_after_full_response(trace_file):
    """The baseline waits for the whole stream: the click fires after the last
    command was parsed, even though the click came first."""
    model = ScriptedModel([[{"action": "click", "mark": 7}, {"action": "wait", "ms": 10},
                            {"action": "wait", "ms": 10}]], delay=0.05)
    a, _ = agent(model)
    await a.run("click Button 3", max_steps=1)
    ev = read_events(trace_file)
    last_cmd = max(e["t_ns"] for e in ev if e["event"] == "command_complete")
    click = next(e["t_ns"] for e in ev if e["event"] == "backend_click")
    assert click > last_cmd


async def test_max_steps_and_dropped_command_replans(trace_file):
    # unknown mark is dropped; the agent re-plans with a new capture next step
    model = ScriptedModel([[{"action": "click", "mark": 99}, {"action": "click", "mark": 7}],
                           [{"action": "wait", "ms": 10}]])
    a, backend = agent(model)
    r = await a.run("click something", max_steps=2)
    assert r.reason == "max_steps" and r.model_calls == 2 and not backend.calls
    assert r.steps[0].results == [("click", "dropped", "invalid: unknown mark 99")]
    assert r.steps[1].frame_id > r.steps[0].frame_id  # fresh frame each step


async def test_model_error_ends_run(trace_file):
    model = ScriptedModel([[]], error=ModelAPIError(429, "rate limited", 3.0))
    a, backend = agent(model)
    r = await a.run("click Button 3")
    assert r.reason == "error" and "429" in r.error and not backend.calls
    assert r.model_calls == 2  # one retry after the 429, which failed too
    ev = read_events(trace_file)
    assert any(e["event"] == "run_error" for e in ev)
    assert next(e for e in ev if e["event"] == "run_end")["reason"] == "error"


async def test_rate_limit_retry_once_then_succeeds(trace_file):
    model = ScriptedModel([[{"action": "click", "mark": 7}]],
                          errors=[ModelAPIError(429, "slow down", 0.05)])
    a, backend = agent(model, stop_check=lambda: True)
    r = await a.run("click Button 3", max_steps=1)
    assert r.reason == "stop_check" and r.model_calls == 2 and len(backend.calls) == 1
    assert [c[3] for c in model.calls] == ["s1", "s1r"]
    ev = read_events(trace_file)
    assert next(e for e in ev if e["event"] == "rate_limited")["wait_ms"] == 50.0
    # the retry wait is not part of the step's model time
    assert next(e for e in ev if e["event"] == "step_model")["ms"] < 50


async def test_non_429_errors_are_not_retried(trace_file):
    model = ScriptedModel([[]], errors=[ModelAPIError(500, "boom")])
    a, _ = agent(model)
    r = await a.run("click Button 3")
    assert r.reason == "error" and r.model_calls == 1


async def test_calls_are_paced_before_capture(trace_file):
    paced = Settings(_env_file=None, model_min_interval_s=0.2)
    model = ScriptedModel([[{"action": "wait", "ms": 1}], [{"action": "done"}]], delay=0)
    a, _ = agent(model, settings=paced)
    r = await a.run("wait, then finish", max_steps=2)
    assert r.reason == "done"
    ev = read_events(trace_file)
    pace = next(e for e in ev if e["event"] == "rate_pace")
    assert pace["step"] == 2 and 0 < pace["wait_ms"] <= 200
    sent = [e["t_ns"] for e in ev if e["event"] == "stream_end"]
    assert (sent[1] - sent[0]) / 1e9 >= 0.19
    # pacing happens before the step starts, so it is outside every stage timing
    start2 = next(e["t_ns"] for e in ev if e["event"] == "step_start" and e["step"] == 2)
    assert pace["t_ns"] < start2


async def test_aborts_when_window_cannot_come_to_front(trace_file):
    model = ScriptedModel([[{"action": "click", "mark": 7}]])
    a, backend = agent(model, guard=FakeGuard(foreground=False))
    r = await a.run("click Button 3")
    assert r.reason == "error" and "foreground" in r.error
    assert r.model_calls == 0 and not model.calls and not backend.calls


async def test_frame_without_marks_is_skipped(trace_file):
    class EmptyThenFull:
        def __init__(self):
            self.n = 0

        def elements(self, frame):
            self.n += 1
            return [] if self.n == 1 else FakeUIA().elements(frame)

    model = ScriptedModel([[{"action": "done"}]])
    ex = Executor(FakeGuard(), FakeBackend(), S, sleep=lambda s: None)
    fast = Settings(_env_file=None, model_min_interval_s=0, empty_frame_retry_s=0)
    a = SequentialAgent(FakeGrab(), EmptyThenFull(), model, ex, fast)
    r = await a.run("finish", max_steps=3)
    assert r.reason == "done" and r.model_calls == 1 and len(model.calls) == 1
    ev = read_events(trace_file)
    assert [e["event"] for e in ev if e["event"] in ("marks_empty", "frame_skipped")] == [
        "marks_empty", "frame_skipped"]
