import json
import threading
import time

import pytest

from rcua import trace
from rcua.config import Settings


@pytest.fixture(autouse=True)
def _reset_tracer():
    yield
    trace.close()


def read_lines(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def test_event_writes_one_jsonl_line(tmp_path):
    p = tmp_path / "t.jsonl"
    trace.configure(p)
    before = time.perf_counter_ns()
    t = trace.event("x", k="v", n=3)
    after = time.perf_counter_ns()
    assert before <= t <= after  # timestamp is on the perf_counter_ns clock
    lines = read_lines(p)
    assert len(lines) == 1
    assert lines[0] == {"t_ns": t, "event": "x", "k": "v", "n": 3}
    assert isinstance(lines[0]["t_ns"], int)


def test_timestamps_are_monotonic_ns(tmp_path):
    p = tmp_path / "t.jsonl"
    trace.configure(p)
    for i in range(200):
        trace.event("tick", i=i)
    ts = [r["t_ns"] for r in read_lines(p)]
    assert ts == sorted(ts)
    # nanosecond resolution: 200 back-to-back events are not all one tick
    assert len(set(ts)) > 1


def test_non_json_values_are_stringified(tmp_path):
    p = tmp_path / "t.jsonl"
    trace.configure(p)
    trace.event("obj", path=tmp_path)
    assert read_lines(p)[0]["path"] == str(tmp_path)


def test_threads_do_not_interleave_lines(tmp_path):
    p = tmp_path / "t.jsonl"
    tracer = trace.Tracer(p)
    def work(w):
        for i in range(250):
            tracer.event("w", worker=w, i=i, pad="x" * 200)
    threads = [threading.Thread(target=work, args=(w,)) for w in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    tracer.close()
    assert len(read_lines(p)) == 1000


def test_closed_tracer_raises(tmp_path):
    tracer = trace.Tracer(tmp_path / "t.jsonl")
    tracer.close()
    with pytest.raises(RuntimeError):
        tracer.event("late")


def test_config_loads_defaults_without_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no .env here
    for key in list(__import__("os").environ):
        if key.startswith("RCUA_") or key == "NVIDIA_API_KEY":
            monkeypatch.delenv(key)
    s = Settings()
    assert s.frame_diff_threshold == 0.02
    assert s.max_cmd_age_ms == 1500
    assert s.model_image_max_px == 1024
    assert s.nvidia_api_key.get_secret_value() == ""


def test_config_reads_env_override(monkeypatch):
    monkeypatch.setenv("RCUA_MAX_CMD_AGE_MS", "900")
    assert Settings(_env_file=None).max_cmd_age_ms == 900


def test_event_without_configure_uses_config_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from rcua.config import get_settings
    get_settings.cache_clear()
    monkeypatch.setenv("RCUA_TRACE_PATH", str(tmp_path / "auto" / "t.jsonl"))
    trace.event("auto")
    get_settings.cache_clear()
    assert read_lines(tmp_path / "auto" / "t.jsonl")[0]["event"] == "auto"
