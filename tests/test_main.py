from pathlib import Path

import pytest

from rcua.main import format_breakdown, load_tasks, main, step_breakdown

BENCH = Path(__file__).resolve().parents[1] / "bench"


def test_load_tasks():
    assert load_tasks(BENCH)["t1"]["page"] == "t1.html"


def test_cli_rejects_unknown_mode_and_task(capsys):
    with pytest.raises(SystemExit):
        main(["--mode", "pipelined", "--task", "t1"])
    with pytest.raises(SystemExit):
        main(["--mode", "sequential", "--task", "t9"])
    assert "unknown task" in capsys.readouterr().err


def test_step_breakdown_joins_steps_with_model_requests():
    ev = [
        {"event": "run_start", "t_ns": 0},
        {"event": "step_start", "step": 1, "t_ns": 1},
        {"event": "step_capture", "step": 1, "grab_ms": 9.5, "marks_ms": 41.0, "render_ms": 6.2,
         "ms": 56.7, "n_elements": 12, "frame_id": 1, "t_ns": 2},
        {"event": "request_sent", "req": "s1", "encode_ms": 8.1, "t_ns": 3},
        {"event": "first_token", "req": "s1", "ttft_ms": 610.0, "t_ns": 4},
        {"event": "stream_end", "req": "s1", "total_ms": 640.0, "prompt_tokens": 2700,
         "output_tokens": 10, "t_ns": 5},
        {"event": "step_model", "step": 1, "ms": 652.0, "first_cmd_ms": 645.0,
         "commands": [{"action": "click", "mark": 7}], "t_ns": 6},
        {"event": "step_execute", "step": 1, "ms": 60.0, "refresh_ms": 45.0,
         "results": [{"action": "click", "status": "fired", "reason": None}], "t_ns": 7},
        {"event": "step_end", "step": 1, "ms": 770.0, "t_ns": 8},
    ]
    rows = step_breakdown(ev)
    assert len(rows) == 1
    r = rows[0]
    assert (r["grab_ms"], r["marks_ms"], r["ttft_ms"], r["model_ms"], r["execute_ms"], r["step_ms"]) == (
        9.5, 41.0, 610.0, 652.0, 60.0, 770.0)
    assert r["prompt_tokens"] == 2700 and r["encode_ms"] == 8.1
    table = format_breakdown(rows)
    assert table.splitlines()[0].startswith("| step | elements | grab | marks")
    assert "| 1 | 12 | 10 | 41 | 6 | 57 | 8 | 610 | 652 | 60 | 770 |" in table
