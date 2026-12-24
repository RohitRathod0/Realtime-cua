import importlib.util
import json
import re
from pathlib import Path

import httpx
import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench"


def load_server():
    spec = importlib.util.spec_from_file_location("bench_server", BENCH / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def server():
    mod = load_server()
    srv, state = mod.serve_in_thread("127.0.0.1", 0)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield url, state
    srv.shutdown()
    srv.server_close()


def test_tasks_json_defines_t1():
    tasks = json.loads((BENCH / "tasks" / "tasks.json").read_text(encoding="utf-8"))
    t1 = tasks["t1"]
    assert t1["instruction"] == "Click the blue Continue button"
    assert t1["success_flag"] == "continue_clicked"
    assert (BENCH / "tasks" / t1["page"]).is_file()


def test_serves_t1_page_with_12_buttons(server):
    url, _ = server
    r = httpx.get(f"{url}/tasks/t1.html")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    html = r.text
    assert "<title>RCUA T1 Click</title>" in html
    rows = re.findall(r'\["([A-Za-z]+)", "([a-z]+)", "([a-z-]+)"\]', html)
    assert len(rows) == 12
    continues = [(c, i) for label, c, i in rows if label == "Continue"]
    assert sorted(continues) == [("blue", "continue-blue"), ("green", "continue-green"),
                                 ("grey", "continue-grey")]


def test_state_flags_and_reset(server):
    url, _ = server
    httpx.post(f"{url}/reset", json={"task": "t1"})
    assert httpx.get(f"{url}/state").json() == {"task": "t1", "flags": {}, "events": []}
    httpx.post(f"{url}/event", json={"task": "t1", "action": "click", "target": "cancel", "flag": None})
    s = httpx.get(f"{url}/state").json()
    assert s["flags"] == {} and [e["target"] for e in s["events"]] == ["cancel"]
    httpx.post(f"{url}/event", json={"task": "t1", "action": "click", "target": "continue-blue",
                                     "flag": "continue_clicked"})
    assert httpx.get(f"{url}/state").json()["flags"] == {"continue_clicked": True}
    httpx.post(f"{url}/reset", json={})
    assert httpx.get(f"{url}/state").json()["flags"] == {}


def test_no_path_traversal_or_unknown_routes(server):
    url, _ = server
    assert httpx.get(f"{url}/tasks/../server.py").status_code == 404
    assert httpx.get(f"{url}/tasks/%2e%2e/server.py").status_code == 404
    assert httpx.get(f"{url}/nope").status_code == 404
    assert httpx.post(f"{url}/nope").status_code == 404


def test_control_schedules_target_shift(server):
    url, _ = server
    assert httpx.get(f"{url}/control").json() == {"shift_at": None}
    import time
    before = time.time() * 1000
    r = httpx.post(f"{url}/control", json={"shift_in_ms": 300}).json()
    assert before + 290 <= r["shift_at"] <= time.time() * 1000 + 310
    assert httpx.get(f"{url}/control").json()["shift_at"] == r["shift_at"]
    assert httpx.post(f"{url}/control", json={}).status_code == 400
    httpx.post(f"{url}/reset", json={"task": "t4"})
    assert httpx.get(f"{url}/control").json() == {"shift_at": None}


def test_t4_page_swaps_confirm_and_delete(server):
    url, _ = server
    html = httpx.get(f"{url}/tasks/t4.html").text
    assert "<title>RCUA T4 Moving target</title>" in html
    assert '["Confirm", "green", "confirm", 150]' in html and '["Delete", "red", "delete", 300]' in html
    assert 'el.confirm.style.left = "300px"; el.delete.style.left = "150px"' in html
    tasks = json.loads((BENCH / "tasks" / "tasks.json").read_text(encoding="utf-8"))
    assert tasks["t4"]["shift_on_first_request_ms"] == 300 and tasks["t4"]["fail_targets"] == ["delete"]


def test_t5_page_has_settings_and_profile_links_and_records_which_opened(server):
    url, state = server
    html = httpx.get(f"{url}/tasks/t5.html").text
    assert "<title>RCUA T5 Correction</title>" in html
    assert '["Settings", "settings"]' in html and '["Profile", "profile"]' in html
    assert 'document.createElement("a")' in html  # links, not buttons
    assert 'id + "_opened"' in html
    tasks = json.loads((BENCH / "tasks" / "tasks.json").read_text(encoding="utf-8"))
    t5 = tasks["t5"]
    assert t5["success_flag"] == "profile_opened" and t5["fail_targets"] == ["settings"]
    assert (BENCH.parent / t5["voice"]).is_file()
    # the server records which page opened (what the page's fetch posts)
    httpx.post(f"{url}/reset", json={"task": "t5"})
    httpx.post(f"{url}/event", json={"task": "t5", "action": "click", "target": "settings",
                                     "flag": "settings_opened"})
    s = httpx.get(f"{url}/state").json()
    assert s["flags"] == {"settings_opened": True}
    assert [e["target"] for e in s["events"]] == ["settings"]
