"""Local benchmark server: serves the task pages and records what was clicked.

    python bench/server.py --port 8765

Endpoints
  GET  /tasks/<file>   a task page from bench/tasks/
  POST /event          {"task", "action", "target", "flag"?}; a non-null flag is
                       set to true (e.g. "continue_clicked")
  GET  /state          {"task", "flags": {...}, "events": [...]}; the success check
  POST /reset          {"task"?}: clear events, flags and control before a run
  POST /control        {"shift_in_ms": N}: tell the page to move its target N ms from now
  GET  /control        {"shift_at": epoch ms or null}; polled by moving-target pages

Pages report clicks back with fetch(), so the success check is exact and does
not depend on reading the screen.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TASKS_DIR = Path(__file__).resolve().parent / "tasks"
_TYPES = {".html": "text/html; charset=utf-8", ".json": "application/json", ".js": "text/javascript"}


class BenchState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self, task: str | None = None) -> None:
        with self._lock:
            self.task = task
            self.flags: dict[str, bool] = {}
            self.events: list[dict] = []
            self.shift_at: float | None = None

    def schedule_shift(self, in_ms: float) -> float:
        with self._lock:
            self.shift_at = time.time() * 1000 + in_ms
            return self.shift_at

    def record(self, event: dict) -> None:
        with self._lock:
            event = {**event, "t": time.time()}
            self.events.append(event)
            if event.get("flag"):
                self.flags[str(event["flag"])] = True

    def snapshot(self) -> dict:
        with self._lock:
            return {"task": self.task, "flags": dict(self.flags), "events": list(self.events)}


def make_handler(state: BenchState, tasks_dir: Path):
    tasks_dir = tasks_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the console quiet
            pass

        def _json(self, obj, status=HTTPStatus.OK) -> None:
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                obj = json.loads(self.rfile.read(n))
            except json.JSONDecodeError:
                return {}
            return obj if isinstance(obj, dict) else {}

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/state":
                return self._json(state.snapshot())
            if path == "/control":
                return self._json({"shift_at": state.shift_at})
            if path.startswith("/tasks/"):
                f = (tasks_dir / path[len("/tasks/"):]).resolve()
                if f.parent == tasks_dir and f.is_file() and f.suffix in _TYPES:
                    data = f.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", _TYPES[f.suffix])
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            body = self._body()
            if path == "/event":
                state.record(body)
                return self._json({"ok": True})
            if path == "/reset":
                state.reset(body.get("task"))
                return self._json({"ok": True})
            if path == "/control":
                try:
                    in_ms = float(body["shift_in_ms"])
                except (KeyError, TypeError, ValueError):
                    return self._json({"error": "shift_in_ms required"}, HTTPStatus.BAD_REQUEST)
                return self._json({"shift_at": state.schedule_shift(in_ms)})
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def make_server(host: str = "127.0.0.1", port: int = 8765, tasks_dir: Path = TASKS_DIR
                ) -> tuple[ThreadingHTTPServer, BenchState]:
    state = BenchState()
    srv = ThreadingHTTPServer((host, port), make_handler(state, tasks_dir))
    srv.daemon_threads = True
    return srv, state


def serve_in_thread(host: str = "127.0.0.1", port: int = 8765, tasks_dir: Path = TASKS_DIR
                    ) -> tuple[ThreadingHTTPServer, BenchState]:
    srv, state = make_server(host, port, tasks_dir)
    threading.Thread(target=srv.serve_forever, name="bench-server", daemon=True).start()
    return srv, state


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv, _ = make_server(a.host, a.port)
    print(f"serving {TASKS_DIR} on http://{a.host}:{srv.server_address[1]}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
