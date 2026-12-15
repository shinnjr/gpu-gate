"""Tests for extras/gpu_idle_filler.py and repo hygiene."""

from __future__ import annotations

import http.server
import json
import re
import socketserver
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import ClassVar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extras"))

import gpu_idle_filler as filler


class _HealthHandler(http.server.BaseHTTPRequestHandler):
    payload: ClassVar[dict] = {
        "upstream_ok": True,
        "in_flight": None,
        "queue_depth_by_priority": {"0": 0, "1": 0, "2": 0},
    }

    def do_GET(self) -> None:
        if self.path == "/health":
            raw = json.dumps(self.payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


class TestIdleFiller(unittest.TestCase):
    def test_idle_probe_and_once_execution(self) -> None:
        _HealthHandler.payload = {
            "upstream_ok": True,
            "in_flight": None,
            "queue_depth_by_priority": {"0": 0, "1": 0, "2": 0},
        }
        with socketserver.TCPServer(("127.0.0.1", 0), _HealthHandler) as httpd:
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                gate_url = f"http://127.0.0.1:{port}"
                idle, _ = filler.check_gate_idle(gate_url)
                self.assertTrue(idle)

                with tempfile.TemporaryDirectory() as td:
                    lock = Path(td) / "filler.lock"
                    cfg = Path(td) / "workers.json"
                    cfg.write_text(
                        json.dumps(
                            [
                                {
                                    "name": "sample-batch",
                                    "command": [sys.executable, "-c", 'print(\'{"processed_this_run": 3}\')'],
                                    "workdir": td,
                                }
                            ]
                        ),
                        encoding="utf-8",
                    )
                    rc = filler.main([
                        "--gate-url",
                        gate_url,
                        "--config",
                        str(cfg),
                        "--lock-path",
                        str(lock),
                        "--max-load",
                        "10000",
                        "--max-swap-gb",
                        "1000",
                        "--once",
                    ])
                    self.assertEqual(rc, 0)

                _HealthHandler.payload = {
                    "upstream_ok": True,
                    "in_flight": {"priority": 0, "caller": "interactive"},
                    "queue_depth_by_priority": {"0": 0, "1": 0, "2": 0},
                }
                idle_busy, _ = filler.check_gate_idle(gate_url)
                self.assertFalse(idle_busy)
            finally:
                httpd.shutdown()

    def test_repo_hygiene(self) -> None:
        secret_patterns = (
            re.compile(r"\x2fUsers\x2f[A-Za-z0-9._-]+"),
            re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
            re.compile(r"\b(?:sk_live|sk_test|gho_|ghp_|xoxb-|AKIA)[A-Za-z0-9_-]{8,}\b"),
        )
        for path in ROOT.rglob("*"):
            if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn("\u2014", text, f"Em-dash found in {path}")
            self.assertNotIn("\u2013", text, f"En-dash found in {path}")
            for pat in secret_patterns:
                m = pat.search(text)
                if m is not None:
                    self.fail(f"Disallowed literal {m.group(0)!r} found in {path}")


if __name__ == "__main__":
    unittest.main()
