#!/usr/bin/env python3
"""Optional companion idle-filler runner for gpu-gate (`P1` work-stealing loop).

Polls `<gpu-gate>/health` and dispatches small micro-batches to configured local
batch workers only when:
  1. Upstream is healthy (`upstream_ok == true`),
  2. No inference request is active (`in_flight is None`) and queues are empty,
  3. Host CPU load and swap pressure are below thresholds.

Zero external dependencies (Python 3.11+ stdlib).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shlex
import signal
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HOME = Path.home()
DEFAULT_GATE_URL = os.environ.get("GPU_GATE_URL", "http://127.0.0.1:8010").rstrip("/")
DEFAULT_LOCK_PATH = Path(
    os.environ.get("GPU_GATE_FILLER_LOCK", str(HOME / ".local" / "state" / "gpu-gate" / "idle-filler.lock"))
)


@dataclass(frozen=True)
class WorkerSpec:
    name: str
    command: list[str]
    workdir: Path


def load_workers_from_config(config_path: Path | None, inline_commands: list[str]) -> list[WorkerSpec]:
    workers: list[WorkerSpec] = []
    if config_path and config_path.is_file():
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        for idx, item in enumerate(raw if isinstance(raw, list) else []):
            if not isinstance(item, dict):
                continue
            cmd = item.get("command")
            if isinstance(cmd, str):
                cmd_list = shlex.split(cmd)
            elif isinstance(cmd, list):
                cmd_list = [str(c) for c in cmd]
            else:
                continue
            if not cmd_list:
                continue
            workers.append(
                WorkerSpec(
                    name=str(item.get("name") or f"worker-{idx + 1}"),
                    command=cmd_list,
                    workdir=Path(os.path.expanduser(str(item.get("workdir") or "."))).resolve(),
                )
            )
    for idx, raw_cmd in enumerate(inline_commands):
        parts = shlex.split(raw_cmd)
        if parts:
            workers.append(WorkerSpec(name=f"cli-worker-{idx + 1}", command=parts, workdir=Path.cwd()))
    return workers


def host_under_pressure(*, max_load_1m: float = 12.0, max_swap_gb: float = 6.0) -> tuple[bool, str]:
    """Yield idle-filling when host CPU load or swap usage is elevated."""
    try:
        load1 = os.getloadavg()[0]
        if load1 > max_load_1m:
            return True, f"load1={load1:.1f}>{max_load_1m}"
    except OSError:
        pass
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=2)
        for tok in out.split():
            if tok.endswith("M") and "used" in out.split(tok)[0].split()[-2:]:
                used_gb = float(tok[:-1]) / 1024.0
                if used_gb > max_swap_gb:
                    return True, f"swap={used_gb:.1f}GB>{max_swap_gb}GB"
                break
    return False, ""


def check_gate_idle(gate_url: str, *, timeout_sec: float = 2.5) -> tuple[bool, dict[str, Any]]:
    url = f"{gate_url.rstrip('/')}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return False, {"error": str(exc)}
    if not data.get("upstream_ok"):
        return False, data
    q = data.get("queue_depth_by_priority") or {}
    queued_total = sum(int(q.get(k, 0)) for k in ("0", "1", "2"))
    return (data.get("in_flight") is None and queued_total == 0), data


def parse_processed_count(stdout_text: str) -> int | None:
    raw = (stdout_text or "").strip()
    if not raw:
        return None
    start = raw.rfind("{")
    if start == -1:
        return None
    try:
        obj = json.loads(raw[start:])
    except json.JSONDecodeError:
        return None
    for key in ("processed_this_run", "succeeded", "processed", "completed"):
        val = obj.get(key)
        if isinstance(val, int):
            return val
    return None


def run_micro_batch(spec: WorkerSpec, *, gate_url: str, timeout_sec: int = 360) -> dict[str, Any]:
    env = os.environ.copy()
    env["GPU_GATE_URL"] = gate_url
    env.setdefault("OPENAI_BASE_URL", f"{gate_url.rstrip('/')}/p1/v1")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            spec.command,
            cwd=str(spec.workdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        rc = proc.returncode
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
    except subprocess.TimeoutExpired:
        rc = 124
        stdout = ""
        stderr = f"timeout after {timeout_sec}s"
    except OSError as exc:
        rc = 127
        stdout = ""
        stderr = str(exc)
    processed = parse_processed_count(stdout)
    return {
        "ts": datetime.now(UTC).isoformat(),
        "runner": "gpu-idle-filler",
        "worker": spec.name,
        "rc": rc,
        "processed": processed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stderr_tail": stderr.strip()[-200:] if rc != 0 else "",
    }


@contextlib.contextmanager
def try_single_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()} {datetime.now(UTC).isoformat()}\n".encode("ascii"))
        yield True
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Idle-only work-stealing companion runner for gpu-gate")
    ap.add_argument("--gate-url", default=DEFAULT_GATE_URL)
    ap.add_argument("--config", type=Path, help="JSON array of {name, command, workdir} worker definitions")
    ap.add_argument("--command", action="append", default=[], help="Inline worker command (repeatable)")
    ap.add_argument("--poll-sec", type=float, default=3.0)
    ap.add_argument("--empty-backoff-sec", type=float, default=300.0)
    ap.add_argument("--max-load", type=float, default=12.0)
    ap.add_argument("--max-swap-gb", type=float, default=6.0)
    ap.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--once", action="store_true", help="Run at most one batch when idle and exit")
    args = ap.parse_args(argv)

    workers = load_workers_from_config(args.config, args.command)
    if not workers:
        print(json.dumps({"runner": "gpu-idle-filler", "status": "no_workers_configured"}))
        return 0

    stop = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    cooldown_until: dict[str, float] = {w.name: 0.0 for w in workers}
    cursor = 0

    with try_single_lock(args.lock_path) as acquired:
        if not acquired:
            print(json.dumps({"runner": "gpu-idle-filler", "status": "already_running"}))
            return 0

        while not stop:
            now = time.monotonic()
            eligible = [
                (idx, workers[(cursor + idx) % len(workers)])
                for idx in range(len(workers))
                if cooldown_until[workers[(cursor + idx) % len(workers)].name] <= now
            ]
            if not eligible:
                if args.once:
                    return 0
                time.sleep(min(args.poll_sec, 10.0))
                continue

            pressured, reason = host_under_pressure(
                max_load_1m=args.max_load,
                max_swap_gb=args.max_swap_gb,
            )
            if pressured:
                if args.once:
                    print(json.dumps({"runner": "gpu-idle-filler", "status": "host_pressure_skipped", "reason": reason}))
                    return 0
                time.sleep(30.0)
                continue

            idle, _health = check_gate_idle(args.gate_url)
            if not idle:
                if args.once:
                    print(json.dumps({"runner": "gpu-idle-filler", "status": "gpu_busy_skipped"}))
                    return 0
                time.sleep(args.poll_sec)
                continue

            offset, chosen = eligible[0]
            cursor = (cursor + offset + 1) % len(workers)
            result = run_micro_batch(chosen, gate_url=args.gate_url)
            print(json.dumps(result), flush=True)

            if result.get("processed") == 0 or result.get("rc") not in (0, None):
                cooldown_until[chosen.name] = time.monotonic() + args.empty_backoff_sec

            if args.once:
                return 0
            time.sleep(1.0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
