"""Stdlib-only JSON-lines worker client for persistent dual-venv GPU subprocesses.

Keeps stdout strictly protocol-clean and routes worker stderr to a log buffer/file.
Thread-safe, lazy-spawning, crash-tolerant (single auto-restart), with clean SIGTERM teardown.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class WorkerClient:
    """Manages one persistent Python worker subprocess speaking JSON-lines over stdin/stdout."""

    def __init__(
        self,
        python_exe: str,
        worker_script: str,
        env_extra: Optional[Dict[str, str]] = None,
        startup_timeout: float = 90.0,
        call_timeout: float = 120.0,
        log_path: Optional[str] = None,
    ) -> None:
        self.python_exe = python_exe
        self.worker_script = worker_script
        self.env_extra = dict(env_extra or {})
        self.startup_timeout = float(startup_timeout)
        self.call_timeout = float(call_timeout)
        self.log_path = log_path
        self._proc: Optional[subprocess.Popen[str]] = None
        self._log_fp: Any = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._restarts = 0

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _spawn(self) -> None:
        if self.is_alive():
            return
        env = dict(os.environ)
        env.update(self.env_extra)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("PYTHONUNBUFFERED", "1")
        if self.log_path:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = open(self.log_path, "a", encoding="utf-8")
            stderr_target: Any = self._log_fp
        else:
            stderr_target = subprocess.DEVNULL
        self._proc = subprocess.Popen(
            [self.python_exe, "-u", self.worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_target,
            text=True,
            bufsize=1,
            env=env,
        )

    def call(self, cmd: str, args: Optional[Dict[str, Any]] = None, _allow_retry: bool = True) -> Dict[str, Any]:
        with self._lock:
            try:
                if not self.is_alive():
                    self._spawn()
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                req_id = self._next_id
                self._next_id += 1
                payload = json.dumps({"id": req_id, "cmd": cmd, "args": args or {}})
                self._proc.stdin.write(payload + "\n")
                self._proc.stdin.flush()

                # Read until matching JSON response line
                t_start = time.perf_counter()
                while True:
                    if (time.perf_counter() - t_start) > self.call_timeout:
                        raise TimeoutError(f"worker call '{cmd}' timed out after {self.call_timeout}s")
                    line = self._proc.stdout.readline()
                    if not line:
                        rc = self._proc.poll()
                        raise RuntimeError(f"worker exited unexpectedly (rc={rc}) during '{cmd}'")
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(msg, dict) and msg.get("id") == req_id:
                        return msg.get("result", {"ok": False, "error": "missing result"})
            except Exception as exc:
                self._close_locked()
                if _allow_retry and self._restarts < 1:
                    self._restarts += 1
                    return self.call(cmd, args, _allow_retry=False)
                return {"ok": False, "error": f"worker error: {exc}"}

    def _close_locked(self) -> None:
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.poll() is None:
                    if proc.stdin:
                        try:
                            proc.stdin.write(json.dumps({"id": 0, "cmd": "shutdown", "args": {}}) + "\n")
                            proc.stdin.flush()
                        except Exception:
                            pass
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.send_signal(signal.SIGTERM)
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=2.0)
            except Exception:
                pass
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()


def send_json_response(req_id: Any, result: Dict[str, Any], stream: Any) -> None:
    stream.write(json.dumps({"id": req_id, "result": result}) + "\n")
    stream.flush()
