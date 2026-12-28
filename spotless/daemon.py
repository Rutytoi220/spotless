"""Warm local Unix-socket JSON-lines daemon so multiple clients share one resident host."""

from __future__ import annotations

import json
import os
import signal
import socket
from pathlib import Path
from typing import Any, Dict, Optional

from spotless.config import SpotlessConfig, load_config
from spotless.registry import PluginRegistry, load_registry


def handle_request(reg: PluginRegistry, req: Dict[str, Any]) -> Dict[str, Any]:
    cmd = str(req.get("cmd", "")).strip().lower()
    args = req.get("args") or {}
    if cmd == "ping":
        return {"ok": True, "pong": True}
    if cmd == "status":
        return {"ok": True, **reg.status()}
    if cmd == "plugins":
        return {"ok": True, "loaded_plugins": reg.loaded_names, "errors": reg.errors}
    if cmd == "swap_mode":
        try:
            return {"ok": True, **reg.swap_mode(str(args.get("mode", "motor")))}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
    if cmd == "capture":
        if reg.arms is None:
            return {"ok": False, "error": "arms plugin not installed"}
        return reg.arms.capture(save_path=args.get("save_path"), region=args.get("region"))
    if cmd == "locate":
        if reg.arms is None:
            return {"ok": False, "error": "arms plugin not installed"}
        return reg.arms.locate(str(args.get("target_prompt", "")))
    if cmd == "act":
        if reg.arms is None:
            return {"ok": False, "error": "arms plugin not installed"}
        return reg.arms.act(
            float(args.get("x", 0.0)),
            float(args.get("y", 0.0)),
            str(args.get("action", "click")),
            bool(args.get("dry_run", True)),
        )
    if cmd == "track_target":
        if reg.arms is None:
            return {"ok": False, "error": "arms plugin not installed"}
        return reg.arms.track_step(str(args.get("action", "step")), args.get("target"))
    if cmd == "reason":
        if reg.latent is None:
            return {"ok": False, "error": "latent plugin not installed"}
        return reg.latent.reason(
            str(args.get("prompt", "")),
            mode=str(args.get("mode", "k0")),
            k=args.get("k"),
        )
    if cmd == "memory_update":
        if reg.memory is None:
            return {"ok": False, "error": "latent plugin not installed"}
        return reg.memory.update(args.get("obs_embedding", []))
    if cmd == "memory_reset":
        if reg.memory is None:
            return {"ok": False, "error": "latent plugin not installed"}
        return reg.memory.reset()
    return {"ok": False, "error": f"unknown command: {cmd!r}"}


def run_daemon(config: Optional[SpotlessConfig] = None, stop_flag: Optional[Dict[str, bool]] = None) -> None:
    cfg = config or load_config()
    reg = load_registry(cfg)
    sock_path = Path(cfg.socket_path)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        sock_path.unlink()

    flag = stop_flag if stop_flag is not None else {"stop": False}

    def _on_signal(_signum: int, _frame: Any) -> None:
        flag["stop"] = True

    try:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)
    except ValueError:
        pass  # non-main thread (e.g. unit tests)

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(sock_path))
        srv.listen(8)
        srv.settimeout(0.25)
        while not flag["stop"]:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            with conn:
                data = conn.recv(65536)
                if not data:
                    continue
                try:
                    req = json.loads(data.decode("utf-8"))
                    resp = handle_request(reg, req)
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    finally:
        srv.close()
        if sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass
        if reg.arms is not None and hasattr(reg.arms, "close"):
            try:
                reg.arms.close()  # type: ignore[attr-defined]
            except Exception:
                pass


def daemon_request(socket_path: str, cmd: str, args: Optional[Dict[str, Any]] = None, timeout: float = 5.0) -> Dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(timeout)
        cli.connect(socket_path)
        payload = json.dumps({"cmd": cmd, "args": args or {}}) + "\n"
        cli.sendall(payload.encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            buf = cli.recv(65536)
            if not buf:
                break
            chunks.append(buf)
            if b"\n" in buf:
                break
        return json.loads(b"".join(chunks).decode("utf-8"))
