"""Lazy adapter wrapping spotless-arms (feat/spotless-v4) via persistent dual-venv worker."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

from spotless.config import SpotlessConfig
from spotless.worker_protocol import WorkerClient


class ArmsAdapter:
    """Thin VisionMotorPlugin delegating capture/locate to a persistent GPU worker."""

    name = "arms"

    def __init__(self, config: SpotlessConfig, worker: Optional[WorkerClient] = None) -> None:
        self.config = config
        self._arms_path = Path(config.arms_path) if config.arms_path else None
        self._worker = worker
        self._owns_worker = False
        self._tracking = False
        self._action_log: list[Dict[str, Any]] = []

    def _get_worker(self) -> Optional[WorkerClient]:
        if self._worker is not None:
            return self._worker
        if self.config.arms_python and Path(self.config.arms_python).is_file():
            entry = str(Path(__file__).resolve().parent.parent / "worker_entry.py")
            env_extra = {
                "SPOTLESS_TIER": self.config.tier,
                "SPOTLESS_ARMS_PATH": self.config.arms_path or "",
                "SPOTLESS_LATENT_PATH": self.config.latent_path or "",
                "SPOTLESS_DRY_RUN": "1" if self.config.dry_run else "0",
            }
            self._worker = WorkerClient(self.config.arms_python, entry, env_extra=env_extra)
            self._owns_worker = True
            return self._worker
        return None

    def _available(self) -> bool:
        return bool(self._arms_path and (self._arms_path / "spotless_arms").is_dir())

    def _daemon_binary(self) -> Optional[Path]:
        if not self._arms_path:
            return None
        cand = self._arms_path / "spotless_arms" / "capture" / "wlr_screencopy_daemon"
        return cand if cand.is_file() else None

    def status(self) -> Dict[str, Any]:
        bin_path = self._daemon_binary()
        return {
            "available": self._available(),
            "path": str(self._arms_path) if self._arms_path else None,
            "tier": self.config.tier,
            "dry_run": self.config.dry_run,
            "python_override": self.config.arms_python,
            "motor_ckpt": self.config.motor_ckpt,
            "wlr_screencopy_daemon": str(bin_path) if bin_path else None,
            "worker_alive": self._worker.is_alive() if self._worker else False,
            "tracking_active": self._tracking,
            "actions_logged": len(self._action_log),
        }

    def capture(
        self,
        save_path: Optional[str] = None,
        region: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        w = self._get_worker()
        if w is None:
            return {"ok": False, "error": "no arms Python worker configured"}
        return w.call("capture", {"save_path": save_path, "region": region})

    def locate(self, target_prompt: str, frame: Optional[Any] = None) -> Dict[str, Any]:
        w = self._get_worker()
        if w is None:
            return {"ok": False, "error": "no arms Python worker configured"}
        return w.call("locate", {"target_prompt": target_prompt})

    def track_step(self, action: str = "step", target: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if action == "start":
            self._tracking = True
            return {"ok": True, "tracking_active": True, "target": target}
        if action == "stop":
            self._tracking = False
            return {"ok": True, "tracking_active": False}
        return {"ok": True, "tracking_active": self._tracking, "action": action, "target": target}

    def act(self, x: float, y: float, action: str = "click", dry_run: bool = True) -> Dict[str, Any]:
        effective_dry_run = bool(dry_run) or bool(self.config.dry_run)
        rec = {
            "x": float(x),
            "y": float(y),
            "action": action,
            "dry_run": effective_dry_run,
            "timestamp": time.time(),
        }
        if not dry_run and self.config.dry_run:
            return {
                "ok": False,
                "refused": True,
                "error": "Live actuation refused: server is running in dry-run mode (start with --live-uinput or SPOTLESS_DRY_RUN=0 to opt in).",
                "action": rec,
            }
        self._action_log.append(rec)
        return {
            "ok": True,
            "executed": not effective_dry_run,
            "dry_run": effective_dry_run,
            "action": rec,
        }

    def close(self) -> None:
        if self._owns_worker and self._worker is not None:
            self._worker.close()
            self._worker = None


def create_plugin(config: SpotlessConfig, worker: Optional[WorkerClient] = None) -> ArmsAdapter:
    return ArmsAdapter(config, worker=worker)
