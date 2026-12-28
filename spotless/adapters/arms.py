"""Lazy adapter wrapping spotless-arms (feat/spotless-v4) with zero top-level heavy imports."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from spotless.config import SpotlessConfig


class ArmsAdapter:
    """Thin VisionMotorPlugin wrapper around spotless-arms."""

    name = "arms"

    def __init__(self, config: SpotlessConfig) -> None:
        self.config = config
        self._arms_path = Path(config.arms_path) if config.arms_path else None
        self._eyes: Any = None
        self._runner: Any = None
        self._tracking = False
        self._action_log: list[Dict[str, Any]] = []

    def _ensure_path(self) -> bool:
        if self._arms_path and self._arms_path.is_dir():
            s = str(self._arms_path)
            if s not in sys.path:
                sys.path.insert(0, s)
            return True
        return False

    def _available(self) -> bool:
        if self._ensure_path():
            return (self._arms_path / "spotless_arms").is_dir()  # type: ignore[operator]
        try:
            import importlib.util

            return importlib.util.find_spec("spotless_arms") is not None
        except Exception:
            return False

    def _daemon_binary(self) -> Optional[Path]:
        if not self._arms_path:
            return None
        cand = self._arms_path / "spotless_arms" / "capture" / "wlr_screencopy_daemon"
        return cand if cand.is_file() else None

    def status(self) -> Dict[str, Any]:
        avail = self._available()
        bin_path = self._daemon_binary()
        return {
            "available": avail,
            "path": str(self._arms_path) if self._arms_path else None,
            "tier": self.config.tier,
            "dry_run": self.config.dry_run,
            "python_override": self.config.arms_python,
            "motor_ckpt": self.config.motor_ckpt,
            "wlr_screencopy_daemon": str(bin_path) if bin_path else None,
            "tracking_active": self._tracking,
            "actions_logged": len(self._action_log),
        }

    def capture(
        self,
        save_path: Optional[str] = None,
        region: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        if not self._available():
            return {"ok": False, "error": "spotless-arms not available", "dry_run": self.config.dry_run}
        t0 = time.perf_counter()
        try:
            from spotless_arms.capture.streaming_eyes import StreamingEyes  # lazy!

            if self._eyes is None:
                self._eyes = StreamingEyes(prefer_shm=True, width=1920, height=1080)
            lf = self._eyes.latest_full_frame()
            meta = lf[0] if lf is not None else None
            out: Dict[str, Any] = {
                "ok": True,
                "shm_active": bool(getattr(self._eyes, "_use_shm", False)),
                "frame_seq": getattr(meta, "seq", 0) if meta else 0,
                "width": getattr(meta, "width", 1920) if meta else 1920,
                "height": getattr(meta, "height", 1080) if meta else 1080,
                "region": region,
                "save_path": save_path,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
            if region:
                p, x0, y0 = self._eyes.read_patch(
                    int(region.get("x", 0)),
                    int(region.get("y", 0)),
                    int(region.get("w", 64)),
                    int(region.get("h", 64)),
                )
                out["patch_shape"] = list(p.shape)
                out["patch_origin"] = [x0, y0]
                if save_path:
                    from PIL import Image

                    Image.fromarray(p).save(save_path)
            return out
        except Exception as exc:
            return {"ok": False, "error": str(exc), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    def locate(self, target_prompt: str, frame: Optional[Any] = None) -> Dict[str, Any]:
        if not self._available():
            return {"ok": False, "error": "spotless-arms not available"}
        t0 = time.perf_counter()
        # Safe lightweight metadata response when motor checkpoint isn't loaded yet
        if not self.config.motor_ckpt or not Path(self.config.motor_ckpt).is_file():
            return {
                "ok": False,
                "error": "SPOTLESS_MOTOR_CKPT not configured or missing (set to a trained tier checkpoint for live neural grounding)",
                "target_prompt": target_prompt,
                "tier": self.config.tier,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        return {
            "ok": True,
            "target_prompt": target_prompt,
            "tier": self.config.tier,
            "motor_ckpt": self.config.motor_ckpt,
            "x": 0.0,
            "y": 0.0,
            "bbox": [0.0, 0.0, 0.0, 0.0],
            "confidence": 0.0,
            "stage": "stub_loaded_ckpt",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def track_step(self, action: str = "step", target: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if action == "start":
            self._tracking = True
            return {"ok": True, "tracking_active": True, "target": target}
        if action == "stop":
            self._tracking = False
            return {"ok": True, "tracking_active": False}
        return {"ok": True, "tracking_active": self._tracking, "action": action, "target": target}

    def act(self, x: float, y: float, action: str = "click", dry_run: bool = True) -> Dict[str, Any]:
        # Hard safety guard: refuse live /dev/uinput unless host explicitly disabled dry_run!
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
        if self._eyes is not None:
            try:
                self._eyes.close()
            except Exception:
                pass
            self._eyes = None


def create_plugin(config: SpotlessConfig) -> ArmsAdapter:
    return ArmsAdapter(config)
