"""Lazy adapter wrapping spotless-latent-engine (feat/spotless-v4) via persistent dual-venv worker."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from spotless.config import SpotlessConfig
from spotless.worker_protocol import WorkerClient

LATENT_HONEST_NOTE = (
    "Note: shallow latent k1..k4 prioritizes low latency (86-167 ms) over chain-of-thought "
    "accuracy. On v4 causal step-ablation, skipping k1..k4 gave 0.0 pp drop on single-turn "
    "OOD items (34.8% vs 87.5% uncapped text_cot(2048) on Tier 4B). Use mode='cot' for hard "
    "multi-step reasoning and TemporalLatentCell for persistent multi-frame GUI state."
)


class LatentAdapter:
    """Thin ReasoningPlugin + MemoryPlugin delegating inference & TemporalLatentCell to worker."""

    name = "latent"

    def __init__(self, config: SpotlessConfig, worker: Optional[WorkerClient] = None) -> None:
        self.config = config
        self._latent_path = Path(config.latent_path) if config.latent_path else None
        self._worker = worker
        self._owns_worker = False
        self._memory_state: Optional[List[float]] = None
        self._memory_steps: int = 0

    def _get_worker(self) -> Optional[WorkerClient]:
        if self._worker is not None:
            return self._worker
        if self.config.latent_python and Path(self.config.latent_python).is_file():
            entry = str(Path(__file__).resolve().parent.parent / "worker_entry.py")
            env_extra = {
                "SPOTLESS_TIER": self.config.tier,
                "SPOTLESS_ARMS_PATH": self.config.arms_path or "",
                "SPOTLESS_LATENT_PATH": self.config.latent_path or "",
                "SPOTLESS_DRY_RUN": "1" if self.config.dry_run else "0",
            }
            self._worker = WorkerClient(self.config.latent_python, entry, env_extra=env_extra)
            self._owns_worker = True
            return self._worker
        return None

    def _available(self) -> bool:
        return bool(self._latent_path and (self._latent_path / "spotless_latent").is_dir())

    def status(self) -> Dict[str, Any]:
        return {
            "available": self._available(),
            "path": str(self._latent_path) if self._latent_path else None,
            "tier": self.config.tier,
            "python_override": self.config.latent_python,
            "reason_ckpt": self.config.reason_ckpt,
            "worker_alive": self._worker.is_alive() if self._worker else False,
            "memory_steps": self._memory_steps,
            "caveat": LATENT_HONEST_NOTE,
        }

    def reason(
        self,
        prompt: str,
        mode: str = "k0",
        k: Optional[int] = None,
    ) -> Dict[str, Any]:
        if mode not in ("k0", "latent", "cot"):
            return {"ok": False, "error": f"Invalid mode {mode!r} (expected 'k0', 'latent', or 'cot')"}
        w = self._get_worker()
        if w is None:
            return {"ok": False, "error": "no latent Python worker configured", "note": LATENT_HONEST_NOTE}
        res = w.call("reason", {"prompt": prompt, "mode": mode, "k": k})
        res.setdefault("note", LATENT_HONEST_NOTE)
        return res

    def update(self, obs_embedding: Any) -> Dict[str, Any]:
        vec = [float(v) for v in obs_embedding] if isinstance(obs_embedding, (list, tuple)) else []
        if not vec:
            return {"ok": False, "error": "obs_embedding must be a non-empty list of floats"}
        w = self._get_worker()
        if w is not None:
            res = w.call("memory_update", {"obs_embedding": vec})
            if res.get("ok"):
                self._memory_steps = int(res.get("steps", self._memory_steps + 1))
                return res
        # Explicit degraded CPU EMA fallback only when worker unavailable
        if self._memory_state is None or len(self._memory_state) != len(vec):
            self._memory_state = list(vec)
        else:
            alpha = 0.35
            self._memory_state = [(1.0 - alpha) * a + alpha * b for a, b in zip(self._memory_state, vec)]
        self._memory_steps += 1
        return {
            "ok": True,
            "steps": self._memory_steps,
            "dim": len(self._memory_state),
            "backend": "cpu_ema_fallback",
            "degraded": True,
        }

    def reset(self) -> Dict[str, Any]:
        w = self._get_worker()
        self._memory_state = None
        self._memory_steps = 0
        if w is not None and w.is_alive():
            return w.call("memory_reset")
        return {"ok": True, "backend": "TemporalLatentCell", "steps": 0}

    def snapshot(self) -> Dict[str, Any]:
        return {
            "available": self._available(),
            "steps": self._memory_steps,
            "dim": len(self._memory_state) if self._memory_state is not None else 0,
            "has_state": (self._memory_steps > 0),
        }

    def close(self) -> None:
        if self._owns_worker and self._worker is not None:
            self._worker.close()
            self._worker = None


def create_plugin(config: SpotlessConfig, worker: Optional[WorkerClient] = None) -> LatentAdapter:
    return LatentAdapter(config, worker=worker)
