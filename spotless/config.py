"""Lightweight configuration loader (env vars + ~/.config/spotless/config.toml)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

VALID_TIERS = ("1b", "2b", "4b", "9b", "legacy")


def _load_toml(path: Path) -> Dict[str, object]:
    if tomllib is None or not path.is_file():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@dataclass
class SpotlessConfig:
    plugins: List[str] = field(default_factory=lambda: ["arms", "latent"])
    tier: str = "2b"
    dry_run: bool = True
    arms_path: Optional[str] = None
    latent_path: Optional[str] = None
    arms_python: Optional[str] = None
    latent_python: Optional[str] = None
    motor_ckpt: Optional[str] = None
    reason_ckpt: Optional[str] = None
    socket_path: str = ""
    vram_budget_gb: float = 7.2

    def __post_init__(self) -> None:
        if not self.socket_path:
            rt = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
            self.socket_path = str(Path(rt) / "spotless.sock")


def _default_repo_path(name: str) -> Optional[str]:
    cand = Path.home() / "Projects" / name
    return str(cand) if cand.is_dir() else None


def load_config(config_path: Optional[Path] = None) -> SpotlessConfig:
    """Load config from ~/.config/spotless/config.toml with env var overrides."""
    cfg_file = config_path or (Path.home() / ".config" / "spotless" / "config.toml")
    data = _load_toml(cfg_file)
    spot = data.get("spotless", data) if isinstance(data, dict) else {}
    if not isinstance(spot, dict):
        spot = {}

    raw_plugins = os.environ.get("SPOTLESS_PLUGINS")
    if raw_plugins is None:
        tp = spot.get("plugins", "arms,latent")
        raw_plugins = ",".join(tp) if isinstance(tp, list) else str(tp)
    plugins = [p.strip().lower() for p in raw_plugins.split(",") if p.strip()]

    tier = str(os.environ.get("SPOTLESS_TIER", spot.get("tier", "2b"))).lower()
    if tier == "7-9b":
        tier = "9b"
    if tier not in VALID_TIERS:
        tier = "2b"

    raw_dry = os.environ.get("SPOTLESS_DRY_RUN")
    if raw_dry is not None:
        dry_run = raw_dry.strip().lower() not in ("0", "false", "no", "off")
    else:
        dry_run = bool(spot.get("dry_run", True))

    arms_path = os.environ.get("SPOTLESS_ARMS_PATH") or (str(spot["arms_path"]) if spot.get("arms_path") else _default_repo_path("spotless-arms"))
    latent_path = os.environ.get("SPOTLESS_LATENT_PATH") or (str(spot["latent_path"]) if spot.get("latent_path") else _default_repo_path("spotless-latent-engine"))

    # Auto-resolve dual-transformers venv split when not explicitly overridden
    auto_venv = None
    if arms_path:
        vdir = ".venv" if tier == "legacy" else ".venv-qwen35"
        cand_py = Path(arms_path) / vdir / "bin" / "python"
        if cand_py.is_file():
            auto_venv = str(cand_py)

    return SpotlessConfig(
        plugins=plugins,
        tier=tier,
        dry_run=dry_run,
        arms_path=arms_path,
        latent_path=latent_path,
        arms_python=os.environ.get("SPOTLESS_ARMS_PYTHON") or (str(spot["arms_python"]) if spot.get("arms_python") else auto_venv),
        latent_python=os.environ.get("SPOTLESS_LATENT_PYTHON") or (str(spot["latent_python"]) if spot.get("latent_python") else auto_venv),
        motor_ckpt=os.environ.get("SPOTLESS_MOTOR_CKPT") or (str(spot["motor_ckpt"]) if spot.get("motor_ckpt") else None),
        reason_ckpt=os.environ.get("SPOTLESS_REASON_CKPT") or (str(spot["reason_ckpt"]) if spot.get("reason_ckpt") else None),
        socket_path=os.environ.get("SPOTLESS_SOCKET") or str(spot.get("socket_path", "")),
        vram_budget_gb=float(os.environ.get("SPOTLESS_VRAM_BUDGET_GB", spot.get("vram_budget_gb", 7.2))),
    )
