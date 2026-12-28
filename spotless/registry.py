"""Entry-point plugin discovery and graceful multi-plugin registry."""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from spotless.config import SpotlessConfig, load_config
from spotless.contracts import MemoryPlugin, ReasoningPlugin, VisionMotorPlugin

ENTRY_POINT_GROUP = "spotless.plugins"


@dataclass
class PluginRegistry:
    """Holds discovered/loaded plugins with graceful degradation."""

    config: SpotlessConfig
    arms: Optional[VisionMotorPlugin] = None
    latent: Optional[ReasoningPlugin] = None
    memory: Optional[MemoryPlugin] = None
    errors: Dict[str, str] = field(default_factory=dict)
    active_mode: str = "motor"

    @property
    def loaded_names(self) -> List[str]:
        names: List[str] = []
        if self.arms is not None:
            names.append("arms")
        if self.latent is not None:
            names.append("latent")
        return names

    def swap_mode(self, mode: str) -> Dict[str, Any]:
        """Hot-swap active adapter pointer ('motor' <-> 'reason') on shared resident backbone."""
        if mode not in ("motor", "reason"):
            raise ValueError(f"Unsupported mode: {mode!r} (expected 'motor' or 'reason')")
        prev = self.active_mode
        self.active_mode = mode
        return {
            "previous_mode": prev,
            "active_mode": self.active_mode,
            "zero_reload": (self.arms is not None and self.latent is not None),
            "tier": self.config.tier,
        }

    def status(self) -> Dict[str, Any]:
        return {
            "loaded_plugins": self.loaded_names,
            "requested_plugins": list(self.config.plugins),
            "tier": self.config.tier,
            "dry_run": self.config.dry_run,
            "active_mode": self.active_mode,
            "vram_budget_gb": self.config.vram_budget_gb,
            "shared_backbone_eligible": (self.arms is not None and self.latent is not None),
            "errors": dict(self.errors),
            "arms": self.arms.status() if self.arms is not None else {"available": False, "message": "plugin not installed or disabled"},
            "latent": self.latent.status() if self.latent is not None else {"available": False, "message": "plugin not installed or disabled"},
            "memory": self.memory.snapshot() if self.memory is not None else {"available": False, "message": "plugin not installed or disabled"},
        }


def discover_entry_points() -> Dict[str, Callable[..., Any]]:
    """Discover installed plugins registered under group='spotless.plugins'."""
    found: Dict[str, Callable[..., Any]] = {}
    try:
        eps = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    except Exception:
        return found
    for ep in eps:
        try:
            obj = ep.load()
            if callable(obj):
                found[ep.name.lower()] = obj
        except Exception:
            continue
    return found


def load_registry(config: Optional[SpotlessConfig] = None) -> PluginRegistry:
    """Load requested plugins cleanly; never crashes if an optional plugin is absent."""
    cfg = config or load_config()
    reg = PluginRegistry(config=cfg)
    discovered = discover_entry_points()

    for name in cfg.plugins:
        factory = discovered.get(name)
        if factory is None:
            # Built-in fallback shim lookup (supports running from source without editable install)
            if name == "arms":
                from spotless.adapters.arms import create_plugin as factory  # type: ignore[assignment]
            elif name == "latent":
                from spotless.adapters.latent import create_plugin as factory  # type: ignore[assignment]
            else:
                reg.errors[name] = f"unknown plugin '{name}'"
                continue
        try:
            plugin = factory(cfg)
            if name == "arms":
                reg.arms = plugin
            elif name == "latent":
                if isinstance(plugin, dict):
                    reg.latent = plugin.get("reason")
                    reg.memory = plugin.get("memory")
                else:
                    reg.latent = plugin
                    if hasattr(plugin, "update") and hasattr(plugin, "reset") and hasattr(plugin, "snapshot"):
                        reg.memory = plugin  # type: ignore[assignment]
        except Exception as exc:
            reg.errors[name] = str(exc)

    return reg
