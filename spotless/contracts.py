"""Minimal zero-dependency plugin protocols for Spotless.

IMPORTANT: Never import torch, transformers, wayland, or GUI libraries here.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, runtime_checkable


@runtime_checkable
class VisionMotorPlugin(Protocol):
    """Plugin interface for screen capture, UI grounding, tracking, and actuation."""

    name: str

    def capture(self, save_path: Optional[str] = None, region: Optional[Dict[str, int]] = None) -> Dict[str, Any]: ...

    def locate(self, target_prompt: str, frame: Optional[Any] = None) -> Dict[str, Any]: ...

    def track_step(self, action: str = "step", target: Optional[Dict[str, Any]] = None) -> Dict[str, Any]: ...

    def act(self, x: float, y: float, action: str = "click", dry_run: bool = True) -> Dict[str, Any]: ...

    def status(self) -> Dict[str, Any]: ...


@runtime_checkable
class ReasoningPlugin(Protocol):
    """Plugin interface for fast latent / direct / CoT reasoning."""

    name: str

    def reason(
        self,
        prompt: str,
        mode: str = "k0",
        k: Optional[int] = None,
    ) -> Dict[str, Any]: ...

    def status(self) -> Dict[str, Any]: ...


@runtime_checkable
class MemoryPlugin(Protocol):
    """Plugin interface for persistent temporal latent state (e.g. TemporalLatentCell)."""

    name: str

    def update(self, obs_embedding: Any) -> Dict[str, Any]: ...

    def reset(self) -> Dict[str, Any]: ...

    def snapshot(self) -> Dict[str, Any]: ...
