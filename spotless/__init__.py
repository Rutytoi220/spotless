"""Spotless — thin zero-bloat host for spotless-arms and spotless-latent-engine."""

from spotless.contracts import MemoryPlugin, ReasoningPlugin, VisionMotorPlugin

__version__ = "0.1.0"
__all__ = ["__version__", "VisionMotorPlugin", "ReasoningPlugin", "MemoryPlugin"]
