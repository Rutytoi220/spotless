"""MCP server (stdio default, optional Streamable HTTP) exposing Spotless tools dynamically."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from spotless.config import SpotlessConfig, load_config
from spotless.registry import PluginRegistry, load_registry


def build_tool_specs(reg: PluginRegistry) -> Dict[str, Callable[..., Dict[str, Any]]]:
    """Return dynamic tool registry dict (works both in-memory for tests and via FastMCP)."""
    tools: Dict[str, Callable[..., Dict[str, Any]]] = {}

    def spotless_status() -> Dict[str, Any]:
        """Return loaded plugins, active tier, VRAM budget, dry-run flag, and status."""
        return reg.status()

    def spotless_list_plugins() -> Dict[str, Any]:
        """List loaded plugins, requested plugins, and any load errors."""
        return {
            "loaded_plugins": reg.loaded_names,
            "requested_plugins": list(reg.config.plugins),
            "errors": dict(reg.errors),
        }

    tools["spotless_status"] = spotless_status
    tools["spotless_list_plugins"] = spotless_list_plugins

    if reg.arms is not None:
        arms = reg.arms

        def spotless_capture_frame(save_path: Optional[str] = None, x: Optional[int] = None, y: Optional[int] = None, w: Optional[int] = None, h: Optional[int] = None) -> Dict[str, Any]:
            """Capture screen metadata or save a cropped PNG patch (never dumps raw pixels into context)."""
            region = None
            if None not in (x, y, w, h):
                region = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}  # type: ignore[arg-type]
            return arms.capture(save_path=save_path, region=region)

        def spotless_locate(target_prompt: str) -> Dict[str, Any]:
            """Run Stage 1->2->3 zero-oracle UI grounding for target_prompt."""
            return arms.locate(target_prompt)

        def spotless_act(x: float, y: float, action: str = "click", dry_run: bool = True) -> Dict[str, Any]:
            """Perform UI action (dry_run=True by default; live /dev/uinput refused unless explicitly opted in)."""
            return arms.act(x, y, action=action, dry_run=dry_run)

        def spotless_track_target(action: str = "step", x: Optional[float] = None, y: Optional[float] = None, w: Optional[float] = None, h: Optional[float] = None) -> Dict[str, Any]:
            """Start/step/stop full-duplex moving-target tracking via wlr-screencopy SHM."""
            tgt = None if None in (x, y, w, h) else {"x": x, "y": y, "w": w, "h": h}
            return arms.track_step(action=action, target=tgt)

        tools["spotless_capture_frame"] = spotless_capture_frame
        tools["spotless_locate"] = spotless_locate
        tools["spotless_act"] = spotless_act
        tools["spotless_track_target"] = spotless_track_target

    if reg.latent is not None:
        latent = reg.latent
        memory = reg.memory

        def spotless_reason(prompt: str, mode: str = "k0", k: Optional[int] = None) -> Dict[str, Any]:
            """Run reasoning (mode='k0'|'latent'|'cot'). Note: shallow latent k1..k4 prioritizes speed over CoT accuracy."""
            return latent.reason(prompt, mode=mode, k=k)

        def spotless_memory_update(obs_embedding: List[float]) -> Dict[str, Any]:
            """Update persistent TemporalLatentCell state with a new observation vector."""
            if memory is None:
                return {"ok": False, "error": "memory plugin not installed"}
            return memory.update(obs_embedding)

        def spotless_memory_reset() -> Dict[str, Any]:
            """Reset persistent TemporalLatentCell state."""
            if memory is None:
                return {"ok": False, "error": "memory plugin not installed"}
            return memory.reset()

        tools["spotless_reason"] = spotless_reason
        tools["spotless_memory_update"] = spotless_memory_update
        tools["spotless_memory_reset"] = spotless_memory_reset

    if reg.arms is not None and reg.latent is not None:
        arms = reg.arms
        latent = reg.latent

        def spotless_step(goal: str, target_prompt: str, mode: str = "k0", dry_run: bool = True) -> Dict[str, Any]:
            """Combined System 2 reason -> hot-swap -> System 1 locate + dry-run act on shared backbone."""
            s1 = reg.swap_mode("reason")
            r = latent.reason(goal, mode=mode)
            s2 = reg.swap_mode("motor")
            loc = arms.locate(target_prompt)
            act_res = None
            if loc.get("ok"):
                act_res = arms.act(float(loc["x"]), float(loc["y"]), action="click", dry_run=dry_run)
            return {
                "ok": True,
                "swap_to_reason": s1,
                "reason": r,
                "swap_to_motor": s2,
                "locate": loc,
                "act": act_res,
            }

        tools["spotless_step"] = spotless_step

    return tools


def create_fastmcp_server(config: Optional[SpotlessConfig] = None) -> Any:
    """Create an official MCP server (supports both mcp 2.x MCPServer and mcp 1.x FastMCP)."""
    try:
        from mcp.server.mcpserver import MCPServer as ServerCls  # mcp 2.x
    except ImportError:
        from mcp.server.fastmcp import FastMCP as ServerCls  # mcp 1.x

    reg = load_registry(config)
    mcp = ServerCls("spotless")
    for name, fn in build_tool_specs(reg).items():
        mcp.tool(name=name)(fn)
    return mcp


def serve_mcp(config: Optional[SpotlessConfig] = None, transport: str = "stdio", host: str = "127.0.0.1", port: int = 8765) -> None:
    mcp = create_fastmcp_server(config)
    if transport == "streamable-http":
        mcp.run(transport="streamable-http", host=host, port=port)
    else:
        mcp.run(transport="stdio")
