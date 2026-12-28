"""Spotless CLI (`spotless status | plugins | doctor | serve-mcp | daemon`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from spotless.config import load_config
from spotless.registry import discover_entry_points, load_registry


def run_doctor() -> Dict[str, Any]:
    cfg = load_config()
    reg = load_registry(cfg)
    arms_venv_legacy = (Path(cfg.arms_path) / ".venv" / "bin" / "python") if cfg.arms_path else None
    arms_venv_q35 = (Path(cfg.arms_path) / ".venv-qwen35" / "bin" / "python") if cfg.arms_path else None

    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "opencode_bin": shutil.which("opencode"),
        "hyprctl_bin": shutil.which("hyprctl"),
        "grim_bin": shutil.which("grim"),
        "mcp_installed": importlib.util.find_spec("mcp") is not None,
        "torch_installed_in_host": importlib.util.find_spec("torch") is not None,
        "config": {
            "plugins": cfg.plugins,
            "tier": cfg.tier,
            "dry_run": cfg.dry_run,
            "arms_path": cfg.arms_path,
            "latent_path": cfg.latent_path,
            "socket_path": cfg.socket_path,
            "vram_budget_gb": cfg.vram_budget_gb,
        },
        "dual_transformers_venv_split": {
            "legacy_minicpm_lt_5": str(arms_venv_legacy) if (arms_venv_legacy and arms_venv_legacy.is_file()) else "not found (requires transformers<5.0.0)",
            "qwen35_gte_5": str(arms_venv_q35) if (arms_venv_q35 and arms_venv_q35.is_file()) else "not found (requires transformers>=5.0.0)",
            "note": "Use SPOTLESS_ARMS_PYTHON / SPOTLESS_LATENT_PYTHON to point each adapter at its matching venv.",
        },
        "entry_points": sorted(discover_entry_points().keys()),
        "loaded_plugins": reg.loaded_names,
        "errors": reg.errors,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="spotless", description="Plug-and-play host for spotless-arms & spotless-latent-engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show active plugins, tier, VRAM budget, and dry-run status")
    sub.add_parser("plugins", help="List discovered entry points and loaded plugins")
    sub.add_parser("doctor", help="Check environment, dual-transformers venv split, and MCP readiness")

    p_mcp = sub.add_parser("serve-mcp", help="Run the Spotless MCP server")
    p_mcp.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8765)
    p_mcp.add_argument("--plugins", default=None, help="Override SPOTLESS_PLUGINS (e.g. arms, latent, arms,latent)")
    p_mcp.add_argument("--tier", default=None, help="Override SPOTLESS_TIER (1b|2b|4b|9b|legacy)")
    p_mcp.add_argument("--live-uinput", action="store_true", help="Explicitly allow live /dev/uinput actuation (OFF by default)")

    p_dm = sub.add_parser("daemon", help="Run the warm local Unix-socket daemon")
    p_dm.add_argument("--socket", default=None)
    p_dm.add_argument("--live-uinput", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "status":
        print(json.dumps(load_registry().status(), indent=2))
        return 0
    if args.cmd == "plugins":
        reg = load_registry()
        print(json.dumps({"entry_points": sorted(discover_entry_points().keys()), "loaded": reg.loaded_names, "errors": reg.errors}, indent=2))
        return 0
    if args.cmd == "doctor":
        print(json.dumps(run_doctor(), indent=2))
        return 0
    if args.cmd == "serve-mcp":
        if args.plugins is not None:
            os.environ["SPOTLESS_PLUGINS"] = args.plugins
        if args.tier is not None:
            os.environ["SPOTLESS_TIER"] = args.tier
        if args.live_uinput:
            os.environ["SPOTLESS_DRY_RUN"] = "0"
        cfg = load_config()
        from spotless.mcp_server import serve_mcp

        serve_mcp(cfg, transport=args.transport, host=args.host, port=args.port)
        return 0
    if args.cmd == "daemon":
        if args.live_uinput:
            os.environ["SPOTLESS_DRY_RUN"] = "0"
        cfg = load_config()
        if args.socket:
            cfg.socket_path = args.socket
        from spotless.daemon import run_daemon

        run_daemon(cfg)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
