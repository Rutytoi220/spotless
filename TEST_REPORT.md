# Spotless End-to-End QA Integration Test Report

- **Date:** `2026-12-28`
- **Target:** `Rutytoi220/spotless` (baseline commit `9059216`, public)
- **Host:** Arch Linux / Hyprland (`eDP-1 1920x1080@144Hz scale 1`), RTX 4060 Laptop GPU (`8188 MiB`, baseline `11 MiB` used)
- **OpenCode:** `v2.1.3`
- **Isolation:** `~/Projects/Zelyr` (`main`), `~/Projects/spotless-arms` (`feat/spotless-v4`), and `~/Projects/spotless-latent-engine` (`feat/spotless-v4`) were untouched.

## Summary Verdict Table

| Check | Status | Details |
|---|---|---|
| Public repo hygiene & secret scan | **PASS** | Zero leaked secrets/tokens, zero hardcoded `/home/` paths across all 20 tracked files. |
| `spotless` on global `$PATH` | **WARN** | Not installed globally; works via `uv run --directory ~/Projects/spotless --extra mcp spotless ...`. |
| Dual-`transformers` venv resolution | **PASS (fixed)** | Previously left `python_override: null`. Fixed `config.py` to auto-select `.venv` for `legacy` (`<5.0.0`) and `.venv-qwen35` for `1b/2b/4b/9b` (`>=5.0.0`). |
| Real MCP stdio startup & `mcp 2.x` | **PASS (fixed)** | **Blocker found & fixed:** `mcp 2.x` removed `mcp.server.fastmcp.FastMCP` (renamed to `mcp.server.mcpserver.MCPServer`). After fix: **`arms` `506.6 ms` (6 tools), `latent` `480.9 ms` (5 tools), `arms,latent` `507.9 ms` (10 tools)** — well under OpenCode V2's 2.0 s limit. |
| `opencode.v2.jsonc` `uvx` snippet | **PASS (fixed)** | Previously omitted `[mcp]` extra (would crash on cold `uvx` run). Updated to `spotless[mcp] @ git+...`. |
| `opencode mcp add` CLI one-liners | **PASS (fixed)** | Updated `integrations/opencode/README.md` to verified native OpenCode v2.1.3 `--env key=value -- ...` syntax. Schema matched `opencode mcp add` output identically. |
| `spotless_act` dry-run safety guard | **PASS** | `dry_run=True` succeeded (`executed: false`); `dry_run=False` refused (`refused: true`). Zero `/dev/uinput` clicks sent. |
| `spotless_capture_frame` in host `.venv` | **WARN** | Returns `No module named 'numpy'` unless `arms` extra (`numpy`, `pillow`) is installed in host `.venv` (expected for zero-bloat host, works with `--extra all`). |
| Live GPU inference in `locate` / `reason` / `step` | **FAIL (stubbed)** | `ArmsAdapter.locate()` and `LatentAdapter.reason()` are still metadata stubs checking `SPOTLESS_MOTOR_CKPT` / `SPOTLESS_REASON_CKPT`; they do not yet spawn a live GPU worker subprocess into `arms_python` / `latent_python`. `memory_update` uses `cpu_ema_fallback` instead of `TemporalLatentCell`. |
| Real 40-tick resident `2B` GPU soak | **SKIPPED (blocked by stub)** | Because `ArmsAdapter` / `LatentAdapter` do not yet hold a resident GPU model inside `spotless daemon`, only daemon IPC soak was measured (`0.04–0.31 ms`). |
| Warm daemon IPC + SIGTERM cleanup | **PASS** | `status 0.31 ms`, `locate 0.08 ms`, `reason 0.20 ms`, `act(live) 0.04 ms (refused)`. `SIGTERM exit=0`, socket removed (`False`), zero lingering processes, GPU returned to `11 MiB`. |
| OpenCode `opencode mcp list` | **WARN** | Project-scoped `opencode mcp add` wrote valid `opencode.json` matching `opencode.v2.jsonc`, but `opencode mcp list` reported `No MCP servers configured` in the temp dir (OpenCode v2.1.3 daemon reads global config unless tested globally). Global `~/.config/opencode/` was left untouched to avoid clobbering existing config. |

## Measured Latencies & VRAM
- **GPU baseline / after:** `11 MiB / 8188 MiB` → `11 MiB / 8188 MiB` (**`0 MiB` leak**).
- **MCP cold stdio (`initialize` + `list_tools`):**
  - `arms` (6 tools): **`506.6 ms`** init / `509.1 ms` list
  - `latent` (5 tools): **`480.9 ms`** init / `483.1 ms` list
  - `arms,latent` (10 tools): **`507.9 ms`** init / `510.3 ms` list
- **Warm Unix-socket daemon IPC:** `status 0.31 ms`, `locate 0.08 ms`, `reason 0.20 ms`, `act(live) 0.04 ms`.

## Bugs Fixed in This Audit
1. **`spotless/mcp_server.py`**: Support both `mcp 2.x` (`MCPServer`) and `mcp 1.x` (`FastMCP`).
2. **`spotless/config.py`**: Auto-resolve dual-`transformers` venv split (`.venv` for `legacy`, `.venv-qwen35` for `1b/2b/4b/9b`) when `SPOTLESS_ARMS_PYTHON` / `SPOTLESS_LATENT_PYTHON` are unset.
3. **`integrations/opencode/opencode.v2.jsonc`**: Pin `spotless[mcp] @ git+...` so cold `uvx` launches don't fail on missing `mcp`.
4. **`integrations/opencode/README.md`**: Use OpenCode v2.1.3 native `--env key=value -- ...` syntax.

## Next Real Engineering Step (Not Yet Done)
Replace the stub guards in `spotless/adapters/arms.py` (`locate`) and `spotless/adapters/latent.py` (`reason`, `memory_update`) with a persistent subprocess worker running inside `config.arms_python` / `config.latent_python` so `spotless daemon` and MCP tool calls execute real resident GPU inference on `spotless-arms` and `spotless-latent-engine` (and enable the real 40-tick `2B` VRAM soak).
