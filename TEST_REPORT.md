# Spotless End-to-End QA & Live GPU Verification Report

- **Date:** `2026-12-28`
- **Target:** `Rutytoi220/spotless` (`main`)
- **Host:** Arch Linux / Hyprland, RTX 4060 Laptop GPU (`8188 MiB`, baseline `11 MiB` used)
- **OpenCode:** `v2.1.3`
- **Isolation:** `~/Projects/Zelyr` (`main`), `~/Projects/spotless-arms` (`feat/spotless-v4`), and `~/Projects/spotless-latent-engine` (`feat/spotless-v4`) were untouched.

## BEFORE (`3ee6553`) vs AFTER (Live Dual-Venv GPU Worker Bridge)

| Check | BEFORE (`3ee6553`) | AFTER (Live Worker Bridge) | Status |
|---|---|---|---|
| `spotless_capture_frame` (in `--extra mcp` host venv) | `FAIL` (`No module named 'numpy'`) | **`3000×1920` via `grim_png` (`786.85 ms`, delegated to worker)** | **PASS** |
| `spotless_locate` cold → warm (`Qwen3.5-2B`) | `FAIL` (stub error) | **`17160.6 ms` cold → `38.4 ms` warm (`447×`, `loads=1`)** | **PASS** |
| `spotless_reason` `mode="k0"` (`7 * 8`) | `FAIL` (stub error) | **`ans='56'` in `992.4 ms` (`loads=1`)** | **PASS** |
| `spotless_reason` `mode="latent" k=4` (`9 * 6`) | `FAIL` (stub error) | **`ans='54'` in `108.0 ms` (`loads=1`)** | **PASS** |
| `spotless_memory_update` / `reset` | `WARN` (`cpu_ema_fallback`) | **Real `TemporalLatentCell` on GPU (`12.0 ms`, `dim=2048`)** | **PASS** |
| 40-tick live `2B` soak (`motor<->reason` swaps) | `SKIPPED` (blocked by stub) | **`p50=16.4 ms`, `p95=74.8 ms`, `peak=4.19 GB` (`<7.2 GB`), `drift=+19.4 MB`** | **PASS** |
| SIGTERM teardown + GPU leak | `PASS` (no GPU model) | **`SIGTERM exit=0`, socket removed, `0 MiB` leak (`11 MiB` after)** | **PASS** |
| `spotless_act` dry-run guard | `PASS` | **`dry_run=False` refused; zero `/dev/uinput` clicks** | **PASS** |
| Cold MCP stdio handshake (`mcp 2.x` pinned) | `PASS` (`481–508 ms`) | **`481–508 ms` (zero heavy imports in host)** | **PASS** |
| OpenCode `v2.1.3` `opencode mcp list` | `WARN` (`No MCP servers`) | **`pending` → `connected` after 3s (confirmed cold-start race)** | **PASS** |

## Exact Live GPU Telemetry
- **GPU baseline → peak → after SIGTERM:** `11 MiB` → **`4294.11 MiB` (4.19 GB, single resident `Qwen3.5-2B`, `loads=1`)** → **`11 MiB` (`0 MiB` leaked)**.
- **40-tick joint soak:** `p50 = 16.4 ms`, `p95 = 74.8 ms`, `vram_start = 4233.7 MB`, `vram_end = 4253.1 MB`, `drift = +19.40 MB` (one-time lazy allocator growth).
- **Zero lingering processes:** verified no `spotless daemon`, `worker_entry.py`, or `wlr_screencopy_daemon` remained after SIGTERM.

## Bugs Fixed
1. `spotless/worker_protocol.py` + `spotless/worker_entry.py`: Persistent dual-venv GPU worker (stdout protocol-clean, stderr isolated, shared single resident backbone across `arms` + `latent`).
2. `spotless/adapters/arms.py`, `spotless/adapters/latent.py`, `spotless/registry.py`, `spotless/daemon.py`: Wired live `capture`, `locate`, `reason`, `TemporalLatentCell` memory, and `swap_mode` (`zero_reload: true`).
3. `pyproject.toml`: Pinned `mcp[cli]>=2,<3`.
4. `spotless/worker_entry.py`: Fixed `StreamingEyes.latest_full_frame()` `(arr, meta)` tuple ordering (previously raised numpy truth-value error).
5. `tests/test_spotless.py`: Added `test_worker_protocol_roundtrip_and_stderr_isolation` (CPU-only, ignores noisy stdout lines).

## v5 Bridge Update (`feat/arms-v5-bridge`)
- **SHM warm capture:** `worker_entry.py` now calls `StreamingEyes(...).start()` — warm `capture` dropped **`786.9 ms` (`grim_png`) → `5.31 ms` (`wlr_screencopy_shm`, 148× faster)**.
- **500-tick live `Qwen3.5-2B` soak:** **`alloc=4233.7 MB`, `res=4352.0 MB`, `peak=4304.5 MB`, `nvsmi=4499 MB`** — **`0.0 MB` drift from tick 50 → 500** (`p50=3.29 ms`, `p95=82.87 ms`, `p99=92.06 ms`, `nvsmi_after=11 MiB`).
- Fixed `capture_backend` reporting label to use `eyes.backend`.

## v6 Bridge Update (`feat/arms-v6-bridge`)
- Wired `SpatialCrossAttnPosBiasGrounder` (`SPOTLESS_MOTOR_CKPT`) + `source` + `stage_ms` (`capture` / `preprocess` / `stage1`) in `spotless/worker_entry.py`.
- Replaced PIL resize + full-frame median sort with fast strided downsample + `::4` median:
  - **BEFORE:** `44.4 ms` warm (`capture 2.05 ms`, `preprocess 38.27 ms`, `stage1 3.32 ms`)
  - **AFTER:** **`14.71 ms` best / `16.24 ms` median** (`capture 2.11 ms`, `preprocess 9.07 ms`, `stage1 2.64 ms` — **2.7–3.0× faster, ~61.6 Hz**!)
- GPU after SIGTERM: **`11 MiB / 8188 MiB` (`0 MiB` leaked)**, dry-run guard `refused=True`.
