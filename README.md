# Spotless

Thin, zero-bloat plug-and-play host, CLI, warm Unix-socket daemon, and MCP server that lets you run **[spotless-arms](https://github.com/Rutytoi220/spotless-arms)** and **[spotless-latent-engine](https://github.com/Rutytoi220/spotless-latent-engine)** **individually OR combined** — and wire them into OpenCode or any MCP-compatible agent in seconds.

Neither `spotless-arms` nor `spotless-latent-engine` depends on the other. Importing `spotless` never imports `torch`, `transformers`, or Wayland libraries.

## Quick Start

### (a) `arms`-only (Vision + Grounding + Tracking)
```bash
uv pip install -e ".[arms,mcp]"
SPOTLESS_PLUGINS=arms spotless status
SPOTLESS_PLUGINS=arms spotless serve-mcp
```

### (b) `latent`-only (Reasoning + Persistent Memory, no Wayland deps)
```bash
uv pip install -e ".[latent,mcp]"
SPOTLESS_PLUGINS=latent spotless status
SPOTLESS_PLUGINS=latent spotless serve-mcp
```

### (c) `arms + latent` (Combined, shared backbone hot-swap `< 7.2 GB` VRAM)
```bash
uv pip install -e ".[all]"
spotless doctor
spotless daemon   # optional warm Unix-socket server ($XDG_RUNTIME_DIR/spotless.sock)
```

### (d) Add to OpenCode (`v2.1.3`)
```bash
opencode mcp add spotless -- env SPOTLESS_PLUGINS=arms,latent SPOTLESS_TIER=2b SPOTLESS_DRY_RUN=1 spotless serve-mcp
```
See [`integrations/opencode/`](integrations/opencode/) for V2 (`opencode.v2.jsonc`), legacy V1 (`opencode.v1.json`), and `SKILL.md`.

## What Works Well vs Honest Caveats (v4)

**Measured wins (`feat/spotless-v4`):**
- **Live streaming eyes (`wlr-screencopy` + SHM):** `145.7 Hz` at `1920x1080`, `read_patch(64x64)` `0.0071 ms p50`.
- **CUDA Graph fast loop (`PixelRefinerNet 64x64`):** `0.213 ms p50` / `0.266 ms p95` (`4694.8 Hz`, `2.52×` vs eager).
- **Equivariant cross-attention grounding (Tier 2B, `n=120`):** `55.8%` seen / **`41.7%` unseen** (`6.4 px` median, `0.00 pp` exact roll-shift delta).
- **Persistent temporal memory (`TemporalLatentCell`, noisy 6-frame GUI trace `n=200`, 35% occlusion):** **`99.0%`** vs FIFO mean buffer `54.5%` (**+44.5 pp**) vs stateless `26.5%`.

**Honest caveats:**
- **Shallow latent reasoning:** On Tier 4B single-turn OOD tasks (`n=115`), uncapped `text_cot(2048)` reached **`87.5%`** (`think_closed=100%`, `46.0 s`), whereas `k0/k1/k2/k4` scored `34.8%` (`167 ms`) with **`0.0 pp` causal skip-step drop**. Use `mode="cot"` when accuracy matters over speed.
- **Soak test scope:** The `45.4 MB` peak / `+0.033 MB` drift 240-tick dual-stream soak used lightweight mock cortex adapters; full resident `4B` VLM + live SHM soak verification is still pending.
- **Dry-run by default:** `SPOTLESS_DRY_RUN=1` is enforced everywhere. Live `/dev/uinput` clicks are refused unless `--live-uinput` is explicitly passed.
- **Dual `transformers` venv split:** Legacy `MiniCPM-V-2_6` requires `transformers<5.0.0`, while `Qwen3.5` requires `transformers>=5.0.0`. Use `SPOTLESS_ARMS_PYTHON` / `SPOTLESS_LATENT_PYTHON` and inspect `spotless doctor`.

## Decoupled Zelyr Integration
`~/Projects/Zelyr` is untouched. See `spotless-arms/integrations/zelyr/INTEGRATION_ZELYR.md`.

## License
MIT

## One-Line Install

```bash
curl -fsSL https://raw.githubusercontent.com/Rutytoi220/spotless/feat/arms-v6-bridge/install.sh | bash
```
