# OpenCode Integration (`opencode v2.1.3`)

Default config format is **OpenCode V2** (`opencode.v2.jsonc`, using `"mcp": { "servers": { ... } }`). For legacy 1.x users, use `opencode.v1.json`.

## CLI One-Liners (All 3 Modes)

### 1. Arms-only (Vision + Grounding + Tracking)
```bash
opencode mcp add spotless -- env SPOTLESS_PLUGINS=arms SPOTLESS_DRY_RUN=1 spotless serve-mcp
```

### 2. Latent-only (Reasoning + Persistent Memory, no Wayland deps)
```bash
opencode mcp add spotless -- env SPOTLESS_PLUGINS=latent SPOTLESS_TIER=2b spotless serve-mcp
```

### 3. Combined (`arms + latent`, shared backbone hot-swap `< 7.2 GB` VRAM)
```bash
opencode mcp add spotless -- env SPOTLESS_PLUGINS=arms,latent SPOTLESS_TIER=2b SPOTLESS_DRY_RUN=1 spotless serve-mcp
```

> **Safety:** `SPOTLESS_DRY_RUN=1` is the default. Live `/dev/uinput` clicks are refused unless `--live-uinput` is explicitly passed on startup.
