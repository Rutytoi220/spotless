---
name: spotless
description: Use Spotless MCP tools for Wayland screen capture, zero-oracle UI grounding, moving-target tracking, fast latent/CoT reasoning, and persistent multi-frame GUI memory.
---

# Spotless Agent Skill

## When to use each tool
- `spotless_status` / `spotless_list_plugins`: Always call first if unsure which plugins (`arms`, `latent`) or tier are active.
- `spotless_capture_frame`: Grab screen metadata or save a cropped PNG patch. Never ask for raw full-frame pixel dumps in text context.
- `spotless_locate`: Ground a UI target by natural-language description (Stage 1 -> 2 -> 3).
- `spotless_act`: Always leave `dry_run=True` unless the user explicitly started Spotless with `--live-uinput`.
- `spotless_track_target`: Start/step/stop full-duplex tracking of moving UI targets via `wlr-screencopy` SHM.
- `spotless_reason`: Use `mode="cot"` for hard multi-step reasoning (`87.5%` on Tier 4B at 2048 tokens) and `mode="k0"` or `"latent"` only when low latency matters more than accuracy (shallow `k1..k4` showed `0.0 pp` causal skip drop on single-turn OOD tasks).
- `spotless_memory_update` / `spotless_memory_reset`: Maintain persistent multi-frame GUI context (`TemporalLatentCell`).
- `spotless_step`: Combined System 2 reason -> hot-swap -> System 1 locate + dry-run act on a shared resident backbone.
