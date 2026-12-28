"""Persistent GPU worker running inside the tier-matched Python venv (.venv-qwen35 or .venv).

Speaks JSON-lines over stdin/stdout (stdout is strictly reserved for protocol frames;
all prints/warnings/model logs are redirected to stderr!).

Holds ONE resident backbone shared across both:
  - "motor" mode: StreamingEyes (wlr-screencopy SHM / grim fallback) + SpatialCrossAttnDualGrounder
  - "reason" mode: GatedRMSNormRecurrence + TemporalLatentCell + k0/latent/cot generation
"""

from __future__ import annotations

import gc
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

# Save real protocol stdout before redirecting sys.stdout -> sys.stderr!
_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr


def _reply(req_id: Any, result: Dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps({"id": req_id, "result": result}) + "\n")
    _PROTO_OUT.flush()


class SpotlessWorker:
    def __init__(self) -> None:
        self.tier = os.environ.get("SPOTLESS_TIER", "2b").lower()
        self.arms_path = os.environ.get("SPOTLESS_ARMS_PATH", "")
        self.latent_path = os.environ.get("SPOTLESS_LATENT_PATH", "")
        self.dry_run = os.environ.get("SPOTLESS_DRY_RUN", "1").lower() not in ("0", "false", "no", "off")
        self.active_mode = "motor"
        self._stop = False

        # Lazy heavy resources
        self._eyes: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._tokenizer: Any = None
        self._d_model: int = 0
        self._grounder: Any = None
        self._latent_cell: Any = None
        self._mem_state: Any = None
        self._mem_steps: int = 0
        self._model_loads: int = 0
        self._latent_adapter: Any = None
        self._gated: Any = None

        for path in (self.arms_path, self.latent_path):
            if path and Path(path).is_dir() and path not in sys.path:
                sys.path.insert(0, path)

    def _vram_mb(self) -> Dict[str, float]:
        try:
            import torch

            if torch.cuda.is_available():
                return {
                    "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
                    "reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 2),
                    "peak_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
                }
        except Exception:
            pass
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0}

    def _ensure_eyes(self) -> Any:
        if self._eyes is None:
            from spotless_arms.capture.streaming_eyes import StreamingEyes

            self._eyes = StreamingEyes(prefer_shm=True, width=1920, height=1080).start()
            # Give the wlr-screencopy SHM daemon a tiny window to publish its first frame
            if getattr(self._eyes, "backend", "") == "wlr_screencopy_shm":
                time.sleep(0.05)
        return self._eyes

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        import torch
        from spotless_arms.models.tiers import get_tier_spec
        from spotless_arms.train_tier_vla import load_unified_vlm

        spec = get_tier_spec(self.tier if self.tier != "legacy" else "9b")
        torch.cuda.reset_peak_memory_stats()
        self._model, self._processor, self._d_model = load_unified_vlm(
            spec.primary_model_id,
            quant=spec.preferred_quant,
            device="cuda:0",
        )
        self._tokenizer = getattr(self._processor, "tokenizer", self._processor)
        self._model_loads += 1

    def _ensure_grounder(self) -> Any:
        if self._grounder is None:
            import torch
            from spotless_arms.models.equivariant_grounder_v6 import SpatialCrossAttnPosBiasGrounder

            self._ensure_model()
            ckpt_path = os.environ.get("SPOTLESS_MOTOR_CKPT", "")
            if ckpt_path and Path(ckpt_path).is_file():
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                self._grounder = SpatialCrossAttnPosBiasGrounder(
                    d_model=int(ck["d_model"]),
                    ch=int(ck["ch"]),
                    embed_dim=int(ck["embed_dim"]),
                    num_heads=4,
                    padding_mode="replicate",
                ).to("cuda:0", dtype=torch.float32).eval()
                self._grounder.load_state_dict(ck["state_dict"])
            else:
                self._grounder = SpatialCrossAttnPosBiasGrounder(
                    d_model=self._d_model, ch=64, embed_dim=128, num_heads=4, padding_mode="replicate"
                ).to("cuda:0", dtype=torch.float32).eval()
        return self._grounder

    def _ensure_temporal_cell(self) -> Any:
        if self._latent_cell is None:
            import torch
            from spotless_latent.temporal import TemporalLatentCell

            dim = self._d_model if self._d_model > 0 else 2048
            self._latent_cell = TemporalLatentCell(d_model=dim, hidden_dim=128).to(
                "cuda:0" if torch.cuda.is_available() else "cpu", dtype=torch.float32
            ).eval()
        return self._latent_cell

    def _ensure_gated(self) -> Any:
        if self._gated is None:
            import torch
            from spotless_latent.adapter import SpotlessLatentAdapter, resolve_tier_config
            from spotless_latent.temporal import GatedRMSNormRecurrence

            self._ensure_model()
            cfg = resolve_tier_config(self.tier if self.tier != "legacy" else "9b")
            self._latent_adapter = SpotlessLatentAdapter(d=self._d_model, bottleneck=cfg.bottleneck, dropout=0.0).to(
                "cuda:0", dtype=torch.float32
            ).eval()
            self._gated = GatedRMSNormRecurrence(self._latent_adapter, d_model=self._d_model, init_alpha=0.1).to(
                "cuda:0", dtype=torch.float32
            ).eval()
        return self._gated

    def cmd_status(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "tier": self.tier,
            "active_mode": self.active_mode,
            "model_resident": self._model is not None,
            "model_loads": self._model_loads,
            "d_model": self._d_model,
            "memory_steps": self._mem_steps,
            "vram": self._vram_mb(),
        }

    def cmd_swap_mode(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(args.get("mode", "motor"))
        if mode not in ("motor", "reason"):
            return {"ok": False, "error": f"invalid mode {mode!r}"}
        prev = self.active_mode
        self.active_mode = mode
        return {
            "ok": True,
            "previous_mode": prev,
            "active_mode": self.active_mode,
            "zero_reload": True,
            "model_loads": self._model_loads,
            "vram": self._vram_mb(),
        }

    def cmd_capture(self, args: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eyes = self._ensure_eyes()
            # Trigger a brief poll or grim fallback if no SHM frame yet
            lf = eyes.latest_full_frame()
            backend = str(getattr(eyes, "backend", "shm"))
            if lf is None:
                import numpy as np
                from PIL import Image
                import io, subprocess

                try:
                    raw = subprocess.check_output(["grim", "-t", "png", "-"], timeout=3.0)
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                    arr = np.asarray(img, dtype=np.uint8)
                    eyes.push_frame(arr)
                    lf = eyes.latest_full_frame()
                    backend = "grim_png"
                except Exception:
                    arr = np.zeros((1080, 1920, 3), dtype=np.uint8)
                    eyes.push_frame(arr)
                    lf = eyes.latest_full_frame()
                    backend = "synthetic_blank"
            # StreamingEyes.latest_full_frame() may return (meta, arr) or (arr, meta) or arr
            arr_frame = None
            meta = None
            if isinstance(lf, tuple) and len(lf) == 2:
                a, b = lf
                if hasattr(a, "shape"):
                    arr_frame, meta = a, b
                else:
                    meta, arr_frame = a, b
            elif hasattr(lf, "shape"):
                arr_frame = lf
            res: Dict[str, Any] = {
                "ok": True,
                "backend": backend,
                "frame_seq": getattr(meta, "seq", 0) if meta is not None else 0,
                "width": int(arr_frame.shape[1]) if arr_frame is not None else getattr(meta, "width", 1920),
                "height": int(arr_frame.shape[0]) if arr_frame is not None else getattr(meta, "height", 1080),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            region = args.get("region")
            save_path = args.get("save_path")
            if region:
                p, x0, y0 = eyes.read_patch(
                    int(region.get("x", 0)),
                    int(region.get("y", 0)),
                    int(region.get("w", 64)),
                    int(region.get("h", 64)),
                )
                res["patch_shape"] = list(p.shape)
                res["patch_origin"] = [x0, y0]
                if save_path:
                    from PIL import Image

                    Image.fromarray(p).save(save_path)
                    res["save_path"] = save_path
            return res
        except Exception as exc:
            return {"ok": False, "error": str(exc), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    def cmd_locate(self, args: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            import torch
            from PIL import Image
            from spotless_arms.bench_equivariant_ood import build_dual_branch_inputs
            from spotless_arms.train_tier_vla import _get_embed_tokens

            prompt = str(args.get("target_prompt", "target button"))
            self.active_mode = "motor"
            net = self._ensure_grounder()
            embed = _get_embed_tokens(self._model)

            # Use a compact 640x400 capture or synthetic frame for fast grounding
            t_cap0 = time.perf_counter()
            cap = self.cmd_capture({})
            t_cap_ms = (time.perf_counter() - t_cap0) * 1000.0
            t_pre0 = time.perf_counter()
            eyes = self._ensure_eyes()
            lf = eyes.latest_full_frame()
            arr_frame = None
            if isinstance(lf, tuple) and len(lf) == 2:
                arr_frame = lf[0] if hasattr(lf[0], "shape") else lf[1]
            elif hasattr(lf, "shape"):
                arr_frame = lf
            if arr_frame is not None:
                fh, fw = arr_frame.shape[:2]
                full_w, full_h = float(fw), float(fh)
                # Fast strided downsample (~10x faster than PIL Image.fromarray().resize)
                sy_step = max(1, fh // 400)
                sx_step = max(1, fw // 640)
                small = arr_frame[::sy_step, ::sx_step, :][:400, :640, :]
                arr_f = small.astype("float32") * (1.0 / 255.0)
                gh, gw = (arr_f.shape[0] // 4) * 4, (arr_f.shape[1] // 4) * 4
                arr_f = arr_f[:gh, :gw, :]
                # Subsampled median (0.05 ms vs ~30 ms full-frame sort!)
                med = __import__("numpy").median(arr_f[::4, ::4, :].reshape(-1, 3), axis=0)
                delta = arr_f - med[None, None, :]
                energy = __import__("numpy").linalg.norm(delta, axis=-1)
                gh4, gw4 = gh // 4, gw // 4
                d_tiles = delta.reshape(gh4, 4, gw4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(gh4, gw4, 16, 3)
                e_tiles = energy.reshape(gh4, 4, gw4, 4).transpose(0, 2, 1, 3).reshape(gh4, gw4, 16)
                np_mod = __import__("numpy")
                best_idx = np_mod.argmax(e_tiles, axis=-1)
                gi, gj = np_mod.indices((gh4, gw4))
                sal_np = np_mod.concatenate(
                    [d_tiles[gi, gj, best_idx].transpose(2, 0, 1), e_tiles[gi, gj, best_idx][None, :, :]],
                    axis=0,
                ).astype(np_mod.float32)
                avg_np = d_tiles.mean(axis=2).transpose(2, 0, 1).astype(np_mod.float32)
                sal = torch.from_numpy(np_mod.ascontiguousarray(sal_np))
                avg = torch.from_numpy(np_mod.ascontiguousarray(avg_np))
            else:
                img = Image.new("RGB", (640, 400), (24, 26, 32))
                full_w, full_h = 1920.0, 1080.0
                sal, avg = build_dual_branch_inputs(img, pool=4)
            t_pre_ms = (time.perf_counter() - t_pre0) * 1000.0
            t_s10 = time.perf_counter()
            ids = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=16).input_ids.to("cuda:0")
            with torch.no_grad():
                ptoks = embed(ids).float()
                out = net.forward_dict(sal.unsqueeze(0).to("cuda:0"), avg.unsqueeze(0).to("cuda:0"), ptoks)
            t_s1_ms = (time.perf_counter() - t_s10) * 1000.0
            nx = float(out["argmax_norm"][0, 0].item())
            ny = float(out["argmax_norm"][0, 1].item())
            conf = float(out["probs"].max().item())
            px, py = round(nx * full_w, 1), round(ny * full_h, 1)
            return {
                "ok": True,
                "source": "vision",
                "backend": "live_gpu_posbias_v6",
                "target_prompt": prompt,
                "tier": self.tier,
                "x": px,
                "y": py,
                "bbox": [max(0.0, px - 12.0), max(0.0, py - 12.0), 24.0, 24.0],
                "confidence": round(conf, 4),
                "capture_backend": cap.get("backend", "unknown"),
                "stage_ms": {
                    "capture": round(t_cap_ms, 2),
                    "preprocess": round(t_pre_ms, 2),
                    "stage1": round(t_s1_ms, 2),
                },
                "model_loads": self._model_loads,
                "vram": self._vram_mb(),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    def cmd_reason(self, args: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            import torch
            from train_latent_v2_recurrent import _format_prompt, _get_lm_parts

            prompt = str(args.get("prompt", ""))
            mode = str(args.get("mode", "k0"))
            k_req = args.get("k")
            max_new = int(args.get("max_new_tokens", 32 if mode != "cot" else 128))
            self.active_mode = "reason"
            gated = self._ensure_gated()
            lm, embed, norm, lm_head = _get_lm_parts(self._model)
            model_dtype = embed.weight.dtype

            text = _format_prompt(self._tokenizer, prompt, cot=(mode == "cot"))
            ids = self._tokenizer(text, return_tensors="pt").input_ids.to("cuda:0")
            with torch.no_grad():
                if mode == "latent":
                    k_steps = int(k_req) if k_req is not None else 4
                    out0 = lm(inputs_embeds=embed(ids), use_cache=True)
                    pkv = out0.past_key_values
                    h0 = out0.last_hidden_state[:, -1:, :]
                    h_k, _ = gated.unroll(h0, k_steps=k_steps, track_drift=False)
                    hv = gated.adapter.verbalize(h_k.float()).to(model_dtype)
                    next_tok = lm_head(norm(hv).to(lm_head.weight.dtype))[:, -1, :].argmax(dim=-1, keepdim=True)
                    toks = [int(next_tok.item())]
                    for _ in range(max_new - 1):
                        if int(next_tok.item()) == self._tokenizer.eos_token_id:
                            break
                        out = lm(inputs_embeds=embed(next_tok), past_key_values=pkv, use_cache=True)
                        pkv = out.past_key_values
                        next_tok = lm_head(norm(out.last_hidden_state[:, -1:, :]).to(lm_head.weight.dtype))[:, -1, :].argmax(dim=-1, keepdim=True)
                        toks.append(int(next_tok.item()))
                    answer = self._tokenizer.decode(toks, skip_special_tokens=True).strip()
                    n_tok = len(toks)
                    eff_k = k_steps
                else:
                    out = self._model.generate(
                        input_ids=ids,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=self._tokenizer.eos_token_id,
                    )
                    gen = out[0, ids.shape[1] :]
                    answer = self._tokenizer.decode(gen, skip_special_tokens=True).strip()
                    n_tok = int(gen.shape[0])
                    eff_k = 0 if mode == "k0" else None

            return {
                "ok": True,
                "backend": "live_gpu",
                "mode": mode,
                "k": eff_k,
                "tier": self.tier,
                "answer": answer,
                "tokens": n_tok,
                "model_loads": self._model_loads,
                "vram": self._vram_mb(),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    def cmd_memory_update(self, args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            import torch

            vec = [float(v) for v in args.get("obs_embedding", [])]
            if not vec:
                return {"ok": False, "error": "obs_embedding must be non-empty list of floats"}
            cell = self._ensure_temporal_cell()
            dev = next(cell.parameters()).device
            # Project/pad incoming vector cleanly to cell.d_model
            x = torch.zeros(1, cell.d_model, device=dev, dtype=torch.float32)
            n = min(len(vec), cell.d_model)
            x[0, :n] = torch.tensor(vec[:n], device=dev, dtype=torch.float32)
            with torch.no_grad():
                fused, self._mem_state = cell(x, self._mem_state)
            self._mem_steps += 1
            return {
                "ok": True,
                "backend": "TemporalLatentCell",
                "steps": self._mem_steps,
                "dim": cell.d_model,
                "fused_norm": round(float(fused.norm().item()), 4),
                "vram": self._vram_mb(),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def cmd_memory_reset(self) -> Dict[str, Any]:
        self._mem_state = None
        self._mem_steps = 0
        return {"ok": True, "backend": "TemporalLatentCell", "steps": 0}

    def close(self) -> None:
        if self._eyes is not None:
            try:
                self._eyes.close()
            except Exception:
                pass
            self._eyes = None
        self._model = None
        self._processor = None
        self._grounder = None
        self._latent_cell = None
        self._gated = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def serve(self) -> None:
        def _sig(_s: int, _f: Any) -> None:
            self._stop = True

        signal.signal(signal.SIGTERM, _sig)
        signal.signal(signal.SIGINT, _sig)
        try:
            for line in sys.stdin:
                if self._stop:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                req_id = msg.get("id")
                cmd = str(msg.get("cmd", ""))
                args = msg.get("args") or {}
                if cmd == "shutdown":
                    _reply(req_id, {"ok": True, "shutdown": True})
                    break
                if cmd == "ping":
                    _reply(req_id, {"ok": True, "pong": True})
                elif cmd == "status":
                    _reply(req_id, self.cmd_status())
                elif cmd == "swap_mode":
                    _reply(req_id, self.cmd_swap_mode(args))
                elif cmd == "capture":
                    _reply(req_id, self.cmd_capture(args))
                elif cmd == "locate":
                    _reply(req_id, self.cmd_locate(args))
                elif cmd == "reason":
                    _reply(req_id, self.cmd_reason(args))
                elif cmd == "memory_update":
                    _reply(req_id, self.cmd_memory_update(args))
                elif cmd == "memory_reset":
                    _reply(req_id, self.cmd_memory_reset())
                else:
                    _reply(req_id, {"ok": False, "error": f"unknown worker cmd {cmd!r}"})
        finally:
            self.close()


if __name__ == "__main__":
    SpotlessWorker().serve()
