"""Export any TickSSM 3 / TickSSM-Nano PyTorch checkpoint to compact .tssm binary for tickssm-rs.

Supports both FP32 (quant=0) and per-output-channel symmetric INT8 (quant=1, 4x smaller).
Also emits a PyTorch reference verification file (.ref.bin) so tickssm-rs can assert exact
numerical equivalence (< 1e-4 FP32, > 0.995 cosine INT8) on identical streaming ticks.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from tickssm import FlowSSM, nano_preset
from tickssm.eval_probes import load_pretrained_model

MAGIC = b"TSSM0001"


def _write_linear(f, mod: torch.nn.Linear, quant_int8: bool) -> None:
    w = mod.weight.detach().float().cpu().numpy()  # (out, in)
    out_f, in_f = w.shape
    has_bias = 1 if mod.bias is not None else 0
    f.write(struct.pack("<III", out_f, in_f, has_bias))
    if quant_int8:
        max_abs = np.maximum(np.max(np.abs(w), axis=1), 1e-8).astype(np.float32)
        scale = max_abs / 127.0
        wq = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
        f.write(scale.tobytes())
        f.write(wq.tobytes())
    else:
        f.write(w.astype("<f4").tobytes())
    if has_bias:
        b = mod.bias.detach().float().cpu().numpy().astype("<f4")
        f.write(b.tobytes())


def export_model(model: FlowSSM, out_path: Path, quant_int8: bool = False, write_ref: bool = True) -> None:
    model.eval()
    cfg = model.config
    d_inner = cfg.d_model * cfg.expand
    n_bins = len(cfg.decision_horizons_sec) if model.decision_head is not None else 0
    anchor = 1 if (model.decision_head is not None and model.decision_head.anchor) else 0
    quant_flag = 1 if quant_int8 else 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC)
        f.write(
            struct.pack(
                "<IIIIIIIIII",
                quant_flag,
                cfg.in_features,
                cfg.d_model,
                cfg.n_layers,
                cfg.d_state,
                cfg.d_conv,
                d_inner,
                n_bins,
                anchor,
                0,
            )
        )
        # Input projection: Linear(in_features, d_model) + SiLU + Linear(d_model, d_model)
        _write_linear(f, model.backbone.input_proj[0], quant_int8)
        _write_linear(f, model.backbone.input_proj[2], quant_int8)

        # Layers
        for layer in model.backbone.layers:
            f.write(layer.norm.weight.detach().float().cpu().numpy().astype("<f4").tobytes())
            _write_linear(f, layer.in_proj, quant_int8)
            f.write(layer.conv1d.weight.detach().float().cpu().numpy().reshape(d_inner, cfg.d_conv).astype("<f4").tobytes())
            f.write(layer.conv1d.bias.detach().float().cpu().numpy().astype("<f4").tobytes())
            _write_linear(f, layer.dt_proj, quant_int8)
            f.write(layer.time_proj.weight.detach().float().cpu().numpy().reshape(d_inner).astype("<f4").tobytes())
            _write_linear(f, layer.B_proj, quant_int8)
            _write_linear(f, layer.C_proj, quant_int8)
            # Precompute A = exp(A_log) directly for zero exp() at runtime
            A = torch.exp(layer.A_log.detach().float()).cpu().numpy().reshape(d_inner, cfg.d_state).astype("<f4")
            f.write(A.tobytes())
            f.write(layer.D_skip.detach().float().cpu().numpy().astype("<f4").tobytes())
            _write_linear(f, layer.out_proj, quant_int8)

        # Final RMSNorm
        f.write(model.backbone.final_norm.weight.detach().float().cpu().numpy().astype("<f4").tobytes())

        # Optional DecisionHead
        if n_bins > 0 and model.decision_head is not None:
            widths = model.decision_head.bin_widths.detach().float().cpu().numpy().astype("<f4")
            f.write(widths.tobytes())
            _write_linear(f, model.decision_head.proj[0], quant_int8)
            _write_linear(f, model.decision_head.proj[2], quant_int8)

    size_kb = out_path.stat().st_size / 1024.0
    print(f"[exported] {out_path} ({size_kb:.1f} KB, quant={'INT8' if quant_int8 else 'FP32'})")

    if write_ref:
        torch.manual_seed(123)
        n_steps = 8
        xs = torch.randn(n_steps, cfg.in_features)
        dts = torch.rand(n_steps, 1) * 0.8
        vol = torch.tensor([12.5])
        rate = torch.tensor([4.2])
        states = model.init_states(1, torch.device("cpu"))
        h_last = None
        fc_last = None
        with torch.no_grad():
            for t in range(n_steps):
                h_last, states = model.step(xs[t : t + 1], dts[t : t + 1], states)
                if model.decision_head is not None:
                    fc_last = model.forecast(h_last, vol_bps=vol, rate_per_sec=rate)
        ref_path = out_path.with_suffix(".ref.bin")
        with ref_path.open("wb") as rf:
            rf.write(struct.pack("<Iff", n_steps, float(vol.item()), float(rate.item())))
            rf.write(xs.numpy().astype("<f4").tobytes())
            rf.write(dts.numpy().astype("<f4").tobytes())
            rf.write(h_last.squeeze(0).numpy().astype("<f4").tobytes())
            if fc_last is not None:
                for key in ("rv_bps", "ret_bps", "event_count", "ofi", "jump_prob"):
                    rf.write(fc_last[key].squeeze(0).numpy().astype("<f4").tobytes())
        print(f"[ref]      {ref_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Export TickSSM 3 or TickSSM-Nano weights to .tssm for Rust engine")
    p.add_argument("--checkpoint", type=Path, default=None, help="Path to PyTorch .pt checkpoint")
    p.add_argument("--nano", action="store_true", help="Export a fresh TickSSM-Nano preset model")
    p.add_argument("--out", type=Path, required=True, help="Output .tssm path")
    p.add_argument("--int8", action="store_true", help="Quantize linear weights to per-channel symmetric INT8")
    args = p.parse_args()

    if args.nano:
        torch.manual_seed(42)
        model = FlowSSM(nano_preset())
    else:
        if args.checkpoint is None:
            raise SystemExit("Provide --checkpoint or --nano")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model, _ = load_pretrained_model(ckpt, torch.device("cpu"))
    export_model(model, args.out, quant_int8=args.int8, write_ref=True)


if __name__ == "__main__":
    main()
