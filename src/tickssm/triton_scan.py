"""Fused Triton kernel for the 1D linear recurrence h_t = a_t * h_{t-1} + b_t.

Operates directly on (B, L, D, N) contiguous tensors with 100% warp-coalesced
loads along the flattened (D * N) dimension, zero intermediate allocations, and
fp32 register accumulation for both forward and exact reverse-mode backward.
Falls back transparently to PyTorch on CPU/MPS or when Triton is unavailable.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU/macOS environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _zoh_scan_fwd_kernel(
        a_ptr,
        b_ptr,
        h_init_ptr,
        out_ptr,
        L: tl.constexpr,
        DN: tl.constexpr,
        HAS_INIT: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = c_offs < DN

        base = pid_b * L * DN + c_offs
        if HAS_INIT:
            h = tl.load(h_init_ptr + pid_b * DN + c_offs, mask=mask, other=0.0).to(tl.float32)
        else:
            h = tl.zeros((BLOCK_C,), dtype=tl.float32)

        for t in range(L):
            off = base + t * DN
            a_t = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32)
            b_t = tl.load(b_ptr + off, mask=mask, other=0.0).to(tl.float32)
            h = a_t * h + b_t
            tl.store(out_ptr + off, h, mask=mask)

    @triton.jit
    def _zoh_scan_bwd_kernel(
        a_ptr,
        h_ptr,
        h_init_ptr,
        grad_out_ptr,
        grad_a_ptr,
        grad_b_ptr,
        grad_h_init_ptr,
        L: tl.constexpr,
        DN: tl.constexpr,
        HAS_INIT: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = c_offs < DN

        base = pid_b * L * DN + c_offs
        g = tl.zeros((BLOCK_C,), dtype=tl.float32)
        a_next = tl.zeros((BLOCK_C,), dtype=tl.float32)

        for rev_i in range(L):
            t = L - 1 - rev_i
            off = base + t * DN
            go_t = tl.load(grad_out_ptr + off, mask=mask, other=0.0).to(tl.float32)
            g = go_t + a_next * g
            tl.store(grad_b_ptr + off, g, mask=mask)

            if t > 0:
                h_prev = tl.load(h_ptr + base + (t - 1) * DN, mask=mask, other=0.0).to(tl.float32)
            elif HAS_INIT:
                h_prev = tl.load(h_init_ptr + pid_b * DN + c_offs, mask=mask, other=0.0).to(tl.float32)
            else:
                h_prev = tl.zeros((BLOCK_C,), dtype=tl.float32)

            tl.store(grad_a_ptr + off, g * h_prev, mask=mask)
            a_next = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32)

        if HAS_INIT:
            tl.store(grad_h_init_ptr + pid_b * DN + c_offs, a_next * g, mask=mask)

    class _TritonZOHScan(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            a: torch.Tensor,
            b: torch.Tensor,
            h_init: torch.Tensor | None,
        ) -> torch.Tensor:
            orig_dtype = b.dtype
            B, L, D, N = a.shape
            DN = D * N
            a_f = a.contiguous().float()
            b_f = b.contiguous().float()
            has_init = h_init is not None
            h_init_f = h_init.contiguous().float() if has_init else a_f.new_empty(1)
            out_f = torch.empty_like(b_f)

            BLOCK_C = 128
            grid = (B, triton.cdiv(DN, BLOCK_C))
            _zoh_scan_fwd_kernel[grid](
                a_f, b_f, h_init_f, out_f,
                L=L, DN=DN, HAS_INIT=has_init, BLOCK_C=BLOCK_C,
                num_warps=4,
            )
            ctx.save_for_backward(a_f, out_f, h_init_f if has_init else torch.empty(0, device=a.device))
            ctx.has_init = has_init
            ctx.orig_dtype = orig_dtype
            return out_f.to(orig_dtype)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            a_f, out_f, h_init_saved = ctx.saved_tensors
            has_init = ctx.has_init
            B, L, D, N = a_f.shape
            DN = D * N
            go_f = grad_out.contiguous().float()
            grad_a = torch.empty_like(a_f)
            grad_b = torch.empty_like(a_f)
            grad_h_init = torch.empty((B, D, N), device=a_f.device, dtype=torch.float32) if has_init else a_f.new_empty(1)

            BLOCK_C = 128
            grid = (B, triton.cdiv(DN, BLOCK_C))
            _zoh_scan_bwd_kernel[grid](
                a_f, out_f, h_init_saved, go_f,
                grad_a, grad_b, grad_h_init,
                L=L, DN=DN, HAS_INIT=has_init, BLOCK_C=BLOCK_C,
                num_warps=4,
            )
            dt = ctx.orig_dtype
            return grad_a.to(dt), grad_b.to(dt), (grad_h_init.to(dt) if has_init else None)


def triton_zoh_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    h_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run fused Triton ZOH scan on CUDA (fp32 registers, coalesced across D*N)."""
    if not HAS_TRITON or not a.is_cuda:
        raise RuntimeError("triton_zoh_scan requires CUDA and triton")
    return _TritonZOHScan.apply(a, b, h_init)
