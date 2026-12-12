"""FlashRT — vectorized RoPE apply for the DreamZero SM90 pointer pipeline.

The prebuilt ``fvk.rope_apply_bf16_to_bf16`` is a scalar kernel (one
complex pair per thread, 2-byte accesses, freq pair re-read per head):
~1.2 TB/s on H100 while the other fused elementwise kernels reach
~2.9 TB/s. This module is a bit-exact Triton replacement (JIT-compiled
at runtime — no nvcc / kernel rebuild needed) that moves 8 heads
(1024 bf16) per block iteration with contiguous vectorized accesses
and loads each token's fp32 freq pair once per row: ~2.6 TB/s, ~2.1x.

Bit-exactness contract vs the prebuilt kernel (verified on 9.2M-element
random sweeps at T=880/1760/1809, scales 0.1/1/10, plus denormal probes
and 80-launch repeated-application stress):

* fp32 FMA order matches the ``--use_fast_math`` SASS of
  ``csrc/quantize/rope_apply_bf16.cu``::

      re_y = fma(re_x, re_f, -(im_x * im_f))
      im_y = fma(im_x, re_f,  (re_x * im_f))

* FTZ emulation: the CUDA kernel flushes fp32 denormal arithmetic
  inputs/outputs (``--use_fast_math``); ``tl.where(|x| < FLT_MIN, 0, x)``
  on the operands and results reproduces that at no measurable cost.
  (Real DreamZero q/k are RMSNorm outputs at O(1) and cos/sin freqs are
  unit-norm, so denormals never occur in practice; the emulation keeps
  the kernel a true drop-in regardless.)

The fast path covers exactly the DreamZero call shape: B=1, in-place,
head_dim 128, N divisible by 8, seq_len == T (the whole sequence is
rotated), and the requested stream is the current stream (Triton 3.4
launches on the current stream only). Anything else falls back to the
prebuilt kernel, as does a missing Triton install.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _rope_qk_row_kernel(X, RE, IM,
                            N: tl.constexpr, HD: tl.constexpr,
                            HPB: tl.constexpr):
        pid = tl.program_id(0)
        xp = X.to(tl.pointer_type(tl.bfloat16)) + pid * (N * HD)
        rep = RE.to(tl.pointer_type(tl.float32))
        imp = IM.to(tl.pointer_type(tl.float32))
        c = tl.arange(0, HD // 2)
        re = tl.load(rep + pid * (HD // 2) + c)
        im = tl.load(imp + pid * (HD // 2) + c)
        re = tl.where(tl.abs(re) < 1.1754943508222875e-38, 0.0, re)
        im = tl.where(tl.abs(im) < 1.1754943508222875e-38, 0.0, im)
        for h0 in tl.static_range(0, N, HPB):
            offs = h0 * HD + tl.arange(0, HPB * HD)
            x = tl.load(xp + offs).to(tl.float32)
            x0, x1 = tl.split(x.reshape(HPB, HD // 2, 2))
            x0 = tl.where(tl.abs(x0) < 1.1754943508222875e-38, 0.0, x0)
            x1 = tl.where(tl.abs(x1) < 1.1754943508222875e-38, 0.0, x1)
            y0 = tl.math.fma(x0, re[None, :], -(x1 * im[None, :]))
            y1 = tl.math.fma(x1, re[None, :], x0 * im[None, :])
            y0 = tl.where(tl.abs(y0) < 1.1754943508222875e-38, 0.0, y0)
            y1 = tl.where(tl.abs(y1) < 1.1754943508222875e-38, 0.0, y1)
            tl.store(xp + offs,
                     tl.join(y0, y1).reshape(HPB * HD).to(tl.bfloat16))


def make_rope_apply(fvk):
    """Return a drop-in ``rope_apply_bf16_to_bf16`` backed by ``fvk``.

    Same positional signature as the prebuilt binding. Routes the
    DreamZero call shape to the Triton kernel and everything else to
    ``fvk.rope_apply_bf16_to_bf16``.
    """
    fallback = fvk.rope_apply_bf16_to_bf16
    if not _HAS_TRITON:
        return fallback

    def rope_apply_bf16_to_bf16(in_ptr, re_ptr, im_ptr, out_ptr,
                                B, T, N, head_dim, seq_len, stream):
        if (in_ptr != out_ptr or B != 1 or head_dim != 128 or N % 8
                or seq_len != T or T <= 0
                or stream != torch.cuda.current_stream().cuda_stream):
            fallback(in_ptr, re_ptr, im_ptr, out_ptr,
                     B, T, N, head_dim, seq_len, stream)
            return
        _rope_qk_row_kernel[(T,)](in_ptr, re_ptr, im_ptr,
                                  N=N, HD=head_dim, HPB=8, num_warps=4)

    return rope_apply_bf16_to_bf16


class _FvkRopeProxy:
    """Delegates every kernel to the real fvk module except RoPE apply."""

    def __init__(self, fvk, rope_apply):
        self._fvk = fvk
        self.rope_apply_bf16_to_bf16 = rope_apply

    def __getattr__(self, name):
        return getattr(self._fvk, name)


def wrap_fvk(fvk):
    """fvk with the vectorized RoPE; unchanged when Triton is absent."""
    if not _HAS_TRITON:
        return fvk
    return _FvkRopeProxy(fvk, make_rope_apply(fvk))


__all__ = ["make_rope_apply", "wrap_fvk", "_HAS_TRITON"]