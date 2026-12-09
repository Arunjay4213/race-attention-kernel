"""Differentiable non-causal RACE Attention on the CUDA kernels.

    from ops import race_attention
    o = race_attention(q, k, v, W, beta)   # q, k, v: [B, H, N, d] bf16 CUDA
    o.float().sum().backward()             # fills q.grad, k.grad, v.grad, beta.grad
    o = race_attention(q, k, v, W, beta, tensor_cores=True)   # tensor-core forward

W ([L, P, d] fp32) is a fixed random buffer and never receives a gradient.
beta is a one-element tensor (typically an nn.Parameter) or a Python float.
Neither a float nor a CPU tensor beta makes the call wait for the GPU; only
the gradient of a CPU beta is copied back synchronously.
The math, the saved tensors and the gradient formulas are in
BACKWARD_DERIVATION.md; shapes and limits are those of the forward (README.md).
tensor_cores=True runs the tensor-core forward (opt-in, within the tolerance
in tests/numerics.py); the backward runs on fp32 cores either way.
"""
from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from build import load_extension


class RaceAttentionFunction(torch.autograd.Function):
    """o = race(q, k, v, W, beta) with the hand-written backward kernels.

    Saved for backward: q, k, v, W, beta and the reduced bucket sums A, B
    (L * R * (d + 1) fp32 per head, the forward's workspace tile 0). The
    output O and the per-token denominators are not saved: the backward
    recomputes Den from A and never needs O (see BACKWARD_DERIVATION.md).
    """

    @staticmethod
    def forward(ctx, q, k, v, W, beta, tensor_cores):
        out, bucket_totals = load_extension(verbose=False).forward_train(
            q, k, v, W, beta, tensor_cores
        )
        ctx.save_for_backward(q, k, v, W, beta, bucket_totals)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        # once_differentiable: the backward is itself a kernel on saved
        # intermediates, not a composition of differentiable ops, so a second
        # derivative through it would be silently wrong. With the decorator,
        # double backward raises instead.
        needs_q, needs_k, needs_v, _, needs_beta, _ = ctx.needs_input_grad
        if not (needs_q or needs_k or needs_v or needs_beta):
            return None, None, None, None, None, None
        q, k, v, W, beta, bucket_totals = ctx.saved_tensors
        # Autograd may hand over a non-contiguous or stride-0 gradient (for
        # example the expanded ones of o.sum()); the kernels need dense rows.
        grad_out = grad_out.to(q.dtype).contiguous()
        dq, dk, dv, dbeta = load_extension(verbose=False).backward(
            grad_out, q, k, v, W, beta, bucket_totals
        )
        # All four gradients come out of the same five launches (dq and the
        # per-token weights feed dk, dv and d beta), so unneeded ones are only
        # dropped here.
        return (
            dq if needs_q else None,
            dk if needs_k else None,
            dv if needs_v else None,
            None,  # W is fixed: no dW
            dbeta.to(device=beta.device, dtype=beta.dtype).reshape(beta.shape)
            if needs_beta
            else None,
            None,  # tensor_cores
        )


def race_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor,
    beta: torch.Tensor | float, *, tensor_cores: bool = False,
) -> torch.Tensor:
    """Non-causal RACE Attention (paper Algorithm 1), differentiable in q, k, v, beta.

    Args:
        q, k, v: [B, H, N, d] bf16 CUDA tensors, contiguous, identical shapes.
        W: [L, P, d] fp32 fixed random planes on the same device; must not
            require grad (there is no dW).
        beta: one-element floating tensor on any device, or a float.
        tensor_cores: run the tensor-core forward (bf16 corner probabilities,
            a looser tolerance; see README.md). q, k and v must then be
            16-byte aligned, which a fresh tensor always is; the binding
            raises otherwise. The backward runs on fp32 cores either way.

    Returns:
        o: [B, H, N, d] bf16.
    """
    if W.requires_grad:
        raise ValueError("W is a fixed random buffer and has no gradient; pass W.detach()")
    if not isinstance(beta, torch.Tensor):
        # Rounded to fp32 on the host, where a value out of range becomes inf
        # (torch.full raises on one). The scalar is then made on q's device by
        # a fill kernel: a CPU scalar would have to be copied over, and that
        # copy waits for the stream to drain.
        value = torch.tensor(float(beta), dtype=torch.float32).item()
        beta = torch.full((), value, dtype=torch.float32, device=q.device)
    return RaceAttentionFunction.apply(q, k, v, W, beta, tensor_cores)
