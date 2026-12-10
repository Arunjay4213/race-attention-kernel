"""Differentiable causal RACE Attention on the CUDA kernels.

    from ops import race_causal_attention
    o = race_causal_attention(q, k, v, W, beta)   # q, k, v: [B, H, T, d] bf16 CUDA
    o.float().sum().backward()                    # fills q.grad, k.grad, v.grad, beta.grad
    o = race_causal_attention(q, k, v, W, beta, tensor_cores=True)   # v2b forward

W ([L, P, d] fp32) is a fixed random buffer and never receives a gradient.
beta is a one-element tensor (typically an nn.Parameter) or a Python float.
The math, the saved tensors and the gradient formulas are in
BACKWARD_DERIVATION.md; shapes and limits are those of the forward
(README.md), and the backward must also fit the GPU's shared memory
(backward_fits_on_device in the binding).
tensor_cores=True runs the v2b (tensor-core) forward for the output; the
backward runs on fp32 CUDA cores either way and is the gradient of the exact
(fp32) function: the saved prefix states then come from an extra v2a tile-sum
and scan pass, not from v2b's bf16-rounded ones.
"""
from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from build import load_extension


class RaceCausalFunction(torch.autograd.Function):
    """o = race_causal(q, k, v, W, beta) with the hand-written backward kernels.

    Saved for backward: q, k, v, W, beta and the forward's workspace after the
    tile scan (the exclusive prefix state at each tile start, L * R * (d + 1)
    fp32 per tile per head) with its tile length. O and the per-token
    denominators are not saved: the backward recomputes Den and never needs O
    (see BACKWARD_DERIVATION.md section 8).
    """

    @staticmethod
    def forward(ctx, q, k, v, W, beta, tensor_cores):
        out, workspace, tile_tokens = load_extension(verbose=False).forward_train(
            q, k, v, W, beta, tensor_cores=tensor_cores
        )
        ctx.save_for_backward(q, k, v, W, beta, workspace)
        ctx.tile_tokens = tile_tokens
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
        q, k, v, W, beta, workspace = ctx.saved_tensors
        # Autograd may hand over a non-contiguous or stride-0 gradient (for
        # example the expanded ones of o.sum()); the kernels need dense rows.
        grad_out = grad_out.to(q.dtype).contiguous()
        # The query walk always runs (it produces the per-token weights the
        # key side needs); the key side (dk, dv and d beta) runs only when one
        # of its gradients is wanted.
        key_side = needs_k or needs_v or needs_beta
        dq, dk, dv, dbeta = load_extension(verbose=False).backward(
            grad_out, q, k, v, W, beta, workspace, ctx.tile_tokens, key_side=key_side
        )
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


def race_causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor,
    beta: torch.Tensor | float, *, tensor_cores: bool = False,
) -> torch.Tensor:
    """Causal RACE Attention (paper Algorithm 1 made causal), differentiable in q, k, v, beta.

    Args:
        q, k, v: [B, H, T, d] bf16 CUDA tensors, contiguous, 16-byte aligned,
            identical shapes.
        W: [L, P, d] fp32 fixed random planes on the same device; must not
            require grad (there is no dW).
        beta: one-element floating tensor on any device, or a float.
        tensor_cores: run the v2b (tensor-core) forward; the backward runs on
            fp32 cores either way.

    Returns:
        o: [B, H, T, d] bf16, o_i = sum_{j<=i} k_ij v_j / sum_{j<=i} k_ij.
    """
    if W.requires_grad:
        raise ValueError("W is a fixed random buffer and has no gradient; pass W.detach()")
    if not isinstance(beta, torch.Tensor):
        # Rounded to fp32 on the host, then made on q's device by a fill
        # kernel: a CPU scalar would have to be copied over, and that copy
        # waits for the stream to drain.
        value = torch.tensor(float(beta), dtype=torch.float32).item()
        beta = torch.full((), value, dtype=torch.float32, device=q.device)
    return RaceCausalFunction.apply(q, k, v, W, beta, tensor_cores)
