"""CPU checks of the causal backward derivation (BACKWARD_DERIVATION.md).

race_causal_backward_reference (prefix and suffix states) and
race_causal_backward_emulation (the kernels' tile and sub-chunk decomposition)
are compared, in fp64, with torch.autograd applied to race_causal_reference,
the forward's ground truth; and the decomposition is checked against finite
differences with gradcheck. All tensors are tiny: the file runs in seconds.
"""
from __future__ import annotations

import itertools
import math

import pytest
import torch

from causal_numerics import (
    BETA_GRAD_TOL_FACTOR,
    grad_error_ratio,
    grads_and_scales,
)
from reference import (
    race_causal_backward_emulation,
    race_causal_backward_reference,
    race_causal_reference,
)

PLANE_COUNTS = [1, 3, 4, 5]
TABLE_COUNTS = [1, 3, 4]
HEAD_DIMS = [64, 128]
BETAS = [1.0 / math.sqrt(128), 1.0, 4.0]
# Two fp64 evaluations of the same VJP in different orders. The measured worst
# case over test_largest_relative_errors_over_the_grid is 1.5e-13 of the
# largest entry of each autograd gradient (dq, where y / Den and A dDen nearly
# cancel) and 4.6e-15 of sum |u_t h_t| for d beta, so 1e-11 only fails on a
# real mismatch.
FP64_TOL = 1e-11


def make_inputs(seed, batch, heads, seq_len, head_dim, num_tables, num_planes):
    gen = torch.Generator().manual_seed(seed)
    shape = (batch, heads, seq_len, head_dim)
    q, k, v, grad_o = (torch.randn(shape, generator=gen, dtype=torch.float64) for _ in range(4))
    W = torch.randn(num_tables, num_planes, head_dim, generator=gen, dtype=torch.float64)
    return q, k, v, grad_o, W


def autograd_grads(grad_o, q, k, v, W, beta):
    inputs = [t.clone().requires_grad_() for t in (q, k, v, beta)]
    out = race_causal_reference(inputs[0], inputs[1], inputs[2], W, inputs[3], block_tokens=8)
    return torch.autograd.grad(out, inputs, grad_o)


def relative_errors(got, expected, q, k, W) -> dict[str, float]:
    """max |got - autograd| / max |autograd| per gradient; for d beta the scale is
    sum |u_t h_t| over every term, because d beta is a sum with heavy cancellation."""
    errors = {}
    for name, a, b in zip(("dq", "dk", "dv"), got[:3], expected[:3], strict=True):
        errors[name] = ((a - b).abs().max() / b.abs().max()).item()
    u_q, u_k = (torch.tanh(torch.einsum("bhnd,lpd->bhnlp", x, W)) for x in (q, k))
    beta_scale = (u_q * got.h_q).abs().sum() + (u_k * got.h_k).abs().sum()
    errors["dbeta"] = ((got.dbeta - expected[3]).abs() / beta_scale).item()
    return errors


@pytest.mark.parametrize("beta_value", BETAS)
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("num_tables", TABLE_COUNTS)
@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
def test_reference_matches_autograd(num_planes, num_tables, head_dim, beta_value):
    # T = 23 with 8-token blocks puts block edges of both scans inside the sequence.
    q, k, v, grad_o, W = make_inputs(
        hash((num_planes, num_tables, head_dim)) % 2**31, 2, 2, 23, head_dim, num_tables, num_planes
    )
    beta = torch.tensor(beta_value, dtype=torch.float64)
    expected = autograd_grads(grad_o, q, k, v, W, beta)
    got = race_causal_backward_reference(grad_o, q, k, v, W, beta, block_tokens=8)
    errors = relative_errors(got, expected, q, k, W)
    assert max(errors.values()) <= FP64_TOL, errors


# (T, tile, chunk): one partial tile; one tile; several tiles with a partial
# last sub-chunk; tile == chunk; and the d = 128, P = 3, L = 3 training shape's
# C = 32 with tiles of 64.
EMULATION_CASES = [(5, 16, 8), (16, 16, 8), (45, 16, 8), (37, 8, 8), (100, 64, 32)]


@pytest.mark.parametrize("seq_len, tile_tokens, chunk_tokens", EMULATION_CASES)
@pytest.mark.parametrize("num_planes, num_tables, head_dim", [(1, 1, 64), (3, 3, 128), (4, 4, 64), (5, 2, 64)])
@pytest.mark.parametrize("beta_value", [1.0 / math.sqrt(128), 2.0])
def test_emulation_matches_autograd(seq_len, tile_tokens, chunk_tokens, num_planes, num_tables,
                                    head_dim, beta_value):
    q, k, v, grad_o, W = make_inputs(seq_len + 7 * num_planes, 1, 2, seq_len, head_dim, num_tables,
                                     num_planes)
    beta = torch.tensor(beta_value, dtype=torch.float64)
    expected = autograd_grads(grad_o, q, k, v, W, beta)
    got = race_causal_backward_emulation(grad_o, q, k, v, W, beta, tile_tokens, chunk_tokens)
    errors = relative_errors(got, expected, q, k, W)
    assert max(errors.values()) <= FP64_TOL, errors
    reference = race_causal_backward_reference(grad_o, q, k, v, W, beta, block_tokens=8)
    torch.testing.assert_close(got.inv_den, reference.inv_den, rtol=1e-12, atol=0)
    torch.testing.assert_close(got.grad_den, reference.grad_den, rtol=1e-10, atol=1e-14)


def test_zero_beta_and_beta_symmetry():
    # beta = 0 makes phi uniform, so every k_ij is the same and O_i is the
    # mean of v_0..v_i, independent of q and k: dq = dk = 0 exactly (every
    # chain to q or k carries a factor beta). O is even in beta (phi(-beta)[r]
    # = phi(beta)[complement of r], and <Phi_Q, Phi_K> does not care how the
    # corners are labelled), so d beta is odd in beta and dq, dk, dv are even.
    q, k, v, grad_o, W = make_inputs(1, 1, 2, 19, 16, 2, 3)
    zero = torch.tensor(0.0, dtype=torch.float64)
    got = race_causal_backward_reference(grad_o, q, k, v, W, zero, block_tokens=8)
    expected = autograd_grads(grad_o, q, k, v, W, zero)
    assert not got.dq.any() and not got.dk.any()
    torch.testing.assert_close(got.dv, expected[2], rtol=1e-12, atol=1e-14)
    assert got.dbeta.abs() <= 1e-14 and expected[3].abs() <= 1e-14

    plus = race_causal_backward_reference(grad_o, q, k, v, W, torch.tensor(0.7, dtype=torch.float64))
    minus = race_causal_backward_reference(grad_o, q, k, v, W, torch.tensor(-0.7, dtype=torch.float64))
    torch.testing.assert_close(minus.dbeta, -plus.dbeta, rtol=1e-12, atol=1e-15)
    for a, b in zip(plus[:3], minus[:3], strict=True):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-15)
    assert plus.dbeta.abs() > 1e-6


def test_first_token_has_no_key_gradient_through_its_own_output():
    # O_0 = v_0 exactly (one key, Num and Den share k_00), so a gradient on
    # O_0 alone reaches only v_0: dv_0 = g_0, and dq, dk, d beta vanish.
    q, k, v, grad_o, W = make_inputs(4, 1, 1, 6, 16, 2, 2)
    grad_o[..., 1:, :] = 0
    got = race_causal_backward_reference(grad_o, q, k, v, W, torch.tensor(0.9, dtype=torch.float64))
    torch.testing.assert_close(got.dv[..., 0, :], grad_o[..., 0, :], rtol=1e-12, atol=1e-14)
    assert got.dv[..., 1:, :].abs().max() == 0
    assert got.dq.abs().max() <= 1e-13 and got.dk.abs().max() <= 1e-13 and got.dbeta.abs() <= 1e-13


class ReferenceAttention(torch.autograd.Function):
    """race_causal_reference with race_causal_backward_reference as its backward,
    so gradcheck compares the decomposition with finite differences directly."""

    @staticmethod
    def forward(ctx, q, k, v, W, beta):
        ctx.save_for_backward(q, k, v, W, beta)
        return race_causal_reference(q, k, v, W, beta)

    @staticmethod
    def backward(ctx, grad_o):
        q, k, v, W, beta = ctx.saved_tensors
        got = race_causal_backward_reference(grad_o, q, k, v, W, beta, block_tokens=2)
        return got.dq, got.dk, got.dv, None, got.dbeta


@pytest.mark.parametrize("num_planes, num_tables", [(1, 1), (3, 2), (5, 2)])
def test_gradcheck_against_finite_differences(num_planes, num_tables):
    # d = 4 keeps |w . x| small enough that tanh is not saturated, so every
    # chain carries a finite-difference-visible gradient.
    q, k, v, _, W = make_inputs(num_planes, 1, 2, 5, 4, num_tables, num_planes)
    beta = torch.tensor(0.8, dtype=torch.float64)
    inputs = [t.clone().requires_grad_() for t in (q, k, v)] + [beta.clone().requires_grad_()]
    assert torch.autograd.gradcheck(
        lambda q_, k_, v_, b_: ReferenceAttention.apply(q_, k_, v_, W, b_), inputs
    )


def test_underflowed_denominator_row_has_zero_gradient():
    # In fp32 with a huge beta a query whose buckets hold no key mass has
    # Den = 0 and output 0 (the forward's convention), so it sends no
    # gradient anywhere and nothing is NaN. Keys hash to one corner; query 1
    # hashes to the opposite corner and sees only key 0..1.
    W = torch.eye(2, 4).unsqueeze(0)
    k = torch.zeros(1, 1, 4, 4)
    k[..., :2] = 5.0
    q = k.clone()
    q[:, :, 1] = -k[:, :, 1]
    v = torch.randn(1, 1, 4, 4, generator=torch.Generator().manual_seed(3))
    grad_o = torch.randn(1, 1, 4, 4, generator=torch.Generator().manual_seed(4))
    beta = torch.tensor(200.0)
    got = race_causal_backward_reference(grad_o, q, k, v, W, beta)
    assert got.inv_den[0, 0, 1] == 0 and got.grad_den[0, 0, 1] == 0
    for grad in got[:4]:
        assert torch.isfinite(grad).all()
    assert not got.dq[:, :, 1].any()
    # Query 1 contributes nothing: zeroing its incoming gradient changes nothing.
    silent = grad_o.clone()
    silent[:, :, 1] = 0
    again = race_causal_backward_reference(silent, q, k, v, W, beta)
    for a, b in zip(got[:4], again[:4], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_largest_relative_errors_over_the_grid():
    # One pass over the reference and emulation grids, reporting the worst
    # error per gradient (visible with pytest -s); the per-case tests above
    # already assert each case.
    worst = {(kind, name): 0.0 for kind in ("reference", "emulation")
             for name in ("dq", "dk", "dv", "dbeta")}
    for num_planes, num_tables, head_dim, beta_value in itertools.product(
        PLANE_COUNTS, TABLE_COUNTS, HEAD_DIMS, BETAS
    ):
        q, k, v, grad_o, W = make_inputs(7, 1, 1, 21, head_dim, num_tables, num_planes)
        beta = torch.tensor(beta_value, dtype=torch.float64)
        expected = autograd_grads(grad_o, q, k, v, W, beta)
        for kind, got in (
            ("reference", race_causal_backward_reference(grad_o, q, k, v, W, beta, block_tokens=8)),
            ("emulation", race_causal_backward_emulation(grad_o, q, k, v, W, beta, 16, 8)),
        ):
            for name, error in relative_errors(got, expected, q, k, W).items():
                worst[kind, name] = max(worst[kind, name], error)
    print("worst relative errors:", {f"{kind} {name}": f"{error:.1e}"
                                     for (kind, name), error in worst.items()})
    assert max(worst.values()) <= FP64_TOL


# (d, P, L, T, tile, chunk): config A with the forward's tile of 2048 over
# two tiles, the training shape with short tiles, and the largest state.
FP32_CASES = [(64, 4, 4, 2600, 2048, 32), (128, 3, 3, 700, 64, 32), (128, 5, 4, 300, 128, 32),
              (64, 1, 1, 333, 32, 32)]


@pytest.mark.parametrize("head_dim, num_planes, num_tables, seq_len, tile_tokens, chunk_tokens",
                         FP32_CASES)
@pytest.mark.parametrize("beta_value", [1.0 / 8, 1.0, 4.0])
def test_fp32_emulation_error_is_far_inside_the_tolerance(head_dim, num_planes, num_tables, seq_len,
                                                          tile_tokens, chunk_tokens, beta_value):
    # The fp32 part of the GPU tolerance (causal_numerics.py, "Gradients"):
    # the kernels' decomposition run in fp32 on bf16-representable inputs
    # must use at most 10% of the absolute term 5e-5 max(1, beta) S_G (and of
    # 1e-6 max(1, beta) S_beta), measured without the bf16 output rounding.
    gen = torch.Generator().manual_seed(seq_len + num_planes)
    shape = (1, 2, seq_len, head_dim)
    q, k, v, grad_o = (torch.randn(shape, generator=gen).to(torch.bfloat16).float() for _ in range(4))
    W = torch.randn(num_tables, num_planes, head_dim, generator=gen)
    ref = race_causal_backward_reference(grad_o.double(), q.double(), k.double(), v.double(),
                                         W.double(), torch.tensor(beta_value, dtype=torch.float64),
                                         return_scales=True)
    (dq, dk, dv, dbeta), scales = grads_and_scales(ref, W.double(), beta_value)
    got = race_causal_backward_emulation(grad_o, q, k, v, W, torch.tensor(beta_value),
                                         tile_tokens, chunk_tokens)
    used = {name: grad_error_ratio(out, expected, scale, beta_value, rounding=0.0)
            for name, out, expected, scale in zip(("dq", "dk", "dv"), got[:3], (dq, dk, dv),
                                                  scales[:3], strict=True)}
    used["dbeta"] = abs(got.dbeta.item() - dbeta.item()) / (
        BETA_GRAD_TOL_FACTOR * max(1.0, beta_value) * scales[3])
    print(f"fp32 emulation, fraction of the absolute term: "
          f"{ {name: f'{value:.3f}' for name, value in used.items()} }")
    assert max(used.values()) <= 0.1, used
