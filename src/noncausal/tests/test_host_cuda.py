"""GPU tests of the host side of the binding and ops.py: how beta reaches the kernels.

Skipped when no CUDA device is present. A float, a CPU tensor (fp32 or fp64)
and a CUDA tensor beta must give bit-identical outputs and gradients, and
neither a float nor a CPU beta may synchronize the stream (checked with
torch.cuda.set_sync_debug_mode("error"), which raises on any synchronizing
torch call).
"""
from __future__ import annotations

import contextlib

import pytest
import torch

from numerics import (
    assert_beta_grad_close,
    make_bf16_grad_output,
    make_bf16_inputs,
    reference_backward,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

BETA = 0.9


@pytest.fixture(scope="module")
def race():
    from build import load_extension

    return load_extension(verbose=False)


@pytest.fixture(scope="module")
def ops(race):
    import ops as ops_module

    return ops_module


@contextlib.contextmanager
def sync_is_an_error():
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def beta_forms():
    return {
        "float": BETA,
        "cpu fp32": torch.tensor(BETA, dtype=torch.float32),
        "cpu fp64": torch.tensor(BETA, dtype=torch.float64),
        "cuda": torch.tensor(BETA, device="cuda"),
    }


def run_ops(ops, q, k, v, W, beta, grad_o):
    """Output and dq, dk, dv (and d beta for a tensor beta) through autograd."""
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    if isinstance(beta, torch.Tensor):
        beta = beta.clone().requires_grad_()
    out = ops.race_attention(*leaves, W, beta)
    out.backward(grad_o)
    grads = [leaf.grad for leaf in leaves]
    beta_grad = beta.grad if isinstance(beta, torch.Tensor) else None
    return out.detach(), grads, beta_grad


@pytest.mark.parametrize("num_planes, num_tables", [(2, 2), (4, 4)])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_beta_forms_are_bit_identical(ops, head_dim, num_planes, num_tables):
    q, k, v, W = make_bf16_inputs(30, 1, 2, 1500, head_dim, num_tables, num_planes, device="cuda")
    grad_o = make_bf16_grad_output(31, q)
    results = {name: run_ops(ops, q, k, v, W, beta, grad_o) for name, beta in beta_forms().items()}
    out, grads, beta_grad = results["cuda"]
    for name, (other_out, other_grads, other_beta_grad) in results.items():
        assert torch.equal(other_out, out), name
        for label, grad, expected in zip(("dq", "dk", "dv"), other_grads, grads, strict=True):
            assert torch.equal(grad, expected), f"{name} {label}"
        if other_beta_grad is not None:
            assert other_beta_grad.item() == beta_grad.item(), name


def test_float_beta_forward_does_not_sync(ops):
    q, k, v, W = make_bf16_inputs(32, 1, 2, 1000, 64, 2, 3, device="cuda")
    with torch.no_grad(), sync_is_an_error():
        ops.race_attention(q, k, v, W, BETA)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_beta_binding_does_not_sync(race, dtype):
    q, k, v, W = make_bf16_inputs(33, 1, 2, 1000, 64, 2, 3, device="cuda")
    grad_o = make_bf16_grad_output(34, q)
    beta = torch.tensor(BETA, dtype=dtype)
    with sync_is_an_error():
        race.forward(q, k, v, W, beta)
        _, bucket_totals = race.forward_train(q, k, v, W, beta)
        race.backward(grad_o, q, k, v, W, beta, bucket_totals)


def test_float_beta_training_step_does_not_sync(ops):
    q, k, v, W = make_bf16_inputs(36, 1, 2, 1000, 64, 2, 3, device="cuda")
    grad_o = make_bf16_grad_output(37, q)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    with sync_is_an_error():
        out = ops.race_attention(q, k, v, W, BETA)
        out.backward(grad_o)


def test_out_of_range_float_beta_becomes_inf(ops):
    # 1e40 does not fit fp32. It must round to inf, as it does in a CPU fp32
    # tensor, and not raise. The outputs may hold NaN, so compare their bits.
    q, k, v, W = make_bf16_inputs(41, 1, 2, 700, 64, 2, 3, device="cuda")
    q.requires_grad_()
    out = ops.race_attention(q, k, v, W, 1e40)
    assert out.grad_fn.saved_tensors[4].item() == float("inf")
    expected = ops.race_attention(q, k, v, W, torch.tensor(1e40, dtype=torch.float32))
    assert torch.equal(out.detach().view(torch.int16), expected.detach().view(torch.int16))


def test_beta_grad_is_written_by_the_kernel(race):
    # The binding allocates d beta without initializing it; the beta reduce
    # must write it. Freeing NaN-filled blocks first makes a missed write show.
    q, k, v, W = make_bf16_inputs(39, 1, 3, 3001, 128, 4, 4, device="cuda")
    grad_o = make_bf16_grad_output(40, q)
    beta = torch.tensor(BETA, device="cuda")
    _, bucket_totals = race.forward_train(q, k, v, W, beta)
    dbetas = []
    for _ in range(2):
        poison = [torch.full((128,), float("nan"), device="cuda") for _ in range(64)]
        del poison
        dbetas.append(race.backward(grad_o, q, k, v, W, beta, bucket_totals)[3])
    assert torch.equal(dbetas[0], dbetas[1])
    ref, scales = reference_backward(grad_o, q, k, v, W, beta.item())
    assert_beta_grad_close(dbetas[0], ref[3], scales[3], beta.item())


def test_float_beta_is_not_shared_between_calls(ops):
    # A device scalar reused across calls could be changed in place by one
    # graph and silently alter another; each call must make its own.
    q, k, v, W = make_bf16_inputs(38, 1, 2, 700, 64, 2, 3, device="cuda")
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    first = ops.race_attention(q, k, v, W, BETA)
    second = ops.race_attention(q, k, v, W, BETA)
    assert torch.equal(first, second)
    first_beta = first.grad_fn.saved_tensors[4]
    second_beta = second.grad_fn.saved_tensors[4]
    assert first_beta.data_ptr() != second_beta.data_ptr()
