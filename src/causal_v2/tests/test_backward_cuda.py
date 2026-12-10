"""GPU tests of the causal backward (ops.race_causal_attention and the binding's
forward_train / backward) against the fp64 reference.

Skipped without a CUDA device. The reference (race_causal_backward_reference,
checked against autograd in test_backward_reference.py) runs in fp64 on the
GPU on the same bf16 q, k, v and dO the kernels see; the tolerances are
derived in causal_numerics.py ("Gradients"). Shapes whose forward or backward
does not fit the device's shared memory are skipped, not failed.
"""
from __future__ import annotations

import math

import pytest
import torch

from causal_numerics import (
    assert_beta_grad_close,
    assert_grad_close,
    make_bf16_inputs,
    reference_backward,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

# (d, P, L): config A, the authors' training shape (d = 128, P = 3, L = 3),
# the smallest state (S = 2, padded to 16), d = 128 with P = 4 and with the
# largest P that fits a 99 KiB GPU, and an S that is not a multiple of 16.
SHAPES = [(64, 4, 4), (128, 3, 3), (64, 1, 1), (128, 4, 2), (64, 5, 2), (128, 2, 3), (64, 3, 1)]
# Below one sub-chunk, exactly one, one past, not a multiple of 32 or of any
# tile, and long enough for several tiles at small B * H.
SEQ_LENS = [1, 17, 32, 33, 100, 1000, 2500]
BATCH_HEADS = [(1, 1), (2, 3)]


@pytest.fixture(scope="module")
def race():
    from build import load_extension

    return load_extension(verbose=False)


@pytest.fixture(scope="module")
def ops():
    import ops as module

    return module


def case_seed(*params) -> int:
    return hash(params) % (2**31)


def skip_unless_fits(race, head_dim: int, num_planes: int, num_tables: int) -> None:
    if not race.fits_on_device(head_dim, num_planes, num_tables, False):
        pytest.skip("forward output pass does not fit this GPU's shared memory")
    if not race.backward_fits_on_device(head_dim, num_planes, num_tables):
        pytest.skip(
            f"backward needs {race.backward_smem_bytes(head_dim, num_planes, num_tables)} bytes "
            "of shared memory, more than this GPU allows"
        )


def make_case(seed, batch, heads, seq_len, head_dim, num_tables, num_planes):
    q, k, v, W = make_bf16_inputs(seed, batch, heads, seq_len, head_dim, num_tables, num_planes)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    grad_o = torch.randn(q.shape, generator=gen, device="cuda").to(torch.bfloat16)
    return q, k, v, W, grad_o


def kernel_backward(race, q, k, v, W, beta: float, grad_o, tile_tokens: int = 0):
    beta_t = torch.tensor(beta, dtype=torch.float32, device="cuda")
    out, workspace, tile = race.forward_train(q, k, v, W, beta_t, tile_tokens=tile_tokens)
    return out, race.backward(grad_o, q, k, v, W, beta_t, workspace, tile), tile


def check_against_reference(got, q, k, v, W, beta: float, grad_o, reference=None) -> dict[str, float]:
    """Asserts got is within tolerance; reference: a precomputed reference_backward result."""
    (dq, dk, dv, dbeta), scales = reference or reference_backward(grad_o, q, k, v, W, beta)
    used = {}
    for name, out, ref, scale in zip(("dq", "dk", "dv"), got[:3], (dq, dk, dv), scales[:3], strict=True):
        used[name] = assert_grad_close(out, ref, scale, beta, name)
    used["dbeta"] = assert_beta_grad_close(got[3], dbeta, scales[3], beta)
    return used


@pytest.mark.parametrize("batch, heads", BATCH_HEADS)
@pytest.mark.parametrize("seq_len", SEQ_LENS)
@pytest.mark.parametrize("head_dim, num_planes, num_tables", SHAPES)
def test_gradients_match_reference(race, head_dim, num_planes, num_tables, seq_len, batch, heads):
    skip_unless_fits(race, head_dim, num_planes, num_tables)
    for beta in (1.0 / math.sqrt(head_dim), 1.0):
        q, k, v, W, grad_o = make_case(case_seed(head_dim, num_planes, num_tables, seq_len, batch, beta),
                                       batch, heads, seq_len, head_dim, num_tables, num_planes)
        _, got, _ = kernel_backward(race, q, k, v, W, beta, grad_o)
        check_against_reference(got, q, k, v, W, beta, grad_o)


@pytest.mark.parametrize("batch", [1, 4])
def test_authors_training_shape(race, ops, batch):
    # d = 128, P = 3 ("race_k"), L = 3, 6 heads, T = 2048, through the autograd wrapper.
    head_dim, num_planes, num_tables, heads, seq_len = 128, 3, 3, 6, 2048
    skip_unless_fits(race, head_dim, num_planes, num_tables)
    beta = 1.0 / math.sqrt(head_dim)
    q, k, v, W, grad_o = make_case(case_seed("training", batch), batch, heads, seq_len, head_dim,
                                   num_tables, num_planes)
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    beta_t = torch.tensor(beta, device="cuda", requires_grad=True)
    out = ops.race_causal_attention(*leaves, W, beta_t)
    out.backward(grad_o)
    got = (leaves[0].grad, leaves[1].grad, leaves[2].grad, beta_t.grad)
    used = check_against_reference(got, q, k, v, W, beta, grad_o)
    print(f"training shape, batch {batch}: fraction of the bound {used}")


@pytest.mark.parametrize("seq_len", [130, 1000])
@pytest.mark.parametrize("head_dim, num_planes, num_tables", [(64, 4, 4), (128, 3, 3), (64, 2, 3)])
def test_forced_tile_lengths(race, head_dim, num_planes, num_tables, seq_len):
    # Many tiles per stream (tile = C, 2C, 4C of the forward), so the saved
    # prefixes, the reverse scan and both walks cross tile edges; every tile
    # length must meet the reference tolerance.
    skip_unless_fits(race, head_dim, num_planes, num_tables)
    chunk = race.sub_chunk_tokens(head_dim, num_planes)
    beta = 1.0
    q, k, v, W, grad_o = make_case(case_seed("tiles", head_dim, num_planes, seq_len), 1, 2, seq_len,
                                   head_dim, num_tables, num_planes)
    for tile_tokens in (chunk, 2 * chunk, 4 * chunk):
        _, got, tile = kernel_backward(race, q, k, v, W, beta, grad_o, tile_tokens)
        assert tile == tile_tokens
        check_against_reference(got, q, k, v, W, beta, grad_o)


# Long sequences: many tiles per stream, so the saved prefixes (K2), the
# reverse scan (B2) and the fp32 states carried across tiles are all exercised
# far past the lengths of the grid above. The default tile length (128 to 256 tiles
# here) and the shortest valid tile, one forward sub-chunk (1024 to 4096
# tiles), are both checked against the full fp64 reference (blocked, every
# token compared) with the same tolerance as every other test.
LONG_CASES = [
    (64, 4, 4, 65536, 2),
    (128, 3, 3, 65536, 2),
    (64, 4, 4, 262144, 1),
]


@pytest.mark.parametrize("head_dim, num_planes, num_tables, seq_len, heads", LONG_CASES)
def test_long_sequences(race, head_dim, num_planes, num_tables, seq_len, heads):
    skip_unless_fits(race, head_dim, num_planes, num_tables)
    chunk = race.sub_chunk_tokens(head_dim, num_planes)
    for beta in (1.0 / math.sqrt(head_dim), 1.0):
        q, k, v, W, grad_o = make_case(case_seed("long", head_dim, num_planes, seq_len, beta), 1, heads,
                                       seq_len, head_dim, num_tables, num_planes)
        reference = reference_backward(grad_o, q, k, v, W, beta)
        for tile_tokens in (0, chunk):
            _, got, tile = kernel_backward(race, q, k, v, W, beta, grad_o, tile_tokens)
            used = check_against_reference(got, q, k, v, W, beta, grad_o, reference)
            print(f"T = {seq_len}, beta = {beta:.3f}, tile = {tile} ({-(-seq_len // tile)} tiles): "
                  f"fraction of the bound {used}")


def test_forward_train_output_is_the_forward_output(race):
    q, k, v, W, _ = make_case(3, 2, 2, 777, 64, 4, 4)
    beta = torch.tensor(0.125, device="cuda")
    for tensor_cores in (False, True):
        out, workspace, tile = race.forward_train(q, k, v, W, beta, tensor_cores=tensor_cores)
        assert torch.equal(out, race.forward(q, k, v, W, beta, tensor_cores=tensor_cores))
        debug = race.forward_debug(q, k, v, W, beta)  # v2a: the saved workspace's states
        assert tile == debug[5]
        prefix = workspace.view(-1, 2, 2, 4, 16 * 65).permute(1, 2, 0, 3, 4)
        assert torch.equal(prefix[..., 16 * 64:], debug[1])
        assert torch.equal(prefix[..., : 16 * 64].unflatten(-1, (16, 64)), debug[2])


def test_zero_and_sparse_grad_out(race):
    q, k, v, W, grad_o = make_case(5, 1, 2, 300, 128, 3, 3)
    beta = 1.0 / math.sqrt(128)
    _, got, _ = kernel_backward(race, q, k, v, W, beta, torch.zeros_like(grad_o))
    for grad in got:
        assert not grad.any()
    # One nonzero output row per stream (and one nonzero column in it).
    sparse = torch.zeros_like(grad_o)
    sparse[0, 0, 150] = grad_o[0, 0, 150]
    sparse[0, 1, 299, 7] = 1.0
    _, got, _ = kernel_backward(race, q, k, v, W, beta, sparse)
    check_against_reference(got, q, k, v, W, beta, sparse)
    # Nothing past a query's row receives gradient from it: keys and values
    # after token 150 of stream 0 see no gradient at all.
    assert not got[1][0, 0, 151:].any() and not got[2][0, 0, 151:].any()


@pytest.mark.parametrize("wanted", ["q", "k", "v", "beta", "kv", "qbeta"])
def test_subsets_of_requires_grad(race, ops, wanted):
    q, k, v, W, grad_o = make_case(7, 2, 1, 200, 64, 4, 4)
    beta = torch.tensor(0.5, device="cuda")

    def run(flags):
        leaves = [t.clone().requires_grad_(flag) for t, flag in zip((q, k, v, beta), flags, strict=True)]
        ops.race_causal_attention(leaves[0], leaves[1], leaves[2], W, leaves[3]).backward(grad_o)
        return [leaf.grad for leaf in leaves]

    full = run([True] * 4)
    flags = ["q" in wanted, "k" in wanted, "v" in wanted, "beta" in wanted]
    partial = run(flags)
    for flag, all_grad, grad in zip(flags, full, partial, strict=True):
        if flag:
            assert torch.equal(grad, all_grad)
        else:
            assert grad is None


def test_tensor_core_forward_uses_the_fp32_backward(race, ops):
    # With tensor_cores=True the output is v2b's, and the gradients are the
    # v2a backward's on the fp32 states: bitwise the tensor_cores=False ones.
    q, k, v, W, grad_o = make_case(11, 1, 3, 500, 128, 3, 3)
    beta = torch.tensor(0.3, device="cuda")
    grads = []
    for tensor_cores in (False, True):
        leaves = [t.clone().requires_grad_() for t in (q, k, v, beta)]
        out = ops.race_causal_attention(leaves[0], leaves[1], leaves[2], W, leaves[3],
                                        tensor_cores=tensor_cores)
        assert torch.equal(out, race.forward(q, k, v, W, beta, tensor_cores=tensor_cores))
        out.backward(grad_o)
        grads.append([leaf.grad for leaf in leaves])
    for a, b in zip(*grads, strict=True):
        assert torch.equal(a, b)


def test_backward_is_bitwise_deterministic(race):
    # Many tiles and streams, so any race or order dependence would show.
    q, k, v, W, grad_o = make_case(13, 2, 4, 5000, 64, 4, 4)
    beta = 0.7
    _, first, _ = kernel_backward(race, q, k, v, W, beta, grad_o)
    for _ in range(3):
        _, again, _ = kernel_backward(race, q, k, v, W, beta, grad_o)
        for a, b in zip(first, again, strict=True):
            assert torch.equal(a, b)


def test_float_beta_double_backward_and_checks(race, ops):
    q, k, v, W, grad_o = make_case(17, 1, 2, 64, 64, 2, 2)
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    out = ops.race_causal_attention(*leaves, W, 0.25)
    out.backward(grad_o)
    beta_t = torch.tensor(0.25, device="cuda")
    _, got, _ = kernel_backward(race, q, k, v, W, 0.25, grad_o)
    for leaf, grad in zip(leaves, got[:3], strict=True):
        assert torch.equal(leaf.grad, grad)
    # once_differentiable: a second derivative raises instead of being wrong.
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    out = ops.race_causal_attention(*leaves, W, beta_t)
    (grad_q,) = torch.autograd.grad(out, leaves[0], grad_o, create_graph=True)
    with pytest.raises(RuntimeError):
        grad_q.float().sum().backward()
    with pytest.raises(ValueError):
        ops.race_causal_attention(q, k, v, W.clone().requires_grad_(), beta_t)


def test_tolerance_sees_one_dropped_query(race):
    # The tolerance is tight enough that losing one query's contribution to
    # the suffix states fails: the kernel's dv against a reference whose dO
    # has one middle query zeroed (a change of about 1/500 of a dv row near
    # it, against bf16 rounding of 2^-8).
    q, k, v, W, grad_o = make_case(19, 1, 1, 1000, 64, 4, 4)
    beta = 0.125
    _, got, _ = kernel_backward(race, q, k, v, W, beta, grad_o)
    check_against_reference(got, q, k, v, W, beta, grad_o)
    dropped = grad_o.clone()
    dropped[..., 500, :] = 0
    (_, _, dv, _), scales = reference_backward(dropped, q, k, v, W, beta)
    with pytest.raises(AssertionError):
        assert_grad_close(got[2], dv, scales[2], beta, "dv")
