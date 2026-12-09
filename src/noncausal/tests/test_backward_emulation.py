"""CPU emulation of the backward kernels' index math and fp32 data flow.

Mirrors kernels/race_bwd.cu and the reduce-scatter in race_common.cuh, the
way test_kernel_emulation.py mirrors the forward:
  - corner_reduce_scatter, run lane by lane, delivers the sum of partial(r)
    for r = lane & (R - 1) on every lane and calls partial in order 0..R-1,
  - corner_allreduce_sum sums one copy of the R corner values,
  - the key side's serial h_t sum (hash_grads_to_scratch: bit-reversed
    slots, slot_tree_sum) gives bitwise the butterfly sum it replaced,
  - the first pass, with one lane per (table, plane) for the activations,
    gives bitwise the same u, sigmoids and phi as evaluating them per plane,
  - the per-token kernels' shared-memory layouts are aligned, disjoint and
    fit the smallest opt-in limit, and the backward workspace regions are
    aligned and disjoint,
  - the whole backward in fp32, through the real workspace layout, the
    weighted bucket build and the tree reduce, stays within 10% of the
    absolute tolerance the CUDA tests use (numerics.py).

The constants and formulas below mirror race_bwd.cu and must be kept in sync.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from numerics import (
    BETA_GRAD_TOL_FACTOR,
    GRAD_ATOL_FACTOR,
    assert_beta_grad_close,
    assert_grad_close,
    make_bf16_grad_output,
    make_bf16_inputs,
    reference_backward,
)
from test_kernel_emulation import (
    BUILD_TILE_TOKENS,
    SM89_MAX_DYNAMIC_SMEM_BYTES,
    WARPS,
    build_tile_partials,
    butterfly_sum,
    emulate_forward,
    sigmoid_pair_fp32,
    tree_reduce,
)

QUERY_TILE_TOKENS = 1024
HEAD_DIMS = [64, 128]
PLANE_COUNTS = [1, 2, 3, 4, 5]


def round_up4(n: int) -> int:
    return (n + 3) & ~3


# ---------------------------------------------------------------------------
# Warp-level building blocks
# ---------------------------------------------------------------------------


def reduce_scatter_lanes(partials: list[list[float]], num_planes: int, add=lambda a, b: a + b):
    """corner_reduce_scatter run on 32 lanes.

    Args:
        partials: partials[lane][r], this lane's partial for corner r.

    Returns:
        (result per lane, call order of lane 0).
    """
    corners = 1 << num_planes
    group = 1 << (num_planes // 2)
    groups = corners // group
    calls: list[int] = []

    def fold_pairs(values_per_lane, count, lane_bit):
        out = []
        for lane in range(32):
            upper = bool(lane & lane_bit)
            partner = values_per_lane[lane ^ lane_bit]
            mine = values_per_lane[lane]
            new = list(mine)
            for i in range(count):
                send_partner = partner[2 * i] if not upper else partner[2 * i + 1]
                # The partner's upper bit is the opposite of ours, so what it
                # sends is the half we keep.
                keep = mine[2 * i + 1] if upper else mine[2 * i]
                new[i] = add(keep, send_partner)
            out.append(new)
        return out

    group_sums = [[None] * groups for _ in range(32)]
    for g in range(groups):
        values = [[partials[lane][g * group + i] for i in range(group)] for lane in range(32)]
        calls.extend(g * group + i for i in range(group))
        width = 1
        while width < group:
            values = fold_pairs(values, group // (2 * width), width)
            width <<= 1
        for lane in range(32):
            group_sums[lane][g] = values[lane][0]
    width = 1
    while width < groups:
        group_sums = fold_pairs(group_sums, groups // (2 * width), width * group)
        width <<= 1
    result = [group_sums[lane][0] for lane in range(32)]
    offset = corners
    while offset < 32:
        result = [add(result[lane], result[lane ^ offset]) for lane in range(32)]
        offset <<= 1
    return result, calls


@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
def test_reduce_scatter_delivers_each_corner_sum(num_planes):
    corners = 1 << num_planes
    # Multisets of (lane, corner) make every mix-up visible.
    partials = [[frozenset({(lane, r)}) for r in range(corners)] for lane in range(32)]
    result, calls = reduce_scatter_lanes(partials, num_planes, add=lambda a, b: a | b)
    assert calls == list(range(corners))
    for lane in range(32):
        assert result[lane] == {(other, lane & (corners - 1)) for other in range(32)}


@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
def test_reduce_scatter_live_values(num_planes):
    # The register argument in the kernel comment: at most G + R / G live.
    corners = 1 << num_planes
    group = 1 << (num_planes // 2)
    assert group + corners // group <= 12
    shuffles = corners // group * (group - 1) + (corners // group - 1) + (5 - num_planes)
    assert shuffles == corners - 1 + 5 - num_planes


@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
def test_corner_allreduce_sums_one_copy(num_planes):
    corners = 1 << num_planes
    values = [float(1 << (lane & (corners - 1))) for lane in range(32)]
    offset = corners // 2
    while offset > 0:
        values = [values[lane] + values[lane ^ offset] for lane in range(32)]
        offset //= 2
    assert values == [float((1 << corners) - 1)] * 32


def corner_tree_slot(corner: int, num_planes: int) -> int:
    """corner_tree_slot in race_bwd.cu: the P bits of the corner reversed."""
    return int(format(corner, f"0{num_planes}b")[::-1], 2) if num_planes else 0


def slot_tree_sum(value, count: int, first: int = 0) -> np.float32:
    """slot_tree_sum in race_bwd.cu: halves first, each add rounded to fp32."""
    if count == 1:
        return value(first)
    return np.float32(slot_tree_sum(value, count // 2, first)
                      + slot_tree_sum(value, count // 2, first + count // 2))


def chain_rule_inputs(rng, num_planes: int):
    """Weighted corner gradients over a wide exponent range, so that sums in a
    different order round differently, and the sigmoid pair of one plane."""
    corners = 1 << num_planes
    weighted = (rng.standard_normal(corners) * 2.0 ** rng.integers(-12, 12, corners))
    z = np.float32(rng.standard_normal() * 4.0)
    e = np.float32(np.exp(-abs(z)))
    large = np.float32(np.float32(1.0) / np.float32(1.0 + e))
    small = np.float32(e * large)
    prob_plus, prob_minus = (large, small) if z >= 0 else (small, large)
    return weighted.astype(np.float32), prob_plus, prob_minus


def corner_coefficients(prob_plus, prob_minus, num_planes: int, plane: int) -> np.ndarray:
    """corner_coefficient for every corner, fp32."""
    corners = np.arange(1 << num_planes)
    plus = ((corners >> (num_planes - 1 - plane)) & 1).astype(bool)
    return np.where(plus, np.float32(2.0) * prob_minus,
                    np.float32(-2.0) * prob_plus).astype(np.float32)


@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
def test_hash_grad_tree_sum_matches_butterfly(num_planes):
    """h_t as the old kernel formed it, on 32 lanes: lane l holds the product
    weighted[r] * c_{r,t} for r = l & (R - 1), rounded to fp32 (the SASS of
    that version has FMUL, then FADD with the shuffled value, so no product
    was fused into the first add), then corner_allreduce_sum. The lane
    l * P + t sum of hash_grads_to_scratch (the weighted gradients stored at
    their bit-reversed slots, __fmul_rn products summed by slot_tree_sum)
    has to give the same bits for every plane."""
    rng = np.random.default_rng(num_planes)
    corners = 1 << num_planes
    lanes = np.arange(32)
    fused_differs = False
    for _ in range(2000):
        weighted, prob_plus, prob_minus = chain_rule_inputs(rng, num_planes)
        for plane in range(num_planes):
            coef = corner_coefficients(prob_plus, prob_minus, num_planes, plane)
            products = (weighted * coef).astype(np.float32)
            values = products[lanes & (corners - 1)]
            offset = corners // 2
            while offset > 0:
                values = (values + values[lanes ^ offset]).astype(np.float32)
                offset //= 2
            assert (values.view(np.uint32) == values[0].view(np.uint32)).all()
            slots = np.empty_like(weighted)
            for r in range(corners):
                slots[corner_tree_slot(r, num_planes)] = weighted[r]

            def slot_product(slot):
                r = corner_tree_slot(slot, num_planes)
                return np.float32(slots[slot] * coef[r])

            tree = slot_tree_sum(slot_product, corners)
            assert np.float32(tree).view(np.uint32) == values[0].view(np.uint32)
            if corners >= 4:
                # Sensitivity: an fma in the first butterfly level (exact
                # product plus the partner's rounded product, emulated in
                # fp64) would change the bits for some inputs, so matching
                # the unfused SASS is what makes the two equal.
                exact = weighted.astype(np.float64) * coef.astype(np.float64)
                partner = (lanes ^ (corners // 2)) & (corners - 1)
                first = (exact[lanes & (corners - 1)] + products[partner]).astype(np.float32)
                offset = corners // 4
                while offset > 0:
                    first = (first + first[lanes ^ offset]).astype(np.float32)
                    offset //= 2
                fused_differs |= first[0].view(np.uint32) != values[0].view(np.uint32)
    if corners >= 4:
        assert fused_differs


@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
def test_slot_tree_sum_pairing(num_planes):
    # Symbolic: the halving tree over bit-reversed slots joins exactly the
    # corners the butterfly joins, level by level.
    corners = 1 << num_planes

    def slot_tree(count, first):
        if count == 1:
            return corner_tree_slot(first, num_planes)
        return (slot_tree(count // 2, first), slot_tree(count // 2, first + count // 2))

    butterfly = list(range(corners))
    for offset in [corners >> k for k in range(1, num_planes + 1)]:
        butterfly = [(butterfly[i], butterfly[i ^ offset]) for i in range(corners)]

    def canon(node):
        if isinstance(node, int):
            return node
        return tuple(sorted((canon(node[0]), canon(node[1])), key=repr))

    assert canon(slot_tree(corners, 0)) == canon(butterfly[0])
    assert sorted(corner_tree_slot(r, num_planes) for r in range(corners)) == list(range(corners))


# ---------------------------------------------------------------------------
# Layouts
# ---------------------------------------------------------------------------


def token_scratch_fields(num_planes: int, with_corner_grads: bool) -> list[tuple[int, int]]:
    """(size, floats used) of each field of one table's TokenScratch block, in
    order: probs, hash, plane_grads, corner_grads."""
    corners = 1 << num_planes
    used = [corners, 3 * num_planes, num_planes] + ([corners] if with_corner_grads else [])
    return [(round_up4(n), n) for n in used]


def totals_smem_regions(head_dim, num_planes, num_tables, with_corner_grads):
    """(offset, length) in floats of each TotalsSmem region, then of each field
    of each warp's per-table scratch blocks (length = floats used), and the
    launcher's total in floats."""
    corners = 1 << num_planes
    buckets = (0, num_tables * corners * head_dim)
    mass = (buckets[1], num_tables * corners)
    planes = (mass[0] + round_up4(mass[1]), num_tables * num_planes * head_dim)
    scratch_begin = planes[0] + planes[1]
    fields = token_scratch_fields(num_planes, with_corner_grads)
    table_floats = sum(size for size, _ in fields)
    stride = num_tables * table_floats
    regions = [buckets, mass, planes]
    for warp in range(WARPS):
        for table in range(num_tables):
            offset = scratch_begin + warp * stride + table * table_floats
            for size, used in fields:
                regions.append((offset, used))
                offset += size
    # TotalsSmem::total_floats(num_tables, TokenScratch::stride(num_tables))
    launcher_floats = scratch_begin + WARPS * stride
    return regions, launcher_floats


@pytest.mark.parametrize("with_corner_grads", [True, False])
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
@pytest.mark.parametrize("num_tables", [1, 2, 3, 4])
def test_per_token_kernel_smem_layout(head_dim, num_planes, num_tables, with_corner_grads):
    regions, launcher_floats = totals_smem_regions(head_dim, num_planes, num_tables,
                                                   with_corner_grads)
    # Regions in address order, so this also keeps the per-table blocks and
    # the warps' scratch apart.
    for (offset, length), (next_offset, _) in zip(regions[:-1], regions[1:], strict=True):
        assert offset + length <= next_offset
    for offset, _ in regions:
        assert offset % 4 == 0
    fields = token_scratch_fields(num_planes, with_corner_grads)
    assert regions[-1][0] + fields[-1][0] == launcher_floats
    static_bytes = 4 * WARPS  # warp_beta_s
    total_bytes = 4 * launcher_floats + static_bytes
    assert total_bytes <= SM89_MAX_DYNAMIC_SMEM_BYTES


@pytest.mark.parametrize("seq_len", [1, 17, 2048, 2049, 10**6 + 3])
@pytest.mark.parametrize("head_dim, num_planes, num_tables", [(64, 1, 1), (128, 5, 4), (64, 3, 3)])
def test_backward_workspace_regions(seq_len, head_dim, num_planes, num_tables):
    batch_heads = 3
    tiles = -(-seq_len // BUILD_TILE_TOKENS)
    query_tiles = -(-seq_len // QUERY_TILE_TOKENS)
    grad_buckets = tiles * batch_heads * num_tables * (1 << num_planes) * (head_dim + 1)
    token_weights = 2 * batch_heads * seq_len
    beta_partials = 2 * batch_heads * query_tiles
    # race_backward's carve: grad buckets, token weights, query-side then
    # key-side beta partials; backward_workspace_floats is the sum.
    weights_offset = round_up4(grad_buckets)
    partials_offset = weights_offset + round_up4(token_weights)
    key_partials_offset = partials_offset + batch_heads * query_tiles
    total = partials_offset + beta_partials
    assert weights_offset % 4 == 0 and partials_offset % 4 == 0
    assert weights_offset >= grad_buckets and partials_offset >= weights_offset + token_weights
    assert key_partials_offset + batch_heads * query_tiles == total


# ---------------------------------------------------------------------------
# fp32 data flow
# ---------------------------------------------------------------------------


def soft_hash_fp32(x: torch.Tensor, W: torch.Tensor, beta: float):
    """hash_to_scratch in fp32. x [BH, N, D] -> phi [BH, N, L, R], u, p+, p- [BH, N, L, P].

    Lane partial sums, the warp butterfly and the running product over planes
    follow the kernel. The kernel's 1 / (1 + e) is one Newton step from the
    hardware approximation, within 1 ulp of the division used here.
    """
    head_dim = x.shape[-1]
    num_planes = W.shape[1]
    vec = head_dim // 32
    products = x[:, :, None, None, :] * W
    lane_parts = products.reshape(*products.shape[:-1], 32, vec)
    partial = lane_parts[..., 0]
    for j in range(1, vec):
        partial = partial + lane_parts[..., j]
    u = torch.tanh(butterfly_sum(partial))
    prob_plus, prob_minus = sigmoid_pair_fp32(2.0 * beta * u)
    corners = torch.arange(1 << num_planes)
    phi = torch.ones(*u.shape[:-1], 1 << num_planes)
    for t in range(num_planes):
        plus = ((corners >> (num_planes - 1 - t)) & 1).bool()
        phi = phi * torch.where(plus, prob_plus[..., t : t + 1], prob_minus[..., t : t + 1])
    return phi, u, prob_plus, prob_minus


def hash_grad_fp32(weighted, u, prob_plus, prob_minus, W, beta: float):
    """hash_grads_to_scratch and projection_grads_to_row in fp32.

    Args:
        weighted: [BH, N, L, R], phi * dphi. u, prob_plus, prob_minus: [BH, N, L, P].

    Returns:
        dx [BH, N, D] and the beta terms u_t h_t as [BH, N, L * P] in the
        kernel's accumulation order (table-major, plane-minor).
    """
    num_tables, num_planes, _ = W.shape
    corners = torch.arange(1 << num_planes)
    plus = ((corners[:, None] >> (num_planes - 1 - torch.arange(num_planes))) & 1).bool()  # [R, P]
    coef = torch.where(plus, 2.0 * prob_minus[..., None, :], -2.0 * prob_plus[..., None, :])
    h = (weighted[..., None] * coef).sum(-2)  # [BH, N, L, P]
    grad_z = beta * h * (1.0 - u * u)
    dx = torch.zeros(*weighted.shape[:2], W.shape[-1])
    for table in range(num_tables):
        for t in range(num_planes):
            dx = dx + grad_z[..., table, t, None] * W[table, t]
    return dx, (u * h).flatten(-2)


def hash_lanes_fp32(x: torch.Tensor, W: torch.Tensor, beta: float, tables_per_call: int):
    """hash_to_scratch on one token, lane by lane. x [D] -> phi [L, R], hash [L, 3, P].

    Each call of hash_planes_to_scratch covers `tables_per_call` tables: lane
    table * P + t keeps the butterfly sum of plane t, then every lane runs one
    tanh and one sigmoid pair, lanes below tables * P write the hash scratch,
    and after the __syncwarp every lane builds phi from the scratch in plane
    order. Unwritten scratch stays NaN so that a stray read shows up.
    """
    num_tables, num_planes, head_dim = W.shape
    corners = 1 << num_planes
    vec = head_dim // 32
    hash_s = torch.full((num_tables, 3, num_planes), float("nan"))
    probs_s = torch.full((num_tables, corners), float("nan"))
    for first in range(0, num_tables, tables_per_call):
        tables = min(tables_per_call, num_tables - first)
        plane_sum = torch.zeros(32)
        for table in range(tables):
            for t in range(num_planes):
                lane_parts = (x * W[first + table, t]).reshape(32, vec)
                partial = lane_parts[:, 0]
                for j in range(1, vec):
                    partial = partial + lane_parts[:, j]
                lane = table * num_planes + t
                plane_sum[lane] = butterfly_sum(partial)
        projection = torch.tanh(plane_sum)
        prob_plus, prob_minus = sigmoid_pair_fp32(2.0 * beta * projection)
        for lane in range(tables * num_planes):
            table, t = divmod(lane, num_planes)
            hash_s[first + table, :, t] = torch.stack(
                [projection[lane], prob_plus[lane], prob_minus[lane]]
            )
        for table in range(first, first + tables):
            for lane in range(32):
                corner = lane & (corners - 1)
                phi = torch.tensor(1.0)
                for t in range(num_planes):
                    plus = (corner >> (num_planes - 1 - t)) & 1
                    phi = phi * hash_s[table, 1 if plus else 2, t]
                if lane < corners:
                    probs_s[table, lane] = phi
    return probs_s, hash_s


@pytest.mark.parametrize("num_tables", [1, 2, 3, 4])
@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
def test_plane_lanes_are_distinct(num_planes, num_tables):
    lanes = {table * num_planes + t for table in range(num_tables) for t in range(num_planes)}
    assert len(lanes) == num_tables * num_planes
    assert max(lanes) < 32
    for lane in lanes:
        table, t = divmod(lane, num_planes)
        assert table < num_tables and t < num_planes


@pytest.mark.parametrize("all_tables", [True, False])
@pytest.mark.parametrize("num_tables", [1, 2, 3, 4])
@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_lane_parallel_hash_matches_per_plane(head_dim, num_planes, num_tables, all_tables):
    generator = torch.Generator().manual_seed(head_dim * 100 + num_planes * 10 + num_tables)
    W = torch.randn(num_tables, num_planes, head_dim, generator=generator) / head_dim**0.5
    # Rows from small to saturating projections.
    x = torch.randn(4, head_dim, generator=generator) * torch.tensor([0.1, 1.0, 3.0, 30.0])[:, None]
    for beta in (0.125, 1.0, 4.0):
        phi, u, prob_plus, prob_minus = soft_hash_fp32(x[None], W, beta)
        for token in range(x.shape[0]):
            probs_s, hash_s = hash_lanes_fp32(x[token], W, beta, num_tables if all_tables else 1)
            assert torch.equal(hash_s[:, 0], u[0, token])
            assert torch.equal(hash_s[:, 1], prob_plus[0, token])
            assert torch.equal(hash_s[:, 2], prob_minus[0, token])
            assert torch.equal(probs_s, phi[0, token])


def reduce_beta_partials(beta_terms: torch.Tensor) -> torch.Tensor:
    """One running sum per warp over its tokens' terms, warp-order sums per CTA.

    Args:
        beta_terms: [BH, N, T], each token's terms in accumulation order.

    Returns:
        [BH * tiles] CTA partials in the [bh][tile] layout.
    """
    batch_heads, seq_len, num_terms = beta_terms.shape
    tiles = -(-seq_len // QUERY_TILE_TOKENS)
    # Token tile * 1024 + step * WARPS + warp is handled by `warp` at `step`;
    # padding tokens add exact zeros.
    padded = torch.nn.functional.pad(beta_terms, (0, 0, 0, tiles * QUERY_TILE_TOKENS - seq_len))
    padded = padded.reshape(batch_heads, tiles, QUERY_TILE_TOKENS // WARPS, WARPS, num_terms)
    warp_sums = torch.zeros(batch_heads, tiles, WARPS)
    for step in range(QUERY_TILE_TOKENS // WARPS):
        for term in range(num_terms):
            warp_sums = warp_sums + padded[:, :, step, :, term]
    cta = warp_sums[..., 0]
    for warp in range(1, WARPS):
        cta = cta + warp_sums[..., warp]
    return cta.flatten()


def one_cta_reduce(partials: torch.Tensor) -> torch.Tensor:
    threads = 256
    sums = torch.zeros(threads)
    for i in range(partials.numel()):
        sums[i % threads] = sums[i % threads] + partials[i]
    width = threads // 2
    while width > 0:
        sums[:width] = sums[:width] + sums[width : 2 * width]
        width //= 2
    return sums[0]


def emulate_backward(grad_o, q, k, v, W, beta: float, build_tile: int,
                     dropped_token: int | None = None):
    """fp32 backward through the kernels' decomposition and workspace layout.

    dropped_token leaves that query token out of the dA/dB build, the kind of
    masking bug the tolerances must be able to see.

    Returns dq, dk, dv as fp32 [B, H, N, D] (before the bf16 rounding) and d beta.
    """
    batch, heads, seq_len, head_dim = q.shape
    num_tables, num_planes, _ = W.shape
    corners = 1 << num_planes
    batch_heads = batch * heads
    _, _, mass, buckets = emulate_forward(q, k, v, W, beta, build_tile)
    mass = mass.reshape(batch_heads, num_tables, corners)
    buckets = buckets.reshape(batch_heads, num_tables, corners, head_dim)

    def rows(t):
        return t.float().reshape(batch_heads, seq_len, head_dim)

    # Query side.
    grad = rows(grad_o)
    phi_q, u_q, plus_q, minus_q = soft_hash_fp32(rows(q), W, beta)
    y = torch.einsum("blrd,bnd->bnlr", buckets, grad)
    den_lanes = (phi_q * mass[:, None]).sum(2)  # per corner, summed over tables
    num_lanes = (phi_q * y).sum(2)
    den = den_lanes.sum(-1)
    grad_num = num_lanes.sum(-1)
    inv_den = torch.where(den == 0, torch.zeros_like(den), 1.0 / den)
    grad_den = -(grad_num * inv_den) * inv_den
    grad_phi_q = y * inv_den[..., None, None] + mass[:, None] * grad_den[..., None, None]
    dq, beta_terms_q = hash_grad_fp32(phi_q * grad_phi_q, u_q, plus_q, minus_q, W, beta)

    # Weighted bucket build (value rows g / Den, masses phi * dDen) and the tree.
    num_tiles = -(-seq_len // build_tile)
    padded = num_tiles * build_tile
    pad = padded - seq_len
    phi_pad = torch.nn.functional.pad(phi_q, (0, 0, 0, 0, 0, pad))
    phi_pad = phi_pad.reshape(batch_heads, num_tiles, build_tile, num_tables, corners)
    scaled = torch.nn.functional.pad(grad * inv_den[..., None], (0, 0, 0, pad))
    scaled = scaled.reshape(batch_heads, num_tiles, build_tile, head_dim)
    weight = torch.nn.functional.pad(grad_den, (0, pad)).reshape(batch_heads, num_tiles, build_tile)
    if dropped_token is not None:
        tile, slot = divmod(dropped_token, build_tile)
        phi_pad[:, tile, slot] = 0.0
    _, partial_b = build_tile_partials(phi_pad, scaled)
    partial_a, _ = build_tile_partials(phi_pad * weight[..., None, None], scaled[..., :1])
    slice_floats = corners * (head_dim + 1)
    workspace = torch.empty(num_tiles, batch_heads, num_tables, slice_floats)
    workspace[..., : corners * head_dim] = partial_b.permute(1, 0, 2, 3, 4).reshape(
        num_tiles, batch_heads, num_tables, -1
    )
    workspace[..., corners * head_dim :] = partial_a.permute(1, 0, 2, 3)
    tiles = list(workspace.unbind(0))
    tree_reduce(tiles, num_tiles, lambda a, b: b if a is None else (a if b is None else a + b))
    grad_buckets = tiles[0][..., : corners * head_dim].reshape(batch_heads, num_tables, corners, head_dim)
    grad_mass = tiles[0][..., corners * head_dim :]

    # Key side.
    values = rows(v)
    phi_k, u_k, plus_k, minus_k = soft_hash_fp32(rows(k), W, beta)
    dv = torch.einsum("bnlr,blrd->bnd", phi_k, grad_buckets)
    grad_phi_k = torch.einsum("blrd,bnd->bnlr", grad_buckets, values) + grad_mass[:, None]
    dk, beta_terms_k = hash_grad_fp32(phi_k * grad_phi_k, u_k, plus_k, minus_k, W, beta)

    partials = torch.cat([reduce_beta_partials(beta_terms_q), reduce_beta_partials(beta_terms_k)])
    grad_beta = one_cta_reduce(partials)
    shape = (batch, heads, seq_len, head_dim)
    return dq.reshape(shape), dk.reshape(shape), dv.reshape(shape), grad_beta


# (head_dim, num_planes, num_tables, seq_len, build_tile, beta, seed)
EMULATION_CASES = [
    (64, 1, 1, 127, 16, 1.0, 21),
    (64, 2, 2, 129, 16, 4.0, 21),
    (128, 4, 4, 1000, 16, 1.0, 21),
    (128, 5, 4, 1000, 8, 4.0, 21),
    (64, 5, 3, 2049, 2048, 1.0 / 8.0, 21),
    (128, 5, 4, 300, 16, 1.0, 21),
    (128, 4, 4, 2049, 2048, 4.0, 22),
    (128, 4, 4, 2049, 2048, 1.0 / 128**0.5, 23),
    # Tiny N: every row of a head can be saturated, and a query's buckets can
    # all have means close to O, the two cancellations the scales account for.
    (64, 1, 1, 2, 16, 4.0, 21),
    (64, 1, 1, 2, 16, 4.0, 22),
    (64, 1, 4, 2, 16, 4.0, 21),
    (64, 1, 4, 3, 16, 1.0, 22),
    (64, 3, 2, 2, 16, 1.0, 23),
    (128, 5, 4, 2, 16, 4.0, 21),
    (128, 5, 1, 16, 16, 4.0, 22),
    (128, 4, 4, 17, 16, 1.0, 21),
    (64, 2, 2, 17, 16, 1.0 / 8.0, 23),
]


@pytest.mark.parametrize(
    "head_dim, num_planes, num_tables, seq_len, build_tile, beta, seed", EMULATION_CASES
)
def test_emulated_backward_matches_reference(head_dim, num_planes, num_tables, seq_len, build_tile,
                                             beta, seed):
    q, k, v, W = make_bf16_inputs(seed, 1, 2, seq_len, head_dim, num_tables, num_planes)
    grad_o = make_bf16_grad_output(seed + 100, q)
    ref, scales = reference_backward(grad_o, q, k, v, W, beta)
    got = emulate_backward(grad_o, q, k, v, W, beta, build_tile)
    for name, out32, expected, scale in zip(("dq", "dk", "dv"), got[:3], ref[:3], scales[:3], strict=True):
        # The fp32 part of the error must use at most 10% of the atol budget.
        atol = GRAD_ATOL_FACTOR * max(1.0, beta) * scale
        worst = ((out32.double() - expected).abs() / atol).max().item()
        assert worst <= 0.1, f"{name}: fp32 error uses {worst:.3f} of atol"
        assert_grad_close(out32.to(torch.bfloat16), expected, scale, beta, name)
    beta_bound = BETA_GRAD_TOL_FACTOR * max(1.0, beta) * scales[3]
    beta_share = abs(got[3].item() - ref[3].item()) / beta_bound
    assert beta_share <= 0.1, f"d beta fp32 error uses {beta_share:.3f} of its tolerance"
    assert_beta_grad_close(got[3], ref[3], scales[3], beta)


def test_tolerance_sees_one_dropped_token():
    # A single query token missing from dA/dB (for example a tail-masking
    # bug) must fail the dk or dv check, not hide inside the tolerance.
    q, k, v, W = make_bf16_inputs(5, 1, 2, 2049, 64, 2, 3)
    grad_o = make_bf16_grad_output(6, q)
    beta = 1.0
    ref, scales = reference_backward(grad_o, q, k, v, W, beta)
    got = emulate_backward(grad_o, q, k, v, W, beta, 2048, dropped_token=2048)
    failures = 0
    for name, out32, expected, scale in zip(("dk", "dv"), got[1:3], ref[1:3], scales[1:3], strict=True):
        try:
            assert_grad_close(out32.to(torch.bfloat16), expected, scale, beta, name)
        except AssertionError:
            failures += 1
    assert failures >= 1
