"""CPU emulation of the CUDA kernels' index math and fp32 data flow.

The GPU is not available in every environment, so this file checks the parts
of kernels/race_fwd.cu that can be checked without one:
  - the thread ownership of B in the bucket build covers every (r, c) once,
  - the stage slots cover every token of a tile once,
  - the fan-in-8 reduce schedule adds every tile exactly once, for any count,
  - the query kernel's shared-memory regions are aligned, disjoint and fit
    the smallest opt-in limit of the supported GPUs, its warps' token pairs
    cover every token once, and its phi vector reads are aligned,
  - the hash's lane placement (one lane per (token, table, plane) evaluates
    tanh and the sigmoid pair, then the pairs are shuffled to the corner
    lanes) gives bitwise the same phi as evaluating every plane in place,
  - the full pipeline in fp32 through the real workspace layout matches the
    fp64 reference well inside the tolerance the CUDA tests use,
  - the same for the tensor-core path (race_fwd_tc.cu): its data flow with
    bf16 phi, hi + lo planes and buckets, and fp32 accumulation stays within
    the derived tensor-core bound, and its fp32 part within the fp32 atol.

The constants and formulas below mirror race_fwd.cu, race_fwd_tc.cu,
race_internal.cuh and race_fwd.h and must be kept in sync with them.
"""
from __future__ import annotations

import pytest
import torch

from numerics import (
    BF16_UNIT_ROUNDOFF,
    assert_buckets_close,
    assert_buckets_close_tc,
    assert_output_close,
    assert_output_close_tc,
    make_bf16_inputs,
    output_atol,
    tc_statistics,
)
from reference import bucket_sums, race_forward_reference

THREADS = 256
WARPS = THREADS // 32
STAGE_TOKENS = 16
STAGE_TOKENS_PER_WARP = STAGE_TOKENS // WARPS
MAX_TABLES = 4
BUILD_TILE_TOKENS = 2048
REDUCE_FAN_IN = 8
SM89_MAX_DYNAMIC_SMEM_BYTES = 99 * 1024  # smallest opt-in limit among sm_80/89/90
# Query pass launch shapes race_query accepts: power-of-two tiles in
# [32, 1024], 256 or 512 threads.
QUERY_TILES = [32, 64, 128, 256, 512, 1024]
QUERY_WARPS = [8, 16]
QUERY_PAIR_TOKENS = 2  # kQueryPairTokens: tokens a query_kernel warp handles per step

HEAD_DIMS = [64, 128]
PLANE_COUNTS = [1, 2, 3, 4, 5]


def build_ownership(head_dim: int, num_planes: int) -> list[tuple[int, int]]:
    """(corner, column) pairs written by each thread, mirroring BuildOwnership."""
    corners = 1 << num_planes
    row_groups = THREADS // head_dim
    active_row_groups = min(corners, row_groups)
    rows_per_thread = corners // active_row_groups
    owned = []
    for tid in range(THREADS):
        column, row_group = tid % head_dim, tid // head_dim
        if row_group < active_row_groups:
            first_row = row_group * rows_per_thread
            owned += [(first_row + i, column) for i in range(rows_per_thread)]
    return owned


@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
def test_build_ownership_covers_each_bucket_entry_once(head_dim, num_planes):
    owned = build_ownership(head_dim, num_planes)
    expected = {(r, c) for r in range(1 << num_planes) for c in range(head_dim)}
    assert len(owned) == len(expected)
    assert set(owned) == expected


@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
def test_build_vector_reads_are_aligned(head_dim, num_planes):
    # probs_s[slot][first_row] is read with float4 when rows_per_thread % 4 == 0
    # and float2 when it is 2, so first_row must be a multiple of the width and
    # the row stride (R floats) must preserve it.
    corners = 1 << num_planes
    rows_per_thread = corners // min(corners, THREADS // head_dim)
    width = 4 if rows_per_thread % 4 == 0 else (2 if rows_per_thread == 2 else 1)
    assert corners % width == 0
    for row_group in range(min(corners, THREADS // head_dim)):
        assert (row_group * rows_per_thread) % width == 0


@pytest.mark.parametrize("seq_len", [1, 15, 16, 17, 2047, 2048, 2049, 5000])
def test_stage_slots_cover_each_token_once(seq_len):
    tiles = (seq_len + BUILD_TILE_TOKENS - 1) // BUILD_TILE_TOKENS
    seen = []
    for tile in range(tiles):
        tile_begin = tile * BUILD_TILE_TOKENS
        tile_end = min(seq_len, tile_begin + BUILD_TILE_TOKENS)
        num_stages = (tile_end - tile_begin + STAGE_TOKENS - 1) // STAGE_TOKENS
        for stage in range(num_stages):
            stage_begin = tile_begin + stage * STAGE_TOKENS
            for warp in range(WARPS):
                for i in range(STAGE_TOKENS // WARPS):
                    token = stage_begin + warp + i * WARPS
                    if token < tile_end:
                        seen.append(token)
    assert sorted(seen) == list(range(seq_len))


def tree_reduce(workspace: list, num_tiles: int, add) -> None:
    """In-place fan-in-8 pairwise tree, mirroring race_bucket_reduce."""
    stride = 1
    while stride < num_tiles:
        span = stride * REDUCE_FAN_IN
        num_groups = (num_tiles + span - 1) // span
        for group in range(num_groups):
            first_tile = group * span
            terms = [
                workspace[t] if (t := first_tile + i * stride) < num_tiles else None
                for i in range(REDUCE_FAN_IN)
            ]
            width = 1
            while width < REDUCE_FAN_IN:
                for i in range(0, REDUCE_FAN_IN, 2 * width):
                    terms[i] = add(terms[i], terms[i + width])
                width *= 2
            workspace[first_tile] = terms[0]
        stride *= REDUCE_FAN_IN


def test_tree_reduce_adds_every_tile_exactly_once():
    def add_multisets(a, b):
        if a is None or b is None:
            return a if b is None else b
        return a + b

    for num_tiles in list(range(1, 130)) + [511, 512, 513, 4096, 4883]:
        workspace = [[t] for t in range(num_tiles)]
        tree_reduce(workspace, num_tiles, add_multisets)
        assert sorted(workspace[0]) == list(range(num_tiles)), num_tiles


def query_smem_regions(
    head_dim: int, num_planes: int, num_tables: int, warps: int = WARPS
) -> list[tuple[int, int]]:
    """(offset, length) in floats of each region, mirroring QuerySmem."""
    corners = 1 << num_planes

    def round_up4(n: int) -> int:
        return (n + 3) & ~3

    buckets = (0, num_tables * corners * head_dim)
    mass = (buckets[1], num_tables * corners)
    planes = (mass[0] + round_up4(mass[1]), num_tables * num_planes * head_dim)
    probs = (planes[0] + planes[1], warps * QUERY_PAIR_TOKENS * round_up4(num_tables * corners))
    return [buckets, mass, planes, probs]


@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
@pytest.mark.parametrize("num_tables", [1, 2, 3, 4])
@pytest.mark.parametrize("warps", QUERY_WARPS)
def test_query_smem_layout(head_dim, num_planes, num_tables, warps):
    regions = query_smem_regions(head_dim, num_planes, num_tables, warps)
    for (offset, length), (next_offset, _) in zip(regions[:-1], regions[1:], strict=True):
        assert offset + length <= next_offset
    for offset, _ in regions:
        assert offset % 4 == 0, "float4 accesses need 16-byte aligned regions"
    total_bytes = 4 * (regions[-1][0] + regions[-1][1])
    assert total_bytes <= SM89_MAX_DYNAMIC_SMEM_BYTES


def query_token_owners(seq_len: int, tile_tokens: int, warps: int) -> list[list[tuple]]:
    """(CTA, warp, step, slot, pair size) that handles each token, mirroring query_kernel's loops."""
    owners: list[list[tuple]] = [[] for _ in range(seq_len)]
    for cta in range(-(-seq_len // tile_tokens)):
        tile_begin = cta * tile_tokens
        tile_end = min(seq_len, tile_begin + tile_tokens)
        for warp in range(warps):
            starts = range(tile_begin + warp, tile_end, QUERY_PAIR_TOKENS * warps)
            for step, token in enumerate(starts):
                second = token + warps
                if second < tile_end:
                    owners[token].append((cta, warp, step, 0, 2))
                    owners[second].append((cta, warp, step, 1, 2))
                else:
                    owners[token].append((cta, warp, step, 0, 1))
    return owners


@pytest.mark.parametrize("tile_tokens", QUERY_TILES)
@pytest.mark.parametrize("warps", QUERY_WARPS)
@pytest.mark.parametrize("seq_len", [1, 7, 31, 33, 1000, 1023, 1025, 2049, 3 * 1024 + 517])
def test_query_tokens_covered_once(tile_tokens, warps, seq_len):
    # Any tile and block size gives the same output only if every token is
    # handled by exactly one warp, and never by a CTA outside its tile.
    owners = query_token_owners(seq_len, tile_tokens, warps)
    assert all(len(o) == 1 for o in owners)
    for token, ((cta, _, _, _, _),) in enumerate(owners):
        assert cta == token // tile_tokens


@pytest.mark.parametrize("tile_tokens", QUERY_TILES)
@pytest.mark.parametrize("warps", QUERY_WARPS)
def test_query_pair_tails(tile_tokens, warps):
    # A warp pairs (token, token + warps). Only the last step of a warp in the
    # last tile can be a single token, and that happens exactly when the
    # pair's second token is past the tile end.
    for seq_len in sorted({1, warps - 1, warps, warps + 1, 2 * warps - 1, 2 * warps + 1,
                           tile_tokens - 1, tile_tokens, tile_tokens + 1,
                           tile_tokens + warps + 1, 3 * tile_tokens + 2 * warps - 1} - {0}):
        owners = query_token_owners(seq_len, tile_tokens, warps)
        assert all(len(o) == 1 for o in owners), seq_len
        last_tile = (seq_len - 1) // tile_tokens
        for token, ((cta, warp, step, slot, size),) in enumerate(owners):
            tile_begin = cta * tile_tokens
            tile_end = min(seq_len, tile_begin + tile_tokens)
            assert token == tile_begin + warp + step * QUERY_PAIR_TOKENS * warps + slot * warps
            if size == 1:
                assert cta == last_tile and token + warps >= tile_end, (seq_len, token)
            else:
                partner = token + warps if slot == 0 else token - warps
                assert owners[partner][0][:3] == (cta, warp, step)


@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
@pytest.mark.parametrize("num_tables", [1, 2, 3, 4])
def test_query_phi_vector_reads_are_aligned(num_planes, num_tables):
    # The numerator reads phi of min(4, R) corners at once: float4, or float2
    # at P = 1. Each slot starts at a multiple of 4 floats past an aligned
    # region, so every read start must be a multiple of the read width.
    corners = 1 << num_planes
    group = min(4, corners)
    stride = (num_tables * corners + 3) & ~3
    for slot in range(QUERY_PAIR_TOKENS):
        for table in range(num_tables):
            for first in range(0, corners, group):
                assert (slot * stride + table * corners + first) % group == 0
                assert first + group <= corners


def butterfly_sum(x: torch.Tensor) -> torch.Tensor:
    """warp_allreduce_sum over the last axis (32 lanes), same pairing order; returns lane 0."""
    lanes = torch.arange(32)
    for offset in (16, 8, 4, 2, 1):
        x = x + x[..., lanes ^ offset]
    return x[..., 0]


def sigmoid_pair_fp32(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    e = torch.exp(-z.abs())
    large = 1.0 / (1.0 + e)
    small = e * large
    return torch.where(z >= 0, large, small), torch.where(z >= 0, small, large)


def plane_projections_fp32(x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """plane_projection for every plane. x [..., D] -> [..., L, P], before the tanh.

    Each lane sums its D/32 products serially, then the warp butterfly adds
    the 32 lane partials; every lane receives the same bits.
    """
    head_dim = x.shape[-1]
    vec = head_dim // 32
    products = x[..., None, None, :] * W  # [..., L, P, D]
    lane_parts = products.reshape(*products.shape[:-1], 32, vec)
    partial = lane_parts[..., 0]
    for j in range(1, vec):
        partial = partial + lane_parts[..., j]
    return butterfly_sum(partial)


def sigmoid_pairs_fp32(projection: torch.Tensor, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    return sigmoid_pair_fp32(2.0 * beta * torch.tanh(projection))


def bernoulli_products_fp32(prob_plus: torch.Tensor, prob_minus: torch.Tensor) -> torch.Tensor:
    """[..., P] sigmoid pairs -> [..., R] corner probabilities, planes multiplied in order."""
    num_planes = prob_plus.shape[-1]
    corners = torch.arange(1 << num_planes)
    phi = torch.ones(*prob_plus.shape[:-1], 1 << num_planes)
    for t in range(num_planes):
        plus = ((corners >> (num_planes - 1 - t)) & 1).bool()
        phi = phi * torch.where(plus, prob_plus[..., t : t + 1], prob_minus[..., t : t + 1])
    return phi


def corner_probs_fp32(x: torch.Tensor, W: torch.Tensor, beta: float) -> torch.Tensor:
    """fp32 corner probabilities in the kernels' order. x [BH, N, D] -> [BH, N, L, R]."""
    prob_plus, prob_minus = sigmoid_pairs_fp32(plane_projections_fp32(x, W), beta)
    return bernoulli_products_fp32(prob_plus, prob_minus)


def by_value(fn, x: torch.Tensor):
    """fn(x) for an elementwise fn, evaluated once per distinct value of x.

    CPU torch runs the vectorized body and the scalar tail of an elementwise op
    with different code (SLEEF and libm on some builds), which can differ in the
    last bit, so the result for a value could depend on where it sits in the
    tensor. The bit-level comparisons below must not depend on that.
    """
    values, inverse = torch.unique(x, return_inverse=True)
    return tuple(out[inverse] for out in fn(values))


def hash_lane(token: int, table: int, plane: int, num_tables: int, num_planes: int) -> int:
    """Lane that evaluates tanh and the sigmoid pair of (token, table, plane).

    query_kernel hashes one token and all L tables per warp (table * P + t);
    stage_tokens hashes the warp's STAGE_TOKENS_PER_WARP tokens for one table
    (i * P + t).
    """
    return (token * num_tables + table) * num_planes + plane


def warp_hash_fp32(rows: torch.Tensor, W: torch.Tensor, beta: float) -> torch.Tensor:
    """Lane-level fp32 emulation of hashing the tokens a warp handles together.

    rows [M, T, D]: M independent warps, each hashing T token rows. W [L, P, D].
    Returns phi [M, T, L, 32] as each lane computes it; lanes r >= R are
    discarded by the kernels.
    """
    num_warps, num_tokens, _ = rows.shape
    num_tables, num_planes, _ = W.shape
    lanes = torch.arange(32)
    u = plane_projections_fp32(rows, W)  # [M, T, L, P], identical in every lane

    projection = torch.zeros(num_warps, 32)
    for i in range(num_tokens):
        for table in range(num_tables):
            for t in range(num_planes):
                lane = hash_lane(i, table, t, num_tables, num_planes)
                projection = torch.where(lanes == lane, u[:, i, table, t, None], projection)
    prob_plus, prob_minus = by_value(lambda p: sigmoid_pairs_fp32(p, beta), projection)

    corner = lanes & ((1 << num_planes) - 1)
    phi = torch.empty(num_warps, num_tokens, num_tables, 32)
    for i in range(num_tokens):
        for table in range(num_tables):
            first_lane = hash_lane(i, table, 0, num_tables, num_planes)
            product = torch.ones(num_warps, 32)
            for t in range(num_planes):
                plus = ((corner >> (num_planes - 1 - t)) & 1).bool()
                source = first_lane + t  # __shfl_sync source lane
                product = product * torch.where(
                    plus, prob_plus[:, source, None], prob_minus[:, source, None]
                )
            phi[:, i, table] = product
    return phi


def per_plane_hash_fp32(rows: torch.Tensor, W: torch.Tensor, beta: float) -> torch.Tensor:
    """corner_probs_fp32 with the activation evaluated by value. [M, T, D] -> [M, T, L, R]."""
    prob_plus, prob_minus = by_value(
        lambda p: sigmoid_pairs_fp32(p, beta), plane_projections_fp32(rows, W)
    )
    return bernoulli_products_fp32(prob_plus, prob_minus)


@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
@pytest.mark.parametrize("num_tables", [1, 2, 3, 4])
def test_query_hash_lanes_are_distinct_warp_lanes(num_planes, num_tables):
    lanes = [
        hash_lane(0, table, t, num_tables, num_planes)
        for table in range(num_tables)
        for t in range(num_planes)
    ]
    planes = range(num_planes)
    assert lanes == [table * num_planes + t for table in range(num_tables) for t in planes]
    assert len(set(lanes)) == len(lanes)
    assert max(lanes) < 32
    assert max(PLANE_COUNTS) * MAX_TABLES <= 32


@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
def test_stage_hash_lanes_are_distinct_warp_lanes(num_planes):
    lanes = [
        hash_lane(i, 0, t, 1, num_planes)
        for i in range(STAGE_TOKENS_PER_WARP)
        for t in range(num_planes)
    ]
    planes = range(num_planes)
    assert lanes == [i * num_planes + t for i in range(STAGE_TOKENS_PER_WARP) for t in planes]
    assert len(set(lanes)) == len(lanes)
    assert max(lanes) < 32
    assert max(PLANE_COUNTS) * STAGE_TOKENS_PER_WARP <= 32


@pytest.mark.parametrize("beta", [1.0 / 8.0, 1.0, 4.0])
@pytest.mark.parametrize("num_tables", [1, 2, 3, 4])
@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_query_lane_hash_is_bitwise_per_plane_hash(head_dim, num_planes, num_tables, beta):
    q, _, _, W = make_bf16_inputs(
        hash((head_dim, num_planes, num_tables)) % 2**31, 1, 64, 1, head_dim, num_tables, num_planes
    )
    rows = q.float().reshape(64, 1, head_dim)  # 64 warps, one query token each
    corners = 1 << num_planes
    phi = warp_hash_fp32(rows, W, beta)
    assert torch.isfinite(phi).all(), "lanes past L * P must stay finite"
    expected = per_plane_hash_fp32(rows, W, beta)
    assert torch.equal(phi[..., :corners], expected)
    # The per-value activation is only a guard against torch's layout effects.
    assert torch.allclose(expected, corner_probs_fp32(rows, W, beta), rtol=1e-6, atol=0)


@pytest.mark.parametrize("beta", [1.0 / 8.0, 4.0])
@pytest.mark.parametrize("num_planes", PLANE_COUNTS)
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_stage_lane_hash_is_bitwise_per_plane_hash(head_dim, num_planes, beta):
    _, k, _, W = make_bf16_inputs(
        hash((head_dim, num_planes)) % 2**31, 1, 64, STAGE_TOKENS_PER_WARP, head_dim, 1, num_planes
    )
    rows = k.float().reshape(64, STAGE_TOKENS_PER_WARP, head_dim)
    corners = 1 << num_planes
    expected = per_plane_hash_fp32(rows, W, beta)
    assert torch.equal(warp_hash_fp32(rows, W, beta)[..., :corners], expected)

    # A stage that ends inside the warp: slot 1 is past tile_end and its key row
    # is zero, so its lanes see a projection of 0. That phi is finite (the kernel
    # then replaces it with 0) and slot 0 is unaffected.
    rows[:, 1] = 0.0
    phi = warp_hash_fp32(rows, W, beta)
    assert torch.isfinite(phi).all()
    assert torch.equal(phi[:, 0, ..., :corners], expected[:, 0])
    assert (phi[:, 1, ..., :corners] == 0.5**num_planes).all()


def build_tile_partials(phi_k: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tile A and B with the bucket build's summation order.

    Args:
        phi_k: [BH, T, tile, L, R] (zero past N). values: [BH, T, tile, D] (zero past N).

    Returns:
        A [BH, T, L, R] and B [BH, T, L, R, D]. B is a serial sum over the tile's
        tokens (one thread per (r, c)); A is a serial sum per warp over the
        warp's stage slots, then a sum over warps in warp order.
    """
    build_tile = phi_k.shape[2]
    weighted = torch.zeros(*phi_k.shape[:2], *phi_k.shape[3:], values.shape[-1])
    for token in range(build_tile):
        weighted = weighted + phi_k[:, :, token, :, :, None] * values[:, :, token, None, None, :]
    warp_masses = []
    for warp in range(WARPS):
        warp_mass = torch.zeros_like(phi_k[:, :, 0])
        for stage_begin in range(0, build_tile, STAGE_TOKENS):
            for i in range(STAGE_TOKENS // WARPS):
                token = stage_begin + warp + i * WARPS
                if token < build_tile:
                    warp_mass = warp_mass + phi_k[:, :, token]
        warp_masses.append(warp_mass)
    mass = warp_masses[0]
    for warp_mass in warp_masses[1:]:
        mass = mass + warp_mass
    return mass, weighted


def emulate_forward(q, k, v, W, beta: float, build_tile: int):
    """fp32 forward through the kernels' workspace layout and summation orders.

    Returns:
        out: [B, H, N, D] bf16 output.
        out32: [B, H, N, D] fp32 output before the bf16 rounding.
        mass: [B, H, L, R] reduced A. weighted: [B, H, L, R, D] reduced B.
    """
    batch, heads, seq_len, head_dim = q.shape
    num_tables, num_planes, _ = W.shape
    corners = 1 << num_planes
    batch_heads = batch * heads
    slice_floats = corners * (head_dim + 1)
    num_tiles = (seq_len + build_tile - 1) // build_tile
    padded = num_tiles * build_tile

    keys = k.float().reshape(batch_heads, seq_len, head_dim)
    values = v.float().reshape(batch_heads, seq_len, head_dim)
    phi_k = corner_probs_fp32(keys, W, beta)
    phi_k = torch.nn.functional.pad(phi_k, (0, 0, 0, 0, 0, padded - seq_len))
    values = torch.nn.functional.pad(values, (0, 0, 0, padded - seq_len))
    phi_k = phi_k.reshape(batch_heads, num_tiles, build_tile, num_tables, corners)
    values = values.reshape(batch_heads, num_tiles, build_tile, head_dim)
    partial_a, partial_b = build_tile_partials(phi_k, values)

    # Workspace [T, BH, L, R * (D + 1)]: B row-major first, then A.
    workspace = torch.empty(num_tiles, batch_heads, num_tables, slice_floats)
    workspace[..., : corners * head_dim] = partial_b.permute(1, 0, 2, 3, 4).reshape(
        num_tiles, batch_heads, num_tables, -1
    )
    workspace[..., corners * head_dim :] = partial_a.permute(1, 0, 2, 3)
    tiles = list(workspace.unbind(0))
    tree_reduce(tiles, num_tiles, lambda a, b: b if a is None else (a if b is None else a + b))
    totals = tiles[0]

    buckets = totals[..., : corners * head_dim].reshape(batch_heads, num_tables, corners, head_dim)
    mass = totals[..., corners * head_dim :]
    queries = q.float().reshape(batch_heads, seq_len, head_dim)
    phi_q = corner_probs_fp32(queries, W, beta)  # [BH, N, L, R]

    # Lane r accumulates phi * A over tables; the warp butterfly adds the lanes.
    den_lanes = torch.zeros(batch_heads, seq_len, 32)
    numer = torch.zeros(batch_heads, seq_len, head_dim)
    for table in range(num_tables):
        den_lanes[..., :corners] = den_lanes[..., :corners] + phi_q[:, :, table] * mass[:, None, table]
        for r in range(corners):
            numer = numer + phi_q[:, :, table, r, None] * buckets[:, None, table, r]
    den = butterfly_sum(den_lanes).unsqueeze(-1)
    inv_den = torch.where(den == 0, torch.zeros_like(den), 1.0 / den)
    out32 = (numer * inv_den).reshape(batch, heads, seq_len, head_dim)
    return (
        out32.to(torch.bfloat16),
        out32,
        mass.reshape(batch, heads, num_tables, corners),
        buckets.reshape(batch, heads, num_tables, corners, head_dim),
    )


@pytest.mark.parametrize(
    "head_dim, num_planes, num_tables, seq_len, build_tile, beta",
    [
        (64, 1, 1, 127, 16, 1.0),
        (64, 2, 2, 129, 16, 1.0),
        (128, 4, 4, 1000, 16, 1.0),
        (128, 5, 4, 1000, 8, 4.0),
        (64, 5, 3, 2049, 2048, 1.0 / 8.0),
        (128, 5, 4, 10000, 2048, 1.0),
        (128, 4, 4, 10000, 2048, 4.0),
    ],
)
def test_emulated_pipeline_matches_reference(head_dim, num_planes, num_tables, seq_len, build_tile, beta):
    q, k, v, W = make_bf16_inputs(11, 2, 2, seq_len, head_dim, num_tables, num_planes)
    q64, k64, v64, W64 = q.double(), k.double(), v.double(), W.double()
    beta64 = torch.tensor(beta, dtype=torch.float64)
    ref = race_forward_reference(q64, k64, v64, W64, beta64)
    ref_mass, ref_weighted = bucket_sums(k64, v64, W64, beta64)
    out, out32, mass, weighted = emulate_forward(q, k, v, W, beta, build_tile)

    assert_buckets_close(mass, weighted, ref_mass, ref_weighted, v)
    # The fp32 part of the output error must use at most 10% of the atol budget.
    fp32_error = (out32.double() - ref).abs()
    assert (fp32_error <= 0.1 * output_atol(v, beta)).all()
    assert_output_close(out, ref, v, beta)
    # The rtol term is not loose: bf16 rounding alone uses a large part of it.
    rounding_share = ((out.double() - out32.double()).abs() / (BF16_UNIT_ROUNDOFF * ref.abs())).max()
    assert rounding_share > 0.5


# ---------------------------------------------------------------------------
# Tensor-core path (race_fwd_tc.cu)
# ---------------------------------------------------------------------------

TC_STAGE_TOKENS = 32
TC_FRAG = 16


def tc_projection_parts(head_dim: int, num_planes: int, num_tables: int) -> int:
    """kProjParts of TcDims: the k-split of the projection over the 8 warps."""
    proj_col_tiles = -(-(num_planes * num_tables) // TC_FRAG)
    return WARPS // ((TC_STAGE_TOKENS // TC_FRAG) * proj_col_tiles)


def to_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def split_bf16(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """hi = bf16(x), lo = bf16(x - hi), as fp32 (split_rows_to_bf16)."""
    hi = to_bf16(x)
    return hi, to_bf16(x - hi)


def corner_probs_tc(x: torch.Tensor, W: torch.Tensor, beta: float) -> torch.Tensor:
    """bf16-rounded corner probabilities of the tensor-core kernels, as fp32. x [BH, N, D] -> [BH, N, L*R].

    z = X (W_hi + W_lo)^T accumulated in fp32 one 16-wide k-step at a time,
    hi before lo, within each of kProjParts contiguous k-ranges; the hash step
    adds the parts in part order.
    """
    num_tables, num_planes, head_dim = W.shape
    hi, lo = split_bf16(W.reshape(num_tables * num_planes, head_dim))
    parts = tc_projection_parts(head_dim, num_planes, num_tables)
    steps_per_part = head_dim // TC_FRAG // parts
    z = torch.zeros(*x.shape[:-1], num_tables * num_planes)
    for part in range(parts):
        partial = torch.zeros_like(z)
        for step in range(part * steps_per_part, (part + 1) * steps_per_part):
            block = slice(step * TC_FRAG, (step + 1) * TC_FRAG)
            partial = partial + x[..., block] @ hi[:, block].T
            partial = partial + x[..., block] @ lo[:, block].T
        z = z + partial
    prob_plus, prob_minus = sigmoid_pair_fp32(2.0 * beta * torch.tanh(z))
    prob_plus = prob_plus.reshape(*z.shape[:-1], num_tables, num_planes)
    prob_minus = prob_minus.reshape(*z.shape[:-1], num_tables, num_planes)
    corners = torch.arange(1 << num_planes)
    phi = torch.ones(*z.shape[:-1], num_tables, 1 << num_planes)
    for t in range(num_planes):
        plus = ((corners >> (num_planes - 1 - t)) & 1).bool()
        phi = phi * torch.where(plus, prob_plus[..., t : t + 1], prob_minus[..., t : t + 1])
    return to_bf16(phi.reshape(*z.shape[:-1], -1))


def emulate_forward_tc(q, k, v, W, beta: float, build_tile: int):
    """fp32 forward with the tensor-core kernels' roundings and summation orders.

    Returns:
        out: [B, H, N, D] bf16. out32: fp32 before the final rounding.
        mass [B, H, L, R], weighted [B, H, L, R, D]: the reduced A and B.
        phi_q [BH, N, L*R], phi_k [BH, N, L*R]: the rounded probabilities (fp32).
    """
    batch, heads, seq_len, head_dim = q.shape
    num_tables, num_planes, _ = W.shape
    corners = 1 << num_planes
    stacked = num_tables * corners
    slots = max(16, 1 << (stacked - 1).bit_length())  # kCornerSlots
    rows_per_pass = THREADS // slots
    batch_heads = batch * heads
    num_tiles = (seq_len + build_tile - 1) // build_tile
    padded = num_tiles * build_tile

    keys = k.float().reshape(batch_heads, seq_len, head_dim)
    values = v.float().reshape(batch_heads, seq_len, head_dim)
    phi_k = corner_probs_tc(keys, W, beta)
    phi_k_tiles = torch.nn.functional.pad(phi_k, (0, 0, 0, padded - seq_len))
    values_tiles = torch.nn.functional.pad(values, (0, 0, 0, padded - seq_len))
    phi_k_tiles = phi_k_tiles.reshape(batch_heads, num_tiles, build_tile, stacked)
    values_tiles = values_tiles.reshape(batch_heads, num_tiles, build_tile, head_dim)

    # B: one MMA per 16 keys added to the running accumulator. A: thread
    # (group g, slot c) sums tokens g, g + rows_per_pass, ... of the tile in
    # order; the groups are then added in group order.
    weighted = torch.zeros(batch_heads, num_tiles, stacked, head_dim)
    for begin in range(0, build_tile, TC_FRAG):
        block = slice(begin, begin + TC_FRAG)
        weighted = weighted + phi_k_tiles[:, :, block].transpose(-1, -2) @ values_tiles[:, :, block]
    group_mass = []
    for group in range(rows_per_pass):
        running = torch.zeros(batch_heads, num_tiles, stacked)
        for token in range(group, build_tile, rows_per_pass):
            running = running + phi_k_tiles[:, :, token]
        group_mass.append(running)
    mass = group_mass[0]
    for running in group_mass[1:]:
        mass = mass + running

    # Workspace [T, BH, L, R * (D + 1)] and the same tree as the fp32 path.
    workspace = torch.empty(num_tiles, batch_heads, num_tables, corners * (head_dim + 1))
    workspace[..., : corners * head_dim] = weighted.permute(1, 0, 2, 3).reshape(
        num_tiles, batch_heads, num_tables, -1
    )
    workspace[..., corners * head_dim :] = mass.permute(1, 0, 2).reshape(
        num_tiles, batch_heads, num_tables, corners
    )
    tiles = list(workspace.unbind(0))
    tree_reduce(tiles, num_tiles, lambda a, b: b if a is None else (a if b is None else a + b))
    totals = tiles[0]
    buckets = totals[..., : corners * head_dim].reshape(batch_heads, stacked, head_dim)
    total_mass = totals[..., corners * head_dim :].reshape(batch_heads, stacked)

    # Query: Num by MMAs over 16-corner k-steps with B split into hi + lo;
    # Den by lanes over slots l, l + 32, ... and the warp butterfly.
    queries = q.float().reshape(batch_heads, seq_len, head_dim)
    phi_q = corner_probs_tc(queries, W, beta)
    buckets_hi, buckets_lo = split_bf16(buckets)
    padded_corners = -(-stacked // TC_FRAG) * TC_FRAG
    pad = (0, 0, 0, padded_corners - stacked)
    buckets_hi = torch.nn.functional.pad(buckets_hi, pad)
    buckets_lo = torch.nn.functional.pad(buckets_lo, pad)
    phi_q_padded = torch.nn.functional.pad(phi_q, (0, padded_corners - stacked))
    numer = torch.zeros(batch_heads, seq_len, head_dim)
    for begin in range(0, padded_corners, TC_FRAG):
        block = slice(begin, begin + TC_FRAG)
        numer = numer + phi_q_padded[..., block] @ buckets_hi[:, block]
        numer = numer + phi_q_padded[..., block] @ buckets_lo[:, block]
    den_lanes = torch.zeros(batch_heads, seq_len, 32)
    for slot in range(stacked):
        lane = slot % 32
        den_lanes[..., lane] = den_lanes[..., lane] + phi_q[..., slot] * total_mass[:, None, slot]
    den = butterfly_sum(den_lanes).unsqueeze(-1)
    inv_den = torch.where(den == 0, torch.zeros_like(den), 1.0 / den)
    out32 = (numer * inv_den).reshape(batch, heads, seq_len, head_dim)
    return (
        out32.to(torch.bfloat16),
        out32,
        total_mass.reshape(batch, heads, num_tables, corners),
        buckets.reshape(batch, heads, num_tables, corners, head_dim),
        phi_q,
        phi_k,
    )


@pytest.mark.parametrize(
    "head_dim, num_planes, num_tables, seq_len, build_tile, beta",
    [
        (64, 1, 1, 127, 64, 1.0),
        (64, 2, 2, 129, 64, 1.0),
        (128, 4, 4, 1000, 64, 1.0),
        (128, 5, 4, 1000, 32, 4.0),
        (64, 5, 3, 2049, 2048, 1.0 / 8.0),
        (64, 3, 3, 3001, 2048, 4.0),
        (128, 5, 4, 10000, 2048, 1.0),
        (128, 4, 4, 10000, 2048, 4.0),
    ],
)
def test_emulated_tc_pipeline_matches_reference(head_dim, num_planes, num_tables, seq_len,
                                                build_tile, beta):
    q, k, v, W = make_bf16_inputs(12, 2, 2, seq_len, head_dim, num_tables, num_planes)
    q64, k64, v64, W64 = q.double(), k.double(), v.double(), W.double()
    ref = race_forward_reference(q64, k64, v64, W64, torch.tensor(beta, dtype=torch.float64))
    delta, ref_mass, ref_weighted, ref_weighted_abs, rounding_bound = tc_statistics(
        q, k, v, W, beta
    )
    out, out32, mass, weighted, phi_q, phi_k = emulate_forward_tc(q, k, v, W, beta, build_tile)

    assert_buckets_close_tc(mass, weighted, ref_mass, ref_weighted, ref_weighted_abs, v, delta)
    assert_output_close_tc(out, ref, rounding_bound, v, beta)

    # The fp32 part: the emulated fp32 output against fp64 arithmetic on the
    # same rounded phi (exact B, so this also contains the 2^-16 split of B).
    # It must stay under 10% of the fp32 atol the bound reuses.
    batch_heads = q.shape[0] * q.shape[1]
    values = v64.reshape(batch_heads, seq_len, head_dim)
    same_mass = phi_k.double().sum(dim=1)
    same_weighted = phi_k.double().transpose(1, 2) @ values
    same_out = (phi_q.double() @ same_weighted) / (phi_q.double() @ same_mass.unsqueeze(-1))
    fp32_error = (out32.double() - same_out.reshape(ref.shape)).abs()
    assert (fp32_error <= 0.1 * output_atol(v, beta)).all()
