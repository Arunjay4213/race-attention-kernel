"""CPU checks of the v2 kernels' index math (kernels/race_causal_fwd.cu for
v2a, kernels/race_causal_fwd_tc.cu for v2b).

No GPU is needed. Each test mirrors one mapping of the kernels and checks it
covers its index space exactly once, or that a layout is aligned, disjoint and
within the shared-memory limits.

v2a:
  - the sub-chunk choice C(D, P) and the output-pass shared-memory layout,
    with the footprints and the resident CTAs per SM they allow,
  - the permuted slots of tokens, V columns and state columns: bijections,
    every vector access aligned to its width, the hot accesses free of bank
    conflicts,
  - step 1 loads: every (tensor, row, 16-byte vector) once,
  - step 2 features: every (side, table, token) once, one (side, table) per warp,
  - step 3 G and step 5 Num micro-tiles: every element once, rows owned by
    half-warps (the Den shuffle reduction relies on it),
  - step 6 update: every state element B[s][c] once, A[s] once,
  - one sub-chunk run through the layout at index level (float64) against
    the direct formulas for G, Den, Num and the state update,
  - the default tile length rule gives 2048 (config A) and 4096 (config B).
v2b:
  - the launch shapes (warps, C) of both kernels and the resulting residency,
  - the shared-memory layout: 32-byte aligned, disjoint regions, wmma strides,
    the U tiles inside the scratch region, the footprints,
  - row staging, the Phi pairs, the G tiles, the output tiles (with the
    balanced causal work of the mirrored rounds), the state tiles and the A
    update groups: every index once, with the sharing the kernels rely on.

The constants below mirror the kernels and must be kept in sync.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

THREADS = 256
WARP = 32
GRID_SIDE = 16
MAX_TABLES = 4
PORTABLE_SMEM_BYTES = 99 * 1024
MAX_AUTO_TILE_TOKENS = 4096
OPTIN_LIMITS = {"sm_80": 163 * 1024, "sm_89": 99 * 1024, "sm_90": 227 * 1024}

HEAD_DIMS = [64, 128]
PLANE_COUNTS = [1, 2, 3, 4, 5]
TABLE_COUNTS = [1, 2, 3, 4]


def align16(n: int) -> int:
    return (n + 15) & ~15


def value_stride(head_dim: int) -> int:
    """bf16 per staged V row."""
    return head_dim + 4 if head_dim == 64 else head_dim


def phi_stride(chunk: int) -> int:
    """Floats per phi row: Phi_Q slots, Phi_K slots, R floats of padding."""
    return 2 * chunk + chunk // GRID_SIDE


def gram_stride(chunk: int) -> int:
    return chunk + chunk // GRID_SIDE


# G and 1 / Den overwrite x_q and x_k, which are dead once Phi exists.
ALIASED_REGIONS = ("gram", "inv_den")


def smem_layout(head_dim: int, num_planes: int, chunk: int, num_tables: int) -> dict[str, tuple[int, int]]:
    """(byte offset, byte length) of each region, mirroring output_smem_layout."""
    features = num_tables << num_planes
    x_bytes = align16(chunk * (head_dim + 2) * 2)
    gram_bytes = align16(chunk * gram_stride(chunk) * 4)
    x_v = max(2 * x_bytes, gram_bytes + align16(chunk * 4))
    planes = x_v + align16(chunk * value_stride(head_dim) * 2)
    phi = planes + align16(num_tables * num_planes * head_dim * 4)
    state = phi + align16(features * phi_stride(chunk) * 4)
    state_a = state + align16(features * head_dim * 4)
    return {
        "x_q": (0, chunk * (head_dim + 2) * 2),
        "x_k": (x_bytes, chunk * (head_dim + 2) * 2),
        "gram": (0, chunk * gram_stride(chunk) * 4),
        "inv_den": (gram_bytes, chunk * 4),
        "x_v": (x_v, chunk * value_stride(head_dim) * 2),
        "planes": (planes, num_tables * num_planes * head_dim * 4),
        "phi": (phi, features * phi_stride(chunk) * 4),
        "state": (state, features * head_dim * 4),
        "state_a": (state_a, features * 4),
    }


def smem_total(head_dim: int, num_planes: int, chunk: int, num_tables: int) -> int:
    offset, length = smem_layout(head_dim, num_planes, chunk, num_tables)["state_a"]
    return offset + align16(length)


def sub_chunk(head_dim: int, num_planes: int) -> int:
    """choose_sub_chunk."""
    fits = smem_total(head_dim, num_planes, 64, MAX_TABLES) <= PORTABLE_SMEM_BYTES
    return 64 if 64 * head_dim <= 4096 and fits else 32


def all_shapes():
    return itertools.product(HEAD_DIMS, PLANE_COUNTS, TABLE_COUNTS)


def test_sub_chunk_choice_matches_the_plan():
    assert sub_chunk(64, 4) == 64   # config A
    assert sub_chunk(128, 5) == 32  # config B
    assert all(sub_chunk(64, p) == 64 for p in range(1, 5))
    assert sub_chunk(64, 5) == 32
    assert all(sub_chunk(128, p) == 32 for p in range(1, 6))
    assert smem_total(64, 4, 64, 4) == 80_896      # 79.0 KiB
    assert smem_total(64, 5, 32, 4) == 84_992      # 83.0 KiB
    assert smem_total(128, 4, 32, 4) == 82_944     # 81.0 KiB
    assert smem_total(128, 5, 32, 4) == 134_912    # 131.75 KiB, A100 and H100 only


@pytest.mark.parametrize("head_dim, num_planes, num_tables", list(all_shapes()))
def test_smem_regions_are_aligned_disjoint_and_hold_the_gram_alias(head_dim, num_planes, num_tables):
    chunk = sub_chunk(head_dim, num_planes)
    layout = smem_layout(head_dim, num_planes, chunk, num_tables)
    assert all(offset % 16 == 0 for offset, _ in layout.values())
    regions = sorted(v for k, v in layout.items() if k not in ALIASED_REGIONS)
    for (offset, length), (next_offset, _) in zip(regions[:-1], regions[1:], strict=True):
        assert offset + length <= next_offset
    # G and 1 / Den do not overlap each other and end below x_v.
    gram_offset, gram_length = layout["gram"]
    inv_den_offset, inv_den_length = layout["inv_den"]
    assert gram_offset == 0 and gram_offset + gram_length <= inv_den_offset
    assert inv_den_offset + inv_den_length <= layout["x_v"][0]


@pytest.mark.parametrize("head_dim, num_planes, num_tables", list(all_shapes()))
def test_smem_fits_where_the_plan_says(head_dim, num_planes, num_tables):
    total = smem_total(head_dim, num_planes, sub_chunk(head_dim, num_planes), num_tables)
    assert total <= OPTIN_LIMITS["sm_80"]  # every shape runs on A100 and H100
    # Only config B's d = 128, P = 5 with L >= 3 is too large for sm_89 (L40S).
    too_big_for_l40s = head_dim == 128 and num_planes == 5 and num_tables >= 3
    assert (total > OPTIN_LIMITS["sm_89"]) == too_big_for_l40s


def resident_ctas(total: int, smem_per_sm: int) -> int:
    """K3 CTAs per SM: shared memory (1 KiB reserved per CTA) or the 80-register cap."""
    return min(3, smem_per_sm // (total + 1024))


def test_benchmarked_shapes_keep_their_resident_ctas():
    # d = 128, P = 4, L = 4 fills an A100 SM (164 KiB) with two CTAs exactly;
    # the phi rows share one padding per feature so that this still holds.
    assert resident_ctas(smem_total(128, 4, 32, 4), 164 * 1024) == 2
    assert resident_ctas(smem_total(64, 4, 64, 4), 164 * 1024) == 2
    assert resident_ctas(smem_total(64, 4, 64, 4), 228 * 1024) == 2
    assert resident_ctas(smem_total(64, 5, 32, 4), 228 * 1024) == 2
    for head_dim, num_planes in ((64, 4), (64, 5), (128, 4)):
        assert resident_ctas(smem_total(head_dim, num_planes, sub_chunk(head_dim, num_planes), 4), 100 * 1024) == 1


def test_strides():
    for head_dim in HEAD_DIMS:
        # Staged Q and K rows are read one row per lane: odd words hit 32 banks.
        assert ((head_dim + 2) // 2) % 2 == 1
        # V rows stay aligned for the kColTiles-wide loads.
        assert value_stride(head_dim) % (head_dim // GRID_SIDE) == 0
    for chunk in (32, 64):
        row_tiles = chunk // GRID_SIDE
        # Rows stay aligned for the kRowTiles-wide loads, and consecutive
        # rows start kRowTiles banks apart.
        for stride in (phi_stride(chunk), gram_stride(chunk)):
            assert stride % row_tiles == 0 and stride % 32 == row_tiles


# ---------------------------------------------------------------------------
# v2a permuted slots and per-thread accesses (mirrors OutputPassTraits)
# ---------------------------------------------------------------------------

STATE_GROUP = 4


def token_pos(chunk: int, t: int) -> int:
    return (chunk // GRID_SIDE) * (t % GRID_SIDE) + t // GRID_SIDE


def value_pos(head_dim: int, c: int) -> int:
    return (head_dim // GRID_SIDE) * (c % GRID_SIDE) + c // GRID_SIDE


def state_pos(c: int) -> int:
    b = c // GRID_SIDE
    return STATE_GROUP * GRID_SIDE * (b // STATE_GROUP) + STATE_GROUP * (c % GRID_SIDE) + b % STATE_GROUP


def feature_token(chunk: int, slot: int) -> int:
    """Token of feature pair slot `slot` within one (side, table)."""
    if chunk == 32:
        return slot
    half, group = slot // WARP, (slot % WARP) // 8
    return GRID_SIDE * group + 8 * ((group // 2) ^ half) + slot % 8


def grid(tid: int) -> tuple[int, int]:
    return tid // GRID_SIDE, tid % GRID_SIDE


def v2a_instantiations():
    """(D, P, C) of every compiled output_pass_kernel."""
    return [(d, p, sub_chunk(d, p)) for d, p in itertools.product(HEAD_DIMS, PLANE_COUNTS)]


@pytest.mark.parametrize("head_dim, chunk", [(64, 64), (64, 32), (128, 32)])
def test_slots_are_bijections_with_a_threads_values_adjacent(head_dim, chunk):
    row_tiles, col_tiles = chunk // GRID_SIDE, head_dim // GRID_SIDE
    assert sorted(token_pos(chunk, t) for t in range(chunk)) == list(range(chunk))
    assert sorted(value_pos(head_dim, c) for c in range(head_dim)) == list(range(head_dim))
    assert sorted(state_pos(c) for c in range(head_dim)) == list(range(head_dim))
    for ty in range(GRID_SIDE):
        assert [token_pos(chunk, ty + GRID_SIDE * a) for a in range(row_tiles)] == \
            list(range(row_tiles * ty, row_tiles * (ty + 1)))
    for tx in range(GRID_SIDE):
        assert [value_pos(head_dim, tx + GRID_SIDE * b) for b in range(col_tiles)] == \
            list(range(col_tiles * tx, col_tiles * (tx + 1)))
        for g in range(col_tiles // STATE_GROUP):
            first = STATE_GROUP * GRID_SIDE * g + STATE_GROUP * tx
            assert [state_pos(tx + GRID_SIDE * (STATE_GROUP * g + e)) for e in range(STATE_GROUP)] == \
                list(range(first, first + STATE_GROUP))


def vector_accesses(head_dim: int, num_planes: int, chunk: int, num_tables: int):
    """Yields (what, tid, byte address, width in bytes) of every vector access of steps 3-6."""
    layout = smem_layout(head_dim, num_planes, chunk, num_tables)
    features = num_tables << num_planes
    row_tiles, col_tiles = chunk // GRID_SIDE, head_dim // GRID_SIDE
    phi, gram, x_v, state = (layout[k][0] for k in ("phi", "gram", "x_v", "state"))
    ps, gs, vs = phi_stride(chunk), gram_stride(chunk), value_stride(head_dim)
    for tid in range(THREADS):
        ty, tx = grid(tid)
        for s in range(features):
            yield "phi_q", tid, phi + 4 * (s * ps + row_tiles * ty), 4 * row_tiles
            yield "phi_k", tid, phi + 4 * (s * ps + chunk + row_tiles * tx), 4 * row_tiles
            for g in range(col_tiles // STATE_GROUP):
                yield "state", tid, state + 4 * (s * head_dim + STATE_GROUP * GRID_SIDE * g + STATE_GROUP * tx), 16
        for j in range(chunk):
            yield "gram", tid, gram + 4 * (j * gs + row_tiles * ty), 4 * row_tiles
            yield "x_v", tid, x_v + 2 * (j * vs + col_tiles * tx), 2 * col_tiles


@pytest.mark.parametrize("head_dim, num_planes, num_tables", list(all_shapes()))
def test_vector_accesses_are_aligned(head_dim, num_planes, num_tables):
    chunk = sub_chunk(head_dim, num_planes)
    widths = set()
    for what, _, address, width in vector_accesses(head_dim, num_planes, chunk, num_tables):
        assert address % width == 0, what
        widths.add((what, width))
    row_tiles, col_tiles = chunk // GRID_SIDE, head_dim // GRID_SIDE
    assert widths == {("phi_q", 4 * row_tiles), ("phi_k", 4 * row_tiles), ("state", 16),
                      ("gram", 4 * row_tiles), ("x_v", 2 * col_tiles)}
    # Staged Q and K rows go in as 32-bit words.
    for vector in range(chunk * head_dim // 8):
        row, col = vector // (head_dim // 8), (vector % (head_dim // 8)) * 8
        assert (row * (head_dim + 2) + col) * 2 % 4 == 0


def wavefronts(lane_accesses: list[tuple[int, int]]) -> int:
    """Shared-memory wavefronts of one warp instruction, from (byte address, width) per lane.

    A 4-byte access is served for 32 lanes at once, 8-byte for 16 and 16-byte
    for 8; within such a group a bank serves one 32-bit word per wavefront and
    lanes reading the same word share it.
    """
    width = lane_accesses[0][1]
    group = WARP * 4 // max(width, 4)
    total = 0
    for first in range(0, WARP, group):
        banks = {}
        for address, size in lane_accesses[first:first + group]:
            for word in range(address // 4, (address + size - 1) // 4 + 1):
                banks.setdefault(word % 32, set()).add(word)
        total += max(len(words) for words in banks.values())
    return total


@pytest.mark.parametrize("head_dim, num_planes, chunk", v2a_instantiations())
def test_hot_accesses_are_free_of_bank_conflicts(head_dim, num_planes, chunk):
    num_tables = MAX_TABLES
    features = num_tables << num_planes
    layout = smem_layout(head_dim, num_planes, chunk, num_tables)
    phi, gram, x_v, state, state_a = (layout[k][0] for k in ("phi", "gram", "x_v", "state", "state_a"))
    ps, gs, vs = phi_stride(chunk), gram_stride(chunk), value_stride(head_dim)
    row_tiles, col_tiles = chunk // GRID_SIDE, head_dim // GRID_SIDE

    def conflict_free(per_lane) -> None:
        for warp in range(THREADS // WARP):
            lanes = [per_lane(*grid(warp * WARP + lane)) for lane in range(WARP)]
            groups = WARP // (WARP * 4 // max(lanes[0][1], 4))
            # One wavefront per lane group, or fewer when lanes share words.
            assert wavefronts(lanes) <= groups, lanes[:4]

    for s in (0, 1, features - 1):
        conflict_free(lambda ty, tx: (phi + 4 * (s * ps + row_tiles * ty), 4 * row_tiles))           # G, carry
        conflict_free(lambda ty, tx: (phi + 4 * (s * ps + chunk + row_tiles * tx), 4 * row_tiles))   # G
        for g in range(col_tiles // STATE_GROUP):
            conflict_free(lambda ty, tx: (state + 4 * (s * head_dim + 64 * g + 4 * tx), 16))         # carry
    for k in range(features // GRID_SIDE):
        conflict_free(lambda ty, tx: (phi + 4 * ((tx + GRID_SIDE * k) * ps + row_tiles * ty), 4 * row_tiles))  # Den
        conflict_free(lambda ty, tx: (state_a + 4 * (tx + GRID_SIDE * k), 4))                                   # Den
    for j in (0, 1, chunk - 1):
        conflict_free(lambda ty, tx: (gram + 4 * (j * gs + row_tiles * ty), 4 * row_tiles))           # intra
        conflict_free(lambda ty, tx: (x_v + 2 * (j * vs + col_tiles * tx), 2 * col_tiles))           # intra, update
        conflict_free(lambda ty, tx: (phi + 4 * ((ty + GRID_SIDE * 0) * ps + chunk + token_pos(chunk, j)), 4))  # update weights
    for b in range(row_tiles):
        conflict_free(lambda ty, tx: (gram + 4 * ((tx + GRID_SIDE * b) * gs + row_tiles * ty), 4 * row_tiles))  # G stores
    # Phi stores: a warp is 32 slots of one (side, table), one feature row per store.
    for side, warp_slot in itertools.product(range(2), range(chunk // WARP)):
        lanes = [(phi + 4 * (side * chunk + token_pos(chunk, feature_token(chunk, warp_slot * WARP + lane))), 4)
                 for lane in range(WARP)]
        assert wavefronts(lanes) == 1
        # The staged rows these lanes read (one per lane, odd word stride) hit 32 banks too.
        tokens = [feature_token(chunk, warp_slot * WARP + lane) for lane in range(WARP)]
        assert wavefronts([(t * (head_dim + 2) * 2, 4) for t in tokens]) == 1


def test_v_scatter_bank_conflicts():
    """Step 1 writes each loaded V segment as 8 bf16 stores, kColTiles apart."""
    def per_store(head_dim, chunk):
        vectors_per_row = head_dim // 8
        worst = 0
        for vector0 in range(0, chunk * vectors_per_row, WARP):
            for e in range(8):
                lanes = []
                for lane in range(WARP):
                    row, col = divmod(vector0 + lane, vectors_per_row)
                    lanes.append((2 * (row * value_stride(head_dim) + value_pos(head_dim, col * 8) +
                                       (head_dim // GRID_SIDE) * e), 2))
                worst = max(worst, wavefronts(lanes))
        return worst
    assert per_store(64, 64) == 1 and per_store(64, 32) == 1
    assert per_store(128, 32) == 4  # unpadded rows, see value_stride in the kernel


@pytest.mark.parametrize("head_dim, chunk", [(64, 64), (64, 32), (128, 32)])
def test_loads_cover_each_vector_once(head_dim, chunk):
    vectors_per_row = head_dim // 8
    iters = chunk * vectors_per_row // THREADS
    assert chunk * vectors_per_row % THREADS == 0
    seen = []
    for tensor in range(3):
        for it in range(iters):
            for tid in range(THREADS):
                vector = it * THREADS + tid
                seen.append((tensor, vector // vectors_per_row, (vector % vectors_per_row) * 8))
    expected = {(t, r, c) for t in range(3) for r in range(chunk) for c in range(0, head_dim, 8)}
    assert len(seen) == len(expected) and set(seen) == expected


@pytest.mark.parametrize("chunk", [32, 64])
@pytest.mark.parametrize("num_tables", TABLE_COUNTS)
def test_feature_pairs_cover_each_side_table_token_once(chunk, num_tables):
    assert sorted(feature_token(chunk, slot) for slot in range(chunk)) == list(range(chunk))
    pairs_per_side = chunk * num_tables
    owners = {}
    for tid in range(THREADS):
        for pair in range(tid, 2 * pairs_per_side, THREADS):
            key_side = pair >= pairs_per_side
            within = pair - pairs_per_side if key_side else pair
            table, token = within // chunk, feature_token(chunk, within % chunk)
            key = (key_side, table, token)
            assert key not in owners
            owners[key] = (pair // WARP, pair % WARP)
    assert len(owners) == 2 * pairs_per_side
    # A warp (32 consecutive pairs) stays within one (side, table): plane reads are broadcasts.
    by_warp = {}
    for (key_side, table, _), (warp_slot, _) in owners.items():
        by_warp.setdefault(warp_slot, set()).add((key_side, table))
    assert all(len(v) == 1 for v in by_warp.values())


@pytest.mark.parametrize("rows, cols", [(64, 64), (32, 32), (32, 64), (32, 128)])
def test_micro_tiles_cover_each_element_once_with_half_warp_rows(rows, cols):
    row_tiles, col_tiles = rows // GRID_SIDE, cols // GRID_SIDE
    owners = {}
    for tid in range(THREADS):
        ty, tx = tid // GRID_SIDE, tid % GRID_SIDE
        for a in range(row_tiles):
            for b in range(col_tiles):
                element = (ty + GRID_SIDE * a, tx + GRID_SIDE * b)
                assert element not in owners
                owners[element] = tid
    assert len(owners) == rows * cols
    # The 16 owners of a row are the lanes of one half-warp, so a xor shuffle
    # with offsets 8, 4, 2, 1 reduces exactly over them.
    for i in range(rows):
        row_owners = {owners[(i, j)] for j in range(cols)}
        assert len(row_owners) == GRID_SIDE
        warps = {tid // WARP for tid in row_owners}
        halves = {(tid % WARP) // GRID_SIDE for tid in row_owners}
        assert len(warps) == 1 and len(halves) == 1


@pytest.mark.parametrize("chunk", [32, 64])
def test_gram_stores_write_each_slot_once(chunk):
    row_tiles = chunk // GRID_SIDE
    written = []
    for tid in range(THREADS):
        ty, tx = grid(tid)
        for b in range(row_tiles):
            j = tx + GRID_SIDE * b
            # One vector store: G[i][j] for i = ty + 16a at slot kRowTiles * ty + a of row j.
            for a in range(row_tiles):
                i = ty + GRID_SIDE * a
                assert row_tiles * ty + a == token_pos(chunk, i)
                written.append(j * gram_stride(chunk) + token_pos(chunk, i))
    expected = {j * gram_stride(chunk) + token_pos(chunk, i) for i in range(chunk) for j in range(chunk)}
    assert len(written) == len(expected) and set(written) == expected


@pytest.mark.parametrize("chunk", [32, 64])
def test_gram_tiles_above_the_diagonal_are_always_masked(chunk):
    # gram_and_denominator skips acc[a][b] for b > a and the mask for b < a.
    row_tiles = chunk // GRID_SIDE
    for ty, tx in itertools.product(range(GRID_SIDE), repeat=2):
        for a, b in itertools.product(range(row_tiles), repeat=2):
            i, j = ty + GRID_SIDE * a, tx + GRID_SIDE * b
            if b > a:
                assert j > i
            if b < a:
                assert j < i
    # FMAs per feature: 10 of 16 at C = 64, 3 of 4 at C = 32.
    assert row_tiles * (row_tiles + 1) // 2 == {64: 10, 32: 3}[chunk]


@pytest.mark.parametrize("head_dim, num_planes, num_tables", list(all_shapes()))
def test_state_update_covers_each_state_element_once(head_dim, num_planes, num_tables):
    features = num_tables << num_planes
    col_tiles = head_dim // GRID_SIDE
    update_row_tiles = GRID_SIDE // col_tiles
    assert update_row_tiles * col_tiles == 16  # 16 accumulators per thread
    rows_per_pass = GRID_SIDE * update_row_tiles
    written = []
    for first_row in range(0, features, rows_per_pass):
        for tid in range(THREADS):
            ty, tx = tid // GRID_SIDE, tid % GRID_SIDE
            for a in range(update_row_tiles):
                s = first_row + ty + GRID_SIDE * a
                if s < features:
                    written += [(s, state_pos(tx + GRID_SIDE * b)) for b in range(col_tiles)]
    written += [(tid, head_dim) for tid in range(THREADS) if tid < features]  # A, in its own region
    expected = {(s, c) for s in range(features) for c in range(head_dim + 1)}
    assert len(written) == len(expected) and set(written) == expected


def run_sub_chunk(head_dim, num_planes, num_tables, rows_valid, rng):
    """One sub-chunk of output_pass_kernel at index level, in float64.

    Every region is a flat array filled with NaN, written and read only at the
    addresses the kernel uses, thread by thread, so a read of a slot nobody
    wrote shows up as NaN. Returns the inputs and what steps 3-6 produce.
    """
    chunk = sub_chunk(head_dim, num_planes)
    features, corners = num_tables << num_planes, 1 << num_planes
    row_tiles, col_tiles = chunk // GRID_SIDE, head_dim // GRID_SIDE
    ps, gs, vs = phi_stride(chunk), gram_stride(chunk), value_stride(head_dim)

    phi_q_in = rng.random((chunk, features))
    phi_k_in = rng.random((chunk, features))
    v_in = rng.standard_normal((chunk, head_dim))
    phi_k_in[rows_valid:] = 0.0
    v_in[rows_valid:] = 0.0
    b_in = rng.standard_normal((features, head_dim))
    a_in = rng.random(features) + 0.5

    phi = np.full(features * ps, np.nan)
    gram = np.full(chunk * gs, np.nan)
    inv_den = np.full(chunk, np.nan)
    x_v = np.full(chunk * vs, np.nan)
    state = np.full(features * head_dim, np.nan)
    state_a = np.full(features, np.nan)

    # Prologue and step 1 (V scatter of each 8-element segment).
    for s in range(features):
        for c in range(head_dim):
            state[s * head_dim + state_pos(c)] = b_in[s, c]
        state_a[s] = a_in[s]
    for row in range(chunk):
        for col in range(0, head_dim, 8):
            for e in range(8):
                x_v[row * vs + value_pos(head_dim, col) + col_tiles * e] = v_in[row, col + e]
    # Step 2: pair -> (side, table, token) as compute_features assigns them.
    pairs_per_side = chunk * num_tables
    for pair in range(2 * pairs_per_side):
        key_side = pair >= pairs_per_side
        within = pair - pairs_per_side if key_side else pair
        table, token = within // chunk, feature_token(chunk, within % chunk)
        source = phi_k_in if key_side else phi_q_in
        for corner in range(corners):
            s = table * corners + corner
            phi[s * ps + (chunk if key_side else 0) + token_pos(chunk, token)] = source[token, s]

    def load(array, start, count):
        return array[start:start + count]

    # Step 3.
    den_partial = np.zeros((THREADS, row_tiles))
    for tid in range(THREADS):
        ty, tx = grid(tid)
        acc = np.zeros((row_tiles, row_tiles))
        for s in range(features):
            acc += np.outer(load(phi, s * ps + row_tiles * ty, row_tiles),
                            load(phi, s * ps + chunk + row_tiles * tx, row_tiles))
        acc[np.triu_indices(row_tiles, 1)] = np.nan  # b > a is not computed
        for b in range(row_tiles):
            j = tx + GRID_SIDE * b
            column = np.array([0.0 if b > a else acc[a, b] if b < a or j <= ty + GRID_SIDE * a else 0.0
                               for a in range(row_tiles)])
            gram[j * gs + row_tiles * ty: j * gs + row_tiles * (ty + 1)] = column
            den_partial[tid] += column
        for s in range(tx, features, GRID_SIDE):
            den_partial[tid] += load(phi, s * ps + row_tiles * ty, row_tiles) * state_a[s]
    for ty in range(GRID_SIDE):
        den = den_partial[ty * GRID_SIDE:(ty + 1) * GRID_SIDE].sum(axis=0)  # the half-warp shuffle
        for a in range(row_tiles):
            inv_den[ty + GRID_SIDE * a] = 0.0 if den[a] == 0 else 1.0 / den[a]
    # Steps 4-5.
    num = np.full((chunk, head_dim), np.nan)
    for tid in range(THREADS):
        ty, tx = grid(tid)
        acc = np.zeros((row_tiles, col_tiles))
        for s in range(features):
            carried = np.concatenate([load(state, s * head_dim + STATE_GROUP * GRID_SIDE * g + STATE_GROUP * tx,
                                           STATE_GROUP) for g in range(col_tiles // STATE_GROUP)])
            acc += np.outer(load(phi, s * ps + row_tiles * ty, row_tiles), carried)
        for j in range(chunk):
            acc += np.outer(load(gram, j * gs + row_tiles * ty, row_tiles),
                            load(x_v, j * vs + col_tiles * tx, col_tiles))
        for a in range(row_tiles):
            for b in range(col_tiles):
                num[ty + GRID_SIDE * a, tx + GRID_SIDE * b] = acc[a, b]
    # Step 6.
    update_rows = GRID_SIDE // col_tiles
    new_state = state.copy()
    for first_row in range(0, features, GRID_SIDE * update_rows):
        for tid in range(THREADS):
            ty, tx = grid(tid)
            rows = [min(first_row + ty + GRID_SIDE * a, features - 1) for a in range(update_rows)]
            acc = np.zeros((update_rows, col_tiles))
            for jb in range(row_tiles):
                for jl in range(GRID_SIDE):
                    j = GRID_SIDE * jb + jl
                    weight = np.array([phi[s * ps + chunk + row_tiles * jl + jb] for s in rows])
                    acc += np.outer(weight, load(x_v, j * vs + col_tiles * tx, col_tiles))
            for a in range(update_rows):
                s = first_row + ty + GRID_SIDE * a
                if s < features:
                    for g in range(col_tiles // STATE_GROUP):
                        start = s * head_dim + STATE_GROUP * GRID_SIDE * g + STATE_GROUP * tx
                        new_state[start:start + STATE_GROUP] += acc[a, STATE_GROUP * g:STATE_GROUP * (g + 1)]
    new_state_a = state_a.copy()
    for s in range(features):
        new_state_a[s] += sum(phi[s * ps + chunk + token_pos(chunk, j)] for j in range(chunk))

    result = {
        "gram": np.array([[gram[j * gs + token_pos(chunk, i)] for j in range(chunk)] for i in range(chunk)]),
        "inv_den": inv_den,
        "num": num,
        "b": np.array([[new_state[s * head_dim + state_pos(c)] for c in range(head_dim)] for s in range(features)]),
        "a": new_state_a,
    }
    return (phi_q_in, phi_k_in, v_in, b_in, a_in), result


@pytest.mark.parametrize("head_dim, num_planes, num_tables, rows_valid",
                         [(64, 4, 4, 64), (64, 4, 4, 37), (64, 1, 1, 64), (64, 5, 3, 32), (64, 5, 4, 5),
                          (128, 4, 4, 32), (128, 2, 1, 17), (128, 5, 4, 32)])
def test_sub_chunk_through_the_layout_matches_the_formulas(head_dim, num_planes, num_tables, rows_valid):
    (phi_q, phi_k, v, b, a), result = run_sub_chunk(head_dim, num_planes, num_tables, rows_valid,
                                                    np.random.default_rng(head_dim * 100 + num_planes * 10 + num_tables))
    gram = np.tril(phi_q @ phi_k.T)
    den = phi_q @ a + gram.sum(axis=1)
    np.testing.assert_allclose(result["gram"], gram, rtol=1e-12, atol=0)
    np.testing.assert_allclose(result["inv_den"], 1.0 / den, rtol=1e-12, atol=0)
    np.testing.assert_allclose(result["num"], phi_q @ b + gram @ v, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result["b"], b + phi_k.T @ v, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result["a"], a + phi_k.sum(axis=0), rtol=1e-12, atol=0)


def default_tile_tokens(head_dim: int, num_planes: int, num_tables: int) -> int:
    """default_tile_tokens."""
    features = num_tables << num_planes
    tile = sub_chunk(head_dim, num_planes)
    while tile < MAX_AUTO_TILE_TOKENS and tile * 3 * head_dim < 5 * 16 * features * (head_dim + 1):
        tile *= 2
    return tile


def test_default_tile_lengths_match_the_plan():
    assert default_tile_tokens(64, 4, 4) == 2048    # config A
    assert default_tile_tokens(128, 5, 4) == 4096   # config B
    for head_dim, num_planes, num_tables in all_shapes():
        tile = default_tile_tokens(head_dim, num_planes, num_tables)
        assert tile % sub_chunk(head_dim, num_planes) == 0
        state_bytes_per_token = 16 * (num_tables << num_planes) * (head_dim + 1) / tile
        assert tile == MAX_AUTO_TILE_TOKENS or state_bytes_per_token <= 0.05 * 12 * head_dim


# ---------------------------------------------------------------------------
# v2b (race_causal_fwd_tc.cu)
# ---------------------------------------------------------------------------

FRAG = 16
SCRATCH_STRIDE = FRAG
GRAM_TILE_STRIDE = FRAG + 8
PORTABLE_SMEM_PER_SM = 100 * 1024
RESERVED_SMEM_PER_CTA = 1024
THREADS_PER_SM = 512


def round_up16(n: int) -> int:
    return (n + 15) & ~15


def align32(n: int) -> int:
    return (n + 31) & ~31


def tc_smem_layout(head_dim: int, num_planes: int, num_tables: int, chunk: int, warps: int,
                   emit_output: bool, precise_carry: bool = True) -> dict[str, tuple[int, int]]:
    """(byte offset, byte length) of each non-empty region, mirroring tc_smem_layout."""
    features_padded = round_up16(num_tables << num_planes)
    plane_rows_padded = round_up16(num_tables * num_planes)
    x_stride = max(head_dim, features_padded) + 8
    value_stride = head_dim + 8
    gram_tiles = (chunk // FRAG) * (chunk // FRAG + 1) // 2
    gram_bytes = gram_tiles * FRAG * GRAM_TILE_STRIDE * 2 if emit_output else 0
    sizes = [
        ("x_q", chunk * x_stride * 2 if emit_output else 0),
        ("x_k", chunk * x_stride * 2),
        ("x_v", chunk * value_stride * 2),
        ("planes_hi", plane_rows_padded * value_stride * 2),
        ("planes_lo", plane_rows_padded * value_stride * 2),
        ("gram_hi", gram_bytes),
        ("gram_lo", gram_bytes),
        ("carry_hi", head_dim * (features_padded + 8) * 2 if emit_output else 0),
        ("carry_lo", head_dim * (features_padded + 8) * 2 if emit_output and precise_carry else 0),
        ("mass", features_padded * 4),
        ("scratch", warps * FRAG * SCRATCH_STRIDE * 4),
    ]
    layout, cursor = {}, 0
    for name, size in sizes:
        if size:
            layout[name] = (cursor, size)
        cursor += align32(size)
    layout["total"] = (cursor, 0)
    return layout


def tc_smem_total(*args, **kwargs) -> int:
    return tc_smem_layout(*args, **kwargs)["total"][0]


def output_pass_launch(head_dim: int, num_planes: int) -> tuple[int, int]:
    """(warps, C), mirroring output_pass_launch."""
    two_ctas = PORTABLE_SMEM_PER_SM // 2 - RESERVED_SMEM_PER_CTA
    for chunk in (64, 32):
        if tc_smem_total(head_dim, num_planes, MAX_TABLES, chunk, 8, True) <= two_ctas:
            return 8, chunk
    fits_64 = tc_smem_total(head_dim, num_planes, MAX_TABLES, 64, 16, True) <= PORTABLE_SMEM_BYTES
    return 16, 64 if fits_64 else 32


def tile_sums_launch(head_dim: int, num_planes: int) -> tuple[int, int]:
    """(warps, C), mirroring tile_sums_launch."""
    state_tiles = round_up16(MAX_TABLES << num_planes) // FRAG * (head_dim // FRAG)
    return (8 if state_tiles <= 4 * 8 else 16), output_pass_launch(head_dim, num_planes)[1]


def all_tc_instantiations():
    """(D, P, L, C, warps, emit_output) of every compiled v2b kernel."""
    for head_dim, num_planes, num_tables in all_shapes():
        warps, chunk = output_pass_launch(head_dim, num_planes)
        yield head_dim, num_planes, num_tables, chunk, warps, True
        warps, chunk = tile_sums_launch(head_dim, num_planes)
        yield head_dim, num_planes, num_tables, chunk, warps, False


def test_tc_launch_shapes():
    for head_dim, num_planes in itertools.product(HEAD_DIMS, PLANE_COUNTS):
        warps, chunk = output_pass_launch(head_dim, num_planes)
        expected = (8, 32) if head_dim == 64 and num_planes <= 4 else (16, 32)
        assert (warps, chunk) == expected
        assert tile_sums_launch(head_dim, num_planes) == ((16, 32) if (head_dim, num_planes) == (128, 5) else (8, 32))
    # Config A: two output-pass CTAs share a 100 KiB SM; config B needs A100 or H100.
    assert tc_smem_total(64, 4, 4, 32, 8, True) == 49_920
    assert 2 * (49_920 + RESERVED_SMEM_PER_CTA) <= PORTABLE_SMEM_PER_SM
    assert tc_smem_total(128, 4, 4, 32, 16, True) == 92_928
    assert OPTIN_LIMITS["sm_89"] < tc_smem_total(128, 5, 4, 32, 16, True) <= OPTIN_LIMITS["sm_80"]


@pytest.mark.parametrize("head_dim, num_planes, num_tables, chunk, warps, emit",
                         list(all_tc_instantiations()))
def test_tc_smem_layout_is_aligned_disjoint_and_fits(head_dim, num_planes, num_tables, chunk, warps, emit):
    layout = tc_smem_layout(head_dim, num_planes, num_tables, chunk, warps, emit)
    total = layout.pop("total")[0]
    regions = sorted(layout.values())
    for (offset, length), (next_offset, _) in zip(regions[:-1], regions[1:], strict=True):
        assert offset % 32 == 0 and offset + length <= next_offset  # wmma fragment pointers
    assert total <= OPTIN_LIMITS["sm_80"]
    # Only d = 128, P = 5 with L >= 3 is too large for sm_86 / sm_89.
    too_big = emit and head_dim == 128 and num_planes == 5 and num_tables >= 3
    assert (total > OPTIN_LIMITS["sm_89"]) == too_big
    # The U tiles, fp32 [sides][C][LP16 + 4], fit in the scratch region.
    u_bytes = (2 if emit else 1) * chunk * (round_up16(num_tables * num_planes) + 4) * 4
    assert u_bytes <= layout["scratch"][1]


@pytest.mark.parametrize("head_dim, num_planes, num_tables", list(all_shapes()))
def test_tc_strides_are_wmma_legal_and_spread_over_banks(head_dim, num_planes, num_tables):
    features_padded = round_up16(num_tables << num_planes)
    chunk = output_pass_launch(head_dim, num_planes)[1]
    for stride in (max(head_dim, features_padded) + 8, head_dim + 8, features_padded + 8, GRAM_TILE_STRIDE):
        assert stride % 8 == 0  # ldm: a multiple of 16 bytes
        words = stride // 2
        assert words % 4 == 0 and (words // 4) % 2 == 1  # 8 rows hit 8 distinct 4-bank groups
        assert len({(row * words) % 32 // 4 for row in range(8)}) == 8
    assert SCRATCH_STRIDE % 4 == 0  # fp32 ldm: a multiple of 16 bytes


@pytest.mark.parametrize("head_dim, num_planes, num_tables, chunk, warps, emit",
                         list(all_tc_instantiations()))
def test_tc_row_staging_covers_each_vector_once(head_dim, num_planes, num_tables, chunk, warps, emit):
    threads = warps * WARP
    vectors_per_row = head_dim // 8
    vectors = chunk * vectors_per_row
    iters = -(-vectors // threads)
    seen = [(it * threads + tid) for it in range(iters) for tid in range(threads) if it * threads + tid < vectors]
    assert sorted(seen) == list(range(vectors))
    # A warp's vectors are consecutive: whole 128-byte row segments.
    assert all(v // vectors_per_row == (v - v % vectors_per_row) // vectors_per_row for v in seen)


@pytest.mark.parametrize("head_dim, num_planes, num_tables, chunk, warps, emit",
                         list(all_tc_instantiations()))
def test_tc_phi_pairs_cover_each_side_token_table_once(head_dim, num_planes, num_tables, chunk, warps, emit):
    threads = warps * WARP
    sides = 2 if emit else 1
    per_side = chunk * num_tables
    owners, by_warp = {}, {}
    for tid in range(threads):
        for pair in range(tid, sides * per_side, threads):
            side, table, token = pair // per_side, (pair - (pair // per_side) * per_side) // chunk, pair % chunk
            assert (side, table, token) not in owners
            owners[(side, table, token)] = tid
            by_warp.setdefault(pair // WARP, set()).add((side, table))
    assert len(owners) == sides * per_side
    assert all(len(pairs) == 1 for pairs in by_warp.values())  # one (side, table) per warp


def gram_tile_coords(t: int) -> tuple[int, int]:
    ti = 0
    while (ti + 1) * (ti + 2) // 2 <= t:
        ti += 1
    return ti, t - ti * (ti + 1) // 2


@pytest.mark.parametrize("chunk", [32, 64])
def test_tc_gram_tiles_cover_the_lower_triangle_once(chunk):
    row_tiles = chunk // FRAG
    tiles = [gram_tile_coords(t) for t in range(row_tiles * (row_tiles + 1) // 2)]
    assert sorted(tiles) == [(ti, tj) for ti in range(row_tiles) for tj in range(ti + 1)]


def output_row_tile(warp: int, round_index: int, warps: int, col_tiles: int) -> int:
    rows_per_round = warps // col_tiles
    ti = (warp + round_index * warps) // col_tiles
    first = round_index * rows_per_round
    return 2 * first + rows_per_round - 1 - ti if round_index % 2 == 1 else ti


@pytest.mark.parametrize("head_dim, chunk, warps", [(64, 32, 8), (64, 32, 16), (128, 32, 16), (64, 64, 8),
                                                    (128, 64, 16), (64, 64, 16)])
def test_tc_output_tiles_cover_each_tile_once_with_balanced_rounds(head_dim, chunk, warps):
    row_tiles, col_tiles = chunk // FRAG, head_dim // FRAG
    tiles = row_tiles * col_tiles
    rounds = -(-tiles // warps)
    assert rounds <= 2 and warps % col_tiles == 0 and (rounds == 1 or tiles % warps == 0)
    owners = {}
    intra_steps = {}
    for warp in range(min(warps, tiles)):
        for r in range(rounds):
            tile = (output_row_tile(warp, r, warps, col_tiles), warp % col_tiles)
            assert tile not in owners
            owners[tile] = warp
            intra_steps[warp] = intra_steps.get(warp, 0) + tile[0] + 1
    assert set(owners) == {(ti, tc) for ti in range(row_tiles) for tc in range(col_tiles)}
    if rounds == 2:  # every warp gets the same causal intra work
        assert len(set(intra_steps.values())) == 1


@pytest.mark.parametrize("head_dim, num_planes, num_tables, chunk, warps, emit",
                         list(all_tc_instantiations()))
def test_tc_state_tiles_and_mass_groups(head_dim, num_planes, num_tables, chunk, warps, emit):
    features_padded = round_up16(num_tables << num_planes)
    feature_tiles, col_tiles = features_padded // FRAG, head_dim // FRAG
    state_tiles = feature_tiles * col_tiles
    per_warp = -(-state_tiles // warps)
    owners = {}
    for warp in range(warps):
        for f in range(per_warp):
            idx = warp + f * warps
            if idx < state_tiles:
                fs, tc = idx // col_tiles, idx % col_tiles
                assert tc == warp % col_tiles  # a warp's tiles share one V fragment per step
                assert (fs, tc) not in owners
                owners[(fs, tc)] = warp
    assert len(owners) == state_tiles
    # 128 registers per thread: at most 4 resident state tiles (32 registers).
    assert per_warp <= 4
    # A update: groups of G consecutive lanes inside one warp, every feature once.
    threads = warps * WARP
    group = min(1 << ((threads // features_padded).bit_length() - 1), WARP)
    assert chunk % group == 0 and WARP % group == 0
    features = {tid // group for tid in range(threads) if tid // group < features_padded}
    assert features == set(range(features_padded))
    assert THREADS_PER_SM % threads == 0
