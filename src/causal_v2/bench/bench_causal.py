"""Timing of the causal RACE v2 forward against the HBM roofline and the PyTorch chunked forward.

For each configuration and sequence length T (B * H = 8 streams):
  - the kernel (--variant v2a: fp32 CUDA cores, the default; v2b: bf16
    tensor cores): 5 warmup runs, then 20 timed runs with CUDA events; the
    median.
  - baseline: src/race_chunked.py chunked_forward (fp32, 4096-token chunks),
    1 warmup and 3 timed runs because it takes seconds at long T. It computes
    the repo's per-bucket normalization, not Algorithm 1, so it is a timing
    baseline only; its outputs are not compared.

Bytes per token per stream (plan section 9), the same for both variants:
  - model   = 12 d (K1 reads K and V; K3 reads Q, K, V and writes O; all bf16)
              + 16 S (d + 1) / T_blk (the tile state: K1 write, K2 read and
              write, K3 read, fp32)
  - minimum = 8 d (read Q, K, V once and write O once), the single-pass view
GB/s and % of peak use the model bytes; "min GB/s" uses the minimum bytes.
Peak memory is torch.cuda.max_memory_allocated over the timed runs,
including the inputs, so it states what a T-token forward needs.

--tile-tokens takes a comma list of tile lengths (0 is the automatic choice,
the default). Each (configuration, T) row is repeated for every length that
is a positive multiple of the variant's sub-chunk C and not longer than T
rounded up to C; T_blk shows the length used and a * marks the automatic one.
Several lengths are timed interleaved, one run of each in turn, so slow
clock or power drift during the runs affects all of them alike; the peak
memory of each is then taken over its warmup runs.

Usage: python bench/bench_causal.py [--variant v2a|v2b] [--min-log2 14] [--max-log2 21]
       [--baseline-max-log2 21] [--skip-baseline] [--tile-tokens 0,64,128]
"""
from __future__ import annotations

import argparse
import pathlib
import statistics
import sys

import torch

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))  # src/causal_v2
sys.path.insert(1, str(HERE.parents[2]))  # src
from build import load_extension  # noqa: E402
from race_baseline import BatchedACE  # noqa: E402
from race_chunked import chunked_forward  # noqa: E402

WARMUP_RUNS = 5
TIMED_RUNS = 20
BASELINE_WARMUP_RUNS = 1
BASELINE_TIMED_RUNS = 3
BASELINE_CHUNK = 4096
STREAMS = 8  # batch 1, 8 heads
CONFIGS = [(64, 4, 4), (128, 4, 4)]  # (d, P, L); the first is the benchmarked layer

# Peak HBM bandwidth in GB/s by device-name substring, first match wins
# (more specific names first, e.g. "L40S" before "L4").
PEAK_BANDWIDTH_GBPS = [
    ("H100 NVL", 3900.0),
    ("H100 PCIe", 2000.0),
    ("H100", 3350.0),
    ("H200", 4800.0),
    ("A100-SXM4-80GB", 2039.0),
    ("A100 80GB PCIe", 1935.0),
    ("A100", 1555.0),
    ("L40S", 864.0),
    ("L40", 864.0),
    ("L4", 300.0),
    ("A10G", 600.0),
]


def peak_bandwidth_gbps(device_name: str) -> float | None:
    for key, bandwidth in PEAK_BANDWIDTH_GBPS:
        if key in device_name:
            return bandwidth
    return None


def event_ms(fn) -> float:
    """Wall time of one fn() on the current stream, in milliseconds."""
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop)


def median_ms(fn, warmup: int, runs: int) -> float:
    """Median wall time of fn() on the current stream, in milliseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    return statistics.median(event_ms(fn) for _ in range(runs))


def model_bytes(seq_len: int, head_dim: int, num_planes: int, num_tables: int, tile_tokens: int) -> int:
    num_tiles = -(-seq_len // tile_tokens)
    features = num_tables << num_planes
    token_bytes = STREAMS * seq_len * 12 * head_dim
    state_bytes = STREAMS * num_tiles * 16 * features * (head_dim + 1)
    return token_bytes + state_bytes


def time_forward(race, q, k, v, W, beta, tensor_cores: bool, tile_tokens: list[int]) -> list[tuple[float, float]]:
    """(median ms, peak GiB) of the v2a (tensor_cores=False) or v2b forward for each tile length.

    With one length this is median_ms; with several, the timed runs take turns.
    """
    fns = [lambda tile=tile: race.forward(q, k, v, W, beta, tile_tokens=tile, tensor_cores=tensor_cores)
           for tile in tile_tokens]
    if not fns:
        return []
    if len(fns) == 1:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ms = median_ms(fns[0], WARMUP_RUNS, TIMED_RUNS)
        return [(ms, torch.cuda.max_memory_allocated() / 2**30)]

    peaks = []
    for fn in fns:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(WARMUP_RUNS):
            fn()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() / 2**30)
    times = [[] for _ in fns]
    for _ in range(TIMED_RUNS):
        for fn, fn_times in zip(fns, times):
            fn_times.append(event_ms(fn))
    return [(statistics.median(fn_times), peak) for fn_times, peak in zip(times, peaks)]


def time_baseline(q, k, v, W) -> tuple[float, float] | None:
    """(median ms, peak GiB) of the PyTorch chunked forward in fp32, or None on OOM."""
    num_tables, num_planes, head_dim = W.shape
    ace = BatchedACE(head_dim, num_planes, num_tables, 1, device="cuda")
    ace.planes_T = W.reshape(num_tables * num_planes, head_dim).T.contiguous()

    def to_repo(x: torch.Tensor) -> torch.Tensor:  # [B, H, T, d] bf16 -> [1, B, T, H, d] fp32
        return x.float().permute(0, 2, 1, 3).unsqueeze(0).contiguous()

    try:
        keys, values, queries = to_repo(k), to_repo(v), to_repo(q)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ms = median_ms(
            lambda: chunked_forward(ace, keys, values, queries, chunk=BASELINE_CHUNK),
            BASELINE_WARMUP_RUNS, BASELINE_TIMED_RUNS,
        )
        return ms, torch.cuda.max_memory_allocated() / 2**30
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        torch.cuda.empty_cache()


def parse_tile_tokens(text: str) -> list[int]:
    values = [int(part) for part in text.split(",") if part.strip()]
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError("expected a comma list of tile lengths >= 0")
    return values


def tiles_to_run(requested: list[int], auto: int, chunk: int, seq_len: int) -> list[tuple[int, bool]]:
    """(tile length, is the automatic choice) per requested length valid for this shape, without repeats."""
    tiles = []
    for value in requested:
        tile = auto if value == 0 else value
        if value != 0 and (tile % chunk or tile >= seq_len + chunk):
            continue
        if tile not in tiles:
            tiles.append(tile)
    return [(tile, tile == auto and 0 in requested) for tile in tiles]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=["v2a", "v2b"], default="v2a",
                        help="v2a: fp32 CUDA cores; v2b: bf16 tensor cores")
    parser.add_argument("--min-log2", type=int, default=14)
    parser.add_argument("--max-log2", type=int, default=21)
    parser.add_argument("--baseline-max-log2", type=int, default=21)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--tile-tokens", type=parse_tile_tokens, default=[0],
                        help="comma list of tile lengths to time, 0 = automatic (default: 0)")
    args = parser.parse_args()

    race = load_extension(verbose=False)
    tensor_cores = args.variant == "v2b"
    device_name = torch.cuda.get_device_name()
    peak = peak_bandwidth_gbps(device_name)
    print(f"device: {device_name}, peak HBM: {f'{peak:.0f} GB/s' if peak else 'unknown'}")
    carry = f" (precise carry: {race.precise_carry()})" if tensor_cores else ""
    print(f"B*H={STREAMS}; {args.variant}{carry} median of {TIMED_RUNS} after {WARMUP_RUNS} warmups; "
          f"baseline (race_chunked, fp32) median of {BASELINE_TIMED_RUNS} after {BASELINE_WARMUP_RUNS}")
    header = (f"{'d':>3} {'P':>2} {'L':>2} {'T':>8} {'T_blk':>5} {'ms':>9} {'Mtok/s':>8} {'GB/s':>7} "
              f"{'% peak':>7} {'min GB/s':>8} {'peak GiB':>8} {'base ms':>9} {'base GiB':>8} {'speedup':>8}")
    print(header)
    print("-" * len(header))

    gen = torch.Generator(device="cuda").manual_seed(0)
    for head_dim, num_planes, num_tables in CONFIGS:
        if not race.fits_on_device(head_dim, num_planes, num_tables, tensor_cores):
            print(f"{head_dim:>3} {num_planes:>2} {num_tables:>2}  does not fit this GPU's shared memory")
            continue
        W = torch.randn(num_tables, num_planes, head_dim, device="cuda", generator=gen)
        beta = torch.tensor(head_dim**-0.5, device="cuda")  # the repo's frozen beta
        for log2_t in range(args.min_log2, args.max_log2 + 1):
            seq_len = 1 << log2_t
            shape = (1, STREAMS, seq_len, head_dim)
            q, k, v = (torch.randn(shape, device="cuda", generator=gen, dtype=torch.bfloat16)
                       for _ in range(3))
            auto_tile = race.select_tile_tokens(STREAMS, seq_len, head_dim, num_planes, num_tables,
                                                tensor_cores)
            chunk = race.sub_chunk_tokens(head_dim, num_planes, tensor_cores)
            tiles = tiles_to_run(args.tile_tokens, auto_tile, chunk, seq_len)
            # Alone, the automatic choice runs with tile_tokens=0 as callers use it; next to
            # forced lengths it is forced too, so all of them pay the same host cost.
            timings = time_forward(race, q, k, v, W, beta, tensor_cores,
                                   [0 if is_auto and len(tiles) == 1 else tile for tile, is_auto in tiles])
            baseline = "skipped"
            if tiles and not args.skip_baseline and log2_t <= args.baseline_max_log2:
                result = time_baseline(q, k, v, W)
                baseline = "OOM" if result is None else result
            if not tiles:
                print(f"{head_dim:>3} {num_planes:>2} {num_tables:>2} {seq_len:>8}  no valid tile length "
                      f"(multiples of {chunk})")
            for (tile_tokens, is_auto), (ms, peak_gib) in zip(tiles, timings):
                bytes_model = model_bytes(seq_len, head_dim, num_planes, num_tables, tile_tokens)
                gbps = bytes_model / (ms * 1e-3) / 1e9
                min_gbps = STREAMS * seq_len * 8 * head_dim / (ms * 1e-3) / 1e9
                percent = f"{100 * gbps / peak:6.1f}%" if peak else "    n/a"
                if isinstance(baseline, tuple):
                    base_ms, base_gib = baseline
                    base_cols = f"{base_ms:>9.2f} {base_gib:>8.2f} {base_ms / ms:>7.1f}x"
                else:
                    base_cols = f"{baseline:>9} {'':>8} {'':>8}"
                tile_col = f"{tile_tokens}*" if is_auto and args.tile_tokens != [0] else str(tile_tokens)
                print(f"{head_dim:>3} {num_planes:>2} {num_tables:>2} {seq_len:>8} {tile_col:>5} {ms:>9.3f} "
                      f"{STREAMS * seq_len / ms / 1e3:>8.1f} {gbps:>7.1f} {percent:>7} {min_gbps:>8.1f} "
                      f"{peak_gib:>8.2f} {base_cols}")
            del q, k, v
            torch.cuda.empty_cache()
        print()


if __name__ == "__main__":
    main()
