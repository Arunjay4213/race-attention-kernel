"""Host time per call of ops.race_attention for each way of passing beta.

The other benches time the GPU with CUDA events and pass a CUDA beta, so they
cannot see host-side stalls. Here each configuration runs a burst of calls
back to back with no synchronization in between, timed with
time.perf_counter, and one torch.cuda.synchronize at the end:
  - submit: wall time until the last call returns, per call. A call that
    synchronizes the stream waits for all earlier work here.
  - total: wall time including the final synchronize, per call.
When nothing synchronizes, submit stays well below total for GPU-bound sizes.

beta is passed as a Python float, a CPU fp32 tensor and a CUDA fp32 tensor,
for the forward only (under no_grad) and for forward + backward (gradients of
q, k, v through torch.autograd.grad).

Usage: python bench/bench_host.py [--bh 4] [--min-log2 10] [--max-log2 14] [--calls 1000]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench_forward import CONFIGS, HEAD_DIM  # noqa: E402
from ops import race_attention  # noqa: E402

WARMUP_CALLS = 10


def forward_only(q, k, v, W, beta, grad_o):
    with torch.no_grad():
        race_attention(q, k, v, W, beta)


def forward_backward(q, k, v, W, beta, grad_o):
    out = race_attention(q, k, v, W, beta)
    torch.autograd.grad(out, (q, k, v), grad_o)


def host_us(fn, calls: int, *args) -> tuple[float, float]:
    """(submit, total) wall time per call in microseconds."""
    for _ in range(WARMUP_CALLS):
        fn(*args)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(calls):
        fn(*args)
    submitted = time.perf_counter()
    torch.cuda.synchronize()
    finished = time.perf_counter()
    return (submitted - start) / calls * 1e6, (finished - start) / calls * 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bh", type=int, default=4, help="batch * heads")
    parser.add_argument("--min-log2", type=int, default=10)
    parser.add_argument("--max-log2", type=int, default=14)
    parser.add_argument("--calls", type=int, default=1000)
    args = parser.parse_args()

    print(f"device: {torch.cuda.get_device_name()}")
    print(f"d={HEAD_DIM}, B*H={args.bh}, {args.calls} calls per row, one synchronize at the end")
    header = (
        f"{'P':>2} {'L':>2} {'N':>6} {'pass':>8} {'beta':>6}"
        f" {'submit us':>10} {'total us':>10}"
    )
    print(header)
    print("-" * len(header))

    passes = {"fwd": forward_only, "fwd+bwd": forward_backward}
    gen = torch.Generator(device="cuda").manual_seed(0)
    for num_planes, num_tables in CONFIGS:
        W = torch.randn(num_tables, num_planes, HEAD_DIM, device="cuda", generator=gen)
        for log2_n in range(args.min_log2, args.max_log2 + 1):
            seq_len = 1 << log2_n
            shape = (1, args.bh, seq_len, HEAD_DIM)
            q, k, v, grad_o = (
                torch.randn(shape, device="cuda", generator=gen, dtype=torch.bfloat16)
                for _ in range(4)
            )
            q, k, v = (t.requires_grad_() for t in (q, k, v))
            betas = {
                "float": 1.0,
                "cpu": torch.tensor(1.0),
                "cuda": torch.tensor(1.0, device="cuda"),
            }
            for pass_name, fn in passes.items():
                for beta_name, beta in betas.items():
                    submit, total = host_us(fn, args.calls, q, k, v, W, beta, grad_o)
                    print(
                        f"{num_planes:>2} {num_tables:>2} {seq_len:>6} {pass_name:>8} "
                        f"{beta_name:>6} {submit:>10.1f} {total:>10.1f}"
                    )
            del q, k, v, grad_o
        print()


if __name__ == "__main__":
    main()
