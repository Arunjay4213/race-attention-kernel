# Causal forward + backward: ours vs the authors' kernels (L4, 2026-12-09)

OURS: github.com/Arunjay4213/race-attention-kernel, branch `causal-backward` (the v2a causal backward, `src/causal_v2/ops.py`).
UPSTREAM: github.com/sahiljoshi515/RACE_Attention, `main` at 8721998, `scaling/race_causal_cuda.py` (`RaceCausalCuda` and `RaceCausalFn`, forward `race_fused_fwd` and backward `race_backward`).
GPU: thyroaid-gpu, one NVIDIA L4 (sm_89, 24 GB, driver 595.91.07), torch 2.11.0+cu128, nvcc 12.8, nothing else on the GPU.
Run on the evening of 2026-12-09, US Central; the whole benchmark took about 8 minutes of GPU time.
Raw output: `benchmarks/upstream_2026-12-09/raw_bwd/` (one JSON line per T, with every round and the memory numbers).

## The two sides compute different functions

Ours is the exact gradient of global normalization, Oᵢ = (Φ_Q,i·Bᵢ)/(Φ_Q,i·Aᵢ), with no eps.
Upstream is the gradient of per-bucket normalization, out = ∑ₛ pqₛ·Bₛ/(Aₛ + eps), with eps = 1e-6 (details and the measured size of the difference in `benchmarks/l4_vs_upstream.md`, "Correctness").
So these are timings of two different training steps on the same inputs, not of two implementations of one function.
They do the same amount of hashing, the same causal prefix structure and the same shapes, which is why the comparison is still useful.

Other differences that affect the numbers:

- Ours reads bf16 Q, K, V and dO and returns bf16 dq, dk, dv plus an fp32 dβ; upstream runs in fp32 throughout (its model casts to fp32 before the kernel, `chat/nanochat/gpt.py:134-136`).
- Ours hashes inside the kernels; upstream's `RaceCausalCuda` runs a PyTorch soft hash (`soft_hash_probs`) that writes fp32 probabilities [N, T, S] and differentiates through it with autograd.
- Ours also returns dβ (β is a learnable scalar); upstream has no β in the causal path.
- Ours is bitwise deterministic; upstream's forward readout uses `atomicAdd` and is not.

## Method

- Scripts: `benchmarks/upstream_2026-12-09/bench.py` in `fwdbwd` mode, extended with two methods for ours and with the shape set from the environment (`RACE_P`, `RACE_L`, `RACE_B`, `RACE_H`); `common.py` gained `load_ours_causal_ops` and `RACE_OURS` (here `~/race-bwd`).
- Ours v2a = `ops.race_causal_attention(q, k, v, W, beta)` then `.backward(dO)`, with q, k, v and β requiring grad.
  Ours v2b = the same with `tensor_cores=True`: the v2b forward, plus one v2a K1 + K2 pass to save the fp32 workspace, then the same v2a backward.
- Up e2e = `RaceCausalCuda.forward(Q, K, V)` then `.backward(dO)` with Q, K, V fp32 requiring grad (soft hash + kernels + autograd through the soft hash), what their nanochat model runs.
- Up kernel = `RaceCausalFn.apply(probsK, probsQ, V2, 1e-6)` then `.backward(dO)`, with the probabilities precomputed and requiring grad (kernels only).
- Up cumsum = `RaceCumsumCausal`, the old PyTorch path, for reference.
- Same inputs as `l4_vs_upstream.md`: upstream's planes with seed 0, our W = the same planes reshaped to [L, P, d], β = 1/√d (upstream's fixed value), randn Q, K, V rounded to bf16 (ours gets them as bf16, upstream as fp32 holding the same values), M = 1.
- Timing: per shape, 3 interleaved rounds; in each round every method builds its own inputs (untimed), warms up twice, then runs n timed calls with CUDA events (n = 400 ms / first call, clamped to 3-20; 1 call above 2 s).
  Reported value = median of the three round medians; "spread" = (max - min) / median across rounds.
- Peak memory: inputs held + the extra `torch.cuda.max_memory_allocated` during the timed calls (activations saved for backward, workspace, gradients, intermediates), in MiB.
- Upstream picks its own chunk with `fwd_chunk(T)`; ours picks its own tile length.

## Verdict

- Training shape (d = 128, P = 3, L = 3, H = 6, T = 2048): ours fwd+bwd is 11.3x faster than `RaceCausalCuda` at batch 1, 6.7x at batch 8 and 7.2x at batch 32.
  Against their kernels alone (probabilities given, so without the soft hash) it is 10.0x, 6.2x and 6.5x.
- Long sequences (d = 64, B·H = 8, P = L = 4): ours is 8.5-11.5x faster up to T = 2^17 and 15-17x faster at 2^18 and 2^19; at 2^20 upstream's pipeline runs out of memory and its kernels alone are 19x slower than ours.
- Memory: at long T ours needs about 40% of upstream's kernel-only peak and 30% of its end-to-end peak (2^19: 4209 MiB vs 10264 MiB kernel-only vs 13848 MiB end-to-end); at the training shape ours uses about the same as upstream's kernel path at batch 1 (49 vs 48 MiB) and 80% of it at batch 32 (805 vs 1005 MiB), and about 55% of its end-to-end path at batch 8 and 32.
- v2b helps little here: the backward is v2a in both, and it is about 3/4 of the step (fwd+bwd 21.7 ms vs v2a forward alone about 4.3 ms at 2^16 in a separate smoke run), so v2b saves 3-6% at d = 64 and nothing at the training shape.

## Training shape: d = 128, P = 3, L = 3, H = 6, T = 2048

| batch | ours v2a ms | ours v2b ms | up RaceCausalCuda ms (from Q, K, V) | up RaceCausalFn ms (probs given) | up cumsum ms | up e2e / ours v2a | up kernel / ours v2a | max round spread |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.51 | 0.51 | 5.73 | 5.08 | 22.3 | 11.3x | 10.0x | 0.026 |
| 8 | 4.47 | 4.26 | 30.2 | 27.7 | 169.7 | 6.7x | 6.2x | 0.248 |
| 32 | 16.9 | 17.2 | 121.3 | 110.0 | OOM | 7.2x | 6.5x | 0.077 |

The 0.248 spread at batch 8 is ours v2a (round medians 3.42, 4.53 and 4.47 ms; one round was faster, not slower); the v2b column, which runs the same backward, had a spread of 0.022 at 4.26 ms, so the reported median is representative.

Peak memory, MiB: inputs held + extra peak during the step

| batch | ours v2a | ours v2b | up e2e (inputs = Q, K, V fp32) | up kernel (inputs = probsK, probsQ, V fp32) | up cumsum |
|---|---|---|---|---|---|
| 1 | 28 + 21 | 28 + 21 | 40 + 27 | 31 + 17 | 40 + 875 |
| 8 | 112 + 115 | 112 + 115 | 208 + 206 | 130 + 133 | 208 + 7003 |
| 32 | 400 + 405 | 400 + 405 | 784 + 824 | 472 + 533 | OOM |

The ratio is largest at batch 1 because upstream's step does not shrink with the batch: 5.73 ms for 1/8 of the work it does in 30.2 ms at batch 8, so most of its batch-1 time is per-call cost that does not depend on the work.
Ours scales close to linearly (0.51, 4.47, 16.9 ms); its tile length is 32, 128 and 512 tokens at batch 1, 8 and 32, which gives 384, 768 and 768 walk CTAs on the L4's 58 SMs.
At batch 8 and 32 the ratio settles near 7x.

## Long sequences: d = 64, B·H = 8, P = 4, L = 4

| T | ours v2a ms | ours v2b ms | up RaceCausalCuda ms (from Q, K, V) | up RaceCausalFn ms (probs given) | up cumsum ms | up e2e / ours v2a | up kernel / ours v2a | max round spread |
|---|---|---|---|---|---|---|---|---|
| 2^12 | 1.23 | 1.19 | 14.1 | 14.0 | 75.3 | 11.5x | 11.4x | 0.007 |
| 2^13 | 2.47 | 2.27 | 23.8 | 22.0 | 152.9 | 9.6x | 8.9x | 0.031 |
| 2^14 | 5.56 | 5.08 | 47.0 | 43.0 | 310.4 | 8.5x | 7.7x | 0.022 |
| 2^15 | 11.4 | 10.5 | 98.9 | 90.0 | OOM | 8.6x | 7.9x | 0.062 |
| 2^16 | 21.7 | 20.6 | 206.0 | 191.2 | OOM | 9.5x | 8.8x | 0.030 |
| 2^17 | 41.6 | 40.1 | 460.1 | 478.1 | OOM | 11.1x | 11.5x | 0.038 |
| 2^18 | 84.6 | 81.6 | 1318.6 | 1225.4 | OOM | 15.6x | 14.5x | 0.048 |
| 2^19 | 173.2 | 163.8 | 2992.1 | 2886.0 | OOM | 17.3x | 16.7x | 0.044 |
| 2^20 | 344.7 | 332.5 | OOM | 6540.2 | OOM | - | 19.0x | 0.025 |

Peak memory, MiB: inputs held + extra peak during the step

| T | ours v2a | ours v2b | up e2e (inputs = Q, K, V fp32) | up kernel (inputs = probsK, probsQ, V fp32) | up cumsum |
|---|---|---|---|---|---|
| 2^12 | 32 + 24 | 32 + 24 | 48 + 76 | 48 + 48 | 48 + 3116 |
| 2^13 | 48 + 41 | 48 + 41 | 80 + 153 | 80 + 97 | 80 + 6232 |
| 2^14 | 80 + 73 | 80 + 73 | 144 + 306 | 144 + 194 | 144 + 12464 |
| 2^15 | 144 + 138 | 144 + 138 | 272 + 612 | 272 + 388 | OOM |
| 2^16 | 272 + 268 | 272 + 268 | 528 + 1224 | 528 + 776 | OOM |
| 2^17 | 528 + 536 | 528 + 536 | 1040 + 2440 | 1040 + 1544 | OOM |
| 2^18 | 1040 + 1073 | 1040 + 1073 | 2064 + 4872 | 2064 + 3080 | OOM |
| 2^19 | 2064 + 2145 | 2064 + 2145 | 4112 + 9736 | 4112 + 6152 | OOM |
| 2^20 | 4112 + 4290 | 4112 + 4290 | OOM | 8208 + 12296 | OOM |

Ours scales linearly in T (2.0x per doubling from 2^14 on); upstream grows faster than linearly (2.2-2.9x per doubling from 2^16), as its forward did in `l4_vs_upstream.md`.
Ours' extra memory is the bf16 output and the three bf16 gradients (8 bytes per element), the saved workspace, the per-token weights and the suffix workspace; nothing O(T·S) is stored.

## Consistency with the earlier run

The upstream numbers repeat the fwd+bwd table of `l4_vs_upstream.md` on the same VM type within a few percent (up e2e 14.1 vs 14.4 ms at 2^12, 206.0 vs 217.5 ms at 2^16, 2992 vs 3095 ms at 2^19; up kernel 6540 vs 6803 ms at 2^20), and the memory columns are identical.

## What this does not show

- It does not compare the same function, as stated above.
- It does not compare accuracy: ours is checked against an fp64 reference of its own math in `src/causal_v2/tests/test_backward_cuda.py` (largest errors about one bf16 rounding, 3.6-3.8e-3 relative to the largest gradient entry); upstream's backward was not checked here.
- It measures one GPU (L4, 99 KiB of shared memory per block).
  The backward does not run on 99 KiB GPUs for d = 128 with P = 4, L = 4 (it needs 114 KiB); the table is in `src/causal_v2/README.md`.
