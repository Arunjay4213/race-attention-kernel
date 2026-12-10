# RACE attention: our kernels vs the authors' repo today (L4, 2026-12-09)

Update: our causal backward now exists; for the backward and the forward + backward comparison see `benchmarks/l4_causal_backward.md` (the body below is the record as of its date).

OURS: github.com/Arunjay4213/race-attention-kernel, branch `optimize-2026-12` at 5bb2298 (PR #1, not merged).
UPSTREAM: github.com/sahiljoshi515/RACE_Attention, `main` at 8721998 (includes PR #4, the CUDA kernels, merged 2026-06-24).
GPU: thyroaid-gpu, one NVIDIA L4 (sm_89, 24 GB), torch 2.11.0+cu128, nvcc 12.8, nothing else on the GPU.
VM ran from 14:08 to 14:23 US Central (about 15 GPU minutes, including builds).

## Verdict

- Speed: ours is much faster than upstream's new CUDA kernel at every length and both head sizes.
  Causal forward, d = 64: ours v2b (tensor cores) is 7.9x faster than upstream `race_fused_fwd` at T = 2^12, 12-14x through 2^17, 20x at 2^18, 32x at 2^19, 38x at 2^20 and 43x at 2^21.
  Ours v2a (fp32 cores) is 3.9x to 13.7x faster.
  Counting what upstream's model actually runs (`RaceCausalCuda`: PyTorch soft-hash plus the kernel), v2b is 11-44x faster.
  d = 128 is the same picture: v2b 10-36x faster than their kernel.
- Memory: ours needs bf16 Q, K, V plus an output and a 130 MiB-class workspace; upstream needs fp32 probsK, probsQ [N, T, 64] plus fp32 V and an fp32 output.
  On 24 GB upstream's pipeline runs out of memory at T = 2^21 (d = 64) and 2^20 (d = 128); ours runs both.
- Same math? No. Both hash the same way, but they normalize differently.
  Upstream computes per-bucket normalization, out = ∑ₛ pqₛ · Bₛ / (Aₛ + eps) (`kernels/gpu/forward_kernel.cu:97`, spec `scaling/race_common.py:84-87`, `misc/race.py:108-110`).
  Ours computes global normalization, O = (Φ_Q · B) / (Φ_Q · A) with no eps (`src/causal_v2/kernels/race_causal_fwd.cu:20-22`, `:621`).
  Upstream's output is therefore about L = 4 times ours (measured ratio 4.0000), and after dividing by L the two still differ by a β-dependent amount (0.2% RMS at upstream's fixed β = 1/√d, 15% at β = 1, 48% at β = 8).
  With identical planes, corner order and β, our fp64 per-bucket reference matches upstream's fp64 cumsum spec to 3e-16, so the hashing is identical and the difference is only the normalization.
- What ours lacks: a causal backward.
  OURS has no causal backward at all: `src/causal_v2` is forward only ("Forward only: the binding is not an autograd function", `src/causal_v2/README.md`), and there is no backward kernel or autograd wrapper under `src/causal_v2`.
  Upstream has one: `race_backward` in `kernels/gpu/backward_kernels.cu` wrapped by `RaceCausalFn` (`scaling/race_causal_cuda.py`), and it is what their nanochat training uses (`chat/nanochat/gpt.py:133-141`).
  So for causal training, upstream works today and ours does not.
  Ours also has no per-bucket (the authors' trained checkpoints) variant; the design doc calls it a possible later "v2c".

## Method

- Both repos cloned fresh on the VM into `~/race-cmp/{ours,up}`; neither was modified.
- Upstream build: `kernels/gpu/race_cuda_build.py` hard-codes `-gencode=arch=compute_90,code=sm_90` (Hopper only, `race_cuda_build.py:20,30`), which cannot run on the L4.
  I compiled the same three sources with the same flags (`-O3`, no fast math) except `-gencode=arch=compute_89,code=sm_89` (`scripts/common.py:load_up`), and pointed their `race_causal_cuda._EXT` at that build so their `RaceCausalFn` and `RaceCausalCuda` run unchanged.
- Ours: the repo's own `build.py` (sm_80/86/89/90).
- Shared inputs: planes = `race_common.build_planes_protos(d, K=4, L=4, M=1, seed=0)`; our W [L, P, d] = `planes_T.T.reshape(L, K, d)` (both are `randn(L, K, d)`); β = 1/√d because upstream divides tanh by √d (`race_common.py:68`).
  Corner order matches (`itertools.product([-1, 1])` in both).
  Q, K, V are randn rounded to bf16; ours gets them as bf16, upstream as fp32 holding the same values (their model casts to fp32 before the kernel, `gpt.py:134-136`).
- Config: M = 1, B = 1, H = 8 (N = 8 streams), K = P = 4, L = 4 (S = 64 buckets), d = 64 and 128.
- Timing (`scripts/bench.py`): per T, 3 interleaved rounds; in each round every method builds its own inputs (untimed), warms up twice, then runs n timed calls with CUDA events (n = 400 ms / first-call time, clamped to 3-20; 1 call if a call takes over 2 s).
  Reported value = median of the three round medians; "spread" = (max - min) / median across rounds.
  Upstream uses its own `fwd_chunk(T)` heuristic (`race_causal_cuda.py:33-45`).
- Methods: "up kernel" = `race_fused_fwd(probsK, probsQ, V2, 1e-6, fwd_chunk(T))` with the probabilities precomputed (kernel only).
  "up e2e" = `RaceCausalCuda.forward(Q, K, V)` = their PyTorch `soft_hash_probs` + the kernel, what `gpt.py` runs; this is the like-for-like comparison with ours, which hashes inside the kernel.
  "up cumsum" = `RaceCumsumCausal` (`scaling/race_torch_cumsum.py`), the old PyTorch path.
- Peak memory: `torch.cuda.max_memory_allocated` during the timed calls minus what was allocated before them ("extra"), plus the inputs held, in MiB.
- Correctness (`scripts/correctness.py`): fp64 references.
  Upstream's spec is `race_prefix_ref` on fp64 probabilities (their `soft_hash_probs` forces the softmax to fp32 at `race_common.py:71-72`, so the fp64 probabilities use the same formula in fp64).
  At T ≤ 8192 that spec is used directly; at T = 2^16 and 2^18 (where it would need tens of GB) I used our blocked fp64 `race_causal_perbucket_reference`, which matches the spec to 3e-16 at the smaller T.
  Ours is checked against our fp64 global reference `race_causal_reference`, which matches the global normalization computed from upstream's own fp64 probabilities to 2e-16.

## Correctness

| d | T | fwd_chunk | bridge: our per-bucket fp64 ref vs up cumsum fp64 ref (max abs) | up kernel vs up fp64 ref (max abs / rel max / rel RMS) | up kernel run-to-run max abs | ours v2a vs global fp64 ref (max abs / rel max / rel RMS) | ours v2b vs global fp64 ref | ours v2a vs up ref (rel RMS) | ours v2a vs up ref / L (rel max / rel RMS) | fp64 global ref vs fp64 up ref / L (rel RMS) | mean abs ratio up ref / global ref |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 1024 | 1024 | 3.3e-16 | 3.67e-06 / 2.48e-07 / 1.40e-07 | 2.9e-06 | 5.89e-03 / 1.59e-03 / 1.55e-03 | 5.89e-03 / 1.59e-03 / 1.58e-03 | 0.750 | 2.25e-03 / 2.74e-03 | 2.26e-03 | 3.9999 |
| 64 | 8192 | 2048 | 3.3e-16 | 2.81e-06 / 1.90e-07 / 3.07e-07 | 1.9e-06 | 6.31e-03 / 1.71e-03 / 1.57e-03 | 6.31e-03 / 1.71e-03 / 1.59e-03 | 0.750 | 2.63e-03 / 2.59e-03 | 2.06e-03 | 4.0000 |
| 128 | 4096 | 4096 | 2.6e-09 | 3.83e-06 / 2.59e-07 / 3.41e-07 | 3.8e-06 | 5.30e-03 / 1.44e-03 / 1.57e-03 | 5.30e-03 / 1.44e-03 / 1.60e-03 | 0.750 | 1.91e-03 / 1.92e-03 | 1.11e-03 | 3.9999 |
| 64 | 65536 | 2048 | n/a (ref = our blocked per-bucket fp64) | 2.93e-06 / 2.37e-07 / 4.16e-07 | 1.9e-06 | 3.91e-03 / 1.26e-03 / 1.58e-03 | 3.91e-03 / 1.26e-03 / 1.61e-03 | 0.750 | 2.80e-03 / 2.45e-03 | 1.86e-03 | 4.0000 |
| 64 | 262144 | 8192 | n/a (ref = our blocked per-bucket fp64) | 4.79e-06 / 3.64e-07 / 2.58e-06 | 9.5e-07 | 3.89e-03 / 1.18e-03 / 1.60e-03 | 4.03e-03 / 1.22e-03 / 1.64e-03 | 0.750 | 4.30e-03 / 2.46e-03 | 1.86e-03 | 4.0000 |
Notes:
- Rel max = max abs error / max |ref|; rel RMS = RMS error / RMS ref.
- d = 128 bridge is 2.6e-9 instead of 1e-16 because β = 1/√128 is not exact in fp32 (the β tensor was fp32), so the two references used slightly different β; d = 64 (β = 1/8, exact) gives 3e-16.
- Upstream kernel: fp32 error about 2-4e-7 relative, as their comment claims ("Numerically matches the PyTorch cumsum reference to fp32 precision", `forward_kernel.cu:15`).
  It is not deterministic: the readout does `atomicAdd(&out[t, d], ...)` from 64 bucket blocks (`forward_kernel.cu:97`), and two identical calls differed by up to 3.8e-6.
  Ours is bitwise reproducible (fixed-order scan, no atomics, per our README).
- Ours: bf16 output, error at the bf16 output rounding level (rel 1.2-1.7e-3, about one bf16 ulp of the output; v2a and v2b equal at the max).
  So ours is about 4000x less precise than upstream in absolute terms, because it reads bf16 inputs and writes bf16 outputs, while upstream is fp32 end to end.
  That is a design difference, not a bug: upstream's model casts the fp32 result back to bf16 anyway (`gpt.py:142`).
- The math difference, measured in fp64 on the same inputs (`scripts/beta_gap.py`, d = 64, T = 2048, our references; per-bucket output divided by L):

| β | rel RMS gap, global vs per-bucket / L | rel max gap |
|---|---|---|
| 0.125 (= 1/√64, upstream's fixed value) | 0.0022 | 0.0034 |
| 0.5 | 0.033 | 0.056 |
| 1 | 0.147 | 0.388 |
| 2 | 0.331 | 0.691 |
| 4 | 0.427 | 0.745 |
| 8 | 0.481 | 0.852 |

  At upstream's β = 1/√d with random unit-scale inputs the soft hash is close to uniform, so the two forms nearly agree after the factor L.
  As the hash sharpens they diverge, so a model trained with one cannot be run with the other.
  Upstream's non-causal path uses yet another temperature (`scale = exp(logit_temp)`, 1 at init, so β = 1, `scaling/benchmark_time.py`); there ours vs theirs / L differed by 8.2% max relative at N = 4096, consistent with the β = 1 row.
- Other math details: upstream adds eps = 1e-6 inside every bucket denominator (`forward_kernel.cu:97`); ours has no eps and returns a 0 row if Den underflows.
  Upstream averages M ensembles at the end (`race_causal_cuda.py:101`); ours has no M (M = 1 here, so no effect).
  Upstream's planes are fixed and there is no β argument in the causal path; ours takes β at run time (a learnable β in the non-causal autograd path).

## Speed and memory: causal forward, d = 64 (B·H = 8, P = 4, L = 4)

| T | ours v2a ms | ours v2b ms | up race_fused_fwd ms (probs given) | up RaceCausalCuda ms (soft-hash + kernel) | up cumsum ms | up kernel / v2b | up e2e / v2b | up e2e / v2a | max round spread |
|---|---|---|---|---|---|---|---|---|---|
| 2^12 | 0.315 | 0.156 | 1.227 | 1.728 | 14.9 | 7.9x | 11.1x | 5.5x | 0.018 |
| 2^13 | 0.575 | 0.223 | 2.792 | 3.609 | 31.4 | 12.5x | 16.2x | 6.3x | 0.022 |
| 2^14 | 1.144 | 0.465 | 6.135 | 7.728 | 63.3 | 13.2x | 16.6x | 6.8x | 0.017 |
| 2^15 | 2.634 | 1.117 | 12.4 | 15.8 | 127.5 | 11.1x | 14.1x | 6.0x | 0.163 |
| 2^16 | 6.025 | 2.155 | 26.0 | 33.2 | 256.9 | 12.1x | 15.4x | 5.5x | 0.188 |
| 2^17 | 11.7 | 4.165 | 58.6 | 71.2 | OOM | 14.1x | 17.1x | 6.1x | 0.104 |
| 2^18 | 22.1 | 7.992 | 157.9 | 188.2 | OOM | 19.8x | 23.5x | 8.5x | 0.091 |
| 2^19 | 44.2 | 16.1 | 509.1 | 538.3 | OOM | 31.7x | 33.5x | 12.2x | 0.142 |
| 2^20 | 89.3 | 31.8 | 1222.6 | 1407.5 | OOM | 38.5x | 44.3x | 15.8x | 0.019 |
| 2^21 | 185.8 | 63.5 | OOM | OOM | OOM | - | - | - | 0.024 |

Peak memory, MiB: inputs held + extra peak during the call (workspace, intermediates, output)

| T | ours v2a | ours v2b | up kernel (inputs = probsK, probsQ, V fp32) | up e2e (inputs = Q, K, V fp32) | up cumsum |
|---|---|---|---|---|---|
| 2^12 | 20 + 8 | 20 + 12 | 32 + 8 | 32 + 36 | 32 + 1056 |
| 2^13 | 32 + 12 | 32 + 16 | 56 + 17 | 56 + 72 | 56 + 2112 |
| 2^14 | 56 + 20 | 56 + 24 | 104 + 33 | 104 + 144 | 104 + 4224 |
| 2^15 | 104 + 36 | 104 + 40 | 200 + 66 | 200 + 288 | 200 + 8448 |
| 2^16 | 200 + 68 | 200 + 72 | 392 + 132 | 392 + 576 | 392 + 16896 |
| 2^17 | 392 + 136 | 392 + 136 | 776 + 260 | 776 + 1152 | OOM |
| 2^18 | 776 + 272 | 776 + 272 | 1544 + 516 | 1544 + 2304 | OOM |
| 2^19 | 1544 + 545 | 1544 + 545 | 3080 + 1028 | 3080 + 4608 | OOM |
| 2^20 | 3080 + 1089 | 3080 + 1089 | 6152 + 2052 | 6152 + 9216 | OOM |
| 2^21 | 6152 + 2178 | 6152 + 2178 | OOM | OOM | OOM |

At T = 2^21 upstream's pipeline runs out of memory inside `soft_hash_probs` (fp32 Q, K, V plus fp32 logits and probabilities exceed 24 GB).
Run separately with the probabilities built one head at a time (`scripts/up_2p21.py`), the kernel alone takes 2745 ms (5 runs, 2703-2879 ms, chunk 65536) with 12296 MiB of inputs and 4100 MiB extra: 43x slower than v2b (63.5 ms) and 14.8x slower than v2a (185.8 ms).

## Speed and memory: causal forward, d = 128

| T | ours v2a ms | ours v2b ms | up race_fused_fwd ms (probs given) | up RaceCausalCuda ms (soft-hash + kernel) | up cumsum ms | up kernel / v2b | up e2e / v2b | up e2e / v2a | max round spread |
|---|---|---|---|---|---|---|---|---|---|
| 2^12 | 0.465 | 0.244 | 2.397 | 2.779 | 28.8 | 9.8x | 11.4x | 6.0x | 0.067 |
| 2^13 | 0.953 | 0.492 | 5.734 | 6.995 | 59.5 | 11.7x | 14.2x | 7.3x | 0.052 |
| 2^14 | 2.121 | 1.148 | 12.0 | 14.3 | 119.6 | 10.5x | 12.4x | 6.7x | 0.159 |
| 2^15 | 5.062 | 2.257 | 24.7 | 29.4 | 240.1 | 10.9x | 13.0x | 5.8x | 0.251 |
| 2^16 | 10.0 | 4.474 | 56.8 | 66.3 | OOM | 12.7x | 14.8x | 6.6x | 0.051 |
| 2^17 | 18.3 | 8.295 | 145.7 | 152.0 | OOM | 17.6x | 18.3x | 8.3x | 0.124 |
| 2^18 | 36.6 | 16.7 | 321.2 | 375.6 | OOM | 19.3x | 22.6x | 10.3x | 0.098 |
| 2^19 | 74.2 | 33.1 | 1174.8 | 1288.2 | OOM | 35.5x | 38.9x | 17.4x | 0.086 |
| 2^20 | 147.2 | 64.7 | OOM | OOM | OOM | - | - | - | 0.029 |

Peak memory, MiB: inputs held + extra peak during the call (workspace, intermediates, output)

| T | ours v2a | ours v2b | up kernel (inputs = probsK, probsQ, V fp32) | up e2e (inputs = Q, K, V fp32) | up cumsum |
|---|---|---|---|---|---|
| 2^12 | 32 + 16 | 32 + 16 | 40 + 16 | 56 + 48 | 56 + 2088 |
| 2^13 | 56 + 24 | 56 + 24 | 72 + 33 | 104 + 96 | 104 + 4176 |
| 2^14 | 104 + 40 | 104 + 40 | 136 + 66 | 200 + 192 | 200 + 8352 |
| 2^15 | 200 + 72 | 200 + 72 | 264 + 132 | 392 + 384 | 392 + 16704 |
| 2^16 | 392 + 136 | 392 + 136 | 520 + 264 | 776 + 768 | OOM |
| 2^17 | 776 + 272 | 776 + 272 | 1032 + 520 | 1544 + 1536 | OOM |
| 2^18 | 1544 + 544 | 1544 + 544 | 2056 + 1032 | 3080 + 3072 | OOM |
| 2^19 | 3080 + 1089 | 3080 + 1089 | 4104 + 2056 | 6152 + 6144 | OOM |
| 2^20 | 6152 + 2177 | 6152 + 2177 | OOM | OOM | OOM |

## Causal forward + backward (training step), d = 64

Ours: not available (no causal backward). Upstream only:

| T | up RaceCausalCuda fwd+bwd ms (from Q, K, V) | up RaceCausalFn fwd+bwd ms (probs given) | up cumsum fwd+bwd ms | extra peak MiB (e2e / kernel / cumsum) |
|---|---|---|---|---|
| 2^12 | 14.4 | 14.1 | 75.5 | 48 + 76 / 48 + 48 / 48 + 3116 |
| 2^13 | 25.0 | 23.0 | 153.4 | 80 + 153 / 80 + 97 / 80 + 6232 |
| 2^14 | 49.4 | 45.3 | 311.3 | 144 + 306 / 144 + 194 / 144 + 12464 |
| 2^15 | 104.1 | 94.8 | OOM | 272 + 612 / 272 + 388 / OOM |
| 2^16 | 217.5 | 203.5 | OOM | 528 + 1224 / 528 + 776 / OOM |
| 2^17 | 525.6 | 515.0 | OOM | 1040 + 2440 / 1040 + 1544 / OOM |
| 2^18 | 1338.5 | 1327.4 | OOM | 2064 + 4872 / 2064 + 3080 / OOM |
| 2^19 | 3095.0 | 2916.1 | OOM | 4112 + 9736 / 4112 + 6152 / OOM |
| 2^20 | OOM | 6803.1 | OOM | OOM / 8208 + 12296 / OOM |

Upstream's backward is about 10x its forward (fwd+bwd 14.1 ms vs fwd 1.2 ms at 2^12; 1327 ms vs 158 ms at 2^18).
For scale only (different shapes, d = 128, B·H = 4): our non-causal fwd+bwd at N = 2^18 is 49 ms (`benchmarks/l4_optimized.md`).

## Non-causal (d = 64, B·H = 8, P = 4, L = 4, β = 1)

Ours: `ops.race_attention` (bf16, autograd, global normalization).
Upstream: `BatchedACE` + `race_attention` from `scaling/benchmark_time.py` (plain PyTorch, fp32, per-bucket), autograd for the backward.
3 interleaved rounds of 10 timed calls after 2 warmups; round spreads all under 4%.

| N | ours fwd (fp32 cores) ms | ours fwd (tensor cores) ms | up fwd (PyTorch) ms | up / ours fp32 | up / ours tc | ours fwd+bwd ms | up fwd+bwd ms | up / ours | extra peak MiB ours fwd / up fwd / ours fb / up fb |
|---|---|---|---|---|---|---|---|---|---|
| 2^14 | 1.190 | 0.407 | 3.600 | 3.0x | 8.8x | 4.751 | 10.1 | 2.1x | 18 / 204 / 66 / 272 |
| 2^16 | 4.898 | 1.327 | 16.1 | 3.3x | 12.1x | 19.2 | 45.1 | 2.3x | 68 / 768 / 264 / 1088 |
| 2^18 | 22.1 | 5.020 | 68.1 | 3.1x | 13.6x | 76.9 | 183.9 | 2.4x | 272 / 3072 / 1056 / 4352 |
| 2^20 | 88.8 | 22.8 | 259.8 | 2.9x | 11.4x | 308.5 | OOM | - | 1089 / 12288 / 4226 / OOM |
## Why upstream's kernel is slow (inference from the code; ncu has no counter access on this VM)

- The readout `racefwd_phase3` runs one block per (chunk, bucket, stream) and every block `atomicAdd`s into the same out[t, d]: 64 atomics per output element (`forward_kernel.cu:97`), T·S·d·N atomics in total (6.9e10 at T = 2^21).
- Each block reads one bucket column of probsK/probsQ [N, T, S] with a stride of S·4 = 256 bytes, so it uses 4 bytes of every 32-byte sector; it relies on the 64 bucket blocks of the same chunk hitting L2 together.
  This fits the measured super-linear growth: 158 ms at 2^18 to 1223 ms at 2^20 (7.7x for 4x tokens), and `fwd_chunk` grows to 65536 there, so fewer chunks and a larger working set per chunk.
- The scan `racefwd_phase2` runs one thread per (bucket, stream) sequentially over chunks; small here.
- The inputs are fp32 probabilities [N, T, 64] (256 B/token/stream per side) instead of d-wide bf16 Q, K (128 B at d = 64), and the hashing is a separate PyTorch pass that writes them.
  Ours hashes in-kernel from bf16 Q, K and works on a tile of the sequence with matrix products (tensor cores in v2b).

## Our numbers vs our own L4 report

Sanity check against `benchmarks/l4_optimized.md` on the same GPU type: v2a d = 64 T = 2^18: 22.1 ms here vs 23.2 ms there; v2a d = 128 T = 2^20: 147.2 vs 145.7; v2b d = 64 T = 2^19: 16.1 vs 16.2. Consistent.

## Statements in our repo that are now outdated (upstream PR #4, merged 2026-06-24, and later commits)

- `README.md:17-21`: "the CUDA kernels that ship with it never run", "no CUDA build step", "Neither .cu file declares a PYBIND11_MODULE", "no file ... mentions forward_kernel, race_fused_fwd, or kernels/gpu".
  Now: `kernels/gpu/race_cuda_build.py` JIT-builds them, `kernels/gpu/race_cuda_binding.cpp` has the PYBIND11_MODULE, `scaling/race_causal_cuda.py` wraps them, `chat/nanochat/gpt.py` trains with them, and `scaling/test_kernels.py` tests them.
- `README.md:23-24`: "The CPU extension is dead too ... pass sources=[""]".
  Now `kernels/cpu/race_ext.py:53,63` point at real `race_pref.cpp` and `linear_pref.cpp`, and there is `scaling/race_causal_cpu.py`.
- `README.md:26-27`: "What actually runs is PyTorch cumsum plus bmm. Every model runs BatchedACE.forward".
  Still true for `misc/race.py`/`misc/lm.py` (cumsum at `misc/race.py:108-110` is unchanged), but no longer for their nanochat model.
- `README.md:51`: "The unused race_fused_fwd_cuda at kernels/gpu/forward_kernel.cu:19-62 already sketches exactly this".
  That function is gone; the file is now a three-phase chunked scan, `race_fused_fwd` at `forward_kernel.cu:110`, and it is used.
- `analysis/hot-path.md` sections 1 and 2 (lines 16-82) and the summary row at line 174 ("kernels/gpu/*.cu are unused at runtime. Confirmed.") make the same claims; they were right at b24a3d0 but are out of date.
- `docs/causal_v2_design.md:728`: "subtracting from large running sums ... which the authors' unused backward kernel does".
  Their backward is now used and explicitly rebuilds the prefixes by a forward scan, "never by reverse subtraction" (`backward_kernels.cu:5-7`).
- The README's speed claims are framed against the cumsum path (the OOM at 131072 on the A100). The fair upstream baseline is now `race_fused_fwd`; the cumsum comparison is still true but no longer the strongest baseline. (The cumsum path on the L4 runs out of memory at 2^17 for d = 64 and 2^16 for d = 128 in the forward.)

## Caveats

- Upstream was compiled for sm_89 instead of its hard-coded sm_90; source and other flags unchanged. Their own build script does not run on an L4 (or A100/L40S) as shipped.
- Upstream runs fp32 data and ours bf16; part of our speed comes from reading half the bytes. This is each repo's real operating point (their model casts to fp32 for the kernel).
- The two kernels compute different normalizations (above), so "faster" compares the cost of each repo's causal RACE forward, not of the same function. The per-bucket form has the same chunk structure (our design doc section 2.2), so a per-bucket variant of our kernel should cost about the same, but that is not built or measured.
- Round-to-round spread was under 7% on most rows but reached 10-25% on some, for both sides: ours at T = 2^14-2^17 (worst: v2a d = 128 T = 2^15, 25%; v2b d = 64 T = 2^16, 19%), upstream at 2^17-2^19 (up to 14%).
  Short-T rows of ours are the noisiest (fast calls, the L4 clock moves between rounds). The ratios are 4-44x, far above that noise.
- One L4, one session; GPU at 71 °C and 2040 MHz at the end of the sweeps.
- The upstream "e2e" time includes the PyTorch soft-hash at fp32; it does not include the model's `.float()` casts and transposes in `gpt.py:134-136`.

## Raw data and scripts

Scripts: `benchmarks/upstream_2026-12-09/` (`common.py`, `correctness.py`, `bench.py`, `noncausal.py`, `beta_gap.py`, `up_2p21.py`, `tables.py`).
Raw JSON and logs: `benchmarks/upstream_2026-12-09/raw/` (`correctness.json`, `fwd_d64.json`, `fwd_d128.json`, `fb_d64.json`, `noncausal.json`, `up21.log`; the β table above comes from `beta_gap.py`).
