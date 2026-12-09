# L4 optimization pass (December 2026)

This pass tuned the existing CUDA kernels for speed without changing the math.
Every merged change gives bit-for-bit the same outputs and gradients as `main` on the test inputs, and every kernel still compiles for sm_80, sm_86, sm_89 and sm_90 with no register spills (ptxas reports for 939 kernel images on sm_80, sm_89 and sm_90, and the full extension build for all four archs).
All numbers here come from one NVIDIA L4 (sm_89, 300 GB/s peak).
The A100 and H100 numbers elsewhere in this repo were measured before this pass and were not re-measured.

## Method

- Each candidate change lived on its own branch and was checked on the L4 before merging: both GPU test suites, compute-sanitizer (memcheck, racecheck, synccheck; initcheck reports only PyTorch `reduce_kernel` false positives), and a bitwise A/B dump of outputs and gradients against its base.
- Timing was interleaved: base and candidate took turns (A B, B A, A B) under one GPU lock, so slow drift (the L4 heats up to about 83 °C and drops its clock to about 1245 MHz under constant load) hits both sides alike.
- A row counts as a win only when the ratio (candidate median / base median) is below 1 minus the noise band, where the noise band is the largest relative spread between rounds of either side.
- The final comparison below ran the repo's own runbook, `infra/gpu_session.sh`, on this branch and on `main` (2709547), with the bench stages interleaved main, branch, branch, main.

## Final comparison: this branch vs `main` on the L4

Two `gpu_session.sh` bench runs per side, interleaved main, branch, branch, main.
Ratio = branch median / main median, so lower is faster.
Noise = the larger relative spread between the two runs of either side.
A ratio in **bold** is faster by more than the noise band; "(slower)" is slower by more than the noise band; the rest are within noise.

Summary:

- Causal forward, fp32 cores (v2a): 0.75-0.81 at every length, for example 382 ms to 290 ms at d = 128, T = 2²¹.
- Non-causal backward: 0.77-0.84 at P = 4, L = 4 and 0.80-0.93 at P = 2, L = 2; a full training step (forward + backward) 0.76-0.81 at P = 4, L = 4.
- Non-causal forward, fp32 cores (the default path): 0.72-0.78 at P = 4, L = 4; at P = 2, L = 2, 0.72 and 0.86 at N = 2¹⁴ and 2¹⁵ and 0.93 from 2¹⁸ up.
- Causal forward, tensor cores (v2b): 0.96-0.98 at the longest lengths, the rest within noise.
- Non-causal forward, tensor cores (opt-in): same at P = 2, L = 2, but slightly slower at P = 4, L = 4 for small N (1.057 at N = 2¹⁴, 0.362 to 0.383 ms; 1.028 at 2¹⁵).
That kernel now takes its tile length as a runtime argument instead of a compile-time constant (it shares the launch code with the fp32 tile rule); this is a possible cause but was not confirmed.
In the pairs-256 A/B run against the previous base the same row was within noise (1.036, noise 0.047), so part of this may come from earlier merges.
It is not fixed in this pass.
- Peak GPU memory: identical in all 35 rows that report it (causal v1, v2a and v2b).
- The causal v1 prototype is unchanged (1.000).

Correctness on the L4 for this branch, from the same `gpu_session.sh` run: compute-sanitizer memcheck, racecheck, synccheck and initcheck report 0 errors on `infra/sanitize_cases.py`; the non-causal suite passes 3199 tests and the causal suite 1760 (38 skipped because those shapes need more shared memory per block than the L4 has, as on `main`).
The profile stage could not run here: ncu has no GPU counter access on this VM (ERR_NVGPUCTRPERM) and nsys is not installed.

### Non-causal forward (d = 128, B·H = 4)

| path, config | main ms | final ms | ratio | noise |
|---|---|---|---|---|
| fp32, P = 2, L = 2, N = 2¹⁴ | 0.490 | 0.352 | **0.718** | 0.002 |
| fp32, P = 2, L = 2, N = 2¹⁵ | 0.667 | 0.573 | **0.858** | 0.005 |
| fp32, P = 2, L = 2, N = 2¹⁶ | 1.199 | 1.170 | 0.976 | 0.031 |
| fp32, P = 2, L = 2, N = 2¹⁷ | 2.490 | 2.491 | 1.001 | 0.023 |
| fp32, P = 2, L = 2, N = 2¹⁸ | 5.389 | 5.008 | **0.929** | 0.051 |
| fp32, P = 2, L = 2, N = 2¹⁹ | 10.746 | 10.048 | **0.935** | 0.063 |
| fp32, P = 2, L = 2, N = 2²⁰ | 22.059 | 20.609 | **0.934** | 0.040 |
| fp32, P = 4, L = 4, N = 2¹⁴ | 1.591 | 1.151 | **0.724** | 0.064 |
| fp32, P = 4, L = 4, N = 2¹⁵ | 2.857 | 2.094 | **0.733** | 0.036 |
| fp32, P = 4, L = 4, N = 2¹⁶ | 5.094 | 3.764 | **0.739** | 0.025 |
| fp32, P = 4, L = 4, N = 2¹⁷ | 9.514 | 7.182 | **0.755** | 0.025 |
| fp32, P = 4, L = 4, N = 2¹⁸ | 18.107 | 14.132 | **0.780** | 0.016 |
| fp32, P = 4, L = 4, N = 2¹⁹ | 36.309 | 28.119 | **0.774** | 0.031 |
| fp32, P = 4, L = 4, N = 2²⁰ | 72.030 | 55.733 | **0.774** | 0.033 |
| tc, P = 2, L = 2, N = 2¹⁴ | 0.286 | 0.286 | 1.002 | 0.003 |
| tc, P = 2, L = 2, N = 2¹⁵ | 0.615 | 0.609 | 0.989 | 0.032 |
| tc, P = 2, L = 2, N = 2¹⁶ | 1.244 | 1.243 | 0.998 | 0.022 |
| tc, P = 2, L = 2, N = 2¹⁷ | 2.295 | 2.265 | **0.987** | 0.009 |
| tc, P = 2, L = 2, N = 2¹⁸ | 4.415 | 4.422 | 1.002 | 0.003 |
| tc, P = 2, L = 2, N = 2¹⁹ | 8.739 | 8.733 | 0.999 | 0.004 |
| tc, P = 2, L = 2, N = 2²⁰ | 17.338 | 17.336 | 1.000 | 0.001 |
| tc, P = 4, L = 4, N = 2¹⁴ | 0.362 | 0.383 | 1.057 (slower) | 0.051 |
| tc, P = 4, L = 4, N = 2¹⁵ | 0.688 | 0.708 | 1.028 (slower) | 0.019 |
| tc, P = 4, L = 4, N = 2¹⁶ | 1.460 | 1.477 | 1.011 | 0.016 |
| tc, P = 4, L = 4, N = 2¹⁷ | 2.553 | 2.561 | 1.003 | 0.015 |
| tc, P = 4, L = 4, N = 2¹⁸ | 4.707 | 4.731 | 1.005 | 0.007 |
| tc, P = 4, L = 4, N = 2¹⁹ | 9.149 | 9.402 | 1.028 | 0.069 |
| tc, P = 4, L = 4, N = 2²⁰ | 18.570 | 19.108 | 1.029 | 0.097 |

### Non-causal backward (d = 128, B·H = 4)

| config | bwd ms: main ms | final ms | ratio | noise | fwd+bwd ms: main ms | final ms | ratio | noise |
|---|---|---|---|---|---|---|---|---|
| P = 2, L = 2, N = 2¹⁴ | 1.059 | 0.852 | **0.804** | 0.001 | 1.621 | 1.204 | **0.743** | 0.046 |
| P = 2, L = 2, N = 2¹⁵ | 1.588 | 1.474 | **0.928** | 0.044 | 2.714 | 2.260 | **0.833** | 0.046 |
| P = 2, L = 2, N = 2¹⁶ | 3.317 | 2.889 | **0.871** | 0.023 | 4.762 | 4.229 | **0.888** | 0.020 |
| P = 2, L = 2, N = 2¹⁷ | 6.402 | 5.665 | **0.885** | 0.017 | 9.120 | 8.581 | 0.941 | 0.097 |
| P = 2, L = 2, N = 2¹⁸ | 14.343 | 11.822 | **0.824** | 0.048 | 18.457 | 16.571 | **0.898** | 0.059 |
| P = 2, L = 2, N = 2¹⁹ | 27.832 | 23.891 | **0.858** | 0.046 | 38.870 | 34.281 | **0.882** | 0.055 |
| P = 2, L = 2, N = 2²⁰ | 54.093 | 48.740 | **0.901** | 0.042 | 77.151 | 69.733 | **0.904** | 0.036 |
| P = 4, L = 4, N = 2¹⁴ | 3.821 | 3.218 | **0.842** | 0.015 | 4.915 | 3.867 | **0.787** | 0.036 |
| P = 4, L = 4, N = 2¹⁵ | 6.651 | 5.085 | **0.765** | 0.008 | 9.498 | 7.239 | **0.762** | 0.022 |
| P = 4, L = 4, N = 2¹⁶ | 11.609 | 9.373 | **0.807** | 0.043 | 16.929 | 13.300 | **0.786** | 0.027 |
| P = 4, L = 4, N = 2¹⁷ | 21.532 | 17.587 | **0.817** | 0.039 | 30.960 | 24.587 | **0.794** | 0.027 |
| P = 4, L = 4, N = 2¹⁸ | 42.562 | 34.617 | **0.813** | 0.029 | 60.933 | 49.130 | **0.806** | 0.024 |
| P = 4, L = 4, N = 2¹⁹ | 85.422 | 69.537 | **0.814** | 0.029 | 121.769 | 98.447 | **0.808** | 0.035 |
| P = 4, L = 4, N = 2²⁰ | 169.109 | 138.656 | **0.820** | 0.017 | 241.947 | 195.486 | **0.808** | 0.025 |

### Causal forward, fp32 cores (v2a, B·H = 8)

| config | main ms | final ms | ratio | noise |
|---|---|---|---|---|
| d = 64, P = 4, L = 4, T = 2¹⁴ | 1.504 | 1.153 | **0.767** | 0.018 |
| d = 64, P = 4, L = 4, T = 2¹⁵ | 3.811 | 2.861 | **0.751** | 0.035 |
| d = 64, P = 4, L = 4, T = 2¹⁶ | 7.599 | 6.181 | **0.813** | 0.008 |
| d = 64, P = 4, L = 4, T = 2¹⁷ | 14.516 | 11.553 | **0.796** | 0.027 |
| d = 64, P = 4, L = 4, T = 2¹⁸ | 29.108 | 23.244 | **0.799** | 0.017 |
| d = 64, P = 4, L = 4, T = 2¹⁹ | 59.355 | 46.617 | **0.785** | 0.020 |
| d = 64, P = 4, L = 4, T = 2²⁰ | 118.293 | 93.338 | **0.789** | 0.019 |
| d = 64, P = 4, L = 4, T = 2²¹ | 236.956 | 187.109 | **0.790** | 0.022 |
| d = 128, P = 4, L = 4, T = 2¹⁴ | 3.046 | 2.273 | **0.747** | 0.012 |
| d = 128, P = 4, L = 4, T = 2¹⁵ | 6.580 | 5.290 | **0.804** | 0.035 |
| d = 128, P = 4, L = 4, T = 2¹⁶ | 12.143 | 9.796 | **0.807** | 0.025 |
| d = 128, P = 4, L = 4, T = 2¹⁷ | 23.464 | 18.655 | **0.795** | 0.025 |
| d = 128, P = 4, L = 4, T = 2¹⁸ | 47.357 | 36.688 | **0.775** | 0.014 |
| d = 128, P = 4, L = 4, T = 2¹⁹ | 95.239 | 72.686 | **0.763** | 0.027 |
| d = 128, P = 4, L = 4, T = 2²⁰ | 191.894 | 145.724 | **0.759** | 0.044 |
| d = 128, P = 4, L = 4, T = 2²¹ | 381.771 | 290.424 | **0.761** | 0.039 |

### Causal forward, tensor cores (v2b, B·H = 8)

| config | main ms | final ms | ratio | noise |
|---|---|---|---|---|
| d = 64, P = 4, L = 4, T = 2¹⁴ | 0.458 | 0.456 | 0.995 | 0.011 |
| d = 64, P = 4, L = 4, T = 2¹⁵ | 0.933 | 0.932 | 0.999 | 0.016 |
| d = 64, P = 4, L = 4, T = 2¹⁶ | 1.951 | 1.949 | 0.999 | 0.030 |
| d = 64, P = 4, L = 4, T = 2¹⁷ | 4.088 | 4.027 | 0.985 | 0.027 |
| d = 64, P = 4, L = 4, T = 2¹⁸ | 8.227 | 8.101 | 0.985 | 0.028 |
| d = 64, P = 4, L = 4, T = 2¹⁹ | 16.390 | 16.215 | 0.989 | 0.032 |
| d = 64, P = 4, L = 4, T = 2²⁰ | 32.960 | 32.830 | 0.996 | 0.024 |
| d = 64, P = 4, L = 4, T = 2²¹ | 68.300 | 65.739 | **0.963** | 0.030 |
| d = 128, P = 4, L = 4, T = 2¹⁴ | 1.183 | 1.180 | 0.998 | 0.007 |
| d = 128, P = 4, L = 4, T = 2¹⁵ | 2.274 | 2.265 | 0.996 | 0.004 |
| d = 128, P = 4, L = 4, T = 2¹⁶ | 4.515 | 4.442 | 0.984 | 0.022 |
| d = 128, P = 4, L = 4, T = 2¹⁷ | 8.383 | 8.171 | 0.975 | 0.043 |
| d = 128, P = 4, L = 4, T = 2¹⁸ | 16.634 | 16.276 | **0.979** | 0.016 |
| d = 128, P = 4, L = 4, T = 2¹⁹ | 33.158 | 32.288 | **0.974** | 0.026 |
| d = 128, P = 4, L = 4, T = 2²⁰ | 65.795 | 64.701 | 0.983 | 0.019 |
| d = 128, P = 4, L = 4, T = 2²¹ | 131.000 | 128.112 | **0.978** | 0.012 |

## What changed and why it is faster

Ratios below are from each candidate's own interleaved A/B run on the L4 against its base (candidate ms / base ms; lower is faster).

- **Hash activations once per lane, forward** (`nc-lane-hash`, 66dfee9).
The hash ran `tanhf` and the sigmoid pair in all 32 lanes of a warp on the same all-reduced projection, once per plane, so 31 of 32 lanes repeated the same work.
Now lane `l * P + t` keeps the projection of plane t of table l, runs one `tanhf` and one sigmoid pair, and the results are shuffled to the lanes that need them.
The code is shared by the forward build, the backward's weighted build and the causal v2a K1.
fp32 non-causal forward up to 0.78 (9 of 28 rows faster, the rest within noise), causal v2a 0.90-0.95, training step 0.88-0.96.
- **Hash activations once per lane, backward** (`bwd-lane-hash`, a19305f and ec91e1a).
The same idea in `query_grad_kernel` and `key_grad_kernel`, plus a per-warp scratch layout with one block per table at compile-time offsets, which removes most of the address math from the table loops (2076 to 1840 SASS instructions per token for `query_grad_kernel<128, 4>` on sm_89).
Backward 0.81-0.90, training step 0.85-0.90.
- **Causal v2a output pass: wide loads and no work above the diagonal** (`v2a-k3-wide-loads` up to e8c3898).
Each thread of K3 read its operands as 4-byte loads 16 elements apart.
A permuted shared-memory layout puts the values one thread needs in one step next to each other, so each step reads one 8- or 16-byte vector per operand.
The G products above the causal diagonal were always masked to 0, so they are no longer computed (10 of 16 FMAs left per feature at C = 64).
Causal v2a forward 0.77-0.84.
- **No stream sync on a float or CPU beta** (`ops-host`, 608ca98, c8ce060, 318b235).
`beta.to(device)` on a CPU tensor synchronizes the stream, so every forward and backward call waited for all earlier GPU work.
The bindings now read a CPU beta on the host and fill a device scalar, `grad_beta` is allocated without a zero-fill kernel, and `ops.race_attention` gets an opt-in `tensor_cores` flag.
Host submit time per call went from 385 to 288 µs (P = 2, L = 2, N = 4096); kernel times are unchanged.
- **Two tokens per warp in the non-causal query kernel, and a small-N tile rule** (`nc-query-pairs-256`, a7d1280, b9d7a07, 4181875).
Each warp of `query_kernel` now takes tokens in pairs, so it reads every bucket row of the totals once for two tokens instead of once per token.
Each token still sums in the same order, so the output keeps its bits.
For small N the fp32 query pass picks a tile of 1024, 512 or 256 tokens so that every resident CTA slot on the GPU gets work.
Measured against the base it was merged into (3 interleaved rounds): fp32 forward 0.78-0.91 at P = 4, L = 4 (every N) and 0.80 and 0.91 at P = 2, L = 2, N = 2¹⁴ and 2¹⁵ (the tile rule), the other rows within noise.
- **Key-side chain-rule sums once per lane** (`bwd-hash-grad-lanes`, 9e955ae and dc1851f).
`key_grad_kernel` formed h_t = ∑ᵣ φ[r] dφ[r] c_{r,t} with one corner butterfly on all 32 lanes per plane and table.
Now lanes store φ[r] dφ[r] once and lane `l * P + t` sums its table's products with a halving tree that pairs the corners exactly as the butterfly did, so h_t, dk and d beta keep their bits.
Measured against its parent branch: backward-only (`bwdx`) 0.92-0.94 at 2¹⁵ to 2²⁰ for d = 128 P = 5 L = 3 and d = 64 P = 4 L = 4; the backward bench rows within noise.
It was moved onto this branch without its parent (see `bwd-shared-totals-cta` below).

## What was tried and dropped

- `causal-scan-unroll` (unroll the causal tile scan by 32 instead of 8): every v2a and v2b row within noise, so it was reverted.
- `v2a-k3-wide-loads` last commit (skip intra rows whose G is zero): only about 1.5% more, and with inf in V it gave finite outputs where `main` gives NaN, so it is not bit-identical.
- `nc-query-launch-fit` 512-thread query image: 7-8% slower at P = 4, L = 4, where shared memory allows 2 CTAs per SM either way, so the bigger block only adds barrier cost.
Its tile rule for the tensor-core query pass was slower at N = 2¹⁴ (0.322 ms vs 0.298 ms).
Its fp32 tile rule was kept (above).
- `v2b-k3-five-barriers` (remove one of six barriers per sub-chunk in the v2b output pass): 0.996-1.005, within noise.
- `build-bf16-stage` (stage V as bf16 bits in shared memory in the fp32 build kernel, to fit more CTAs per SM): 2-4% slower, within noise; the build kernel was not limited by occupancy.
- `v2a-k1-bf16-stage` (the same staging in the causal v2a K1): 0-2% slower, within noise.
- `bwd-shared-totals-cta` (let up to 4 query tiles share one copy of the backward totals per CTA, doubling occupancy): no gain at N = 2¹⁸ to 2²⁰, so occupancy was not what limited the backward kernels.
It was 10-20% slower at N = 2¹⁶, because its sub-tile rule leaves a mostly empty second wave of CTAs.
