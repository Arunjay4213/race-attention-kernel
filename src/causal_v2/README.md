# Causal RACE Attention forward, chunk-parallel v2a and v2b (CUDA)

Causal RACE Attention (arXiv 2510.04008, Algorithm 1 made causal, global normalization) as bf16 CUDA kernels that are parallel over the sequence: a forward pass in two builds and a backward pass, an autograd wrapper, an fp64-capable PyTorch reference of both passes, CPU models of the kernel decompositions, and tests.
The design is `docs/causal_v2_design.md`; this directory implements both of its forward builds, v2a (fp32 CUDA cores, the default) and v2b (bf16 tensor cores through `nvcuda::wmma`, fp32 accumulation), and the v2a backward (section "Backward" below, derivation in `BACKWARD_DERIVATION.md`).

Status: validated on an NVIDIA A10G (sm_86, 99 KB opt-in shared memory) with torch 2.10 and CUDA 12.8.
All tests in `tests/` pass there for both variants (1681 passed, 38 skipped: the 18 d = 128, P = 5, L = 4 cases of each variant need 131-132 KiB of shared memory, and the two 2³¹-element tests are opt-in), and compute-sanitizer memcheck, racecheck, synccheck and initcheck report no errors on `infra/sanitize_cases.py`.
The kernels compile with nvcc 12.8 for sm_80, sm_86, sm_89 and sm_90 with no spills.
v2a measurements are in `benchmarks/a10g_first_run.md` and `benchmarks/a100_first_run.md`; the v2b measurements are in the v2b section below.
The backward was added later and validated on an NVIDIA L4 (sm_89, 99 KB opt-in shared memory) with torch 2.11 and CUDA 12.8: its GPU tests pass there (121 passed), the forward suite still passes (1891 passed, 38 skipped), the forward outputs are bitwise unchanged, and compute-sanitizer reports no errors on the backward kernels; forward + backward timings against the authors' kernels are in `benchmarks/l4_causal_backward.md`.

## Math

For each table l = 1..L with fixed planes W_l ∈ R^{P×d} and a scalar β (a run-time argument):

- uₜ = tanh(w_{l,t} · x) and φ_l(x)[r] = ∏ₜ σ(±2βuₜ), the product form of softmax_r(β ∑ₜ c_{r,t} uₜ) over the R = 2^P corners.
- Φ(x) ∈ R^S, S = L·R, concatenates the L tables (feature s = l·R + r).
- Aᵢ = ∑_{j≤i} Φ(kⱼ) and Bᵢ = ∑_{j≤i} Φ(kⱼ) ⊗ vⱼ.
- Oᵢ = (Φ(qᵢ) · Bᵢ) / (Φ(qᵢ) · Aᵢ) = ∑_{j≤i} kᵢⱼ vⱼ / ∑_{j≤i} kᵢⱼ with kᵢⱼ = ⟨Φ(qᵢ), Φ(kⱼ)⟩.

The paper's 1/L factors cancel.
Corner r has +1 on plane t iff bit (P−1−t) of r is set, the `itertools.product` order of the repo.
If Den underflows to exactly 0 (only possible for very large β), the output row is 0.
This is not the repo's per-bucket normalization (`src/race_baseline.py`); `reference.py` has that form too, as the bridge that proves both use the same planes, corner order and β.

## Layout

| path | what |
|---|---|
| `reference.py` | `race_causal_reference` (prefix-sum definition, blocked cumsum, any T), `race_causal_dense_reference` (masked T×T, tiny T), `race_causal_perbucket_reference` (the repo's form, the bridge), `race_causal_chunked_emulation` (the kernels' tile and sub-chunk decomposition, returns the prefix states), `race_causal_backward_reference` (the VJP from prefix and suffix states, any T) and `race_causal_backward_emulation` (the backward kernels' decomposition) |
| `BACKWARD_DERIVATION.md` | the backward's math, decomposition, saved tensors and determinism argument |
| `ops.py` | `race_causal_attention`, the autograd wrapper (`RaceCausalFunction`) |
| `kernels/race_causal_bwd.h`, `kernels/race_causal_bwd.cu` | the v2a backward: the query walk (B3a), the key walk (B3b), the dβ reduce (B4) and the launchers; B1 and B2 are K1 and K2 in `race_causal_fwd.cu` with per-token weights and the reverse scan order |
| `kernels/race_causal_fwd.h` | plain C++ launcher API (no torch), tensor and workspace layouts, the `Variant` switch |
| `kernels/race_causal_fwd.cu` | the v2a kernels (templated on d ∈ {64, 128} and P ∈ {1..5}, L at run time), the shared K2 scan and the public launchers for both variants |
| `kernels/race_causal_fwd_tc.cu` | the v2b kernels (K1 and K3 on tensor cores), templated on d, P and L |
| `kernels/race_causal_internal.cuh` | declarations shared by the two `.cu` files (shape dispatch, shared-memory opt-in, the v2b entry points, `RACE_CAUSAL_PRECISE_CARRY`) |
| `kernels/torch_binding.cpp` | `forward`, `forward_debug`, `forward_train`, `backward`, and shape queries |
| `build.py` | JIT build via `torch.utils.cpp_extension.load`, `load_extension()` |
| `tests/test_reference.py` | CPU tests of the references and the emulation |
| `tests/test_backward_reference.py` | CPU tests of the backward reference and emulation against fp64 autograd, gradcheck, and the fp32 emulation against the GPU tolerance |
| `tests/test_backward_cuda.py` | GPU tests of the backward and the wrapper (skipped without CUDA) |
| `tests/test_kernel_layout.py` | CPU checks of both variants' index math, launch shapes and shared-memory layouts |
| `tests/test_forward_cuda.py` | GPU tests of both variants (skipped without CUDA) |
| `tests/test_host_cuda.py` | GPU tests that a CPU β gives the same bits as a CUDA β and does not synchronize |
| `tests/causal_numerics.py` | GPU input generation and the derived tolerances of both variants |
| `bench/bench_causal.py` | timing against the HBM roofline and the PyTorch chunked forward, `--variant v2a` or `v2b` |

The kernels include `src/noncausal/kernels/race_common.cuh` and `race_internal.cuh` by relative path; nothing under `src/noncausal/` is modified.

Inputs: q, k, v are [B, H, T, d] bf16 contiguous CUDA tensors with identical shapes and 16-byte aligned data, W is [L, P, d] fp32, β is a one-element tensor (CPU or CUDA).
A CPU β is read on the host and written into a new device scalar, so it does not wait for the stream the way `beta.to(q.device())` would.
Limits: d ∈ {64, 128}, P ∈ {1..5}, L ∈ {1..4}, B·H ≤ 65535, T ≤ 2³¹ − 4098, and the output pass must fit the GPU's shared memory (see below).
`ops.race_causal_attention` is the differentiable entry point; the binding's functions are not autograd functions.

## Binding

```python
from build import load_extension
race = load_extension()
o = race.forward(q, k, v, W, beta)                       # v2a, tile length chosen automatically
o = race.forward(q, k, v, W, beta, tensor_cores=True)    # v2b
o, prefix_A, prefix_B, final_A, final_B, T_blk = race.forward_debug(q, k, v, W, beta, tile_tokens=0)
race.sub_chunk_tokens(d, P)                              # C (each query takes tensor_cores=...)
race.select_tile_tokens(BH, T, d, P, L)                  # the automatic T_blk on this GPU
race.output_pass_smem_bytes(d, P, L), race.fits_on_device(d, P, L)
race.precise_carry()                                     # whether v2b was built with the hi/lo carry
```

The variant sets C and the automatic tile length, so pass the same `tensor_cores` flag to the queries and to the forward.

`prefix_A` is [B, H, tiles, L, R] and `prefix_B` is [B, H, tiles, L, R, d]: the exclusive prefix state at each tile start (the workspace after the scan).
`final_A` and `final_B` are the state after all T tokens.
`tile_tokens` forces T_blk (a positive multiple of C); the tests use it to exercise the scan with many or few tiles.

## Autograd wrapper

```python
from ops import race_causal_attention
o = race_causal_attention(q, k, v, W, beta)                     # q, k, v: [B, H, T, d] bf16 CUDA
o.backward(grad_o)                                              # fills q.grad, k.grad, v.grad, beta.grad
o = race_causal_attention(q, k, v, W, beta, tensor_cores=True)  # v2b forward, same v2a backward
```

W ([L, P, d] fp32) is a fixed buffer and gets no gradient (it must not require grad); β is a one-element tensor (typically an `nn.Parameter`) or a float.
The backward is decorated with `once_differentiable` (a double backward raises) and honours `needs_input_grad`: unneeded gradients are returned as None, and when only dq is wanted the key side (B1, B2, B3b, B4) does not run.
The binding underneath: `forward_train(q, k, v, W, beta, tile_tokens=0, tensor_cores=False) -> (o, workspace, tile_tokens)` and `backward(grad_out, q, k, v, W, beta, workspace, tile_tokens, key_side=True) -> (dq, dk, dv, dbeta)`.

## Backward

The backward is the exact VJP of the forward above (global normalization, no eps), derived and checked in fp64 in `BACKWARD_DERIVATION.md`.
With gᵢ = ∂ℒ/∂Oᵢ: dΦ_Q,i = Bᵢgᵢ/Denᵢ + Aᵢ·dDenᵢ uses the forward's prefix states, and dΦ_K,j = ZBⱼvⱼ + ZAⱼ and dvⱼ = ZBⱼᵀΦ_K,j use suffix states ZBⱼ = ∑_{i≥j} Φ_Q,i ⊗ gᵢ/Denᵢ and ZAⱼ = ∑_{i≥j} Φ_Q,i·dDenᵢ, where dDenᵢ = −(gᵢ·Numᵢ)/Denᵢ².
gᵢ·Numᵢ is formed in fp32 from the same terms the query side needs, so the backward never reads the bf16 output.

What the training forward saves: the inputs and the forward's workspace after K2 (the exclusive prefix state at each tile start, S·(d+1) fp32 per tile per stream) with its tile length.
`forward_train` runs the unchanged K1, K2 and K3, so its output is bitwise the output of `forward`.
With `tensor_cores=True` the output comes from v2b and the saved workspace from one extra v2a K1 + K2 pass, so the gradient is the fp32 gradient of the exact function either way (and bitwise the same as with `tensor_cores=False`).
Nothing O(T·S) is saved; Φ, Den, G and all in-tile states are recomputed.

Five launches, one CTA of 256 threads per (tile, stream) for the walks:

1. B3a `query_grad_kernel`: starts from the saved prefix and walks the tile's sub-chunks of C = 32 tokens in order.
   Per sub-chunk: stage Q, K, V, dO; Φ_Q, Φ_K (the forward K3's arithmetic, so bitwise K3's Φ) and M = tril(dO Vᵀ); Y = dO Bᵀ + M Φ_K and A_inc = A + tril(1) Φ_K; per row Den = Φ_Q·A_inc, gNum = Φ_Q·Y, 1/Den and dDen (also written to global memory as the per-token weights); dΦ_Q = Y/Den + A_inc·dDen through φ to ∂ℒ/∂z; the state update; dq = (∂ℒ/∂z) W.
2. B1: K1 (`tile_sums_kernel<D, P, true>`) over (q, dO) with the per-token weights: suffix tile totals.
3. B2: K2 (`tile_scan_kernel<ScanOrder::kReverse>`): tile t receives the sum of tiles t+1..last.
4. B3b `key_grad_kernel`: starts from the scanned suffix and walks the sub-chunks in reverse.
   Per sub-chunk: stage Q, K, V and ĝ = dO/Den, dDen; Φ and E = tril(ĝVᵀ + dDen); G = tril(Φ_Q Φ_Kᵀ) and dΦ_K = V ZBᵀ + ZA + EᵀΦ_Q; dV = Φ_K ZB + Gᵀĝ and dΦ_K through φ; dk; ZB += Φ_Qᵀĝ, ZA += Φ_Qᵀ dDen.
5. B4 `beta_grad_reduce_kernel`: one CTA sums the per-CTA dβ partials of B3a and B3b in a fixed order.

The products are register micro-tiles on a 16×16 thread grid with a serial k loop; the matrices that 16 lanes read along a column have odd word strides; the feature axis is padded to a multiple of 16 with zero features.
No atomics, one writer per output row, and a fixed order for every sum, so the gradients are bitwise reproducible for a fixed tile length (`test_backward_is_bitwise_deterministic`).
Five barriers per sub-chunk in each walk.
Registers (nvcc 12.8, -O3, `__launch_bounds__(256, 1)`): 56-102 on sm_80, sm_86 and sm_89, up to 110 on sm_90, no spills on any of the four.
The forward's K1 and K2 gained a template parameter each (weighted or not, scan order); the forward instantiations compile to the same code, and the forward outputs and prefix states were checked bitwise equal to the previous build on the L4 (v2a and v2b, 6 shapes, 3 tile lengths).

Backward dynamic shared memory (KiB, B3a / B3b) by (d, P) for L = 1..4; a shape runs only if the larger of the two fits the GPU's opt-in limit (`backward_fits_on_device`):

| d | P | L = 1 | L = 2 | L = 3 | L = 4 |
|---|---|---|---|---|---|
| 64 | 1 | 30.1 / 38.2 | 30.9 / 39.0 | 31.6 / 39.8 | 32.4 / 40.5 |
| 64 | 2 | 30.9 / 39.0 | 32.4 / 40.5 | 33.9 / 42.0 | 35.4 / 43.5 |
| 64 | 3 | 31.6 / 39.8 | 33.9 / 42.0 | 44.2 / 52.4 | 46.5 / 54.6 |
| 64 | 4 | 32.4 / 40.5 | 43.5 / 51.6 | 58.6 / 62.8 | 73.8 / 73.9 |
| 64 | 5 | 41.2 / 49.4 | 69.2 / 69.4 | 97.2 / 93.2 | 125.2 / 117.2 |
| 128 | 1 | 50.4 / 62.5 | 51.4 / 63.5 | 52.4 / 64.5 | 53.4 / 65.5 |
| 128 | 2 | 51.4 / 63.5 | 53.4 / 65.5 | 55.4 / 67.5 | 57.4 / 69.5 |
| 128 | 3 | 52.4 / 64.5 | 55.4 / 67.5 | 70.5 / 82.6 | 73.5 / 85.6 |
| 128 | 4 | 53.4 / 65.5 | 69.5 / 81.6 | 85.6 / 97.8 | 101.8 / 113.9 |
| 128 | 5 | 66.5 / 78.6 | 95.8 / 107.9 | 133.0 / 137.1 | 170.2 / 166.4 |

On a 99 KiB GPU (L4, L40S, A10G) the backward therefore does not run for d = 64, P = 5, L = 4, for d = 128, P = 4, L = 4, or for d = 128, P = 5, L ≥ 2, although the forward runs for the first two; the binding refuses them with a message.
Config A (d = 64, P = 4, L = 4) needs 73.9 KiB and the authors' training shape (d = 128, P = 3, L = 3) 82.6 KiB.

Backward tolerance (derived in `tests/causal_numerics.py`, "Gradients"): |G − G_ref| ≤ 2⁻⁸|G_ref| + 5·10⁻⁵·max(1, β)·S_G for dq, dk, dv and |dβ − dβ_ref| ≤ 10⁻⁶·max(1, β)·S_β, the non-causal backward's form, where S_G is the per-head scale of the fp32 error (the gradient with respect to u pushed through W for dq and dk, max|dv| for dv).
The fp32 emulation of the kernels' decomposition uses at most 2.4% of the absolute term on CPU.
On the L4, over test_backward_cuda.py's grid (441 cases with T > 1, d ∈ {64, 128}, seven (P, L) pairs including (3, 3), β ∈ {1/√d, 1, 2}), the largest errors relative to the largest reference entry were 3.6·10⁻³ (dq), 3.7·10⁻³ (dk), 3.8·10⁻³ (dv), all below bf16's 2⁻⁸ = 3.9·10⁻³, and 1.8·10⁻³ for dβ (which cancels heavily); the largest fractions of the tolerance used were 0.92, 0.93, 0.97 and 0.06, the rounding term dominating as for the non-causal backward.
At T = 65536 (d = 64, P = 4, L = 4 and d = 128, P = 3, L = 3) and T = 262144 (d = 64, P = 4, L = 4), with the default tile and with 1024 to 4096 tiles of one sub-chunk each, every gradient is still inside the same tolerance (`test_long_sequences`), and the error does not grow with T: from T = 1024 to 262144 the largest dv error stays at 0.84-0.93 of the bound and dq and dk at 0.12-0.81.

Not done: a tensor-core (v2b) backward.
`tensor_cores=True` in the wrapper runs the v2b forward with the v2a backward.

## Kernels (v2a)

1. `tile_sums_kernel` (K1): grid (tiles·L, B·H), 256 threads.
   It is the non-causal bucket build: it calls `stage_tokens` and `accumulate_stage` from `race_internal.cuh`, and only the outer tile loop is local, because the non-causal kernel fixes the tile at `kBuildTileTokens` = 2048 while the causal tile length is chosen at run time.
2. `tile_scan_kernel` (K2): one thread per float of a tile's slice (all streams at once), each walking the tiles in index order and writing exclusive prefixes in place, 8 loads in flight per thread.
   The order is fixed, so the scan is bitwise reproducible.
3. `output_pass_kernel` (K3): grid (tiles, B·H), 256 threads, one CTA per tile.
   It loads the tile's prefix into shared memory and walks the tile's sub-chunks of C tokens in order.
   Per sub-chunk: stage Q, K, V (16-byte loads); Φ_Q and Φ_K (one thread per (side, table, token), rows past the end get Φ_K = 0); G = tril(Φ_Q Φ_Kᵀ) with Den = Φ_Q·A + rowsum(G) folded in by a half-warp shuffle; Num = Φ_Q B + G V, times 1/Den, stored as bf16; then A += colsum(Φ_K) and B += Φ_Kᵀ V.
   The products use register micro-tiles of at most 16 accumulators per thread on a 16×16 thread grid, with 5 barriers per sub-chunk and no atomics.
   Shared memory stores tokens, G rows and the V and state columns in a permuted order, so the values a thread uses in one step of a product are adjacent: one 8- or 16-byte load per operand per step instead of one 4-byte load per value (the comment above `OutputSmemLayout` in `kernels/race_causal_fwd.cu` has the slots, strides and bank analysis).

Tile length T_blk (both variants): the smallest power of two ≥ C whose state traffic 16·S·(d+1)/T_blk bytes per token is at most 5% of the 12·d bytes of Q/K/V/O traffic (2048 for config A, 4096 for config B), shrunk for short sequences to about 4 waves of K3 CTAs, never below C.
Sub-chunk C (v2a): 64 when 64·d ≤ 4096 and the L = 4 footprint fits 99 KiB (the sm_89 limit), else 32; so C = 64 for d = 64 with P ≤ 4 and C = 32 otherwise. v2b uses C = 32 throughout (see the v2b section).

## Workspace and shared memory

Workspace: fp32 [tiles, B·H, L, R·(d+1)], the non-causal layout: in each slice B[r][c] is at r·d + c and A[r] at R·d + r.
Example: T = 2²¹, B·H = 8, config A (d = 64, P = 4, L = 4, T_blk = 2048): 1024 · 8 · 4 · 1040 floats = 130 MiB.

v2a K3 dynamic shared memory (KiB) by (d, P) for L = 1..4; the opt-in limits are 99 (L40S), 163 (A100) and 227 (H100):

| d | P | C | L = 1 | L = 2 | L = 3 | L = 4 |
|---|---|---|---|---|---|---|
| 64 | 1 | 64 | 27.5 | 29.3 | 31.1 | 32.9 |
| 64 | 4 | 64 | 39.1 | 52.4 | 65.7 | 79.0 |
| 64 | 5 | 32 | 30.1 | 47.75 | 65.4 | 83.0 |
| 128 | 4 | 32 | 38.4 | 52.6 | 66.8 | 81.0 |
| 128 | 5 | 32 | 51.1 | 78.0 | 104.9 | 131.75 |

Regions (R = C/16): x_q and x_k bf16 [C][d+2], with G fp32 [C][C+R] and 1/Den on top of them once Φ exists; x_v bf16 [C][d+4] (d = 64) or [C][d] (d = 128); the planes; Φ fp32 [S][2C+R] (the Φ_Q and Φ_K slots of feature s side by side, one padding); B fp32 [S][d]; A fp32 [S].
The two CTAs of d = 128, P = 4, L = 4 still fill an A100 SM exactly (2 × (81 + 1) KiB); d = 64, P = 3, L = 1 no longer fits three CTAs in a 100 KiB SM (32.7 KiB, was 32.3).

d = 128, P = 5 with L ≥ 3 does not fit L40S; the binding refuses it there with a message and the GPU tests skip it.
The plan's DV_SPLIT fallback for that case is not implemented.

## v2a registers (nvcc 12.8, -O3, -Xptxas -v)

| kernel | sm_80 | sm_89 | sm_90 | spills |
|---|---|---|---|---|
| `tile_sums_kernel<d, P>` | 31-61 | 38-64 | 31-63 | 0 |
| `tile_scan_kernel` | 47 | 47 | 47 | 0 |
| `output_pass_kernel<64, 1..4, 64>` | 75-78 | 75-78 | 78-80 | 0 |
| `output_pass_kernel<64, 5, 32>` | 78 | 78 | 79 | 0 |
| `output_pass_kernel<128, 1..5, 32>` | 76-80 | 76-80 | 77-80 | 0 |

K3 uses `__launch_bounds__(256, 3)` (at most 80 registers).
A 64-register cap would spill in several instantiations and would not add a resident CTA, because at the benchmarked shapes shared memory already limits K3 to 1 CTA per SM on L40S and 2 on A100 and H100.

## Build, test, benchmark

From this directory, with the project venv:

```bash
python build.py                                                        # JIT build, prints the ptxas report
python -m pytest -q tests/test_reference.py tests/test_kernel_layout.py   # CPU, a few seconds
python -m pytest -q tests/test_forward_cuda.py                         # GPU
python -m pytest -q tests/test_backward_reference.py                   # CPU, backward derivation, ~10 s
python -m pytest -q tests/test_backward_cuda.py                        # GPU, backward, ~5 s on an L4
RACE_CAUSAL_ARCHS=89 python build.py                                   # sm_89 only, a ~40 s build for iterating
RACE_CAUSAL_HUGE=1 python -m pytest -q tests/test_forward_cuda.py -k 2_to_the_31   # 2^31 elements, ~25 GB
python bench/bench_causal.py                                           # v2a, T = 2^14 .. 2^21, B·H = 8
python bench/bench_causal.py --variant v2b                             # v2b, same table
```

Run each test directory on its own: `src/noncausal` also has a `reference.py` and a `tests/test_reference.py`.

Compile-only check without a GPU or torch (run from `kernels/`, with `src/noncausal/kernels` present at its relative path):

```bash
nvcc -std=c++17 -O3 -arch=sm_80 -Xptxas -v -c race_causal_fwd.cu
```

## Tolerances

The GPU tests compare the bf16 output with the fp64 reference on the same bf16-rounded inputs.
Let F be the largest and F_rms the RMS of |bf16(O_ref) − O_ref|, the rounding error a perfect kernel cannot avoid.
v2a must reach max error ≤ 1.1·F and RMS error ≤ 1.05·F_rms, and v2b max error ≤ 2.5·F and RMS error ≤ 2·F_rms (plan section 2.4), plus tiny absolute allowances that only matter when F is 0.
v2b against v2a must agree within the sum of the two bounds, (2.5 + 1.1)·F and (2 + 1.05)·F_rms: both are compared with the same reference, and two correct outputs that round a nearby value in opposite directions already differ by up to 3·F.
The derivations are in `tests/causal_numerics.py`.
Over the reference test's grid (d, P, L, T, B·H and three β) on the A10G the worst cases were 1.00·F and 1.00·F_rms for v2a, 1.69·F (d = 64, P = 2, L = 4, T = 2047, β = 1) and 1.42·F_rms (d = 128, P = 5, L = 2, T = 20000, β = 1) for v2b, and 2.33·F and 1.53·F_rms for v2b against v2a.
Structural tests, for both variants: constant V must come back exactly (v2b with the hi/lo carry), O₀ = v₀ at T = 1, rows up to i are bitwise unchanged when later tokens change, runs are bitwise identical, runs with different T_blk agree within one bf16 ulp, NaN in other streams does not leak, and the debug prefix states match the emulation (for v2b within the bf16 rounding of Φ_K, 2⁻⁸ per term, against an emulation with the kernel's effective planes W_hi + W_lo).

## v2b: tensor cores

v2a computes every product on fp32 CUDA cores, so its error is limited by the bf16 output rounding alone, and a wrong mask, boundary, scan offset or tail shows up as a clear failure.
On the A10G it is compute-bound at P = 4, L = 4 (its output pass was MIO-throttled at 16.7% occupancy); v2b exists to fix that.
v2b replaces K1 and K3 with `nvcuda::wmma` kernels (bf16 16×16×16 fragments, fp32 accumulation) and keeps K2, the workspace layout and the tile logic.
The kernel file's header comment (`kernels/race_causal_fwd_tc.cu`) documents the shared-memory layout, the warp mapping and the reasons for each choice; the summary:

- **On tensor cores:** the projection U = X Wᵀ (W as bf16 hi + lo), G = Φ_Q Φ_Kᵀ over the 16×16 tiles on or below the diagonal, the intra term (G_hi + G_lo) V, the carry Φ_Q (B_hi + B_lo) (`RACE_CAUSAL_PRECISE_CARRY`, on by default), and the state update B += Φ_Kᵀ V, whose fp32 master stays in accumulator fragments for the whole tile.
- **On CUDA cores:** tanh, the sigmoid pairs and the corner products (a product tree, bitwise equal to v2a's order), the causal mask and the hi/lo splits, Den = Φ_Q·A + rowsum(G_hi + G_lo), A += colsum(Φ_K), and the division.
- **Precision:** Φ_Q and Φ_K are rounded to bf16 (unit roundoff 2⁻⁸); everything else carries about 16 significant bits or more.
  Den sums exactly the weights the tensor cores apply to V, so a constant V comes back exactly.
  G is split into hi + lo, which the design did not plan: with G rounded to bf16 alone, the first rows of a sequence (queries that see few keys) reached 2.74·F against the 2.5·F bound (details in `tests/causal_numerics.py`).
- **Launch shape:** C = 32 for every (d, P).
  The output pass runs 2 CTAs of 8 warps per SM for d = 64 with P ≤ 4 (48.8 KiB each at L = 4) and 1 CTA of 16 warps otherwise; the tile sums run 8 warps (16 for d = 128, P = 5).
  Two CTAs per SM overlap one CTA's CUDA-core phases with the other's tensor-core phases, which measured faster than one larger CTA.
  L is a template parameter of the v2b kernels (80 instantiations per architecture), so strides and fragment loops are compile-time constants.
- **Per sub-chunk:** 6 barriers in the output pass (staged rows, U, Φ, G, Num, update) and 4 in K1; the next sub-chunk's Q, K, V are loaded into registers during the current one.

v2b K3 shared memory (KiB, dynamic) by (d, P) for L = 1..4, and resident CTAs per SM on a 100 KiB SM (A10G, L40S) at L = 4:

| d | P | C | warps | CTAs/SM | L = 1 | L = 2 | L = 3 | L = 4 |
|---|---|---|---|---|---|---|---|---|
| 64 | 1-2 | 32 | 8 | 2 | 36.6 | 36.6 | 36.6 | 36.6 |
| 64 | 3 | 32 | 8 | 2 | 36.6 | 36.6 | 40.6 | 40.6 |
| 64 | 4 | 32 | 8 | 2 | 36.6 | 40.6 | 44.7 | 48.8 |
| 64 | 5 | 32 | 16 | 1 | 48.6 | 56.8 | 68.9 | 85.5 |
| 128 | 1-2 | 32 | 16 | 1 | 66.6 | 66.6 | 66.6 | 66.6 |
| 128 | 3 | 32 | 16 | 1 | 66.6 | 66.6 | 74.6 | 74.6 |
| 128 | 4 | 32 | 16 | 1 | 66.6 | 74.6 | 82.7 | 90.8 |
| 128 | 5 | 32 | 16 | A100 / H100 only | 74.6 | 90.8 | 106.9 | 131.5 |

v2b K1 needs 21.6-30.5 KiB (d = 64) and 33.6-50.5 KiB (d = 128).
d = 128, P = 5 with L ≥ 3 does not fit a 99 KiB GPU in either variant.

v2b registers (nvcc 12.8, -O3; both kernels are capped at 128 per thread, the budget of 512 resident threads):

| kernel | sm_80 | sm_86 | sm_89 | sm_90 | spills |
|---|---|---|---|---|---|
| `output_pass_tc_kernel`, d = 64, P ≤ 4 (8 warps) | 104-128 | 106-128 | 106-128 | 102-126 | 0 |
| `output_pass_tc_kernel`, d = 64, P = 5 and d = 128 (16 warps) | 110-128 | 112-128 | 112-128 | 110-128 | 0 |
| `tile_sums_tc_kernel`, d = 64 | 92-128 | 92-128 | 92-128 | 90-128 | 0 |
| `tile_sums_tc_kernel`, d = 128 | 126-128 | 126-128 | 126-128 | 126-128 | 0 |

`RACE_CAUSAL_PRECISE_CARRY=0 python build.py` builds v2b with the single bf16 carry (as the separate extension `race_causal_v2_single_carry`); the default is the hi/lo carry.
That build also compiles with no spills on the four architectures, and its v2b tests pass on the A10G (574 passed, 1 skipped: the opt-in 2³¹-element test).
Without B_lo, d = 128, P = 5, L = 4 needs 97.5 KiB and fits a 99 KiB GPU; the tile-length agreement check is not applied to that build, for the reason in `tests/causal_numerics.py`.

### Measured on an A10G

A10G (sm_86, 600 GB/s), torch 2.10, CUDA 12.8; `bench/bench_causal.py --skip-baseline`, B·H = 8, β = 1/√d, median of 20 runs after 5 warmups, each variant timed while no other process used the GPU.
GB/s and % of peak use the model bytes 12·d + 16·S·(d+1)/T_blk per token with each variant's own T_blk, so the two variants' bytes differ slightly where their tile lengths differ.

| d, P, L | T | T_blk v2a / v2b | v2a ms | v2b ms | speedup | v2b Mtok/s | v2b GB/s | v2a % peak | v2b % peak | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 64, 4, 4 | 2¹⁴ | 256 / 128 | 1.231 | 0.462 | 2.66× | 283.8 | 365.6 | 18.2% | 60.9% | 0.08 |
| 64, 4, 4 | 2¹⁵ | 512 / 256 | 2.365 | 0.722 | 3.28× | 362.9 | 373.0 | 16.6% | 62.2% | 0.14 |
| 64, 4, 4 | 2¹⁶ | 1024 / 512 | 4.637 | 1.243 | 3.73× | 421.9 | 378.9 | 15.7% | 63.1% | 0.27 |
| 64, 4, 4 | 2¹⁷ | 2048 / 1024 | 9.168 | 2.263 | 4.05× | 463.3 | 386.0 | 15.3% | 64.3% | 0.52 |
| 64, 4, 4 | 2¹⁸ | 2048 / 2048 | 17.361 | 4.305 | 4.03× | 487.2 | 390.0 | 16.1% | 65.0% | 1.02 |
| 64, 4, 4 | 2¹⁹ | 2048 / 2048 | 34.735 | 8.560 | 4.06× | 490.0 | 392.3 | 16.1% | 65.4% | 2.03 |
| 64, 4, 4 | 2²⁰ | 2048 / 2048 | 70.380 | 16.984 | 4.14× | 493.9 | 395.4 | 15.9% | 65.9% | 4.06 |
| 64, 4, 4 | 2²¹ | 2048 / 2048 | 140.938 | 33.891 | 4.16× | 495.0 | 396.3 | 15.9% | 66.0% | 8.13 |
| 128, 4, 4 | 2¹⁴ | 256 / 256 | 2.038 | 0.842 | 2.42× | 155.7 | 319.5 | 22.0% | 53.3% | 0.14 |
| 128, 4, 4 | 2¹⁵ | 512 / 512 | 3.918 | 1.450 | 2.70× | 180.7 | 324.2 | 20.0% | 54.0% | 0.27 |
| 128, 4, 4 | 2¹⁶ | 1024 / 1024 | 7.601 | 2.674 | 2.84× | 196.1 | 326.4 | 19.1% | 54.4% | 0.52 |
| 128, 4, 4 | 2¹⁷ | 2048 / 2048 | 15.038 | 5.004 | 3.01× | 209.5 | 335.4 | 18.6% | 55.9% | 1.02 |
| 128, 4, 4 | 2¹⁸ | 2048 / 2048 | 28.430 | 9.212 | 3.09× | 227.7 | 364.4 | 19.7% | 60.7% | 2.03 |
| 128, 4, 4 | 2¹⁹ | 2048 / 2048 | 57.250 | 18.234 | 3.14× | 230.0 | 368.2 | 19.5% | 61.4% | 4.06 |
| 128, 4, 4 | 2²⁰ | 2048 / 2048 | 114.921 | 36.314 | 3.16× | 231.0 | 369.7 | 19.5% | 61.6% | 8.13 |
| 128, 4, 4 | 2²¹ | 2048 / 2048 | 228.787 | 71.867 | 3.18× | 233.4 | 373.6 | 19.6% | 62.3% | 16.25 |

Peak memory is the same for both variants (the v2b columns are shown; v2a matches within 0.01 GiB).
v2b picks shorter tiles than v2a at the shortest T because its output pass fits 2 CTAs per SM.

Nsight Compute (`--set full`), d = 64, P = 4, L = 4, T = 2¹⁸, B·H = 8 (clocks locked by ncu):

| kernel | ms | DRAM % | SM % | tensor pipe % | occupancy achieved / theoretical | registers | CTAs / SM | top stalls |
|---|---|---|---|---|---|---|---|---|
| v2a K1 `tile_sums_kernel` | 6.32 | 18.2 | 86.0 | 0 | 96.2 / 100 | 40 | 6 | short scoreboard 29%, not selected 24% |
| v2b K1 `tile_sums_tc_kernel` | 1.15 | 89.6 | 54.7 | 16.4 | 32.3 / 33.3 | 110 | 2 | barrier 39%, wait 15% |
| K2 `tile_scan_kernel` (shared) | 0.10 | 65-69 | 4.1 | 0 | 26-27 / 83.3 | 47 | | long scoreboard 95% |
| v2a K3 `output_pass_kernel` | 10.94 | 18.7 | 85.6 | 0 | 16.7 / 16.7 | 80 | 1 | MIO throttle 31%, selected 21% |
| v2b K3 `output_pass_tc_kernel` | 3.04 | 67.0 | 61.4 | 21.1 | 32.3 / 33.3 | 128 | 2 | barrier 19%, wait 18%, math pipe throttle 15%, short scoreboard 12% |

The tensor-pipe column is `sm__pipe_tensor_op_hmma_cycles_active` as a share of active cycles.
DRAM traffic per kernel: v2b K1 618 MB (v2a 687 MB), v2b K3 1.22 GB (v2a 1.23 GB), against the 1.07 GB of Q, K, V and O plus the 34 MB workspace K3 must move.
For d = 128, P = 4, L = 4 the v2b K1 takes 2.22 ms at 92.6% of DRAM peak and K3 6.77 ms at 60.5%.

What limits v2b now: K1 is at 90% of DRAM peak, so it is done; K3 moves the right bytes but reaches 67% of peak because each CTA's phases are separated by 6 barriers per 32 tokens and the tensor pipe is busy only 21% of the time.
The wmma API costs K3 instructions that raw `mma.sync` would not: fragment loads from shared memory compile to generic 32-bit loads (not `ldmatrix`), row-major B and column-major A operands add `movmatrix` transposes, and every element-wise step is a store_matrix_sync and reload through scratch (53 M shared-memory bank conflicts in K3 against 17 M in v2a).
The next steps are `ldmatrix` + `mma.sync` with documented fragment layouts (the design's v2b-3), which removes the scratch round trips of the G mask, the division and the hi/lo splits, and measuring C = 64 with 2 CTAs per SM on the 164 KiB and 228 KiB SMs of A100 and H100.

## Known untested

- v2a and v2b have run on an A10G (sm_86), an L40S (sm_89), an A100 (sm_80) and an H100 (sm_90).
  See `benchmarks/a100_tensor_cores.md`, `benchmarks/l40s_run.md` and `benchmarks/h100_run.md`.
- v2b with the default hi/lo carry for d = 128, P = 5 with L ≥ 3 needs more than 99 KiB of shared memory and has only been compiled; its output pass without the register prefetch (`TcTraits::prefetch_rows`) has run on the A10G only in the single-carry build.
- The v2b launch shapes were chosen from A10G measurements for the smallest per-SM shared memory of the targets; with 164 KiB (A100) or 228 KiB (H100) per SM, C = 64 with 2 CTAs per SM might be faster and has not been measured.
- compute-sanitizer has run on the default build only, not on the single-carry build.
- The 2³¹-element offset test needs about 25 GB and is opt-in; it has not been run (the A10G has 24 GB).
- β ≳ 30 gives non-finite outputs for some early tokens: Den can fall below 2⁻¹²⁸, where 1 / Den overflows to inf.
