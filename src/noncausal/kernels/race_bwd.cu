// Non-causal RACE Attention backward pass: four kernels plus host launchers.
// The derivation, with every symbol used below, is in BACKWARD_DERIVATION.md.
//
// Per head, with g_i = dO_i and the forward's reduced A_l, B_l:
//   query side   y_l[r] = B_l[r] . g_i,  Den_i = sum phi A,  gNum_i = sum phi y
//                1 / Den_i and dDen_i = -gNum_i / Den_i^2
//                dphi_q[r] = y_l[r] / Den_i + A_l[r] dDen_i
//   bucket grads dB_l[r] = sum_i phi_l(q_i)[r] g_i / Den_i,  dA_l[r] = sum_i phi_l(q_i)[r] dDen_i
//   key side     dv_j = sum_l sum_r phi_l(k_j)[r] dB_l[r]
//                dphi_k[r] = dB_l[r] . v_j + dA_l[r]
//   both sides   h_t = sum_r phi[r] dphi[r] c_{r,t}   (c from corner_coefficient)
//                dx += beta h_t (1 - u_t^2) w_{l,t},  d beta += u_t h_t
//
// Kernels:
//   1. query_grad_kernel: one CTA per (query tile, head), one warp per query
//      token, A and B in shared memory like the forward query kernel. Three
//      passes over the tables per token: hash, then y and Den, gNum (which
//      sum over all tables), and only then dphi and the chain rule. Writes
//      dq, the per-token pair (1 / Den, dDen), and one beta partial per CTA.
//   2. bucket_build_kernel<D, P, true> (race_internal.cuh): the forward's
//      bucket build over (q_i, g_i) with per-token weights, so dB and dA
//      reuse its register-resident ownership and staging unchanged.
//   3. race_bucket_reduce (race_fwd.cu): the same deterministic tree reduce.
//   4. key_grad_kernel: one CTA per (key tile, head), one warp per key token,
//      dA and dB in shared memory. Writes dk, dv and one beta partial per CTA.
//      Also two passes per token (hash every table, then the gradients), so
//      the key row is dead during the gradient sweep.
//   5. beta_grad_reduce_kernel: one CTA sums all beta partials in a fixed order.
//
// Why dq and dB/dA are separate kernels: dB_l needs 1 / Den_i and dDen_i,
// which need every table, while the build owns one table per CTA to keep its
// accumulators in registers (L * R * D / 256 = up to 64 per thread for all
// tables at once). Splitting costs a second read of q and dO (the L build
// CTAs of a tile share it through L2) and an 8-byte weight per token.
//
// Nothing is saved from the forward except its reduced A, B (L * R * (D + 1)
// floats per head): O is never needed because gNum = g . Num is formed from
// the y values that dphi_q needs anyway, and Den is recomputed from A.
//
// Per-token dot products over D against every corner (y and dB . v) are
// reduce-scatters (corner_reduce_scatter): each lane dots its D / 32 columns
// against all R rows, and R - 1 + (5 - P) shuffles leave lane r with the sum
// for corner r & (R - 1). All per-corner values are held in this corner
// layout, so lanes r >= R carry copies and sums over corners are butterflies
// over the low P lane bits (corner_allreduce_sum).
//
// The hash pass gives each (table, plane) its own lane for tanh and the
// sigmoids (hash_planes_to_scratch), so a token costs one set of activations
// per lane instead of L * P; the values land in per-warp scratch.
// On the key side the chain rule back through phi does the same
// (hash_grads_to_scratch): lane l * P + t sums h_t = sum_r phi[r] dphi[r]
// c_{r,t} serially from the scratch, in the butterfly's pairing, instead of
// all lanes running one butterfly per plane.
//
// Precision and reproducibility rules are the forward's (race_fwd.cu).
#include "race_bwd.h"

#include <algorithm>
#include <cstdint>

#include "race_common.cuh"
#include "race_internal.cuh"

namespace race {
namespace {

using detail::bf16;
using detail::bucket_build_kernel;
using detail::ceil_div;
using detail::Dims;
using detail::dispatch_shape;
using detail::kDefaultDynamicSmemBytes;
using detail::kThreads;
using detail::kWarps;
using detail::round_up4;
using detail::token_row_offset;

// Register budget of the two per-token kernels, stated as a launch bound:
// 4 CTAs of 256 threads fill the 64K-register file at 64 registers per
// thread. Without it ptxas picks its own occupancy target (48 registers on
// sm_90 for several instantiations) and spills a few bytes to reach it; with
// it, every instantiation compiles to at most 64 registers and no spills.
// Shared memory, not registers, is what limits residency for large L * R.
constexpr int kMinBlocksPerSm = 4;

// The first pass gives each (table, plane) its own lane.
static_assert(detail::kMaxTables * detail::kMaxPlanes <= kWarpSize, "too many planes for a warp");

// Dynamic shared memory of the two per-token kernels, in floats: the reduced
// buckets of one head ([L][R][D], then [L][R] masses), all planes [L][P][D],
// then kWarps per-warp scratch regions of `scratch_stride` floats. Same
// layout and reasoning as the forward's QuerySmem; every region starts at a
// multiple of 4 floats for the float4 reads.
template <int D, int P>
struct TotalsSmem {
    static constexpr int kCorners = Dims<D, P>::kCorners;
    __host__ __device__ static int buckets(int) { return 0; }
    __host__ __device__ static int mass(int num_tables) { return num_tables * kCorners * D; }
    __host__ __device__ static int planes(int num_tables) {
        return mass(num_tables) + round_up4(num_tables * kCorners);
    }
    __host__ __device__ static int scratch(int num_tables) {
        return planes(num_tables) + num_tables * P * D;
    }
    __host__ __device__ static int total_floats(int num_tables, int scratch_stride) {
        return scratch(num_tables) + kWarps * scratch_stride;
    }
};

// Per-warp scratch of the two per-token kernels, in floats, rewritten for
// every token: one block of kTableFloats per table, each field starting at a
// multiple of 4 floats. The first pass over the tables fills probs and hash,
// later passes read them:
//   probs        [R]     phi_l[r], written by lanes 0..R-1
//   hash         [3][P]  u_t, sigmoid(2 beta u_t), sigmoid(-2 beta u_t),
//                        written by lane l * P + t (lane t where the tables
//                        are hashed one at a time, kHashOneTableAtATime)
//   plane_grads  [P]     query side: dL/dz_{l,t} for z = w_{l,t} . x, written by
//                        lanes 0..P-1; key side: h_t = sum_r phi[r] dphi[r] c_{r,t},
//                        written by lane l * P + t
//   corner_grads [R]     y_l[r] = B_l[r] . g (query side only)
// On the key side, lanes 0..R-1 overwrite probs with phi[r] dphi[r] at slot
// corner_tree_slot(r) before the chain rule; no later pass reads phi.
// The field offsets are compile-time constants and a table's block is one
// constant stride from the last, so the table loops index the scratch with
// one pointer increment instead of recomputing num_tables-dependent offsets.
// Keeping u and the sigmoids here means the later passes evaluate no
// transcendentals and no token row stays live across the table loops, and
// staging dL/dz or h here lets the row gradient sum_l sum_t dL/dz_{l,t}
// w_{l,t} run as a separate short loop instead of holding its accumulators
// and plane slices across the corner sums. Together with reciprocal() below
// this keeps every instantiation within 64 registers and free of spills.
template <int D, int P, bool kWithCornerGrads>
struct TokenScratch {
    static constexpr int kCorners = Dims<D, P>::kCorners;
    static constexpr int kProbs = 0;
    static constexpr int kHash = kProbs + round_up4(kCorners);
    static constexpr int kPlaneGrads = kHash + round_up4(3 * P);
    static constexpr int kCornerGrads = kPlaneGrads + round_up4(P);
    static constexpr int kTableFloats = kCornerGrads + (kWithCornerGrads ? round_up4(kCorners) : 0);
    __host__ __device__ static int stride(int num_tables) { return num_tables * kTableFloats; }
};

// 1 / x for 0 < x < 2^126, accurate to 1 ulp, without a subroutine call.
// NaN propagates; 0 and inf are outside the contract (both give NaN). The
// IEEE division 1.0f / x compiles to an inline fast path plus a call for
// out-of-range operands, and a call forces the live registers around it into
// local memory (this made several instantiations spill). This is that fast
// path, the hardware approximation refined by one Newton step with an exact
// fma residual, with subnormal x first scaled by 2^24 into the range where
// the approximation is accurate. A result above FLT_MAX overflows to inf, as
// the division would.
__device__ __forceinline__ float reciprocal(float x) {
    constexpr float kScale = 16777216.0f;          // 2^24
    constexpr float kMinNormal = 1.17549435e-38f;  // FLT_MIN
    const bool subnormal = x < kMinNormal;
    const float scaled = subnormal ? x * kScale : x;
    const float approx = __fdividef(1.0f, scaled);
    const float refined = fmaf(approx, fmaf(-scaled, approx, 1.0f), approx);
    return subnormal ? refined * kScale : refined;
}

// sigmoid_pair (race_common.cuh) with reciprocal() in place of the division:
// the same formulas, so the values agree with the forward's to about 1 ulp.
__device__ __forceinline__ void sigmoid_pair_no_call(float z, float& prob_plus,
                                                     float& prob_minus) {
    const float e = expf(-fabsf(z));
    const float large = reciprocal(1.0f + e);
    const float small = e * large;
    prob_plus = z >= 0.0f ? large : small;
    prob_minus = z >= 0.0f ? small : large;
}

// First pass for `num_tables` tables: hashes the token row with the
// forward's hash and stores u, the sigmoids and phi into the warp's scratch.
// The dot products and butterflies run plane by plane as in the forward, and
// lane table * P + t keeps the sum of plane t of `table`. One tanhf and one
// sigmoid pair per lane then cover all L * P <= 32 planes at once; evaluating
// them plane by plane would repeat the same value in all 32 lanes. u is
// bitwise the forward's and, with the reciprocal in the sigmoids, phi agrees
// to a few ulp: it is the same product in the same plane order, read back
// from the scratch after the __syncwarp.
template <int D, int P, typename Scratch>
__device__ __forceinline__ void hash_planes_to_scratch(const float (&row)[D / kWarpSize],
                                                       const float* planes_s, float beta,
                                                       int lane, int corner, int num_tables,
                                                       float* scratch) {
    constexpr int kVec = D / kWarpSize;
    constexpr int kCorners = 1 << P;
    float plane_sum = 0.0f;
#pragma unroll 1
    for (int table = 0; table < num_tables; ++table) {
#pragma unroll
        for (int t = 0; t < P; ++t) {
            float plane_slice[kVec];
            load_f32_vec<kVec>(planes_s + (table * P + t) * D + lane * kVec, plane_slice);
            float partial = 0.0f;
#pragma unroll
            for (int j = 0; j < kVec; ++j) partial = fmaf(row[j], plane_slice[j], partial);
            const float sum = warp_allreduce_sum(partial);
            if (lane == table * P + t) plane_sum = sum;
        }
    }
    const float projection = tanhf(plane_sum);
    float prob_plus;
    float prob_minus;
    sigmoid_pair_no_call(2.0f * beta * projection, prob_plus, prob_minus);
    if (lane < num_tables * P) {
        const int table = lane / P;
        const int t = lane - table * P;
        float* table_hash = scratch + table * Scratch::kTableFloats + Scratch::kHash;
        table_hash[t] = projection;
        table_hash[P + t] = prob_plus;
        table_hash[2 * P + t] = prob_minus;
    }
    __syncwarp();  // hash written by lanes 0..L*P-1 is read by all lanes
#pragma unroll 1
    for (int table = 0; table < num_tables; ++table) {
        float* table_scratch = scratch + table * Scratch::kTableFloats;
        const float* table_hash = table_scratch + Scratch::kHash;
        float phi = 1.0f;
#pragma unroll
        for (int t = 0; t < P; ++t) {
            const bool plus = (corner >> (P - 1 - t)) & 1;
            phi *= table_hash[(plus ? P : 2 * P) + t];
        }
        if (lane < kCorners) table_scratch[Scratch::kProbs + lane] = phi;
    }
}

// Whether the first pass hashes one table per call instead of all tables in
// one. Hashing all tables in one call leaves query_grad_kernel<128, 5> with
// a few bytes of spills under the 64-register cap (sm_80 and sm_90, nvcc
// 12.8), so it evaluates the activations once per table instead. The values
// are the same either way.
template <int D, int P, bool kQuerySide>
constexpr bool kHashOneTableAtATime = kQuerySide && D == 128 && P == 5;

template <int D, int P, typename Scratch, bool kOneTableAtATime>
__device__ __forceinline__ void hash_to_scratch(const float (&row)[D / kWarpSize],
                                                const float* planes_s, float beta, int lane,
                                                int corner, int num_tables, float* scratch) {
    if constexpr (kOneTableAtATime) {
#pragma unroll 1
        for (int table = 0; table < num_tables; ++table) {
            hash_planes_to_scratch<D, P, Scratch>(row, planes_s + table * P * D, beta, lane,
                                                  corner, 1,
                                                  scratch + table * Scratch::kTableFloats);
        }
    } else {
        hash_planes_to_scratch<D, P, Scratch>(row, planes_s, beta, lane, corner, num_tables,
                                              scratch);
    }
}

// Copies one head's reduced bucket sums (the L contiguous workspace slices
// starting at `head_totals`) and all planes into shared memory. Block-strided;
// the caller synchronizes before reading.
template <int D, int P>
__device__ __forceinline__ void load_totals(const float* __restrict__ head_totals,
                                            const float* __restrict__ planes, int num_tables,
                                            float* buckets_s, float* mass_s, float* planes_s) {
    constexpr int kCorners = Dims<D, P>::kCorners;
    constexpr int kSliceFloats = Dims<D, P>::kSliceFloats;
    constexpr int kBucketFloats = kCorners * D;
    for (int i = threadIdx.x; i < num_tables * kSliceFloats; i += kThreads) {
        const int table = i / kSliceFloats;
        const int offset = i - table * kSliceFloats;
        const float value = head_totals[i];
        if (offset < kBucketFloats) {
            buckets_s[table * kBucketFloats + offset] = value;
        } else {
            mass_s[table * kCorners + offset - kBucketFloats] = value;
        }
    }
    for (int i = threadIdx.x; i < num_tables * P * D; i += kThreads) planes_s[i] = planes[i];
}

// Slot of corner r in the weighted-gradient field: r with its P bits
// reversed (an involution, so it also maps a slot back to its corner).
template <int P>
__host__ __device__ constexpr int corner_tree_slot(int corner) {
    int slot = 0;
    for (int bit = 0; bit < P; ++bit) slot |= ((corner >> bit) & 1) << (P - 1 - bit);
    return slot;
}

// Sum of value(slot) over kCount consecutive slots, halves first. The
// butterfly of corner_allreduce_sum adds corners r and r ^ o at offsets
// o = R / 2 down to 1, so corner bit b is the (P - b)-th level from the top
// of its tree. With the corners in bit-reversed slots, that is slot bit
// P - 1 - b, and the butterfly's tree is this halving tree over the slots.
// Every add rounds on its own. The halves are summed depth first, so slots
// are visited in order and at most log2(kCount) partial sums are live.
template <int kCount, int kFirst = 0, typename ValueFn>
__device__ __forceinline__ float slot_tree_sum(ValueFn&& value) {
    if constexpr (kCount == 1) {
        return value(kFirst);
    } else {
        // Two statements: `value` may load as it goes and relies on the slot
        // order, and the order of two call arguments is unspecified.
        const float low = slot_tree_sum<kCount / 2, kFirst>(value);
        const float high = slot_tree_sum<kCount / 2, kFirst + kCount / 2>(value);
        return __fadd_rn(low, high);
    }
}

// Pulls the corner gradients of every table back through phi:
//   h_t = sum_r phi[r] dphi[r] c_{r,t}
// Lane table * P + t reads the R weighted gradients phi[r] dphi[r] of its
// table (field kWeighted, corner r at slot corner_tree_slot(r), written by
// lanes 0..R-1) and stores h_t to the table's plane_grads field. The products
// and the pairing are those of the butterfly this replaces (a product of
// weighted gradient and coefficient, then corner_allreduce_sum), with no
// product fused into an add, so h_t has the same bits, and evaluating it
// once per lane instead of on all 32 lanes per plane saves the P shuffles
// and adds of each plane. The slots are read four at a time as the tree
// reaches them, which keeps the R = 32 case within the register budget.
template <int P, typename Scratch, int kWeighted>
__device__ __forceinline__ void hash_grads_to_scratch(float* scratch, int num_tables, int lane) {
    constexpr int kCorners = 1 << P;
    constexpr int kChunk = kCorners < 4 ? kCorners : 4;
    if (lane < num_tables * P) {
        const int table = lane / P;
        const int t = lane - table * P;
        float* table_scratch = scratch + table * Scratch::kTableFloats;
        const float prob_plus = table_scratch[Scratch::kHash + P + t];
        const float prob_minus = table_scratch[Scratch::kHash + 2 * P + t];
        const float* weighted = table_scratch + kWeighted;
        float chunk[kChunk];
        table_scratch[Scratch::kPlaneGrads + t] = slot_tree_sum<kCorners>([&](int slot) {
            if (slot % kChunk == 0) load_f32_vec<kChunk>(weighted + slot, chunk);
            const int r = corner_tree_slot<P>(slot);
            return __fmul_rn(chunk[slot % kChunk],
                             corner_coefficient<P>(prob_plus, prob_minus, r, t));
        });
    }
}

// Query side: pulls one table's corner gradients back through phi and tanh
// with one butterfly per plane on all lanes, u and the sigmoids read from
// the table's hash scratch ([3][P]):
//   h_t = sum_r phi[r] dphi[r] c_{r,t}
//   dL/dz_t = beta h_t (1 - u_t^2)   -> table_grad_z[t], written by lane t
//   beta_grad += u_t h_t
// `weighted_grad` is phi[corner] * dphi[corner] in corner layout. h_t, and so
// beta_grad and dL/dz_t, is bitwise identical on every lane. 1 - u^2 is one
// fma: its absolute error stays below 2^-23 even where tanh saturates, which
// is small against its natural scale of 1. The key side's per-lane sums
// (hash_grads_to_scratch) push several query_grad_kernel instantiations
// over 64 registers (nvcc 12.8), so the query side keeps this form.
template <int P>
__device__ __forceinline__ void hash_grad_to_scratch(float weighted_grad, const float* table_hash,
                                                     int corner, float beta, int lane,
                                                     float* table_grad_z, float& beta_grad) {
#pragma unroll
    for (int t = 0; t < P; ++t) {
        const float projection = table_hash[t];
        const float coef =
            corner_coefficient<P>(table_hash[P + t], table_hash[2 * P + t], corner, t);
        const float h = corner_allreduce_sum<P>(weighted_grad * coef);
        beta_grad = fmaf(projection, h, beta_grad);
        if (lane == t) table_grad_z[t] = beta * h * fmaf(-projection, projection, 1.0f);
    }
}

// Row gradient from the staged dL/dz: grad_row[j] = sum_l sum_t
// dL/dz_{l,t} w_{l,t}[lane * kVec + j], accumulated table-major, plane-minor.
template <int D, int P, typename Scratch>
__device__ __forceinline__ void projection_grads_to_row(const float* scratch,
                                                        const float* planes_s, int num_tables,
                                                        int lane,
                                                        float (&grad_row)[D / kWarpSize]) {
    constexpr int kVec = D / kWarpSize;
#pragma unroll
    for (int j = 0; j < kVec; ++j) grad_row[j] = 0.0f;
#pragma unroll 1
    for (int table = 0; table < num_tables; ++table) {
#pragma unroll
        for (int t = 0; t < P; ++t) {
            const float grad_z =
                scratch[table * Scratch::kTableFloats + Scratch::kPlaneGrads + t];
            float plane_slice[kVec];
            load_f32_vec<kVec>(planes_s + (table * P + t) * D + lane * kVec, plane_slice);
#pragma unroll
            for (int j = 0; j < kVec; ++j) grad_row[j] = fmaf(grad_z, plane_slice[j], grad_row[j]);
        }
    }
}

// Key side: the rest of the chain rule, from u_t and h_t in the scratch:
//   dL/dz_t = beta h_t (1 - u_t^2)
//   beta_grad += u_t h_t
//   grad_row[j] = sum_l sum_t dL/dz_{l,t} w_{l,t}[lane * kVec + j]
// all table-major, plane-minor. Every lane reads the same values, so
// beta_grad stays identical on all lanes. 1 - u^2 is one fma: its absolute
// error stays below 2^-23 even where tanh saturates, which is small against
// its natural scale of 1.
template <int D, int P, typename Scratch>
__device__ __forceinline__ void hash_grads_to_row(const float* scratch,
                                                  const float* planes_s, float beta,
                                                  int num_tables, int lane,
                                                  float (&grad_row)[D / kWarpSize],
                                                  float& beta_grad) {
    constexpr int kVec = D / kWarpSize;
#pragma unroll
    for (int j = 0; j < kVec; ++j) grad_row[j] = 0.0f;
#pragma unroll 1
    for (int table = 0; table < num_tables; ++table) {
        const float* table_scratch = scratch + table * Scratch::kTableFloats;
        float projection[P];
        float hash_grad[P];
        load_f32_vec<P>(table_scratch + Scratch::kHash, projection);
        load_f32_vec<P>(table_scratch + Scratch::kPlaneGrads, hash_grad);
#pragma unroll
        for (int t = 0; t < P; ++t) {
            beta_grad = fmaf(projection[t], hash_grad[t], beta_grad);
            const float grad_z =
                beta * hash_grad[t] * fmaf(-projection[t], projection[t], 1.0f);
            float plane_slice[kVec];
            load_f32_vec<kVec>(planes_s + (table * P + t) * D + lane * kVec, plane_slice);
#pragma unroll
            for (int j = 0; j < kVec; ++j) grad_row[j] = fmaf(grad_z, plane_slice[j], grad_row[j]);
        }
    }
}

// Sums the per-warp beta gradients of a CTA in warp order and writes the
// CTA's partial. Must be called by every thread of the CTA (it has a barrier);
// `beta_grad` is identical on all lanes of a warp.
__device__ __forceinline__ void write_beta_partial(float beta_grad, float* warp_beta_s,
                                                   float* __restrict__ beta_partial) {
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    if (lane == 0) warp_beta_s[warp] = beta_grad;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) total += warp_beta_s[w];
        *beta_partial = total;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: query side
// ---------------------------------------------------------------------------

// Grid: x = query tiles, y = batch_heads. `totals` is the forward's reduced
// A, B. beta_partials receives one value per CTA at [bh][tile].
template <int D, int P>
__global__ void __launch_bounds__(kThreads, kMinBlocksPerSm)
    query_grad_kernel(const bf16* __restrict__ queries, const bf16* __restrict__ grad_out,
                      const float* __restrict__ planes, const float* __restrict__ beta_ptr,
                      const float* __restrict__ totals, bf16* __restrict__ grad_queries,
                      float2* __restrict__ token_weights, float* __restrict__ beta_partials,
                      int seq_len, int num_tables) {
    using Layout = TotalsSmem<D, P>;
    using Scratch = TokenScratch<D, P, true>;
    constexpr int kCorners = Dims<D, P>::kCorners;
    constexpr int kVec = Dims<D, P>::kVec;
    constexpr int kBucketFloats = kCorners * D;

    extern __shared__ __align__(16) float smem[];
    __shared__ float warp_beta_s[kWarps];
    float* buckets_s = smem + Layout::buckets(num_tables);  // [L][R][D]
    float* mass_s = smem + Layout::mass(num_tables);        // [L][R]
    float* planes_s = smem + Layout::planes(num_tables);    // [L][P][D]

    const int bh = blockIdx.y;
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int corner = lane & (kCorners - 1);
    float* scratch = smem + Layout::scratch(num_tables) + warp * Scratch::stride(num_tables);
    float* lane_scratch = scratch + corner;  // this lane's corner in the table blocks
    const float* lane_mass = mass_s + corner;

    load_totals<D, P>(totals + static_cast<size_t>(bh) * num_tables * Dims<D, P>::kSliceFloats,
                      planes, num_tables, buckets_s, mass_s, planes_s);
    const float beta = *beta_ptr;
    __syncthreads();

    const int tile_begin = blockIdx.x * kQueryTileTokens;
    const int tile_end = min(seq_len, tile_begin + kQueryTileTokens);
    float beta_grad = 0.0f;  // identical on all lanes of the warp

    // Warp-uniform loop: only __syncwarp inside, no block barriers.
    for (int token = tile_begin + warp; token < tile_end; token += kWarps) {
        const size_t row = token_row_offset(bh, token, seq_len, D) + lane * kVec;
        // Pass 1: hash every table; the query row is not needed afterwards.
        // dO is loaded only after it, so that it is not live across the
        // hashing (see TokenScratch).
        {
            float query[kVec];
            load_bf16_vec<kVec>(queries + row, query);
            hash_to_scratch<D, P, Scratch, kHashOneTableAtATime<D, P, true>>(
                query, planes_s, beta, lane, corner, num_tables, scratch);
        }
        float grad[kVec];
        load_bf16_vec<kVec>(grad_out + row, grad);

        // Pass 2: y_l[r] = B_l[r] . g and the lane's shares of Den and gNum.
        // Each lane reads back only the phi it wrote itself (or, for lanes
        // >= R, the copy lane `corner` wrote, which the __syncwarp orders).
        __syncwarp();
        float den_partial = 0.0f;
        float grad_num_partial = 0.0f;
#pragma unroll 1
        for (int table = 0; table < num_tables; ++table) {
            const float* table_buckets = buckets_s + table * kBucketFloats + lane * kVec;
            const float corner_grad = corner_reduce_scatter<P>(lane, [&](int r) {
                float bucket[kVec];
                load_f32_vec<kVec>(table_buckets + r * D, bucket);
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < kVec; ++j) dot = fmaf(bucket[j], grad[j], dot);
                return dot;
            });
            float* table_lane = lane_scratch + table * Scratch::kTableFloats;
            if (lane < kCorners) table_lane[Scratch::kCornerGrads] = corner_grad;
            const float phi = table_lane[Scratch::kProbs];
            den_partial = fmaf(phi, lane_mass[table * kCorners], den_partial);
            grad_num_partial = fmaf(phi, corner_grad, grad_num_partial);
        }

        // Den = 0 only after fp32 underflow; the forward outputs 0 for such a
        // row, which does not depend on any input, so its gradient is 0 too.
        // dDen is formed as (gNum / Den) / Den: gNum / Den = g . O is bounded
        // by |g| max|v|, so only a true gradient overflow can overflow here.
        const float den = corner_allreduce_sum<P>(den_partial);
        const float grad_num = corner_allreduce_sum<P>(grad_num_partial);
        const float inv_den = den == 0.0f ? 0.0f : reciprocal(den);
        const float grad_den = -(grad_num * inv_den) * inv_den;
        __syncwarp();  // corner_grads written by lanes 0..R-1 is read by all lanes

        // Pass 3: dphi = y / Den + A dDen, then back through phi and tanh.
#pragma unroll 1
        for (int table = 0; table < num_tables; ++table) {
            float* table_scratch = scratch + table * Scratch::kTableFloats;
            const float* table_lane = lane_scratch + table * Scratch::kTableFloats;
            const float grad_phi = fmaf(table_lane[Scratch::kCornerGrads], inv_den,
                                        lane_mass[table * kCorners] * grad_den);
            hash_grad_to_scratch<P>(table_lane[Scratch::kProbs] * grad_phi,
                                    table_scratch + Scratch::kHash, corner, beta, lane,
                                    table_scratch + Scratch::kPlaneGrads, beta_grad);
        }
        __syncwarp();  // grad_z written by lanes 0..P-1 is read by all lanes

        float grad_query[kVec];
        projection_grads_to_row<D, P, Scratch>(scratch, planes_s, num_tables, lane, grad_query);
        store_bf16_vec<kVec>(grad_queries + row, grad_query);
        if (lane == 0) {
            token_weights[static_cast<size_t>(bh) * seq_len + token] =
                make_float2(inv_den, grad_den);
        }
        __syncwarp();  // scratch is rewritten by the next token
    }

    write_beta_partial(beta_grad, warp_beta_s,
                       beta_partials + static_cast<size_t>(bh) * gridDim.x + blockIdx.x);
}

// ---------------------------------------------------------------------------
// Kernel 4: key side
// ---------------------------------------------------------------------------

// Grid: x = key tiles, y = batch_heads. `grad_totals` is the reduced dA, dB
// (tile 0 of the gradient workspace). beta_partials receives one value per
// CTA at [bh][tile].
template <int D, int P>
__global__ void __launch_bounds__(kThreads, kMinBlocksPerSm)
    key_grad_kernel(const bf16* __restrict__ keys, const bf16* __restrict__ values,
                    const float* __restrict__ planes, const float* __restrict__ beta_ptr,
                    const float* __restrict__ grad_totals, bf16* __restrict__ grad_keys,
                    bf16* __restrict__ grad_values, float* __restrict__ beta_partials,
                    int seq_len, int num_tables) {
    using Layout = TotalsSmem<D, P>;
    using Scratch = TokenScratch<D, P, false>;
    constexpr int kCorners = Dims<D, P>::kCorners;
    constexpr int kVec = Dims<D, P>::kVec;
    constexpr int kBucketFloats = kCorners * D;

    extern __shared__ __align__(16) float smem[];
    __shared__ float warp_beta_s[kWarps];
    float* buckets_s = smem + Layout::buckets(num_tables);  // [L][R][D] dB
    float* mass_s = smem + Layout::mass(num_tables);        // [L][R] dA
    float* planes_s = smem + Layout::planes(num_tables);    // [L][P][D]

    const int bh = blockIdx.y;
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int corner = lane & (kCorners - 1);
    const int tree_slot = corner_tree_slot<P>(corner);
    float* scratch = smem + Layout::scratch(num_tables) + warp * Scratch::stride(num_tables);

    load_totals<D, P>(
        grad_totals + static_cast<size_t>(bh) * num_tables * Dims<D, P>::kSliceFloats, planes,
        num_tables, buckets_s, mass_s, planes_s);
    const float beta = *beta_ptr;
    __syncthreads();

    const int tile_begin = blockIdx.x * kQueryTileTokens;
    const int tile_end = min(seq_len, tile_begin + kQueryTileTokens);
    float beta_grad = 0.0f;  // identical on all lanes of the warp

    for (int token = tile_begin + warp; token < tile_end; token += kWarps) {
        const size_t row = token_row_offset(bh, token, seq_len, D) + lane * kVec;
        float value[kVec];
        load_bf16_vec<kVec>(values + row, value);
        {
            float key[kVec];
            load_bf16_vec<kVec>(keys + row, key);
            // Pass 1: hash every table; the key row is not needed afterwards.
            hash_to_scratch<D, P, Scratch, kHashOneTableAtATime<D, P, false>>(
                key, planes_s, beta, lane, corner, num_tables, scratch);
        }
        __syncwarp();  // every lane reads all R probabilities below

        // Pass 2, per table, one sweep over dB_l: dv += phi[r] dB_l[r] and the
        // partials of dB_l[r] . v, then dphi[r] = dB_l[r] . v + dA_l[r], and
        // phi[r] dphi[r] replaces phi[r], in its tree slot, for the chain rule.
        // Lane owns columns [lane * kVec, lane * kVec + kVec) of dk and dv.
        float grad_value[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) grad_value[j] = 0.0f;
#pragma unroll 1
        for (int table = 0; table < num_tables; ++table) {
            float* table_probs = scratch + table * Scratch::kTableFloats + Scratch::kProbs;
            const float* table_buckets = buckets_s + table * kBucketFloats + lane * kVec;
            // phi of four corners at a time; r is a constant after unrolling.
            float probs_chunk[4];
            const float corner_grad = corner_reduce_scatter<P>(lane, [&](int r) {
                float bucket[kVec];
                load_f32_vec<kVec>(table_buckets + r * D, bucket);
                float phi_r;
                if constexpr (kCorners >= 4) {
                    if (r % 4 == 0) load_f32_vec<4>(table_probs + r, probs_chunk);
                    phi_r = probs_chunk[r % 4];
                } else {
                    phi_r = table_probs[r];
                }
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    grad_value[j] = fmaf(phi_r, bucket[j], grad_value[j]);
                    dot = fmaf(bucket[j], value[j], dot);
                }
                return dot;
            });
            const float grad_phi = corner_grad + mass_s[table * kCorners + corner];
            const float weighted_grad = table_probs[corner] * grad_phi;
            __syncwarp();  // every lane has read this table's probs
            if (lane < kCorners) table_probs[tree_slot] = weighted_grad;
        }
        __syncwarp();  // the weighted gradients are read by lanes l * P + t
        hash_grads_to_scratch<P, Scratch, Scratch::kProbs>(scratch, num_tables, lane);
        __syncwarp();  // plane_grads written by lanes 0..L*P-1 is read by all lanes

        float grad_key[kVec];
        hash_grads_to_row<D, P, Scratch>(scratch, planes_s, beta, num_tables, lane, grad_key,
                                         beta_grad);
        store_bf16_vec<kVec>(grad_keys + row, grad_key);
        store_bf16_vec<kVec>(grad_values + row, grad_value);
        __syncwarp();  // scratch is rewritten by the next token
    }

    write_beta_partial(beta_grad, warp_beta_s,
                       beta_partials + static_cast<size_t>(bh) * gridDim.x + blockIdx.x);
}

// ---------------------------------------------------------------------------
// Kernel 5: beta gradient reduce
// ---------------------------------------------------------------------------

// One CTA. Thread t sums partials t, t + kThreads, ... serially, then a fixed
// pairwise tree over the threads; the order depends only on `count`.
__global__ void __launch_bounds__(kThreads)
    beta_grad_reduce_kernel(const float* __restrict__ partials, int64_t count,
                            float* __restrict__ grad_beta) {
    __shared__ float sums_s[kThreads];
    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < count; i += kThreads) sum += partials[i];
    sums_s[threadIdx.x] = sum;
    __syncthreads();
#pragma unroll
    for (int width = kThreads / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) sums_s[threadIdx.x] += sums_s[threadIdx.x + width];
        __syncthreads();
    }
    if (threadIdx.x == 0) *grad_beta = sums_s[0];
}

// Sets the dynamic shared memory limit when a launch needs more than the
// default. The 48 KB default bounds static plus dynamic shared memory, and
// both per-token kernels also hold warp_beta_s statically, so it counts
// toward the check (a dynamic size of exactly 48 KB already needs the
// opt-in).
template <typename Kernel>
cudaError_t opt_in_dynamic_smem(Kernel* kernel, size_t smem_bytes) {
    constexpr size_t kStaticSmemBytes = kWarps * sizeof(float);  // warp_beta_s
    if (smem_bytes + kStaticSmemBytes <= kDefaultDynamicSmemBytes) return cudaSuccess;
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(smem_bytes));
}

size_t round_up4(size_t n) { return (n + 3) & ~static_cast<size_t>(3); }

}  // namespace

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

int num_query_tiles(const ForwardShape& shape) {
    return ceil_div(shape.seq_len, kQueryTileTokens);
}

size_t token_weight_floats(const ForwardShape& shape) {
    return 2 * static_cast<size_t>(shape.batch_heads) * shape.seq_len;
}

size_t beta_partial_floats(const ForwardShape& shape) {
    return 2 * static_cast<size_t>(shape.batch_heads) * num_query_tiles(shape);
}

size_t backward_workspace_floats(const ForwardShape& shape) {
    return round_up4(workspace_floats(shape)) + round_up4(token_weight_floats(shape)) +
           beta_partial_floats(shape);
}

cudaError_t race_query_grad(const bf16* q, const bf16* grad_out, const float* planes,
                            const float* beta, const float* bucket_totals, bf16* grad_q,
                            float2* token_weights, float* beta_partials,
                            const ForwardShape& shape, cudaStream_t stream) {
    if (!is_supported(shape)) return cudaErrorInvalidValue;
    const dim3 grid(num_query_tiles(shape), shape.batch_heads);
    return dispatch_shape(shape, [&](auto dim, auto planes_count) {
        constexpr int D = decltype(dim)::value;
        constexpr int P = decltype(planes_count)::value;
        auto* kernel = query_grad_kernel<D, P>;
        const int scratch_stride = TokenScratch<D, P, true>::stride(shape.num_tables);
        const size_t smem_bytes =
            static_cast<size_t>(TotalsSmem<D, P>::total_floats(shape.num_tables, scratch_stride)) *
            sizeof(float);
        const cudaError_t err = opt_in_dynamic_smem(kernel, smem_bytes);
        if (err != cudaSuccess) return err;
        kernel<<<grid, kThreads, smem_bytes, stream>>>(q, grad_out, planes, beta, bucket_totals,
                                                       grad_q, token_weights, beta_partials,
                                                       shape.seq_len, shape.num_tables);
        return cudaGetLastError();
    });
}

cudaError_t race_bucket_grad_build(const bf16* q, const bf16* grad_out,
                                   const float2* token_weights, const float* planes,
                                   const float* beta, float* grad_workspace,
                                   const ForwardShape& shape, cudaStream_t stream) {
    if (!is_supported(shape)) return cudaErrorInvalidValue;
    const dim3 grid(num_build_tiles(shape) * shape.num_tables, shape.batch_heads);
    return dispatch_shape(shape, [&](auto dim, auto planes_count) {
        constexpr int D = decltype(dim)::value;
        constexpr int P = decltype(planes_count)::value;
        bucket_build_kernel<D, P, true><<<grid, kThreads, 0, stream>>>(
            q, grad_out, token_weights, planes, beta, grad_workspace, shape.seq_len,
            shape.batch_heads, shape.num_tables);
        return cudaGetLastError();
    });
}

cudaError_t race_key_grad(const bf16* k, const bf16* v, const float* planes, const float* beta,
                          const float* grad_totals, bf16* grad_k, bf16* grad_v,
                          float* beta_partials, const ForwardShape& shape, cudaStream_t stream) {
    if (!is_supported(shape)) return cudaErrorInvalidValue;
    const dim3 grid(num_query_tiles(shape), shape.batch_heads);
    return dispatch_shape(shape, [&](auto dim, auto planes_count) {
        constexpr int D = decltype(dim)::value;
        constexpr int P = decltype(planes_count)::value;
        auto* kernel = key_grad_kernel<D, P>;
        const int scratch_stride = TokenScratch<D, P, false>::stride(shape.num_tables);
        const size_t smem_bytes =
            static_cast<size_t>(TotalsSmem<D, P>::total_floats(shape.num_tables, scratch_stride)) *
            sizeof(float);
        const cudaError_t err = opt_in_dynamic_smem(kernel, smem_bytes);
        if (err != cudaSuccess) return err;
        kernel<<<grid, kThreads, smem_bytes, stream>>>(k, v, planes, beta, grad_totals, grad_k,
                                                       grad_v, beta_partials, shape.seq_len,
                                                       shape.num_tables);
        return cudaGetLastError();
    });
}

cudaError_t race_beta_grad_reduce(const float* beta_partials, float* grad_beta,
                                  const ForwardShape& shape, cudaStream_t stream) {
    if (!is_supported(shape)) return cudaErrorInvalidValue;
    const int64_t count = static_cast<int64_t>(beta_partial_floats(shape));
    beta_grad_reduce_kernel<<<1, kThreads, 0, stream>>>(beta_partials, count, grad_beta);
    return cudaGetLastError();
}

cudaError_t race_backward(const bf16* grad_out, const bf16* q, const bf16* k, const bf16* v,
                          const float* planes, const float* beta, const float* bucket_totals,
                          float* workspace, bf16* grad_q, bf16* grad_k, bf16* grad_v,
                          float* grad_beta, const ForwardShape& shape, cudaStream_t stream) {
    if (!is_supported(shape)) return cudaErrorInvalidValue;
    // Region offsets are multiples of 4 floats, so every region keeps the
    // buffer's 16-byte alignment (token_weights needs 8).
    float* grad_workspace = workspace;
    float2* token_weights =
        reinterpret_cast<float2*>(workspace + round_up4(workspace_floats(shape)));
    float* query_beta_partials =
        workspace + round_up4(workspace_floats(shape)) + round_up4(token_weight_floats(shape));
    float* key_beta_partials =
        query_beta_partials + static_cast<size_t>(shape.batch_heads) * num_query_tiles(shape);

    cudaError_t err = race_query_grad(q, grad_out, planes, beta, bucket_totals, grad_q,
                                      token_weights, query_beta_partials, shape, stream);
    if (err != cudaSuccess) return err;
    err = race_bucket_grad_build(q, grad_out, token_weights, planes, beta, grad_workspace, shape,
                                 stream);
    if (err != cudaSuccess) return err;
    err = race_bucket_reduce(grad_workspace, shape, stream);
    if (err != cudaSuccess) return err;
    err = race_key_grad(k, v, planes, beta, grad_workspace, grad_k, grad_v, key_beta_partials,
                        shape, stream);
    if (err != cudaSuccess) return err;
    return race_beta_grad_reduce(query_beta_partials, grad_beta, shape, stream);
}

}  // namespace race
