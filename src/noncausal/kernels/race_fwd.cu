// Non-causal RACE Attention forward pass: three kernels plus host launchers.
//
// Math (paper Algorithm 1, global normalization), per head and table l:
//   phi_l(x)[r] = prod_t (sigmoid(2 beta u_t) if corner r has +1 on plane t
//                         else sigmoid(-2 beta u_t)),   u = tanh(W_l x)
//   A_l[r] = sum_j phi_l(k_j)[r],   B_l[r][:] = sum_j phi_l(k_j)[r] v_j
//   O_i = (sum_l sum_r phi_l(q_i)[r] B_l[r][:]) / (sum_l sum_r phi_l(q_i)[r] A_l[r])
// The 1/L factors of the paper's Num and Den cancel and are omitted.
//
// Kernels (layouts in race_fwd.h):
//   1. bucket_build_kernel (race_internal.cuh, shared with the backward): one
//      CTA per (key tile, table, head). Streams
//      kBuildTileTokens keys through shared memory in stages of kStageTokens
//      and accumulates B for the tile in registers, then writes one partial
//      A/B slice to the workspace.
//   2. tree_reduce_pass_kernel: fan-in-8 pairwise tree over the tile axis,
//      one launch per level, in place. The summation order depends only on
//      the tile count, so results are bitwise reproducible.
//   3. query_kernel: one CTA per (query tile, head). Loads the final A, B and
//      all planes into shared memory once, then one warp per query token.
//
// Precision: bf16 in and out, fp32 everywhere in between, accurate tanhf and
// expf. No atomics anywhere.
//
// Where this departs from docs/noncausal_design.md, and why:
//   - The build keeps B in registers (each thread owns fixed (r, c) slots for
//     the whole tile) instead of a shared B[R][D + 1]: the plan's staging and
//     slot ownership already make every slot private to one thread, so shared
//     memory would only add a load and a store per FMA. The R * (D + 1)
//     shape survives as the workspace slice (B rows, then A).
//   - The build grid puts the table index fastest in blockIdx.x so the L CTAs
//     of a tile share K/V through L2 instead of reading HBM L times.
//   - Each reduce launch folds 8 tiles with a fixed pairwise tree, so the
//     whole reduction is still one binary tree over tiles but takes
//     ceil(log8(tiles)) launches instead of ceil(log2(tiles)).
//   - beta is read from device memory, so a trainable beta on the GPU never
//     needs a host sync (.item()) per call.
//   - Lane r computes phi[r] directly as a P-term product (lanes in parallel)
//     instead of one thread building all R values with a product tree. Lane j
//     evaluates tanh and the sigmoid pair of plane j once per token, and the
//     pairs are shuffled to the corner lanes.
#include "race_fwd.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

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
using detail::kMaxGridY;
using detail::kMaxPlanes;
using detail::kMaxTables;
using detail::fit_query_tile;
using detail::is_valid_query_launch;
using detail::kMaxQueryThreads;
using detail::kThreads;
using detail::PerDeviceCache;
using detail::resident_slots;
using detail::round_up4;
using detail::token_row_offset;

constexpr int kReduceFanIn = 8;
// Tokens a query_kernel warp handles per loop step.
constexpr int kQueryPairTokens = 2;
constexpr int kMaxReduceBlocks = 1 << 15;
// Token indices are int; tile_begin + tile size must not overflow.
constexpr int kMaxSeqLen =
    std::numeric_limits<int>::max() - std::max(kBuildTileTokens, kQueryTileTokens);

static_assert(kMaxTables * kMaxPlanes <= kWarpSize,
              "query_kernel hashes every (table, plane) of a token in its own lane");

// ---------------------------------------------------------------------------
// Kernel 2: deterministic tree reduce over tiles
// ---------------------------------------------------------------------------

// One level of the tree: for every group of kReduceFanIn tiles spaced
// `stride` apart, starting at a multiple of kReduceFanIn * stride, sums them
// pairwise and writes the result to the group's first tile. Missing tiles
// (past num_tiles) contribute an exact 0, so the result equals a pairwise
// tree over the tiles in index order. Groups are disjoint, so in place is safe.
__global__ void __launch_bounds__(kThreads)
    tree_reduce_pass_kernel(float* __restrict__ workspace, int64_t tile_floats, int num_tiles,
                            int64_t stride, int64_t total_work) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t work = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         work < total_work; work += step) {
        const int64_t group = work / tile_floats;
        const int64_t element = work - group * tile_floats;
        const int64_t first_tile = group * kReduceFanIn * stride;

        float terms[kReduceFanIn];
#pragma unroll
        for (int i = 0; i < kReduceFanIn; ++i) {
            const int64_t tile = first_tile + i * stride;
            terms[i] = tile < num_tiles ? workspace[tile * tile_floats + element] : 0.0f;
        }
#pragma unroll
        for (int width = 1; width < kReduceFanIn; width *= 2) {
#pragma unroll
            for (int i = 0; i < kReduceFanIn; i += 2 * width) terms[i] += terms[i + width];
        }
        workspace[first_tile * tile_floats + element] = terms[0];
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: query pass
// ---------------------------------------------------------------------------

// Dynamic shared memory of the query kernel, in floats. B needs no padding
// here: it is only read row-wise (lane-contiguous float4/float2), which is
// conflict-free. Regions are rounded to 4 floats to keep vector alignment.
// Each warp owns kQueryPairTokens probs slots of probs_stride floats.
template <int D, int P>
struct QuerySmem {
    static constexpr int kCorners = Dims<D, P>::kCorners;
    __host__ __device__ static int buckets(int) { return 0; }
    __host__ __device__ static int mass(int num_tables) { return num_tables * kCorners * D; }
    __host__ __device__ static int planes(int num_tables) {
        return mass(num_tables) + round_up4(num_tables * kCorners);
    }
    __host__ __device__ static int probs_stride(int num_tables) {
        return round_up4(num_tables * kCorners);
    }
    __host__ __device__ static int probs(int num_tables) {
        return planes(num_tables) + num_tables * P * D;
    }
    __host__ __device__ static int total_floats(int num_tables, int warps) {
        return probs(num_tables) + warps * kQueryPairTokens * probs_stride(num_tables);
    }
};

// Hashes one query row: writes phi of every (table, corner) to probs_s and
// returns this lane's share of Den. Lane table * P + t keeps u_t of that
// table, so one tanhf and one sigmoid pair per lane cover all L * P planes.
template <int D, int P>
__device__ __forceinline__ float hash_query(const float (&query)[Dims<D, P>::kVec],
                                            const float* planes_s, const float* mass_s,
                                            float beta, float* probs_s, int num_tables,
                                            int lane) {
    constexpr int kCorners = Dims<D, P>::kCorners;
    float projection = 0.0f;
    for (int table = 0; table < num_tables; ++table) {
#pragma unroll
        for (int t = 0; t < P; ++t) {
            const int plane = table * P + t;
            const float u = plane_projection<D>(query, planes_s + plane * D, lane);
            if (lane == plane) projection = u;
        }
    }
    float prob_plus;
    float prob_minus;
    sigmoid_pair(2.0f * beta * tanhf(projection), prob_plus, prob_minus);

    // Lane r computes phi_l[r] for every table and its share of Den.
    float den_partial = 0.0f;
    for (int table = 0; table < num_tables; ++table) {
        const float phi = corner_probability_from_lanes<P>(prob_plus, prob_minus, table * P, lane);
        if (lane < kCorners) {
            probs_s[table * kCorners + lane] = phi;
            den_partial = fmaf(phi, mass_s[table * kCorners + lane], den_partial);
        }
    }
    return den_partial;
}

// One warp computes the outputs of kTokens query rows. Each bucket row load
// is shared by the tokens, and phi is read kGroup corners at a time, but
// every token still accumulates its numerator in (table, corner) order, so
// its result does not depend on kTokens.
template <int D, int P, int kTokens>
__device__ __forceinline__ void query_rows(const bf16* __restrict__ queries,
                                           const float* buckets_s, const float* mass_s,
                                           const float* planes_s, float* probs_s,
                                           int probs_stride, float beta,
                                           bf16* __restrict__ out, const size_t (&row)[kTokens],
                                           int num_tables, int lane) {
    constexpr int kCorners = Dims<D, P>::kCorners;
    constexpr int kVec = Dims<D, P>::kVec;
    constexpr int kBucketFloats = kCorners * D;
    constexpr int kGroup = kCorners < 4 ? kCorners : 4;

    float den_partial[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
        float query[kVec];
        load_bf16_vec<kVec>(queries + row[t], query);
        den_partial[t] = hash_query<D, P>(query, planes_s, mass_s, beta,
                                          probs_s + t * probs_stride, num_tables, lane);
    }
    __syncwarp();

    // Lane owns output columns [lane * kVec, lane * kVec + kVec).
    float numer[kTokens][kVec];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
#pragma unroll
        for (int j = 0; j < kVec; ++j) numer[t][j] = 0.0f;
    }
    // Unrolling the table loop spills the 512-thread image (64 registers).
#pragma unroll 1
    for (int table = 0; table < num_tables; ++table) {
        const float* table_buckets = buckets_s + table * kBucketFloats + lane * kVec;
#pragma unroll
        for (int r0 = 0; r0 < kCorners; r0 += kGroup) {
            // table * kCorners + r0 is a multiple of kGroup and probs_stride
            // of 4, so this is an aligned float4 (float2 at P = 1) broadcast.
            float phi[kTokens][kGroup];
#pragma unroll
            for (int t = 0; t < kTokens; ++t) {
                load_f32_vec<kGroup>(probs_s + t * probs_stride + table * kCorners + r0, phi[t]);
            }
#pragma unroll
            for (int r = 0; r < kGroup; ++r) {
                float bucket[kVec];
                load_f32_vec<kVec>(table_buckets + (r0 + r) * D, bucket);
#pragma unroll
                for (int t = 0; t < kTokens; ++t) {
#pragma unroll
                    for (int j = 0; j < kVec; ++j) {
                        numer[t][j] = fmaf(phi[t][r], bucket[j], numer[t][j]);
                    }
                }
            }
        }
    }

    // Den > 0 in exact arithmetic; it is 0 only after fp32 underflow, when
    // the query's buckets hold no key mass. Such rows output 0. NaN in Den
    // propagates instead of being masked.
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
        const float den = warp_allreduce_sum(den_partial[t]);
        const float inv_den = den == 0.0f ? 0.0f : 1.0f / den;
        float result[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) result[j] = numer[t][j] * inv_den;
        store_bf16_vec<kVec>(out + row[t], result);
    }
    __syncwarp();  // probs_s is rewritten by the next rows
}

// Grid: x = query tiles of tile_tokens, y = batch_heads. Block: kBlockThreads
// (256 or 512). Each warp handles tokens in pairs (token, token + warps), so
// one bucket row load serves two tokens; a pair whose second token is past
// the tile runs the one-token path. `totals` is workspace tile 0. The block
// size is a template parameter so that each size gets its own register
// budget. Under a plain 512-thread bound ptxas targets 40 registers and
// spills on sm_89 and sm_90; asking for 2 resident CTAs caps it at 64
// instead, and 2 CTAs of 512 threads is the most shared memory allows for
// the configurations where 512 threads win. The 256-thread image keeps the
// bound it always had.
template <int D, int P, int kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads, kBlockThreads == kMaxQueryThreads ? 2 : 0)
    query_kernel(const bf16* __restrict__ queries, const float* __restrict__ planes,
                 const float* __restrict__ beta_ptr, const float* __restrict__ totals,
                 bf16* __restrict__ out, int seq_len, int num_tables, int tile_tokens) {
    using Layout = QuerySmem<D, P>;
    constexpr int kCorners = Dims<D, P>::kCorners;
    constexpr int kVec = Dims<D, P>::kVec;
    constexpr int kSliceFloats = Dims<D, P>::kSliceFloats;
    constexpr int kBucketFloats = kCorners * D;
    constexpr int kBlockWarps = kBlockThreads / kWarpSize;

    extern __shared__ __align__(16) float smem[];
    float* buckets_s = smem + Layout::buckets(num_tables);  // [L][R][D]
    float* mass_s = smem + Layout::mass(num_tables);        // [L][R]
    float* planes_s = smem + Layout::planes(num_tables);    // [L][P][D]

    const int bh = blockIdx.y;
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int probs_stride = Layout::probs_stride(num_tables);
    float* probs_s =  // [kQueryPairTokens][probs_stride]
        smem + Layout::probs(num_tables) + warp * kQueryPairTokens * probs_stride;

    // The L slices of this head are contiguous in the workspace (bh-major).
    const float* head_totals = totals + static_cast<size_t>(bh) * num_tables * kSliceFloats;
    for (int i = threadIdx.x; i < num_tables * kSliceFloats; i += kBlockThreads) {
        const int table = i / kSliceFloats;
        const int offset = i - table * kSliceFloats;
        const float value = head_totals[i];
        if (offset < kBucketFloats) {
            buckets_s[table * kBucketFloats + offset] = value;
        } else {
            mass_s[table * kCorners + offset - kBucketFloats] = value;
        }
    }
    for (int i = threadIdx.x; i < num_tables * P * D; i += kBlockThreads) planes_s[i] = planes[i];
    const float beta = *beta_ptr;
    __syncthreads();

    const int tile_begin = blockIdx.x * tile_tokens;
    const int tile_end = min(seq_len, tile_begin + tile_tokens);

    // Warp-uniform loop: only __syncwarp inside, no block barriers. A tile
    // with fewer tokens than warps leaves the extra warps idle.
    for (int token = tile_begin + warp; token < tile_end;
         token += kQueryPairTokens * kBlockWarps) {
        const size_t first = token_row_offset(bh, token, seq_len, D) + lane * kVec;
        const int second = token + kBlockWarps;
        if (second < tile_end) {
            const size_t rows[2] = {first,
                                    token_row_offset(bh, second, seq_len, D) + lane * kVec};
            query_rows<D, P, 2>(queries, buckets_s, mass_s, planes_s, probs_s, probs_stride, beta,
                                out, rows, num_tables, lane);
        } else {
            const size_t rows[1] = {first};
            query_rows<D, P, 1>(queries, buckets_s, mass_s, planes_s, probs_s, probs_stride, beta,
                                out, rows, num_tables, lane);
        }
    }
}

template <int D, int P>
size_t query_smem_bytes(int num_tables, int threads) {
    return static_cast<size_t>(QuerySmem<D, P>::total_floats(num_tables, threads / kWarpSize)) *
           sizeof(float);
}

// Calls fn(integral_constant<threads>) for threads 256 or 512.
template <typename Fn>
cudaError_t dispatch_query_threads(int threads, Fn&& fn) {
    if (threads == kMaxQueryThreads) return fn(std::integral_constant<int, kMaxQueryThreads>{});
    return fn(std::integral_constant<int, kThreads>{});
}

// Worst case (L = 4, P = 5, D = 128, 512 threads) is ~91 KB, above the
// 48 KB default, so larger configurations opt in. The attribute is per
// device, so it is set on every call rather than cached, and it must be set
// before an occupancy query.
template <int D, int P, int kBlockThreads>
cudaError_t opt_in_query_smem(int num_tables) {
    const size_t smem_bytes = query_smem_bytes<D, P>(num_tables, kBlockThreads);
    if (smem_bytes <= kDefaultDynamicSmemBytes) return cudaSuccess;
    return cudaFuncSetAttribute(query_kernel<D, P, kBlockThreads>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(smem_bytes));
}

template <int D, int P>
cudaError_t query_slots(int device, int num_tables, int threads, int& slots) {
    return dispatch_query_threads(threads, [&](auto block_threads) {
        constexpr int kBlockThreads = decltype(block_threads)::value;
        const cudaError_t err = opt_in_query_smem<D, P, kBlockThreads>(num_tables);
        if (err != cudaSuccess) return err;
        return resident_slots(query_kernel<D, P, kBlockThreads>, device, kBlockThreads,
                              query_smem_bytes<D, P>(num_tables, kBlockThreads), slots);
    });
}

// The block size with more resident threads per SM, ties to 256. A size
// with no resident CTA is never picked. Cached per (device, L), packed as
// slots * 2 + (threads == 512).
template <int D, int P>
cudaError_t auto_query_threads(int num_tables, int& threads, int& slots) {
    static PerDeviceCache<kMaxTables> cache;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    int packed = 0;
    err = cache.get(device, num_tables - 1, packed, [&](int& value) {
        int small_slots = 0;
        int large_slots = 0;
        const cudaError_t e = query_slots<D, P>(device, num_tables, kThreads, small_slots);
        if (e != cudaSuccess) return e;
        // The 512-thread image needs more shared memory. On a device whose
        // opt-in limit is too small for it, fall back to 256 threads instead
        // of failing, and clear the error so the launch check does not see it.
        if (query_slots<D, P>(device, num_tables, kMaxQueryThreads, large_slots) != cudaSuccess) {
            cudaGetLastError();
            large_slots = 0;
        }
        const bool large = large_slots * kMaxQueryThreads > small_slots * kThreads;
        const int best = large ? large_slots : small_slots;
        if (best == 0) return cudaErrorInvalidConfiguration;
        value = best * 2 + (large ? 1 : 0);
        return cudaSuccess;
    });
    if (err != cudaSuccess) return err;
    threads = packed & 1 ? kMaxQueryThreads : kThreads;
    slots = packed >> 1;
    return cudaSuccess;
}

}  // namespace

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

bool is_supported(const ForwardShape& shape) {
    return (shape.head_dim == 64 || shape.head_dim == 128) && shape.num_planes >= 1 &&
           shape.num_planes <= kMaxPlanes && shape.num_tables >= 1 &&
           shape.num_tables <= kMaxTables && shape.seq_len >= 1 &&
           shape.seq_len <= kMaxSeqLen && shape.batch_heads >= 1 &&
           shape.batch_heads <= kMaxGridY;
}

int num_build_tiles(const ForwardShape& shape) {
    return ceil_div(shape.seq_len, kBuildTileTokens);
}

size_t workspace_slice_floats(const ForwardShape& shape) {
    return (static_cast<size_t>(1) << shape.num_planes) * (shape.head_dim + 1);
}

size_t workspace_floats(const ForwardShape& shape) {
    return static_cast<size_t>(num_build_tiles(shape)) * shape.batch_heads * shape.num_tables *
           workspace_slice_floats(shape);
}

cudaError_t race_bucket_build(const bf16* k, const bf16* v, const float* planes,
                              const float* beta, float* workspace, const ForwardShape& shape,
                              cudaStream_t stream) {
    if (!is_supported(shape)) return cudaErrorInvalidValue;
    const dim3 grid(num_build_tiles(shape) * shape.num_tables, shape.batch_heads);
    return dispatch_shape(shape, [&](auto dim, auto planes_count) {
        constexpr int D = decltype(dim)::value;
        constexpr int P = decltype(planes_count)::value;
        bucket_build_kernel<D, P, false><<<grid, kThreads, 0, stream>>>(
            k, v, nullptr, planes, beta, workspace, shape.seq_len, shape.batch_heads,
            shape.num_tables);
        return cudaGetLastError();
    });
}

cudaError_t race_bucket_reduce(float* workspace, const ForwardShape& shape, cudaStream_t stream) {
    if (!is_supported(shape)) return cudaErrorInvalidValue;
    const int num_tiles = num_build_tiles(shape);
    const int64_t tile_floats = static_cast<int64_t>(shape.batch_heads) * shape.num_tables *
                                static_cast<int64_t>(workspace_slice_floats(shape));
    for (int64_t stride = 1; stride < num_tiles; stride *= kReduceFanIn) {
        const int64_t span = stride * kReduceFanIn;
        const int64_t num_groups = (num_tiles + span - 1) / span;
        const int64_t total_work = num_groups * tile_floats;
        const int64_t blocks = std::min<int64_t>((total_work + kThreads - 1) / kThreads,
                                                 kMaxReduceBlocks);
        tree_reduce_pass_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
            workspace, tile_floats, num_tiles, stride, total_work);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

cudaError_t race_query(const bf16* q, const float* planes, const float* beta,
                       const float* workspace, bf16* out, const ForwardShape& shape,
                       cudaStream_t stream, const QueryLaunch& launch) {
    if (!is_supported(shape) || !is_valid_query_launch(launch, false)) {
        return cudaErrorInvalidValue;
    }
    return dispatch_shape(shape, [&](auto dim, auto planes_count) {
        constexpr int D = decltype(dim)::value;
        constexpr int P = decltype(planes_count)::value;
        int threads = launch.threads;
        int tile_tokens = launch.tile_tokens;
        if (threads == 0 || tile_tokens == 0) {
            int slots = 0;
            cudaError_t err = cudaSuccess;
            if (threads == 0) {
                err = auto_query_threads<D, P>(shape.num_tables, threads, slots);
            } else {
                int device = 0;
                err = cudaGetDevice(&device);
                if (err == cudaSuccess) {
                    err = query_slots<D, P>(device, shape.num_tables, threads, slots);
                }
            }
            if (err != cudaSuccess) return err;
            if (tile_tokens == 0) tile_tokens = fit_query_tile(shape, slots);
        }
        const dim3 grid(ceil_div(shape.seq_len, tile_tokens), shape.batch_heads);
        return dispatch_query_threads(threads, [&](auto block_threads) {
            constexpr int kBlockThreads = decltype(block_threads)::value;
            const cudaError_t err = opt_in_query_smem<D, P, kBlockThreads>(shape.num_tables);
            if (err != cudaSuccess) return err;
            query_kernel<D, P, kBlockThreads>
                <<<grid, kBlockThreads, query_smem_bytes<D, P>(shape.num_tables, kBlockThreads),
                   stream>>>(q, planes, beta, workspace, out, shape.seq_len, shape.num_tables,
                             tile_tokens);
            return cudaGetLastError();
        });
    });
}

cudaError_t race_forward(const bf16* q, const bf16* k, const bf16* v, const float* planes,
                         const float* beta, float* workspace, bf16* out, const ForwardShape& shape,
                         cudaStream_t stream, const QueryLaunch& launch) {
    cudaError_t err = race_bucket_build(k, v, planes, beta, workspace, shape, stream);
    if (err != cudaSuccess) return err;
    err = race_bucket_reduce(workspace, shape, stream);
    if (err != cudaSuccess) return err;
    return race_query(q, planes, beta, workspace, out, shape, stream, launch);
}

}  // namespace race
