#include "basalt/gpu/runtime.hpp"
#include "mapped_route.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/doorbell.cuh"
#include "dec_moe_prelude.cuh"
#include "route_row.cuh"
#if __HIP_DEVICE_COMPILE__ && !defined(__gfx1100__)
#error Mapped expert routing requires gfx1100 (two wave32 masks).
#endif
namespace basalt::kernels {
using namespace mapped_transfer;
namespace {
__device__ void quant(const float* src, Grid* dst, Ticket* box) {
    int lane = threadIdx.x, b = blockIdx.x - 1;
    auto x = src + 256 * b;
    float m = 0;
    int idx = 256;
    for (int j = lane; j < 256; j += 32) {
        if (!isfinite(x[j]))
            doorbell_store_release(&box->failed, 1);
        if (fabsf(x[j]) > m) {
            m = fabsf(x[j]);
            idx = j;
        }
    }
    for (int s = 16; s; s /= 2) {
        float other = __shfl_xor(m, s, 32);
        int k = __shfl_xor(idx, s, 32);
        if (other > m || (other == m && k < idx)) {
            m = other;
            idx = k;
        }
    }
    if (!isfinite(m) || (m != 0 && (m < 1.e-28f || m > 1.e25f))) {
        if (!lane)
            doorbell_store_release(&box->failed, 1);
        return;
    }
    float scale = m == 0 ? 0 : __fdiv_rn(-127.f, x[idx]);
    if (!lane)
        dst[b].d = m == 0 ? 0 : __fdiv_rn(1.f, scale);
    for (int j = lane; j < 256; j += 32) {
        int q = min(127, __float2int_rn(x[j] * scale));
        dst[b].qs[j] = q;
        for (int s = 8; s; s /= 2)
            q += __shfl_xor(q, s, 16);
        if (!(lane % 16))
            dst[b].bsums[j / 16] = q;
    }
}

template <int Top8> // -1: precomputed IDs, 0/1: raw/normalized selected probabilities
__global__ void __launch_bounds__(kDmThreads)
    dm_route_bus_kernel(DmRouteArgs a, const float* logits, int32_t* ids, float* weights,
                        const unsigned long long* aliases, Batch* batch, Ticket* box) {
    static_assert(Top8 >= 0 && kDmThreads == 256 && kDmCap == 256);
    __shared__ unsigned first_masks[2];
    __shared__ int s_bus;
    bool miss = false;
    __shared__ int32_t s_ids[kDmCap], s_kind[kDmCap], s_first[kDmCap], s_cnt[kDmCap], s_gstart[kDmCap];
    __shared__ int32_t s_gidx[kDmCap];
    __shared__ __align__(16) int32_t s_pos[kDmCap];
    __shared__ int32_t s_ncpu, s_npeer, s_ng, s_ne, s_nx[kDmMaxX];
    if (a.sh_gw != nullptr)
        pdl_trigger(); // the next kernel may start (only weights before its wait)
    const int tid = threadIdx.x;
    // Only CTA 0 consumes the picks. Other CTAs prepare the rows without waiting on CTA 0.
    const int n = Top8 >= 0 && blockIdx.x != 0 ? 0 : a.n_tok * a.k;
    pdl_wait(); // DEC_PDL2: launched during the router's tail
    if (blockIdx.x == 0)
        s_pos[tid] = n;
    if (tid == 0) {
        s_bus = 0;
        s_ncpu = 0;
        s_npeer = 0;
    }
    if (tid < kDmMaxX)
        s_nx[tid] = 0;
    if constexpr (Top8 >= 0) {
        const int t = tid / 32, lane = tid % 32;
        if (blockIdx.x == 0 && t < a.n_tok) {
            const int e =
                router_detail::route_row<8, 8, Top8 == 1>(logits + 256 * t, ids + 8 * t, weights + 8 * t, lane);
            if (lane < 8)
                s_ids[8 * t + lane] = e;
        }
    } else if (tid < n)
        s_ids[tid] = a.ids[tid];
    __syncthreads();
    if (tid < n) {
        const int32_t e = s_ids[tid];
        // an id past the table or repeated within its token goes to the CPU pool: a device group then holds at most
        // one entry per token (at most the window rows; the persistent kernels run a longer group as tiles)
        bool ok = e >= 0 && e < a.n_expert;
        for (int j = tid - tid % a.k; ok && j < tid; ++j)
            ok = s_ids[j] != e;
        s_kind[tid] = Top8 >= 0 ? (ok && a.res0[e] >= 0 ? 0 : -1) : (ok ? dm_tier(a, e) : -1);
        miss = ok && a.res0[e] == -1;
        if (miss)
            atomicMin(&s_pos[e], tid);
    }
    __syncthreads();
    // Match CPU grouping: count distinct misses in first-occurrence order. Keep the resident plan untouched.
    unsigned long long alias = 0;
    if (blockIdx.x == 0) {
        int pos = miss ? s_pos[s_ids[tid]] : 64;
        if (tid < 64) {
            unsigned bits = (unsigned)__ballot_sync(0xffffffffu, pos == tid);
            if ((tid & 31) == 0)
                first_masks[tid >> 5] = bits;
        }
        __syncthreads();
        unsigned lo = first_masks[0], hi = first_masks[1];
        int count = __popc(lo) + __popc(hi);
        int take = count >= 8 ? min(max_mapped_groups, (count * 77) >> 8) : 0;
        if (miss) {
            unsigned before = (1u << (pos & 31)) - 1u;
            int rank = (pos < 32 ? __popc(lo & before) : __popc(lo) + __popc(hi & before)) - (count - take);
            if (rank >= 0) {
                auto ptr = aliases[s_ids[tid]];
                if (ptr && !(ptr & 15ull))
                    alias = ptr;
                if (pos == tid) {
                    unsigned long long mask = 0;
                    for (int i = tid; i < n; i++)
                        if (s_ids[i] == s_ids[tid])
                            mask |= 1ull << i;
                    batch->mask[rank] = mask;
                    batch->ptr[rank] = alias;
                    if (alias)
                        atomicExch(&s_bus, 1);
                }
            }
        }
        __syncthreads();
        if (!tid)
            batch->n = s_bus ? take : 0;
    }
    if (Top8 < 0 &&
        a.peer_cap > 0) { // the peer's groups past peer_cap (distinct ids in routing order) go to the CPU pool
        __shared__ int32_t s_pf[kDmCap];
        int first = tid;
        const bool pe = tid < n && s_kind[tid] == 2;
        if (pe)
            for (int j = 0; j < tid; ++j)
                if (s_ids[j] == s_ids[tid] && s_kind[j] == 2) {
                    first = j;
                    break;
                }
        if (tid < kDmCap)
            s_pf[tid] = pe && first == tid;
        __syncthreads();
        int rank = 0;
        if (pe)
            for (int j = 0; j < first; ++j)
                rank += s_pf[j];
        __syncthreads();
        if (pe && rank >= a.peer_cap)
            s_kind[tid] = -1;
        __syncthreads();
    }
    if (tid < n) {
        if (s_kind[tid] < 0)
            atomicAdd(&s_ncpu, 1);
        else if (s_kind[tid] == 2)
            atomicAdd(&s_npeer, 1);
        else if (s_kind[tid] >= 3)
            atomicAdd(&s_nx[s_kind[tid] - 3], 1);
    }
    __syncthreads();
    int npeers = s_npeer; // every peer's entries
    for (int q = 0; q < a.n_x; ++q)
        npeers += s_nx[q];
    const bool plan = Top8 >= 0 || a.mode != 2, pub = Top8 >= 0 || a.mode != 1;
    if (blockIdx.x == 0 && !plan) { // the ring's header only
        if (tid < n) {
            a.ring_m->ids[tid] = s_ids[tid];
            a.ring_m->kind[tid] = s_kind[tid];
            if (a.kinds)
                a.plan->kind[tid] = s_kind[tid];
        }
        if (a.kinds && tid == 0) {
            a.plan->counts[2] = npeers;
            a.plan->counts[3] = s_ncpu;
        }
        int ne = 0;
        for (int j = 0; j < n; ++j)
            ne += s_kind[j] == 0;
        if (tid == 0) {
            DmRing* r = a.ring_m;
            r->n_tok = a.n_tok;
            r->layer = a.layer;
            r->n_vram = ne;
            r->n_peer = s_npeer;
            r->n_cpu = s_ncpu;
        }
        dm_xring_headers(a, s_ids, s_kind, n, tid, s_nx, ne, s_ncpu);
    } else if (blockIdx.x == 0) {
        DmPlan* p = a.plan;
#if defined(__gfx1100__)
        static_assert(kDmThreads == kDmCap);
        // Reuse the position scratch for the padded VRAM keys until the scan's closing barrier.
        s_pos[tid] = tid < n && s_kind[tid] == 0 ? s_ids[tid] : -1;
        __syncthreads();
        int first, rank;
        dm_group_keys(s_pos, n, tid, s_first, s_cnt, s_gstart, s_gidx, p->start, &s_ng, &s_ne, first, rank);
        if (tid < n && s_kind[tid] == 0)
            s_pos[tid] = s_gstart[first] + rank;
#else
        dm_group(s_ids, s_kind, n, 0, tid, s_first, s_cnt, s_gstart, s_gidx, s_pos, p->start, &s_ng, &s_ne);
#endif
        if (tid < n) {
            const int32_t kd = s_kind[tid];
            const int32_t published = alias ? 1 : kd;
            p->kind[tid] = published;
            if (kd == 0) {
                p->dst[s_pos[tid]] = tid;
                p->tok[s_pos[tid]] = tid / a.k;
                if (s_first[tid]) {
                    const int32_t slot = a.res0[s_ids[tid]];
                    p->ptr[s_gidx[tid]] =
                        (unsigned long long)(a.cache_base +
                                             (a.slot_off ? (size_t)a.slot_off[slot] : (size_t)slot * (size_t)a.blob));
                }
            }
            if (pub) {
                a.ring_m->ids[tid] = s_ids[tid];
                a.ring_m->kind[tid] = published;
            }
        }
        if (tid == 0) {
            p->counts[0] = s_ng;
            p->counts[1] = s_ne;
            p->counts[2] = npeers;
            p->counts[3] = s_ncpu;
        }
        if (tid == 0 && pub) {
            DmRing* r = a.ring_m;
            r->n_tok = a.n_tok;
            r->layer = a.layer;
            r->n_vram = s_ne;
            r->n_peer = s_npeer;
            r->n_cpu = s_ncpu;
        }
        if (pub) {
            __syncthreads(); // s_ne is final
            dm_xring_headers(a, s_ids, s_kind, n, tid, s_nx, s_ne, s_ncpu);
        }
    } else {
        const long long i = (long long)(blockIdx.x - 1) * kDmThreads + tid;
        const long long nv = (long long)a.n_tok * a.n_embd;
        void* xq = plan ? a.xq : a.xq_pub;
        if (i < nv) { // n_embd is a multiple of 256: whole warps
            if (tid < 32)
                quant(a.x, batch->input, box);
            const float xi = a.x[i];
            if (plan || ((npeers > 0 || a.rows) && !a.xh))
                q8_1_store(xi, (block_q8_1*)xq, i);
            // The solo path always fills its mapped slot, even when no CPU expert needs it.
            if (pub && (Top8 >= 0 || s_ncpu > 0))
                a.x_m[i] = xi;
            // the peers' f16 rows: the first eight values of a 16-value group write its pairs (v_j, v_{j+8})
            if (Top8 < 0 && pub && a.xh && (npeers > 0 || a.rows) && (i & 15) < 8)
                ((uint32_t*)a.xh_m)[(i >> 4) * 8 + (i & 7)] = pack_half2(xi, a.x[i + 8]);
        }
        if (Top8 < 0 && plan &&
            a.sh_gw != nullptr) { // the shared expert's gate: this block's 256 products, warps summed in order
            __shared__ float s_gp[kDmThreads / 32];
            float pr = 0.0f;
            if (i < nv)
                pr = __fmul_rn(a.x[i], __uint_as_float((uint32_t)a.sh_gw[i % a.n_embd] << 16));
            pr = warp_sum(pr);
            if ((tid & 31) == 0)
                s_gp[tid >> 5] = pr;
            __syncthreads();
            if (tid == 0) {
                float gs = s_gp[0];
#pragma unroll
                for (int w = 1; w < kDmThreads / 32; ++w)
                    gs += s_gp[w];
                a.sh_part[blockIdx.x - 1] = gs;
            }
        }
        if (Top8 < 0 && pub && !a.xh && (npeers > 0 || a.rows)) {
            __syncthreads();
            // this block's 8 q8_1 blocks (288 bytes) to mapped memory, 16 bytes per thread
            const long long b0 = (long long)(blockIdx.x - 1) * (kDmThreads / 32);
            if (b0 * 32 < nv && tid < 18) {
                const uint4* src = (const uint4*)((const block_q8_1*)xq + b0);
                uint4* dst = (uint4*)((block_q8_1*)a.xq_m + b0);
                dst[tid] = src[tid];
            }
        }
    }
    if (!pub)
        return;
    if (Top8 >= 0 || blockIdx.x == 0 || s_ncpu > 0 || npeers > 0 || a.rows)
        __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const unsigned int arrived = atomicAdd(a.ctr, 1u) + 1u;
        if (arrived == gridDim.x) {
            *a.ctr = 0u;
            if (a.stats != nullptr)
                a.stats[0] = dm_clock();
            __threadfence_system();
            // the peer's word: the ring, the tokens and whether it has entries (it fetches nothing otherwise)
            *(volatile uint32_t*)a.peer_seq_m =
                a.ring | (uint32_t)a.n_tok << 16 | (s_npeer > 0 ? 1u << 28 : 0u) | (a.rows ? 1u << 29 : 0u);
            dm_xring_doorbells(a, s_nx);
            *(volatile uint32_t*)a.host_seq_m = a.ring;
            __threadfence_system();
        }
    }
}

} // namespace
void dec_moe_route_bus(const DmRouteArgs& a, const float* logits, int32_t* ids, float* weights, bool norm, void* stream,
                       const unsigned long long* aliases, Batch* batch, Ticket* box) {
    using router_detail::valid;
    if (!batch || !box || !valid(aliases, 256 * sizeof(*aliases)) || (reinterpret_cast<uintptr_t>(aliases) & 7u) ||
        !a.res0 || !a.cache_base || !a.plan || !a.ring_m || !a.ctr || !a.host_seq_m || !a.peer_seq_m || !stream ||
        a.mode != 0 || a.n_tok < 1 || a.n_tok > 8 || a.n_expert != 256 || a.k != 8 || a.n_embd != 2048 || a.res1 ||
        a.n_x || a.xh || a.rows || a.sh_gw || a.peer_cap || !a.x_m || !a.xq || a.ids != ids ||
        !valid(logits, a.n_tok * 256 * 4) || !valid(ids, a.n_tok * 8 * 4) || !valid(weights, a.n_tok * 8 * 4))
        throw std::invalid_argument("invalid solo top8 route");
    const dim3 grid(dec_moe_route_blocks(a.n_tok, a.n_embd));
    if (norm)
        dm_route_bus_kernel<1>
            <<<grid, kDmThreads, 0, (cudaStream_t)stream>>>(a, logits, ids, weights, aliases, batch, box);
    else
        dm_route_bus_kernel<0>
            <<<grid, kDmThreads, 0, (cudaStream_t)stream>>>(a, logits, ids, weights, aliases, batch, box);
    check("dec_moe_route_bus");
}
} // namespace basalt::kernels
