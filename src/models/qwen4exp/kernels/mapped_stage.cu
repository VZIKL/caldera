#include "dec_moe_prelude.cuh"
#include "mapped_route.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/doorbell.cuh"
#include <stdexcept>
namespace basalt::kernels {
using namespace mapped_transfer;
namespace {
__device__ unsigned load32(const void* p) {
    unsigned x;
    __builtin_memcpy(&x, p, 4);
    return x;
}
// Each lane owns the same groups of four as kq_avx2.cpp's folded VNNI partials.
template <int blocks> __device__ float dot6(const uint8_t* w, const Grid* act, int lane) {
#pragma clang fp contract(off)
    float acc = 0;
    for (int b = 0; b < blocks; b++) {
        auto a = act + b;
        auto v = w + b * 210;
        int sum = 0;
#pragma unroll
        for (int half = 0; half < 2; half++) {
            unsigned h = load32(v + 128 + 32 * half + 4 * lane);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int z = half * 4 + j;
                unsigned lo = load32(v + 64 * half + 32 * (j % 2) + 4 * lane);
                unsigned q = ((lo >> (4 * (j / 2))) & 0x0f0f0f0fu) | (((h >> (2 * j)) & 0x03030303u) << 4);
                int code = int(((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                int scale = (int8_t)v[192 + 2 * z + lane / 4];
                sum += scale * __dp4a(code, int(load32(a->qs + 32 * z + 4 * lane)), 0);
            }
        }
        float d = a->d * __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(v + 208)));
        acc = fmaf(d, float(sum), acc);
    }
    for (int s = 4; s; s /= 2)
        acc += __shfl_xor(acc, s, 8);
    return acc;
}
// Q5_K: unsigned codes and separate per-block minimum correction, matching kq_avx2.cpp.
__device__ float dot5(const uint8_t* w, const Grid* act, int lane) {
#pragma clang fp contract(off)
    float acc = 0, minimum = 0;
    for (int b = 0; b < 8; b++) {
        auto a = act + b;
        auto v = w + b * 176;
        auto s = v + 4;
        unsigned h = load32(v + 16 + lane * 4);
        int sum = 0, m = 0;
#pragma unroll
        for (int g = 0; g < 8; g++) {
            int scale = g < 4 ? s[g] & 63 : (s[4 + g] & 15) | ((s[g - 4] >> 6) << 4);
            int mn = g < 4 ? s[4 + g] & 63 : (s[4 + g] >> 4) | ((s[g] >> 6) << 4);
            unsigned lo = load32(v + 48 + 32 * (g / 2) + 4 * lane);
            int code = int(((lo >> (4 * (g % 2))) & 0x0f0f0f0fu) | (((h >> g) & 0x01010101u) << 4));
            sum += scale * __dp4a(code, int(load32(a->qs + 32 * g + 4 * lane)), 0);
            m += mn * (a->bsums[2 * g] + a->bsums[2 * g + 1]);
        }
        unsigned dm = load32(v);
        float d = a->d * __half2float(__ushort_as_half((unsigned short)dm));
        float dmin = -a->d * __half2float(__ushort_as_half((unsigned short)(dm >> 16)));
        acc = fmaf(d, float(sum), acc);
        minimum += dmin * float(m);
    }
    for (int s = 4; s; s /= 2)
        acc += __shfl_xor(acc, s, 8);
    return acc + minimum;
}

template <bool Down, bool Q5>
__device__ __forceinline__ void mapped_rows(const Batch* a, const Grid* q, float* y, int ux, int uy) {
    constexpr int tile = Down ? 16 : 8, bytes = Down ? 420 : (Q5 ? 1408 : 1680), chunks = tile * bytes / 16;
    constexpr int skip = Down ? (Q5 ? 1408 : 1680) * 2 * F : 0;
    static_assert(tile * bytes % 16 == 0 && skip % 16 == 0);
    int group = uy;
    if (group >= a->n || !a->ptr[group])
        return;
    auto src = reinterpret_cast<const uint4*>(a->ptr[group] + skip) + ux * chunks;
    __shared__ uint4 lds[chunks];
    for (int j = threadIdx.x; j < chunks; j += 256)
        lds[j] = src[j];
    __syncthreads();
    if (threadIdx.x >= tile * 8)
        return;
    int lane = threadIdx.x % 8, rr = threadIdx.x / 8, row = ux * tile + rr;
    auto w = reinterpret_cast<const uint8_t*>(lds) + rr * bytes;
    for (auto mask = a->mask[group]; mask; mask &= mask - 1) {
        int i = __ffsll(mask) - 1;
        const Grid* x = Down ? q + 2 * i : q + 8 * (i / 8);
        float val;
        if constexpr (!Down && Q5)
            val = dot5(w, x, lane);
        else
            val = dot6<Down ? 2 : 8>(w, x, lane);
        if (!lane)
            y[(Down ? i * H : i * 2 * F) + row] = val;
    }
}

template <int TG, bool STAGE_GRID = kStageIqGrid<TG>, int KC = 0>
__device__ __forceinline__ void
resident_gate_up(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                 const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                 const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate,
                 float* __restrict__ up, int ux, int uy) {
    const int ng = *n_groups;
    if constexpr (KC > 0) {
        if (ng <= (int)24)
            pdl_launch_dependents(); // one pass of groups: the dependents wait out one wave
    }
    if (uy >= ng)
        return;
    alignas(16) __shared__ uint32_t s_grid_buf[IqGridWords<TG, STAGE_GRID>::value];
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = ux * GU_ROWS + warp; // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff)
        return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int)L.n_ff : row;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t)r * L.gu_row;
    const int nb = (int)(L.n_embd / Fmt<TG>::qk), xb = (int)(L.n_embd / 32);
    float* dst = is_up ? up : gate;
    for (int g = uy; g < ng; g += 24) { // the group stride, as native_gu_kernel
        const uint8_t* wr = (const uint8_t*)grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TG>(grp_ptr[g], L, is_up ? 1 : 0);
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = {ent_tok[e] * xb};
                float s1[1];
                row_dot_multi<TG, 1, true, STAGE_GRID, KC>(wr, xq, off1, 1, nb, lane, s1, s_grid);
                tail_scale<TG>(s1, sc);
                if (lane == 0)
                    dst[(size_t)e * L.n_ff + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = {ent_tok[e] * xb, ent_tok[e + 1] * xb};
                float s2[2];
                row_dot_multi<TG, 2, true, STAGE_GRID, KC>(wr, xq, off2, 2, nb, lane, s2, s_grid);
                tail_scale<TG>(s2, sc);
                if (lane < 2)
                    dst[(size_t)(e + lane) * L.n_ff + r] = s2[lane];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    off[c] = ent_tok[e + min(c, n - 1)] * xb;
                float s[GRP_NC];
                row_dot_multi<TG, GRP_NC, false, STAGE_GRID, KC>(wr, xq, off, n, nb, lane, s, s_grid);
                tail_scale<TG>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c)
                        dst[(size_t)(e + c) * L.n_ff + r] = s[c];
            }
        }
    }
}
template <int TD, bool DEP = false, int KC = 0>
__device__ __forceinline__ void
resident_down(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
              const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out, int ux, int uy) {
    const int ng = *n_groups;
    if (uy >= ng)
        return;
    alignas(16) __shared__ uint32_t s_grid_buf[IqGridWords<TD, kStageIqGrid<TD>>::value];
    const uint32_t* s_grid = stage_iq_grid<TD, kStageIqGrid<TD>>(s_grid_buf, threadIdx.x, 256);
    constexpr bool PRE = DEP && TD == 20;
    // PRE: this thread's weight words for the block's first group are loaded before the wait (the weights do not
    // depend on the previous kernel), so the first entry batch starts with them in registers
    typename Split<TD>::W pre[5];
    bool pre_ok = false;
    if constexpr (DEP && PRE && TD == 20) {
        if (L.n_ff == 640) {
            const int r = ux * 32 + (threadIdx.x >> 3), t = threadIdx.x & 7;
            if (r < L.n_embd) {
                const uint8_t* wr = (const uint8_t*)grp_ptr[uy] + L.down_off + (size_t)r * L.d_row;
                using F = Fmt<TD>;
                constexpr int ks[5] = {0, 32, 16, 8, 24};
#pragma unroll
                for (int i = 0; i < 5; ++i) {
                    const int k = t + ks[i];
                    pre[i] = Split<TD>::load(wr, k / F::ipb, F::step * (k % F::ipb));
                }
                pre_ok = true;
            }
        }
    }
    if constexpr (DEP) {
        const int rows = L.n_ff == 640 ? (kDown40<TD> ? 32 : TD == 42 ? 16 : 8) : 8;
        const int r0 = ux * rows, nr = min(rows, (int)L.n_embd - r0);
        const uint8_t* p = (const uint8_t*)grp_ptr[uy] + L.down_off + (size_t)r0 * L.d_row;
#if !defined(__HIPCC__)
        for (int o = threadIdx.x * 128; o < nr * (int)L.d_row; o += 256 * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
#endif
        pdl_wait();
        pdl_launch_dependents(); // the tail wait may start polling the tiers once every block is past its wait
    }
    __shared__ uint32_t s_hq_buf[GRP_NC * 20 * 9];
    const int nb = (int)(down_k(TD, L.n_ff) / Fmt<TD>::qk), hb = (int)(down_k(TD, L.n_ff) / 32);
    if constexpr (kDown40<TD>) { // K = 40 calls per row either way: 8 lanes a row
        if (hb == 20) {
            const int r = ux * 32 + (threadIdx.x >> 3);
            const int t = threadIdx.x & 7;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t)(valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = uy; g < ng; g += 24) {
                const uint8_t* wr = (const uint8_t*)grp_ptr[g] + w_off;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const bool use_pre = PRE && pre_ok && g == uy && e == e0;
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t)e * 20);
                    const int words = n * (20 * 9);
                    __syncthreads();
                    for (int i = threadIdx.x; i < words; i += 256)
                        s_hq_buf[i] = src[i];
                    __syncthreads();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = {0};
                            float s1[1];
                            if constexpr (PRE) {
                                if (use_pre)
                                    row_dot_40_sub8<TD, 1, true, true>(wr, s_hq, off1, 1, t, s1, pre);
                                else
                                    row_dot_40_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            } else
                                row_dot_40_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            tail_scale<TD>(s1, sc);
                            if (t == 0)
                                out[(size_t)ent_dst[e] * L.n_embd + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = {0, 20};
                            float s2[2];
                            if constexpr (PRE) {
                                if (use_pre)
                                    row_dot_40_sub8<TD, 2, true, true>(wr, s_hq, off2, 2, t, s2, pre);
                                else
                                    row_dot_40_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            } else
                                row_dot_40_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            tail_scale<TD>(s2, sc);
                            if (t < 2)
                                out[(size_t)ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
                        } else {
                            int off[GRP_NC];
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c)
                                off[c] = min(c, n - 1) * 20;
                            float s[GRP_NC];
                            if constexpr (PRE) {
                                if (use_pre)
                                    row_dot_40_sub8<TD, GRP_NC, false, true>(wr, s_hq, off, n, t, s, pre);
                                else
                                    row_dot_40_sub8<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                            } else
                                row_dot_40_sub8<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                            tail_scale<TD>(s, sc);
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c)
                                if (c < n && t == c)
                                    out[(size_t)ent_dst[e + c] * L.n_embd + r] = s[c];
                        }
                    }
                }
            }
            return;
        }
    } else if constexpr (TD == 42) {
        if (hb == 20) {
            const int r = ux * 16 + (threadIdx.x >> 4);
            const int t = threadIdx.x & 15;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t)(valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = uy; g < ng; g += 24) {
                const uint8_t* wr = (const uint8_t*)grp_ptr[g] + w_off;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t)e * 20);
                    const int words = n * (20 * 9);
                    __syncthreads();
                    for (int i = threadIdx.x; i < words; i += 256)
                        s_hq_buf[i] = src[i];
                    __syncthreads();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = {0};
                            float s1[1];
                            row_dot_20_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            if (t == 0)
                                out[(size_t)ent_dst[e] * L.n_embd + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = {0, 20};
                            float s2[2];
                            row_dot_20_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            if (t < 2)
                                out[(size_t)ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
                        } else {
                            int off[GRP_NC];
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c)
                                off[c] = min(c, n - 1) * 20;
                            float s[GRP_NC];
                            row_dot_20_sub16<TD, GRP_NC>(wr, s_hq, off, n, t, s);
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c)
                                if (c < n && t == c)
                                    out[(size_t)ent_dst[e + c] * L.n_embd + r] = s[c];
                        }
                    }
                }
            }
            return;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = ux * 8 + warp;
    const bool valid_r = (r < L.n_embd);
    const size_t w_off = L.down_off + (size_t)(valid_r ? r : 0) * L.d_row;
    for (int g = uy; g < ng; g += 24) { // the group stride, as native_gu_kernel
        const uint8_t* wr = (const uint8_t*)grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
        if (hb == 20) {
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t)e * 20);
                const int words = n * (20 * 9);
                __syncthreads();
                for (int i = threadIdx.x; i < words; i += 256)
                    s_hq_buf[i] = src[i];
                __syncthreads();
                if (valid_r) {
                    if (n == 1) {
                        const int off1[1] = {0};
                        float s1[1];
                        row_dot_multi<TD, 1, true, kStageIqGrid<TD>>(wr, s_hq, off1, 1, nb, lane, s1, s_grid);
                        tail_scale<TD>(s1, sc);
                        if (lane == 0)
                            out[(size_t)ent_dst[e] * L.n_embd + r] = s1[0];
                    } else if (n == 2) {
                        const int off2[2] = {0, 20};
                        float s2[2];
                        row_dot_multi<TD, 2, true, kStageIqGrid<TD>>(wr, s_hq, off2, 2, nb, lane, s2, s_grid);
                        tail_scale<TD>(s2, sc);
                        if (lane < 2)
                            out[(size_t)ent_dst[e + lane] * L.n_embd + r] = s2[lane];
                    } else {
                        int off[GRP_NC];
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c)
                            off[c] = min(c, n - 1) * 20;
                        float s[GRP_NC];
                        row_dot_multi<TD, GRP_NC, false, kStageIqGrid<TD>>(wr, s_hq, off, n, nb, lane, s, s_grid);
                        tail_scale<TD>(s, sc);
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c)
                            if (c < n && lane == c)
                                out[(size_t)ent_dst[e + c] * L.n_embd + r] = s[c];
                    }
                }
            }
        } else if (valid_r) {
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                if (n == 1) {
                    const int off1[1] = {e * hb};
                    float s1[1];
                    row_dot_multi<TD, 1, true, kStageIqGrid<TD>, KC>(wr, hq, off1, 1, nb, lane, s1, s_grid);
                    tail_scale<TD>(s1, sc);
                    if (lane == 0)
                        out[(size_t)ent_dst[e] * L.n_embd + r] = s1[0];
                } else if (n == 2) {
                    const int off2[2] = {e * hb, (e + 1) * hb};
                    float s2[2];
                    row_dot_multi<TD, 2, true, kStageIqGrid<TD>, KC>(wr, hq, off2, 2, nb, lane, s2, s_grid);
                    tail_scale<TD>(s2, sc);
                    if (lane < 2)
                        out[(size_t)ent_dst[e + lane] * L.n_embd + r] = s2[lane];
                } else {
                    int off[GRP_NC];
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        off[c] = (e + min(c, n - 1)) * hb;
                    float s[GRP_NC];
                    row_dot_multi<TD, GRP_NC, false, kStageIqGrid<TD>, KC>(wr, hq, off, n, nb, lane, s, s_grid);
                    tail_scale<TD>(s, sc);
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        if (c < n && lane == c)
                            out[(size_t)ent_dst[e + c] * L.n_embd + r] = s[c];
                }
            }
        }
    }
}

// Only entries selected by this layer's route are touched. GPU Down is allowed to start only after host release.
__global__ void publish(const Batch* a, const DmPlan* plan, Ticket* box) {
    int row = blockIdx.x;
    if (!a->n || plan->kind[row] != 1)
        return;
    int i = row * 256 + threadIdx.x;
    reinterpret_cast<uint4*>(box->gu)[i] = reinterpret_cast<const uint4*>(a->gu)[i];
}
__global__ void receive(Batch* a, Ticket* box, int entries, const DmPlan* plan) {
    if (!a->n)
        return;
    __shared__ int valid;
    if (!threadIdx.x) {
        valid = 0;
        for (int i = 0; i < 65536; i++) {
            if (doorbell_load_acquire(&box->back)) {
                valid = 1;
                break;
            }
            spin_pause();
        }
        if (!valid)
            doorbell_store_release(&box->failed, 1);
    }
    __syncthreads();
    // One wave per returned Q8_K pair. The CPU only writes kind 1; other rows may contain stale data.
    static_assert(2 * sizeof(Grid) == 73 * sizeof(uint2) && offsetof(Batch, hidden) % 8 == 0 &&
                  offsetof(Ticket, hidden) % 8 == 0);
    for (int row = threadIdx.x / 32; row < entries; row += blockDim.x / 32) {
        if (plan->kind[row] != 1)
            continue;
        auto* dst = reinterpret_cast<uint2*>(a->hidden + 2 * row);
        const auto* src = reinterpret_cast<const uint2*>(box->hidden + 2 * row);
        for (int j = threadIdx.x % 32; j < 73; j += 32)
            dst[j] = valid ? src[j] : uint2{};
    }
}

// Each strip contains a run of ordinary VRAM blocks followed by up to five mapped-host blocks.
// The split is block-uniform: LDS and barriers never cross work types.
template <bool Down, int TG>
__global__ void __launch_bounds__(256)
    mixed_experts(const DmPlan* hot, const Batch* cold, const Grid* cq, float* cy, const block_q8_1* xq,
                  NativeExpertLayout layout, float* gate, float* up, float* out) {
    constexpr int strip = Down ? 48 : 24;
    const int gx = blockIdx.x, gy = blockIdx.y;
    if (gx >= strip) {
        mapped_rows<Down, TG == 13>(cold, cq, cy, gy, gx - strip);
        return;
    }
    const int linear = gy * strip + gx, nx = Down ? 256 : 128;
    if constexpr (Down)
        resident_down<14, true>(hot->ptr, hot->start, hot->counts, hot->dst, xq, layout, out, linear % nx, linear / nx);
    else
        resident_gate_up<TG>(hot->ptr, hot->start, hot->counts, hot->tok, xq, layout, gate, up, linear % nx,
                             linear / nx);
}

} // namespace
void mapped_expert_stage(bool down, const NativeExpertLayout& L, int n, const DmPlan* plan, Batch* cold, Ticket* ticket,
                         const void* x, void* tmp, float* dst, void* stream) {
    if (!plan || !cold || !ticket || !x || !tmp || !dst || !stream || n < 5 || n > 8 || L.n_embd != 2048 ||
        L.n_ff != 512 || (L.gu_type != 13 && L.gu_type != 14) || L.d_type != 14)
        throw std::invalid_argument("mapped experts: bad layout");
    auto s = (cudaStream_t)stream;
    const int entries = n * 8;
    auto* gate = static_cast<float*>(tmp);
    auto* up = gate + entries * F;
    auto* hq = reinterpret_cast<block_q8_1*>(gate + 3 * entries * F);
    if (!down) {
        auto* xq = static_cast<const block_q8_1*>(x);
        if (L.gu_type == 13)
            mixed_experts<false, 13><<<dim3(24 + max_mapped_groups, 128), 256, 0, s>>>(plan, cold, cold->input,
                                                                                       cold->gu, xq, L, gate, up, dst);
        else
            mixed_experts<false, 14><<<dim3(24 + max_mapped_groups, 128), 256, 0, s>>>(plan, cold, cold->input,
                                                                                       cold->gu, xq, L, gate, up, dst);
        publish<<<entries, 256, 0, s>>>(cold, plan, ticket);
        signal_flag(&ticket->up, 1, s);
    } else {
        swiglu_q8_1_entries_pdl_kernel<<<entries * 2, 256, 0, s>>>(gate, up, plan->start, plan->counts, F, hq);
        receive<<<1, 512, 0, s>>>(cold, ticket, entries, plan);
        if (L.gu_type == 13)
            mixed_experts<true, 13>
                <<<dim3(48 + max_mapped_groups, 128), 256, 0, s>>>(plan, cold, cold->hidden, dst, hq, L, gate, up, dst);
        else
            mixed_experts<true, 14>
                <<<dim3(48 + max_mapped_groups, 128), 256, 0, s>>>(plan, cold, cold->hidden, dst, hq, L, gate, up, dst);
    }
    if (auto rc = cudaGetLastError(); rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}
} // namespace basalt::kernels
