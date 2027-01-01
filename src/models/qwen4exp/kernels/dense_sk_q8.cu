// src/models/qwen4exp/kernels/dense_sk_q8.cu - wide-window Q8_0 dense projections on int8 tensor cores.
//
// Each pipeline stage copies one 256-value super-block per row (8 Q8_0 blocks = 272 bytes, 16-byte aligned and odd in
// 16-byte units) and per token (8 q8_1 blocks = 288 bytes) into shared memory via cp.async, then executes
// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 across the CTA's BM x BN tile.
//
// The super-block visit order and per-block float accumulation reproduce dense_tc's layout tree (one, tile, split1,
// split2) term for term, so every output column at any window width (> 8) is bitwise identical to dense_tc at T = 1.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include "basalt/gpu/runtime.hpp"
#if !defined(BASALT_BACKEND_HIP)
#include <cuda_fp16.h>
#endif

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kQ80B = 34;       // Q8_0 block: fp16 scale + 32 int8 codes
constexpr int kQ81B = 36;       // q8_1 block: half2 (d, d * sum) + 32 int8 codes
constexpr int kSbA = 8 * kQ80B; // 272 bytes = 17 x 16B (16-byte aligned, odd bank stride)
constexpr int kSbB = 8 * kQ81B; // 288 bytes = 18 x 16B
constexpr int kSbBStride = 304; // 19 x 16B (odd bank stride in shared memory)
constexpr int kMmaBias = 0x4B400000;

enum Q8Tree { kTreeTile = 0, kTreeOne = 1, kTreeS1 = 2, kTreeS2 = 3 };
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
__device__ __forceinline__ uint32_t alignbit_16(uint32_t hi, uint32_t lo) {
    return __builtin_amdgcn_alignbit(hi, lo, 16);
}

template <int BM>
__global__ void __launch_bounds__(256, 4)
dense_sk_q8_wmma_hip_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                            const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                            const uint8_t* __restrict__ x, int n_in, int ncols) {
#if defined(__GFX11__) || defined(__gfx1200__) || defined(__gfx1201__)
    static_assert(BM == 16 || BM == 32, "16 or 32 rows per CTA");
    constexpr int NTILES = BM / 16;
    constexpr int NW = 8;
    using v4u32_a4 = unsigned int __attribute__((ext_vector_type(4), aligned(4)));
    using v4i32 = int __attribute__((ext_vector_type(4)));
    using v2i32 = int __attribute__((ext_vector_type(2)));
    using v2i32_a4 = int __attribute__((ext_vector_type(2), aligned(4)));
    using v8i32 = int __attribute__((ext_vector_type(8)));

    __shared__ float part[NTILES][NW][16][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l = lane & 15;
    const int half = lane >> 4;

    const int nt0 = (n0 + BM - 1) / BM;
    const bool second = w1 != nullptr && (int) blockIdx.x >= nt0;
    const int tile_idx = second ? (int) blockIdx.x - nt0 : (int) blockIdx.x;
    const int row0 = tile_idx * BM;
    const int n_out = second ? n1 : n0;
    const int nvalid_m = min(BM, n_out - row0);
    const uint8_t* const wm = second ? w1 : w0;
    float* const ym = second ? y1 : y0;

    const int tok0 = (int) blockIdx.y * 16;
    const int nvalid_n = min(16, ncols - tok0);

    const int nb = n_in / 32;
    const size_t row_bytes = (size_t) nb * kQ80B;
    const size_t x_row_bytes = (size_t) nb * kQ81B;

    const bool x_valid = l < nvalid_n;
    const uint8_t* const x_row = x + (size_t) (tok0 + (x_valid ? l : 0)) * x_row_bytes;

    float acc[NTILES][8];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[t][e] = 0.0f;

    pdl_wait();
    pdl_launch_dependents();

    for (int b0 = 2 * warp; b0 < nb; b0 += 2 * NW) {
        float dx0 = 0.0f, dx1 = 0.0f;
#if defined(__GFX11__)
        v4i32 xb0_0 = {0, 0, 0, 0}, xb0_1 = {0, 0, 0, 0};
        v4i32 xb1_0 = {0, 0, 0, 0}, xb1_1 = {0, 0, 0, 0};
        if (x_valid) {
            const uint8_t* const xp = x_row + (size_t) b0 * kQ81B;
            const uint32_t ds0 = *reinterpret_cast<const uint32_t*>(xp);
            const uint32_t ds1 = *reinterpret_cast<const uint32_t*>(xp + kQ81B);
            dx0 = __half2float(__ushort_as_half((unsigned short) (ds0 & 0xffffu)));
            dx1 = __half2float(__ushort_as_half((unsigned short) (ds1 & 0xffffu)));
            const v4u32_a4 t00 = *reinterpret_cast<const v4u32_a4*>(xp + 4);
            const v4u32_a4 t01 = *reinterpret_cast<const v4u32_a4*>(xp + 20);
            const v4u32_a4 t10 = *reinterpret_cast<const v4u32_a4*>(xp + kQ81B + 4);
            const v4u32_a4 t11 = *reinterpret_cast<const v4u32_a4*>(xp + kQ81B + 20);
            __builtin_memcpy(&xb0_0, &t00, 16);
            __builtin_memcpy(&xb0_1, &t01, 16);
            __builtin_memcpy(&xb1_0, &t10, 16);
            __builtin_memcpy(&xb1_1, &t11, 16);
        }
#else
        v2i32 xb0_0 = {0, 0}, xb0_1 = {0, 0};
        v2i32 xb1_0 = {0, 0}, xb1_1 = {0, 0};
        if (x_valid) {
            const uint8_t* const xp = x_row + (size_t) b0 * kQ81B;
            const uint32_t ds0 = *reinterpret_cast<const uint32_t*>(xp);
            const uint32_t ds1 = *reinterpret_cast<const uint32_t*>(xp + kQ81B);
            dx0 = __half2float(__ushort_as_half((unsigned short) (ds0 & 0xffffu)));
            dx1 = __half2float(__ushort_as_half((unsigned short) (ds1 & 0xffffu)));
            const v2i32_a4 t00 = *reinterpret_cast<const v2i32_a4*>(xp + 4 + half * 8);
            const v2i32_a4 t01 = *reinterpret_cast<const v2i32_a4*>(xp + 20 + half * 8);
            const v2i32_a4 t10 = *reinterpret_cast<const v2i32_a4*>(xp + kQ81B + 4 + half * 8);
            const v2i32_a4 t11 = *reinterpret_cast<const v2i32_a4*>(xp + kQ81B + 20 + half * 8);
            xb0_0 = v2i32{t00[0], t00[1]};
            xb0_1 = v2i32{t01[0], t01[1]};
            xb1_0 = v2i32{t10[0], t10[1]};
            xb1_1 = v2i32{t11[0], t11[1]};
        }
#endif

#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
            const int r_in_tile = t * 16 + l;
            if (t > 0 && nvalid_m <= t * 16) break;
            const bool w_valid = r_in_tile < nvalid_m;
            float dw0 = 0.0f, dw1 = 0.0f;
            v4u32_a4 w0v = {0, 0, 0, 0}, w1v = {0, 0, 0, 0}, w2v = {0, 0, 0, 0}, w3v = {0, 0, 0, 0};
            uint32_t w4s = 0;
            if (w_valid) {
                const uint8_t* const wp = wm + (size_t) (row0 + r_in_tile) * row_bytes + (size_t) b0 * kQ80B;
                w0v = *reinterpret_cast<const v4u32_a4*>(wp + 0);
                w1v = *reinterpret_cast<const v4u32_a4*>(wp + 16);
                w2v = *reinterpret_cast<const v4u32_a4*>(wp + 32);
                w3v = *reinterpret_cast<const v4u32_a4*>(wp + 48);
                w4s = *reinterpret_cast<const uint32_t*>(wp + 64);
                dw0 = __half2float(__ushort_as_half((unsigned short) (w0v[0] & 0xffffu)));
                dw1 = __half2float(__ushort_as_half((unsigned short) (w2v[0] >> 16)));
            }
#if defined(__GFX11__)
            const v4i32 a0_0 = {
                (int) alignbit_16(w0v[1], w0v[0]),
                (int) alignbit_16(w0v[2], w0v[1]),
                (int) alignbit_16(w0v[3], w0v[2]),
                (int) alignbit_16(w1v[0], w0v[3])
            };
            const v4i32 a0_1 = {
                (int) alignbit_16(w1v[1], w1v[0]),
                (int) alignbit_16(w1v[2], w1v[1]),
                (int) alignbit_16(w1v[3], w1v[2]),
                (int) alignbit_16(w2v[0], w1v[3])
            };
            const v4i32 a1_0 = {(int) w2v[1], (int) w2v[2], (int) w2v[3], (int) w3v[0]};
            const v4i32 a1_1 = {(int) w3v[1], (int) w3v[2], (int) w3v[3], (int) w4s};
            v8i32 d0 = {0, 0, 0, 0, 0, 0, 0, 0};
            d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_0, true, xb0_0, d0, false);
            d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0_1, true, xb0_1, d0, false);
            v8i32 d1 = {0, 0, 0, 0, 0, 0, 0, 0};
            d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_0, true, xb1_0, d1, false);
            d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1_1, true, xb1_1, d1, false);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r_e = half + 2 * e;
                const float dw0_e = __shfl(dw0, r_e, 16);
                const float dw1_e = __shfl(dw1, r_e, 16);
                acc[t][e] = fmaf(dw0_e * dx0, (float) d0[e], acc[t][e]);
                acc[t][e] = fmaf(dw1_e * dx1, (float) d1[e], acc[t][e]);
            }
#else
            const v2i32 a0_0 = half
                ? v2i32{(int) alignbit_16(w0v[3], w0v[2]), (int) alignbit_16(w1v[0], w0v[3])}
                : v2i32{(int) alignbit_16(w0v[1], w0v[0]), (int) alignbit_16(w0v[2], w0v[1])};
            const v2i32 a0_1 = half
                ? v2i32{(int) alignbit_16(w1v[3], w1v[2]), (int) alignbit_16(w2v[0], w1v[3])}
                : v2i32{(int) alignbit_16(w1v[1], w1v[0]), (int) alignbit_16(w1v[2], w1v[1])};
            const v2i32 a1_0 = half ? v2i32{(int) w2v[3], (int) w3v[0]} : v2i32{(int) w2v[1], (int) w2v[2]};
            const v2i32 a1_1 = half ? v2i32{(int) w3v[3], (int) w4s} : v2i32{(int) w3v[1], (int) w3v[2]};
            v8i32 d0 = {0, 0, 0, 0, 0, 0, 0, 0};
            d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_0, true, xb0_0, d0, false);
            d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_1, true, xb0_1, d0, false);
            v8i32 d1 = {0, 0, 0, 0, 0, 0, 0, 0};
            d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_0, true, xb1_0, d1, false);
            d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_1, true, xb1_1, d1, false);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r_e = half * 8 + e;
                const float dw0_e = __shfl(dw0, r_e, 16);
                const float dw1_e = __shfl(dw1, r_e, 16);
                acc[t][e] = fmaf(dw0_e * dx0, (float) d0[e], acc[t][e]);
                acc[t][e] = fmaf(dw1_e * dx1, (float) d1[e], acc[t][e]);
            }
#endif
        }
    }

    if (x_valid) {
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
            if (t > 0 && nvalid_m <= t * 16) break;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(__GFX11__)
                const int r_e = half + 2 * e;
#else
                const int r_e = half * 8 + e;
#endif
                part[t][warp][l][r_e] = acc[t][e];
            }
        }
    }
    __syncthreads();

    const int tok = tid >> 4;
    const int r = tid & 15;
    if (tok < nvalid_n) {
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
            const int rr = t * 16 + r;
            if (rr < nvalid_m) {
                float sum = part[t][0][tok][r];
#pragma unroll
                for (int w = 1; w < NW; ++w) sum += part[t][w][tok][r];
                ym[(size_t) (tok0 + tok) * n_out + row0 + rr] = sum;
            }
        }
    }
#else
    (void) w0; (void) y0; (void) n0; (void) w1; (void) y1; (void) n1; (void) x; (void) n_in; (void) ncols;
#endif
}

// Reproduce dense_sk_q8_wmma_hip_kernel: the same eight partial sums, in the same order.
template<int T>
__global__ void dot211(const unsigned char* w0, float* y0, int n0, const unsigned char* w1, float* y1, int n1,
                       const unsigned char* x, int k) {
    constexpr int G=4, lanes=32, words=2;
    const int idx=(blockIdx.x*blockDim.x+threadIdx.x)/lanes, lane=threadIdx.x%lanes;
    const bool second=idx>=n0;
    const int row=second?idx-n0:idx, nb=k/32;
    auto w=(second?w1:w0)+row*nb*34;
    float acc[T]={};
    pdl_wait();pdl_launch_dependents();
    for(int b=2*(lane/G);b<nb;b+=16){
        const auto a=reinterpret_cast<const unsigned*>(w+34*b);
        const int off=(lane%G)*words;
        float sw0=__half2float(__ushort_as_half((unsigned short)a[0]));
        float sw1=__half2float(__ushort_as_half((unsigned short)(a[8]>>16)));
        int lo[words],hi[words];
#pragma unroll
        for(int j=0;j<words;j++){
            int i=j+off;
            lo[j]=(a[i]>>16)|(a[i+1]<<16);hi[j]=a[i+9];
        }
#pragma unroll
        for(int t=0;t<T;t++){
            const auto q=reinterpret_cast<const int*>(x+36*(t*nb+b));
            float sx0=__half2float(__ushort_as_half((unsigned short)q[0]));
            float sx1=__half2float(__ushort_as_half((unsigned short)q[9]));
            int d0=0,d1=0;
#pragma unroll
            for(int j=0;j<words;j++){
                d0=__dp4a(lo[j],q[off+1+j],d0);d1=__dp4a(hi[j],q[off+10+j],d1);
            }
#pragma unroll
            for(int i=1;i<G;i*=2){d0+=__shfl_xor(d0,i,G);d1+=__shfl_xor(d1,i,G);}
            acc[t]=fmaf(sw0*sx0,float(d0),acc[t]);acc[t]=fmaf(sw1*sx1,float(d1),acc[t]);
        }
    }
#pragma unroll
    for(int t=0;t<T;t++){
        float sum=acc[t];
#pragma unroll
        for(int i=1;i<8;i++)sum+=__shfl(acc[t],i*G,lanes);
        if(!lane)(second?y1:y0)[t*(second?n1:n0)+row]=sum;
    }
}

int q8_hip_arch_major() noexcept {
    static int arch[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return -1;
    }
    int m = arch[dev];
    if (m == 0) {
        cudaDeviceProp prop{};
        m = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) ? prop.major : -1;
        arch[dev] = m;
    }
    return m;
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// Step mapping from linear step i in [0, 2 * nchunk) to (c, sbi) for each dense_tc layout tree.
// For tile (Q=2) and one (Q=6): outer sbi = 0..1, middle q = 0..min(Q,nchunk)-1, inner c = q, q+Q, ...
// For split1 (Q=1): outer sbi = 0..1, inner c = 0..nchunk-1.
// For split2 (Q=2): outer q = 0..min(2,nchunk)-1, middle sbi = 0..1, inner c = q, q+2, ...
template <int TREE>
__device__ __forceinline__ void step_coords(int i, int nchunk, int& c, int& sbi, int& q_out) {
    if constexpr (TREE == kTreeS1) {
        sbi = i / nchunk;
        c = i - sbi * nchunk;
        q_out = 0;
    } else if constexpr (TREE == kTreeS2) {
        const int len0 = (nchunk + 1) / 2;
        const int half0 = 2 * len0;
        if (i < half0) {
            q_out = 0;
            sbi = i < len0 ? 0 : 1;
            c = 2 * (i - sbi * len0);
        } else {
            q_out = 1;
            const int j = i - half0;
            const int len1 = nchunk / 2;
            sbi = j < len1 ? 0 : 1;
            c = 1 + 2 * (j - sbi * len1);
        }
    } else {
        constexpr int Q = TREE == kTreeOne ? 6 : 2;
        sbi = i / nchunk;
        int j = i - sbi * nchunk;
        const int qeff = nchunk < Q ? nchunk : Q;
        q_out = 0;
        c = 0;
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            if (q >= qeff) break;
            const int len = (nchunk - 1 - q) / Q + 1;
            if (j < len) {
                q_out = q;
                c = q + j * Q;
                return;
            }
            j -= len;
        }
    }
}
#endif

template <int TREE, int BM, int BN, int WM, int WN, int ST>
__global__ void __launch_bounds__(32 * WM * WN)
dense_sk_q8_mma_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                       const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                       const uint8_t* __restrict__ x, int n_in, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int NT = 32 * WM * WN;
    constexpr int TM = BM / WM, TN = BN / WN, MI = TM / 16, NI = TN / 8;
    constexpr int Q = TREE == kTreeOne ? 6 : (TREE == kTreeS1 ? 1 : 2);
    static_assert(TM % 16 == 0 && TN % 8 == 0, "warp tiles of 16 rows by 8 tokens");
    static_assert(ST >= 2, "pipeline needs at least 2 stages");

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* const sa = smem;                       // [ST][BM][kSbA]
    uint8_t* const sb = smem + ST * BM * kSbA;      // [ST][BN][kSbBStride]

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q4 = lane & 3;
    const int wr = warp / WN, wc = warp % WN;

    const int nt0 = (n0 + BM - 1) / BM;
    const bool second = (int) blockIdx.x >= nt0;
    const int row0 = (second ? (int) blockIdx.x - nt0 : (int) blockIdx.x) * BM;
    const int n_out = second ? n1 : n0;
    const int nvalid_m = min(BM, n_out - row0);
    const uint8_t* const wm = second ? w1 : w0;
    float* const ym = second ? y1 : y0;

    const int tok0 = (int) blockIdx.y * BN;
    const int nvalid_n = min(BN, ncols - tok0);

    const int nchunk = n_in / 512;
    const int nb32 = n_in / 32;
    const int total_steps = 2 * nchunk;
    const size_t row_bytes = (size_t) (n_in / 256) * kSbA;
    const size_t x_row_bytes = (size_t) nb32 * kQ81B;
    const uint8_t* const wrow = wm + (size_t) row0 * row_bytes;

    auto load_a = [&](int st, int step_i) {
        int c, sbi, q_idx;
        step_coords<TREE>(step_i, nchunk, c, sbi, q_idx);
        const size_t sb_off = (size_t) (2 * c + sbi) * kSbA;
        uint8_t* const d = sa + st * BM * kSbA;
        constexpr int kChunksA = kSbA / 16;   // 17
        for (int e = tid; e < BM * kChunksA; e += NT) {
            const int r = e / kChunksA;
            const int j = e - r * kChunksA;
            const bool valid = r < nvalid_m;
            cp16z(d + r * kSbA + j * 16, wrow + (size_t) (valid ? r : 0) * row_bytes + sb_off + j * 16, valid);
        }
    };
    auto load_b = [&](int st, int step_i) {
        int c, sbi, q_idx;
        step_coords<TREE>(step_i, nchunk, c, sbi, q_idx);
        const size_t xb_off = (size_t) (2 * c + sbi) * kSbB;
        uint8_t* const d = sb + st * BN * kSbBStride;
        constexpr int kChunksB = kSbB / 16;   // 18
        for (int e = tid; e < BN * kChunksB; e += NT) {
            const int n = e / kChunksB;
            const int j = e - n * kChunksB;
            const bool valid = n < nvalid_n;
            cp16z(d + n * kSbBStride + j * 16,
                  x + (size_t) (tok0 + (valid ? n : 0)) * x_row_bytes + xb_off + j * 16, valid);
        }
    };

    // Prefetch A before pdl_wait (weights are constant)
#pragma unroll
    for (int st = 0; st < ST - 1; ++st)
        if (st < total_steps) load_a(st, st);
    pdl_wait();
    pdl_launch_dependents();
#pragma unroll
    for (int st = 0; st < ST - 1; ++st) {
        if (st < total_steps) load_b(st, st);
        cp_commit();
    }

    float acc[2][MI][NI][4];
    float vh[2][MI][NI][4];
    float pa[MI][NI][4];
    const float bias = __int_as_float(kMmaBias);
    const int qeff = nchunk < Q ? nchunk : Q;

#pragma unroll 1
    for (int i = 0; i < total_steps; ++i) {
        cp_wait<ST - 2>();
        __syncthreads();
        {
            const int nx = i + ST - 1;
            if (nx < total_steps) {
                load_a(nx % ST, nx);
                load_b(nx % ST, nx);
            }
            cp_commit();
        }

        int c, sbi, q_idx;
        step_coords<TREE>(i, nchunk, c, sbi, q_idx);

        if (c < Q) {
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                        for (int e = 0; e < 4; ++e) acc[n][mi][ni][e] = 0.0f;
        }

        const int st = i % ST;
        const uint8_t* const A = sa + st * BM * kSbA;
        const uint8_t* const B = sb + st * BN * kSbBStride;

#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * n + k;
                uint32_t lo[MI][2], hi[MI][2];
                float dw[MI][2];
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const int r0 = wr * TM + mi * 16 + g;
                    const uint8_t* const bp0 = A + r0 * kSbA + j * kQ80B;
                    const uint8_t* const bp1 = bp0 + 8 * kSbA;
                    dw[mi][0] = __half2float(*reinterpret_cast<const __half*>(bp0));
                    dw[mi][1] = __half2float(*reinterpret_cast<const __half*>(bp1));
                    lo[mi][0] = (k & 1) ? ld32(bp0 + 2 + 4 * q4) : ld32_b2(bp0 + 2 + 4 * q4);
                    lo[mi][1] = (k & 1) ? ld32(bp1 + 2 + 4 * q4) : ld32_b2(bp1 + 2 + 4 * q4);
                    hi[mi][0] = (k & 1) ? ld32(bp0 + 18 + 4 * q4) : ld32_b2(bp0 + 18 + 4 * q4);
                    hi[mi][1] = (k & 1) ? ld32(bp1 + 18 + 4 * q4) : ld32_b2(bp1 + 18 + 4 * q4);
                }
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    const uint8_t* const bt = B + (wc * TN + ni * 8 + g) * kSbBStride + j * kQ81B;
                    const uint32_t b0 = ld32(bt + 4 + 4 * q4);
                    const uint32_t b1 = ld32(bt + 20 + 4 * q4);
                    const uint8_t* const bs = B + (wc * TN + ni * 8 + 2 * q4) * kSbBStride + j * kQ81B;
                    const float s0 = __half2float(*reinterpret_cast<const __half*>(bs));
                    const float s1 = __half2float(*reinterpret_cast<const __half*>(bs + kSbBStride));
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        int d[4] = {kMmaBias, kMmaBias, kMmaBias, kMmaBias};
                        mma_s8(d, lo[mi][0], lo[mi][1], hi[mi][0], hi[mi][1], b0, b1);
                        acc[n][mi][ni][0] += s0 * (dw[mi][0] * (__int_as_float(d[0]) - bias));
                        acc[n][mi][ni][1] += s1 * (dw[mi][0] * (__int_as_float(d[1]) - bias));
                        acc[n][mi][ni][2] += s0 * (dw[mi][1] * (__int_as_float(d[2]) - bias));
                        acc[n][mi][ni][3] += s1 * (dw[mi][1] * (__int_as_float(d[3]) - bias));
                    }
                }
            }
        }

        if (c + Q >= nchunk) {
            if constexpr (TREE == kTreeS1) {
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            if (sbi == 0) pa[mi][ni][e] = acc[0][mi][ni][e] + acc[1][mi][ni][e];
                            else pa[mi][ni][e] = (pa[mi][ni][e] + acc[0][mi][ni][e]) + acc[1][mi][ni][e];
                        }
            } else if constexpr (TREE == kTreeS2) {
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            if (sbi == 0) {
                                vh[0][mi][ni][e] = acc[0][mi][ni][e] + acc[1][mi][ni][e];
                            } else {
                                const float vq = (vh[0][mi][ni][e] + acc[0][mi][ni][e]) + acc[1][mi][ni][e];
                                if (q_idx == 0) pa[mi][ni][e] = vq;
                                else pa[mi][ni][e] = pa[mi][ni][e] + vq;
                            }
                        }
            } else {
                const bool q0 = q_idx == 0;
                const bool ql = q_idx == qeff - 1;
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            float v0 = q0 ? acc[0][mi][ni][e] : vh[0][mi][ni][e] + acc[0][mi][ni][e];
                            float v1 = q0 ? acc[1][mi][ni][e] : vh[1][mi][ni][e] + acc[1][mi][ni][e];
                            vh[0][mi][ni][e] = v0;
                            vh[1][mi][ni][e] = v1;
                            if (ql) {
                                if (nchunk < Q) {
                                    v0 = v0 + 0.0f;
                                    v1 = v1 + 0.0f;
                                }
                                const float sh = v0 + v1;
                                if (sbi == 0) pa[mi][ni][e] = sh;
                                else pa[mi][ni][e] = pa[mi][ni][e] + sh;
                            }
                        }
            }
        }
    }
    cp_wait<0>();

#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        const int r0 = row0 + wr * TM + mi * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int t0 = tok0 + wc * TN + ni * 8 + 2 * q4;
            if (t0 < ncols) {
                if (r0 < n_out) ym[(size_t) t0 * n_out + r0] = pa[mi][ni][0];
                if (r1 < n_out) ym[(size_t) t0 * n_out + r1] = pa[mi][ni][2];
            }
            if (t0 + 1 < ncols) {
                if (r0 < n_out) ym[(size_t) (t0 + 1) * n_out + r0] = pa[mi][ni][1];
                if (r1 < n_out) ym[(size_t) (t0 + 1) * n_out + r1] = pa[mi][ni][3];
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template <int TREE, int BM, int BN, int WM, int WN, int ST>
void launch_q8_mma(const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, int n_in,
                   int ncols, cudaStream_t s) {
    constexpr int bytes = ST * (BM * kSbA + BN * kSbBStride);
    static_assert(bytes <= 99 * 1024, "stages fit CTA shared memory");
    constexpr int kMaxDevices = 16;
    static std::atomic<bool> done[kMaxDevices];
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (bytes > 48 * 1024 && (dev < 0 || dev >= kMaxDevices || !done[dev].load(std::memory_order_acquire))) {
        (void) cudaFuncSetAttribute(dense_sk_q8_mma_kernel<TREE, BM, BN, WM, WN, ST>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (dev >= 0 && dev < kMaxDevices) done[dev].store(true, std::memory_order_release);
    }
    const int nt0 = (n0 + BM - 1) / BM;
    const int nt1 = w1 != nullptr ? (n1 + BM - 1) / BM : 0;
    launch_pdl(dense_sk_q8_mma_kernel<TREE, BM, BN, WM, WN, ST>,
               dim3((unsigned) (nt0 + nt1), (unsigned) ((ncols + BN - 1) / BN)), dim3(32 * WM * WN), (size_t) bytes, s,
               (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x, n_in, ncols);
}

template <int TREE>
void dispatch_q8_tree(const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, int n_in,
                      int ncols, cudaStream_t s) {
    const int rows = n0 + (w1 != nullptr ? n1 : 0);
    if (rows >= 4096) {
        if (ncols > 32) launch_q8_mma<TREE, 64, 64, 4, 2, 2>(w0, y0, n0, w1, y1, n1, x, n_in, ncols, s);
        else launch_q8_mma<TREE, 64, 32, 4, 1, 3>(w0, y0, n0, w1, y1, n1, x, n_in, ncols, s);
    } else if (ncols <= 32) {
        launch_q8_mma<TREE, 16, 32, 1, 2, 3>(w0, y0, n0, w1, y1, n1, x, n_in, ncols, s);
    } else {
        launch_q8_mma<TREE, 32, 32, 2, 2, 2>(w0, y0, n0, w1, y1, n1, x, n_in, ncols, s);
    }
}

}  // namespace

bool dense_sk_q8_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1,
                           const void* x) noexcept {
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    const int major = q8_hip_arch_major();
    if (major != 11 && major != 12) return false;
    return n_in > 0 && n_in % 512 == 0 && ncols >= 1 && ncols <= 65535 * 16 && n_out0 >= 1 &&
           (w1 == nullptr || n_out1 >= 1) && w0 != nullptr && ((uintptr_t) w0 & 3) == 0 &&
           (w1 == nullptr || ((uintptr_t) w1 & 3) == 0) && x != nullptr && ((uintptr_t) x & 3) == 0;
#else
    return n_in > 0 && n_in % 512 == 0 && ncols > 8 && ncols <= 65535 * 32 && n_out0 >= 1 &&
           (w1 == nullptr || n_out1 >= 1) && w0 != nullptr && ((uintptr_t) w0 & 15) == 0 &&
           (w1 == nullptr || ((uintptr_t) w1 & 15) == 0) && x != nullptr && ((uintptr_t) x & 15) == 0;
#endif
}

void dense_sk_q8(DenseTcLayout layout, const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1,
                 const void* x_q8_1, int n_in, int ncols, void* stream) {
    const auto s = (cudaStream_t) stream;
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    (void) layout;
    const int rows = n_out0 + (w1 != nullptr ? n_out1 : 0);
    // Only the full A3B projection shapes measured on this gfx1100 build.
    const bool a3b = (n_in == 2048 && ((n_out0 == 8192 && (!w1 || n_out1 == 4096)) ||
                                      (n_out0 == 512 && w1 && n_out1 == 512))) ||
                     (n_in == 4096 && n_out0 == 2048 && !w1);
    if (a3b && ncols >= 1 && ncols <= 4 && q8_hip_arch_major()==11) {
        const dim3 grid(rows / 4);
        const auto run = [&](auto kernel) {
            launch_pdl(kernel,grid,dim3(128),0,s,(const uint8_t*)w0,y0,n_out0,(const uint8_t*)w1,y1,n_out1,
                       (const uint8_t*)x_q8_1,n_in);
        };
        switch(ncols) {
            case 1: run(dot211<1>); break;
            case 2: run(dot211<2>); break;
            case 3: run(dot211<3>); break;
            case 4: run(dot211<4>); break;
        }
        return;
    }
    if (rows >= 4096 && ncols >= 8) {
        const int nt0 = (n_out0 + 31) / 32;
        const int nt1 = w1 != nullptr ? (n_out1 + 31) / 32 : 0;
        launch_pdl(dense_sk_q8_wmma_hip_kernel<32>,
                   dim3((unsigned) (nt0 + nt1), (unsigned) ((ncols + 15) / 16)), dim3(256), (size_t) 0, s,
                   (const uint8_t*) w0, y0, n_out0, (const uint8_t*) w1, y1, n_out1,
                   (const uint8_t*) x_q8_1, n_in, ncols);
    } else {
        const int nt0 = (n_out0 + 15) / 16;
        const int nt1 = w1 != nullptr ? (n_out1 + 15) / 16 : 0;
        launch_pdl(dense_sk_q8_wmma_hip_kernel<16>,
                   dim3((unsigned) (nt0 + nt1), (unsigned) ((ncols + 15) / 16)), dim3(256), (size_t) 0, s,
                   (const uint8_t*) w0, y0, n_out0, (const uint8_t*) w1, y1, n_out1,
                   (const uint8_t*) x_q8_1, n_in, ncols);
    }
#else
    switch (layout) {
        case DenseTcLayout::one:
            dispatch_q8_tree<kTreeOne>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in, ncols, s);
            break;
        case DenseTcLayout::split1:
            dispatch_q8_tree<kTreeS1>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in, ncols, s);
            break;
        case DenseTcLayout::split2:
            dispatch_q8_tree<kTreeS2>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in, ncols, s);
            break;
        default:
            dispatch_q8_tree<kTreeTile>(w0, y0, n_out0, w1, y1, n_out1, x_q8_1, n_in, ncols, s);
            break;
    }
#endif
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_sk_q8: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
