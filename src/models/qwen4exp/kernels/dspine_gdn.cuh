#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include "basalt/gpu/runtime.hpp"
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// A warp's P values summed over its 32 lanes as a reduce-scatter: lane l ends with the total of value index (l >> (5 -
// log2 P)), each total the same tree as the full butterfly of mmvf_warp_sum (pairs at lane distance 16, 8, 4, 2, 1, and
// a + b is b + a), so the bits are those of P separate mmvf_warp_sums for a shuffle an item instead of five.
// Strata's TSUM schedule, expressed with native shuffles and fixed-size halves for gfx11.
template<int P, int Mask = 16>
__device__ __forceinline__ float mmvf_reduce_scatter(float (&v)[P], int lane) {
    static_assert(P >= 1 && P <= 32 && !(P & (P-1)));
    if constexpr (P == 1) {
        float x = v[0];
#pragma unroll
        for (int i = Mask; i > 0; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
        return x;
    } else {
        constexpr int H = P / 2;
        float next[H];
#pragma unroll
        for (int j = 0; j < H; ++j) {
            float a = v[j], b = v[H+j];
            next[j] = ((lane & Mask) ? b : a) + __shfl_xor_sync(0xffffffffu, (lane & Mask) ? a : b, Mask);
        }
        return mmvf_reduce_scatter<H, Mask/2>(next, lane);
    }
}

template <int RB, bool split=false>
__global__ void __launch_bounds__(256, 2) ten_gdn(const float* x, int64_t ldx,
                                                                      const uint16_t* __restrict__ w, float* __restrict__ y,
                                                                      int64_t ldy, int n_tok, int n_out, const float* history=nullptr) {
    constexpr int NT = 10, PPT = 4, BS = 256, N_IN = 2048;
    pdl_wait();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k0 = blockIdx.y * NT;
    x += (size_t) k0 * ldx;
    y += (size_t) k0 * ldy;
    n_tok = min(n_tok - k0, NT);
    float2 in[PPT][NT];
#pragma unroll
    for (int ii = 0; ii < PPT; ++ii)
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            // b8 GDN: three strided history rows, then seven current rows; one token tile.
            const float* row = split ? (k < 3 ? history + k * 8 * N_IN : x + (k-3)*N_IN) : x + k * ldx;
            in[ii][k] = k < n_tok ? reinterpret_cast<const float2*>(row)[t + ii * BS] : make_float2(0.f, 0.f);
        }
    __shared__ float partials[2][32][9];   // [group parity][item][warp], a row of nine: no bank conflicts either way
    const int rbase = blockIdx.x * RB;
#pragma unroll 1
    for (int g = 0; g < RB / 3; ++g) {
        const int r0 = rbase + g * 3;
        float acc[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r0 + r >= n_out) break;
            uint32_t wd[PPT];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) wd[ii] = reinterpret_cast<const uint32_t*>(w + (size_t) (r0 + r) * N_IN)[t + ii * BS];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) {
                const float w0 = f32_from_bf16((uint16_t) wd[ii]), w1 = f32_from_bf16((uint16_t) (wd[ii] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    acc[r * NT + k] = __fmaf_rn(w0, in[ii][k].x, acc[r * NT + k]);
                    acc[r * NT + k] = __fmaf_rn(w1, in[ii][k].y, acc[r * NT + k]);
                }
            }
        }
        float* const pb = &partials[g & 1][0][0];
        pb[lane * 9 + warp] = mmvf_reduce_scatter<32>(acc, lane);   // lane l: item l's total over this warp
        __syncthreads();
        if (warp == 0) {
            // the original's second warp sum over partials[0..31] (warps 0..7, then zeros): each of the first eight is
            // added to a zero first, then the xor tree 4, 2, 1
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = pb[lane * 9 + i] + 0.0f;
            const float e = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
            const int r = lane / NT, k = lane % NT;
            if (lane < 30 && k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = e;
        }
    }
}
} }
