#pragma once
#include "basalt/gpu/runtime.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include <cstdint>

namespace basalt::core::dspine_ops {
using Bf = uint16_t;
constexpr int H = 2048, B = 7, V = 248320, C = 8192, K = 1024, D = 256;
constexpr int threads = 256;
__device__ float bf(Bf x) { return __uint_as_float(unsigned(x) << 16); }
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float silu(float x) { return x * sigmoid(x); }

template<bool maximum = false>
__device__ float reduce(float x) {
    __shared__ float buf[threads];
    const int i = threadIdx.x;
    __syncthreads();
    buf[i] = x;
    for (int n = blockDim.x/2; n; n >>= 1) {
        __syncthreads();
        if (i < n) buf[i] = maximum ? fmaxf(buf[i], buf[i+n]) : buf[i] + buf[i+n];
    }
    __syncthreads();
    return buf[0];
}

__device__ __forceinline__ void norm_stage(const float* x, const Bf* w, float* y, int n, int stride, float* rms) {
    x += blockIdx.x * stride;
    y += blockIdx.x * n;
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i]*x[i];
    float mean = reduce(sum)/n;
    if (rms && !threadIdx.x) rms[blockIdx.x] = sqrtf(fmaxf(1e-6f, mean));
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * rsqrtf(mean+1e-6f) * bf(w[i]);
}
static __global__ void norm(const float* x, const Bf* w, float* y, int n, int stride, float* rms) {
    norm_stage(x, w, y, n, stride, rms);
}

__device__ __forceinline__ void activate_stage(float* x, const float* up) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = silu(x[i]) * (up ? up[i] : 1.f);
}
static __global__ void activate(float* x, const float* up) {
    activate_stage(x, up);
}
__device__ __forceinline__ void add_stage(float* x, const float* delta, const Bf* gate, int stride, const float* scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = i % H;
    x[i] += delta[i/H * stride + j] * (gate ? bf(gate[j]) : 1.f) * (scale ? *scale : 1.f);
}
static __global__ void add(float* x, const float* delta, const Bf* gate, int stride, const float* scale) {
    add_stage(x, delta, gate, stride, scale);
}
__device__ __forceinline__ void context_stage(const float* tap, const float* base, const float* weights, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    weights += i/H*6;
    float m = weights[0], sum = 0, y = 0;
    for (int k=1; k<6; ++k) m = fmaxf(m, weights[k]);
    for (int k=0; k<6; ++k) {
        float a = expf(weights[k]-m);
        y += a*tap[k*H+i%H]; sum += a;
    }
    out[i] = base[i%H] + y/sum;
}
static __global__ void context(const float* tap, const float* base, const float* weights, float* out) {
    context_stage(tap, base, weights, out);
}
__device__ __forceinline__ void slots_stage(const float* lat, const Bf* up, const Bf* embed, const float* rms, float* h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    for (int j=0; j<512; ++j) sum += lat[i/H*512+j] * bf(up[(i/H*512+j)*H+i%H]);
    h[i] = *rms * (bf(embed[i])+sum);
}
static __global__ void slots(const float* lat, const Bf* up, const Bf* embed, const float* rms, float* h) {
    slots_stage(lat, up, embed, rms, h);
}
__device__ __forceinline__ void conv2_stage(const float* x, const float* a, const Bf* base, float* y, bool residual) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = i%H;
    a += i/H*512 + residual*256 + j/16;
    base += residual*2*H + j;
    float v = (bf(*base) + a[0])*x[i];
    if (i >= H) v += (bf(base[H]) + a[128])*x[i-H];
    y[i] = residual ? y[i] + v : v;
}
static __global__ void conv2(const float* x, const float* a, const Bf* base, float* y, bool residual) {
    conv2_stage(x, a, base, y, residual);
}

// All five readers use the same committed position, not five successive decode positions.
constexpr int readers = 5, sparse = 1536, local_cells = 512, id_stride = H + 3;
__device__ __forceinline__ void prefix_steps_stage(int n, int* steps) {
    using namespace basalt::kernels;
    int* st = steps + threadIdx.x * kStepCount;
    st[kStepPos] = n - 1;
    st[kStepNKv] = n;
    st[kStepNBid] = n / 4;
    st[kStepWidth] = sparse;
}
static __global__ void prefix_steps(int n, int* steps) {
    prefix_steps_stage(n, steps);
}
inline void select_prefix(const float* scores, int stride, int n, int* steps, int* ids, cudaStream_t s) {
    using namespace basalt::kernels;
    prefix_steps<<<1,readers,0,s>>>(n, steps);
    qsa_block_topk(scores, steps, readers, stride, id_stride, qsa_real_shapes(), ids, s, n / 4 + 1);
}

__device__ __forceinline__ void qk_stage(float* x, const Bf* norm_w, const Bf* scale, int pos, unsigned row) {
    int d = threadIdx.x, heads = scale ? 16 : 2;
    x += row * (scale ? 512 : 256);
    float a = x[d];
    a *= rsqrtf(reduce(a*a)/256.f+1e-6f) * (1.f+bf(norm_w[d]));
    __shared__ float r[64];
    if (d<64) r[d] = a;
    __syncthreads();
    if (d<64) {
        float angle = (pos+row/heads) * powf(1.e7f,-float(d%32)/32);
        a = a*cosf(angle) + (d<32 ? -1.f : 1.f)*r[d^32]*sinf(angle);
    }
    x[d] = scale ? a*(1.f+bf(scale[row%heads*256+d])) : a;
}
static __global__ void qk_both(float* q, float* k, const Bf* qw, const Bf* scale, const Bf* kw, int pos) {
    const unsigned row = blockIdx.x;
    if (row < B*16) qk_stage(q, qw, scale, pos, row);
    else qk_stage(k, kw, nullptr, pos, row-B*16);
}

struct Pool {
    const int32_t* table;
    const int8_t *k, *v;
    const uint16_t *ks, *vs;
};
__device__ float dequant(const int8_t* x, const uint16_t* scale, int i) {
    return float(x[i])*__half2float(__ushort_as_half(scale[i/64]));
}
// Materialize only the selected prefix and this block's own K/V. Nothing is written to the target.
__device__ __forceinline__ void gather_stage(Pool p, int pos, const int* ids, const float* k, const float* v, float* keys, float* vals) {
    int row = blockIdx.x, d = threadIdx.x;
    int n = min(pos,H), at = row*512+d;
    for (int h=0; h<2; ++h,at+=256) {
        if (row >= n) {
            keys[at] = k[at-n*512]; vals[at] = v[at-n*512];
        } else {
            int t = pos<=H ? row : row<sparse ? ids[row] : pos-H+row;
            int a = ((p.table[t/4]*2+h)*4+t%4)*256+d;
            keys[at] = dequant(p.k,p.ks,a); vals[at] = dequant(p.v,p.vs,a);
        }
    }
}
static __global__ void gather(Pool p, int pos, const int* ids, const float* k, const float* v, float* keys, float* vals) {
    gather_stage(p, pos, ids, k, v, keys, vals);
}
__device__ __forceinline__ void attention_scores_stage(const float* q, const float* k, float* s, int prefix) {
    int h = blockIdx.y, r = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
    if (r > prefix+h/16) return;
    q += h*512; k += r*512 + (h%16/8)*256;
    float x=0;
    for (int d=lane; d<256; d+=32) x += q[d]*k[d];
    for (int i=16;i;i>>=1) x += __shfl_down_sync(0xffffffffu,x,i);
    if (!lane) s[h*(H+B)+r] = x/16.f;
}
static __global__ void attention_scores(const float* q, const float* k, float* s, int prefix) {
    attention_scores_stage(q, k, s, prefix);
}
__device__ __forceinline__ void attend_stage(const float* q, const float* v, const float* scores, const float* sinks, float* y, int prefix) {
    __shared__ float prob[H+B];
    int h = blockIdx.x, d = threadIdx.x, n = prefix + h/16 + 1;
    scores += h*(H+B);
    float m = sinks[h%16];
    for (int i=d; i<n; i+=256) m = fmaxf(m,scores[i]);
    m = reduce<true>(m);
    float z=0;
    for (int i=d;i<n;i+=256) z += (prob[i] = expf(scores[i]-m));
    z = reduce(z) + expf(sinks[h%16]-m);
    float sum=0;
    v += h%16/8*256+d;
    for (int i=0; i<n; ++i) sum += prob[i]*v[i*512];
    y[h*256+d] = sum/z * sigmoid(q[h*512+256+d]);
}
static __global__ void attend(const float* q, const float* v, const float* scores, const float* sinks, float* y, int prefix) {
    attend_stage(q, v, scores, sinks, y, prefix);
}

__device__ __forceinline__ void filter4_stage(const float* in, const Bf* w, int channels, float* out) {
    int d = threadIdx.x, h = blockIdx.x, t = blockIdx.y, i = h*128+d;
    float y=0;
    for (int j=0; j<4; ++j) y += in[(t+j)*channels+i]*bf(w[i*4+j]);
    y = silu(y);
    if (i < H) y *= rsqrtf(reduce(y*y)+1e-6f);
    out[t*channels+i] = y;
}
static __global__ void filter4(const float* in, const Bf* w, int channels, float* out) {
    filter4_stage(in, w, channels, out);
}
// Four lanes share each value column: 32 rather than 128 state floats per lane.
// XOR only the lane bits that index key slices; low bits select eight adjacent values.
static __global__ void recurrence(const float* state, const float* q, const float* kv, const float* a, const float* b,
                           const float* bias, const float* log_a, float* out) {
    constexpr int Vals=8, N=32;
    int h=blockIdx.x, lane=threadIdx.x%32;
    int v=(blockIdx.y*4 + threadIdx.x/32)*Vals + lane%Vals;
    int first=(lane/Vals)*N;
    // GGUF interleaves value groups (h % 16 selects K); draft weights use contiguous pairs.
    int target = (h%2)*16+h/2;
    float r[N];
    #pragma unroll
    for (int i=0; i<N; ++i) r[i] = state[((i+first)*32+target)*128+v];
    for (int t=0; t<B; ++t) {
        auto qt = q + t*H + h/2*128+first;
        if (kv) {
            auto kt = kv + t*6144 + h/2*128+first;
            float u = a[t*32+h]+bias[h];
            float decay = expf(-expf(log_a[h])*(u>20 ? u : log1pf(expf(u))));
            float dot=0;
            #pragma unroll
            for (int i=0; i<N; ++i) dot += r[i]*kt[i];
            for (int j=16;j>=Vals;j>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,j);
            float delta = (kv[t*6144+H+h*128+v]-decay*dot)*sigmoid(b[t*32+h]);
            #pragma unroll
            for (int i=0; i<N; ++i) r[i] = decay*r[i]+kt[i]*delta;
        }
        float y=0;
        #pragma unroll
        for (int i=0; i<N; ++i) y += r[i]*qt[i];
        for (int j=16;j>=Vals;j>>=1) y+=__shfl_xor_sync(0xffffffffu,y,j);
        if (lane<Vals) out[t*4096+h*128+v] = y*rsqrtf(128.f);
    }
}
__device__ __forceinline__ void gate_gdn_stage(float* x, const float* z, const Bf* w) {
    int i = blockIdx.x*128+threadIdx.x;
    float y=x[i];
    x[i] = y*rsqrtf(reduce(y*y)/128+1e-6f)*bf(w[i%128])*sigmoid(z[i]);
}
static __global__ void gate_gdn(float* x, const float* z, const Bf* w) {
    gate_gdn_stage(x, z, w);
}
__device__ __forceinline__ void combine_stage(float* y, const float* x, const float* scale) {
    int i = blockIdx.x*256+threadIdx.x;
    y[i] += x[i]*scale[i%H];
}
static __global__ void combine(float* y, const float* x, const float* scale) {
    combine_stage(y, x, scale);
}
__device__ __forceinline__ void bridge_ids_stage(const int* ids, const int* core, int* tokens) {
    int i = threadIdx.x;
    tokens[i] = core[ids[i]];
}
static __global__ void bridge_ids(const int* ids, const int* core, int* tokens) {
    bridge_ids_stage(ids, core, tokens);
}
__device__ __forceinline__ void bridge_mean_stage(const float* logits, const int* ids, const float* raw_temp, const float* emb, float* y) {
    int i = blockIdx.x*256+threadIdx.x, row = i/H;
    float beta = 0.5f + 11.5f*sigmoid(*raw_temp);
    logits += row*C; ids += row*16;
    float m=logits[ids[0]], sum=0, z=0;
    for (int j=1;j<16;++j) m=fmaxf(m,logits[ids[j]]);
    for (int j=0;j<16;++j) {
        float p = expf(beta*(logits[ids[j]]-m));
        sum += p*emb[(row*16+j)*H+i%H]; z+=p;
    }
    y[i]=sum/z;
}
static __global__ void bridge_mean(const float* logits, const int* ids, const float* raw_temp, const float* emb, float* y) {
    bridge_mean_stage(logits, ids, raw_temp, emb, y);
}
__device__ __forceinline__ void spine_stage(const float* q, const float* k, const float* v, float* y) {
    int t=blockIdx.y, h=blockIdx.x, d=threadIdx.x, i=h*64+d;
    float slope = -0.25f*exp2f(h/7.f);
    float sum=0, z=0, m=-1e30f;
    for (int j=0; j<=t; ++j) {
        float s = reduce(q[t*512+i]*k[j*512+i])*0.125f+slope*(t-j);
        float mx = fmaxf(s,m), a=expf(m-mx), b=expf(s-mx);
        sum = sum*a + v[j*512+i]*b; z=z*a+b; m=mx;
    }
    y[t*512+i]=sum/z;
}
static __global__ void spine(const float* q, const float* k, const float* v, float* y) {
    spine_stage(q, k, v, y);
}
__device__ __forceinline__ void write_bridge_stage(float* h, const float* delta, const float* scale) {
    int t=blockIdx.x;
    float sum=0;
    for (int i=threadIdx.x; i<H; i+=256) {float x=h[t*H+i]; sum+=x*x;}
    float a = sqrtf(fmaxf(reduce(sum)/H,1e-30f))*(*scale);
    for (int i=threadIdx.x; i<H; i+=256) h[t*H+i]+=a*delta[t*H+i];
}
static __global__ void write_bridge(float* h, const float* delta, const float* scale) {
    write_bridge_stage(h, delta, scale);
}
struct ResultRow { int id; float conf; };
__device__ __forceinline__ void pick_stage(const int* ids, const float* scores, ResultRow* r) {
    int t=threadIdx.x;
    float m=-1e30f;
    for (int i=t;i<K;i+=256) m=fmaxf(m,scores[i]);
    m=reduce<true>(m);
    int id=V;
    float z=0;
    for (int i=t;i<K;i+=256) {
        z+=expf(scores[i]-m);
        if (scores[i]==m) id=min(id,ids[i]);
    }
    z=reduce(z);
    int best = -(int)reduce<true>(-float(id));
    if (!t) *r = {best==V ? 0 : best, 1.f/z};
}
static __global__ void pick(const int* ids, const float* scores, ResultRow* r) {
    pick_stage(ids, scores, r);
}

} // namespace basalt::core::dspine_ops
