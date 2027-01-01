// A3B BF16: a wave reads one row for one token, in the staged kernel's original lane order.
__global__ void __launch_bounds__(128) gr_down_direct_kernel(GrMulti m) {
    pdl_wait();
    const int t = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const FusedGrArgs& a = m.a[t];
    const bool inject = blockIdx.x == LR / 4;
    if (inject && !a.w_inject) return;
    const int row = inject ? warp : (int) blockIdx.x * 4 + warp;
    const uint4* w = reinterpret_cast<const uint4*>((inject ? a.w_inject : a.w_down) + row * D);
    const float* x = m.xn + t * D;
    float sum = 0.0f;
#pragma unroll 2
    for (int j = lane; j < D / 8; j += 32) sum += dot8(gr_stream16(w + j), x + j * 8);
    sum = warp_sum(sum);
    if (!lane) {
        if (inject) a.inject_out[row] = sum;
        else {
            const float v = sum / (float) HC;
            a.lo[row] = v / (1.0f + __expf(-v));
        }
    }
}

// Strata's TSUM schedule, expressed with native shuffles and fixed-size halves for gfx11.
template<int P, int Mask = 16>
__device__ __forceinline__ float mmvf_reduce_scatter(float (&v)[P], int lane) {
    static_assert(P >= 1 && P <= 8 && !(P & (P-1)));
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
// Keep GR78's row geometry; specialize width and optionally scatter all token sums at once.
template<int T>
__global__ void __launch_bounds__(THREADS) gr_tile_kernel(GrMulti m) {
    static_assert(HC == 4 && LR == 256 && N == 2048 && 1 <= T && T <= 8);
    pdl_wait();
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float g[T][HC][8];
    const int t = threadIdx.x, lane = t & 31, dd = t >> 5;
    const int col = blockIdx.x * 8 + dd;
#pragma unroll
    for (int k = 0; k < T; ++k) lo[k][t] = m.a[k].lo[t];
    __syncthreads();
    constexpr int P = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
    constexpr int stride = true ? 32 / P : 1;
    const int token = lane / stride;
    const bool owner = lane % stride == 0 && token < T;
#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int i = c * N + col;
        const uint4 w = gr_stream16(reinterpret_cast<const uint4*>(m.a[0].w_up + i * LR) + lane);
        const float rv = owner ? m.xn[token * D + i] : 0.f;
        float acc[P] = {};
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = dot8(w, lo[k] + lane * 8);
        float mine = 0.f;
        if constexpr (true) mine = mmvf_reduce_scatter(acc, lane);
        else {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float sum = warp_sum(acc[k]);
                if (lane == k) mine = sum;
            }
        }
        if (owner) g[token][c][dd] = rv * sigmoidf_(mine);
    }
    __syncthreads();
    if (t < T * 8) {
        const int k = t / 8, j = t % 8;
        float sum = 0.f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][j];
        m.a[k].mixed[blockIdx.x * 8 + j] = sum / (float) HC;
    }
}

// One workgroup owns all 32 mixed values of a Q8_1 block; retain each stream's FP32 rounding.
struct Block251 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Block251)==36);
template<int T, int NT>
__global__ void __launch_bounds__(NT) up251(GrMulti m, Block251* quant) {
    static_assert(LR==256 && HC==4 && N==2048 && (NT==512 || NT==1024));
    constexpr int P=T<=1?1:T<=2?2:T<=4?4:8;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float mx[T][32];
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    int tok=lane/(32/P);
    bool owner=lane%(32/P)==0 && tok<T;
    for(int j=t;j<T*LR;j+=NT)lo[j/LR][j%LR]=m.a[j/LR].lo[j%LR];
    __syncthreads();
#pragma unroll
    for(int dd=warp;dd<32;dd+=NT/32){
        float mix=0.f;
#pragma unroll 1
        for(int c=0;c<HC;++c){
            int i=c*N+blockIdx.x*32+dd;
            uint4 w=gr_stream16(reinterpret_cast<const uint4*>(m.a[0].w_up+i*LR)+lane);
            float rv=owner?m.xn[tok*D+i]:0.f;
            float acc[P]={};
#pragma unroll
            for(int k=0;k<T;++k)acc[k]=dot8(w,lo[k]+lane*8);
            float v=mmvf_reduce_scatter(acc,lane);
            // gfx1100 contracts even __fmul_rn into the accumulator; preserve the original LDS rounding.
            float prod;
            asm("v_mul_f32 %0, %1, %2" : "=v"(prod) : "v"(rv), "v"(sigmoidf_(v)));
            mix+=prod;
        }
        if(owner)mx[tok][dd]=mix/float(HC);
    }
    __syncthreads();
    if(warp<T){
        float v=mx[warp][lane];
        m.a[warp].mixed[blockIdx.x*32+lane]=v;
        float am=fabsf(v);
#pragma unroll
        for(int b=16;b;b>>=1)am=fmaxf(am,__shfl_xor_sync(0xffffffff,am,b,32));
        float sum=warp_sum(v),scale=q8_1_finite(am/127.f);
        auto& out=quant[warp*64+blockIdx.x];
        out.qs[lane]=q8_1_quant(v,scale,am);
        if(!lane)out.ds=q8_1_ds(scale,sum);
    }
}
