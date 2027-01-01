// Seven draft tokens share each BF16 weight. Keep multi's ordered FMA and 256-lane tree.
namespace basalt::kernels { namespace {
template<int Width,int Rows>
__global__ void __launch_bounds__(256,2) seven_out(const float2* __restrict__ x, const uint32_t* __restrict__ w, float* __restrict__ y) {
    constexpr int T=7,P=8*Rows,I=Width/2;
    static_assert((Width==4096||Width==6144) && (Rows==2||Rows==4));
    const int t=threadIdx.x,lane=t&31,warp=t>>5,row=blockIdx.x*Rows;
    float acc[P]={};
    #pragma unroll 2
    for(int i=0;i<I/256;i++){
        const int j=t+256*i;
        float2 a[T];
        #pragma unroll
        for(int k=0;k<T;k++)a[k]=x[k*I+j];
        #pragma unroll
        for(int r=0;r<Rows;r++){
            const uint32_t wd=w[(row+r)*I+j];
            const float lo=f32_from_bf16(uint16_t(wd)),hi=f32_from_bf16(uint16_t(wd>>16));
            #pragma unroll
            for(int k=0;k<T;k++){
                float& v=acc[r*8+k];v=__fmaf_rn(lo,a[k].x,v);v=__fmaf_rn(hi,a[k].y,v);
            }
        }
    }
    __shared__ float part[P][9];
    float v=mmvf_reduce_scatter<P>(acc,lane);
    if constexpr(P==32)part[lane][warp]=v;
    else if(!(lane&1))part[lane/2][warp]=v;
    __syncthreads();
    if(t<P && (t%8)<T){
        auto *a=part[t];float even=(a[0]+a[4])+(a[2]+a[6]);float odd=(a[1]+a[5])+(a[3]+a[7]);
        y[(t%8)*2048+row+t/8]=even+odd;
    }
}
} }
