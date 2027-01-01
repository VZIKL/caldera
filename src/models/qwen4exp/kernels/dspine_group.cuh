// A wave owns one K row and G adjacent query heads within the same KV group.
template<int G>
__device__ __forceinline__ void grouped_scores_stage(const float* q,const float* k,float* s,int prefix) {
    static_assert(G>0 && 8%G==0);
    const int h=blockIdx.y*G, r=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if (r>prefix+h/16) return;
    q+=h*512; k+=r*512+(h%16/8)*256;
    float x[G]={};
    #pragma unroll
    for (int d=lane;d<256;d+=32) {
        const float key=k[d];
        #pragma unroll
        for (int j=0;j<G;++j) x[j]+=q[j*512+d]*key;
    }
    #pragma unroll
    for (int i=16;i;i>>=1) {
        #pragma unroll
        for (int j=0;j<G;++j) x[j]+=__shfl_down_sync(0xffffffffu,x[j],i);
    }
    if (!lane) for (int j=0;j<G;++j) s[(h+j)*(H+B)+r]=x[j]/16.f;
}
template<int G> static __global__ void grouped_scores(const float* q,const float* k,float* s,int prefix) {
    grouped_scores_stage<G>(q,k,s,prefix);
}
