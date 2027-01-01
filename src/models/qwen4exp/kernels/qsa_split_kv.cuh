// Split a score row over CTAs. The last pass reuses the histograms for 32-entry selection masks.
namespace split_kv {
template<int Cells> struct Work {
    static constexpr int masks = Cells==1 ? 8 : 3;
    static constexpr int parts = masks*8;
    unsigned prefix;
    int above;
    unsigned arrived;
    union { int bins[parts][256]; uint2 bits[1024][masks]; };
};
template<int Cells,int Shift>
__device__ __forceinline__ void finish_digit(const int* steps, int cap, Work<Cells>* scratch, int row) {
    const int t=threadIdx.x;
    if (Cells==4 && steps[row*kStepCount+kStepNKv]<=steps[row*kStepCount+kStepWidth]) return;
    __shared__ int bins[256],digit,above;
    auto& work=scratch[row];
    int sum=0;
    #pragma unroll 8
    for(int i=0;i<work.parts;++i) sum+=work.bins[i][t];
    bins[t]=sum;
    __syncthreads();
    const int width=Cells==1 ? cap : steps[row*kStepCount+kStepWidth];
    if(t<32) choose_topk_digit(bins,width,Shift==24?0:work.above,digit,above);
    __syncthreads();
    if(!t) {
        work.prefix=(Shift==24 ? 0 : work.prefix) | (unsigned(digit)<<Shift);
        work.above=above;
        work.arrived=0;
    }
}
template<int Cells>
__global__ void select_first(const int* steps, int cap, Work<Cells>* scratch) {
    finish_digit<Cells,24>(steps,cap,scratch,blockIdx.x);
}
template<int Cells, int Shift>
__global__ void histogram(const float* scores, const int* steps, int stride, int cap, Work<Cells>* scratch) {
    __shared__ int hist[8][256];
    const int row=blockIdx.y, t=threadIdx.x, lane=t%32, w=t/32;
    auto& work=scratch[row];
    const int n=Cells==1 ? stride : steps[row*kStepCount+kStepNKv];
    if (Cells==4 && n<=steps[row*kStepCount+kStepWidth]) return; // The indexer skips identity scores.
    unsigned prefix=Shift==24 ? 0 : work.prefix;
    if constexpr (Shift>=0) {
        for (int j=lane;j<256;j+=32) hist[w][j]=0;
        __syncwarp();
    }
    #pragma unroll
    for (int i=0;i<16;++i) {
        int b=blockIdx.x*4096+i*256+t;
        bool valid=b*Cells<n;
        unsigned key=valid ? order_key(scores[row*stride+b]) : 0;
        if constexpr (Shift>=0) {
            constexpr unsigned mask=0xffffff00u<<Shift;
            if(valid && (key&mask)==prefix) atomicAdd(&hist[w][(key>>Shift)&255],min(Cells,n-b*Cells));
        } else {
            unsigned gt=__ballot_sync(0xffffffffu,valid && key>prefix);
            unsigned eq=__ballot_sync(0xffffffffu,valid && key==prefix);
            if(!lane)work.bits[(b/32)/work.masks][(b/32)%work.masks]=make_uint2(gt,eq);
        }
    }
    if constexpr (Shift>=0) {
        __syncthreads();
        int sum=0;
        #pragma unroll
        for(int i=0;i<8;++i)sum+=hist[i][t];
        work.bins[blockIdx.x][t]=sum;
        if constexpr (Shift < 24) {
            // Release the whole tile, acquire all earlier tiles in the last CTA. No grid-wide wait.
            __shared__ unsigned last;
            __syncthreads();
            if (!t) last = __hip_atomic_fetch_add(&work.arrived, 1u, __ATOMIC_ACQ_REL,
                                                   __HIP_MEMORY_SCOPE_AGENT) + 1u == gridDim.x;
            __syncthreads();
            if (last) finish_digit<Cells,Shift>(steps,cap,scratch,row);
        }
    }
}
template<int Cells>
__global__ void __launch_bounds__(1024) emit_ids(const int* steps, int stride, int cap, const Work<Cells>* scratch, int* ids) {
    const int row=blockIdx.x,t=threadIdx.x;
    const int width=Cells==1 ? cap : steps[row*kStepCount+kStepWidth];
    const int n=Cells==1 ? stride : steps[row*kStepCount+kStepNKv];
    if (n<=width) {
        for(int j=t;j<n;j+=1024) ids[row*cap+j]=j;
        return;
    }
    const auto& work=scratch[row];
    constexpr int M=Work<Cells>::masks;
    __shared__ int scan[33];
    int g=0,e=0,total;
    uint2 a[M];
    #pragma unroll
    for(int i=0;i<M;++i){
        a[i]=work.bits[t][i];
        g+=__popc(a[i].x)*Cells;e+=__popc(a[i].y)*Cells;
    }
    // Only the final block can be partial. It contributes to no later valid thread's offset.
    int budget=width-work.above-block_excl_scan(e,scan,total);
    int pos=block_excl_scan(g+min(e,max(0,budget)),scan,total);
    for(int i=0;i<M;++i) {
        unsigned hit=a[i].x | (budget>0 ? a[i].y : 0);
        while(hit) {
            int j=__ffs(hit)-1;
            int id=((t*M+i)*32+j)*Cells;
            int take=min(Cells,n-id);
            if(a[i].y & (1u<<j)) {take=min(take,budget);budget-=take;}
            for(int c=0;c<take;++c) ids[row*cap+pos++]=id+c;
            hit&=hit-1;
            if(!budget)hit&=a[i].x;
        }
    }
}
template<int Cells>
void run(const float* scores,const int* steps,int rows,int stride,int cap,int* ids,Work<Cells>* scratch,cudaStream_t s){
    dim3 grid(Work<Cells>::parts,rows);
    auto pass=[&]<int Shift>() {
        histogram<Cells,Shift><<<grid,256,0,s>>>(scores,steps,stride,cap,scratch);
        if constexpr (Shift==24) select_first<Cells><<<rows,256,0,s>>>(steps,cap,scratch);
    };
    pass.template operator()<24>();pass.template operator()<16>();
    pass.template operator()<8>();pass.template operator()<0>();
    histogram<Cells,-1><<<grid,256,0,s>>>(scores,steps,stride,cap,scratch);
    emit_ids<Cells><<<rows,1024,0,s>>>(steps,stride,cap,scratch,ids);
}
}
