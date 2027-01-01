#include "refill_probe.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
namespace refill_probe {
static __global__ void compute_delay(unsigned long long ticks) {
    const auto t=wall_clock64();
    while(wall_clock64()-t<ticks) __builtin_amdgcn_s_sleep(1);
}
// Exercise the same direction, stream submission and graph dependency as the refill.
static hipError_t measure_overlap(hipStream_t b,hipStream_t a,hipGraphExec_t plan,hipEvent_t ready,hipEvent_t done,
                          void* dev, const void* host, int& votes) {
    using Clock=std::chrono::steady_clock;
    votes=0;
    for(int r=0;r<4;++r){
        double ms[3];
        for(int mode=0;mode<3;++mode){
            auto t=Clock::now();
            auto e=hipSuccess;
            if(mode==2){
                e=hipEventRecord(ready,b);
                if(e==hipSuccess)e=hipStreamWaitEvent(a,ready,0);
            }
            if(mode!=0){
                for(int i=0;i<32 && e==hipSuccess;++i)e=hipMemcpyAsync(dev,host,2<<20,hipMemcpyHostToDevice,a);
                if(e==hipSuccess)e=hipEventRecord(done,a);
                if(e==hipSuccess){auto q=hipStreamQuery(a);if(q!=hipErrorNotReady)e=q;}
            }
            if(mode!=1 && e==hipSuccess)e=hipGraphLaunch(plan,b);
            const auto v=hipStreamSynchronize(b), f=hipStreamSynchronize(a);
            if(e!=hipSuccess)return e;
            if(v!=hipSuccess)return v;
            if(f!=hipSuccess)return f;
            ms[mode]=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
        }
        if(r && ms[0]>=1 && ms[1]>=1 && ms[2]<std::max(ms[0],ms[1])+0.4*std::min(ms[0],ms[1]))++votes;
    }
    return hipSuccess;
}
// Runs before any refill work, outside the model graphs. No model data or state is used.
cudaError_t choose(cudaStream_t verify, cudaStream_t& refill, int& original, int& alternate) {
    original = alternate = -1;
    int device = 0, khz = 0;
    auto e = hipGetDevice(&device);
    if (e != hipSuccess) return e;
    e = hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device);
    if (e == hipErrorNotSupported || e == hipErrorInvalidValue) { (void)hipGetLastError(); return hipSuccess; }
    if (e != hipSuccess || khz <= 0 || khz > 1000000) return e;
    hipEvent_t ready = nullptr, done = nullptr;
    hipStream_t other = nullptr;
    hipGraph_t graph = nullptr;
    hipGraphExec_t plan = nullptr;
    void *dev = nullptr, *host = nullptr;
    e = hipMalloc(&dev, 2<<20);
    if (e == hipSuccess) e = hipHostMalloc(&host, 2<<20, hipHostMallocDefault);
    if (e == hipSuccess) e = hipEventCreateWithFlags(&ready, hipEventDisableTiming);
    if (e == hipSuccess) e = hipEventCreateWithFlags(&done, hipEventDisableTiming);
    const bool no_scratch = e == hipErrorOutOfMemory;
    if (e == hipSuccess) {
        std::memset(host, 0xa3, 2<<20);
        e = hipStreamBeginCapture(verify, hipStreamCaptureModeThreadLocal);
        if (e == hipSuccess) {
            for (int i=0; i<24 && e==hipSuccess; ++i) {
                compute_delay<<<1,1,0,verify>>>(khz/10);
                e = hipGetLastError();
            }
            const auto end = hipStreamEndCapture(verify, &graph);
            if (e == hipSuccess) e = end;
        }
        if (e == hipSuccess) e = hipGraphInstantiate(&plan, graph, nullptr, nullptr, 0);
    }
    // Optional scratch allocations must not displace the model when memory is tight.
    if (no_scratch) { (void)hipGetLastError(); e = hipSuccess; }
    else if (e == hipSuccess) {
        e = measure_overlap(verify, refill, plan, ready, done, dev, host, original);
        if (e == hipSuccess && original < 2) {
            e = hipStreamCreateWithFlags(&other, hipStreamNonBlocking);
            if (e == hipSuccess) {
                e = measure_overlap(verify, other, plan, ready, done, dev, host, alternate);
                if (e == hipSuccess && alternate >= 2) std::swap(refill, other);
            } else if (e == hipErrorOutOfMemory) { (void)hipGetLastError(); e = hipSuccess; }
        }
    }
    auto record = [&](hipError_t status) { if (e == hipSuccess) e = status; };
    if (other) record(hipStreamDestroy(other));
    if (plan) record(hipGraphExecDestroy(plan));
    if (graph) record(hipGraphDestroy(graph));
    if (done) record(hipEventDestroy(done));
    if (ready) record(hipEventDestroy(ready));
    if (host) record(hipHostFree(host));
    if (dev) record(hipFree(dev));
    return e;
}
}
