// src/core/card_link.cpp - see include/basalt/core/card_link.hpp.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/card_link.hpp"

#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include "basalt/gpu/runtime.hpp"

namespace basalt::core {

int enable_peer_access(int n, int& tried) {
    int pairs = 0, prev = 0;
    tried = 0;
    cudaGetDevice(&prev);
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) {
            int can = 0;
            if (a == b || cudaDeviceCanAccessPeer(&can, a, b) != cudaSuccess || !can) {
                (void) cudaGetLastError();
                continue;
            }
            ++tried;
            if (cudaSetDevice(a) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
            if (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled) ++pairs;
            (void) cudaGetLastError();
        }
    (void) cudaSetDevice(prev);
    return pairs;
}

// A single timed burst can read a link that is still in a low-power state, or sharing DMA, far too low.  Such a disturbance
// only ever slows a copy: nothing makes a correctly timed copy faster than the link carries.  So 1 GiB is copied as four
// bursts of 256 MiB, timed one by one, and the fastest is the link's figure.
double probe_h2d_gbps(std::string* samples) {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kBursts = 4;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t stream = nullptr;
    bool ok = cudaMallocHost(&h, kBytes) == cudaSuccess && cudaMalloc(&d, kBytes) == cudaSuccess &&
              cudaStreamCreate(&stream) == cudaSuccess;
    // HIP event intervals can miss the DMA time. Time each completed copy on the host instead.
    using Clock = std::chrono::steady_clock;
    double seconds[kBursts] = {};
    if (ok) std::memset(h, 0, kBytes);
    for (int b = -1; b < kBursts && ok; ++b) {   // first copy warms up the link
        const auto start = Clock::now();
        ok = cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
             cudaStreamSynchronize(stream) == cudaSuccess;
        if (b >= 0) {
            seconds[b] = std::chrono::duration<double>(Clock::now() - start).count();
            if (seconds[b] <= 1e-5) ok = false;   // a 256 MiB burst within 10 us is not a usable timing
        }
    }
    if (stream) cudaStreamDestroy(stream);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    double bw = -1.0;
    if (samples != nullptr) samples->clear();
    for (int b = 0; b < kBursts && ok; ++b) {
        const double s = (double) kBytes / seconds[b] / 1e9;
        bw = std::max(bw, s);
        if (samples != nullptr) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%s%.1f", b == 0 ? "" : " ", s);
            *samples += buf;
        }
    }
    if (!ok) (void) cudaGetLastError();
    return bw;
}

uint64_t card_free_bytes(int device) {
    const OnDevice on(device);
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return free_b;
}

}  // namespace basalt::core
