#include "expert_snapshot.hpp"
namespace basalt::expert_snapshot {
// Copy pointer bits, not floats. Each thread owns one full table entry.
static __global__ void snapshot(Word* dst, const Word* src) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}
cudaError_t stage(Word* dst, unsigned char* base, size_t offset, cudaStream_t stream, bool& pulled) {
    static_assert(count % 256 == 0 && sizeof(Word) == 8);
    pulled = false;
    unsigned char* alias = nullptr;
    auto rc = cudaHostGetDevicePointer(&alias, base, 0);
    if (rc == cudaErrorNotSupported || rc == cudaErrorInvalidValue) {
        (void)cudaGetLastError();
        return cudaMemcpyAsync(dst, base + offset, count * sizeof(Word), cudaMemcpyHostToDevice, stream);
    }
    if (rc != cudaSuccess)
        return rc;
    if (!alias || (reinterpret_cast<uintptr_t>(alias + offset) % alignof(Word)))
        return cudaErrorInvalidValue;
    snapshot<<<count / 256, 256, 0, stream>>>(dst, reinterpret_cast<const Word*>(alias + offset));
    pulled = true;
    return cudaGetLastError();
}
} // namespace basalt::expert_snapshot
