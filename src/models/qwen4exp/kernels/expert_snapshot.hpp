#pragma once
#include "basalt/gpu/runtime.hpp"
namespace basalt::expert_snapshot {
using Word = unsigned long long;
constexpr size_t count = 40 * 256;
cudaError_t stage(Word* dst, unsigned char* base, size_t offset, cudaStream_t stream, bool& pulled);
} // namespace basalt::expert_snapshot
