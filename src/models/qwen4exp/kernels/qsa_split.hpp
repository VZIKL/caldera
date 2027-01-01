#pragma once
#include <cstddef>
namespace basalt::kernels {
// Device steps for weighted KV blocks; nullptr for the dense draft vocabulary. False: use the original selector.
bool split_select(const float* scores, const int* steps, int rows, int stride, int blocks, int cap,
                  int* ids, void* scratch, size_t bytes, void* stream);
}
