#pragma once
#include "basalt/gpu/runtime.hpp"
namespace refill_probe {
cudaError_t choose(cudaStream_t verify, cudaStream_t& refill, int& original, int& alternate);
}
