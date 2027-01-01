#pragma once
#include "mapped_transfer.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
namespace basalt::kernels {
// gfx1100 solo Top8 only. aliases: 256 device-visible addresses for this layer, zero for
// unavailable. Caller owns a coherent, immutable snapshot and weights until graph completion.
void dec_moe_route_bus(const DmRouteArgs& a, const float* logits, int32_t* ids, float* weights, bool norm, void* stream,
                       const unsigned long long* aliases, mapped_transfer::Batch* batch, mapped_transfer::Ticket* box);
void mapped_expert_stage(bool, const NativeExpertLayout&, int, const DmPlan*, mapped_transfer::Batch*,
                         mapped_transfer::Ticket*, const void*, void*, float*, void*);
} // namespace basalt::kernels
