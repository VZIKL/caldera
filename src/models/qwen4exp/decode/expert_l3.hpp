#pragma once

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/cpu.hpp"

#include <optional>

namespace basalt::models::qwen4exp {

inline bool l3_kquant_layer(const kernels::cpu::ExpertLayout& layout, int64_t layer) {
    if (!layout.native || layout.has_per_expert(layer)) return false;
    const auto& f = layout.fmt[(size_t) layer];
    return f.d_type == GGML_TYPE_Q6_K && f.up_type == f.gu_type &&
           (f.gu_type == GGML_TYPE_Q5_K || f.gu_type == GGML_TYPE_Q6_K);
}

// Called once at startup, before any driver has a pointer to the pool.
inline void try_l3_split(std::optional<kernels::cpu::ExpertPool>& pool, kernels::cpu::PoolCount workers,
                         const kernels::cpu::ExpertLayout& layout) {
    if (pool->is_hybrid() || pool->workers() < 2) return;
    for (int64_t l = 0; l < layout.n_layers; ++l) {
        if (!l3_kquant_layer(layout, l)) continue;
        const auto groups = platform::cpu_l3_groups();
        if (groups.size() < 2 || groups.size() > kernels::cpu::ExpertPool::kMaxGroups ||
            groups.size() > (size_t) pool->workers()) return;
        if (pool->split_by_groups(groups)) {
            log::info("basalt generate", "expert pool: %d L3 groups for K-quant decode", pool->groups());
        } else {
            // A failed pin can leave earlier workers bound to their groups.
            const auto affinity = pool->affinity();
            pool.emplace(workers, affinity);
            log::warn("basalt generate", "expert pool: L3 pinning failed, using the shared queue");
        }
        return;
    }
}

}  // namespace basalt::models::qwen4exp
