#pragma once
#include "expert_plan.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "../../kernels/mapped_route.hpp"

namespace basalt::core::mapped_experts {
inline bool wide(int n) {
    return n >= 5 && n <= 8;
}
constexpr size_t entries = 40 * 256;
using Addr = unsigned long long;
constexpr size_t bytes = entries * sizeof(Addr);

// Keep residency and glue tables intact. The second half of ptab0 is a per-window snapshot.
inline Addr* table(DecMoe& d) {
    if (!d.pin || !d.ptab0 || d.shadow0.size() != entries || d.pin_stride != entries * 24 + bytes)
        return nullptr;
    return d.ptab0 + entries;
}
inline bool supported() {
    const auto& lay = kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.size() != 40)
        return false;
    for (int l = 0; l < 40; ++l) {
        const auto& f = lay.fmt[l];
        if (f.h_bytes != 584 || f.act_bytes != 2336 || f.swiglu_limit || f.gate_softcap || f.up_softcap || f.gelu ||
            f.relu2_cap || f.up_off != f.gu_row * 512 || f.down_off != f.gu_row * 1024 || f.d_row != 420 ||
            lay.has_per_expert(l) || f.n_embd != 2048 || f.n_ff != 512 || f.gu_act == kernels::cpu::kNativeActF32 ||
            f.gu_type != (l < 16 ? 13 : 14) || f.up_type != f.gu_type || f.d_type != 14 ||
            f.bytes != (l < 16 ? 2301952u : 2580480u))
            return false;
    }
    return true;
}
// Windows HIP may map registered host RAM at a different GPU address. Only the device alias
// belongs in the plan. Never cast a CPU address or retain a pointer between windows.
inline size_t snapshot(const FileExpertSource* src, const int32_t* residency, Addr* out, size_t& different) {
    const bool ready = src && src->complement_ready() && src->complement_pinned() && !src->complement_unpinned();
    different = 0;
    size_t count = 0;
    for (size_t i = 0; i < entries; ++i) {
        out[i] = 0;
        if (!ready || residency[i] != -1)
            continue;
        const int l = int(i / 256), e = int(i % 256);
        const auto* ptr = src->device_alias(l, e);
        const auto* cpu = ptr ? src->resident_blob(l, e) : nullptr;
        if (cpu && !(reinterpret_cast<uintptr_t>(ptr) & 15u)) {
            different += ptr != cpu;
            out[i] = reinterpret_cast<Addr>(ptr);
            ++count;
        }
    }
    return count;
}
} // namespace basalt::core::mapped_experts
