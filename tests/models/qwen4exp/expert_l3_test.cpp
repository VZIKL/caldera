// Compare grouped decode with a shared queue, including when only one worker can drain two L3 groups.
#include "models/qwen4exp/decode/expert_l3.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels::cpu;
using basalt::models::qwen4exp::l3_kquant_layer;
using basalt::models::qwen4exp::try_l3_split;

int main() {
    ExpertLayout layout;
    layout.n_layers = 1;
    layout.fmt.resize(1);
    NativeFmt& f = layout.fmt[0];
    f.gu_type = f.up_type = f.d_type = GGML_TYPE_Q6_K;
    if (l3_kquant_layer(layout, 0)) return 1;
    layout.native = true;
    layout.expert_bytes = {{1}};
    if (l3_kquant_layer(layout, 0)) return 1;
    layout.expert_bytes.clear();
    f.up_type = GGML_TYPE_Q4_K;
    if (l3_kquant_layer(layout, 0)) return 1;
    f.gu_type = GGML_TYPE_Q4_K;
    if (l3_kquant_layer(layout, 0)) return 1;

    if (!cpu_avx2_ok()) return 77;
    std::optional<ExpertPool> store;
    const PoolCount count{2};
    store.emplace(count, PoolAffinity::All);
    try_l3_split(store, count, layout);
    if (store->groups() != 0) return 1;
    f.gu_type = f.up_type = GGML_TYPE_Q6_K;
    if (!l3_kquant_layer(layout, 0)) return 1;
    if (store->is_hybrid() || basalt::platform::cpu_l3_groups().size() != 2) return 77;
    try_l3_split(store, count, layout);
    auto& pool = *store;
    if (pool.groups() != 2) return 77;   // affinity can be restricted by the host

    constexpr int h = 2048, ff = 512;
    std::mt19937 rng(71);
    std::uniform_real_distribution<float> rnd(-0.1f, 0.1f);
    std::vector<float> row(h);
    for (auto gu : {GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        std::string err;
        if (!native_fmt(gu, GGML_TYPE_Q6_K, h, ff, f, err) || !l3_kquant_layer(layout, 0)) return 1;
        std::vector<uint8_t> blob(f.bytes);
        auto fill = [&](ggml_type type, size_t offset, size_t stride, int rows, int cols) {
            const auto quant = ggml_get_type_traits(type)->from_float_ref;
            for (int r = 0; r < rows; ++r) {
                for (int i = 0; i < cols; ++i) row[i] = rnd(rng);
                quant(row.data(), blob.data() + offset + r * stride, cols);
            }
        };
        fill(gu, 0, f.gu_row, 2 * ff, h);
        fill(GGML_TYPE_Q6_K, f.down_off, f.d_row, h, ff);
        ExpertJobMulti jobs[3]{};
        constexpr int widths[] = {1, 3, MAXT};
        constexpr int tokens = 1 + 3 + MAXT;
        std::vector<uint8_t> acts(tokens * f.act_bytes);
        std::vector<float> out(tokens * h);
        int slot = 0;
        for (int j = 0; j < 3; ++j) {
            jobs[j].blob = blob.data();
            jobs[j].nt = widths[j];
            for (int t = 0; t < widths[j]; ++t, ++slot) {
                for (float& v : row) v = rnd(rng);
                auto* a = acts.data() + slot * f.act_bytes;
                native_quant_act(f, row.data(), a);
                jobs[j].nact[t] = a;
                jobs[j].out[t] = out.data() + slot * h;
            }
        }
        pool.run_split_multi_native(f, jobs, 3, true);
        if (!std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); }) ||
            std::all_of(out.begin(), out.end(), [](float x) { return x == 0.f; })) return 1;
        const auto ref = out;
        for (int workers : {2, 1, 2}) {
            pool.set_active_workers(workers);
            if (pool.active_workers() != workers) return 1;
            std::fill(out.begin(), out.end(), -1.e30f);
            if (!pool.start_split_multi_native(f, jobs, 3)) return 1;
            pool.finish_split_multi_native();
            if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float))) {
                std::printf("L3 mismatch: %s, %d workers\n", ggml_type_name(gu), workers);
                return 1;
            }
        }
        std::printf("%s/Q6_K: two L3 queues match the shared queue for %d tokens\n", ggml_type_name(gu), tokens);
    }
    return 0;
}
