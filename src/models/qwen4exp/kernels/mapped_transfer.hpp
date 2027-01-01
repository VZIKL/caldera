#pragma once
#include <cstdint>
namespace basalt::mapped_transfer {
struct Grid {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(Grid) == 292);
constexpr int max_mapped_groups = 5;
constexpr int cap = 64, H = 2048, F = 512, groups = 12;
static_assert((cap * 51 >> 8) == groups);
static_assert(max_mapped_groups <= groups && cap == 8 * 8);
struct alignas(64) Ticket {
    alignas(64) uint32_t up, back, failed;
    alignas(64) Grid hidden[2 * cap];
    alignas(64) float gu[cap * 2 * F];
};
struct alignas(64) Batch {
    int n;
    unsigned long long ptr[groups], mask[groups];
    Grid input[64], hidden[2 * cap];
    alignas(64) float gu[cap * 2 * F];
};
inline Ticket* tickets(uint32_t* w) {
    return reinterpret_cast<Ticket*>(w + 64);
}
inline Batch* scratch(unsigned long long* table) {
    return reinterpret_cast<Batch*>(table + 40 * 256);
}
} // namespace basalt::mapped_transfer
