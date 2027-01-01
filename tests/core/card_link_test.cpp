// Both the planner and --link-rates use the completed-copy probe. No model or fixed PCIe rate required.
#include "basalt/core/card_link.hpp"
#include "basalt/core/device.hpp"
#include "basalt/gpu/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>

int main() {
    using namespace basalt::core;
    const int count = device_count();
    if (count == 0) return 77;
    int before = -1, after = -1;
    if (cudaGetDevice(&before) != cudaSuccess) return 1;
    if (device_h2d_gbps(-1) != 0 || device_h2d_gbps(count) != 0) return 1;

    std::string samples = "stale";
    const double best = probe_h2d_gbps(&samples);
    std::printf("current device: %.1f GB/s (samples: %s)\n", best, samples.c_str());
    if (!(best > 0) || !std::isfinite(best)) return 1;
    std::istringstream in(samples);
    double maximum = 0;
    for (int i = 0; i < 4; ++i) {
        double rate;
        if (!(in >> rate) || rate < 0 || !std::isfinite(rate)) return 1;
        maximum = std::max(maximum, rate);
    }
    std::string extra;
    if (in >> extra || std::abs(maximum - best) > 0.050001) return 1;   // samples are rounded to one decimal

    const double other = device_h2d_gbps((before + 1) % count);
    if (!(other > 0) || !std::isfinite(other)) return 1;
    return cudaGetDevice(&after) == cudaSuccess && before == after ? 0 : 1;
}
