#pragma once
#include "../../kernels/qsa_split.hpp"
namespace basalt::kernels {
// The spare graph bank is only free when the verifier always uses the host doorbell.
constexpr bool dual_qsa(bool dspine, bool resident, int slots, long long blocks) {
    return dspine && !resident && slots == 1 && blocks >= 33793 && blocks <= 24*4096;
}
constexpr bool split_window(long long pos) { return pos >= 131072; }
static_assert(dual_qsa(true,false,1,67842) && !dual_qsa(true,true,1,67842) && !dual_qsa(false,false,1,67842));
static_assert(!dual_qsa(true,false,2,67842) && !dual_qsa(true,false,1,33792));
static_assert(!dual_qsa(true,false,0,67842) && !dual_qsa(true,false,1,98305));
static_assert(!split_window(131071) && split_window(131072));
}
