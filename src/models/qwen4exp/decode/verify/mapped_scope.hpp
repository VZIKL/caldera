#pragma once
#include "../../kernels/mapped_transfer.hpp"
namespace basalt::mapped_transfer {
// The verifier calls its layer callback synchronously on this driver. Never share a ticket between verifiers.
inline thread_local Ticket* current = nullptr;
struct Scope {
    Ticket* old = current;
    explicit Scope(Ticket* box) { current = box; }
    ~Scope() { current = old; }
};
} // namespace basalt::mapped_transfer
