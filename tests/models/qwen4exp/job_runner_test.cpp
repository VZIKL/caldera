// Host-side lifetime and ordering of the verifier and adaptive-copy workers.
#include "basalt/models/qwen4exp/job_runner.hpp"

#include <cstdio>
#include <memory>
#include <semaphore>

using basalt::models::qwen4exp::engine_local::JobRunner;

int main() {
    int count = 0;
    {
        std::binary_semaphore release(0);
        JobRunner runner;
        runner.join();
        if (!runner.finished()) return 1;
        runner.run([&] { release.acquire(); });
        JobRunner other;
        bool ran = false;
        other.run([&] { ran = true; });
        other.join();
        const bool premature = runner.finished();
        release.release();
        if (!ran || premature) return 1;

        for (int i = 1; i <= 256; ++i) {
            auto token = std::make_shared<int>(i);
            std::weak_ptr<int> weak = token;
            runner.run([&, token = std::move(token)] {
                static thread_local int sequence = 0;
                if (++sequence == *token) ++count;
            });
            runner.join();
            if (!runner.finished() || count != i || !weak.expired()) return 1;
        }
        runner.run([&] { ++count; });   // destruction must wait for the last job
    }
    if (count != 257) return 1;
    std::puts("job runner: persistent thread, completion, captures and shutdown passed");
    return 0;
}
