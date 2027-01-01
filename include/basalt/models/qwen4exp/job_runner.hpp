#pragma once
#include "basalt/core/spin_wait.hpp"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace basalt::models::qwen4exp::engine_local {
// A single owner submits one job at a time. join() waits for the job, not the persistent thread.
class JobRunner {
public:
    JobRunner() = default;
    JobRunner(const JobRunner&) = delete;
    JobRunner& operator=(const JobRunner&) = delete;
    ~JobRunner() {
        join();
        if (th_.joinable()) {
            { std::lock_guard<std::mutex> lk(m_); stop_ = true; }
            cv_.notify_one();
            th_.join();
        }
    }
    void run(std::function<void()> fn) {
        join();
        if (!th_.joinable()) th_ = std::thread([this] { loop(); });
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = std::move(fn);
            done_.store(false, std::memory_order_release);
            has_ = true;
        }
        cv_.notify_one();
    }
    bool finished() const { return done_.load(std::memory_order_acquire); }
    void join() {
        // the caller has nothing else to do: poll rather than sleep, so the job's end is seen at once
        basalt::core::SpinWait spin;
        while (!finished()) spin();
    }
private:
    void loop() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [this] { return has_ || stop_; });
            if (!has_) return;
            std::function<void()> fn;
            fn.swap(fn_);
            has_ = false;
            lk.unlock();
            fn();
            fn = nullptr;   // Release captured resources before the owner observes completion.
            done_.store(true, std::memory_order_release);
            lk.lock();
        }
    }
    bool has_ = false, stop_ = false;
    std::atomic<bool> done_{true};
    std::mutex m_;
    std::condition_variable cv_;
    std::function<void()> fn_;
    std::thread th_;
};
}  // namespace basalt::models::qwen4exp::engine_local
