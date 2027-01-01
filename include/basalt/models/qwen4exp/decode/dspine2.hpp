#pragma once
#include <functional>
#include <unordered_map>
#include "basalt/core/model_file.hpp"
#include "basalt/gpu/runtime.hpp"

namespace basalt::core {
class NativeHead;
struct SessionState;
struct ModelGeometry;

// Tencent Qwen4-35B-A3B-DSpine2-b8: a single sequence, no draft KV cache.
class Dspine2 {
public:
    static constexpr int H = 2048, width = 8, ld = H * 8;
    static constexpr size_t weight_bytes = 1122088024, scratch_bytes = 32 << 20;
    static size_t plan_bytes(int64_t cells);
    Dspine2() = default;
    Dspine2(const Dspine2&) = delete;
    Dspine2& operator=(const Dspine2&) = delete;
    ~Dspine2();
    bool on() const { return arena_ != nullptr; }
    bool load(const FileRange&, const Json&, const ModelGeometry&, const SessionState&, std::string&);
    bool bind(const NativeHead&, int64_t vocab, int max_t, std::string&);
    float* taps(bool prompt) const { return taps_ + (prompt ? width * ld : 0); }
    float* scores() const { return scores_; }
    void reset() { end_ = -1; }
    bool commit(bool prompt, int rows, int64_t start, cudaStream_t, std::string&);
    bool draft(int anchor, int64_t pos, int kept, const SessionState&, cudaStream_t, int32_t*, float*, std::string&,
               const std::function<bool()>& before_gdn, const std::function<void()>& after_launch);
private:
    size_t q6_row_ = 0;
    bool q8_ = false;
    uint8_t* arena_ = nullptr;
    float *taps_ = nullptr, *history_ = nullptr, *scores_ = nullptr, *work_ = nullptr;
    int64_t end_ = -1, blocks_ = 0;
    const void* head_ = nullptr;
    struct Weight {
        size_t offset, count;
        int unit, plane_rows;
    };
    std::unordered_map<std::string, Weight> weights_;
};
}
