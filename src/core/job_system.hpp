#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace xpbd {

// Persistent, zero-allocation-per-dispatch parallel_for thread pool.
// Sized specifically to avoid oversubscribing Godot's main/render threads on Steam Deck (4C/8T).
class JobSystem {
public:
    explicit JobSystem(uint32_t requested_threads = 0);
    ~JobSystem();

    JobSystem(const JobSystem&) = delete;
    JobSystem& operator=(const JobSystem&) = delete;

    // Parallel range [0, count) split into cache-friendly chunks of at least min_grain.
    // Calling thread also participates in work execution to eliminate idle wait overhead.
    // Re-entrancy safe: nested parallel_for calls from within an active dispatch execute inline.
    template <typename Fn>
    void parallel_for(uint32_t count, uint32_t min_grain, Fn&& fn) {
        if (count == 0) return;
        if (worker_count_ == 0 || count <= min_grain || is_in_active_dispatch()) {
            fn(0u, count);
            return;
        }
        uint32_t num_threads = worker_count_ + 1;
        uint32_t grain = std::max(min_grain, (count + num_threads * 4 - 1) / (num_threads * 4));
        if (grain >= count) {
            fn(0u, count);
            return;
        }
        auto thunk = [&](uint32_t begin, uint32_t end) { fn(begin, end); };
        dispatch_and_wait(count, grain, thunk);
    }

    uint32_t thread_count() const { return worker_count_ + 1; }
    static uint32_t recommended_steamdeck_threads(uint32_t max_cap = 6);

private:
    bool is_in_active_dispatch() const;
    void worker_loop(uint32_t worker_idx);
    void dispatch_and_wait(uint32_t count, uint32_t grain, const std::function<void(uint32_t, uint32_t)>& fn);

    std::vector<std::thread> workers_;
    uint32_t worker_count_ = 0;

    std::mutex mutex_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;

    const std::function<void(uint32_t, uint32_t)>* active_fn_ = nullptr;
    uint32_t total_count_ = 0;
    uint32_t grain_size_ = 64;
    std::atomic<uint32_t> next_index_{0};
    uint64_t generation_ = 0;
    std::atomic<uint32_t> remaining_workers_{0};
    bool shutdown_ = false;
};

} // namespace xpbd
