#include "job_system.hpp"

#include <algorithm>

namespace xpbd {

namespace {
thread_local const JobSystem* tl_active_job_system = nullptr;

struct ScopedActiveJobSystem {
    const JobSystem* prev;
    explicit ScopedActiveJobSystem(const JobSystem* cur) : prev(tl_active_job_system) {
        tl_active_job_system = cur;
    }
    ~ScopedActiveJobSystem() {
        tl_active_job_system = prev;
    }
};
} // namespace

bool JobSystem::is_in_active_dispatch() const {
    return tl_active_job_system == this;
}

uint32_t JobSystem::recommended_steamdeck_threads(uint32_t max_cap) {
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw <= 2) return 1;
    // Reserve 2 logical threads for Godot's main/render/audio threads (important on 4C/8T Zen 2).
    uint32_t usable = hw - 2;
    return std::clamp(usable, 1u, std::max(1u, max_cap));
}

JobSystem::JobSystem(uint32_t requested_threads) {
    uint32_t total_threads = requested_threads > 0
        ? requested_threads
        : recommended_steamdeck_threads(6);
    worker_count_ = (total_threads > 1) ? (total_threads - 1) : 0;

    workers_.reserve(worker_count_);
    for (uint32_t i = 0; i < worker_count_; ++i) {
        workers_.emplace_back(&JobSystem::worker_loop, this, i);
    }
}

JobSystem::~JobSystem() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        shutdown_ = true;
        generation_++;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void JobSystem::dispatch_and_wait(
    uint32_t count,
    uint32_t grain,
    const std::function<void(uint32_t, uint32_t)>& fn
) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        active_fn_ = &fn;
        total_count_ = count;
        grain_size_ = grain;
        next_index_.store(0, std::memory_order_relaxed);
        remaining_workers_.store(worker_count_, std::memory_order_release);
        generation_++;
    }
    cv_start_.notify_all();

    // Calling thread executes chunks alongside workers.
    {
        ScopedActiveJobSystem active_guard(this);
        while (true) {
            uint32_t start = next_index_.fetch_add(grain, std::memory_order_relaxed);
            if (start >= count) break;
            uint32_t end = std::min(start + grain, count);
            fn(start, end);
        }
    }

    // Spin briefly (microseconds) before sleeping on CV for minimum dispatch latency.
    for (int spin = 0; spin < 256; ++spin) {
        if (remaining_workers_.load(std::memory_order_acquire) == 0) {
            return;
        }
        std::this_thread::yield();
    }

    std::unique_lock<std::mutex> lock(mutex_);
    cv_done_.wait(lock, [this]() {
        return remaining_workers_.load(std::memory_order_acquire) == 0;
    });
}

void JobSystem::worker_loop(uint32_t /*worker_idx*/) {
    uint64_t seen_gen = 0;
    while (true) {
        const std::function<void(uint32_t, uint32_t)>* fn = nullptr;
        uint32_t count = 0;
        uint32_t grain = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_start_.wait(lock, [this, seen_gen]() {
                return shutdown_ || generation_ != seen_gen;
            });
            if (shutdown_) return;
            seen_gen = generation_;
            fn = active_fn_;
            count = total_count_;
            grain = grain_size_;
        }

        {
            ScopedActiveJobSystem active_guard(this);
            while (true) {
                uint32_t start = next_index_.fetch_add(grain, std::memory_order_relaxed);
                if (start >= count) break;
                uint32_t end = std::min(start + grain, count);
                (*fn)(start, end);
            }
        }

        if (remaining_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lock(mutex_);
            cv_done_.notify_one();
        }
    }
}

} // namespace xpbd
