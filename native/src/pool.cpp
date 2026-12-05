#include "pool.hpp"

namespace csi {

Pool::Pool(int threads) {
    for (int i = 1; i < threads; i++) workers_.emplace_back([this] { loop(); });
}

Pool::~Pool() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    start_.notify_all();
    for (auto& t : workers_) t.join();
}

// Takes tasks until none are left (called with the lock held; runs each task unlocked).
void Pool::work(std::unique_lock<std::mutex>& lock) {
    while (tasks_ && next_ < tasks_->size()) {
        const auto& task = (*tasks_)[next_++];
        lock.unlock();
        std::exception_ptr err;
        try {
            task();
        } catch (...) {
            err = std::current_exception();
        }
        lock.lock();
        if (err && !error_) error_ = err;
        if (--pending_ == 0) done_.notify_all();
    }
}

void Pool::loop() {
    std::unique_lock<std::mutex> lock(mu_);
    uint64_t seen = generation_;
    for (;;) {
        start_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        work(lock);
    }
}

void Pool::run(const std::vector<std::function<void()>>& tasks) {
    if (tasks.empty()) return;
    std::unique_lock<std::mutex> lock(mu_);
    tasks_ = &tasks;
    next_ = 0;
    pending_ = tasks.size();
    error_ = nullptr;
    generation_++;
    start_.notify_all();
    work(lock);
    done_.wait(lock, [&] { return pending_ == 0; });
    tasks_ = nullptr;
    if (error_) std::rethrow_exception(error_);
}

}  // namespace csi
