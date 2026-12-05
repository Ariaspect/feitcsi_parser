// A fixed set of worker threads that run a batch of tasks together with the caller (fork-join). The workers live as
// long as the pool, so their thread-local tables (FFT plans, phase tables, chirp-z pieces) are built once.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace csi {

class Pool {
public:
    explicit Pool(int threads);   // threads in all, the caller included
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    int size() const { return int(workers_.size()) + 1; }
    // Runs every task (the caller takes part) and returns when all are done; rethrows a task's exception. Not
    // reentrant: a task must not call run.
    void run(const std::vector<std::function<void()>>& tasks);

private:
    void work(std::unique_lock<std::mutex>& lock);
    void loop();
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable start_, done_;
    const std::vector<std::function<void()>>* tasks_ = nullptr;
    size_t next_ = 0, pending_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
    std::exception_ptr error_;
};

}  // namespace csi
