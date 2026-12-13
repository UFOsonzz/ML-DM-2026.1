#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace yolo {

/**
 * Lightweight C++20 thread pool for lock-free chunked data and layer parallelism.
 */
class ThreadPool {
public:
    explicit ThreadPool(int num_threads = default_thread_count()) {
        resize(num_threads);
    }

    ~ThreadPool() {
        shutdown();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    static int default_thread_count() {
        const unsigned int hw = std::thread::hardware_concurrency();
        return static_cast<int>(std::max(1u, std::min(8u, hw == 0 ? 4u : hw)));
    }

    void resize(int num_threads) {
        std::lock_guard<std::mutex> api_lock(call_mutex_);
        const int target = std::max(1, num_threads);
        if (target == num_threads_ && static_cast<int>(workers_.size()) == target - 1) {
            return;
        }
        shutdown();

        num_threads_ = target;
        stop_ = false;
        workers_.reserve(static_cast<std::size_t>(num_threads_ - 1));
        for (int w = 0; w < num_threads_ - 1; ++w) {
            workers_.emplace_back([this, w]() { worker_loop(w); });
        }
    }

    [[nodiscard]] int num_threads() const { return num_threads_; }

    template <typename Fn>
    void parallel_for_chunks(int count, Fn&& fn) {
        if (count <= 0) {
            return;
        }
        if (in_worker_flag() || num_threads_ <= 1 || count == 1) {
            fn(0, 0, count);
            return;
        }

        std::lock_guard<std::mutex> api_lock(call_mutex_);
        const int chunks = std::min(count, num_threads_);
        if (chunks <= 1) {
            fn(0, 0, count);
            return;
        }

        {
            std::lock_guard<std::mutex> lock(task_mutex_);
            current_count_ = count;
            current_chunks_ = chunks;
            current_fn_ = [&](int cid, int begin, int end) { fn(cid, begin, end); };
            pending_ = chunks - 1;
            ++generation_;
        }
        cv_.notify_all();

        // Main thread processes chunk 0 directly while workers process chunks [1..chunks-1].
        fn(0, 0, count / chunks);

        std::unique_lock<std::mutex> lock(task_mutex_);
        done_cv_.wait(lock, [this]() { return pending_ == 0; });
        current_fn_ = nullptr;
    }

    template <typename Fn>
    void parallel_for(int count, Fn&& fn) {
        parallel_for_chunks(count, [&fn](int /*cid*/, int begin, int end) {
            for (int i = begin; i < end; ++i) {
                fn(i);
            }
        });
    }

private:
    static bool& in_worker_flag() {
        static thread_local bool flag = false;
        return flag;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(task_mutex_);
            stop_ = true;
            ++generation_;
        }
        cv_.notify_all();
        for (std::thread& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
    }

    void worker_loop(int worker_idx) {
        std::size_t my_gen = 0;
        while (true) {
            std::function<void(int, int, int)> task;
            int count = 0;
            int chunks = 0;
            {
                std::unique_lock<std::mutex> lock(task_mutex_);
                cv_.wait(lock, [&]() { return stop_ || generation_ != my_gen; });
                if (stop_) {
                    return;
                }
                my_gen = generation_;
                task = current_fn_;
                count = current_count_;
                chunks = current_chunks_;
            }

            const int cid = worker_idx + 1;
            if (cid < chunks && task) {
                const int begin = static_cast<int>((static_cast<long long>(count) * cid) / chunks);
                const int end = static_cast<int>((static_cast<long long>(count) * (cid + 1)) / chunks);
                in_worker_flag() = true;
                task(cid, begin, end);
                in_worker_flag() = false;

                std::lock_guard<std::mutex> lock(task_mutex_);
                if (--pending_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex call_mutex_;
    std::mutex task_mutex_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::function<void(int, int, int)> current_fn_;
    int current_count_ = 0;
    int current_chunks_ = 0;
    int pending_ = 0;
    std::size_t generation_ = 0;
    bool stop_ = false;
};

inline ThreadPool& global_pool() {
    static ThreadPool pool;
    return pool;
}

inline void set_num_threads(int n) {
    global_pool().resize(n);
}

inline int get_num_threads() {
    return global_pool().num_threads();
}

template <typename Fn>
inline void parallel_for(int count, Fn&& fn) {
    global_pool().parallel_for(count, std::forward<Fn>(fn));
}

template <typename Fn>
inline void parallel_for_chunks(int count, Fn&& fn) {
    global_pool().parallel_for_chunks(count, std::forward<Fn>(fn));
}

}  // namespace yolo
