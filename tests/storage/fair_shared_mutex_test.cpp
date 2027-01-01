#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>

#include "vortex/storage/fair_shared_mutex.hpp"

using vortex::storage::FairSharedMutex;
using namespace std::chrono_literals;

// The readers overlap all the time, so there is never a moment without one.
// With a plain std::shared_mutex on Linux the writer hardly ever gets in.
TEST(FairSharedMutexTest, ConstantReadersDoNotKeepAWriterOut) {
    FairSharedMutex   mutex;
    std::atomic<bool> stop {false};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t)
        readers.emplace_back([&] {
            while (!stop) {
                std::shared_lock lock(mutex);
                std::this_thread::sleep_for(1ms);
            }
        });

    auto writer = std::async(std::launch::async, [&] {
        for (int i = 0; i < 50; ++i)
            std::unique_lock lock(mutex);
    });
    const bool finished = writer.wait_for(10s) == std::future_status::ready;

    stop = true;                    // also lets a starved writer finish: no hanging test
    for (auto& r : readers) r.join();
    EXPECT_TRUE(finished);
}

// Neither may be shut out for good, and a writer must be alone.
TEST(FairSharedMutexTest, ReadersAndWritersTakeTurnsAndWritersAreAlone) {
    FairSharedMutex   mutex;
    int               a = 0, b = 0;          // a writer changes both; they must always match
    std::atomic<int>  mismatches {0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 2; ++t)
        threads.emplace_back([&] {
            for (int i = 0; i < 5000; ++i) {
                std::unique_lock lock(mutex);
                ++a;
                ++b;
            }
        });
    for (int t = 0; t < 4; ++t)
        threads.emplace_back([&] {
            for (int i = 0; i < 5000; ++i) {
                std::shared_lock lock(mutex);
                if (a != b) ++mismatches;
            }
        });
    for (auto& t : threads) t.join();
    EXPECT_EQ(mismatches.load(), 0);
    EXPECT_EQ(a, 10000);
    EXPECT_EQ(b, 10000);
}
