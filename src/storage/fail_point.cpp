#include "vortex/storage/fail_point.hpp"

#include <atomic>
#include <cstring>

namespace vortex::storage {
    namespace {
        // Atomic: the database's background thread reaches failpoints too, while a
        // test thread arms and disarms them. Plain globals would be a data race.
        std::atomic<const char*> g_armed     {nullptr};   // nullptr = nothing armed (the normal case)
        std::atomic<unsigned>    g_remaining {0};
        std::atomic<bool>        g_fired     {false};
    }

    void FailPoint(const char* name)
    {
        const char* armed = g_armed.load();
        if (armed == nullptr || std::strcmp(armed, name) != 0)
            return;                          // normal runs: one atomic load
        if (g_remaining.fetch_sub(1) > 1)    // fetch_sub returns the value BEFORE subtracting
            return;

        // Two threads may get here at the same moment: only the one that disarms wins.
        if (!g_armed.compare_exchange_strong(armed, nullptr))
            return;
        g_fired = true;
        throw InjectedCrash{name};
    }

    void ArmFailPoint(const char* name, unsigned hit)
    {
        // The name last: a thread that sees it must also see the count.
        g_fired     = false;
        g_remaining = hit == 0 ? 1 : hit;
        g_armed     = name;
    }

    void DisarmFailPoints()
    {
        g_armed     = nullptr;
        g_remaining = 0;
        g_fired     = false;
    }

    bool FailPointFired()
    {
        return g_fired;
    }
}
