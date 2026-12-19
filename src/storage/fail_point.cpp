#include "vortex/storage/fail_point.hpp"

#include <cstring>

namespace vortex::storage {
    namespace {
        const char* g_armed     = nullptr;   // nullptr = nothing armed (the normal case)
        unsigned    g_remaining = 0;
        bool        g_fired     = false;
    }

    void FailPoint(const char* name)
    {
        if (g_armed == nullptr || std::strcmp(g_armed, name) != 0)
            return;                          // normal runs: one pointer check
        if (--g_remaining > 0)
            return;

        g_armed = nullptr;                   // fire once
        g_fired = true;
        throw InjectedCrash{name};
    }

    void ArmFailPoint(const char* name, unsigned hit)
    {
        g_armed     = name;
        g_remaining = hit == 0 ? 1 : hit;
        g_fired     = false;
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
