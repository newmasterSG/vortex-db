#pragma once

namespace vortex::storage {

    // Failpoints: named spots in the storage code where a test can make the
    // program "crash". The code calls FailPoint("name") at each dangerous moment;
    // normally that does nothing. A test arms one name, and when the code reaches
    // it, FailPoint throws InjectedCrash.
    //
    // A real crash runs no cleanup code, so every catch (...) on the way must let
    // InjectedCrash through untouched:  catch (const InjectedCrash&) { throw; }
    // The test then throws the objects away and reopens from disk, which is
    // exactly what a restarted process sees.
    //
    // Not thread-safe: one armed failpoint for the whole process, for tests only.

    // Deliberately not derived from std::exception, so no catch (std::exception&)
    // can swallow it by accident.
    struct InjectedCrash {
        const char* where;
    };

    // Does nothing unless this name is armed; then counts down, and throws
    // InjectedCrash on the armed hit.
    void FailPoint(const char* name);

    // Crash at the `hit`-th time (1 = the first time) the code reaches `name`.
    void ArmFailPoint(const char* name, unsigned hit = 1);
    void DisarmFailPoints();

    // True once the armed failpoint has thrown.
    bool FailPointFired();
}
