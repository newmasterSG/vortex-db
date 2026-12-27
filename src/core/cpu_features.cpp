#include "vortex/core/cpu_features.hpp"

#if defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC)
    #include <immintrin.h>
    #include <intrin.h>
#endif

namespace vortex::core {
    bool CpuHasAvx2()
    {
#if defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC)
        // __cpuid asks the CPU a numbered question and fills four registers:
        // info[0] = EAX, info[1] = EBX, info[2] = ECX, info[3] = EDX.
        int info[4] {};

        __cpuid(info, 0);
        if (info[0] < 7)                      // question 7 (AVX2) doesn't exist here
            return false;

        __cpuid(info, 1);
        const bool osxsave = (info[2] & (1 << 27)) != 0;   // may we call _xgetbv?
        const bool avx     = (info[2] & (1 << 28)) != 0;
        if (!osxsave || !avx)
            return false;

        // The OS must save the wide registers when it switches threads:
        // bit 1 = SSE registers, bit 2 = AVX registers. Both are needed.
        if ((_xgetbv(0) & 0x6) != 0x6)
            return false;

        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;     // AVX2
#elif defined(__GNUC__) && defined(__x86_64__)
        __builtin_cpu_init();                 // needed if called before main()
        return __builtin_cpu_supports("avx2") != 0;   // checks the OS too
#else
        return false;
#endif
    }
}
