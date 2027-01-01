#pragma once

namespace vortex::core {
    // True if this computer can run AVX2 code (8 floats per instruction).
    // Both the CPU and the operating system must support it. Always false on
    // non-x64 CPUs such as ARM. Slow to ask: call it once and keep the answer.
    bool CpuHasAvx2();
}
