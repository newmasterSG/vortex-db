#pragma once

namespace vortex::index {
    // Saved to disk as a uint8: only append new values at the end.
    enum class IndexType {
        Hnsw,
        BruteForce
    };
}
