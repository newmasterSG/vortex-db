#pragma once
#include <cstdint>

namespace vortex::index {
    struct Candidate {
        float score;           // how close to the query (higher = closer)
        std::uint32_t nodeIdx; // position in m_nodes
    };
}