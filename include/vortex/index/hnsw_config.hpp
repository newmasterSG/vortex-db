#pragma once
#include <cstddef>

namespace vortex::index {
    struct HnswConfig {
        // Maximum number of neighbors per node on each layer (layer 0 uses 2 * M).
        // Higher = better recall, more memory, slower build. Must be >= 2.
        std::size_t M = 16;

        // Candidate list size while inserting nodes into the graph.
        // Higher = better graph quality, slower build. Should be >= M.
        std::size_t efConstruction = 200;

        // Candidate list size while searching.
        // Higher = better recall, slower queries. Effectively max(efSearch, topK).
        std::size_t efSearch = 50;
    };
}
