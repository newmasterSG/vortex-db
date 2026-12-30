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

        // Threads used by Build (and so by Compact). 0 = one per CPU core.
        // With more than one, the links depend on timing, so two builds of the same data
        // can differ slightly; 1 gives the same graph every time. Not saved to disk.
        std::size_t buildThreads = 0;

        // Search with small rounded copies of the vectors (see Sq8Codes), then compare
        // the best candidates again exactly. The exact vectors stay in memory too, so this
        // costs memory (dimension + 24 bytes per vector) and is only about speed.
        bool sq8 = false;
    };
}
