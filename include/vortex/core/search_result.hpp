#pragma once
#include <cstdint>

namespace vortex::core {
    struct SearchResult
    {
        std::uint64_t id;
        float score;
    };

    struct CompareScore
    {
        bool operator()(const SearchResult& a, const SearchResult& b) const
        {
            return a.score > b.score;
        }
    };
}
