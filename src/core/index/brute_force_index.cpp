#include "vortex/index/brute_force_index.hpp"
#include "vortex/core/collection.hpp"

namespace vortex::index {
    using core::Collection;
    using core::SearchResult;
    using core::Vector;

    void BruteForceIndex::Build(const Collection&) {
        // Nothing to precompute: every search scans the collection.
    }

    std::vector<SearchResult> BruteForceIndex::Search(
        const Collection& data,
        const Vector& query,
        std::size_t topK,
        const core::Filter& filter
    ) const
    {
        if (topK == 0) return std::vector<SearchResult>{};
        const float queryNorm = PrepareQuery(data, query);
        return ExactSearch(data, query, queryNorm, topK, filter);
    }
}
