#include "vortex/index/brute_force_index.hpp"
#include "vortex/core/collection.hpp"
#include <algorithm>
#include <stdexcept>
#include <queue>
#include "vortex/core/distance.hpp"
#include "vortex/core/collection.hpp"

namespace vortex::index {
    using core::Collection;
    using core::SearchResult;
    using core::CompareScore;
    using core::Vector;
    namespace Distance = core::Distance;

    void BruteForceIndex::Build(const Collection&) {
        // Nothing to precompute: every search scans the collection.
    }

    std::vector<SearchResult> BruteForceIndex::Search(
        const Collection& data,
        const Vector& query,
        std::size_t topK
    ) const
    {
        if (topK == 0) return std::vector<SearchResult>{};

        if (query.m_dimension != data.GetDimension()) 
            throw std::invalid_argument("Vector dimension mismatch");

        // Only cosine needs the query's length, and only cosine breaks on a zero query.
        float queryNorm = 0.0f;
        if (m_metric == MetricType::Cosine)
        {
            queryNorm = Distance::Magnitude(query);          // once per search
            if (queryNorm == 0.0f)
                throw std::invalid_argument("Query cannot be a zero vector");
        }

        std::priority_queue<SearchResult, std::vector<SearchResult>, CompareScore> pq;

        const auto& vectors = data.GetVectors();
        for (std::size_t slot = 0; slot < vectors.size(); ++slot)
        {
            if (data.IsDeleted(slot))
                continue;                                    // tombstone

            const Vector& vector = vectors[slot];
            const std::optional<float> score = Score(query, vector, queryNorm);
            if (!score)
                continue;                                    // e.g. zero vector under cosine

            pq.push({vector.m_Id, *score});
            if (pq.size() > topK) pq.pop();
        }

        std::vector<SearchResult> result;
        while (!pq.empty())
        {
            result.push_back(pq.top());
            pq.pop();
        }

        std::reverse(result.begin(), result.end());
        return result;
    }
}