#include "vortex/index/index.hpp"
#include "vortex/core/collection.hpp"

#include <algorithm>
#include <queue>

namespace vortex::index {

    float Index::PrepareQuery(const core::Collection& data, const core::Vector& query) const
    {
        if (query.m_dimension != data.GetDimension())
            throw std::invalid_argument("Vector dimension mismatch");

        // Only cosine needs the query's length, and only cosine breaks on a zero query.
        float queryNorm = 0.0f;
        if (m_metric == MetricType::Cosine) {
            queryNorm = core::Distance::Magnitude(query);    // once per search
            if (queryNorm == 0.0f)
                throw std::invalid_argument("Query cannot be a zero vector");
        }
        return queryNorm;
    }

    std::vector<core::SearchResult> Index::ExactSearch(
        const core::Collection& data,
        const core::Vector& query,
        float queryNorm,
        std::size_t topK,
        const core::Filter& filter
    ) const
    {
        if (topK == 0)
            return {};

        // Worst result on top, so it can be dropped when a better one comes.
        std::priority_queue<core::SearchResult, std::vector<core::SearchResult>, core::CompareScore> pq;

        const bool filtering = !filter.IsAll();
        const auto& vectors = data.GetVectors();
        for (std::size_t slot = 0; slot < vectors.size(); ++slot) {
            if (data.IsDeleted(slot))
                continue;                                    // tombstone

            const core::Vector& vector = vectors[slot];
            if (filtering && !filter.Matches(vector.m_metadata))
                continue;

            const std::optional<float> score = Score(query, vector, queryNorm);
            if (!score)
                continue;                                    // e.g. zero vector under cosine

            pq.push({vector.m_Id, *score});
            if (pq.size() > topK) pq.pop();
        }

        std::vector<core::SearchResult> result;
        result.reserve(pq.size());
        while (!pq.empty()) {
            result.push_back(pq.top());
            pq.pop();
        }
        std::reverse(result.begin(), result.end());          // best first
        return result;
    }
}
