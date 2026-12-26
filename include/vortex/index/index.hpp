#pragma once

#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>
#include "vortex/core/distance.hpp"
#include "vortex/core/filter.hpp"
#include "vortex/core/search_result.hpp"
#include "metric_type.hpp"

// Forward declaration: the index only takes a Collection by reference, so the name is
// enough. collection.hpp includes this header, so including it back would be a cycle.
namespace vortex::core { class Collection; }

namespace vortex::index {
    class Index
    {
    public:
        virtual ~Index() = default;

        virtual void Build(const core::Collection& collection) = 0;

        // The `topK` closest live vectors that match `filter`, best first.
        // Fewer than topK only if fewer vectors match.
        virtual std::vector<core::SearchResult> Search(
            const core::Collection& data,
            const core::Vector& query,
            std::size_t topK,
            const core::Filter& filter
        ) const = 0;

        // Unfiltered search. Derived classes need `using Index::Search;` to keep it
        // visible next to their own override.
        std::vector<core::SearchResult> Search(
            const core::Collection& data,
            const core::Vector& query,
            std::size_t topK
        ) const {
            return Search(data, query, topK, core::Filter::All());
        }

        MetricType GetMetric() const { return m_metric; }
        virtual void Add(const core::Collection& data, std::uint32_t slot) = 0;
        virtual void Save(std::ostream& out) const = 0;
        virtual void Load(std::istream& in, const core::Collection& data) = 0;

    protected:
        explicit Index(MetricType type) : m_metric(type) {}

        // One rule for every index: higher score = closer match.
        // For Euclidean this is the negative SQUARED distance: same order, no sqrt.
        // Pass it through FinalScore before returning it to the user.
        // queryNorm is the query's magnitude, computed once per search by the caller
        // (only used for Cosine). Returns nullopt when the vector cannot be scored
        // (a zero vector under Cosine), so the caller should skip it.
        std::optional<float> Score(
            const core::Vector& query,
            const core::Vector& vector,
            float queryNorm
        ) const {
            // Dimensions are not checked here: PrepareQuery checks the query, and
            // Collection checks every vector it stores.
            const float* a = query.m_values.data();
            const float* b = vector.m_values.data();
            const std::size_t n = query.m_values.size();

            switch (m_metric) {
                case MetricType::Cosine: {
                    const float norm = vector.m_norm;
                    if (norm == 0.0f) return std::nullopt;
                    return core::Distance::DotUnchecked(a, b, n) / (queryNorm * norm);
                }
                case MetricType::DotProduct: return core::Distance::DotUnchecked(a, b, n);
                case MetricType::Euclidean:  return -core::Distance::SquaredEuclideanUnchecked(a, b, n);
            }
            throw std::logic_error("Unknown metric");
        }

        // Turns a Score into the one users see: for Euclidean, the negative distance.
        float FinalScore(float score) const {
            return m_metric == MetricType::Euclidean ? -std::sqrt(-score) : score;
        }

        // Checks the query and returns its norm (Cosine) or 0. Throws on a wrong
        // dimension, or a zero query under Cosine.
        float PrepareQuery(const core::Collection& data, const core::Vector& query) const;

        // Exact search: scores every live, matching vector. Used by BruteForceIndex,
        // and by HnswIndex when a filter matches so few vectors that the graph
        // would have to be walked almost entirely to find them.
        std::vector<core::SearchResult> ExactSearch(
            const core::Collection& data,
            const core::Vector& query,
            float queryNorm,
            std::size_t topK,
            const core::Filter& filter
        ) const;

        const MetricType m_metric;
    };
}
