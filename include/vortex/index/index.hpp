#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>
#include "vortex/core/distance.hpp"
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

        virtual std::vector<core::SearchResult> Search(
            const core::Collection& data,
            const core::Vector& query,
            std::size_t topK
        ) const = 0;
        
        MetricType GetMetric() const { return m_metric; }
        virtual void Add(const core::Collection& data, std::uint32_t slot) = 0;
        virtual void Save(std::ostream& out) const = 0;
        virtual void Load(std::istream& in, const core::Collection& data) = 0;

    protected:
        explicit Index(MetricType type) : m_metric(type) {}

        // One rule for every index: higher score = closer match.
        // queryNorm is the query's magnitude, computed once per search by the caller
        // (only used for Cosine). Returns nullopt when the vector cannot be scored
        // (a zero vector under Cosine), so the caller should skip it.
        std::optional<float> Score(
            const core::Vector& query,
            const core::Vector& vector,
            float queryNorm
        ) const {
            switch (m_metric) {
                case MetricType::Cosine: {
                    const float norm = core::Distance::Magnitude(vector);
                    if (norm == 0.0f) return std::nullopt;
                    return core::Distance::DotProduct(query, vector) / (queryNorm * norm);
                }
                case MetricType::DotProduct: return core::Distance::DotProduct(query, vector);
                case MetricType::Euclidean:  return -core::Distance::Euclidean(query, vector);
            }
            throw std::logic_error("Unknown metric");
        }
        const MetricType m_metric;
    };
}
