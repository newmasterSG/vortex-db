#pragma once

#include "vortex/index/index.hpp"

namespace vortex::index {
    // Stateless: reads the collection passed to each call.
    class BruteForceIndex : public Index
    {
        public:
            explicit BruteForceIndex(MetricType type) : Index(type) {}

            void Build(const core::Collection& collection) override;
            void Add(const core::Collection&, std::uint32_t) override {}   // nothing to update
            void Save(std::ostream& out) const override {}
            void Load(std::istream& in, const core::Collection& data) override {}
            using Index::Search;   // keep the unfiltered Search(data, query, topK) visible
            std::vector<core::SearchResult> Search(
                const core::Collection& data,
                const core::Vector& query,
                std::size_t topK,
                const core::Filter& filter
            ) const override;
    };
}
