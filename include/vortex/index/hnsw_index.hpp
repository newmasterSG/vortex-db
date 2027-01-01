#pragma once 
#include "vortex/index/index.hpp"
#include "vortex/index/hnsw_node.hpp"
#include "vortex/index/hnsw_config.hpp"
#include "vortex/index/beam_candidate.hpp"
#include "vortex/index/sq8_codes.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <mutex>
#include <optional>
#include <vector>
#include <random>
namespace vortex::index {
    class HnswIndex : public Index {
        private:
            std::uint64_t m_builtAtCompaction = 0;   // collection's compaction count at Build
            std::vector<HnswNode> m_nodes {};        // each node stores a collection slot
            std::optional<std::uint32_t> m_entryPoint;
            std::uint32_t m_maxLevel = 0;
            std::mt19937 m_rng{42};          // fixed seed = the same levels in every build
            HnswConfig   m_config;
            double       m_levelMult;        // 1 / ln(M), set in the constructor
            Sq8Codes     m_codes;            // one per node, by node position; empty unless m_config.sq8

            // One lock per node, guarding its neighbor lists while several threads build.
            // Passed as nullptr when only one thread changes the graph, and by queries.
            // A thread holds at most one of these at a time, so they can't deadlock.
            using NodeLocks = std::vector<std::mutex>;

            std::uint32_t RandomLevel();
            // Inserting a vector takes two steps: AddNode creates its node (with a random
            // level, no links), then Connect links that node into the graph.
            std::uint32_t AddNode(std::uint32_t slot);
            void Connect(const core::Collection& data, std::uint32_t nodeIdx, NodeLocks* locks = nullptr);
            // Connects every node except `first`, which must be connected already.
            void ConnectAll(const core::Collection& data, std::uint32_t first);
            // The neighbors of a node. With locks, they are copied into `buffer` and the copy
            // is returned, so another thread can change the original in the meantime.
            const std::vector<std::uint32_t>& ReadNeighbors(std::uint32_t nodeIdx, std::uint32_t level,
                                      std::vector<std::uint32_t>& buffer, NodeLocks* locks) const;
            float ScoreNode(const core::Collection& data, const core::Vector& query, std::uint32_t nodeIdx, float queryNorm) const;
            const core::Vector& VectorOf(const core::Collection& data, std::uint32_t nodeIdx) const;
            // Stores the SQ8 copies of all nodes. Does nothing unless m_config.sq8 is on.
            void EncodeAll(const core::Collection& data);

            // The searches below take `score`, a function (node position) -> float, higher =
            // closer: exact (ScoreNode) or approximate (SQ8).
            template <typename ScoreFn>
            std::uint32_t GreedySearch(const ScoreFn& score,
                                      std::uint32_t start, std::uint32_t level, NodeLocks* locks = nullptr) const;
            // Beam search on one layer (HNSW paper, Algorithm 2). Returns up to `ef` nodes, best first.
            // resultFilter != nullptr (queries): every node may be walked through, but only
            //   live, scorable nodes that match the filter take a place in the result, so `ef`
            //   eligible results are found even when the nearest nodes are deleted or don't
            //   match (same approach as hnswlib). They still serve as bridges.
            // resultFilter == nullptr (Connect): any node may be returned; deleted nodes are
            //   still valid neighbors and keep the graph connected.
            template <typename ScoreFn>
            std::vector<Candidate> BeamSearch(const core::Collection& data, const ScoreFn& score,
                                  std::uint32_t start, std::uint32_t level,
                                  std::size_t ef, const core::Filter* resultFilter, NodeLocks* locks = nullptr) const;

            // A whole query: from the entry point down to layer 0, then a beam search there.
            template <typename ScoreFn>
            std::vector<Candidate> SearchGraph(const core::Collection& data, const ScoreFn& score,
                                  std::size_t ef, const core::Filter& filter) const;

            // A filter matching at most this many vectors is answered by exact search:
            // walking the graph to find so few would visit most of it anyway.
            std::size_t ExactSearchLimit(std::size_t ef) const { return ef * 20; }
            // Picks up to `maxCount` neighbors for a node (HNSW paper, Algorithm 4).
            // `candidates`: scored against that node, best first, without the node itself.
            // Prefers neighbors in different directions over several from the same cluster.
            std::vector<std::uint32_t> SelectNeighbors(const core::Collection& data,
                                  const std::vector<Candidate>& candidates, std::size_t maxCount) const;
            // Cuts the neighbor list of `nodeIdx` on `layer` down to `maxLinks`, using SelectNeighbors.
            // During a parallel build, the caller must hold that node's lock.
            void Prune(const core::Collection& data, std::uint32_t nodeIdx, std::uint32_t layer, std::size_t maxLinks);
        public:
            explicit HnswIndex(MetricType type, HnswConfig config = {})
                : Index(type), m_config(config)
            {
                if (m_config.M < 2)
                    throw std::invalid_argument("HnswConfig::M must be >= 2");
                if (m_config.efConstruction < m_config.M)
                    m_config.efConstruction = m_config.M;
                if (m_config.efSearch == 0)
                    m_config.efSearch = 1;

                m_levelMult = 1.0 / std::log(static_cast<double>(m_config.M));
            }

            const HnswConfig& GetConfig() const { return m_config; }

            // Safe to change after Build: only affects queries.
            void SetEfSearch(std::size_t ef) { m_config.efSearch = ef == 0 ? 1 : ef; }

            void Build(const core::Collection& collection) override;
            using Index::Search;   // keep the unfiltered Search(data, query, topK) visible
            std::vector<core::SearchResult> Search(
                const core::Collection& data,
                const core::Vector& query,
                std::size_t topK,
                const core::Filter& filter
            ) const override;
            void Save(std::ostream& out) const override;
            void Load(std::istream& in, const core::Collection& data) override;
            void Add(const core::Collection& data, std::uint32_t slot) override;
    };
}