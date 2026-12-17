#pragma once
#include <cstdint>
#include <vector>

namespace vortex::index {
    class HnswNode {
    public:
        // level = the top layer this node lives on (it exists on layers 0..level).
        HnswNode(std::uint32_t id, std::uint32_t level)
            : m_vectorId(id), m_neighbors(level + 1) {}

        std::uint32_t GetVectorId() const { return m_vectorId; }
        std::uint32_t GetLevel() const { return static_cast<std::uint32_t>(m_neighbors.size() - 1); }

        bool HasLayer(std::uint32_t level) const;
        const std::vector<std::uint32_t>& GetNeighbors(std::uint32_t level) const;

        void AddNeighbor(std::uint32_t level, std::uint32_t neighborId);
        bool RemoveNeighbor(std::uint32_t level, std::uint32_t neighborId);

        // Replaces the whole neighbor list of one layer (used when pruning).
        void SetNeighbors(std::uint32_t level, std::vector<std::uint32_t> neighbors);

    private:
        std::uint32_t m_vectorId;
        std::vector<std::vector<std::uint32_t>> m_neighbors; // m_neighbors[level]
    };
}
