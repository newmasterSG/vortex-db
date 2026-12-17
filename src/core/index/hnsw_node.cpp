#include "vortex/index/hnsw_node.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace vortex::index {

    bool HnswNode::HasLayer(std::uint32_t level) const {
        return level < m_neighbors.size();
    }

    const std::vector<std::uint32_t>& HnswNode::GetNeighbors(std::uint32_t level) const {
        if (!HasLayer(level))
            throw std::out_of_range("Layer does not exist");

        return m_neighbors[level];
    }

    void HnswNode::AddNeighbor(std::uint32_t level, std::uint32_t neighborId) {
        if (!HasLayer(level))
            throw std::out_of_range("Layer does not exist");

        m_neighbors[level].push_back(neighborId);
    }

    bool HnswNode::RemoveNeighbor(std::uint32_t level, std::uint32_t neighborId) {
        if (!HasLayer(level))
            throw std::out_of_range("Layer does not exist");

        auto& list = m_neighbors[level];
        auto it = std::find(list.begin(), list.end(), neighborId);
        if (it == list.end())
            return false; // not a neighbor on this layer

        list.erase(it);
        return true;
    }

    void HnswNode::SetNeighbors(std::uint32_t level, std::vector<std::uint32_t> neighbors) {
        if (!HasLayer(level))
            throw std::out_of_range("Layer does not exist");

        m_neighbors[level] = std::move(neighbors);
    }
}
