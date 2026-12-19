#include "vortex/core/collection.hpp"
#include <limits>
#include <stdexcept>
#include <utility>
#include "vortex/index/index.hpp"  
#include <vortex/index/brute_force_index.hpp>
#include "vortex/index/hnsw_index.hpp"

namespace vortex::core {
    Collection::Collection(CollectionSchema schema)
        : m_schema(std::move(schema))
    {
        if (m_schema.dimension == 0 || m_schema.dimension > kMaxDimension)
            throw std::invalid_argument("Dimension must be between 1 and 65536");

        m_index = MakeIndex(m_schema);
        m_index->Build(*this);
    }

    void Collection::ValidateDimension(const Vector& vector) const {
        if (vector.m_dimension != m_schema.dimension)
            throw std::invalid_argument("Vector dimension mismatch");
    }

    void Collection::Append(Vector vector) {
        if (m_vectors.size() >= std::numeric_limits<std::uint32_t>::max())
            throw std::length_error("Collection is full");

        const auto slot = static_cast<std::uint32_t>(m_vectors.size());
        m_idToSlot[vector.m_Id] = slot;
        m_vectors.push_back(std::move(vector));
        m_deleted.push_back(false);   // keep m_deleted the same length as m_vectors
    }

    std::uint32_t Collection::LastSlot() const {
        return static_cast<std::uint32_t>(m_vectors.size() - 1);
    }

    void Collection::MarkDeleted(std::uint32_t slot) {
        // The vector's data stays in place: an index may still walk through this
        // slot to reach its neighbors. It is only skipped in results.
        m_deleted[slot] = true;
        ++m_deletedCount;
    }

    void Collection::AddVector(Vector vector) {
        ValidateDimension(vector);

        if (m_idToSlot.contains(vector.m_Id))
            throw std::invalid_argument("Vector ID already exists");

        Append(std::move(vector));
        m_index->Add(*this, LastSlot());   // `vector` was moved from: don't read it
    }

    void Collection::Upsert(Vector vector) {
        ValidateDimension(vector);   // before touching anything, so a bad vector loses nothing

        if (auto it = m_idToSlot.find(vector.m_Id); it != m_idToSlot.end())
            MarkDeleted(it->second);

        Append(std::move(vector));    // overwrites the map entry with the new slot
        m_index->Add(*this, LastSlot());   // `vector` was moved from: don't read it
    }

    bool Collection::RemoveVector(std::uint64_t id) {
        auto it = m_idToSlot.find(id);
        if (it == m_idToSlot.end())
            return false;

        MarkDeleted(it->second);      // tombstone
        m_idToSlot.erase(it);         // the id is free to be added again
        return true;
    }

    const Vector* Collection::GetVector(std::uint64_t id) const {
        auto it = m_idToSlot.find(id);
        return it == m_idToSlot.end() ? nullptr : &m_vectors[it->second];
    }

    bool Collection::Contains(std::uint64_t id) const {
        return m_idToSlot.contains(id);
    }

    void Collection::Compact() {
        if (m_deletedCount == 0)
            return;

        std::vector<Vector> live;
        live.reserve(Count());
        for (std::size_t slot = 0; slot < m_vectors.size(); ++slot)
            if (!m_deleted[slot])
                live.push_back(std::move(m_vectors[slot]));

        m_vectors = std::move(live);
        m_deleted.assign(m_vectors.size(), false);
        m_deletedCount = 0;
        ++m_compactionCount;

        m_idToSlot.clear();
        m_idToSlot.reserve(m_vectors.size());
        for (std::size_t slot = 0; slot < m_vectors.size(); ++slot)
            m_idToSlot[m_vectors[slot].m_Id] = static_cast<std::uint32_t>(slot);

        m_index->Build(*this);
    }

    std::unique_ptr<vortex::index::Index> Collection::MakeIndex(const vortex::core::CollectionSchema& schema) {
        using namespace vortex::index;
        switch (schema.indexType)
        {
            case IndexType::Hnsw : return std::make_unique<HnswIndex>(schema.metric, schema.hnsw);
            case IndexType::BruteForce: return std::make_unique<BruteForceIndex>(schema.metric);
        }
        throw std::invalid_argument("Unknown index type");
    }

    std::vector<SearchResult> Collection::Search(const Vector& query, std::size_t topK,
                                                 const Filter& filter) const {
        return m_index->Search(*this, query, topK, filter);
    }

    void Collection::RestoreSlot(Vector v, bool deleted) {
       ValidateDimension(v);
        if (m_vectors.size() >= std::numeric_limits<std::uint32_t>::max())
            throw std::length_error("Collection is full");

        const auto slot = static_cast<std::uint32_t>(m_vectors.size());
        if (!deleted)
            m_idToSlot[v.m_Id] = slot;     // only live ids go into the map
        m_vectors.push_back(std::move(v));
        m_deleted.push_back(deleted);
        if (deleted)
            ++m_deletedCount;
    }

    index::Index& Collection::GetIndex()
    {
        return *m_index;
    }

    const index::Index& Collection::GetIndex() const {
        return *m_index;
    }
}
