#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>

#include "vector.hpp"
#include "search_result.hpp"
#include "vortex/index/metric_type.hpp"
#include "vortex/index/index_type.hpp"
#include "vortex/index/hnsw_config.hpp"
#include "vortex/index/index.hpp"

// Forward declaration for the friend below. Including collection_storage.hpp
// instead would be a cycle: it includes this header.
namespace vortex::storage { class CollectionStorage; }

namespace vortex::core {
    // Facts that apply to every vector in a collection. Saved together with the data,
    // so a loaded collection knows how it is meant to be searched.
    struct CollectionSchema {
        std::string        name {};
        std::uint32_t      dimension {};
        index::MetricType  metric    = index::MetricType::Cosine;
        index::IndexType   indexType = index::IndexType::Hnsw;
        index::HnswConfig  hnsw {};
    };

    // Vectors live in "slots" (positions in one array). A slot never moves while the
    // collection is in use, so indexes can refer to vectors by slot number.
    // Removing a vector only marks its slot as deleted (a tombstone); the data stays
    // until Compact() is called.
    class Collection
    {
        friend class storage::CollectionStorage;
        public:
            static constexpr std::uint32_t kMaxDimension = 1u << 16;   // 65536

            explicit Collection(CollectionSchema schema);

            // Throws std::invalid_argument on a dimension mismatch or a duplicate id.
            void AddVector(Vector vector);

            // Adds the vector, or replaces the existing one with the same id.
            // A replaced vector gets a new slot; its old slot becomes a tombstone.
            void Upsert(Vector vector);

            // Marks the vector as deleted. Returns false if the id was not present.
            bool RemoveVector(std::uint64_t id);

            // nullptr if the id is unknown or deleted. The pointer is invalidated
            // by the next AddVector / Upsert / Compact.
            // Read-only on purpose: editing m_Id or m_values in place would break the
            // id -> slot map and the dimension rule. To change a vector, use Upsert.
            const Vector* GetVector(std::uint64_t id) const;
            bool          Contains(std::uint64_t id) const;

            // Physically drops deleted slots and renumbers the rest.
            // Slot numbers change, so every index built on this collection must be rebuilt.
            void Compact();

            // Goes up by one every time Compact() renumbers slots. An index that stores
            // slot numbers remembers this value at Build time to detect a stale build.
            std::uint64_t GetCompactionCount() const { return m_compactionCount; }

            const CollectionSchema& GetSchema() const { return m_schema; }
            std::uint32_t GetDimension() const { return m_schema.dimension; }

            // Live (not deleted) vectors.
            std::size_t Count() const { return m_vectors.size() - m_deletedCount; }

            // All slots, including deleted ones.
            std::size_t SlotCount() const { return m_vectors.size(); }
            std::size_t DeletedCount() const { return m_deletedCount; }
            bool IsDeleted(std::size_t slot) const { return m_deleted[slot]; }

            // Every slot, including deleted ones: check IsDeleted(slot) when iterating.
            const std::vector<Vector>& GetVectors() const { return m_vectors; }

            // No destructor, move or copy declared (Rule of Zero): the generated ones are
            // correct. Moving is cheap and needs no rebuild; copying is blocked by unique_ptr.
            // The topK closest vectors whose metadata matches `filter` (default: all).
            std::vector<SearchResult> Search(const Vector& query, std::size_t topK,
                                             const Filter& filter = Filter::All()) const;

        private:
            void ValidateDimension(const Vector& vector) const;
            void Append(Vector vector);
            void MarkDeleted(std::uint32_t slot);
            void RestoreSlot(Vector v, bool deleted);
            index::Index& GetIndex();
            const index::Index& GetIndex() const;
            std::uint32_t LastSlot() const;   // slot of the most recently appended vector
            std::unique_ptr<vortex::index::Index> MakeIndex(const CollectionSchema& schema);
            CollectionSchema    m_schema;
            std::vector<Vector> m_vectors {};                               // slot -> vector
            std::vector<bool>   m_deleted {};                               // slot -> tombstone?
            std::unordered_map<std::uint64_t, std::uint32_t> m_idToSlot {}; // live ids only
            std::size_t         m_deletedCount = 0;
            std::uint64_t       m_compactionCount = 0;
            std::unique_ptr<index::Index>  m_index;
    };
}
