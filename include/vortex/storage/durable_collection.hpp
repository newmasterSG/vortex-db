#pragma once
#include <filesystem>
#include <vortex/core/collection.hpp>
#include <vortex/storage/wal.hpp>
#include <memory>

namespace vortex::storage {

    // How often changes are forced from the OS cache to the disk.
    enum class SyncMode {
        Always,   // sync after every change: survives power loss (the default)
        Never,    // only write: survives a crashed process, but NOT power loss.
                  // Much faster: for bulk loading and tests.
    };

    // How a collection writes and tidies itself up. 0 turns a rule off.
    struct DurableOptions {
        // Durability of every logged change (see SyncMode). Snapshots are always synced.
        SyncMode sync = SyncMode::Always;

        // Compact once more than this percentage of slots are tombstones,
        // then checkpoint, so the snapshot matches the compacted layout.
        std::uint32_t compactWhenDeletedPercent = 20;

        // Checkpoint after this many logged changes, so the log (and replay
        // time at startup) can't grow without limit.
        std::uint64_t checkpointEveryChanges = 10'000;

        // Refuse new vectors once the collection would use more memory than this
        // (an estimate: vectors, metadata, id map and HNSW links). 0 = no limit.
        // Removing is always allowed, and tombstones are compacted away first
        // before a write is refused.
        std::uint64_t maxMemoryBytes = 0;
    };

    // A Collection that survives crashes: every change is written to a log
    // (wal.log) before it's applied, and a full snapshot (snapshot.vdb) is
    // written from time to time. Both files live in one folder.
    class DurableCollection {
        public:
            static DurableCollection Create(const std::filesystem::path& dir, core::CollectionSchema schema,
                                            DurableOptions options = {});
            static DurableCollection Open(const std::filesystem::path& dir, DurableOptions options = {});

            void AddVector(core::Vector v);
            void Upsert(core::Vector v);
            void RemoveVector(std::uint64_t id);
            std::vector<core::SearchResult> Search(const core::Vector& q, std::size_t topK,
                                                   const core::Filter& filter = core::Filter::All()) const;
            const core::Collection& Get() const { return m_collection; }

            // Full snapshot + empty the log. Also runs automatically (see DurableOptions).
            void Checkpoint();

            // Estimated bytes this collection holds in memory, tombstones included
            // (they use memory until compaction). Compared with maxMemoryBytes.
            std::uint64_t MemoryBytes() const { return m_memoryBytes; }

            // The estimate for one slot holding `v` in a collection with `schema`.
            static std::uint64_t EstimateSlotBytes(const core::Vector& v, const core::CollectionSchema& schema);

        private:
            std::filesystem::path          m_dir;            // snapshot.vdb + wal.log inside
            core::Collection               m_collection;
            std::unique_ptr<WalWriter>     m_wal;            // null only after a failed Checkpoint
            std::uint64_t                  m_lastLsn {};     // last LSN applied to m_collection
            std::uint64_t                  m_checkpointLsn {};  // lastLsn of the snapshot on disk
            DurableOptions                 m_options;
            std::uint64_t                  m_memoryBytes {};

            // Recomputes m_memoryBytes from every slot (after loading or compacting).
            void RecountMemory();

            // Throws std::length_error if adding v would pass maxMemoryBytes, even
            // after compacting away tombstones. Called before logging, like validation.
            void CheckMemory(const core::Vector& v);

            // Throws if v can't be added: checked before logging, so the log never
            // holds a change that would fail on replay.
            void ValidateNewVector(const core::Vector& v) const;

            // Throws if the log is closed (a checkpoint failed halfway).
            WalWriter& Wal();

            // After a change is logged and applied: compact and/or checkpoint if due.
            void AutoMaintain();

            DurableCollection(std::filesystem::path dir, core::Collection collection,
                              std::unique_ptr<WalWriter> wal, std::uint64_t lastLsn,
                              std::uint64_t checkpointLsn, DurableOptions options);
    };
}
