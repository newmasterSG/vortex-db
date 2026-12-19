#pragma once
#include <filesystem>
#include <vortex/core/collection.hpp>
#include <vortex/storage/wal.hpp>
#include <memory>

namespace vortex::storage {

    // When the collection tidies itself up. 0 turns a rule off.
    struct DurableOptions {
        // Compact once more than this percentage of slots are tombstones,
        // then checkpoint, so the snapshot matches the compacted layout.
        std::uint32_t compactWhenDeletedPercent = 20;

        // Checkpoint after this many logged changes, so the log (and replay
        // time at startup) can't grow without limit.
        std::uint64_t checkpointEveryChanges = 10'000;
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

        private:
            std::filesystem::path          m_dir;            // snapshot.vdb + wal.log inside
            core::Collection               m_collection;
            std::unique_ptr<WalWriter>     m_wal;            // null only after a failed Checkpoint
            std::uint64_t                  m_lastLsn {};     // last LSN applied to m_collection
            std::uint64_t                  m_checkpointLsn {};  // lastLsn of the snapshot on disk
            DurableOptions                 m_options;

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
