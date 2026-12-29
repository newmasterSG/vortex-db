#pragma once
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <utility>
#include <vortex/core/collection.hpp>
#include <vortex/storage/fair_shared_mutex.hpp>
#include <vortex/storage/wal.hpp>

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
    //
    // Threads: every public method is safe to call from any thread.
    //  - Readers (Search, Count, GetVector, Read, ...) run many at once.
    //  - Writers (AddVector, Upsert, RemoveVector, Checkpoint, MaintainIfDue) run
    //    one at a time. While a writer waits for the disk (logging, writing a
    //    snapshot), readers keep going: they only wait while memory actually changes.
    //  - A change becomes visible to readers only after it is safely logged.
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

            // Safe readers. Each takes the lock and returns a COPY, so nothing the
            // caller keeps can be changed or freed by another thread afterwards.
            std::size_t                 Count() const;
            bool                        Contains(std::uint64_t id) const;
            std::optional<core::Vector> GetVector(std::uint64_t id) const;   // nullopt: unknown or deleted
            core::CollectionSchema      GetSchema() const;
            std::uint32_t               GetDimension() const;

            // Runs f(const core::Collection&) under the read lock and returns its result
            // by value, for anything the readers above don't cover:
            //     auto deleted = d.Read([](const core::Collection& c) { return c.DeletedCount(); });
            // Return values, not references or pointers into the collection: those
            // would outlive the lock. (Returning a reference doesn't even compile,
            // because `auto` makes a copy and a Collection can't be copied.)
            template <typename F>
            auto Read(F&& f) const
            {
                std::shared_lock data(*m_dataMutex);
                EnsureOpen();
                return std::forward<F>(f)(std::as_const(m_collection));
            }

            // Full snapshot + empty the log. Also runs automatically (see DurableOptions).
            void Checkpoint();

            // Closes the log and turns the collection off: every later call throws
            // std::logic_error ("closed"), like a disposed object in C#. Waits for a
            // running call to finish first. Doesn't checkpoint (call Checkpoint() first
            // if you want that); nothing is lost, the log already holds every change.
            // Used by Database when a collection is dropped or the database closes,
            // so a shared_ptr someone still holds can't touch the files any more.
            // Closing twice is fine.
            void Close();
            bool IsClosed() const;

            // Compact and/or checkpoint if the rules in DurableOptions say so.
            // Called by the database's background thread. Does nothing once closed.
            void MaintainIfDue();

            // Called (with this collection's lock held) when a write makes maintenance
            // due. Set: the write only calls it, and someone else (the database's
            // background thread) does the slow work later. Empty (the default, or
            // after SetMaintenanceCallback({})): the write does the work itself.
            // The callback must be fast and must not call back into this collection.
            void SetMaintenanceCallback(std::function<void()> callback);

            // Estimated bytes this collection holds in memory, tombstones included
            // (they use memory until compaction). Compared with maxMemoryBytes.
            std::uint64_t MemoryBytes() const;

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
            std::function<void()>          m_onMaintenanceDue;   // empty = maintain inline
            bool                           m_closed {false};

            // Two locks, always taken in this order: write, then data.
            //
            // m_writeMutex: one writer at a time, for the whole validate → log → apply
            //   (two writers interleaving could both pass "id is new"). Readers never
            //   take it, so a writer can wait for the disk while holding it.
            //   Guards: m_wal, m_lastLsn, m_checkpointLsn, m_onMaintenanceDue.
            //
            // m_dataMutex: readers share it; a writer takes it exclusively only for
            //   the short moment memory changes (apply, compact, close). Fair, so that
            //   nonstop searches can't keep a writer waiting forever.
            //   Guards: m_collection, m_memoryBytes, m_closed.
            //
            // Writers may READ m_collection with only m_writeMutex: nobody else can
            // change it then, and reading alongside readers is safe.
            //
            // Behind unique_ptr so DurableCollection stays movable (Create/Open return
            // it by value). Every public method locks ONCE; the private helpers below
            // expect the locks to be held already, so they never lock again (not recursive).
            std::unique_ptr<std::mutex>        m_writeMutex = std::make_unique<std::mutex>();
            std::unique_ptr<FairSharedMutex>   m_dataMutex  = std::make_unique<FairSharedMutex>();

            // Throws std::logic_error once Close() has run. Caller holds either lock.
            void EnsureOpen() const;

            // After a write is logged and applied: hand maintenance to the callback,
            // or do it right here if there is none.
            void AfterWrite();

            // Compaction: takes the data lock exclusively itself (caller holds write).
            void CompactLocked();

            // Do the rules in DurableOptions call for a compaction / a checkpoint now?
            bool CompactDue() const;
            bool CheckpointDue() const;

            // Checkpoint() without taking a lock (the caller holds the write lock).
            void CheckpointLocked();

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

            // Compact and/or checkpoint if due. Never throws (except InjectedCrash):
            // the change that led here has already succeeded.
            void AutoMaintain();

            DurableCollection(std::filesystem::path dir, core::Collection collection,
                              std::unique_ptr<WalWriter> wal, std::uint64_t lastLsn,
                              std::uint64_t checkpointLsn, DurableOptions options);
    };
}
