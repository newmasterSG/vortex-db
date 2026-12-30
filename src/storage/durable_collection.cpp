#include <vortex/storage/durable_collection.hpp>
#include <vortex/storage/collection_storage.hpp>
#include <vortex/storage/file_sync.hpp>
#include <vortex/storage/fail_point.hpp>
#include <vortex/index/sq8_codes.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <variant>

namespace vortex::storage {
    namespace {
        // Applies one replayed record. No validation and no logging here:
        // the record is already in the log, and it was validated before it was written.
        void ApplyRecord(core::Collection& c, WalRecord& r)
        {
            switch (r.type) {
                case WalRecordType::Add:    c.AddVector(std::move(*r.vector)); break;
                case WalRecordType::Upsert: c.Upsert(std::move(*r.vector));    break;
                case WalRecordType::Remove: c.RemoveVector(r.id);              break;
            }
        }
    }

    DurableCollection::DurableCollection(std::filesystem::path dir, core::Collection collection,
                                         std::unique_ptr<WalWriter> wal, std::uint64_t lastLsn,
                                         std::uint64_t checkpointLsn, DurableOptions options)
        : m_dir(std::move(dir))
        , m_collection(std::move(collection))
        , m_wal(std::move(wal))
        , m_lastLsn(lastLsn)
        , m_checkpointLsn(checkpointLsn)
        , m_options(options)
    {
        RecountMemory();
    }

    std::uint64_t DurableCollection::EstimateSlotBytes(const core::Vector& v,
                                                       const core::CollectionSchema& schema)
    {
        // Rough on purpose: it only has to be the right size, not exact to the byte.
        constexpr std::uint64_t kMapEntry      = 48;   // one hash-map node (pointers, hash, padding)
        constexpr std::uint64_t kSlotOverhead  = 8;    // tombstone flag + id -> slot entry share
        constexpr std::uint64_t kHnswNodeFixed = 64;   // HnswNode with its layer vector

        std::uint64_t bytes = sizeof(core::Vector) + kSlotOverhead + kMapEntry
                            + v.m_values.size() * sizeof(float);

        for (const auto& [key, value] : v.m_metadata) {
            bytes += kMapEntry + sizeof(std::string) + key.size() + sizeof(core::Value);
            if (const auto* s = std::get_if<std::string>(&value))
                bytes += s->size();
        }

        // Most nodes live only on layer 0, which holds up to 2 * M links of 4 bytes.
        if (schema.indexType == index::IndexType::Hnsw)
            bytes += kHnswNodeFixed + 2 * schema.hnsw.M * sizeof(std::uint32_t);
        if (schema.indexType == index::IndexType::Hnsw && schema.hnsw.sq8)
            bytes += index::Sq8Codes::BytesPerVector(schema.dimension);

        return bytes;
    }

    void DurableCollection::RecountMemory()
    {
        const auto& schema = m_collection.GetSchema();
        std::uint64_t total = 0;
        for (const core::Vector& v : m_collection.GetVectors())
            total += EstimateSlotBytes(v, schema);
        m_memoryBytes = total;
    }

    void DurableCollection::CheckMemory(const core::Vector& v)
    {
        const std::uint64_t limit = m_options.maxMemoryBytes;
        if (limit == 0)
            return;

        const std::uint64_t need = EstimateSlotBytes(v, m_collection.GetSchema());
        if (m_memoryBytes + need <= limit)
            return;

        // Tombstones still use memory: drop them before saying no. Not logged,
        // like any compaction: the same ids and values remain.
        if (m_collection.DeletedCount() > 0) {
            CompactLocked();
            if (m_memoryBytes + need <= limit)
                return;
        }

        throw std::length_error("Collection memory limit reached: " + std::to_string(m_memoryBytes) +
                                " + " + std::to_string(need) + " bytes > " + std::to_string(limit));
    }

    DurableCollection DurableCollection::Create(const std::filesystem::path& dir,
                                                core::CollectionSchema schema,
                                                DurableOptions options)
    {
        const auto snapshotPath = dir / "snapshot.vdb";
        if (std::filesystem::exists(snapshotPath))
            throw std::runtime_error("DurableCollection: collection already exists");

        std::filesystem::create_directories(dir);
        core::Collection collection(std::move(schema));
        CollectionStorage::Save(collection, snapshotPath.string(), 0);

        auto wal = std::make_unique<WalWriter>((dir / "wal.log").string(), 1,
                                               options.sync == SyncMode::Always);
        return DurableCollection(dir, std::move(collection), std::move(wal), 0, 0, options);
    }

    DurableCollection DurableCollection::Open(const std::filesystem::path& dir, DurableOptions options)
    {
        const auto snapshotPath = dir / "snapshot.vdb";
        const auto walPath      = dir / "wal.log";
        // The snapshot: the state at some moment, plus the LSN it contains up to.
        Snapshot snapshot = CollectionStorage::LoadSnapshot(snapshotPath.string());
        const std::uint64_t checkpointLsn = snapshot.lastLsn;
        std::uint64_t lastLsn = snapshot.lastLsn;

        // Replay. The block ends the reader's lifetime, so wal.log is closed
        // before resize_file below changes it.
        std::uint64_t validEnd = 0;
        {
            WalReader reader(walPath.string(), snapshot.collection.GetDimension());
            while (auto record = reader.Next())
            {
                if (record->lsn <= lastLsn)
                    continue;  // already contained in the snapshot
                ApplyRecord(snapshot.collection, *record);
                lastLsn = record->lsn;
            }
            validEnd = reader.ValidEnd();
        }   // reader destroyed here: the file is closed

        // Cut off a torn tail, so new records go right after the last good one.
        if (std::filesystem::exists(walPath))
            std::filesystem::resize_file(walPath, validEnd);

        // Open the log for new changes, continuing the LSN sequence.
        auto wal = std::make_unique<WalWriter>(walPath.string(), lastLsn + 1,
                                               options.sync == SyncMode::Always);

        return DurableCollection(dir, std::move(snapshot.collection), std::move(wal),
                                 lastLsn, checkpointLsn, options);
    }

    WalWriter& DurableCollection::Wal()
    {
        if (!m_wal)
            throw std::runtime_error("DurableCollection: log is closed after a failed checkpoint; reopen the collection");
        return *m_wal;
    }

    void DurableCollection::EnsureOpen() const
    {
        if (m_closed)
            throw std::logic_error("DurableCollection: closed (it was dropped, or its database was closed)");
    }

    // ── Writers ─────────────────────────────────────────────────────────────
    //
    // Every write has the same shape:
    //   1. write lock         (one writer at a time; readers still running)
    //   2. validate           (reads memory: safe, nobody else changes it)
    //   3. log + sync         (slow, the disk: readers still running)
    //   4. data lock          (readers wait, but only for this short step)
    //      apply to memory
    //   5. maintenance        (only if due)

    void DurableCollection::AddVector(core::Vector v)
    {
        std::lock_guard write(*m_writeMutex);
        EnsureOpen();
        ValidateNewVector(v);
        if (m_collection.Contains(v.m_Id))
            throw std::invalid_argument("Vector ID already exists");
        CheckMemory(v);

        // Log: after this returns, the change survives a crash.
        const std::uint64_t lsn = Wal().Append(WalRecordType::Add, v.m_Id, &v);

        // Apply to memory. The estimate first: after std::move, v is empty.
        const std::uint64_t bytes = EstimateSlotBytes(v, m_collection.GetSchema());
        {
            std::unique_lock data(*m_dataMutex);
            m_collection.AddVector(std::move(v));
            m_memoryBytes += bytes;
            m_lastLsn = lsn;
        }

        AfterWrite();
    }

    void DurableCollection::Upsert(core::Vector v)
    {
        std::lock_guard write(*m_writeMutex);
        EnsureOpen();
        ValidateNewVector(v);
        CheckMemory(v);

        const std::uint64_t lsn   = Wal().Append(WalRecordType::Upsert, v.m_Id, &v);
        const std::uint64_t bytes = EstimateSlotBytes(v, m_collection.GetSchema());
        {
            std::unique_lock data(*m_dataMutex);
            m_collection.Upsert(std::move(v));   // replacing leaves a tombstone, like a remove
            m_memoryBytes += bytes;              // always a new slot; the old one stays until compaction
            m_lastLsn = lsn;
        }

        AfterWrite();
    }

    void DurableCollection::RemoveVector(std::uint64_t id)
    {
        std::lock_guard write(*m_writeMutex);
        EnsureOpen();

        // Nothing to remove: nothing to log.
        if (!m_collection.Contains(id))
            return;

        const std::uint64_t lsn = Wal().Append(WalRecordType::Remove, id, nullptr);
        {
            std::unique_lock data(*m_dataMutex);
            m_collection.RemoveVector(id);
            m_lastLsn = lsn;
        }

        AfterWrite();
    }

    void DurableCollection::AfterWrite()
    {
        if (!CompactDue() && !CheckpointDue())
            return;                          // the usual case: nothing to do

        if (m_onMaintenanceDue)
            m_onMaintenanceDue();            // fast: just wakes the background thread
        else
            AutoMaintain();                  // used on its own: do the work right here
    }

    bool DurableCollection::CompactDue() const
    {
        const auto& c = m_collection;
        const std::uint32_t percent = m_options.compactWhenDeletedPercent;
        return percent > 0 && c.DeletedCount() > 0 &&
               c.DeletedCount() * 100 > c.SlotCount() * percent;
    }

    bool DurableCollection::CheckpointDue() const
    {
        const std::uint64_t every = m_options.checkpointEveryChanges;
        return every > 0 && m_lastLsn - m_checkpointLsn >= every;
    }

    void DurableCollection::CompactLocked()
    {
        // Compaction rebuilds memory (and the HNSW graph), so readers must wait.
        std::unique_lock data(*m_dataMutex);
        m_collection.Compact();     // not logged: the same ids and values remain
        RecountMemory();
    }

    void DurableCollection::MaintainIfDue()
    {
        std::lock_guard write(*m_writeMutex);
        if (m_closed)
            return;                          // dropped meanwhile: nothing to maintain
        AutoMaintain();
    }

    void DurableCollection::SetMaintenanceCallback(std::function<void()> callback)
    {
        // Under the write lock: a write calls the callback while holding it, so once
        // this returns, no write can still be calling the old one.
        std::lock_guard write(*m_writeMutex);
        m_onMaintenanceDue = std::move(callback);
    }

    void DurableCollection::AutoMaintain()
    {
        // The change is already logged and applied, so it succeeded. Tidying up is
        // extra work on top: if it fails, the caller must not be told the change
        // failed.
        try {
            const bool compactDue    = CompactDue();
            const bool checkpointDue = CheckpointDue();

            if (compactDue) {
                CompactLocked();
                FailPoint("maintain.after_compact");
            }
            if (compactDue || checkpointDue)
                CheckpointLocked();         // after a compaction: snapshot the new layout
        }
        catch (const InjectedCrash&) {
            throw;                          // a crash is not an error to swallow
        }
        catch (...) {
            // Nothing lost: the log still holds every change. If the checkpoint left the
            // log closed, the next write reports it via Wal().
        }
    }

    void DurableCollection::Checkpoint()
    {
        // Write lock only: it replaces the WAL writer, which every write uses. It only
        // READS memory, so searches go on while the snapshot is written.
        std::lock_guard write(*m_writeMutex);
        EnsureOpen();
        CheckpointLocked();
    }

    void DurableCollection::CheckpointLocked()
    {
        const auto snapshotPath = m_dir / "snapshot.vdb";
        const auto walPath      = m_dir / "wal.log";

        // Full state + the LSN it contains. Atomic: a failure here changes nothing.
        CollectionStorage::Save(m_collection, snapshotPath.string(), m_lastLsn);
        m_checkpointLsn = m_lastLsn;
        FailPoint("checkpoint.after_snapshot");    // new snapshot, old log still full

        // Close the log (Windows: no resizing an open file).
        m_wal.reset();

        //  Empty it: every record is now inside the snapshot.
        //    If this fails, the old records stay. That's harmless (on replay they're
        //    all <= lastLsn and skipped), so just reopen the log and report the error.
        try {
            std::filesystem::resize_file(walPath, 0);
            FailPoint("checkpoint.after_truncate");
            SyncFile(walPath.string());
        }
        catch (const InjectedCrash&) {
            throw;
        }
        catch (...) {
            m_wal = std::make_unique<WalWriter>(walPath.string(), m_lastLsn + 1,
                                                m_options.sync == SyncMode::Always);
            throw;
        }

        // Reopen. If this throws, m_wal stays null and writes report it (see Wal()).
        m_wal = std::make_unique<WalWriter>(walPath.string(), m_lastLsn + 1,
                                            m_options.sync == SyncMode::Always);
    }

    void DurableCollection::Close()
    {
        // Both locks: waits for a running write (write lock) and for running
        // searches (data lock), and nothing new can start until we're done.
        std::lock_guard  write(*m_writeMutex);
        std::unique_lock data(*m_dataMutex);
        if (m_closed)
            return;
        m_closed = true;
        m_wal.reset();                       // the file is closed: the folder can be renamed
        m_onMaintenanceDue = {};             // never call into the database again
    }

    bool DurableCollection::IsClosed() const
    {
        std::shared_lock data(*m_dataMutex);
        return m_closed;
    }

    // ── Readers ─────────────────────────────────────────────────────────────
    // The data lock in shared mode: many at once; they wait only while a writer
    // changes memory (apply, compact, close).

    std::vector<core::SearchResult> DurableCollection::Search(const core::Vector& q, std::size_t topK,
                                                              const core::Filter& filter) const
    {
        std::shared_lock data(*m_dataMutex);
        EnsureOpen();
        return m_collection.Search(q, topK, filter);   // reading changes nothing, so nothing to log
    }

    std::size_t DurableCollection::Count() const
    {
        std::shared_lock data(*m_dataMutex);
        EnsureOpen();
        return m_collection.Count();
    }

    bool DurableCollection::Contains(std::uint64_t id) const
    {
        std::shared_lock data(*m_dataMutex);
        EnsureOpen();
        return m_collection.Contains(id);
    }

    std::optional<core::Vector> DurableCollection::GetVector(std::uint64_t id) const
    {
        std::shared_lock data(*m_dataMutex);
        EnsureOpen();
        const core::Vector* v = m_collection.GetVector(id);
        if (v == nullptr)
            return std::nullopt;
        return *v;          // a copy: the pointer itself would be invalid after the next write
    }

    core::CollectionSchema DurableCollection::GetSchema() const
    {
        std::shared_lock data(*m_dataMutex);
        EnsureOpen();
        return m_collection.GetSchema();
    }

    std::uint32_t DurableCollection::GetDimension() const
    {
        std::shared_lock data(*m_dataMutex);
        EnsureOpen();
        return m_collection.GetDimension();
    }

    std::uint64_t DurableCollection::MemoryBytes() const
    {
        std::shared_lock data(*m_dataMutex);
        return m_memoryBytes;
    }

    void DurableCollection::ValidateNewVector(const core::Vector& v) const
    {
        if (v.m_values.size() != m_collection.GetDimension())
            throw std::invalid_argument("Vector dimension mismatch");
        if (m_collection.SlotCount() >= std::numeric_limits<std::uint32_t>::max())
            throw std::length_error("Collection is full");
    }
}
