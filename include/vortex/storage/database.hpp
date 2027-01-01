#pragma once
#include <filesystem>
#include <map>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stop_token>
#include <thread>
#include <optional>
#include <string>
#include <vector>
#include <vortex/core/collection.hpp>
#include <vortex/storage/durable_collection.hpp>
#include <vortex/storage/file_lock.hpp>
#include <shared_mutex>

namespace vortex::storage {

    // What a new collection gets for every setting its CollectionSpec leaves out.
    struct CollectionDefaults {
        index::MetricType metric    = index::MetricType::Cosine;
        index::IndexType  indexType = index::IndexType::Hnsw;
        index::HnswConfig hnsw {};
    };

    // A request for a new collection. Only the dimension is required: every field
    // left empty (std::nullopt) is taken from DatabaseOptions::defaults, which
    // vortex.conf can set. Unlike CollectionSchema, "not set" and "set to the
    // default value" are different here, so the database knows what to fill in.
    struct CollectionSpec {
        std::uint32_t                    dimension {};
        std::optional<index::MetricType> metric {};
        std::optional<index::IndexType>  indexType {};
        std::optional<std::size_t>       hnswM {};
        std::optional<std::size_t>       hnswEfConstruction {};
        std::optional<std::size_t>       hnswEfSearch {};
        std::optional<bool>              hnswSq8 {};
    };

    // Settings for a whole database.
    struct DatabaseOptions {
        // How every collection writes and tidies itself up (sync, compaction,
        // checkpoints, memory limit). Passed to each DurableCollection the database opens.
        DurableOptions durable {};

        // Settings for collections created from a CollectionSpec.
        CollectionDefaults defaults {};

        // Read <dir>/vortex.conf if it exists. Its values replace the ones above.
        // Tests turn this off, so a stray config file can't change what they test.
        bool readConfigFile = true;
    };

    // Reads a vortex.conf file ("key = value" lines, '#' starts a comment) into
    // `options`. Throws std::runtime_error on an unknown key or a bad value, with
    // the line number: a typo must not be silently ignored.
    //   checkpoint_every_changes = 10000
    //   compact_deleted_percent  = 20
    //   fsync                    = always | never
    //   max_collection_memory_mb = 0                 (0 = no limit)
    //   default_metric           = cosine | euclidean | dot_product
    //   default_index            = hnsw | brute_force
    //   hnsw_m                   = 16                (at least 2)
    //   hnsw_ef_construction     = 200
    //   hnsw_ef_search           = 50
    //   hnsw_sq8                 = off | on          (faster searches, more memory)
    void ApplyConfigFile(const std::filesystem::path& path, DatabaseOptions& options);

    // The full schema for collection `name`: the spec's values, defaults for the rest.
    core::CollectionSchema ResolveSchema(const std::string& name, const CollectionSpec& spec,
                                         const CollectionDefaults& defaults);

    // Throws std::invalid_argument unless `name` can be a collection name:
    // 1 to 64 characters from a-z, 0-9, '_' and '-'. Lowercase only, because Windows
    // treats "Docs" and "docs" as the same folder.
    void ValidateCollectionName(const std::string& name);

    // A folder holding many named collections:
    //
    //   <dir>/LOCK                         only one process may open the database
    //   <dir>/vortex.conf                  optional settings, written by a person
    //   <dir>/collections/<name>/          one DurableCollection per folder
    //
    // The folders are the catalog: there is no separate list of collections that
    // could disagree with them after a crash.
    //
    // Threads: every method here is safe to call from many threads at once.
    // The collections themselves are NOT thread-safe yet: two threads must not use
    // the same DurableCollection at the same time (next step of Phase 5).
    class Database {
        public:
            // Opens the database in `dir`, creating it if needed. Throws if another
            // process has it open, or if a collection can't be opened (naming it).
            static Database Open(const std::filesystem::path& dir, DatabaseOptions options = {});

            // Without Close(): like a crash, nothing is checkpointed (the logs are
            // replayed on the next Open). Stops the background thread and closes every
            // collection, so one still held elsewhere can't write to the files once
            // the lock is released: it throws "closed" instead.
            ~Database();

            // The caller becomes a co-owner: the object stays alive (no crash) while the
            // returned pointer exists. If another thread drops it meanwhile, every call
            // on it throws "closed".
            // From a spec: unset fields come from the database defaults.
            std::shared_ptr<DurableCollection> CreateCollection(const std::string& name, const CollectionSpec& spec);
            // From a full schema: used exactly as given (only its name is set to `name`).
            std::shared_ptr<DurableCollection> CreateCollection(const std::string& name, core::CollectionSchema schema);
            std::shared_ptr<DurableCollection> GetCollection(const std::string& name);   // empty if it doesn't exist

            // Throws std::invalid_argument if it doesn't exist. Works even while other
            // threads hold the collection: it is closed first (waiting for a running
            // call), and from then on every call on their pointer throws "closed".
            void DropCollection(const std::string& name);
            std::vector<std::string> ListCollections() const;           // sorted

            void CheckpointAll();
            // Checkpoint all, close every collection, release the lock. A collection
            // still held elsewhere stays in memory, but every call on it throws "closed".
            void Close();

            const DatabaseOptions& GetOptions() const { return m_options; }

        private:
            // Declared first, so it's destroyed LAST: the collections close their
            // files before another process can take the lock.
            FileLock                m_lock;
            std::filesystem::path   m_dir;
            DatabaseOptions         m_options;
            std::map<std::string, std::shared_ptr<DurableCollection>> m_collections;
            bool                    m_closed = false;

            // Two locks:
            //  - catalog: one create / drop / close / checkpoint-all at a time; held
            //    during their slow file work. Its holder may READ m_collections and
            //    m_closed without the map lock: only catalog holders change them.
            //  - map: m_collections and m_closed. Exclusive only for the instant of a
            //    change (and only by a catalog holder); shared for lookups.
            // Order: catalog first, then map. Never call a public method while holding
            // either: they aren't recursive, the thread would wait for itself.
            std::unique_ptr<std::mutex>        m_catalogMutex = std::make_unique<std::mutex>();
            std::unique_ptr<FairSharedMutex>   m_mapMutex     = std::make_unique<FairSharedMutex>();
            // Background maintenance (see MaintenanceLoop). It sleeps on m_wake until
            // the timer runs out, RequestMaintenance() is called, or a stop is requested.
            std::mutex                  m_wakeMutex;
            std::condition_variable_any m_wake;
            bool                        m_wakeRequested = false;   // protected by m_wakeMutex

            // MUST stay the LAST member. Members are destroyed in reverse order, so the
            // thread is stopped and joined first, while everything it uses (the wake
            // members, the map, the mutexes) still exists.
            // It also captures `this`: the mutex and condition variable above make
            // Database non-movable, which keeps that pointer valid.
            std::jthread                m_maintenance;

            Database(FileLock lock, std::filesystem::path dir, DatabaseOptions options,
                     std::map<std::string, std::shared_ptr<DurableCollection>> collections);

            std::filesystem::path CollectionsDir() const { return m_dir / "collections"; }
            void EnsureOpen() const;            // caller holds the catalog or the map lock
            void CheckpointAllLocked();         // caller holds the catalog lock
            void MaintenanceLoop(std::stop_token stop);

            // Wakes the background thread now instead of at its next timer tick.
            // Called by a collection's write (through the callback set in Attach).
            void RequestMaintenance();

            // Sets the callback that lets a collection's writes call RequestMaintenance.
            // DurableCollection::Close removes it again.
            void Attach(DurableCollection& collection);

            // Start the background thread / stop it and wait until it has finished.
            void StartMaintenance();
            void StopMaintenance();
    };
}
