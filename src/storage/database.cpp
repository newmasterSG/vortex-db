#include <vortex/storage/database.hpp>
#include <vortex/storage/fail_point.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <shared_mutex>
#include <mutex>
#include <thread>
namespace vortex::storage {
    namespace fs = std::filesystem;

    namespace {
        // Folders with these prefixes are leftovers of a create or drop that a
        // crash interrupted. Open deletes them. A real name can't start with '.'.
        constexpr std::string_view kCreatingPrefix = ".creating-";
        constexpr std::string_view kDroppedPrefix  = ".dropped-";

        bool StartsWith(std::string_view s, std::string_view prefix)
        {
            return s.substr(0, prefix.size()) == prefix;
        }

        std::string_view Trim(std::string_view s)
        {
            const auto first = s.find_first_not_of(" \t\r");
            if (first == std::string_view::npos) return {};
            const auto last = s.find_last_not_of(" \t\r");
            return s.substr(first, last - first + 1);
        }

        template <typename T>
        T ParseNumber(std::string_view text, std::size_t line)
        {
            T value {};
            const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), value);
            if (err != std::errc{} || end != text.data() + text.size())
                throw std::runtime_error("vortex.conf line " + std::to_string(line) +
                                         ": not a valid number: '" + std::string(text) + "'");
            return value;
        }

        [[noreturn]] void ConfigError(std::size_t line, const std::string& message)
        {
            throw std::runtime_error("vortex.conf line " + std::to_string(line) + ": " + message);
        }

        // A number that must be at least `min`.
        std::size_t ParseAtLeast(std::string_view text, std::size_t min, std::string_view key, std::size_t line)
        {
            const auto value = ParseNumber<std::size_t>(text, line);
            if (value < min)
                ConfigError(line, std::string(key) + " must be at least " + std::to_string(min));
            return value;
        }
    }

    // ── Free helpers ────────────────────────────────────────────────────────

    void ApplyConfigFile(const fs::path& path, DatabaseOptions& options)
    {
        std::ifstream in(path);
        if (!in)
            throw std::runtime_error("vortex.conf: cannot open " + path.string());

        std::string raw;
        for (std::size_t lineNo = 1; std::getline(in, raw); ++lineNo) {
            std::string_view line = raw;
            if (const auto hash = line.find('#'); hash != std::string_view::npos)
                line = line.substr(0, hash);          // comment
            line = Trim(line);
            if (line.empty())
                continue;

            const auto eq = line.find('=');
            if (eq == std::string_view::npos)
                throw std::runtime_error("vortex.conf line " + std::to_string(lineNo) +
                                         ": expected 'key = value'");
            const std::string_view key   = Trim(line.substr(0, eq));
            const std::string_view value = Trim(line.substr(eq + 1));

            if (key == "checkpoint_every_changes")
                options.durable.checkpointEveryChanges = ParseNumber<std::uint64_t>(value, lineNo);
            else if (key == "compact_deleted_percent") {
                const auto percent = ParseNumber<std::uint32_t>(value, lineNo);
                if (percent > 100)
                    throw std::runtime_error("vortex.conf line " + std::to_string(lineNo) +
                                             ": compact_deleted_percent must be 0..100");
                options.durable.compactWhenDeletedPercent = percent;
            }
            else if (key == "fsync") {
                if      (value == "always") options.durable.sync = SyncMode::Always;
                else if (value == "never")  options.durable.sync = SyncMode::Never;
                else throw std::runtime_error("vortex.conf line " + std::to_string(lineNo) +
                                              ": fsync must be 'always' or 'never'");
            }
            else if (key == "max_collection_memory_mb") {
                constexpr std::uint64_t kMiB = 1024 * 1024;
                const auto mb = ParseNumber<std::uint64_t>(value, lineNo);
                if (mb > std::numeric_limits<std::uint64_t>::max() / kMiB)
                    ConfigError(lineNo, "max_collection_memory_mb is too large");
                options.durable.maxMemoryBytes = mb * kMiB;
            }
            else if (key == "default_metric") {
                if      (value == "cosine")      options.defaults.metric = index::MetricType::Cosine;
                else if (value == "euclidean")   options.defaults.metric = index::MetricType::Euclidean;
                else if (value == "dot_product") options.defaults.metric = index::MetricType::DotProduct;
                else ConfigError(lineNo, "default_metric must be 'cosine', 'euclidean' or 'dot_product'");
            }
            else if (key == "default_index") {
                if      (value == "hnsw")        options.defaults.indexType = index::IndexType::Hnsw;
                else if (value == "brute_force") options.defaults.indexType = index::IndexType::BruteForce;
                else ConfigError(lineNo, "default_index must be 'hnsw' or 'brute_force'");
            }
            else if (key == "hnsw_m")
                options.defaults.hnsw.M = ParseAtLeast(value, 2, key, lineNo);
            else if (key == "hnsw_ef_construction")
                options.defaults.hnsw.efConstruction = ParseAtLeast(value, 1, key, lineNo);
            else if (key == "hnsw_ef_search")
                options.defaults.hnsw.efSearch = ParseAtLeast(value, 1, key, lineNo);
            else if (key == "hnsw_sq8") {
                if      (value == "on")  options.defaults.hnsw.sq8 = true;
                else if (value == "off") options.defaults.hnsw.sq8 = false;
                else ConfigError(lineNo, "hnsw_sq8 must be 'on' or 'off'");
            }
            else
                throw std::runtime_error("vortex.conf line " + std::to_string(lineNo) +
                                         ": unknown setting '" + std::string(key) + "'");
        }
    }

    core::CollectionSchema ResolveSchema(const std::string& name, const CollectionSpec& spec,
                                         const CollectionDefaults& defaults)
    {
        core::CollectionSchema schema;
        schema.name               = name;
        schema.dimension          = spec.dimension;
        schema.metric             = spec.metric.value_or(defaults.metric);
        schema.indexType          = spec.indexType.value_or(defaults.indexType);
        schema.hnsw.M             = spec.hnswM.value_or(defaults.hnsw.M);
        schema.hnsw.efConstruction = spec.hnswEfConstruction.value_or(defaults.hnsw.efConstruction);
        schema.hnsw.efSearch      = spec.hnswEfSearch.value_or(defaults.hnsw.efSearch);
        schema.hnsw.sq8           = spec.hnswSq8.value_or(defaults.hnsw.sq8);
        return schema;
    }

    void ValidateCollectionName(const std::string& name)
    {
        if (name.empty() || name.size() > 64)
            throw std::invalid_argument("Collection name must be 1 to 64 characters");

        for (const char c : name) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
            if (!ok)
                throw std::invalid_argument("Collection name '" + name +
                                            "': only a-z, 0-9, '_' and '-' are allowed");
        }

        // Names Windows reserves for devices: a folder can't be called this.
        static constexpr std::array<std::string_view, 22> kReserved = {
            "con", "prn", "aux", "nul",
            "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9",
            "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
        };
        if (std::find(kReserved.begin(), kReserved.end(), name) != kReserved.end())
            throw std::invalid_argument("Collection name '" + name + "' is reserved");
    }

    // ── Database ────────────────────────────────────────────────────────────

    Database::Database(FileLock lock, fs::path dir, DatabaseOptions options,
                       std::map<std::string, std::shared_ptr<DurableCollection>> collections)
        : m_lock(std::move(lock))
        , m_dir(std::move(dir))
        , m_options(options)
        , m_collections(std::move(collections))
    {
        for (auto& [name, collection] : m_collections)
            Attach(*collection);
        StartMaintenance();
    }

    Database::~Database()
    {
        // 1. The thread first: it must not work on a collection we're closing.
        StopMaintenance();

        // 2. Close every collection (after Close() the map is already empty). One
        //    still held elsewhere then throws "closed" instead of writing to files
        //    that another process may open as soon as the file lock is released.
        //    Its callback is removed too, so nothing calls into this dead object.
        //    No checkpoint: a destructor can't report errors. The logs have everything.
        for (auto& [name, collection] : m_collections)
            collection->Close();
    }

    void Database::Attach(DurableCollection& collection)
    {
        // A write that makes maintenance due now only wakes the background thread,
        // instead of checkpointing while its caller waits.
        collection.SetMaintenanceCallback([this] { RequestMaintenance(); });
    }

    void Database::StartMaintenance()
    {
        m_maintenance = std::jthread([this](std::stop_token stop) { MaintenanceLoop(stop); });
    }

    void Database::StopMaintenance()
    {
        m_maintenance.request_stop();       // also wakes it if it's sleeping
        if (m_maintenance.joinable())
            m_maintenance.join();
    }

    Database Database::Open(const fs::path& dir, DatabaseOptions options)
    {
        // The folder, then the lock, before touching anything else in it.
        fs::create_directories(dir);
        FileLock lock((dir / "LOCK").string());

        // Settings: the file's values replace the ones passed in.
        const auto configPath = dir / "vortex.conf";
        if (options.readConfigFile && fs::exists(configPath))
            ApplyConfigFile(configPath, options);

        // Finish what a crash interrupted: half-created or half-dropped collections.
        const auto collectionsDir = dir / "collections";
        fs::create_directories(collectionsDir);
        for (const auto& entry : fs::directory_iterator(collectionsDir)) {
            const std::string name = entry.path().filename().string();
            if (StartsWith(name, kCreatingPrefix) || StartsWith(name, kDroppedPrefix))
                fs::remove_all(entry.path());
        }

        // Every remaining folder is a collection.
        std::map<std::string, std::shared_ptr<DurableCollection>> collections;
        for (const auto& entry : fs::directory_iterator(collectionsDir)) {
            if (!entry.is_directory())
                continue;                               // stray files are none of our business
            const std::string name = entry.path().filename().string();

            try {
                ValidateCollectionName(name);
                collections.emplace(name, std::make_shared<DurableCollection>(
                    DurableCollection::Open(entry.path(), options.durable)));
            }
            catch (const InjectedCrash&) {
                throw;
            }
            catch (const std::exception& e) {
                // Fail the whole Open: a silently missing collection would be worse.
                throw std::runtime_error("Database: collection '" + name +
                                         "' cannot be opened: " + e.what());
            }
        }

        return Database(std::move(lock), dir, options, std::move(collections));
    }

    void Database::EnsureOpen() const
    {
        // Caller holds m_catalogMutex or m_mapMutex: m_closed only changes under both.
        if (m_closed)
            throw std::logic_error("Database is closed");
    }

    std::shared_ptr<DurableCollection> Database::CreateCollection(const std::string& name, const CollectionSpec& spec)
    {
        // No lock here: m_options never changes after Open, and the overload
        // below takes the locks. Locking here too would deadlock (not recursive).
        return CreateCollection(name, ResolveSchema(name, spec, m_options.defaults));
    }

    std::shared_ptr<DurableCollection> Database::CreateCollection(const std::string& name, core::CollectionSchema schema)
    {
        // One create / drop / close at a time. Lookups (map lock) are NOT blocked
        // by this: the slow file work below runs without the map lock.
        std::lock_guard catalog(*m_catalogMutex);

        // Holding the catalog mutex, reading the map needs no map lock:
        // only catalog holders change it.
        EnsureOpen();
        ValidateCollectionName(name);
        schema.name = name;                             // the folder name is the collection's name
        if (m_collections.contains(name))
            throw std::invalid_argument("Collection '" + name + "' already exists");

        const auto finalDir = CollectionsDir() / name;
        const auto tempDir  = CollectionsDir() / (std::string(kCreatingPrefix) + name);

        // Build it under a temporary name. Close it again right away:
        //    Windows can't rename a folder while files inside it are open.
        fs::remove_all(tempDir);                        // a leftover from an earlier failure
        try {
            DurableCollection::Create(tempDir, std::move(schema), m_options.durable);
        }
        catch (...) {
            fs::remove_all(tempDir);
            throw;
        }
        FailPoint("database.create_before_rename");

        // One rename: from this moment the collection exists, complete.
        fs::rename(tempDir, finalDir);
        FailPoint("database.create_after_rename");

        // Open it for use. Only the insert needs the map lock, and only for an instant.
        auto collection = std::make_shared<DurableCollection>(
            DurableCollection::Open(finalDir, m_options.durable));
        Attach(*collection);
        {
            std::unique_lock map(*m_mapMutex);
            m_collections.emplace(name, collection);    // a copy: the map is one owner...
        }
        return collection;                              // ...the caller is another
    }

    std::shared_ptr<DurableCollection> Database::GetCollection(const std::string& name)
    {
        std::shared_lock map(*m_mapMutex);              // many lookups at once
        EnsureOpen();
        const auto it = m_collections.find(name);
        // A copy of the shared_ptr: the caller becomes an owner, so a drop by
        // another thread can't delete the collection while the caller uses it.
        return it == m_collections.end() ? nullptr : it->second;
    }

    void Database::DropCollection(const std::string& name)
    {
        std::lock_guard catalog(*m_catalogMutex);
        EnsureOpen();

        const auto dir        = CollectionsDir() / name;
        const auto droppedDir = CollectionsDir() / (std::string(kDroppedPrefix) + name);

        // Out of the map: new lookups no longer find it.
        std::shared_ptr<DurableCollection> dropped;
        {
            std::unique_lock map(*m_mapMutex);
            const auto it = m_collections.find(name);
            if (it == m_collections.end())
                throw std::invalid_argument("Collection '" + name + "' does not exist");
            dropped = std::move(it->second);
            m_collections.erase(it);
        }

        // Close it, without the map lock: this waits for a call that is running on
        // it right now (maybe a long checkpoint), and lookups shouldn't wait for that.
        // Others may still hold the object; from now on their calls throw "closed".
        // Its log file is closed, so Windows lets us rename the folder below.
        dropped->Close();
        dropped.reset();

        // One rename: from this moment the collection is gone.
        try {
            fs::remove_all(droppedDir);                 // a leftover from an earlier failure
            fs::rename(dir, droppedDir);
        }
        catch (const InjectedCrash&) {
            throw;
        }
        catch (...) {
            // Still in place: open it again, so the database stays as it was.
            // (Pointers taken before the drop stay closed; GetCollection gives a new one.)
            auto reopened = std::make_shared<DurableCollection>(
                DurableCollection::Open(dir, m_options.durable));
            Attach(*reopened);
            std::unique_lock map(*m_mapMutex);
            m_collections.emplace(name, std::move(reopened));
            throw;
        }
        FailPoint("database.drop_after_rename");

        // The slow part. If a crash stops it, Open finishes the job.
        std::error_code ignored;
        fs::remove_all(droppedDir, ignored);
    }

    std::vector<std::string> Database::ListCollections() const
    {
        std::shared_lock map(*m_mapMutex);
        EnsureOpen();
        std::vector<std::string> names;
        names.reserve(m_collections.size());
        for (const auto& [name, collection] : m_collections)
            names.push_back(name);                      // std::map is already sorted
        return names;
    }

    void Database::CheckpointAllLocked()
    {
        // Caller holds m_catalogMutex: nobody can change the map, so it can be read
        // without the map lock, and lookups go on while snapshots are written.
        for (auto& [name, collection] : m_collections)
            collection->Checkpoint();
    }

    void Database::CheckpointAll()
    {
        std::lock_guard catalog(*m_catalogMutex);
        EnsureOpen();
        CheckpointAllLocked();
    }

    void Database::Close()
    {
        // 1. Stop the background thread FIRST and wait for it: it must not be
        //    checkpointing a collection while we checkpoint and close it below, or
        //    still write files after the file lock is released. request_stop also
        //    wakes it if it's sleeping (condition_variable_any + stop_token).
        //    Not under the catalog lock: the thread never takes it, but there's no
        //    reason to block create/drop callers while we wait.
        StopMaintenance();

        std::lock_guard catalog(*m_catalogMutex);       // no create / drop while closing
        if (m_closed)
            return;

        // 2. Checkpoint, so the next Open has nothing to replay. If this throws,
        //    nothing has changed yet: the database stays open, so restart the thread.
        try {
            CheckpointAllLocked();
        }
        catch (...) {
            StartMaintenance();
            throw;
        }

        // 3. From here on, lookups see "closed". Move the collections out under the
        //    map lock; close them after it: closing waits for running calls, and
        //    lookups shouldn't wait for that.
        std::map<std::string, std::shared_ptr<DurableCollection>> closing;
        {
            std::unique_lock map(*m_mapMutex);
            m_closed = true;
            closing.swap(m_collections);
        }
        // Close each one: a pointer still held elsewhere then throws "closed"
        // instead of writing to files after we release the lock below.
        for (auto& [name, collection] : closing)
            collection->Close();
        closing.clear();
        { FileLock released = std::move(m_lock); }      // ...then let others in
    }

    void Database::MaintenanceLoop(std::stop_token stop) 
    {
        constexpr auto kInterval = std::chrono::seconds(5);   // check at least this often

        while (!stop.stop_requested())
        {
            // Sleep until: 5 s passed, OR a write asked for maintenance, OR a stop is requested.
            {
                std::unique_lock lock(m_wakeMutex);
                m_wake.wait_for(lock, stop, kInterval, [this] { return m_wakeRequested; });
                m_wakeRequested = false;
            }

            if (stop.stop_requested())
                break;

            // Copy the list of collections, then let go of the map lock right away.
            std::vector<std::shared_ptr<DurableCollection>> collections;
            {
                std::shared_lock map(*m_mapMutex);
                if (m_closed)
                    break;
                for (const auto& [name, collection] : m_collections)
                    collections.push_back(collection);
            }

             // Do the slow work without holding any Database lock.
            for (const auto& collection : collections)
            {
                if (stop.stop_requested())
                    break;
                try {
                    collection->MaintainIfDue();     // checkpoint / compact, only if due
                }
                catch (...) {
                    // Catch EVERYTHING here, even InjectedCrash: an exception that leaves
                    // a thread's function calls std::terminate and ends the whole program.
                    // Nothing is lost: the WAL still holds every change.
                }
            }
        }
    }

    void Database::RequestMaintenance()
    {
        {
            std::lock_guard lock(m_wakeMutex);
            m_wakeRequested = true;
        }
        m_wake.notify_one();
    }
}
