#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "vortex/storage/database.hpp"
#include "vortex/storage/fail_point.hpp"

namespace fs = std::filesystem;
using namespace vortex::core;
using namespace vortex::storage;
using vortex::index::IndexType;
using vortex::index::MetricType;

class DatabaseTest : public ::testing::Test {
protected:
    fs::path dir;

    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        dir = fs::temp_directory_path() / (std::string("vortex_DatabaseTest_") + info->name());
        fs::remove_all(dir);
    }

    void TearDown() override {
        DisarmFailPoints();
        fs::remove_all(dir);
    }

    // No config file, so a stray vortex.conf can't change what a test checks.
    static DatabaseOptions Options() {
        DatabaseOptions o;
        o.readConfigFile = false;
        return o;
    }

    static CollectionSchema Schema(std::uint32_t dim = 2, IndexType type = IndexType::BruteForce) {
        return CollectionSchema{.dimension = dim, .indexType = type};
    }

    // For work the background thread does: checks `done` every 10 ms, up to `limit`.
    template <typename F>
    static bool WaitUntil(F done, std::chrono::milliseconds limit = std::chrono::seconds(5)) {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        while (std::chrono::steady_clock::now() < deadline) {
            if (done()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return done();
    }

    void WriteConfig(const std::string& text) {
        fs::create_directories(dir);
        std::ofstream(dir / "vortex.conf") << text;
    }
};

// ── Basics ──────────────────────────────────────────────────────────────────

TEST_F(DatabaseTest, OpenCreatesTheFolderLayout) {
    auto db = Database::Open(dir, Options());
    EXPECT_TRUE(fs::exists(dir / "LOCK"));
    EXPECT_TRUE(fs::is_directory(dir / "collections"));
    EXPECT_TRUE(db.ListCollections().empty());
}

TEST_F(DatabaseTest, CreateCollectionMakesItsFolder) {
    auto db = Database::Open(dir, Options());
    db.CreateCollection("docs", Schema());
    EXPECT_TRUE(fs::exists(dir / "collections" / "docs" / "snapshot.vdb"));
    EXPECT_TRUE(fs::exists(dir / "collections" / "docs" / "wal.log"));
}

TEST_F(DatabaseTest, DataSurvivesCloseAndOpen) {
    {
        auto db = Database::Open(dir, Options());
        auto docs = db.CreateCollection("docs", Schema());
        docs->AddVector(Vector(1, {1.0f, 0.0f}));
        docs->AddVector(Vector(2, {0.0f, 1.0f}));
        db.Close();
    }
    auto db = Database::Open(dir, Options());
    ASSERT_NE(db.GetCollection("docs"), nullptr);
    EXPECT_EQ(db.GetCollection("docs")->Count(), 2u);
}

TEST_F(DatabaseTest, DataSurvivesACrashWithoutClose) {
    {
        auto db = Database::Open(dir, Options());
        db.CreateCollection("docs", Schema())->AddVector(Vector(1, {1.0f, 0.0f}));
    }   // no Close: the log is replayed on the next Open
    auto db = Database::Open(dir, Options());
    EXPECT_EQ(db.GetCollection("docs")->Count(), 1u);
}

TEST_F(DatabaseTest, CollectionsWithDifferentSchemasStaySeparate) {
    {
        auto db = Database::Open(dir, Options());
        db.CreateCollection("small", Schema(2))->AddVector(Vector(1, {1.0f, 0.0f}));
        db.CreateCollection("big", Schema(4, IndexType::Hnsw))->AddVector(Vector(1, {1, 2, 3, 4}));
    }
    auto db = Database::Open(dir, Options());
    EXPECT_EQ(db.GetCollection("small")->GetDimension(), 2u);
    EXPECT_EQ(db.GetCollection("big")->GetDimension(), 4u);
    EXPECT_EQ(db.GetCollection("big")->GetSchema().indexType, IndexType::Hnsw);
    EXPECT_EQ(db.GetCollection("big")->GetVector(1)->m_values, (std::vector<float>{1, 2, 3, 4}));
}

TEST_F(DatabaseTest, ListIsSortedAndSurvivesReopen) {
    {
        auto db = Database::Open(dir, Options());
        for (const char* name : {"zeta", "alpha", "mid"})
            db.CreateCollection(name, Schema());
        EXPECT_EQ(db.ListCollections(), (std::vector<std::string>{"alpha", "mid", "zeta"}));
    }
    auto db = Database::Open(dir, Options());
    EXPECT_EQ(db.ListCollections(), (std::vector<std::string>{"alpha", "mid", "zeta"}));
}

TEST_F(DatabaseTest, ReferenceStaysValidWhenMoreCollectionsAreAdded) {
    auto db = Database::Open(dir, Options());
    auto first = db.CreateCollection("first", Schema());
    for (int i = 0; i < 20; ++i)
        db.CreateCollection("c" + std::to_string(i), Schema());
    first->AddVector(Vector(1, {1.0f, 0.0f}));      // must not crash
    EXPECT_EQ(db.GetCollection("first")->Count(), 1u);
}

// ── Errors ──────────────────────────────────────────────────────────────────

TEST_F(DatabaseTest, CreatingAnExistingNameThrows) {
    auto db = Database::Open(dir, Options());
    db.CreateCollection("docs", Schema())->AddVector(Vector(1, {1.0f, 0.0f}));
    EXPECT_THROW(db.CreateCollection("docs", Schema()), std::invalid_argument);
    EXPECT_EQ(db.GetCollection("docs")->Count(), 1u);   // untouched
}

TEST_F(DatabaseTest, MissingCollections) {
    auto db = Database::Open(dir, Options());
    EXPECT_EQ(db.GetCollection("nope"), nullptr);
    EXPECT_THROW(db.DropCollection("nope"), std::invalid_argument);
}

TEST_F(DatabaseTest, BadNamesAreRejected) {
    auto db = Database::Open(dir, Options());
    for (const std::string& bad : std::vector<std::string>{"", "Docs", "a/b", "a\\b", "..", ".x", "a b", "x.y", "con", "lpt1",
                                  std::string(65, 'a')}) {
        EXPECT_THROW(db.CreateCollection(bad, Schema()), std::invalid_argument) << "'" << bad << "'";
    }
    EXPECT_TRUE(db.ListCollections().empty());
}

TEST_F(DatabaseTest, GoodNamesAreAccepted) {
    auto db = Database::Open(dir, Options());
    for (const std::string& good : std::vector<std::string>{"a", "docs_2024", "my-collection", "x9", std::string(64, 'z')})
        EXPECT_NO_THROW(db.CreateCollection(good, Schema())) << good;
}

TEST_F(DatabaseTest, InvalidSchemaLeavesNothingBehind) {
    auto db = Database::Open(dir, Options());
    EXPECT_THROW(db.CreateCollection("bad", Schema(0)), std::invalid_argument);   // dimension 0
    EXPECT_TRUE(db.ListCollections().empty());
    EXPECT_FALSE(fs::exists(dir / "collections" / "bad"));
    EXPECT_FALSE(fs::exists(dir / "collections" / ".creating-bad"));
}

TEST_F(DatabaseTest, UseAfterCloseThrows) {
    auto db = Database::Open(dir, Options());
    db.Close();
    EXPECT_THROW(db.ListCollections(), std::logic_error);
    EXPECT_THROW(db.CreateCollection("x", Schema()), std::logic_error);
    EXPECT_NO_THROW(db.Close());   // closing twice is fine
}

// ── Drop ────────────────────────────────────────────────────────────────────

TEST_F(DatabaseTest, DropRemovesItForGood) {
    {
        auto db = Database::Open(dir, Options());
        db.CreateCollection("docs", Schema())->AddVector(Vector(1, {1.0f, 0.0f}));
        db.CreateCollection("keep", Schema());
        db.DropCollection("docs");
        EXPECT_EQ(db.GetCollection("docs"), nullptr);
        EXPECT_FALSE(fs::exists(dir / "collections" / "docs"));
    }
    auto db = Database::Open(dir, Options());
    EXPECT_EQ(db.ListCollections(), (std::vector<std::string>{"keep"}));
}

TEST_F(DatabaseTest, DroppedNameCanBeCreatedAgainEmpty) {
    auto db = Database::Open(dir, Options());
    db.CreateCollection("docs", Schema())->AddVector(Vector(1, {1.0f, 0.0f}));
    db.DropCollection("docs");
    auto again = db.CreateCollection("docs", Schema(3));
    EXPECT_EQ(again->Count(), 0u);
    EXPECT_EQ(again->GetDimension(), 3u);
}

// ── Lock ────────────────────────────────────────────────────────────────────

TEST_F(DatabaseTest, SecondOpenThrowsWhileTheFirstIsOpen) {
    auto db = Database::Open(dir, Options());
    EXPECT_THROW(Database::Open(dir, Options()), std::runtime_error);
}

TEST_F(DatabaseTest, CloseReleasesTheLock) {
    auto db = Database::Open(dir, Options());
    db.Close();
    EXPECT_NO_THROW(Database::Open(dir, Options()));
}

TEST_F(DatabaseTest, DestroyingReleasesTheLock) {
    { auto db = Database::Open(dir, Options()); }
    EXPECT_NO_THROW(Database::Open(dir, Options()));
}

// ── Leftovers of interrupted create / drop ──────────────────────────────────

TEST_F(DatabaseTest, OpenDeletesLeftoverTemporaryFolders) {
    fs::create_directories(dir / "collections" / ".creating-half" / "junk");
    fs::create_directories(dir / "collections" / ".dropped-old");
    { std::ofstream(dir / "collections" / ".dropped-old" / "wal.log") << "x"; }

    auto db = Database::Open(dir, Options());
    EXPECT_TRUE(db.ListCollections().empty());
    EXPECT_FALSE(fs::exists(dir / "collections" / ".creating-half"));
    EXPECT_FALSE(fs::exists(dir / "collections" / ".dropped-old"));
}

TEST_F(DatabaseTest, StrayFilesInCollectionsAreIgnored) {
    fs::create_directories(dir / "collections");
    { std::ofstream(dir / "collections" / "readme.txt") << "hello"; }
    auto db = Database::Open(dir, Options());
    EXPECT_TRUE(db.ListCollections().empty());
}

TEST_F(DatabaseTest, BrokenCollectionFailsOpenAndNamesIt) {
    { auto db = Database::Open(dir, Options()); db.CreateCollection("good", Schema()); db.CreateCollection("bad", Schema()); }
    { std::ofstream(dir / "collections" / "bad" / "snapshot.vdb", std::ios::trunc) << "garbage"; }

    try {
        Database::Open(dir, Options());
        FAIL() << "Open should have failed";
    }
    catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("'bad'"), std::string::npos) << e.what();
    }
}

// ── Crashes during create / drop (failpoints) ───────────────────────────────

TEST_F(DatabaseTest, CrashBeforeCreateRenameLeavesNoCollection) {
    {
        auto db = Database::Open(dir, Options());
        ArmFailPoint("database.create_before_rename");
        EXPECT_THROW(db.CreateCollection("docs", Schema()), InjectedCrash);
    }
    auto db = Database::Open(dir, Options());
    EXPECT_TRUE(db.ListCollections().empty());
    EXPECT_FALSE(fs::exists(dir / "collections" / ".creating-docs"));
    EXPECT_NO_THROW(db.CreateCollection("docs", Schema()));
}

TEST_F(DatabaseTest, CrashAfterCreateRenameKeepsTheCollection) {
    {
        auto db = Database::Open(dir, Options());
        ArmFailPoint("database.create_after_rename");
        EXPECT_THROW(db.CreateCollection("docs", Schema()), InjectedCrash);
    }
    auto db = Database::Open(dir, Options());
    EXPECT_EQ(db.ListCollections(), (std::vector<std::string>{"docs"}));
}

TEST_F(DatabaseTest, CrashAfterDropRenameFinishesTheDrop) {
    {
        auto db = Database::Open(dir, Options());
        db.CreateCollection("docs", Schema())->AddVector(Vector(1, {1.0f, 0.0f}));
        ArmFailPoint("database.drop_after_rename");
        EXPECT_THROW(db.DropCollection("docs"), InjectedCrash);
    }
    ASSERT_TRUE(fs::exists(dir / "collections" / ".dropped-docs"));   // half done

    auto db = Database::Open(dir, Options());
    EXPECT_TRUE(db.ListCollections().empty());
    EXPECT_FALSE(fs::exists(dir / "collections" / ".dropped-docs"));
}

// ── Config file ─────────────────────────────────────────────────────────────

TEST_F(DatabaseTest, ConfigFileSetsOptions) {
    WriteConfig(
        "# test settings\n"
        "checkpoint_every_changes = 2\n"
        "  compact_deleted_percent=35   # trailing comment\n"
        "\n"
        "fsync = never\n");
    auto db = Database::Open(dir);   // reads the file
    EXPECT_EQ(db.GetOptions().durable.checkpointEveryChanges, 2u);
    EXPECT_EQ(db.GetOptions().durable.compactWhenDeletedPercent, 35u);
    EXPECT_EQ(db.GetOptions().durable.sync, SyncMode::Never);

    // And collections really use them: the 2nd change triggers a checkpoint.
    // The write only wakes the background thread, so the checkpoint follows a
    // moment later: wait for the log to be emptied (or give up after 5 s).
    auto docs = db.CreateCollection("docs", Schema());
    docs->AddVector(Vector(1, {1.0f, 0.0f}));
    EXPECT_GT(fs::file_size(dir / "collections" / "docs" / "wal.log"), 0u);
    docs->AddVector(Vector(2, {0.0f, 1.0f}));
    EXPECT_TRUE(WaitUntil([&] { return fs::file_size(dir / "collections" / "docs" / "wal.log") == 0; }))
        << "the background thread did not checkpoint";
}

TEST_F(DatabaseTest, ConfigFileIgnoredWhenTurnedOff) {
    WriteConfig("checkpoint_every_changes = 2\n");
    auto db = Database::Open(dir, Options());
    EXPECT_EQ(db.GetOptions().durable.checkpointEveryChanges, DurableOptions{}.checkpointEveryChanges);
}

TEST_F(DatabaseTest, ConfigFileErrorsNameTheLine) {
    const std::vector<std::string> bad = {
        "chekpoint_every_changes = 5\n",          // typo: unknown key
        "checkpoint_every_changes = lots\n",      // not a number
        "checkpoint_every_changes = -1\n",
        "compact_deleted_percent = 150\n",
        "fsync = sometimes\n",
        "just some text\n",                       // no '='
    };
    for (const auto& text : bad) {
        WriteConfig("# fine\n" + text);
        try {
            Database::Open(dir);
            ADD_FAILURE() << "accepted: " << text;
        }
        catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("line 2"), std::string::npos) << e.what();
        }
    }
}

TEST_F(DatabaseTest, ConfigFileSetsCollectionDefaultsAndMemoryLimit) {
    WriteConfig(
        "default_metric = euclidean\n"
        "default_index = brute_force\n"
        "hnsw_m = 8\n"
        "hnsw_ef_construction = 100\n"
        "hnsw_ef_search = 30\n"
        "hnsw_sq8 = on\n"
        "max_collection_memory_mb = 64\n");
    auto db = Database::Open(dir);
    const auto& d = db.GetOptions().defaults;
    EXPECT_EQ(d.metric, MetricType::Euclidean);
    EXPECT_EQ(d.indexType, IndexType::BruteForce);
    EXPECT_EQ(d.hnsw.M, 8u);
    EXPECT_EQ(d.hnsw.efConstruction, 100u);
    EXPECT_EQ(d.hnsw.efSearch, 30u);
    EXPECT_TRUE(d.hnsw.sq8);
    EXPECT_EQ(db.GetOptions().durable.maxMemoryBytes, 64ull * 1024 * 1024);
}

TEST_F(DatabaseTest, BadDefaultsInConfigAreRejected) {
    for (const std::string text : std::vector<std::string>{
             "default_metric = manhattan\n", "default_index = ivf\n", "hnsw_m = 1\n",
             "hnsw_ef_search = 0\n", "hnsw_sq8 = yes\n", "max_collection_memory_mb = 99999999999999999\n"}) {
        WriteConfig(text);
        EXPECT_THROW(Database::Open(dir), std::runtime_error) << text;
    }
}

TEST_F(DatabaseTest, Sq8SettingSurvivesReopen) {
    {
        auto db = Database::Open(dir, Options());
        db.CreateCollection("fast", CollectionSpec{.dimension = 2, .hnswSq8 = true})->AddVector(Vector(1, {1.0f, 2.0f}));
        db.CreateCollection("plain", CollectionSpec{.dimension = 2});
        db.Close();
    }
    auto db = Database::Open(dir, Options());
    EXPECT_TRUE(db.GetCollection("fast")->GetSchema().hnsw.sq8);
    EXPECT_EQ(db.GetCollection("fast")->Search(Vector(0, {1.0f, 2.0f}), 1).at(0).id, 1u);
    EXPECT_FALSE(db.GetCollection("plain")->GetSchema().hnsw.sq8);
}

TEST_F(DatabaseTest, SpecTakesUnsetFieldsFromDefaults) {
    DatabaseOptions o = Options();
    o.defaults.metric    = MetricType::Euclidean;
    o.defaults.indexType = IndexType::BruteForce;
    o.defaults.hnsw.M    = 8;
    auto db = Database::Open(dir, o);

    const auto& plain = db.CreateCollection("plain", CollectionSpec{.dimension = 3})->GetSchema();
    EXPECT_EQ(plain.name, "plain");
    EXPECT_EQ(plain.dimension, 3u);
    EXPECT_EQ(plain.metric, MetricType::Euclidean);
    EXPECT_EQ(plain.indexType, IndexType::BruteForce);
    EXPECT_EQ(plain.hnsw.M, 8u);

    // A field that is set wins, even if it equals the built-in default.
    const auto& chosen = db.CreateCollection("chosen", CollectionSpec{
        .dimension = 3, .metric = MetricType::Cosine, .indexType = IndexType::Hnsw, .hnswM = 16})->GetSchema();
    EXPECT_EQ(chosen.metric, MetricType::Cosine);
    EXPECT_EQ(chosen.indexType, IndexType::Hnsw);
    EXPECT_EQ(chosen.hnsw.M, 16u);
    EXPECT_EQ(chosen.hnsw.efSearch, o.defaults.hnsw.efSearch);   // not set: default
}

TEST_F(DatabaseTest, DefaultsOnlyAffectNewCollections) {
    {
        auto db = Database::Open(dir, Options());
        db.CreateCollection("old", CollectionSpec{.dimension = 2});   // Cosine by default
    }
    DatabaseOptions o = Options();
    o.defaults.metric = MetricType::DotProduct;
    auto db = Database::Open(dir, o);
    EXPECT_EQ(db.GetCollection("old")->GetSchema().metric, MetricType::Cosine);   // saved in its snapshot
}

TEST_F(DatabaseTest, FullSchemaIsUsedAsGivenButGetsTheName) {
    DatabaseOptions o = Options();
    o.defaults.metric = MetricType::Euclidean;
    auto db = Database::Open(dir, o);
    CollectionSchema schema{.name = "ignored", .dimension = 2, .metric = MetricType::Cosine};
    const auto& s = db.CreateCollection("docs", schema)->GetSchema();
    EXPECT_EQ(s.name, "docs");
    EXPECT_EQ(s.metric, MetricType::Cosine);
}

TEST_F(DatabaseTest, MemoryLimitAppliesToEveryCollection) {
    DatabaseOptions o = Options();
    o.durable.maxMemoryBytes = 5 * DurableCollection::EstimateSlotBytes(Vector(1, {0.0f, 0.0f}), Schema());
    auto db = Database::Open(dir, o);
    auto docs = db.CreateCollection("docs", Schema());
    for (std::uint64_t id = 1; id <= 5; ++id)
        docs->AddVector(Vector(id, {1.0f, static_cast<float>(id)}));
    EXPECT_THROW(docs->AddVector(Vector(6, {1.0f, 6.0f})), std::length_error);
}

TEST_F(DatabaseTest, NoSyncModeStillSurvivesAProcessCrash) {
    DatabaseOptions o = Options();
    o.durable.sync = SyncMode::Never;
    {
        auto db = Database::Open(dir, o);
        auto docs = db.CreateCollection("docs", Schema());
        for (std::uint64_t id = 1; id <= 50; ++id)
            docs->AddVector(Vector(id, {1.0f, static_cast<float>(id)}));
    }   // crash: the OS still writes the cached bytes, so a process crash loses nothing
    auto db = Database::Open(dir, o);
    EXPECT_EQ(db.GetCollection("docs")->Count(), 50u);
}

// ── Threads ─────────────────────────────────────────────────────────────────

TEST_F(DatabaseTest, DropWorksWhileSomeoneHoldsTheCollection) {
    auto db = Database::Open(dir, Options());
    auto held = db.CreateCollection("docs", Schema());
    held->AddVector(Vector(1, {1.0f, 0.0f}));

    EXPECT_NO_THROW(db.DropCollection("docs"));
    EXPECT_EQ(db.GetCollection("docs"), nullptr);
    EXPECT_FALSE(fs::exists(dir / "collections" / "docs"));

    // The held pointer is still valid memory (no crash), but the object is closed.
    EXPECT_TRUE(held->IsClosed());
    EXPECT_THROW(held->AddVector(Vector(2, {0.0f, 1.0f})), std::logic_error);
    EXPECT_THROW(held->Search(Vector(0, {1.0f, 0.0f}), 1), std::logic_error);
    EXPECT_THROW(held->Count(), std::logic_error);

    // The name is free again, even while the old object is still held.
    auto fresh = db.CreateCollection("docs", Schema());
    EXPECT_EQ(fresh->Count(), 0u);
}

TEST_F(DatabaseTest, CloseClosesHeldCollections) {
    {
        auto db = Database::Open(dir, Options());
        auto held = db.CreateCollection("docs", Schema());
        held->AddVector(Vector(1, {1.0f, 0.0f}));
        db.Close();

        // The file lock is released now: another process could open the database.
        // So the held collection must not touch the files any more.
        EXPECT_THROW(held->AddVector(Vector(2, {0.0f, 1.0f})), std::logic_error);
        EXPECT_THROW(held->Search(Vector(0, {1.0f, 0.0f}), 1), std::logic_error);
    }
    auto db = Database::Open(dir, Options());
    EXPECT_EQ(db.GetCollection("docs")->Count(), 1u);       // only the change before Close
}

TEST_F(DatabaseTest, ManyThreadsCreateLookUpListAndDrop) {
    DatabaseOptions o = Options();
    o.durable.sync = SyncMode::Never;                       // speed: this tests locking, not disks
    auto db = Database::Open(dir, o);

    constexpr int kThreads = 8;
    constexpr int kPerThread = 6;
    std::vector<std::thread> threads;
    std::atomic<int> failures {0};

    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            try {
                for (int i = 0; i < kPerThread; ++i) {
                    const std::string name = "t" + std::to_string(t) + "_" + std::to_string(i);
                    db.CreateCollection(name, Schema())->AddVector(Vector(1, {1.0f, 0.0f}));
                    if (!db.GetCollection(name)) ++failures;
                    db.ListCollections();
                    if (i % 2 == 1)
                        db.DropCollection(name);            // nobody else holds it
                }
            }
            catch (...) { ++failures; }
        });
    }
    for (auto& th : threads) th.join();

    EXPECT_EQ(failures.load(), 0);
    EXPECT_EQ(db.ListCollections().size(), static_cast<std::size_t>(kThreads * kPerThread / 2));

    // Every surviving collection is complete after a reopen.
    db.Close();
    auto again = Database::Open(dir, o);
    for (const auto& name : again.ListCollections())
        EXPECT_EQ(again.GetCollection(name)->Count(), 1u) << name;
}

TEST_F(DatabaseTest, CompactionHappensInTheBackground) {
    DatabaseOptions o = Options();
    o.durable.sync = SyncMode::Never;
    o.durable.checkpointEveryChanges = 0;
    o.durable.compactWhenDeletedPercent = 20;
    auto db = Database::Open(dir, o);
    auto docs = db.CreateCollection("docs", Schema());
    for (std::uint64_t id = 1; id <= 10; ++id)
        docs->AddVector(Vector(id, {1.0f, static_cast<float>(id)}));
    for (std::uint64_t id = 1; id <= 3; ++id)
        docs->RemoveVector(id);                             // 30% deleted: compaction due

    // Read takes the lock, so polling it while the thread compacts is safe.
    // Compaction drops the 3 tombstoned slots.
    EXPECT_TRUE(WaitUntil([&] { return docs->Read([](const Collection& c) { return c.DeletedCount(); }) == 0; }))
        << "the background thread did not compact";
    EXPECT_EQ(docs->Read([](const Collection& c) { return c.SlotCount(); }), 7u);
    EXPECT_EQ(docs->Count(), 7u);
}

TEST_F(DatabaseTest, HeldCollectionIsClosedWhenTheDatabaseIsDestroyed) {
    DatabaseOptions o = Options();
    o.durable.sync = SyncMode::Never;
    o.durable.checkpointEveryChanges = 1;                   // every write would call the callback
    std::shared_ptr<DurableCollection> held;
    {
        auto db = Database::Open(dir, o);
        held = db.CreateCollection("docs", Schema());
    }   // destroyed without Close; `held` is still alive

    // Closed: it neither calls into the dead database nor writes to the files.
    const auto logSize = fs::file_size(dir / "collections" / "docs" / "wal.log");
    EXPECT_THROW(held->AddVector(Vector(1, {1.0f, 0.0f})), std::logic_error);
    EXPECT_EQ(fs::file_size(dir / "collections" / "docs" / "wal.log"), logSize);
}

TEST_F(DatabaseTest, DropWhileOtherThreadsSearch) {
    DatabaseOptions o = Options();
    o.durable.sync = SyncMode::Never;
    auto db = Database::Open(dir, o);
    auto docs = db.CreateCollection("docs", Schema(2, IndexType::Hnsw));
    for (std::uint64_t id = 1; id <= 200; ++id)
        docs->AddVector(Vector(id, {1.0f, static_cast<float>(id)}));

    // Each reader searches until it gets "closed". Anything else is a failure.
    std::atomic<int> failures {0};
    std::atomic<int> sawClosed {0};
    std::atomic<int> searched {0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, held = docs] {            // each thread holds its own copy
            try {
                for (;;) {
                    held->Search(Vector(0, {1.0f, 5.0f}), 5);
                    ++searched;
                }
            }
            catch (const std::logic_error&) { ++sawClosed; }   // the expected way out
            catch (...)                     { ++failures; }
        });
    }
    docs.reset();

    WaitUntil([&] { return searched > 100; });              // let them get going
    EXPECT_NO_THROW(db.DropCollection("docs"));             // must not wait for them to let go
    for (auto& r : readers) r.join();

    EXPECT_EQ(failures.load(), 0);
    EXPECT_EQ(sawClosed.load(), 4);
    EXPECT_FALSE(fs::exists(dir / "collections" / "docs"));
}

TEST_F(DatabaseTest, SearchesAndWritesOnTheSameCollection) {
    DatabaseOptions o = Options();
    o.durable.sync = SyncMode::Never;
    o.durable.checkpointEveryChanges = 50;                  // checkpoints in the background, often
    auto db = Database::Open(dir, o);
    auto docs = db.CreateCollection("docs", Schema(2, IndexType::Hnsw));
    for (std::uint64_t id = 1; id <= 200; ++id)
        docs->AddVector(Vector(id, {1.0f, static_cast<float>(id)}));

    std::atomic<bool> stop {false};
    std::atomic<int>  failures {0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&] {
            try {
                while (!stop)
                    if (docs->Search(Vector(0, {1.0f, 5.0f}), 5).empty())
                        ++failures;                         // 200+ live vectors: never empty
            }
            catch (...) { ++failures; }
        });
    }

    // One writer meanwhile: add, upsert, remove (with compaction from time to time).
    for (std::uint64_t id = 201; id <= 600; ++id) {
        docs->AddVector(Vector(id, {1.0f, static_cast<float>(id)}));
        docs->Upsert(Vector(id - 100, {2.0f, static_cast<float>(id)}));
        if (id % 3 == 0)
            docs->RemoveVector(id - 150);
    }
    stop = true;
    for (auto& r : readers) r.join();

    EXPECT_EQ(failures.load(), 0);
    const auto live = docs->Count();                        // before Close: after it, "closed"
    db.Close();
    docs.reset();

    auto again = Database::Open(dir, o);
    EXPECT_EQ(again.GetCollection("docs")->Count(), live);   // nothing lost
}
