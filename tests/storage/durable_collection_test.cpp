#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <optional>
#include <thread>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "vortex/storage/collection_storage.hpp"
#include "vortex/storage/durable_collection.hpp"
#include "vortex/storage/wal.hpp"

namespace fs = std::filesystem;
using namespace vortex::core;
using namespace vortex::storage;
using vortex::index::IndexType;

// "A crash" in these tests = the DurableCollection object goes away without a
// Checkpoint. Nothing is written in a destructor, so that's exactly what a killed
// process leaves on disk: the last snapshot plus the log.

class DurableCollectionTest : public ::testing::Test {
protected:
    static constexpr std::uint32_t kDim = 2;
    fs::path dir;

    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        dir = fs::temp_directory_path() /
              (std::string("vortex_") + info->test_suite_name() + "_" + info->name());
        fs::remove_all(dir);
    }

    void TearDown() override { fs::remove_all(dir); }

    fs::path SnapshotPath() const { return dir / "snapshot.vdb"; }
    fs::path WalPath() const      { return dir / "wal.log"; }

    static CollectionSchema Schema(IndexType type = IndexType::BruteForce) {
        return CollectionSchema{.name = "test", .dimension = kDim, .indexType = type};
    }

    static Vector V(std::uint64_t id, float a, float b) { return Vector(id, {a, b}); }

    // No automatic compaction or checkpoints: for tests about the log and replay,
    // where an automatic checkpoint would empty the log they want to check.
    static DurableOptions NoAuto() {
        return DurableOptions{.compactWhenDeletedPercent = 0, .checkpointEveryChanges = 0};
    }

    // Every live id with its values, sorted by id: an easy way to compare two states.
    static std::vector<std::pair<std::uint64_t, std::vector<float>>> State(const Collection& c) {
        std::vector<std::pair<std::uint64_t, std::vector<float>>> out;
        const auto& vectors = c.GetVectors();
        for (std::size_t slot = 0; slot < vectors.size(); ++slot)
            if (!c.IsDeleted(slot))
                out.emplace_back(vectors[slot].m_Id, vectors[slot].m_values);
        std::sort(out.begin(), out.end());
        return out;
    }

    std::vector<WalRecord> ReadWal() const {
        WalReader reader(WalPath().string(), kDim);
        std::vector<WalRecord> out;
        while (auto r = reader.Next())
            out.push_back(std::move(*r));
        return out;
    }
};

// ── Create / Open ───────────────────────────────────────────────────────────

TEST_F(DurableCollectionTest, CreateWritesSnapshotAndEmptyLog) {
    auto d = DurableCollection::Create(dir, Schema());
    EXPECT_TRUE(fs::exists(SnapshotPath()));
    EXPECT_TRUE(fs::exists(WalPath()));
    EXPECT_EQ(fs::file_size(WalPath()), 0u);
    EXPECT_EQ(d.Count(), 0u);
}

TEST_F(DurableCollectionTest, CreateKeepsTheSchema) {
    { auto d = DurableCollection::Create(dir, Schema(IndexType::Hnsw)); }
    auto d = DurableCollection::Open(dir);
    EXPECT_EQ(d.GetSchema().name, "test");
    EXPECT_EQ(d.GetDimension(), kDim);
    EXPECT_EQ(d.GetSchema().indexType, IndexType::Hnsw);
}

TEST_F(DurableCollectionTest, CreateTwiceThrows) {
    { auto d = DurableCollection::Create(dir, Schema()); d.AddVector(V(1, 1, 0)); }
    EXPECT_THROW(DurableCollection::Create(dir, Schema()), std::runtime_error);

    // The existing data was not overwritten.
    EXPECT_EQ(DurableCollection::Open(dir).Count(), 1u);
}

TEST_F(DurableCollectionTest, OpenMissingCollectionThrows) {
    EXPECT_THROW(DurableCollection::Open(dir), std::runtime_error);
}

// ── Replay: changes survive a crash without a checkpoint ────────────────────

TEST_F(DurableCollectionTest, AddsSurviveCrash) {
    {
        auto d = DurableCollection::Create(dir, Schema());
        d.AddVector(V(1, 1, 0));
        d.AddVector(V(2, 0, 1));
        d.AddVector(V(3, 1, 1));
    }   // crash
    auto d = DurableCollection::Open(dir);
    EXPECT_EQ(d.Count(), 3u);
    ASSERT_TRUE(d.GetVector(2).has_value());
    EXPECT_EQ(d.GetVector(2)->m_values, (std::vector<float>{0, 1}));
}

TEST_F(DurableCollectionTest, EveryOperationTypeReplays) {
    decltype(State(std::declval<const Collection&>())) before;
    {
        auto d = DurableCollection::Create(dir, Schema(), NoAuto());
        d.AddVector(V(1, 1, 0));
        d.AddVector(V(2, 0, 1));
        d.AddVector(V(3, 1, 1));
        d.Upsert(V(2, 5, 5));      // replace an existing one
        d.Upsert(V(4, 2, 2));      // upsert a new one
        d.RemoveVector(1);
        before = d.Read(State);
    }
    auto d = DurableCollection::Open(dir);
    EXPECT_EQ(d.Read(State), before);
    EXPECT_FALSE(d.GetVector(1).has_value());
    EXPECT_EQ(d.GetVector(2)->m_values, (std::vector<float>{5, 5}));
}

TEST_F(DurableCollectionTest, ReopenTwiceDoesNotApplyAnythingTwice) {
    { auto d = DurableCollection::Create(dir, Schema()); d.AddVector(V(1, 1, 0)); }
    { auto d = DurableCollection::Open(dir); d.AddVector(V(2, 0, 1)); }
    auto d = DurableCollection::Open(dir);   // replays Add 1 and Add 2: no duplicate error
    EXPECT_EQ(d.Count(), 2u);
}

TEST_F(DurableCollectionTest, RemovedIdCanBeAddedAgainAcrossCrash) {
    {
        auto d = DurableCollection::Create(dir, Schema(), NoAuto());
        d.AddVector(V(1, 1, 0));
        d.RemoveVector(1);
        d.AddVector(V(1, 0, 1));
    }
    auto d = DurableCollection::Open(dir);
    EXPECT_EQ(d.Count(), 1u);
    EXPECT_EQ(d.GetVector(1)->m_values, (std::vector<float>{0, 1}));
}

// ── Validate before logging: rejected changes leave no trace ────────────────

TEST_F(DurableCollectionTest, InvalidChangesThrowAndWriteNothing) {
    auto d = DurableCollection::Create(dir, Schema());
    d.AddVector(V(1, 1, 0));
    const auto walSize = fs::file_size(WalPath());

    EXPECT_THROW(d.AddVector(V(1, 0, 1)), std::invalid_argument);                    // duplicate id
    EXPECT_THROW(d.AddVector(Vector(2, {1.0f, 2.0f, 3.0f})), std::invalid_argument); // wrong dimension
    EXPECT_THROW(d.Upsert(Vector(1, {1.0f})), std::invalid_argument);                 // wrong dimension

    EXPECT_EQ(fs::file_size(WalPath()), walSize);
    EXPECT_EQ(d.Count(), 1u);
    EXPECT_EQ(d.GetVector(1)->m_values, (std::vector<float>{1, 0}));
}

TEST_F(DurableCollectionTest, RemovingMissingIdWritesNothing) {
    auto d = DurableCollection::Create(dir, Schema());
    d.AddVector(V(1, 1, 0));
    const auto walSize = fs::file_size(WalPath());

    d.RemoveVector(42);
    EXPECT_EQ(fs::file_size(WalPath()), walSize);
    EXPECT_EQ(d.Count(), 1u);
}

TEST_F(DurableCollectionTest, CollectionStillOpensAfterRejectedChange) {
    {
        auto d = DurableCollection::Create(dir, Schema());
        d.AddVector(V(1, 1, 0));
        EXPECT_THROW(d.AddVector(V(1, 0, 1)), std::invalid_argument);
    }
    EXPECT_NO_THROW(DurableCollection::Open(dir));
}

// ── Checkpoint ──────────────────────────────────────────────────────────────

TEST_F(DurableCollectionTest, CheckpointEmptiesLogAndKeepsData) {
    {
        auto d = DurableCollection::Create(dir, Schema());
        for (std::uint64_t id = 1; id <= 5; ++id)
            d.AddVector(V(id, static_cast<float>(id), 1));
        d.Checkpoint();
        EXPECT_EQ(fs::file_size(WalPath()), 0u);
        EXPECT_EQ(CollectionStorage::LoadSnapshot(SnapshotPath().string()).lastLsn, 5u);
    }
    auto d = DurableCollection::Open(dir);
    EXPECT_EQ(d.Count(), 5u);
}

TEST_F(DurableCollectionTest, SnapshotAndNewerLogRecordsCombine) {
    {
        auto d = DurableCollection::Create(dir, Schema(), NoAuto());
        for (std::uint64_t id = 1; id <= 5; ++id)
            d.AddVector(V(id, static_cast<float>(id), 1));
        d.Checkpoint();
        d.AddVector(V(6, 6, 1));
        d.Upsert(V(1, 9, 9));
        d.RemoveVector(2);
    }   // crash after the checkpoint
    auto d = DurableCollection::Open(dir);
    EXPECT_EQ(d.Count(), 5u);   // 1, 3, 4, 5, 6
    EXPECT_FALSE(d.GetVector(2).has_value());
    EXPECT_EQ(d.GetVector(1)->m_values, (std::vector<float>{9, 9}));
    ASSERT_TRUE(d.GetVector(6).has_value());
}

TEST_F(DurableCollectionTest, LsnsContinueAfterCheckpointAndReopen) {
    {
        auto d = DurableCollection::Create(dir, Schema());
        d.AddVector(V(1, 1, 0));   // LSN 1
        d.AddVector(V(2, 0, 1));   // LSN 2
        d.Checkpoint();
        d.AddVector(V(3, 1, 1));   // LSN 3
    }
    {
        auto d = DurableCollection::Open(dir);
        d.AddVector(V(4, 2, 2));   // LSN 4
    }
    const auto records = ReadWal();
    ASSERT_EQ(records.size(), 2u);
    EXPECT_EQ(records[0].lsn, 3u);
    EXPECT_EQ(records[1].lsn, 4u);
}

TEST_F(DurableCollectionTest, CrashBetweenSnapshotAndLogTruncation) {
    // The checkpoint wrote the new snapshot, then crashed before emptying the log.
    // Rebuild that state by hand: snapshot with lastLsn = 5, log still holding 1..5.
    {
        auto d = DurableCollection::Create(dir, Schema());
        for (std::uint64_t id = 1; id <= 5; ++id)
            d.AddVector(V(id, static_cast<float>(id), 1));
        d.Read([&](const Collection& c) { CollectionStorage::Save(c, SnapshotPath().string(), 5); });
    }
    ASSERT_EQ(ReadWal().size(), 5u);

    // Without the LSN skip, Open would apply Add 1..5 again: duplicate id.
    auto d = DurableCollection::Open(dir);
    EXPECT_EQ(d.Count(), 5u);

    // And numbering continues after the snapshot.
    d.AddVector(V(6, 6, 1));
    EXPECT_EQ(ReadWal().back().lsn, 6u);
}

TEST_F(DurableCollectionTest, CrashWhileWritingSnapshotLeavesTmpThatIsIgnored) {
    {
        auto d = DurableCollection::Create(dir, Schema());
        d.AddVector(V(1, 1, 0));
        d.AddVector(V(2, 0, 1));
    }
    // A checkpoint died in the middle of writing the new snapshot.
    { std::ofstream tmp(SnapshotPath().string() + ".tmp", std::ios::binary); tmp << "half a snapshot"; }

    auto d = DurableCollection::Open(dir);   // old snapshot + full log
    EXPECT_EQ(d.Count(), 2u);
}

TEST_F(DurableCollectionTest, CheckpointTwiceInARow) {
    auto d = DurableCollection::Create(dir, Schema());
    d.AddVector(V(1, 1, 0));
    d.Checkpoint();
    d.Checkpoint();
    d.AddVector(V(2, 0, 1));
    EXPECT_EQ(ReadWal().back().lsn, 2u);
    EXPECT_EQ(DurableCollection::Open(dir).Count(), 2u);
}

// ── Torn log tail ───────────────────────────────────────────────────────────

TEST_F(DurableCollectionTest, TornTailIsCutAndNewChangesAreKept) {
    {
        auto d = DurableCollection::Create(dir, Schema());
        d.AddVector(V(1, 1, 0));
        d.AddVector(V(2, 0, 1));
    }
    const auto goodSize = fs::file_size(WalPath());
    {   // the crash left the start of a third record
        std::ofstream out(WalPath(), std::ios::binary | std::ios::app);
        out.write("\x30\x00\x00\x00\x12\x34", 6);
    }

    {
        auto d = DurableCollection::Open(dir);
        EXPECT_EQ(d.Count(), 2u);
        EXPECT_EQ(fs::file_size(WalPath()), goodSize);   // garbage cut off
        d.AddVector(V(3, 1, 1));
    }
    auto d = DurableCollection::Open(dir);
    EXPECT_EQ(d.Count(), 3u);   // the record after the cut is readable
}

TEST_F(DurableCollectionTest, LogCutAtEveryByteOpensWithCompleteRecords) {
    {
        auto d = DurableCollection::Create(dir, Schema(), NoAuto());
        d.AddVector(V(1, 1, 0));
        d.Upsert(V(1, 2, 0));
        d.AddVector(V(2, 0, 1));
        d.RemoveVector(2);
    }
    ASSERT_GT(fs::file_size(WalPath()), 0u);
    std::string full;
    {
        std::ifstream in(WalPath(), std::ios::binary);
        full.assign(std::istreambuf_iterator<char>(in), {});
    }

    for (std::size_t cut = 0; cut <= full.size(); ++cut) {
        {
            std::ofstream out(WalPath(), std::ios::binary | std::ios::trunc);
            out.write(full.data(), static_cast<std::streamsize>(cut));
        }
        ASSERT_NO_THROW({
            auto d = DurableCollection::Open(dir, NoAuto());
            EXPECT_LE(d.Count(), 2u);
        }) << "cut at " << cut;
    }
}

// ── Auto-compaction and search ──────────────────────────────────────────────

TEST_F(DurableCollectionTest, AutoCompactionRunsAndStateSurvivesReopen) {
    decltype(State(std::declval<const Collection&>())) before;
    {
        auto d = DurableCollection::Create(dir, Schema());
        for (std::uint64_t id = 1; id <= 20; ++id)
            d.AddVector(V(id, static_cast<float>(id), 1));
        for (std::uint64_t id = 1; id <= 6; ++id)
            d.RemoveVector(id);

        // More than 20% deleted triggers Compact, so tombstones don't pile up.
        EXPECT_LE(d.Read([](const Collection& c) { return c.DeletedCount(); }) * 5, d.Read([](const Collection& c) { return c.SlotCount(); }));
        EXPECT_GT(d.Read([](const Collection& c) { return c.GetCompactionCount(); }), 0u);
        before = d.Read(State);
    }
    auto d = DurableCollection::Open(dir);
    EXPECT_EQ(d.Read(State), before);
}

TEST_F(DurableCollectionTest, CompactionHappensAtTheThreshold) {
    auto d = DurableCollection::Create(dir, Schema(),
                                       DurableOptions{.compactWhenDeletedPercent = 20, .checkpointEveryChanges = 0});
    for (std::uint64_t id = 1; id <= 10; ++id)
        d.AddVector(V(id, static_cast<float>(id), 1));

    d.RemoveVector(1);
    d.RemoveVector(2);                      // 2 of 10 = 20%: not MORE than 20%
    EXPECT_EQ(d.Read([](const Collection& c) { return c.GetCompactionCount(); }), 0u);
    EXPECT_EQ(d.Read([](const Collection& c) { return c.DeletedCount(); }), 2u);

    d.RemoveVector(3);                      // 30%: compact
    EXPECT_EQ(d.Read([](const Collection& c) { return c.GetCompactionCount(); }), 1u);
    EXPECT_EQ(d.Read([](const Collection& c) { return c.DeletedCount(); }), 0u);
    EXPECT_EQ(d.Read([](const Collection& c) { return c.SlotCount(); }), 7u);
}

TEST_F(DurableCollectionTest, UpsertTombstonesAlsoTriggerCompaction) {
    auto d = DurableCollection::Create(dir, Schema());
    for (std::uint64_t id = 1; id <= 10; ++id)
        d.AddVector(V(id, static_cast<float>(id), 1));
    for (std::uint64_t id = 1; id <= 4; ++id)
        d.Upsert(V(id, 0, static_cast<float>(id)));   // each replacement leaves a tombstone

    EXPECT_GT(d.Read([](const Collection& c) { return c.GetCompactionCount(); }), 0u);
    EXPECT_EQ(d.Count(), 10u);
    EXPECT_EQ(d.GetVector(4)->m_values, (std::vector<float>{0, 4}));
}

TEST_F(DurableCollectionTest, CompactionIsFollowedByCheckpoint) {
    auto d = DurableCollection::Create(dir, Schema(),
                                       DurableOptions{.compactWhenDeletedPercent = 20, .checkpointEveryChanges = 0});
    for (std::uint64_t id = 1; id <= 4; ++id)
        d.AddVector(V(id, static_cast<float>(id), 1));
    d.RemoveVector(1);                      // 25%: compact + checkpoint

    EXPECT_EQ(fs::file_size(WalPath()), 0u);
    const Snapshot snap = CollectionStorage::LoadSnapshot(SnapshotPath().string());
    EXPECT_EQ(snap.lastLsn, 5u);                       // 4 adds + 1 remove
    EXPECT_EQ(snap.collection.SlotCount(), 3u);        // saved already compacted
    EXPECT_EQ(snap.collection.DeletedCount(), 0u);
}

TEST_F(DurableCollectionTest, NoCompactionWhenTurnedOff) {
    auto d = DurableCollection::Create(dir, Schema(), NoAuto());
    for (std::uint64_t id = 1; id <= 4; ++id)
        d.AddVector(V(id, static_cast<float>(id), 1));
    for (std::uint64_t id = 1; id <= 3; ++id)
        d.RemoveVector(id);
    EXPECT_EQ(d.Read([](const Collection& c) { return c.GetCompactionCount(); }), 0u);
    EXPECT_EQ(d.Read([](const Collection& c) { return c.DeletedCount(); }), 3u);
}

// ── Automatic checkpoints ───────────────────────────────────────────────────

TEST_F(DurableCollectionTest, CheckpointRunsEveryNChanges) {
    auto d = DurableCollection::Create(dir, Schema(),
                                       DurableOptions{.compactWhenDeletedPercent = 0, .checkpointEveryChanges = 3});
    d.AddVector(V(1, 1, 0));
    d.AddVector(V(2, 0, 1));
    EXPECT_EQ(ReadWal().size(), 2u);

    d.AddVector(V(3, 1, 1));               // 3rd change: checkpoint
    EXPECT_EQ(fs::file_size(WalPath()), 0u);
    EXPECT_EQ(CollectionStorage::LoadSnapshot(SnapshotPath().string()).lastLsn, 3u);

    d.AddVector(V(4, 2, 2));               // counting starts again
    ASSERT_EQ(ReadWal().size(), 1u);
    EXPECT_EQ(ReadWal()[0].lsn, 4u);
}

TEST_F(DurableCollectionTest, ChangesBeforeReopenCountTowardTheNextCheckpoint) {
    const DurableOptions every3{.compactWhenDeletedPercent = 0, .checkpointEveryChanges = 3};
    {
        auto d = DurableCollection::Create(dir, Schema(), every3);
        d.AddVector(V(1, 1, 0));
        d.AddVector(V(2, 0, 1));
    }   // crash: 2 changes in the log, snapshot at LSN 0
    auto d = DurableCollection::Open(dir, every3);
    d.AddVector(V(3, 1, 1));               // 3 changes since the snapshot: checkpoint
    EXPECT_EQ(fs::file_size(WalPath()), 0u);
}

TEST_F(DurableCollectionTest, RejectedChangesDontCountTowardCheckpoint) {
    auto d = DurableCollection::Create(dir, Schema(),
                                       DurableOptions{.compactWhenDeletedPercent = 0, .checkpointEveryChanges = 2});
    d.AddVector(V(1, 1, 0));
    EXPECT_THROW(d.AddVector(V(1, 0, 1)), std::invalid_argument);
    d.RemoveVector(99);                     // nothing to remove: not a change
    EXPECT_EQ(ReadWal().size(), 1u);        // no checkpoint yet
}

TEST_F(DurableCollectionTest, StateSurvivesManyAutomaticCheckpointsAndCompactions) {
    const DurableOptions small{.compactWhenDeletedPercent = 20, .checkpointEveryChanges = 7};
    decltype(State(std::declval<const Collection&>())) before;
    {
        auto d = DurableCollection::Create(dir, Schema(), small);
        std::mt19937 rng(3);
        for (int step = 0; step < 300; ++step) {
            const std::uint64_t id = rng() % 40;
            switch (rng() % 3) {
                case 0: if (!d.Contains(id)) d.AddVector(V(id, float(step), 1)); break;
                case 1: d.Upsert(V(id, 1, float(step)));                                break;
                case 2: d.RemoveVector(id);                                             break;
            }
        }
        before = d.Read(State);
    }   // crash somewhere between checkpoints
    auto d = DurableCollection::Open(dir, small);
    EXPECT_EQ(d.Read(State), before);
}

TEST_F(DurableCollectionTest, HnswSearchIsTheSameAfterCrashAndAfterCheckpoint) {
    constexpr std::uint32_t kBigDim = 8;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto random = [&](std::uint64_t id) {
        std::vector<float> v(kBigDim);
        for (float& x : v) x = dist(rng);
        return Vector(id, std::move(v));
    };

    std::vector<Vector> queries;
    for (int i = 0; i < 5; ++i) queries.push_back(random(0));

    auto ids = [](const std::vector<SearchResult>& r) {
        std::vector<std::uint64_t> out;
        for (const auto& x : r) out.push_back(x.id);
        return out;
    };

    std::vector<std::vector<std::uint64_t>> expected;
    {
        auto d = DurableCollection::Create(
            dir, CollectionSchema{.dimension = kBigDim, .indexType = IndexType::Hnsw});
        for (std::uint64_t id = 1; id <= 200; ++id)
            d.AddVector(random(id));
        for (std::uint64_t id = 1; id <= 200; id += 10)
            d.RemoveVector(id);
    }   // crash

    // After a crash: the graph is rebuilt by replay, so the exact order may differ
    // from before. Check what must hold: full results, no deleted ids.
    {
        auto d = DurableCollection::Open(dir);
        EXPECT_EQ(d.Count(), 180u);
        for (const auto& q : queries) {
            const auto got = ids(d.Search(q, 10));
            EXPECT_EQ(got.size(), 10u);
            for (auto id : got) EXPECT_NE(id % 10, 1u) << "deleted id returned";
        }
        d.Checkpoint();
        for (const auto& q : queries)
            expected.push_back(ids(d.Search(q, 10)));
    }

    // After a checkpoint: the graph is loaded from the snapshot, so results are identical.
    auto d = DurableCollection::Open(dir);
    for (std::size_t i = 0; i < queries.size(); ++i)
        EXPECT_EQ(ids(d.Search(queries[i], 10)), expected[i]) << "query " << i;
}

// ── Memory limit ────────────────────────────────────────────────────────────

namespace {
    std::uint64_t OneSlot() {
        return DurableCollection::EstimateSlotBytes(Vector(1, {0.0f, 0.0f}),
                                                    CollectionSchema{.dimension = 2, .indexType = IndexType::BruteForce});
    }
}

TEST_F(DurableCollectionTest, MemoryEstimateGrowsWithDataAndMetadata) {
    const CollectionSchema bf = Schema();
    const CollectionSchema hnsw = Schema(IndexType::Hnsw);
    const Vector plain(1, {1.0f, 2.0f});
    const Vector tagged(1, {1.0f, 2.0f}, {{"title", std::string(1000, 'x')}});

    EXPECT_GT(DurableCollection::EstimateSlotBytes(tagged, bf), DurableCollection::EstimateSlotBytes(plain, bf) + 1000);
    EXPECT_GT(DurableCollection::EstimateSlotBytes(plain, hnsw), DurableCollection::EstimateSlotBytes(plain, bf));

    CollectionSchema sq8 = hnsw;
    sq8.hnsw.sq8 = true;                                    // keeps a second, small copy
    EXPECT_GT(DurableCollection::EstimateSlotBytes(plain, sq8), DurableCollection::EstimateSlotBytes(plain, hnsw));

    auto d = DurableCollection::Create(dir, bf, NoAuto());
    EXPECT_EQ(d.MemoryBytes(), 0u);
    d.AddVector(plain);
    EXPECT_EQ(d.MemoryBytes(), DurableCollection::EstimateSlotBytes(plain, bf));
}

TEST_F(DurableCollectionTest, NoLimitByDefault) {
    auto d = DurableCollection::Create(dir, Schema(), NoAuto());
    for (std::uint64_t id = 1; id <= 1000; ++id)
        d.AddVector(V(id, 1.0f, static_cast<float>(id)));
    EXPECT_EQ(d.Count(), 1000u);
}

TEST_F(DurableCollectionTest, AddOverTheLimitThrowsAndLogsNothing) {
    DurableOptions o = NoAuto();
    o.maxMemoryBytes = 3 * OneSlot();
    auto d = DurableCollection::Create(dir, Schema(), o);
    for (std::uint64_t id = 1; id <= 3; ++id)
        d.AddVector(V(id, 1.0f, static_cast<float>(id)));

    const auto walSize = fs::file_size(WalPath());
    EXPECT_THROW(d.AddVector(V(4, 1.0f, 4.0f)), std::length_error);
    EXPECT_THROW(d.Upsert(V(4, 1.0f, 4.0f)), std::length_error);
    EXPECT_EQ(fs::file_size(WalPath()), walSize);   // validate before log
    EXPECT_EQ(d.Count(), 3u);
}

TEST_F(DurableCollectionTest, RemoveIsAlwaysAllowedAndFreesRoomViaCompaction) {
    DurableOptions o = NoAuto();
    o.maxMemoryBytes = 3 * OneSlot();
    auto d = DurableCollection::Create(dir, Schema(), o);
    for (std::uint64_t id = 1; id <= 3; ++id)
        d.AddVector(V(id, 1.0f, static_cast<float>(id)));

    d.RemoveVector(2);                       // a tombstone: still uses memory
    EXPECT_EQ(d.MemoryBytes(), 3 * OneSlot());
    EXPECT_NO_THROW(d.AddVector(V(4, 1.0f, 4.0f)));   // compacts first, then fits
    EXPECT_EQ(d.Read([](const Collection& c) { return c.DeletedCount(); }), 0u);
    EXPECT_EQ(d.MemoryBytes(), 3 * OneSlot());
}

TEST_F(DurableCollectionTest, UpsertOfExistingIdNeedsRoomForTheNewCopy) {
    DurableOptions o = NoAuto();
    o.maxMemoryBytes = 2 * OneSlot();
    auto d = DurableCollection::Create(dir, Schema(), o);
    d.AddVector(V(1, 1.0f, 0.0f));
    d.AddVector(V(2, 0.0f, 1.0f));
    // Full, nothing to compact: the new copy has no room until the old one is gone.
    EXPECT_THROW(d.Upsert(V(1, 5.0f, 5.0f)), std::length_error);
    d.RemoveVector(2);
    EXPECT_NO_THROW(d.Upsert(V(1, 5.0f, 5.0f)));
    EXPECT_EQ(d.GetVector(1)->m_values, (std::vector<float>{5.0f, 5.0f}));
}

TEST_F(DurableCollectionTest, MemoryIsCountedAgainAfterReopen) {
    std::uint64_t before = 0;
    {
        auto d = DurableCollection::Create(dir, Schema(IndexType::Hnsw), NoAuto());
        for (std::uint64_t id = 1; id <= 20; ++id)
            d.AddVector(Vector(id, {1.0f, static_cast<float>(id)}, {{"n", static_cast<std::int64_t>(id)}}));
        d.RemoveVector(5);
        before = d.MemoryBytes();
    }   // crash: part of it comes back from the log
    auto d = DurableCollection::Open(dir, NoAuto());
    EXPECT_EQ(d.MemoryBytes(), before);
}

TEST_F(DurableCollectionTest, ReplayIgnoresTheLimit) {
    {
        auto d = DurableCollection::Create(dir, Schema(), NoAuto());
        for (std::uint64_t id = 1; id <= 10; ++id)
            d.AddVector(V(id, 1.0f, static_cast<float>(id)));
    }
    // A smaller limit later must not lose data that was already accepted.
    DurableOptions o = NoAuto();
    o.maxMemoryBytes = OneSlot();
    auto d = DurableCollection::Open(dir, o);
    EXPECT_EQ(d.Count(), 10u);
    EXPECT_THROW(d.AddVector(V(11, 1.0f, 11.0f)), std::length_error);
}

// ── Safe readers ────────────────────────────────────────────────────────────

TEST_F(DurableCollectionTest, GetVectorReturnsACopyThatStaysValid) {
    auto d = DurableCollection::Create(dir, Schema(), NoAuto());
    d.AddVector(V(1, 1.0f, 2.0f));

    const std::optional<Vector> copy = d.GetVector(1);
    ASSERT_TRUE(copy.has_value());

    d.Upsert(V(1, 9.0f, 9.0f));                    // replaces it in memory...
    d.RemoveVector(1);                             // ...and removes it

    EXPECT_EQ(copy->m_values, (std::vector<float>{1.0f, 2.0f}));   // ...the copy doesn't care
    EXPECT_FALSE(d.GetVector(1).has_value());      // deleted: empty
    EXPECT_FALSE(d.GetVector(42).has_value());     // unknown: empty
}

TEST_F(DurableCollectionTest, SimpleReadersMatchTheCollection) {
    auto d = DurableCollection::Create(dir, Schema(IndexType::Hnsw), NoAuto());
    d.AddVector(V(1, 1.0f, 0.0f));
    d.AddVector(V(2, 0.0f, 1.0f));
    d.RemoveVector(1);

    EXPECT_EQ(d.Count(), 1u);
    EXPECT_FALSE(d.Contains(1));
    EXPECT_TRUE(d.Contains(2));
    EXPECT_EQ(d.GetDimension(), kDim);
    EXPECT_EQ(d.GetSchema().indexType, IndexType::Hnsw);
    EXPECT_EQ(d.Read([](const Collection& c) { return c.SlotCount(); }), 2u);
    EXPECT_EQ(d.Read([](const Collection& c) { return c.DeletedCount(); }), 1u);
}

// ── Close ───────────────────────────────────────────────────────────────────

TEST_F(DurableCollectionTest, CloseTurnsEveryCallOff) {
    auto d = DurableCollection::Create(dir, Schema(), NoAuto());
    d.AddVector(V(1, 1.0f, 0.0f));
    d.Close();

    EXPECT_TRUE(d.IsClosed());
    EXPECT_THROW(d.AddVector(V(2, 0.0f, 1.0f)), std::logic_error);
    EXPECT_THROW(d.Upsert(V(1, 0.0f, 1.0f)), std::logic_error);
    EXPECT_THROW(d.RemoveVector(1), std::logic_error);
    EXPECT_THROW(d.Search(V(0, 1.0f, 0.0f), 1), std::logic_error);
    EXPECT_THROW(d.Count(), std::logic_error);
    EXPECT_THROW(d.GetVector(1), std::logic_error);
    EXPECT_THROW(d.Read([](const Collection& c) { return c.Count(); }), std::logic_error);
    EXPECT_THROW(d.Checkpoint(), std::logic_error);
    EXPECT_NO_THROW(d.MaintainIfDue());            // the background thread: just nothing to do
    EXPECT_NO_THROW(d.Close());                    // twice is fine
}

TEST_F(DurableCollectionTest, CloseLosesNothing) {
    {
        auto d = DurableCollection::Create(dir, Schema(), NoAuto());
        d.AddVector(V(1, 1.0f, 0.0f));
        d.AddVector(V(2, 0.0f, 1.0f));
        d.Close();                                 // no checkpoint: the log has both
    }
    EXPECT_EQ(DurableCollection::Open(dir).Count(), 2u);
}

TEST_F(DurableCollectionTest, CloseReleasesTheFilesSoTheFolderCanBeRenamed) {
    auto d = DurableCollection::Create(dir, Schema(), NoAuto());
    d.AddVector(V(1, 1.0f, 0.0f));
    d.Close();

    // What DropCollection does next. On Windows this fails while wal.log is open.
    const auto moved = fs::path(dir.string() + "_moved");
    fs::remove_all(moved);
    EXPECT_NO_THROW(fs::rename(dir, moved));
    fs::remove_all(moved);
}

// ── Readers don't wait for a writer's disk work ─────────────────────────────

TEST_F(DurableCollectionTest, SearchRunsWhileAWriterHoldsTheWriteLock) {
    DurableOptions o = NoAuto();
    o.checkpointEveryChanges = 1;                  // every write calls the callback
    auto d = DurableCollection::Create(dir, Schema(), o);
    d.AddVector(V(1, 1.0f, 0.0f));                 // no callback yet: checkpoints inline

    // The callback runs inside AddVector with the WRITE lock held, exactly the state
    // a writer is in while it waits for the disk. A search on another thread must
    // finish anyway. (With one lock for everything, it would wait forever: this
    // thread holds the lock and waits for the search.)
    std::promise<std::size_t> result;
    std::future<std::size_t>  found = result.get_future();
    std::thread searcher;
    bool finishedInTime = false;
    d.SetMaintenanceCallback([&] {
        searcher = std::thread([&] { result.set_value(d.Search(V(0, 1.0f, 0.0f), 5).size()); });
        // Wait at most 2 s, then return anyway: if the search is blocked, it can only
        // finish after this write lets go, and the test fails instead of hanging.
        finishedInTime = found.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    });

    d.AddVector(V(2, 0.0f, 1.0f));
    searcher.join();
    d.SetMaintenanceCallback({});
    EXPECT_TRUE(finishedInTime) << "the search was blocked by the writer";
    EXPECT_EQ(found.get(), 2u);                    // and the new vector was already visible
}

TEST_F(DurableCollectionTest, ManyReadersAndOneSyncingWriter) {
    // SyncMode::Always: every write really waits for the disk.
    auto d = DurableCollection::Create(dir, Schema(IndexType::Hnsw), DurableOptions{.checkpointEveryChanges = 20});
    for (std::uint64_t id = 1; id <= 50; ++id)
        d.AddVector(V(id, 1.0f, static_cast<float>(id)));

    std::atomic<bool> stop {false};
    std::atomic<int>  failures {0};
    std::atomic<int>  searches {0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&] {
            try {
                while (!stop) {
                    const auto results = d.Search(V(0, 1.0f, 3.0f), 5);
                    for (const auto& r : results)                // a correct copy, or nothing
                        if (const auto v = d.GetVector(r.id); v && v->m_Id != r.id) ++failures;
                    if (results.empty()) ++failures;
                    ++searches;
                }
            }
            catch (...) { ++failures; }
        });
    }
    for (std::uint64_t id = 51; id <= 150; ++id) {
        d.AddVector(V(id, 1.0f, static_cast<float>(id)));
        if (id % 4 == 0) d.RemoveVector(id - 40);
        if (id % 5 == 0) d.Upsert(V(id - 30, 2.0f, static_cast<float>(id)));
    }
    stop = true;
    for (auto& r : readers) r.join();

    EXPECT_EQ(failures.load(), 0);
    EXPECT_GT(searches.load(), 0);
    const auto live = d.Count();
    d.Close();
    EXPECT_EQ(DurableCollection::Open(dir).Count(), live);
}
