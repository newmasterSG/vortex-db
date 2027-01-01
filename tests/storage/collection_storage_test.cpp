#include <gtest/gtest.h>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>
#include <stdexcept>
#include <string>
#include "vortex/storage/binary_io.hpp"
#include "vortex/storage/collection_storage.hpp"

namespace fs = std::filesystem;
using namespace vortex::core;
using namespace vortex::storage;

class CollectionStorageTest : public ::testing::Test {
protected:
    fs::path path;

    void SetUp() override {
        // Unique name per test, e.g. "vortex_CollectionStorageTest_RoundTrip.vdb"
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path = fs::temp_directory_path() /
               (std::string("vortex_") + info->test_suite_name() + "_" + info->name() + ".vdb");
        fs::remove(path);
    }

    void TearDown() override {
        fs::remove(path);
    }

    // Index type stored as uint8. BruteForce is used for hand-written files
    // because its index payload is empty, so the section is always 9 bytes.
    static constexpr std::uint8_t kBruteForce = 1;

    // The format version this build writes. It also reads version 3.
    static constexpr std::uint32_t kVersion = 4;

    // Helper to hand-craft a file header (for corruption tests).
    // `version` can be anything, to test rejection; from 4 on there is an sq8 flag.
    void WriteHeader(const char (&magic)[5], std::uint32_t version,
                     std::uint32_t dimension, std::uint64_t count,
                     std::uint8_t metric = 0, std::uint8_t indexType = kBruteForce,
                     std::uint64_t lastLsn = 0, std::uint8_t sq8 = 0) {
        std::ofstream out(path, std::ios::binary);
        io::writeArray(out, magic, 4);
        io::writePod(out, version);
        io::writePod(out, lastLsn);

        io::writeString(out, "test", 100);        // name
        io::writePod(out, dimension);
        io::writePod(out, metric);
        io::writePod(out, indexType);
        io::writePod(out, std::uint64_t{16});     // hnsw.M
        io::writePod(out, std::uint64_t{200});    // hnsw.efConstruction
        io::writePod(out, std::uint64_t{50});     // hnsw.efSearch
        if (version >= 4)
            io::writePod(out, sq8);
        io::writePod(out, count);
    }

    // Appends the index section that ends every file: [u8 type][u64 length][payload].
    void AppendIndexSection(std::uint8_t type = kBruteForce, std::uint64_t length = 0,
                            const std::string& payload = "") {
        std::ofstream out(path, std::ios::binary | std::ios::app);
        io::writePod(out, type);
        io::writePod(out, length);
        out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }

    // Appends one slot of a dimension-1 collection: [u8 deleted][u64 id][float][u32 no metadata].
    void AppendSlot(std::uint8_t deletedFlag, std::uint64_t id, float value = 1.0f) {
        std::ofstream out(path, std::ios::binary | std::ios::app);
        io::writePod(out, deletedFlag);
        io::writePod(out, id);
        io::writePod(out, value);
        io::writePod(out, std::uint32_t{0});
    }
};

// Helper to compare two collections fully (ids, values and metadata, in order).
// Only for collections without tombstones: it compares slot by slot.
static void ExpectSameVectors(const Collection& a, const Collection& b) {
    ASSERT_EQ(a.Count(), b.Count());
    ASSERT_EQ(a.GetDimension(), b.GetDimension());

    const auto& va = a.GetVectors();
    const auto& vb = b.GetVectors();
    ASSERT_EQ(va.size(), vb.size());
    for (std::size_t i = 0; i < va.size(); ++i) {
        SCOPED_TRACE("vector index " + std::to_string(i));   // shown if a check below fails
        EXPECT_EQ(va[i].m_Id, vb[i].m_Id);
        EXPECT_EQ(va[i].m_values, vb[i].m_values);
        EXPECT_EQ(va[i].m_metadata, vb[i].m_metadata);
    }
}

// ---------------------------------------------------------------------------
// Happy path
// ---------------------------------------------------------------------------
TEST_F(CollectionStorageTest, RoundTripPreservesAllVectors) {
    Collection original(CollectionSchema{.dimension = 3});
    original.AddVector(Vector(1, {1.0f, 2.0f, 3.0f}));
    original.AddVector(Vector(2, {4.0f, 5.0f, 6.0f}));
    original.AddVector(Vector(42, {-1.5f, 0.0f, 1e10f}));

    CollectionStorage::Save(original, path.string());
    const Collection loaded = CollectionStorage::Load(path.string());

    ExpectSameVectors(original, loaded);
}

TEST_F(CollectionStorageTest, RoundTripEmptyCollection) {
    Collection original(CollectionSchema{.dimension = 4});

    CollectionStorage::Save(original, path.string());
    const Collection loaded = CollectionStorage::Load(path.string());

    EXPECT_EQ(loaded.Count(), 0u);
    EXPECT_EQ(loaded.GetDimension(), 4u);
}

TEST_F(CollectionStorageTest, RoundTripPreservesSchema) {
    Collection original(CollectionSchema{
        .name = "docs",
        .dimension = 2,
        .metric = vortex::index::MetricType::DotProduct,
        .indexType = vortex::index::IndexType::BruteForce,   // not the default, so it must really be saved
        .hnsw = {.M = 24, .efConstruction = 300, .efSearch = 80, .sq8 = true},
    });

    CollectionStorage::Save(original, path.string());
    const Collection loaded = CollectionStorage::Load(path.string());

    const CollectionSchema& s = loaded.GetSchema();
    EXPECT_EQ(s.name, "docs");
    EXPECT_EQ(s.dimension, 2u);
    EXPECT_EQ(s.metric, vortex::index::MetricType::DotProduct);
    EXPECT_EQ(s.indexType, vortex::index::IndexType::BruteForce);
    EXPECT_EQ(s.hnsw.M, 24u);
    EXPECT_EQ(s.hnsw.efConstruction, 300u);
    EXPECT_EQ(s.hnsw.efSearch, 80u);
    EXPECT_TRUE(s.hnsw.sq8);
}

TEST_F(CollectionStorageTest, RoundTripPreservesMetadata) {
    Collection original(CollectionSchema{.dimension = 2});
    original.AddVector(Vector(1, {1.0f, 0.0f}, {
        {"title",    std::string("pasta")},
        {"year",     std::int64_t{2024}},
        {"rating",   4.5},
        {"public",   true},
    }));
    original.AddVector(Vector(2, {0.0f, 1.0f}));   // no metadata

    CollectionStorage::Save(original, path.string());
    ExpectSameVectors(original, CollectionStorage::Load(path.string()));
}

TEST_F(CollectionStorageTest, RoundTripPreservesLargeIds) {
    constexpr std::uint64_t big = 1ull << 40;   // does not fit in 32 bits
    Collection original(CollectionSchema{.dimension = 1});
    original.AddVector(Vector(big, {1.0f}));

    CollectionStorage::Save(original, path.string());
    const Collection loaded = CollectionStorage::Load(path.string());
    ASSERT_NE(loaded.GetVector(big), nullptr);
}

TEST_F(CollectionStorageTest, DeletedSlotsSurviveSaveAndLoad) {
    // Every slot is saved, deleted ones too, so slot numbers stay the same
    // and a saved HNSW graph still points at the right vectors.
    Collection original(CollectionSchema{.dimension = 2});
    original.AddVector(Vector(1, {1.0f, 1.0f}));   // slot 0
    original.AddVector(Vector(2, {2.0f, 2.0f}));   // slot 1
    original.AddVector(Vector(3, {3.0f, 3.0f}));   // slot 2
    original.RemoveVector(2);                       // slot 1 deleted
    original.Upsert(Vector(3, {9.0f, 9.0f}));       // slot 2 deleted, new id 3 in slot 3

    CollectionStorage::Save(original, path.string());
    const Collection loaded = CollectionStorage::Load(path.string());

    EXPECT_EQ(loaded.SlotCount(), 4u);
    EXPECT_EQ(loaded.Count(), 2u);
    EXPECT_EQ(loaded.DeletedCount(), 2u);
    for (std::size_t slot = 0; slot < original.SlotCount(); ++slot)
        EXPECT_EQ(loaded.IsDeleted(slot), original.IsDeleted(slot)) << "slot " << slot;

    EXPECT_EQ(loaded.GetVector(2), nullptr);        // deleted ids stay deleted
    ASSERT_NE(loaded.GetVector(3), nullptr);
    EXPECT_FLOAT_EQ(loaded.GetVector(3)->GetValue(0), 9.0f);   // the live copy, not the old one
    EXPECT_EQ(loaded.GetVectors()[3].m_Id, 3u);
}

TEST_F(CollectionStorageTest, CompactAfterLoadDropsDeletedSlots) {
    Collection original(CollectionSchema{.dimension = 2});
    original.AddVector(Vector(1, {1.0f, 1.0f}));
    original.AddVector(Vector(2, {2.0f, 2.0f}));
    original.RemoveVector(1);
    CollectionStorage::Save(original, path.string());

    Collection loaded = CollectionStorage::Load(path.string());
    loaded.Compact();

    EXPECT_EQ(loaded.SlotCount(), 1u);
    EXPECT_EQ(loaded.DeletedCount(), 0u);
    ASSERT_NE(loaded.GetVector(2), nullptr);
}

TEST_F(CollectionStorageTest, LoadedDeletedIdCanBeAddedAgain) {
    Collection original(CollectionSchema{.dimension = 2});
    original.AddVector(Vector(1, {1.0f, 1.0f}));
    original.RemoveVector(1);
    CollectionStorage::Save(original, path.string());

    Collection loaded = CollectionStorage::Load(path.string());
    EXPECT_FALSE(loaded.Contains(1));
    EXPECT_NO_THROW(loaded.AddVector(Vector(1, {5.0f, 5.0f})));
    EXPECT_FLOAT_EQ(loaded.GetVector(1)->GetValue(0), 5.0f);
}

TEST_F(CollectionStorageTest, SaveOverwritesExistingFile) {
    Collection big(CollectionSchema{.dimension = 2});
    big.AddVector(Vector(1, {1.0f, 1.0f}));
    big.AddVector(Vector(2, {2.0f, 2.0f}));
    CollectionStorage::Save(big, path.string());

    Collection small(CollectionSchema{.dimension = 2});
    small.AddVector(Vector(9, {9.0f, 9.0f}));
    CollectionStorage::Save(small, path.string());

    ExpectSameVectors(small, CollectionStorage::Load(path.string()));
}

TEST_F(CollectionStorageTest, FileSizeMatchesFormat) {
    // BruteForce: its index payload is empty, so the size doesn't depend on a graph.
    Collection c(CollectionSchema{.dimension = 3, .indexType = vortex::index::IndexType::BruteForce});
    c.AddVector(Vector(1, {1.0f, 2.0f, 3.0f}));
    c.AddVector(Vector(2, {4.0f, 5.0f, 6.0f}));
    CollectionStorage::Save(c, path.string());

    // header: magic(4) + version(4) + lastLsn(8)
    //       + schema: name length(4) + name(0) + dimension(4) + metric(1) + index type(1)
    //                 + 3 x hnsw(8) + sq8(1)                       = 35
    //       + count(8)                                             -> 59
    // slot: deleted flag(1) + id(8) + 3 floats(12) + metadata count(4) = 25, two of them = 50
    // index section: type(1) + length(8) + empty payload                = 9
    EXPECT_EQ(fs::file_size(path), 59u + 50u + 9u);
}

// ---------------------------------------------------------------------------
// Snapshot LSN
// ---------------------------------------------------------------------------
TEST_F(CollectionStorageTest, LastLsnDefaultsToZero) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 2.0f}));
    CollectionStorage::Save(c, path.string());

    const Snapshot snap = CollectionStorage::LoadSnapshot(path.string());
    EXPECT_EQ(snap.lastLsn, 0u);
    EXPECT_EQ(snap.collection.Count(), 1u);
}

TEST_F(CollectionStorageTest, LastLsnRoundTrips) {
    const std::uint64_t lsn = (std::uint64_t{1} << 40) + 123;   // more than 32 bits
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 2.0f}));
    c.AddVector(Vector(2, {3.0f, 4.0f}));
    CollectionStorage::Save(c, path.string(), lsn);

    const Snapshot snap = CollectionStorage::LoadSnapshot(path.string());
    EXPECT_EQ(snap.lastLsn, lsn);
    EXPECT_EQ(snap.collection.Count(), 2u);
    ASSERT_NE(snap.collection.GetVector(2), nullptr);
    EXPECT_EQ(snap.collection.GetVector(2)->m_values, (std::vector<float>{3.0f, 4.0f}));
}

TEST_F(CollectionStorageTest, SavingAgainReplacesLastLsn) {
    Collection c(CollectionSchema{.dimension = 2});
    CollectionStorage::Save(c, path.string(), 10);
    CollectionStorage::Save(c, path.string(), 25);
    EXPECT_EQ(CollectionStorage::LoadSnapshot(path.string()).lastLsn, 25u);
}

TEST_F(CollectionStorageTest, HandWrittenLastLsnIsRead) {
    WriteHeader("VRTX", kVersion, 2, 0, /*metric*/ 0, kBruteForce, /*lastLsn*/ 77);
    AppendIndexSection();
    EXPECT_EQ(CollectionStorage::LoadSnapshot(path.string()).lastLsn, 77u);
}

TEST_F(CollectionStorageTest, SaveLeavesNoTempFile) {
    Collection c(CollectionSchema{.dimension = 2});
    CollectionStorage::Save(c, path.string(), 1);
    CollectionStorage::Save(c, path.string(), 2);
    EXPECT_TRUE(fs::exists(path));
    EXPECT_FALSE(fs::exists(path.string() + ".tmp"));
}

TEST_F(CollectionStorageTest, LeftoverTempFileIsIgnoredByLoad) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 2.0f}));
    CollectionStorage::Save(c, path.string(), 5);

    { std::ofstream junk(path.string() + ".tmp", std::ios::binary); junk << "half-written junk"; }

    const Snapshot snap = CollectionStorage::LoadSnapshot(path.string());
    EXPECT_EQ(snap.lastLsn, 5u);
    EXPECT_EQ(snap.collection.Count(), 1u);
    fs::remove(path.string() + ".tmp");
}

// ---------------------------------------------------------------------------
// Error cases
// ---------------------------------------------------------------------------
TEST_F(CollectionStorageTest, LoadThrowsWhenFileMissing) {
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, SaveThrowsWhenPathIsDirectory) {
    fs::create_directory(path);
    EXPECT_THROW(CollectionStorage::Save(Collection(CollectionSchema{.dimension = 2}), path.string()), std::runtime_error);
    fs::remove(path);
}

TEST_F(CollectionStorageTest, LoadThrowsOnWrongMagic) {
    WriteHeader("NOPE", 1, 2, 0);
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsOnUnsupportedVersion) {
    WriteHeader("VRTX", 999, 2, 0);
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadRejectsOlderVersions) {
    for (std::uint32_t old = 1; old < 3; ++old) {
        SCOPED_TRACE("version " + std::to_string(old));
        WriteHeader("VRTX", old, 2, 0);
        EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
    }
}

TEST_F(CollectionStorageTest, Version3StillLoads) {
    WriteHeader("VRTX", 3, 1, 1);
    AppendSlot(0, 7, 2.5f);
    AppendIndexSection();
    const Collection c = CollectionStorage::Load(path.string());
    ASSERT_NE(c.GetVector(7), nullptr);
    EXPECT_FLOAT_EQ(c.GetVector(7)->GetValue(0), 2.5f);
    EXPECT_FALSE(c.GetSchema().hnsw.sq8);         // didn't exist yet: off
}

TEST_F(CollectionStorageTest, LoadThrowsOnInvalidSq8Flag) {
    WriteHeader("VRTX", kVersion, 2, 0, /*metric*/ 0, kBruteForce, /*lastLsn*/ 0, /*sq8*/ 2);
    AppendIndexSection();
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, ValidHandWrittenHeaderLoads) {
    // Guards the helper itself: the corruption tests below are only meaningful
    // if an otherwise-valid header from WriteHeader does load.
    WriteHeader("VRTX", kVersion, 2, 0);
    AppendIndexSection();
    const Collection loaded = CollectionStorage::Load(path.string());
    EXPECT_EQ(loaded.GetSchema().name, "test");
    EXPECT_EQ(loaded.GetDimension(), 2u);
}

TEST_F(CollectionStorageTest, LoadThrowsOnZeroDimension) {
    WriteHeader("VRTX", kVersion, 0, 0);
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsOnHugeDimension) {
    WriteHeader("VRTX", kVersion, 1u << 30, 1);
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsOnUnknownMetric) {
    WriteHeader("VRTX", kVersion, 2, 0, /*metric*/ 42);
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsOnUnknownIndexType) {
    WriteHeader("VRTX", kVersion, 2, 0, /*metric*/ 0, /*indexType*/ 42);
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsOnHugeCount) {
    WriteHeader("VRTX", kVersion, 2, 1'000'000'000'000ull);
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsWhenVectorsAreMissing) {
    WriteHeader("VRTX", kVersion, 2, 3);   // header promises 3 vectors, body is empty
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsOnDuplicateIdInFile) {
    WriteHeader("VRTX", kVersion, 1, 2);
    AppendSlot(0, 5);
    AppendSlot(0, 5);                      // two live slots with the same id
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, DeletedCopyMaySharePreviousId) {
    // What Upsert leaves behind: the old copy (deleted), then the new one (live).
    WriteHeader("VRTX", kVersion, 1, 2);
    AppendSlot(1, 5, 1.0f);
    AppendSlot(0, 5, 2.0f);
    AppendIndexSection();

    const Collection loaded = CollectionStorage::Load(path.string());
    EXPECT_EQ(loaded.Count(), 1u);
    ASSERT_NE(loaded.GetVector(5), nullptr);
    EXPECT_FLOAT_EQ(loaded.GetVector(5)->GetValue(0), 2.0f);
}

TEST_F(CollectionStorageTest, DeletedCopyAfterLiveOneDoesNotHideIt) {
    // Reverse order: a deleted slot must never touch the id -> slot map.
    WriteHeader("VRTX", kVersion, 1, 2);
    AppendSlot(0, 5, 2.0f);
    AppendSlot(1, 5, 1.0f);
    AppendIndexSection();

    const Collection loaded = CollectionStorage::Load(path.string());
    ASSERT_NE(loaded.GetVector(5), nullptr);
    EXPECT_FLOAT_EQ(loaded.GetVector(5)->GetValue(0), 2.0f);
    EXPECT_TRUE(loaded.IsDeleted(1));
}

TEST_F(CollectionStorageTest, LoadThrowsOnInvalidDeletedFlag) {
    WriteHeader("VRTX", kVersion, 1, 1);
    AppendSlot(2, 5);                      // only 0 and 1 are valid
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsWhenIndexSectionIsMissing) {
    WriteHeader("VRTX", kVersion, 1, 1);
    AppendSlot(0, 5);                      // file ends right after the vectors
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsWhenIndexTypeDoesNotMatchSchema) {
    WriteHeader("VRTX", kVersion, 2, 0, /*metric*/ 0, kBruteForce);
    AppendIndexSection(/*type: Hnsw*/ 0);  // schema says BruteForce, section says HNSW
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsWhenIndexLengthIsWrong) {
    WriteHeader("VRTX", kVersion, 2, 0);
    AppendIndexSection(kBruteForce, /*length*/ 5);   // payload is really 0 bytes
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, LoadThrowsOnBytesAfterIndexSection) {
    WriteHeader("VRTX", kVersion, 2, 0);
    AppendIndexSection();
    std::ofstream(path, std::ios::binary | std::ios::app) << "junk";
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}

TEST_F(CollectionStorageTest, HnswGraphIsLoadedNotRebuilt) {
    // Same graph after loading means identical results, not just similar ones.
    Collection original(CollectionSchema{.dimension = 8});   // HNSW by default
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto random = [&] {
        std::vector<float> v(8);
        for (float& x : v) x = dist(rng);
        return v;
    };
    for (std::uint64_t id = 1; id <= 500; ++id) original.AddVector(Vector(id, random()));
    for (std::uint64_t id = 2; id <= 500; id += 7) original.RemoveVector(id);   // some tombstones too

    CollectionStorage::Save(original, path.string());
    const Collection loaded = CollectionStorage::Load(path.string());

    for (int q = 0; q < 20; ++q) {
        const Vector query(0, random());
        const auto before = original.Search(query, 10);
        const auto after  = loaded.Search(query, 10);
        ASSERT_EQ(before.size(), after.size());
        for (std::size_t i = 0; i < before.size(); ++i) {
            EXPECT_EQ(before[i].id, after[i].id);
            EXPECT_EQ(before[i].score, after[i].score);
        }
    }
}

TEST_F(CollectionStorageTest, LoadThrowsOnEmptyFile) {
    std::ofstream(path, std::ios::binary).close();
    EXPECT_THROW(CollectionStorage::Load(path.string()), std::runtime_error);
}
