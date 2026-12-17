// Searching through the collection, which owns and maintains its index.
// Every test runs once per index type, so both must keep the same contract.
#include <gtest/gtest.h>
#include <cstdint>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "vortex/core/collection.hpp"
#include "vortex/storage/collection_storage.hpp"

using namespace vortex::core;
using vortex::index::IndexType;
using vortex::index::MetricType;
using vortex::storage::CollectionStorage;

static_assert(!std::is_copy_constructible_v<Collection>, "copying would duplicate the whole index");
static_assert(!std::is_copy_assignable_v<Collection>);
// Not nothrow: MSVC's unordered_map move constructor isn't noexcept. That's fine:
// Collection can't be copied, so std::vector moves it when it grows anyway.
static_assert(std::is_move_constructible_v<Collection>);
static_assert(std::is_move_assignable_v<Collection>);

namespace {
    std::vector<float> RandomValues(int dimension, std::mt19937& rng) {
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> values(dimension);
        for (float& x : values) x = dist(rng);
        return values;
    }

    std::string Name(const testing::TestParamInfo<IndexType>& info) {
        return info.param == IndexType::Hnsw ? "Hnsw" : "BruteForce";
    }
}

class CollectionSearchTest : public ::testing::TestWithParam<IndexType> {
    protected:
        Collection Make(std::uint32_t dimension = 2) const {
            return Collection(CollectionSchema{.dimension = dimension, .indexType = GetParam()});
        }

        static Collection ThreeVectors(Collection c) {
            c.AddVector(Vector(1, {1.0f, 0.0f}));
            c.AddVector(Vector(2, {0.0f, 1.0f}));
            c.AddVector(Vector(3, {1.0f, 1.0f}));
            return c;
        }

        static std::uint64_t Top(const Collection& c, std::vector<float> query) {
            auto results = c.Search(Vector(0, std::move(query)), 1);
            EXPECT_EQ(results.size(), 1u);
            return results.empty() ? 0 : results[0].id;
        }
};

TEST_P(CollectionSearchTest, EmptyCollectionReturnsNothing) {
    Collection c = Make();
    EXPECT_TRUE(c.Search(Vector(0, {1.0f, 0.0f}), 5).empty());
}

TEST_P(CollectionSearchTest, VectorIsSearchableRightAfterAdd) {
    Collection c = Make();
    c.AddVector(Vector(7, {1.0f, 0.0f}));
    EXPECT_EQ(Top(c, {1.0f, 0.0f}), 7u);   // no Build call anywhere

    c.AddVector(Vector(8, {0.0f, 1.0f}));
    EXPECT_EQ(Top(c, {0.0f, 1.0f}), 8u);
}

TEST_P(CollectionSearchTest, RemovedVectorIsNotReturned) {
    Collection c = ThreeVectors(Make());
    ASSERT_TRUE(c.RemoveVector(1));

    auto results = c.Search(Vector(0, {1.0f, 0.0f}), 10);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].id, 3u);
    for (const auto& r : results) EXPECT_NE(r.id, 1u);
}

TEST_P(CollectionSearchTest, UpsertedVectorIsFoundWithNewValues) {
    Collection c = ThreeVectors(Make());
    c.Upsert(Vector(1, {-1.0f, 0.0f}));   // id 1 now points the other way

    EXPECT_EQ(Top(c, {-1.0f, 0.0f}), 1u);

    auto results = c.Search(Vector(0, {1.0f, 0.0f}), 10);
    ASSERT_EQ(results.size(), 3u);          // the old copy of id 1 is a tombstone
    EXPECT_EQ(results[0].id, 3u);
    EXPECT_EQ(results[2].id, 1u);
}

TEST_P(CollectionSearchTest, SearchWorksAfterCompact) {
    Collection c = ThreeVectors(Make());
    c.RemoveVector(1);
    c.Compact();                            // slots renumbered; the index is rebuilt

    EXPECT_NO_THROW(c.Search(Vector(0, {1.0f, 0.0f}), 1));
    EXPECT_EQ(Top(c, {1.0f, 0.0f}), 3u);
    EXPECT_EQ(Top(c, {0.0f, 1.0f}), 2u);

    c.AddVector(Vector(4, {1.0f, -1.0f}));  // adding after a compact still works
    EXPECT_EQ(Top(c, {1.0f, -1.0f}), 4u);
}

TEST_P(CollectionSearchTest, SearchWorksAfterMove) {
    Collection a = ThreeVectors(Make());

    Collection b = std::move(a);            // move constructor
    EXPECT_EQ(Top(b, {1.0f, 0.0f}), 1u);

    Collection c = Make();
    c = std::move(b);                       // move assignment
    EXPECT_EQ(Top(c, {0.0f, 1.0f}), 2u);

    c.AddVector(Vector(4, {-1.0f, 0.0f}));  // the moved index keeps growing
    EXPECT_EQ(Top(c, {-1.0f, 0.0f}), 4u);
}

TEST_P(CollectionSearchTest, SearchWorksAfterSaveAndLoad) {
    const auto path = std::filesystem::temp_directory_path() /
                      ("vortex_search_" + Name({GetParam(), 0}) + ".vdb");

    Collection original = ThreeVectors(Make());
    original.RemoveVector(2);
    CollectionStorage::Save(original, path.string());

    Collection loaded = CollectionStorage::Load(path.string());
    std::filesystem::remove(path);

    EXPECT_EQ(loaded.GetSchema().indexType, GetParam());
    EXPECT_EQ(Top(loaded, {1.0f, 0.0f}), 1u);
    EXPECT_EQ(loaded.Search(Vector(0, {0.0f, 1.0f}), 10).size(), 2u);   // id 2 stays deleted
}

TEST_P(CollectionSearchTest, WrongQueryDimensionThrows) {
    Collection c = ThreeVectors(Make());
    EXPECT_THROW(c.Search(Vector(0, {1.0f, 0.0f, 0.0f}), 1), std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(AllIndexTypes, CollectionSearchTest,
                         ::testing::Values(IndexType::Hnsw, IndexType::BruteForce), Name);

// Recall: the HNSW graph built one AddVector at a time must be as good as a batch build.
TEST(CollectionSearchRecallTest, IncrementalHnswMatchesBruteForce) {
    constexpr int kDim = 16;
    constexpr int kCount = 1000;
    constexpr int kQueries = 100;
    constexpr std::size_t kTopK = 10;

    Collection hnsw (CollectionSchema{.dimension = kDim, .indexType = IndexType::Hnsw});
    Collection exact(CollectionSchema{.dimension = kDim, .indexType = IndexType::BruteForce});

    std::mt19937 rng(1234);
    for (int id = 1; id <= kCount; ++id) {
        Vector v(id, RandomValues(kDim, rng));
        exact.AddVector(v);
        hnsw.AddVector(std::move(v));
    }

    std::size_t found = 0;
    for (int q = 0; q < kQueries; ++q) {
        const Vector query(0, RandomValues(kDim, rng));
        std::set<std::uint64_t> truth;
        for (const auto& r : exact.Search(query, kTopK)) truth.insert(r.id);
        for (const auto& r : hnsw.Search(query, kTopK))  found += truth.count(r.id);
    }

    const double recall = static_cast<double>(found) / (kQueries * kTopK);
    EXPECT_GE(recall, 0.95) << "recall@" << kTopK << " = " << recall;
}
