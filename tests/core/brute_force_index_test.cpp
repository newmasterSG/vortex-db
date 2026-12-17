#include <gtest/gtest.h>
#include <stdexcept>
#include <utility>
#include "vortex/core/collection.hpp"
#include "vortex/index/brute_force_index.hpp"

using namespace vortex::core;
using vortex::index::BruteForceIndex;
using vortex::index::MetricType;

class BruteForceIndexTest : public ::testing::Test {
    protected:
        Collection collection {CollectionSchema{.dimension = 2}};
        BruteForceIndex index {MetricType::Cosine};

        void SetUp() override {
            collection.AddVector(Vector(1, {1.0f, 0.0f}));
            collection.AddVector(Vector(2, {0.0f, 1.0f}));
            collection.AddVector(Vector(3, {1.0f, 1.0f}));
            index.Build(collection);
        }
};

TEST_F(BruteForceIndexTest, SearchReturnsBestMatchFirst) {
    auto results = index.Search(collection, Vector(0, {1.f, 0.1f}), 2);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].id, 1);   // closest to (1, 0)
    EXPECT_EQ(results[1].id, 3);   // (1, 1) is next
    EXPECT_GE(results[0].score, results[1].score);
}

TEST_F(BruteForceIndexTest, SearchWithTopKZeroReturnsEmpty) {
    EXPECT_TRUE(index.Search(collection, Vector(0, {1.0f, 0.0f}), 0).empty());
}

TEST_F(BruteForceIndexTest, SearchWithZeroQueryThrows) {
    EXPECT_THROW(index.Search(collection, Vector(0, {0.0f, 0.0f}), 1), std::invalid_argument);
}

TEST_F(BruteForceIndexTest, SearchTopKGreaterThanSizeReturnsAll) {
    auto results = index.Search(collection, Vector(0, {1.0f, 0.0f}), 100);
    EXPECT_EQ(results.size(), 3u);
}

TEST_F(BruteForceIndexTest, SearchWrongDimensionThrows) {
    EXPECT_THROW(index.Search(collection, Vector(0, {1.0f, 0.0f, 0.0f}), 1), std::invalid_argument);
}

TEST_F(BruteForceIndexTest, SearchSkipsZeroVectors) {
    collection.AddVector(Vector(4, {0.0f, 0.0f}));
    auto results = index.Search(collection, Vector(0, {1.0f, 0.0f}), 10);

    EXPECT_EQ(results.size(), 3u);
    for (const auto& r : results)
        EXPECT_NE(r.id, 4);
}

TEST_F(BruteForceIndexTest, SearchSeesVectorsAddedAfterBuild) {
    // Brute force reads the collection on every search, so later changes are visible.
    collection.AddVector(Vector(5, {2.0f, 0.0f}));
    collection.RemoveVector(1);

    auto results = index.Search(collection, Vector(0, {1.0f, 0.0f}), 1);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].id, 5);
}

TEST_F(BruteForceIndexTest, SearchSkipsDeletedAndSeesUpserted) {
    collection.Upsert(Vector(1, {-1.0f, 0.0f}));   // id 1 now points the other way

    auto results = index.Search(collection, Vector(0, {1.0f, 0.0f}), 10);
    ASSERT_EQ(results.size(), 3u);                   // old copy of id 1 is a tombstone
    EXPECT_EQ(results[0].id, 3u);
    EXPECT_EQ(results[2].id, 1u);                    // the new id 1 is now the worst match
}


// ---------- Metrics: closest match must come first for every metric ----------

TEST(BruteForceIndexMetricTest, EuclideanReturnsNearestFirst) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 0.0f}));    // distance 0
    c.AddVector(Vector(2, {0.0f, 1.0f}));    // distance ~1.41
    c.AddVector(Vector(3, {10.0f, 10.0f}));  // far away
    BruteForceIndex index {MetricType::Euclidean};
    index.Build(c);

    auto results = index.Search(c, Vector(0, {1.0f, 0.0f}), 3);
    ASSERT_EQ(results.size(), 3u);
    EXPECT_EQ(results[0].id, 1);
    EXPECT_EQ(results[1].id, 2);
    EXPECT_EQ(results[2].id, 3);
}

TEST(BruteForceIndexMetricTest, DotProductReturnsLargestFirst) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 0.0f}));    // dot 1
    c.AddVector(Vector(2, {5.0f, 0.0f}));    // dot 5
    c.AddVector(Vector(3, {-1.0f, 0.0f}));   // dot -1
    BruteForceIndex index {MetricType::DotProduct};
    index.Build(c);

    auto results = index.Search(c, Vector(0, {1.0f, 0.0f}), 3);
    ASSERT_EQ(results.size(), 3u);
    EXPECT_EQ(results[0].id, 2);
    EXPECT_EQ(results[1].id, 1);
    EXPECT_EQ(results[2].id, 3);
}

TEST(BruteForceIndexMetricTest, EuclideanAcceptsZeroQueryAndZeroVectors) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {0.0f, 0.0f}));
    c.AddVector(Vector(2, {3.0f, 4.0f}));
    BruteForceIndex index {MetricType::Euclidean};
    index.Build(c);

    auto results = index.Search(c, Vector(0, {0.0f, 0.0f}), 2);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].id, 1);             // zero vector is an exact match
}

TEST(BruteForceIndexSearchTest, EmptyCollectionReturnsEmpty) {
    Collection empty(CollectionSchema{.dimension = 2});
    BruteForceIndex index {MetricType::Cosine};
    index.Build(empty);
    EXPECT_TRUE(index.Search(empty, Vector(0, {1.0f, 0.0f}), 5).empty());
}

TEST(BruteForceIndexSearchTest, AllStoredVectorsZeroReturnsEmpty) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {0.0f, 0.0f}));
    c.AddVector(Vector(2, {0.0f, 0.0f}));
    BruteForceIndex index {MetricType::Cosine};
    index.Build(c);
    EXPECT_TRUE(index.Search(c, Vector(0, {1.0f, 0.0f}), 5).empty());
}
