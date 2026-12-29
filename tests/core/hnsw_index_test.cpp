#include <gtest/gtest.h>
#include <algorithm>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#include "vortex/core/collection.hpp"
#include "vortex/index/brute_force_index.hpp"
#include "vortex/index/hnsw_index.hpp"
#include "vortex/storage/binary_io.hpp"

using namespace vortex::core;
using vortex::index::BruteForceIndex;
using vortex::index::HnswConfig;
using vortex::index::HnswIndex;
using vortex::index::MetricType;

namespace {
    // Fills a collection with `count` random vectors, ids 1..count.
    void FillRandom(Collection& c, int count, int dimension, unsigned seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int id = 1; id <= count; ++id) {
            std::vector<float> values(dimension);
            for (float& x : values) x = dist(rng);
            c.AddVector(Vector(id, values));
        }
    }

    Vector RandomQuery(int dimension, std::mt19937& rng) {
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> values(dimension);
        for (float& x : values) x = dist(rng);
        return Vector(0, values);
    }
}

// ---------- Config validation ----------

TEST(HnswConfigTest, MBelowTwoThrows) {
    EXPECT_THROW(HnswIndex(MetricType::Cosine, HnswConfig{.M = 1}), std::invalid_argument);
}

TEST(HnswConfigTest, DefaultsAreKept) {
    HnswIndex index {MetricType::Cosine};
    EXPECT_EQ(index.GetConfig().M, 16u);
    EXPECT_EQ(index.GetConfig().efConstruction, 200u);
    EXPECT_EQ(index.GetConfig().efSearch, 50u);
}

TEST(HnswConfigTest, EfConstructionIsRaisedToAtLeastM) {
    HnswIndex index {MetricType::Cosine, HnswConfig{.M = 32, .efConstruction = 4}};
    EXPECT_EQ(index.GetConfig().efConstruction, 32u);
}

TEST(HnswConfigTest, EfSearchZeroBecomesOne) {
    HnswIndex index {MetricType::Cosine, HnswConfig{.efSearch = 0}};
    EXPECT_EQ(index.GetConfig().efSearch, 1u);

    index.SetEfSearch(0);
    EXPECT_EQ(index.GetConfig().efSearch, 1u);

    index.SetEfSearch(128);
    EXPECT_EQ(index.GetConfig().efSearch, 128u);
}

// ---------- Basic search behaviour (same contract as BruteForceIndex) ----------

class HnswIndexTest : public ::testing::Test {
    protected:
        Collection collection {CollectionSchema{.dimension = 2}};
        HnswIndex index {MetricType::Cosine};

        void SetUp() override {
            collection.AddVector(Vector(1, {1.0f, 0.0f}));
            collection.AddVector(Vector(2, {0.0f, 1.0f}));
            collection.AddVector(Vector(3, {1.0f, 1.0f}));
            index.Build(collection);
        }
};

TEST_F(HnswIndexTest, SearchReturnsBestMatchFirst) {
    auto results = index.Search(collection, Vector(0, {1.0f, 0.1f}), 2);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].id, 1);   // closest to (1, 0)
    EXPECT_EQ(results[1].id, 3);   // (1, 1) is next
    EXPECT_GE(results[0].score, results[1].score);
}

TEST_F(HnswIndexTest, SearchWithTopKZeroReturnsEmpty) {
    EXPECT_TRUE(index.Search(collection, Vector(0, {1.0f, 0.0f}), 0).empty());
}

TEST_F(HnswIndexTest, SearchWithZeroQueryThrows) {
    EXPECT_THROW(index.Search(collection, Vector(0, {0.0f, 0.0f}), 1), std::invalid_argument);
}

TEST_F(HnswIndexTest, SearchTopKGreaterThanSizeReturnsAll) {
    auto results = index.Search(collection, Vector(0, {1.0f, 0.0f}), 100);
    EXPECT_EQ(results.size(), 3u);
}

TEST_F(HnswIndexTest, SearchWrongDimensionThrows) {
    EXPECT_THROW(index.Search(collection, Vector(0, {1.0f, 0.0f, 0.0f}), 1), std::invalid_argument);
}

TEST(HnswIndexSearchTest, EmptyCollectionReturnsEmpty) {
    Collection empty(CollectionSchema{.dimension = 2});
    HnswIndex index {MetricType::Cosine};
    index.Build(empty);
    EXPECT_TRUE(index.Search(empty, Vector(0, {1.0f, 0.0f}), 5).empty());
}

TEST(HnswIndexSearchTest, SingleVectorIsFound) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(42, {0.5f, 0.5f}));
    HnswIndex index {MetricType::Cosine};
    index.Build(c);

    auto results = index.Search(c, Vector(0, {1.0f, 0.0f}), 5);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].id, 42);
}

// The ids returned must be the vectors' own ids, not their positions.
TEST(HnswIndexSearchTest, ReturnsVectorIdsNotPositions) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(100, {1.0f, 0.0f}));   // position 0
    c.AddVector(Vector(200, {0.0f, 1.0f}));   // position 1
    HnswIndex index {MetricType::Cosine};
    index.Build(c);

    auto results = index.Search(c, Vector(0, {0.0f, 1.0f}), 1);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].id, 200);
}

TEST(HnswIndexSearchTest, SkipsZeroVectorsUnderCosine) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 0.0f}));
    c.AddVector(Vector(2, {0.0f, 0.0f}));     // cannot be scored under cosine
    c.AddVector(Vector(3, {0.0f, 1.0f}));
    HnswIndex index {MetricType::Cosine};
    index.Build(c);

    auto results = index.Search(c, Vector(0, {1.0f, 0.0f}), 10);
    EXPECT_EQ(results.size(), 2u);
    for (const auto& r : results)
        EXPECT_NE(r.id, 2);
}

// ---------- Metrics ----------

// Clusters far apart, added one after another. If nodes only link to their closest
// neighbors, all links stay inside a cluster and the other clusters get cut off.
TEST(HnswIndexGraphTest, FindsEveryClusterWhenClustersAreFarApart) {
    constexpr int kClusters = 20, kPerCluster = 100, kDimension = 8;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> center(-100.0f, 100.0f);
    std::normal_distribution<float> noise(0.0f, 0.5f);

    Collection c({.name = "test", .dimension = kDimension});
    std::vector<Vector> centers;
    for (int cluster = 0; cluster < kClusters; ++cluster) {
        std::vector<float> middle(kDimension);
        for (float& x : middle) x = center(rng);
        for (int i = 0; i < kPerCluster; ++i) {
            std::vector<float> values = middle;
            for (float& x : values) x += noise(rng);
            c.AddVector(Vector(cluster * kPerCluster + i, values));
        }
        centers.emplace_back(0, middle);
    }

    HnswIndex index(MetricType::Euclidean, HnswConfig{.M = 8, .efConstruction = 100, .efSearch = 20});
    index.Build(c);

    int found = 0;
    for (int cluster = 0; cluster < kClusters; ++cluster) {
        const auto results = index.Search(c, centers[cluster], 1);
        ASSERT_EQ(results.size(), 1u);
        if (results[0].id / kPerCluster == static_cast<std::uint64_t>(cluster))
            ++found;
    }
    EXPECT_EQ(found, kClusters);
}

// Several threads change the graph at once: it must be as good as a one-thread build.
TEST(HnswIndexGraphTest, ParallelBuildFindsTheSameNeighborsAsExactSearch) {
    for (const MetricType metric : {MetricType::Euclidean, MetricType::Cosine}) {
        Collection c({.name = "test", .dimension = 16, .indexType = vortex::index::IndexType::BruteForce});
        FillRandom(c, 4000, 16, 11);
        HnswIndex index(metric, HnswConfig{.efSearch = 200, .buildThreads = 8});
        index.Build(c);
        const BruteForceIndex exact(metric);

        std::mt19937 rng(12);
        int hits = 0;
        for (int i = 0; i < 50; ++i) {
            const Vector query = RandomQuery(16, rng);
            std::set<std::uint64_t> truth;
            for (const auto& r : exact.Search(c, query, 10)) truth.insert(r.id);
            for (const auto& r : index.Search(c, query, 10)) hits += static_cast<int>(truth.count(r.id));
        }
        EXPECT_GE(hits, 490);   // of 500
    }
}

TEST(HnswIndexGraphTest, OneBuildThreadGivesTheSameGraphEveryTime) {
    Collection c({.name = "test", .dimension = 8, .indexType = vortex::index::IndexType::BruteForce});
    FillRandom(c, 2000, 8, 13);
    std::ostringstream first, second;
    for (std::ostringstream* out : {&first, &second}) {
        HnswIndex index(MetricType::Euclidean, HnswConfig{.buildThreads = 1});
        index.Build(c);
        index.Save(*out);
    }
    EXPECT_EQ(first.str(), second.str());
}

// Searches reuse a per-thread visited list. Switching between indexes of different
// sizes, or searching from several threads, must not change any result.
TEST(HnswIndexGraphTest, ReusedVisitedListDoesNotChangeResults) {
    Collection small({.name = "small", .dimension = 8});
    Collection large({.name = "large", .dimension = 8});
    FillRandom(small, 70, 8, 1);
    FillRandom(large, 1500, 8, 2);
    HnswIndex smallIndex(MetricType::Euclidean);
    HnswIndex largeIndex(MetricType::Euclidean);
    smallIndex.Build(small);
    largeIndex.Build(large);

    std::mt19937 rng(3);
    std::vector<Vector> queries;
    for (int i = 0; i < 50; ++i) queries.push_back(RandomQuery(8, rng));

    auto ids = [](const std::vector<SearchResult>& results) {
        std::vector<std::uint64_t> out;
        for (const auto& r : results) out.push_back(r.id);
        return out;
    };
    // Expected: every search on a new thread, so with a brand-new visited list.
    std::vector<std::vector<std::uint64_t>> expectedSmall(queries.size()), expectedLarge(queries.size());
    for (std::size_t i = 0; i < queries.size(); ++i) {
        std::thread([&] { expectedSmall[i] = ids(smallIndex.Search(small, queries[i], 10)); }).join();
        std::thread([&] { expectedLarge[i] = ids(largeIndex.Search(large, queries[i], 10)); }).join();
    }

    std::vector<int> wrong(4, 0);
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < wrong.size(); ++t)
        threads.emplace_back([&, t] {
            for (std::size_t i = 0; i < queries.size(); ++i) {
                if (ids(largeIndex.Search(large, queries[i], 10)) != expectedLarge[i]) ++wrong[t];
                if (ids(smallIndex.Search(small, queries[i], 10)) != expectedSmall[i]) ++wrong[t];
            }
        });
    for (auto& t : threads) t.join();
    EXPECT_EQ(wrong, std::vector<int>(4, 0));
}

// Ranking uses squared distances inside; users must still get the real one.
TEST(HnswIndexMetricTest, EuclideanScoreIsNegativeDistanceInBothIndexes) {
    Collection c({.name = "test", .dimension = 2});
    c.AddVector(Vector(1, {3.0f, 4.0f}));
    const Vector query(0, {0.0f, 0.0f});

    HnswIndex hnsw {MetricType::Euclidean};
    hnsw.Build(c);
    const auto fromHnsw  = hnsw.Search(c, query, 1);
    const auto fromBrute = BruteForceIndex(MetricType::Euclidean).Search(c, query, 1);

    ASSERT_EQ(fromHnsw.size(), 1u);
    ASSERT_EQ(fromBrute.size(), 1u);
    EXPECT_FLOAT_EQ(fromHnsw[0].score, -5.0f);
    EXPECT_FLOAT_EQ(fromBrute[0].score, -5.0f);
}

TEST(HnswIndexMetricTest, EuclideanReturnsNearestFirst) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 0.0f}));    // distance 0
    c.AddVector(Vector(2, {0.0f, 1.0f}));    // distance ~1.41
    c.AddVector(Vector(3, {10.0f, 10.0f}));  // far away
    HnswIndex index {MetricType::Euclidean};
    index.Build(c);

    auto results = index.Search(c, Vector(0, {1.0f, 0.0f}), 3);
    ASSERT_EQ(results.size(), 3u);
    EXPECT_EQ(results[0].id, 1);
    EXPECT_EQ(results[1].id, 2);
    EXPECT_EQ(results[2].id, 3);
}

TEST(HnswIndexMetricTest, DotProductReturnsLargestFirst) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 0.0f}));    // dot 1
    c.AddVector(Vector(2, {5.0f, 0.0f}));    // dot 5
    c.AddVector(Vector(3, {-1.0f, 0.0f}));   // dot -1
    HnswIndex index {MetricType::DotProduct};
    index.Build(c);

    auto results = index.Search(c, Vector(0, {1.0f, 0.0f}), 3);
    ASSERT_EQ(results.size(), 3u);
    EXPECT_EQ(results[0].id, 2);
    EXPECT_EQ(results[1].id, 1);
    EXPECT_EQ(results[2].id, 3);
}

// ---------- Larger graphs: properties of the result list ----------

class HnswIndexLargeTest : public ::testing::Test {
    protected:
        static constexpr int kDim = 16;
        static constexpr int kCount = 1000;
        Collection collection {CollectionSchema{.dimension = kDim}};
        HnswIndex index {MetricType::Cosine};

        void SetUp() override {
            FillRandom(collection, kCount, kDim, 1234);
            index.Build(collection);
        }
};

TEST_F(HnswIndexLargeTest, ReturnsExactlyTopK) {
    std::mt19937 rng(1);
    auto results = index.Search(collection, RandomQuery(kDim, rng), 10);
    EXPECT_EQ(results.size(), 10u);
}

TEST_F(HnswIndexLargeTest, ResultsAreSortedBestFirst) {
    std::mt19937 rng(2);
    auto results = index.Search(collection, RandomQuery(kDim, rng), 20);
    for (std::size_t i = 1; i < results.size(); ++i)
        EXPECT_GE(results[i - 1].score, results[i].score);
}

TEST_F(HnswIndexLargeTest, ResultsHaveNoDuplicateIds) {
    std::mt19937 rng(3);
    auto results = index.Search(collection, RandomQuery(kDim, rng), 50);
    std::set<int> ids;
    for (const auto& r : results)
        EXPECT_TRUE(ids.insert(r.id).second) << "duplicate id " << r.id;
}

TEST_F(HnswIndexLargeTest, EveryStoredVectorFindsItselfFirst) {
    // A vector's best cosine match is itself (score 1). Checks the graph is connected.
    for (const Vector& v : collection.GetVectors()) {
        auto results = index.Search(collection, v, 1);
        ASSERT_EQ(results.size(), 1u);
        EXPECT_EQ(results[0].id, v.m_Id);
    }
}

TEST_F(HnswIndexLargeTest, ScoresMatchBruteForceForReturnedIds) {
    BruteForceIndex exact {MetricType::Cosine};
    exact.Build(collection);

    std::mt19937 rng(4);
    const Vector query = RandomQuery(kDim, rng);
    auto approx = index.Search(collection, query, 5);
    auto truth  = exact.Search(collection, query, kCount);

    for (const auto& r : approx) {
        auto it = std::find_if(truth.begin(), truth.end(),
                               [&](const auto& t) { return t.id == r.id; });
        ASSERT_NE(it, truth.end());
        EXPECT_FLOAT_EQ(r.score, it->score);
    }
}

// Recall: what share of the true top-K does HNSW find?
TEST_F(HnswIndexLargeTest, RecallAgainstBruteForceIsHigh) {
    BruteForceIndex exact {MetricType::Cosine};
    exact.Build(collection);

    constexpr int kQueries = 100;
    constexpr std::size_t kTopK = 10;
    std::mt19937 rng(5);

    std::size_t found = 0;
    for (int q = 0; q < kQueries; ++q) {
        const Vector query = RandomQuery(kDim, rng);

        std::set<int> truthIds;
        for (const auto& r : exact.Search(collection, query, kTopK)) truthIds.insert(r.id);

        for (const auto& r : index.Search(collection, query, kTopK))
            found += truthIds.count(r.id);
    }

    const double recall = static_cast<double>(found) / (kQueries * kTopK);
    EXPECT_GE(recall, 0.95) << "recall@" << kTopK << " = " << recall;
}

TEST_F(HnswIndexLargeTest, HigherEfSearchDoesNotLowerRecall) {
    BruteForceIndex exact {MetricType::Cosine};
    exact.Build(collection);

    auto recallWith = [&](std::size_t ef) {
        index.SetEfSearch(ef);
        std::mt19937 rng(6);   // same queries for every ef
        std::size_t found = 0;
        for (int q = 0; q < 50; ++q) {
            const Vector query = RandomQuery(kDim, rng);
            std::set<int> truth;
            for (const auto& r : exact.Search(collection, query, 10)) truth.insert(r.id);
            for (const auto& r : index.Search(collection, query, 10)) found += truth.count(r.id);
        }
        return found;
    };

    EXPECT_LE(recallWith(10), recallWith(200));
}

// ---------- Determinism & rebuild ----------

TEST(HnswIndexBuildTest, SameDataGivesSameResults) {
    Collection c(CollectionSchema{.dimension = 8});
    FillRandom(c, 300, 8, 99);

    HnswIndex a {MetricType::Cosine};
    HnswIndex b {MetricType::Cosine};
    a.Build(c);
    b.Build(c);

    std::mt19937 rng(7);
    const Vector query = RandomQuery(8, rng);
    auto ra = a.Search(c, query, 10);
    auto rb = b.Search(c, query, 10);

    ASSERT_EQ(ra.size(), rb.size());
    for (std::size_t i = 0; i < ra.size(); ++i)
        EXPECT_EQ(ra[i].id, rb[i].id);
}

TEST(HnswIndexLifetimeTest, RebuildAfterOldCollectionDestroyedUsesNewOne) {
    HnswIndex index {MetricType::Cosine};
    {
        Collection old(CollectionSchema{.dimension = 2});
        old.AddVector(Vector(1, {1.0f, 0.0f}));
        old.AddVector(Vector(2, {0.0f, 1.0f}));
        index.Build(old);
    }   // old is gone; index must be rebuilt before use

    Collection fresh(CollectionSchema{.dimension = 2});
    fresh.AddVector(Vector(7, {1.0f, 0.0f}));
    index.Build(fresh);

    auto results = index.Search(fresh, Vector(0, {1.0f, 0.0f}), 5);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].id, 7);
}

// ---------- Deletions (tombstones) ----------

TEST(HnswIndexDeleteTest, VectorDeletedBeforeBuildIsNotIndexed) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 0.0f}));
    c.AddVector(Vector(2, {0.9f, 0.1f}));
    c.AddVector(Vector(3, {0.0f, 1.0f}));
    c.RemoveVector(1);

    HnswIndex index {MetricType::Cosine};
    index.Build(c);

    auto results = index.Search(c, Vector(0, {1.0f, 0.0f}), 10);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].id, 2u);
    for (const auto& r : results)
        EXPECT_NE(r.id, 1u);
}

TEST(HnswIndexDeleteTest, VectorDeletedAfterBuildIsNotReturned) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 0.0f}));
    c.AddVector(Vector(2, {0.9f, 0.1f}));
    c.AddVector(Vector(3, {0.0f, 1.0f}));

    HnswIndex index {MetricType::Cosine};
    index.Build(c);
    c.RemoveVector(1);   // no rebuild: the tombstone alone must hide it

    auto results = index.Search(c, Vector(0, {1.0f, 0.0f}), 10);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].id, 2u);
    for (const auto& r : results)
        EXPECT_NE(r.id, 1u);
}

TEST_F(HnswIndexLargeTest, DeletingManyAfterBuildKeepsOthersFindable) {
    // Delete every other vector. The graph still walks through deleted nodes,
    // so the remaining ones must still be reachable.
    for (std::uint64_t id = 2; id <= kCount; id += 2)
        collection.RemoveVector(id);

    for (std::size_t slot = 0; slot < collection.SlotCount(); ++slot) {
        if (collection.IsDeleted(slot)) continue;
        const Vector& v = collection.GetVectors()[slot];

        auto results = index.Search(collection, v, 1);
        ASSERT_EQ(results.size(), 1u);
        EXPECT_EQ(results[0].id, v.m_Id);
    }
}

// The nearest nodes are all deleted: search must walk through them and still
// return topK live results (before the fix it returned almost none).
TEST(HnswIndexDeleteTest, ReturnsTopKEvenWhenNearestAreDeleted) {
    constexpr int kDim = 8;
    Collection c(CollectionSchema{.dimension = kDim, .indexType = vortex::index::IndexType::BruteForce});
    FillRandom(c, 2000, kDim, 5);
    HnswIndex index {MetricType::Cosine, HnswConfig{.efSearch = 10}};   // small ef: the bug shows reliably
    index.Build(c);

    BruteForceIndex exact {MetricType::Cosine};
    std::mt19937 rng(1);
    for (int q = 0; q < 5; ++q) {   // 5 x 200 = 1000 deleted: half stays live
        const Vector query = RandomQuery(kDim, rng);
        for (const auto& r : exact.Search(c, query, 200))   // delete the 200 nearest
            c.RemoveVector(r.id);

        const auto results = index.Search(c, query, 10);
        EXPECT_EQ(results.size(), 10u) << "query " << q;
        for (const auto& r : results)
            EXPECT_TRUE(c.Contains(r.id)) << "returned deleted id " << r.id;
    }
}

TEST(HnswIndexDeleteTest, RecallStaysHighAfterHeavyDeletion) {
    // Half the vectors deleted, no rebuild: results must still match brute force.
    constexpr int kDim = 16;
    Collection c(CollectionSchema{.dimension = kDim, .indexType = vortex::index::IndexType::BruteForce});
    FillRandom(c, 2000, kDim, 8);
    HnswIndex index {MetricType::Cosine};
    index.Build(c);
    for (std::uint64_t id = 1; id <= 2000; id += 2)
        c.RemoveVector(id);

    BruteForceIndex exact {MetricType::Cosine};
    std::mt19937 rng(9);
    std::size_t found = 0;
    constexpr int kQueries = 50;
    for (int q = 0; q < kQueries; ++q) {
        const Vector query = RandomQuery(kDim, rng);
        std::set<std::uint64_t> truth;
        for (const auto& r : exact.Search(c, query, 10)) truth.insert(r.id);
        for (const auto& r : index.Search(c, query, 10)) found += truth.count(r.id);
    }
    const double recall = static_cast<double>(found) / (kQueries * 10);
    EXPECT_GE(recall, 0.95) << "recall@10 after deleting half = " << recall;
}

TEST(HnswIndexDeleteTest, AllDeletedReturnsNothing) {
    Collection c(CollectionSchema{.dimension = 2, .indexType = vortex::index::IndexType::BruteForce});
    c.AddVector(Vector(1, {1.0f, 0.0f}));
    c.AddVector(Vector(2, {0.0f, 1.0f}));
    HnswIndex index {MetricType::Cosine};
    index.Build(c);
    c.RemoveVector(1);
    c.RemoveVector(2);

    EXPECT_TRUE(index.Search(c, Vector(0, {1.0f, 0.0f}), 5).empty());
}

TEST(HnswIndexSearchTest, ZeroVectorsDoNotTakeResultPlaces) {
    // Under cosine, zero vectors can't be scored. A few of them among real vectors
    // must not use up result places: topK real results still come back.
    Collection c(CollectionSchema{.dimension = 4, .indexType = vortex::index::IndexType::BruteForce});
    FillRandom(c, 200, 4, 21);                                   // ids 1..200
    for (std::uint64_t id = 1000; id < 1020; ++id)
        c.AddVector(Vector(id, {0.0f, 0.0f, 0.0f, 0.0f}));       // 20 zero vectors
    HnswIndex index {MetricType::Cosine, HnswConfig{.efSearch = 1}};
    index.Build(c);

    std::mt19937 rng(22);
    for (int q = 0; q < 20; ++q) {
        const auto results = index.Search(c, RandomQuery(4, rng), 10);
        EXPECT_EQ(results.size(), 10u);
        for (const auto& r : results) EXPECT_LT(r.id, 1000u) << "zero vector returned";
    }
}

TEST(HnswIndexDeleteTest, SearchAfterCompactThrowsUntilRebuilt) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 0.0f}));
    c.AddVector(Vector(2, {0.0f, 1.0f}));
    c.AddVector(Vector(3, {1.0f, 1.0f}));

    HnswIndex index {MetricType::Cosine};
    index.Build(c);

    c.RemoveVector(1);
    c.Compact();   // slots renumbered: the graph now points at the wrong vectors
    EXPECT_THROW(index.Search(c, Vector(0, {1.0f, 0.0f}), 1), std::logic_error);

    index.Build(c);
    auto results = index.Search(c, Vector(0, {1.0f, 0.0f}), 1);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].id, 3u);
}

// ---------- Save / Load of the graph ----------

namespace io = vortex::storage::io;

namespace {
    // Results must be IDENTICAL after a load: same ids, same scores, same order.
    void ExpectSameResults(const Collection& c, const HnswIndex& a, const HnswIndex& b,
                           int dimension, unsigned seed) {
        std::mt19937 rng(seed);
        for (int q = 0; q < 20; ++q) {
            const Vector query = RandomQuery(dimension, rng);
            const auto ra = a.Search(c, query, 10);
            const auto rb = b.Search(c, query, 10);
            ASSERT_EQ(ra.size(), rb.size());
            for (std::size_t i = 0; i < ra.size(); ++i) {
                EXPECT_EQ(ra[i].id, rb[i].id);
                EXPECT_EQ(ra[i].score, rb[i].score);
            }
        }
    }

    // Hand-written payload header: [u32 entry][u32 maxLevel][u64 nodeCount].
    void WritePayloadHeader(std::ostream& out, std::uint32_t entry, std::uint32_t maxLevel,
                            std::uint64_t nodeCount) {
        io::writePod(out, entry);
        io::writePod(out, maxLevel);
        io::writePod(out, nodeCount);
    }

    // One node: [u32 slot][u32 level], then per layer [u32 count][u32 neighbor...].
    void WriteNode(std::ostream& out, std::uint32_t slot,
                   const std::vector<std::vector<std::uint32_t>>& layers) {
        io::writePod(out, slot);
        io::writePod(out, static_cast<std::uint32_t>(layers.size() - 1));
        for (const auto& neighbors : layers) {
            io::writePod(out, static_cast<std::uint32_t>(neighbors.size()));
            for (std::uint32_t n : neighbors) io::writePod(out, n);
        }
    }
}

class HnswPersistenceTest : public ::testing::Test {
    protected:
        static constexpr int kDim = 8;
        Collection collection {CollectionSchema{.dimension = kDim, .indexType = vortex::index::IndexType::BruteForce}};
        HnswIndex original {MetricType::Cosine};

        void SetUp() override {
            FillRandom(collection, 500, kDim, 42);
            original.Build(collection);
        }

        std::stringstream Saved() const {
            std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
            original.Save(buffer);
            return buffer;
        }

        // A small 3-slot collection for hand-written payloads.
        static Collection ThreeSlots() {
            Collection c(CollectionSchema{.dimension = 2, .indexType = vortex::index::IndexType::BruteForce});
            c.AddVector(Vector(1, {1.0f, 0.0f}));
            c.AddVector(Vector(2, {0.0f, 1.0f}));
            c.AddVector(Vector(3, {1.0f, 1.0f}));
            return c;
        }
};

TEST_F(HnswPersistenceTest, RoundTripGivesIdenticalResults) {
    auto buffer = Saved();
    HnswIndex loaded {MetricType::Cosine};
    loaded.Load(buffer, collection);

    ExpectSameResults(collection, original, loaded, kDim, 1);
}

TEST_F(HnswPersistenceTest, LoadReadsExactlyWhatSaveWrote) {
    auto buffer = Saved();
    HnswIndex loaded {MetricType::Cosine};
    loaded.Load(buffer, collection);

    // Nothing left over: Load consumed the whole payload, no more, no less.
    EXPECT_EQ(buffer.peek(), std::char_traits<char>::eof());
}

TEST_F(HnswPersistenceTest, SaveIsDeterministic) {
    EXPECT_EQ(Saved().str(), Saved().str());
}

TEST_F(HnswPersistenceTest, LoadedGraphSavesToTheSameBytes) {
    auto buffer = Saved();
    const std::string first = buffer.str();

    HnswIndex loaded {MetricType::Cosine};
    loaded.Load(buffer, collection);

    std::stringstream again(std::ios::in | std::ios::out | std::ios::binary);
    loaded.Save(again);
    EXPECT_EQ(again.str(), first);
}

TEST_F(HnswPersistenceTest, AddWorksAfterLoad) {
    auto buffer = Saved();
    HnswIndex loaded {MetricType::Cosine};
    loaded.Load(buffer, collection);

    std::mt19937 rng(9);
    collection.AddVector(Vector(9999, RandomQuery(kDim, rng).m_values));
    loaded.Add(collection, static_cast<std::uint32_t>(collection.SlotCount() - 1));

    const Vector& added = collection.GetVectors().back();
    const auto results = loaded.Search(collection, added, 1);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].id, 9999u);
}

TEST_F(HnswPersistenceTest, DeletedSlotsStayHiddenAfterLoad) {
    collection.RemoveVector(1);
    collection.RemoveVector(2);
    auto buffer = Saved();   // graph still contains the deleted nodes as bridges

    HnswIndex loaded {MetricType::Cosine};
    loaded.Load(buffer, collection);

    for (const Vector* v : {&collection.GetVectors()[0], &collection.GetVectors()[1]}) {
        for (const auto& r : loaded.Search(collection, *v, 10))
            EXPECT_TRUE(r.id != 1u && r.id != 2u);
    }
    ExpectSameResults(collection, original, loaded, kDim, 2);
}

TEST_F(HnswPersistenceTest, EmptyGraphRoundTrip) {
    Collection empty(CollectionSchema{.dimension = 2, .indexType = vortex::index::IndexType::BruteForce});
    HnswIndex a {MetricType::Cosine};
    a.Build(empty);

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    a.Save(buffer);

    HnswIndex b {MetricType::Cosine};
    b.Load(buffer, empty);
    EXPECT_TRUE(b.Search(empty, Vector(0, {1.0f, 0.0f}), 5).empty());

    // An empty loaded graph can still grow.
    empty.AddVector(Vector(1, {1.0f, 0.0f}));
    b.Add(empty, 0);
    ASSERT_EQ(b.Search(empty, Vector(0, {1.0f, 0.0f}), 5).size(), 1u);
}

TEST_F(HnswPersistenceTest, HandWrittenPayloadLoads) {
    // Guards the helpers: the corruption tests below only mean something
    // if a valid hand-written payload does load.
    Collection c = ThreeSlots();
    std::stringstream in(std::ios::in | std::ios::out | std::ios::binary);
    WritePayloadHeader(in, 0, 0, 3);
    WriteNode(in, 0, {{1, 2}});
    WriteNode(in, 1, {{0, 2}});
    WriteNode(in, 2, {{0, 1}});

    HnswIndex index {MetricType::Cosine};
    index.Load(in, c);
    const auto results = index.Search(c, Vector(0, {0.0f, 1.0f}), 1);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].id, 2u);
}

// ---------- Corrupt payloads: each must throw, never crash ----------

TEST_F(HnswPersistenceTest, LoadThrowsOnTruncatedPayload) {
    const std::string full = Saved().str();
    for (std::size_t cut : {std::size_t{0}, std::size_t{3}, std::size_t{16}, full.size() / 2, full.size() - 1}) {
        SCOPED_TRACE("cut at " + std::to_string(cut));
        std::stringstream in(full.substr(0, cut), std::ios::in | std::ios::binary);
        HnswIndex loaded {MetricType::Cosine};
        EXPECT_THROW(loaded.Load(in, collection), std::runtime_error);
    }
}

TEST_F(HnswPersistenceTest, LoadThrowsWhenMoreNodesThanSlots) {
    Collection c = ThreeSlots();
    std::stringstream in(std::ios::in | std::ios::out | std::ios::binary);
    WritePayloadHeader(in, 0, 0, 4);
    HnswIndex index {MetricType::Cosine};
    EXPECT_THROW(index.Load(in, c), std::runtime_error);
}

TEST_F(HnswPersistenceTest, LoadThrowsOnEntryPointOutOfRange) {
    Collection c = ThreeSlots();
    std::stringstream in(std::ios::in | std::ios::out | std::ios::binary);
    WritePayloadHeader(in, 3, 0, 3);       // entry 3, but only nodes 0..2
    WriteNode(in, 0, {{1}});
    WriteNode(in, 1, {{0}});
    WriteNode(in, 2, {{0}});
    HnswIndex index {MetricType::Cosine};
    EXPECT_THROW(index.Load(in, c), std::runtime_error);
}

TEST_F(HnswPersistenceTest, LoadThrowsOnSlotOutOfRange) {
    Collection c = ThreeSlots();
    std::stringstream in(std::ios::in | std::ios::out | std::ios::binary);
    WritePayloadHeader(in, 0, 0, 1);
    WriteNode(in, 3, {{}});                // slot 3, but only slots 0..2
    HnswIndex index {MetricType::Cosine};
    EXPECT_THROW(index.Load(in, c), std::runtime_error);
}

TEST_F(HnswPersistenceTest, LoadThrowsOnSlotUsedTwice) {
    Collection c = ThreeSlots();
    std::stringstream in(std::ios::in | std::ios::out | std::ios::binary);
    WritePayloadHeader(in, 0, 0, 2);
    WriteNode(in, 1, {{1}});
    WriteNode(in, 1, {{0}});               // same vector twice: it would appear twice in results
    HnswIndex index {MetricType::Cosine};
    EXPECT_THROW(index.Load(in, c), std::runtime_error);
}

TEST_F(HnswPersistenceTest, LoadThrowsOnLevelTooHigh) {
    Collection c = ThreeSlots();
    std::stringstream in(std::ios::in | std::ios::out | std::ios::binary);
    WritePayloadHeader(in, 0, 1000, 1);
    io::writePod(in, std::uint32_t{0});    // slot
    io::writePod(in, std::uint32_t{1000}); // level: would allocate 1001 layers
    HnswIndex index {MetricType::Cosine};
    EXPECT_THROW(index.Load(in, c), std::runtime_error);
}

TEST_F(HnswPersistenceTest, LoadThrowsOnNeighborOutOfRange) {
    Collection c = ThreeSlots();
    std::stringstream in(std::ios::in | std::ios::out | std::ios::binary);
    WritePayloadHeader(in, 0, 0, 2);
    WriteNode(in, 0, {{1}});
    WriteNode(in, 1, {{7}});               // node 7 doesn't exist
    HnswIndex index {MetricType::Cosine};
    EXPECT_THROW(index.Load(in, c), std::runtime_error);
}

TEST_F(HnswPersistenceTest, LoadThrowsOnTooManyNeighbors) {
    // Default M = 16: at most 2*M = 32 links on layer 0.
    Collection c(CollectionSchema{.dimension = 1, .indexType = vortex::index::IndexType::BruteForce});
    for (std::uint64_t id = 1; id <= 40; ++id) c.AddVector(Vector(id, {1.0f}));

    std::vector<std::uint32_t> tooMany;
    for (std::uint32_t n = 1; n <= 33; ++n) tooMany.push_back(n);

    std::stringstream in(std::ios::in | std::ios::out | std::ios::binary);
    WritePayloadHeader(in, 0, 0, 40);
    WriteNode(in, 0, {tooMany});
    HnswIndex index {MetricType::Cosine};
    EXPECT_THROW(index.Load(in, c), std::runtime_error);
}

TEST_F(HnswPersistenceTest, LoadThrowsWhenMaxLevelDoesNotMatchEntryNode) {
    Collection c = ThreeSlots();
    std::stringstream in(std::ios::in | std::ios::out | std::ios::binary);
    WritePayloadHeader(in, 0, 2, 2);       // says maxLevel 2...
    WriteNode(in, 0, {{1}});               // ...but the entry node only has level 0
    WriteNode(in, 1, {{0}});
    HnswIndex index {MetricType::Cosine};
    EXPECT_THROW(index.Load(in, c), std::runtime_error);
}

TEST_F(HnswPersistenceTest, FailedLoadKeepsTheOldGraph) {
    HnswIndex index {MetricType::Cosine};
    auto good = Saved();
    index.Load(good, collection);

    std::stringstream bad(std::ios::in | std::ios::out | std::ios::binary);
    WritePayloadHeader(bad, 0, 0, 2);
    WriteNode(bad, 0, {{1}});
    WriteNode(bad, 1, {{999}});            // fails halfway through
    EXPECT_THROW(index.Load(bad, collection), std::runtime_error);

    ExpectSameResults(collection, original, index, kDim, 3);   // still the good graph
}
