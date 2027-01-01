#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <vector>

#include "vortex/core/collection.hpp"
#include "vortex/core/distance.hpp"
#include "vortex/index/brute_force_index.hpp"
#include "vortex/index/hnsw_index.hpp"
#include "vortex/index/sq8_codes.hpp"

using namespace vortex::core;
using namespace vortex::index;

namespace {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    constexpr MetricType kMetrics[] = {MetricType::Cosine, MetricType::Euclidean, MetricType::DotProduct};

    std::vector<float> RandomValues(int dimension, std::mt19937& rng, float low = -1.0f, float high = 1.0f) {
        std::uniform_real_distribution<float> dist(low, high);
        std::vector<float> values(dimension);
        for (float& x : values) x = dist(rng);
        return values;
    }

    // BruteForce inside: the HNSW indexes under test are built separately.
    Collection RandomCollection(int count, int dimension, unsigned seed) {
        Collection c({.name = "test", .dimension = static_cast<std::uint32_t>(dimension),
                      .indexType = IndexType::BruteForce});
        std::mt19937 rng(seed);
        for (int id = 1; id <= count; ++id)
            c.AddVector(Vector(id, RandomValues(dimension, rng)));
        return c;
    }

    float Sq8Score(MetricType metric, const std::vector<float>& a, const std::vector<float>& b) {
        Sq8Codes codes;
        codes.Reset(a.size());
        codes.Set(0, b.data());
        return codes.Score(metric, codes.Encode(a.data()), 0);
    }

    // How many of the exact top 10 are found, over 50 random queries (at most 500).
    int Hits(const HnswIndex& index, const Collection& c) {
        const BruteForceIndex exact(index.GetMetric());
        std::mt19937 rng(99);
        int hits = 0;
        for (int i = 0; i < 50; ++i) {
            const Vector query(0, RandomValues(static_cast<int>(c.GetDimension()), rng));
            std::set<std::uint64_t> truth;
            for (const auto& r : exact.Search(c, query, 10)) truth.insert(r.id);
            for (const auto& r : index.Search(c, query, 10)) hits += static_cast<int>(truth.count(r.id));
        }
        return hits;
    }
}

// ---------- byte dot product ----------

TEST(ByteDotTest, MatchesAPlainLoopForEveryLength) {
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> dist(0, 255);
    for (std::size_t n = 0; n <= 70; ++n) {
        std::vector<std::uint8_t> a(n), b(n);
        std::uint32_t expected = 0;
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = static_cast<std::uint8_t>(dist(rng));
            b[i] = static_cast<std::uint8_t>(dist(rng));
            expected += static_cast<std::uint32_t>(a[i]) * b[i];
        }
        EXPECT_EQ(Distance::DotUnchecked(a.data(), b.data(), n), expected) << "length " << n;
    }
}

TEST(ByteDotTest, LargestPossibleSumDoesNotOverflow) {
    const std::vector<std::uint8_t> v(Collection::kMaxDimension, 255);
    EXPECT_EQ(Distance::DotUnchecked(v.data(), v.data(), v.size()), 65536u * 255u * 255u);
}

// ---------- Sq8Codes ----------

TEST(Sq8CodesTest, ScoresAreCloseToTheExactOnes) {
    std::mt19937 rng(2);
    for (const int dimension : {3, 16, 100, 128}) {
        SCOPED_TRACE(dimension);
        const auto a = RandomValues(dimension, rng), b = RandomValues(dimension, rng);
        const Vector va(1, a), vb(2, b);
        const float squared = Distance::SquaredEuclideanUnchecked(a.data(), b.data(), a.size());
        EXPECT_NEAR(Sq8Score(MetricType::Euclidean, a, b), -squared, 0.02f * squared + 0.02f);
        EXPECT_NEAR(Sq8Score(MetricType::Cosine, a, b), Distance::CosineSimilarity(va, vb), 0.02f);
        EXPECT_NEAR(Sq8Score(MetricType::DotProduct, a, b), Distance::DotProduct(va, vb), 0.2f);
    }
}

TEST(Sq8CodesTest, ValuesFarFromZeroKeepTheirPrecision) {
    // Large values, small differences: the distance must not drown in rounding.
    std::mt19937 rng(3);
    const auto a = RandomValues(128, rng, 9999.0f, 10001.0f), b = RandomValues(128, rng, 9999.0f, 10001.0f);
    const float squared = Distance::SquaredEuclideanUnchecked(a.data(), b.data(), a.size());
    EXPECT_NEAR(Sq8Score(MetricType::Euclidean, a, b), -squared, 0.05f * squared);
}

TEST(Sq8CodesTest, VectorOfEqualValuesIsExact) {
    const std::vector<float> a(20, 3.0f), b(20, 5.0f);
    EXPECT_FLOAT_EQ(Sq8Score(MetricType::Euclidean, a, b), -80.0f);
    EXPECT_FLOAT_EQ(Sq8Score(MetricType::DotProduct, a, b), 300.0f);
    EXPECT_FLOAT_EQ(Sq8Score(MetricType::Cosine, a, b), 1.0f);
}

TEST(Sq8CodesTest, ZeroVectorCannotBeScoredUnderCosineOnly) {
    const std::vector<float> a {1.0f, 2.0f}, zero {0.0f, 0.0f};
    EXPECT_EQ(Sq8Score(MetricType::Cosine, a, zero), -kInf);
    EXPECT_FLOAT_EQ(Sq8Score(MetricType::DotProduct, a, zero), 0.0f);
    EXPECT_NEAR(Sq8Score(MetricType::Euclidean, a, zero), -5.0f, 0.05f);
}

TEST(Sq8CodesTest, InfinityAndNanAreNeverAMatch) {
    const std::vector<float> a {1.0f, 2.0f, 3.0f};
    for (const float bad : {kInf, -kInf, std::numeric_limits<float>::quiet_NaN()})
        for (const MetricType metric : kMetrics) {
            EXPECT_EQ(Sq8Score(metric, a, {1.0f, bad, 3.0f}), -kInf);
            EXPECT_EQ(Sq8Score(metric, {bad, 1.0f, 3.0f}, a), -kInf);
        }
}

// ---------- HNSW with SQ8 ----------

TEST(HnswSq8Test, FindsTheSameNeighborsAsExactSearch) {
    const Collection c = RandomCollection(3000, 20, 4);       // 20: also uses the leftovers loop
    for (const MetricType metric : kMetrics) {
        HnswIndex index(metric, HnswConfig{.efSearch = 300, .buildThreads = 1, .sq8 = true});
        index.Build(c);
        EXPECT_GE(Hits(index, c), 480) << "metric " << static_cast<int>(metric);
    }
}

TEST(HnswSq8Test, ReturnedScoresAreExactAndSorted) {
    const Collection c = RandomCollection(500, 16, 5);
    std::mt19937 rng(6);
    const Vector query(0, RandomValues(16, rng));
    for (const MetricType metric : kMetrics) {
        HnswIndex index(metric, HnswConfig{.efSearch = 200, .sq8 = true});
        index.Build(c);
        const auto all = BruteForceIndex(metric).Search(c, query, 500);
        const auto results = index.Search(c, query, 10);
        ASSERT_EQ(results.size(), 10u);
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto same = std::find_if(all.begin(), all.end(), [&](const auto& r) { return r.id == results[i].id; });
            ASSERT_NE(same, all.end());
            EXPECT_FLOAT_EQ(results[i].score, same->score);
            if (i > 0) EXPECT_LE(results[i].score, results[i - 1].score);
        }
    }
}

TEST(HnswSq8Test, AskingForMoreThanEfStillReturnsEverything) {
    const Collection c = RandomCollection(100, 8, 7);
    HnswIndex index(MetricType::Euclidean, HnswConfig{.efSearch = 10, .sq8 = true});
    index.Build(c);
    std::mt19937 rng(8);
    EXPECT_EQ(index.Search(c, Vector(0, RandomValues(8, rng)), 100).size(), 100u);
}

TEST(HnswSq8Test, WorksWhenVectorsAreAddedOneByOneRemovedAndCompacted) {
    // The path a database uses: the collection owns the index.
    Collection c({.name = "test", .dimension = 8, .metric = MetricType::Euclidean, .hnsw = {.sq8 = true}});
    std::mt19937 rng(9);
    std::vector<std::vector<float>> values;
    for (int id = 0; id < 400; ++id) {
        values.push_back(RandomValues(8, rng, -1.0f - id, 1.0f + id));     // the range keeps growing
        c.AddVector(Vector(id, values.back()));
    }
    for (int id = 0; id < 400; id += 2) c.RemoveVector(id);

    for (int round = 0; round < 2; ++round) {
        for (int id = 1; id < 400; id += 2) {
            const auto results = c.Search(Vector(0, values[id]), 5);
            ASSERT_EQ(results.size(), 5u);
            EXPECT_EQ(results[0].id, static_cast<std::uint64_t>(id));      // itself, at distance 0
            for (const auto& r : results) EXPECT_EQ(r.id % 2, 1u);         // no removed ones
        }
        c.Compact();        // renumbers the slots and rebuilds: check once more
    }
}

TEST(HnswSq8Test, AddWithoutABuildBeforeIt) {
    const Collection c = RandomCollection(50, 8, 10);
    HnswIndex index(MetricType::Euclidean, HnswConfig{.sq8 = true});
    for (std::uint32_t slot = 0; slot < 50; ++slot) index.Add(c, slot);
    EXPECT_EQ(index.Search(c, c.GetVectors()[20], 1).at(0).id, c.GetVectors()[20].m_Id);
}

TEST(HnswSq8Test, SameResultsAfterSaveAndLoad) {
    const Collection c = RandomCollection(500, 16, 11);
    const HnswConfig config {.sq8 = true};
    HnswIndex original(MetricType::Cosine, config), loaded(MetricType::Cosine, config);
    original.Build(c);
    std::stringstream file;
    original.Save(file);
    loaded.Load(file, c);

    std::mt19937 rng(12);
    for (int i = 0; i < 20; ++i) {
        const Vector query(0, RandomValues(16, rng));
        const auto a = original.Search(c, query, 10), b = loaded.Search(c, query, 10);
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t k = 0; k < a.size(); ++k) {
            EXPECT_EQ(a[k].id, b[k].id);
            EXPECT_EQ(a[k].score, b[k].score);
        }
    }
}
