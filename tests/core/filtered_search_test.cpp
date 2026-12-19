#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <vector>
#include "vortex/core/collection.hpp"
#include "vortex/core/filter.hpp"
#include "vortex/index/brute_force_index.hpp"
#include "vortex/storage/durable_collection.hpp"

using namespace vortex::core;
using vortex::index::IndexType;

namespace {
    constexpr std::uint32_t kDim = 8;
    constexpr std::uint64_t kCount = 2000;

    // Metadata per id:
    //   group: id % 100       -> Eq("group", g) matches 1% of vectors
    //   lang:  "en" / "de"     -> 50%
    //   year:  2000 + id % 25  -> Gt("year", 2019) matches 20%
    Metadata MetaFor(std::uint64_t id) {
        return Metadata{
            {"group", Value{static_cast<std::int64_t>(id % 100)}},
            {"lang",  Value{std::string(id % 2 == 0 ? "en" : "de")}},
            {"year",  Value{static_cast<std::int64_t>(2000 + id % 25)}},
        };
    }

    Vector RandomVector(std::uint64_t id, std::mt19937& rng) {
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> v(kDim);
        for (float& x : v) x = dist(rng);
        return Vector(id, std::move(v), MetaFor(id));
    }

    std::vector<Vector> Queries(int n) {
        std::mt19937 rng(99);
        std::vector<Vector> out;
        for (int i = 0; i < n; ++i) out.push_back(RandomVector(0, rng));
        return out;
    }

    // Ground truth: the same filter, scored exactly.
    std::vector<SearchResult> Exact(const Collection& c, const Vector& q, std::size_t k, const Filter& f) {
        return vortex::index::BruteForceIndex(c.GetSchema().metric).Search(c, q, k, f);
    }

    double Recall(const std::vector<SearchResult>& got, const std::vector<SearchResult>& truth) {
        if (truth.empty()) return 1.0;
        std::set<std::uint64_t> want;
        for (const auto& r : truth) want.insert(r.id);
        std::size_t hit = 0;
        for (const auto& r : got) hit += want.count(r.id);
        return static_cast<double>(hit) / static_cast<double>(truth.size());
    }
}

namespace {
    // efSearch 16 -> exact-search limit 16 * 20 = 320 matches. So the 1% filter (20
    // matches) is answered exactly, while the 20% (400) and 50% (1000) filters really
    // go through the filtered graph search. With the default efSearch 50 the limit would
    // be 1000 and every filter here would take the exact path.
    CollectionSchema TestSchema(IndexType type) {
        return CollectionSchema{.dimension = kDim, .indexType = type,
                                .hnsw = vortex::index::HnswConfig{.efSearch = 16}};
    }

    void Fill(Collection& c) {
        std::mt19937 rng(5);
        for (std::uint64_t id = 1; id <= kCount; ++id)
            c.AddVector(RandomVector(id, rng));
    }

    // Building the graph is the slow part, so read-only tests share one collection per index type.
    const Collection& Shared(IndexType type) {
        static Collection hnsw = [] { Collection c(TestSchema(IndexType::Hnsw)); Fill(c); return c; }();
        static Collection brute = [] { Collection c(TestSchema(IndexType::BruteForce)); Fill(c); return c; }();
        return type == IndexType::Hnsw ? hnsw : brute;
    }
}

class FilteredSearchTest : public ::testing::TestWithParam<IndexType> {
protected:
    const Collection& collection = Shared(GetParam());

    // Every result must satisfy the filter.
    static void ExpectAllMatch(const Collection& c, const std::vector<SearchResult>& results, const Filter& f) {
        for (const auto& r : results) {
            const Vector* v = c.GetVector(r.id);
            ASSERT_NE(v, nullptr);
            EXPECT_TRUE(f.Matches(v->m_metadata)) << "id " << r.id << " doesn't match";
        }
    }
};

INSTANTIATE_TEST_SUITE_P(BothIndexes, FilteredSearchTest,
    ::testing::Values(IndexType::Hnsw, IndexType::BruteForce),
    [](const auto& info) { return info.param == IndexType::Hnsw ? "Hnsw" : "BruteForce"; });

TEST_P(FilteredSearchTest, NoFilterIsTheSameAsBefore) {
    for (const auto& q : Queries(3)) {
        const auto a = collection.Search(q, 10);
        const auto b = collection.Search(q, 10, Filter::All());
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i].id, b[i].id);
    }
}

TEST_P(FilteredSearchTest, ResultsAlwaysMatchTheFilter) {
    const std::vector<Filter> filters = {
        Filter::Eq("lang", "en"),                                     // 50%: graph search
        Filter::Gt("year", std::int64_t{2019}),                        // 20%
        Filter::Eq("group", std::int64_t{7}),                          // 1%: exact fallback
        Filter::And({Filter::Eq("lang", "de"), Filter::Lt("year", std::int64_t{2005})}),
    };
    for (const auto& f : filters)
        for (const auto& q : Queries(5)) {
            const auto results = collection.Search(q, 10, f);
            EXPECT_EQ(results.size(), 10u);
            ExpectAllMatch(collection, results, f);
        }
}

TEST_P(FilteredSearchTest, HighRecallAgainstExactFilteredSearch) {
    const std::vector<Filter> filters = {
        Filter::Eq("lang", "en"),                    // 50%: graph
        Filter::Gt("year", std::int64_t{2019}),       // 20%: graph
        Filter::Eq("group", std::int64_t{42}),        // 1%:  exact
    };
    for (const auto& f : filters) {
        double total = 0;
        const auto queries = Queries(20);
        for (const auto& q : queries)
            total += Recall(collection.Search(q, 10, f), Exact(collection, q, 10, f));
        const double recall = total / queries.size();
        RecordProperty("recall", std::to_string(recall));
        EXPECT_GE(recall, 0.95);
    }
}

TEST_P(FilteredSearchTest, StrictFilterIsExact) {
    // 1% of vectors match: answered by exact search, so results are identical.
    const Filter f = Filter::Eq("group", std::int64_t{3});
    for (const auto& q : Queries(5)) {
        const auto got = collection.Search(q, 10, f);
        const auto want = Exact(collection, q, 10, f);
        ASSERT_EQ(got.size(), want.size());
        for (std::size_t i = 0; i < got.size(); ++i) EXPECT_EQ(got[i].id, want[i].id);
    }
}

TEST_P(FilteredSearchTest, FewerMatchesThanTopKReturnsAllMatches) {
    // group 5 and year 2005: ids with id % 100 == 5 and id % 25 == 5 -> every 100th from 5.
    const Filter f = Filter::And({Filter::Eq("group", std::int64_t{5}),
                                  Filter::Eq("year", std::int64_t{2005})});
    std::size_t matching = 0;
    for (std::uint64_t id = 1; id <= kCount; ++id)
        matching += f.Matches(MetaFor(id)) ? 1 : 0;
    ASSERT_GT(matching, 0u);
    ASSERT_LT(matching, 50u);

    const auto results = collection.Search(Queries(1)[0], 50, f);
    EXPECT_EQ(results.size(), matching);
    ExpectAllMatch(collection, results, f);
}

TEST_P(FilteredSearchTest, NoMatchesReturnsNothing) {
    EXPECT_TRUE(collection.Search(Queries(1)[0], 10, Filter::Eq("lang", "fr")).empty());
    EXPECT_TRUE(collection.Search(Queries(1)[0], 10, Filter::Exists("author")).empty());
}

TEST_P(FilteredSearchTest, DeletedVectorsStayHiddenWithAFilter) {
    Collection own(TestSchema(GetParam()));    // this test changes the data: its own copy
    Fill(own);

    const Filter f = Filter::Eq("lang", "en");
    const Vector q = Queries(1)[0];
    const auto before = own.Search(q, 10, f);
    ASSERT_EQ(before.size(), 10u);

    for (const auto& r : before) own.RemoveVector(r.id);

    const auto after = own.Search(q, 10, f);
    EXPECT_EQ(after.size(), 10u);
    ExpectAllMatch(own, after, f);
    for (const auto& r : after)
        for (const auto& gone : before)
            EXPECT_NE(r.id, gone.id) << "deleted id returned";
}

TEST_P(FilteredSearchTest, ResultsAreBestFirst) {
    const auto results = collection.Search(Queries(1)[0], 20, Filter::Eq("lang", "de"));
    for (std::size_t i = 1; i < results.size(); ++i)
        EXPECT_GE(results[i - 1].score, results[i].score);
}

TEST_P(FilteredSearchTest, UpsertedMetadataIsUsed) {
    Collection own(TestSchema(GetParam()));
    Fill(own);

    // Move one vector into a group nobody else has: only it may match.
    const Vector* v = own.GetVector(10);
    ASSERT_NE(v, nullptr);
    own.Upsert(Vector(10, v->m_values, Metadata{{"group", Value{std::int64_t{999}}}}));

    const auto results = own.Search(Queries(1)[0], 5, Filter::Eq("group", std::int64_t{999}));
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].id, 10u);
}

TEST(FilteredSearchDurableTest, FilterWorksThroughDurableCollectionAndAfterReopen) {
    namespace fs = std::filesystem;
    using vortex::storage::DurableCollection;
    const fs::path dir = fs::temp_directory_path() / "vortex_FilteredSearchDurableTest";
    fs::remove_all(dir);

    const Filter f = Filter::Gt("year", std::int64_t{2019});
    std::vector<std::uint64_t> before;
    {
        auto d = DurableCollection::Create(dir, CollectionSchema{.dimension = kDim});
        std::mt19937 rng(5);
        for (std::uint64_t id = 1; id <= 300; ++id)
            d.AddVector(RandomVector(id, rng));
        for (const auto& r : d.Search(Queries(1)[0], 10, f)) {
            EXPECT_TRUE(f.Matches(MetaFor(r.id)));
            before.push_back(r.id);
        }
    }
    {
        auto d = DurableCollection::Open(dir);   // metadata was replayed from the log
        std::vector<std::uint64_t> after;
        for (const auto& r : d.Search(Queries(1)[0], 10, f))
            after.push_back(r.id);
        EXPECT_EQ(after.size(), 10u);
        std::set<std::uint64_t> a(after.begin(), after.end()), b(before.begin(), before.end());
        EXPECT_EQ(a, b);
    }
    fs::remove_all(dir);
}
