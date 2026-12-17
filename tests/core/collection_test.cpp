#include <gtest/gtest.h>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include "vortex/core/collection.hpp"
#include "vortex/core/distance.hpp"

using namespace vortex::core;
using vortex::index::MetricType;

class CollectionTest : public ::testing::Test {
        protected:
        Collection collection {CollectionSchema{.dimension = 2}};

        void SetUp() override {
            collection.AddVector(Vector(1, {1.0f, 0.0f}));
            collection.AddVector(Vector(2, {0.0f, 1.0f}));
            collection.AddVector(Vector(3, {1.0f, 1.0f}));
        }
};

// ---------- Construction & schema ----------

TEST(CollectionCtorTest, ThrowsOnInvalidDimension) {
    EXPECT_THROW(Collection(CollectionSchema{.dimension = 0}), std::invalid_argument);
    EXPECT_THROW(Collection(CollectionSchema{.dimension = Collection::kMaxDimension + 1}),
                 std::invalid_argument);
    EXPECT_NO_THROW(Collection(CollectionSchema{.dimension = Collection::kMaxDimension}));
}

TEST(CollectionCtorTest, SchemaWithOnlyDimensionUsesDefaults) {
    Collection c(CollectionSchema{.dimension = 3});
    EXPECT_EQ(c.GetDimension(), 3u);
    EXPECT_EQ(c.GetSchema().name, "");
    EXPECT_EQ(c.GetSchema().metric, MetricType::Cosine);
    EXPECT_EQ(c.GetSchema().hnsw.M, 16u);
}

TEST(CollectionCtorTest, SchemaCtorKeepsAllFields) {
    Collection c(CollectionSchema{
        .name = "docs",
        .dimension = 384,
        .metric = MetricType::Euclidean,
        .hnsw = {.M = 32, .efConstruction = 400, .efSearch = 64},
    });

    EXPECT_EQ(c.GetSchema().name, "docs");
    EXPECT_EQ(c.GetDimension(), 384u);
    EXPECT_EQ(c.GetSchema().metric, MetricType::Euclidean);
    EXPECT_EQ(c.GetSchema().hnsw.M, 32u);
    EXPECT_EQ(c.GetSchema().hnsw.efConstruction, 400u);
    EXPECT_EQ(c.GetSchema().hnsw.efSearch, 64u);
}

TEST(CollectionCtorTest, SchemaCtorValidatesDimension) {
    EXPECT_THROW(Collection(CollectionSchema{.name = "x", .dimension = 0}), std::invalid_argument);
}

// ---------- Add / Get ----------

TEST_F(CollectionTest, GetVectorReturnsAddedVector) {
    const Vector* v = collection.GetVector(2);
    ASSERT_NE(v, nullptr);
    EXPECT_EQ(v->m_Id, 2u);
    EXPECT_FLOAT_EQ(v->GetValue(1), 1.0f);
}

TEST_F(CollectionTest, GetVectorReturnsNullForUnknownId) {
    EXPECT_EQ(collection.GetVector(999), nullptr);
}

TEST_F(CollectionTest, AddDuplicateIdThrows) {
    EXPECT_THROW(collection.AddVector(Vector(1, {5.0f, 5.0f})), std::invalid_argument);
}

TEST_F(CollectionTest, AddWrongDimensionThrows) {
    EXPECT_THROW(collection.AddVector(Vector(10, {1.0f, 2.0f, 3.0f})), std::invalid_argument);
}

// GetVector must hand out read-only access, even on a non-const collection:
// editing m_Id or m_values in place would break the collection's invariants.
static_assert(std::is_same_v<decltype(std::declval<Collection&>().GetVector(1)), const Vector*>,
              "GetVector must return const Vector*");

TEST_F(CollectionTest, ChangeVectorThroughCopyAndUpsert) {
    // The supported way to edit: copy, change the copy, Upsert it back.
    Vector updated = *collection.GetVector(3);
    updated.m_metadata["tag"] = std::string("edited");
    collection.Upsert(std::move(updated));

    const Vector* v = collection.GetVector(3);
    ASSERT_NE(v, nullptr);
    EXPECT_EQ(std::get<std::string>(v->m_metadata.at("tag")), "edited");
    EXPECT_EQ(collection.Count(), 3u);
}

TEST(CollectionIdTest, AcceptsFull64BitIds) {
    constexpr std::uint64_t big = std::numeric_limits<std::uint64_t>::max();
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(big, {1.0f, 2.0f}));
    c.AddVector(Vector(big - 1, {3.0f, 4.0f}));

    ASSERT_NE(c.GetVector(big), nullptr);
    EXPECT_EQ(c.GetVector(big)->m_Id, big);
    EXPECT_FLOAT_EQ(c.GetVector(big - 1)->GetValue(0), 3.0f);
}

TEST(CollectionIdTest, ManyVectorsAreAllFindable) {
    // With the id -> slot map this is fast; with a linear scan it would be ~50M comparisons.
    constexpr std::uint64_t n = 10'000;
    Collection c(CollectionSchema{.dimension = 1});
    for (std::uint64_t id = 0; id < n; ++id)
        c.AddVector(Vector(id * 7, {static_cast<float>(id)}));

    EXPECT_EQ(c.Count(), n);
    for (std::uint64_t id = 0; id < n; ++id) {
        const Vector* v = c.GetVector(id * 7);
        ASSERT_NE(v, nullptr);
        EXPECT_FLOAT_EQ(v->GetValue(0), static_cast<float>(id));
    }
}

// ---------- Remove (tombstones) ----------

TEST_F(CollectionTest, RemoveVectorDeletesIt) {
    EXPECT_TRUE(collection.RemoveVector(1));
    EXPECT_EQ(collection.GetVector(1), nullptr);
    EXPECT_FALSE(collection.Contains(1));
}

TEST_F(CollectionTest, RemoveUnknownIdDoesNothing) {
    EXPECT_FALSE(collection.RemoveVector(999));
    EXPECT_EQ(collection.Count(), 3u);
}

TEST_F(CollectionTest, RemoveTwiceReturnsFalseSecondTime) {
    EXPECT_TRUE(collection.RemoveVector(2));
    EXPECT_FALSE(collection.RemoveVector(2));
    EXPECT_EQ(collection.DeletedCount(), 1u);
}

TEST_F(CollectionTest, RemoveKeepsSlotsInPlace) {
    collection.RemoveVector(2);   // slot 1

    // Nothing moved: slot 2 still holds id 3, so an index pointing at slot 2 stays correct.
    EXPECT_EQ(collection.SlotCount(), 3u);
    EXPECT_EQ(collection.Count(), 2u);
    EXPECT_EQ(collection.DeletedCount(), 1u);
    EXPECT_FALSE(collection.IsDeleted(0));
    EXPECT_TRUE(collection.IsDeleted(1));
    EXPECT_FALSE(collection.IsDeleted(2));
    EXPECT_EQ(collection.GetVectors()[2].m_Id, 3u);

    // Other ids still resolve correctly.
    ASSERT_NE(collection.GetVector(3), nullptr);
    EXPECT_FLOAT_EQ(collection.GetVector(3)->GetValue(0), 1.0f);
}

TEST_F(CollectionTest, RemovedIdCanBeReused) {
    collection.RemoveVector(1);
    ASSERT_NO_THROW(collection.AddVector(Vector(1, {0.5f, 0.5f})));

    const Vector* v = collection.GetVector(1);
    ASSERT_NE(v, nullptr);
    EXPECT_FLOAT_EQ(v->GetValue(0), 0.5f);
    EXPECT_EQ(collection.Count(), 3u);
    EXPECT_EQ(collection.SlotCount(), 4u);   // re-added into a new slot; old one is a tombstone
}

// ---------- Upsert ----------

TEST_F(CollectionTest, UpsertInsertsNewId) {
    collection.Upsert(Vector(4, {2.0f, 2.0f}));
    EXPECT_EQ(collection.Count(), 4u);
    EXPECT_EQ(collection.DeletedCount(), 0u);
    ASSERT_NE(collection.GetVector(4), nullptr);
}

TEST_F(CollectionTest, UpsertReplacesExistingId) {
    collection.Upsert(Vector(2, {9.0f, 9.0f}));

    EXPECT_EQ(collection.Count(), 3u);
    EXPECT_EQ(collection.DeletedCount(), 1u);
    EXPECT_TRUE(collection.IsDeleted(1));              // old slot of id 2
    ASSERT_NE(collection.GetVector(2), nullptr);
    EXPECT_FLOAT_EQ(collection.GetVector(2)->GetValue(0), 9.0f);
}

TEST_F(CollectionTest, UpsertWrongDimensionThrowsAndKeepsOld) {
    EXPECT_THROW(collection.Upsert(Vector(2, {1.0f, 2.0f, 3.0f})), std::invalid_argument);

    EXPECT_EQ(collection.DeletedCount(), 0u);
    ASSERT_NE(collection.GetVector(2), nullptr);
    EXPECT_FLOAT_EQ(collection.GetVector(2)->GetValue(1), 1.0f);
}

// ---------- Compact ----------

TEST_F(CollectionTest, CompactDropsTombstonesAndKeepsLiveVectors) {
    collection.RemoveVector(1);
    collection.Upsert(Vector(3, {7.0f, 7.0f}));
    ASSERT_EQ(collection.SlotCount(), 4u);

    collection.Compact();

    EXPECT_EQ(collection.SlotCount(), 2u);
    EXPECT_EQ(collection.Count(), 2u);
    EXPECT_EQ(collection.DeletedCount(), 0u);
    EXPECT_EQ(collection.GetVector(1), nullptr);
    ASSERT_NE(collection.GetVector(2), nullptr);
    ASSERT_NE(collection.GetVector(3), nullptr);
    EXPECT_FLOAT_EQ(collection.GetVector(3)->GetValue(0), 7.0f);
    for (std::size_t slot = 0; slot < collection.SlotCount(); ++slot)
        EXPECT_FALSE(collection.IsDeleted(slot));
}

TEST_F(CollectionTest, CompactCountsOnlyRealCompactions) {
    EXPECT_EQ(collection.GetCompactionCount(), 0u);
    collection.Compact();                          // nothing deleted: no renumbering
    EXPECT_EQ(collection.GetCompactionCount(), 0u);

    collection.RemoveVector(1);
    collection.Compact();
    EXPECT_EQ(collection.GetCompactionCount(), 1u);
}

TEST_F(CollectionTest, AddAfterCompactWorks) {
    collection.RemoveVector(2);
    collection.Compact();
    collection.AddVector(Vector(2, {4.0f, 4.0f}));

    EXPECT_EQ(collection.Count(), 3u);
    ASSERT_NE(collection.GetVector(2), nullptr);
    EXPECT_FLOAT_EQ(collection.GetVector(2)->GetValue(0), 4.0f);
}

// ---------- Metadata ----------

TEST(CollectionMetadataTest, MetadataIsStoredWithVector) {
    Collection c(CollectionSchema{.dimension = 2});
    c.AddVector(Vector(1, {1.0f, 0.0f}, {
        {"title",  std::string("How to cook pasta")},
        {"year",   std::int64_t{2024}},
        {"rating", 4.5},
        {"public", true},
    }));

    const Vector* v = c.GetVector(1);
    ASSERT_NE(v, nullptr);
    ASSERT_EQ(v->m_metadata.size(), 4u);
    EXPECT_EQ(std::get<std::string>(v->m_metadata.at("title")), "How to cook pasta");
    EXPECT_EQ(std::get<std::int64_t>(v->m_metadata.at("year")), 2024);
    EXPECT_DOUBLE_EQ(std::get<double>(v->m_metadata.at("rating")), 4.5);
    EXPECT_TRUE(std::get<bool>(v->m_metadata.at("public")));
}

TEST(CollectionMetadataTest, VectorWithoutMetadataHasEmptyMap) {
    Vector v(1, {1.0f});
    EXPECT_TRUE(v.m_metadata.empty());
}
