#include <gtest/gtest.h>
#include <stdexcept>
#include "vortex/index/hnsw_node.hpp"

using vortex::index::HnswNode;

// ---------- Construction: a node of level L lives on layers 0..L ----------

TEST(HnswNodeTest, StoresVectorIdAndLevel) {
    HnswNode node(7, 2);
    EXPECT_EQ(node.GetVectorId(), 7u);
    EXPECT_EQ(node.GetLevel(), 2u);
}

TEST(HnswNodeTest, HasLayersFromZeroUpToItsLevel) {
    HnswNode node(0, 2);
    EXPECT_TRUE(node.HasLayer(0));
    EXPECT_TRUE(node.HasLayer(1));
    EXPECT_TRUE(node.HasLayer(2));
    EXPECT_FALSE(node.HasLayer(3));
}

TEST(HnswNodeTest, LevelZeroNodeHasOnlyLayerZero) {
    HnswNode node(0, 0);
    EXPECT_EQ(node.GetLevel(), 0u);
    EXPECT_TRUE(node.HasLayer(0));
    EXPECT_FALSE(node.HasLayer(1));
}

TEST(HnswNodeTest, NewNodeHasNoNeighbors) {
    HnswNode node(0, 2);
    EXPECT_TRUE(node.GetNeighbors(0).empty());
    EXPECT_TRUE(node.GetNeighbors(1).empty());
    EXPECT_TRUE(node.GetNeighbors(2).empty());
}

// ---------- AddNeighbor ----------

TEST(HnswNodeTest, AddNeighborAppearsOnlyOnThatLayer) {
    HnswNode node(0, 1);
    node.AddNeighbor(1, 5);

    ASSERT_EQ(node.GetNeighbors(1).size(), 1u);
    EXPECT_EQ(node.GetNeighbors(1)[0], 5u);
    EXPECT_TRUE(node.GetNeighbors(0).empty());   // layers are independent
}

TEST(HnswNodeTest, AddNeighborKeepsInsertionOrder) {
    HnswNode node(0, 0);
    node.AddNeighbor(0, 3);
    node.AddNeighbor(0, 1);
    node.AddNeighbor(0, 2);

    const auto& n = node.GetNeighbors(0);
    ASSERT_EQ(n.size(), 3u);
    EXPECT_EQ(n[0], 3u);
    EXPECT_EQ(n[1], 1u);
    EXPECT_EQ(n[2], 2u);
}

TEST(HnswNodeTest, AddNeighborOnMissingLayerThrows) {
    HnswNode node(0, 1);
    EXPECT_THROW(node.AddNeighbor(2, 5), std::out_of_range);
}

TEST(HnswNodeTest, GetNeighborsOnMissingLayerThrows) {
    HnswNode node(0, 1);
    EXPECT_THROW(node.GetNeighbors(2), std::out_of_range);
}

// ---------- RemoveNeighbor ----------

TEST(HnswNodeTest, RemoveExistingNeighborReturnsTrueAndRemovesIt) {
    HnswNode node(0, 0);
    node.AddNeighbor(0, 3);
    node.AddNeighbor(0, 4);

    EXPECT_TRUE(node.RemoveNeighbor(0, 3));

    const auto& n = node.GetNeighbors(0);
    ASSERT_EQ(n.size(), 1u);
    EXPECT_EQ(n[0], 4u);
}

TEST(HnswNodeTest, RemoveMissingNeighborReturnsFalseAndChangesNothing) {
    HnswNode node(0, 0);
    node.AddNeighbor(0, 3);

    EXPECT_FALSE(node.RemoveNeighbor(0, 9));
    EXPECT_EQ(node.GetNeighbors(0).size(), 1u);
}

TEST(HnswNodeTest, RemoveNeighborOnlyAffectsThatLayer) {
    HnswNode node(0, 1);
    node.AddNeighbor(0, 3);
    node.AddNeighbor(1, 3);

    EXPECT_TRUE(node.RemoveNeighbor(1, 3));
    EXPECT_TRUE(node.GetNeighbors(1).empty());
    EXPECT_EQ(node.GetNeighbors(0).size(), 1u);  // layer 0 untouched
}

TEST(HnswNodeTest, RemoveNeighborOnMissingLayerThrows) {
    HnswNode node(0, 0);
    EXPECT_THROW(node.RemoveNeighbor(1, 3), std::out_of_range);
}
