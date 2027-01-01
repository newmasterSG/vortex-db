#include <gtest/gtest.h>
#include <stdexcept>
#include <cmath>

#include "vortex/core/distance.hpp"

using namespace vortex::core;

// ---------- Euclidean ----------

TEST(EuclideanTest, ClassicThreeFourFive) {
    Vector a(1, {0.0f, 0.0f});
    Vector b(2, {3.0f, 4.0f});
    EXPECT_FLOAT_EQ(Distance::Euclidean(a, b), 5.0f);
}

TEST(EuclideanTest, SameVectorIsZero) {
    Vector a(1, {1.5f, -2.0f, 7.0f});
    EXPECT_FLOAT_EQ(Distance::Euclidean(a, a), 0.0f);
}

TEST(EuclideanTest, IsSymmetric) {
    Vector a(1, {1.0f, 2.0f, 3.0f});
    Vector b(2, {-4.0f, 0.5f, 9.0f});
    EXPECT_FLOAT_EQ(Distance::Euclidean(a, b), Distance::Euclidean(b, a));
}

TEST(EuclideanTest, DimensionMismatchThrows) {
    Vector a(1, {1.0f, 2.0f});
    Vector b(2, {1.0f, 2.0f, 3.0f});
    EXPECT_THROW(Distance::Euclidean(a, b), std::invalid_argument);
}

TEST(EuclideanTest, EmptyVectorsAreZero) {
    Vector a(1, {});
    Vector b(2, {});
    EXPECT_FLOAT_EQ(Distance::Euclidean(a, b), 0.0f);
}

// ---------- DotProduct ----------

TEST(DotProductTest, BasicValues) {
    Vector a(1, {1.0f, 2.0f, 3.0f});
    Vector b(2, {4.0f, 5.0f, 6.0f});
    EXPECT_FLOAT_EQ(Distance::DotProduct(a, b), 32.0f); // 4 + 10 + 18
}

TEST(DotProductTest, PerpendicularIsZero) {
    Vector a(1, {1.0f, 0.0f});
    Vector b(2, {0.0f, 1.0f});
    EXPECT_FLOAT_EQ(Distance::DotProduct(a, b), 0.0f);
}

TEST(DotProductTest, HandlesNegatives) {
    Vector a(1, {-1.0f, 2.0f});
    Vector b(2, {3.0f, -4.0f});
    EXPECT_FLOAT_EQ(Distance::DotProduct(a, b), -11.0f); // -3 + -8
}

TEST(DotProductTest, DimensionMismatchThrows) {
    Vector a(1, {1.0f});
    Vector b(2, {1.0f, 2.0f});
    EXPECT_THROW(Distance::DotProduct(a, b), std::invalid_argument);
}

TEST(VectorTest, NormIsStoredOnConstruction) {
    EXPECT_FLOAT_EQ(Vector(1, {3.0f, 4.0f}).m_norm, 5.0f);
    EXPECT_FLOAT_EQ(Vector(2, {0.0f, 0.0f}).m_norm, 0.0f);
}

// ---------- Magnitude ----------

TEST(MagnitudeTest, ThreeFourIsFive) {
    Vector v(1, {3.0f, 4.0f});
    EXPECT_FLOAT_EQ(Distance::Magnitude(v), 5.0f);
}

TEST(MagnitudeTest, ZeroVectorIsZero) {
    Vector v(1, {0.0f, 0.0f, 0.0f});
    EXPECT_FLOAT_EQ(Distance::Magnitude(v), 0.0f);
}

TEST(MagnitudeTest, NegativeValuesArePositive) {
    Vector v(1, {-3.0f, -4.0f});
    EXPECT_FLOAT_EQ(Distance::Magnitude(v), 5.0f);
}

TEST(MagnitudeTest, LargeValuesWithinFloatRange) {
    // 3e18^2 + 4e18^2 = 2.5e37, still fits in float (max ~3.4e38)
    Vector v(1, {3e18f, 4e18f});
    EXPECT_FLOAT_EQ(Distance::Magnitude(v), 5e18f);
}

TEST(MagnitudeTest, VeryLargeValuesDoNotOverflow) {
    // 3e20^2 = 9e40 overflows float -> current implementation returns inf.
    // The true length (5e20) fits in a float, so this documents the desired behavior.
    Vector v(1, {3e20f, 4e20f});
    float result = Distance::Magnitude(v);
    EXPECT_TRUE(std::isfinite(result));
    EXPECT_FLOAT_EQ(result, 5e20f);
}

// ---------- CosineSimilarity ----------

TEST(CosineSimilarityTest, SameDirectionIsOne) {
    Vector a(1, {1.0f, 1.0f});
    Vector b(2, {5.0f, 5.0f});
    EXPECT_NEAR(Distance::CosineSimilarity(a, b), 1.0f, 1e-5f);
}

TEST(CosineSimilarityTest, PerpendicularIsZero) {
    Vector a(1, {1.0f, 0.0f});
    Vector b(2, {0.0f, 1.0f});
    EXPECT_NEAR(Distance::CosineSimilarity(a, b), 0.0f, 1e-5f);
}

TEST(CosineSimilarityTest, OppositeIsMinusOne) {
    Vector a(1, {1.0f, 2.0f});
    Vector b(2, {-1.0f, -2.0f});
    EXPECT_NEAR(Distance::CosineSimilarity(a, b), -1.0f, 1e-5f);
}

TEST(CosineSimilarityTest, ZeroVectorThrows) {
    Vector a(1, {1.0f, 2.0f});
    Vector zero(2, {0.0f, 0.0f});
    EXPECT_THROW(Distance::CosineSimilarity(a, zero), std::invalid_argument);
}

TEST(CosineSimilarityTest, DimensionMismatchThrows) {
    Vector a(1, {1.0f, 2.0f});
    Vector b(2, {1.0f, 2.0f, 3.0f});
    EXPECT_THROW(Distance::CosineSimilarity(a, b), std::invalid_argument);
}