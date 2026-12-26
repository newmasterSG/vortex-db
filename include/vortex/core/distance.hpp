#pragma once
#include <cstddef>
#include "vector.hpp"

namespace vortex::core::Distance {
    float Euclidean(const Vector& vector1, const Vector& vector2);
    float CosineSimilarity(const Vector& vector1, const Vector& vector2);
    float DotProduct(const Vector& vector1, const Vector& vector2);
    float Magnitude(const Vector& vector);

    // For the search loop: no dimension check, so the caller must make sure that
    // both arrays hold at least n values.
    float DotUnchecked(const float* a, const float* b, std::size_t n);
    float SquaredEuclideanUnchecked(const float* a, const float* b, std::size_t n);
}