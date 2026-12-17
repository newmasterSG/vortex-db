#pragma once
#include "vector.hpp"

namespace vortex::core::Distance {
    float Euclidean(const Vector& vector1, const Vector& vector2);
    float CosineSimilarity(const Vector& vector1, const Vector& vector2);
    float DotProduct(const Vector& vector1, const Vector& vector2);
    float Magnitude(const Vector& vector);
}