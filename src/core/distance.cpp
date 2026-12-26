#include "vortex/core/distance.hpp"
#include <stdexcept>
#include <cmath>

namespace vortex::core::Distance {
    float Euclidean(const Vector& vector1, const Vector& vector2)
    {
        if (vector1.m_dimension != vector2.m_dimension) 
            throw std::invalid_argument("Vector dimension mismatch");

        return std::sqrt(SquaredEuclideanUnchecked(
            vector1.m_values.data(), vector2.m_values.data(), vector1.m_values.size()));
    }

    float CosineSimilarity(const Vector& vector1, const Vector& vector2) 
    {
        if (vector1.m_dimension != vector2.m_dimension) 
            throw std::invalid_argument("Vector dimension mismatch");

        float dotProduct = DotProduct(vector1, vector2);
        float lengthVector1 = Magnitude(vector1);
        float lengthVector2 = Magnitude(vector2);

        if (lengthVector1 == 0.0f || lengthVector2 == 0.0f)
            throw std::invalid_argument("Cosine similarity is undefined for zero vectors");

        return dotProduct / (lengthVector1 * lengthVector2);
    }

    float DotProduct(const Vector& vector1, const Vector& vector2) 
    {
        if (vector1.m_dimension != vector2.m_dimension) 
            throw std::invalid_argument("Vector dimension mismatch");

        return DotUnchecked(
            vector1.m_values.data(), vector2.m_values.data(), vector1.m_values.size());
    }

    float DotUnchecked(const float* a, const float* b, std::size_t n)
    {
        float total = 0.0f;
        for (std::size_t i = 0; i < n; ++i)
            total += a[i] * b[i];
        return total;
    }

    float SquaredEuclideanUnchecked(const float* a, const float* b, std::size_t n)
    {
        float total = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            const float diff = a[i] - b[i];
            total += diff * diff;
        }
        return total;
    }

    float Magnitude(const Vector& vector)
    {
        double totalSum = 0.0;

        for (float value : vector.m_values)
        {
            totalSum += static_cast<double>(value) * value;
        }

        return static_cast<float>(std::sqrt(totalSum));
    }
}
