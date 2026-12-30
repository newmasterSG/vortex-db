#include "vortex/core/distance.hpp"
#include <stdexcept>
#include <cmath>
#include "vortex/core/cpu_features.hpp"

// AVX2 exists only on x64 CPUs; elsewhere (ARM) the plain loops are used.
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
    #define VORTEX_X64
    #include <immintrin.h>
#endif

// GCC and Clang allow AVX2 only in functions marked for it. MSVC needs no mark.
#if defined(__GNUC__)
    #define VORTEX_TARGET_AVX2 __attribute__((target("avx2")))
#else
    #define VORTEX_TARGET_AVX2
#endif

namespace vortex::core::Distance {
    // Used only inside this file.
    namespace {
        // Plain loops, one float at a time: they work on every CPU.
        float DotScalar(const float* a, const float* b, std::size_t n)
        {
            float total = 0.0f;
            for (std::size_t i = 0; i < n; ++i)
                total += a[i] * b[i];
            return total;
        }

        float SquaredEuclideanScalar(const float* a, const float* b, std::size_t n)
        {
            float total = 0.0f;
            for (std::size_t i = 0; i < n; ++i) {
                const float diff = a[i] - b[i];
                total += diff * diff;
            }
            return total;
        }

        std::uint32_t DotScalar(const std::uint8_t* a, const std::uint8_t* b, std::size_t n)
        {
            std::uint32_t total = 0;
            for (std::size_t i = 0; i < n; ++i)
                total += static_cast<std::uint32_t>(a[i]) * b[i];
            return total;
        }

#ifdef VORTEX_X64
        const bool kHasAvx2 = CpuHasAvx2();

        VORTEX_TARGET_AVX2
        float DotAvx2(const float* a, const float* b, std::size_t n)
        {
            // Main loop: 8 floats per step
            __m256 sum = _mm256_setzero_ps();
            std::size_t i = 0;
            for (; i + 8 <= n; i += 8) {
                const __m256 x = _mm256_loadu_ps(a + i);
                const __m256 y = _mm256_loadu_ps(b + i);
                sum = _mm256_add_ps(sum, _mm256_mul_ps(x, y));
            }

            // Add the 8 totals into one
            float parts[8];
            _mm256_storeu_ps(parts, sum);
            float total = 0.0f;
            for (float p : parts)
                total += p;

            // Leftovers, when n isn't a multiple of 8
            for (; i < n; ++i)
                total += a[i] * b[i];
            return total;
        }

        VORTEX_TARGET_AVX2
        float SquaredEuclideanAvx2(const float* a, const float* b, std::size_t n)
        {
            __m256 sum = _mm256_setzero_ps();
            std::size_t i = 0;
            for (; i + 8 <= n; i += 8) {
                const __m256 x = _mm256_loadu_ps(a + i);
                const __m256 y = _mm256_loadu_ps(b + i);
                const __m256 diff = _mm256_sub_ps(x, y);
                sum = _mm256_add_ps(sum, _mm256_mul_ps(diff, diff));
            }
            
            float parts[8];
            _mm256_storeu_ps(parts, sum);
            float total = 0.0f;
            for (float p : parts)
                total += p;

            for (; i < n; ++i) {
                const float diff = a[i] - b[i];
                total += diff * diff;
            }
            return total;
        }

        VORTEX_TARGET_AVX2
        std::uint32_t DotAvx2(const std::uint8_t* a, const std::uint8_t* b, std::size_t n)
        {
            // Main loop: 16 bytes per step
            __m256i sum = _mm256_setzero_si256();
            std::size_t i = 0;
            for (; i + 16 <= n; i += 16) {
                // Widen each byte to 16 bits, so the products fit
                const __m256i x = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
                const __m256i y = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
                // madd: 16 products, neighbours added in pairs = 8 sums of 32 bits
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(x, y));
            }

            // Add the 8 totals into one
            std::uint32_t parts[8];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(parts), sum);
            std::uint32_t total = 0;
            for (std::uint32_t p : parts)
                total += p;

            // Leftovers, when n isn't a multiple of 16
            for (; i < n; ++i)
                total += static_cast<std::uint32_t>(a[i]) * b[i];
            return total;
        }
#endif
    }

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
#ifdef VORTEX_X64
        if (kHasAvx2)
            return DotAvx2(a, b, n);
#endif
        return DotScalar(a, b, n);
    }

    std::uint32_t DotUnchecked(const std::uint8_t* a, const std::uint8_t* b, std::size_t n)
    {
#ifdef VORTEX_X64
        if (kHasAvx2)
            return DotAvx2(a, b, n);
#endif
        return DotScalar(a, b, n);
    }

    float SquaredEuclideanUnchecked(const float* a, const float* b, std::size_t n)
    {
#ifdef VORTEX_X64
        if (kHasAvx2)
            return SquaredEuclideanAvx2(a, b, n);
#endif
        return SquaredEuclideanScalar(a, b, n);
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
