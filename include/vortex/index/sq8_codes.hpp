#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "vortex/index/metric_type.hpp"

namespace vortex::index {
    // SQ8 = scalar quantization to 8 bits: small, slightly rounded copies of vectors.
    //
    // Every vector has its own scale: its smallest value becomes 0, its largest 255,
    // so value ≈ min + step * code. One vector with extreme values can't spoil the
    // precision of the others, and vectors can be added at any time.
    //
    // All copies are in one block of memory, each as [Header][one byte per value].
    // Comparing two needs only a dot product of bytes plus a few multiplications.
    class Sq8Codes {
        public:
            // Removes everything and sets the number of values per vector.
            void Reset(std::size_t dimension);
            bool IsReset() const { return m_stride != 0; }     // Reset must come before anything else
            void Reserve(std::size_t count) { m_bytes.reserve(count * m_stride); }

            // Stores the copy of a vector at `position`, growing if needed.
            void Set(std::size_t position, const float* values);

            // A query in the same form, for Score.
            std::vector<std::uint8_t> Encode(const float* values) const;

            // Approximates Index::Score: higher = closer, for Euclidean the negative
            // SQUARED distance. -infinity if it can't be scored (a zero vector under Cosine).
            float Score(MetricType metric, const std::vector<std::uint8_t>& query, std::size_t position) const;

            // Bytes used for one vector of this dimension.
            static std::size_t BytesPerVector(std::size_t dimension);

        private:
            struct Header {
                double        normSq;   // of the rounded vector: sum of value²
                float         norm;     // its square root
                float         min;      // the value of code 0
                float         step;     // the distance between two codes
                std::uint32_t sum;      // of all codes
            };

            void EncodeTo(std::uint8_t* out, const float* values) const;

            std::size_t               m_dimension = 0;
            std::size_t               m_stride = 0;    // bytes from one vector to the next
            std::vector<std::uint8_t> m_bytes;
    };
}
