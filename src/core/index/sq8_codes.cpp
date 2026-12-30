#include "vortex/index/sq8_codes.hpp"
#include "vortex/core/distance.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace vortex::index {
    std::size_t Sq8Codes::BytesPerVector(std::size_t dimension) {
        return sizeof(Header) + dimension;
    }

    void Sq8Codes::Reset(std::size_t dimension) {
        m_dimension = dimension;
        m_stride    = BytesPerVector(dimension);
        m_bytes.clear();
    }

    void Sq8Codes::Set(std::size_t position, const float* values) {
        if (m_bytes.size() < (position + 1) * m_stride)
            m_bytes.resize((position + 1) * m_stride);
        EncodeTo(m_bytes.data() + position * m_stride, values);
    }

    std::vector<std::uint8_t> Sq8Codes::Encode(const float* values) const {
        std::vector<std::uint8_t> out(m_stride);
        EncodeTo(out.data(), values);
        return out;
    }

    void Sq8Codes::EncodeTo(std::uint8_t* out, const float* values) const {
        const auto [lowest, highest] = std::minmax_element(values, values + m_dimension);
        const bool finite = std::all_of(values, values + m_dimension, [](float v) { return std::isfinite(v); });

        Header h {};
        // In double: highest - lowest can be too large for a float.
        const double min  = *lowest;
        const double step = (static_cast<double>(*highest) - min) / 255.0;
        std::uint8_t* codes = out + sizeof(Header);
        double sumSq = 0.0;
        for (std::size_t i = 0; i < m_dimension; ++i) {
            // step is 0 if all values are equal; then every code is 0.
            const double code = finite && step > 0.0 ? std::round((values[i] - min) / step) : 0.0;
            codes[i] = static_cast<std::uint8_t>(std::clamp(code, 0.0, 255.0));
            h.sum += codes[i];
            sumSq += static_cast<double>(codes[i]) * codes[i];
        }

        h.min  = static_cast<float>(min);
        h.step = static_cast<float>(step);
        // The sum of (min + step * code)², multiplied out.
        h.normSq = static_cast<double>(m_dimension) * h.min * h.min
                 + 2.0 * h.min * h.step * h.sum
                 + static_cast<double>(h.step) * h.step * sumSq;
        // Infinity or NaN in the vector: a NaN norm makes every score -infinity.
        if (!finite)
            h.normSq = std::numeric_limits<double>::quiet_NaN();
        h.norm = static_cast<float>(std::sqrt(std::max(h.normSq, 0.0)));
        if (!finite)
            h.norm = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(out, &h, sizeof h);
    }

    float Sq8Codes::Score(MetricType metric, const std::vector<std::uint8_t>& query, std::size_t position) const {
        const std::uint8_t* stored = m_bytes.data() + position * m_stride;
        Header a, b;
        std::memcpy(&a, query.data(), sizeof a);
        std::memcpy(&b, stored, sizeof b);

        // The dot product of (a.min + a.step * x) and (b.min + b.step * y), multiplied out:
        // only sum(x * y) depends on both vectors, and it needs whole numbers only.
        const double codesDot = core::Distance::DotUnchecked(
            query.data() + sizeof(Header), stored + sizeof(Header), m_dimension);
        const double dot = static_cast<double>(m_dimension) * a.min * b.min
                         + static_cast<double>(a.min) * b.step * b.sum
                         + static_cast<double>(b.min) * a.step * a.sum
                         + static_cast<double>(a.step) * b.step * codesDot;

        double score = 0.0;
        switch (metric) {
            case MetricType::Cosine:     score = dot / (static_cast<double>(a.norm) * b.norm); break;
            case MetricType::DotProduct: score = dot; break;
            case MetricType::Euclidean:  score = -std::max(a.normSq + b.normSq - 2.0 * dot, 0.0); break;
        }
        const bool unscorable = std::isnan(a.norm) || std::isnan(b.norm) || std::isnan(score)
                             || (metric == MetricType::Cosine && b.norm == 0.0f);
        return unscorable ? -std::numeric_limits<float>::infinity() : static_cast<float>(score);
    }
}
