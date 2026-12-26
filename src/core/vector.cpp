#include "vortex/core/vector.hpp"
#include "vortex/core/distance.hpp"
#include <utility>

namespace vortex::core {
    Vector::Vector(std::uint64_t id, std::vector<float> values, Metadata metadata)
        : m_Id(id),
          m_values(std::move(values)),
          m_dimension(static_cast<std::uint32_t>(m_values.size())),
          m_metadata(std::move(metadata))
    {
        m_norm = Distance::Magnitude(*this);
    }

    float Vector::GetValue(std::size_t index) const
    {
        return m_values[index];
    }
}
