#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace vortex::core {
    // One metadata value. The order of the types matters: Value::index() is
    // written to disk as the type tag, so only ever append new types at the end.
    using Value    = std::variant<std::int64_t, double, std::string, bool>;
    using Metadata = std::unordered_map<std::string, Value>;

    class Vector
    {
    public:
        std::uint64_t      m_Id {};
        std::vector<float> m_values {};
        std::uint32_t      m_dimension {};
        // Length of m_values, computed once in the constructor so cosine search doesn't
        // recompute it per comparison. Goes stale if m_values is edited in place.
        float              m_norm {};
        Metadata           m_metadata {};

        Vector(std::uint64_t id, std::vector<float> values, Metadata metadata = {});

        float GetValue(std::size_t index) const;
    };
}
