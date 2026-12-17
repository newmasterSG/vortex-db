#include "vortex/storage/vector_serializer.hpp"
#include "vortex/storage/binary_io.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace vortex::storage {
    using core::Metadata;
    using core::Value;
    using core::Vector;

    namespace {
        // The tag written to disk is the variant's type index. These checks stop the
        // file format from silently changing if someone reorders core::Value.
        enum class ValueTag : std::uint8_t { Int64 = 0, Double = 1, String = 2, Bool = 3 };

        static_assert(std::is_same_v<std::variant_alternative_t<0, Value>, std::int64_t>);
        static_assert(std::is_same_v<std::variant_alternative_t<1, Value>, double>);
        static_assert(std::is_same_v<std::variant_alternative_t<2, Value>, std::string>);
        static_assert(std::is_same_v<std::variant_alternative_t<3, Value>, bool>);
        static_assert(std::variant_size_v<Value> == 4, "new Value type: add a tag here");

        void writeValue(std::ostream& out, const Value& value)
        {
            io::writePod(out, static_cast<std::uint8_t>(value.index()));

            std::visit([&out](const auto& x) {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, std::string>)
                    io::writeString(out, x, VectorSerializer::kMaxStringBytes);
                else if constexpr (std::is_same_v<T, bool>)
                    io::writePod(out, static_cast<std::uint8_t>(x ? 1 : 0));
                else
                    io::writePod(out, x);   // int64_t, double
            }, value);
        }

        Value readValue(std::istream& in)
        {
            switch (static_cast<ValueTag>(io::readPod<std::uint8_t>(in))) {
                case ValueTag::Int64:  return io::readPod<std::int64_t>(in);
                case ValueTag::Double: return io::readPod<double>(in);
                case ValueTag::String: return io::readString(in, VectorSerializer::kMaxStringBytes);
                case ValueTag::Bool: {
                    const auto b = io::readPod<std::uint8_t>(in);
                    if (b > 1)
                        throw std::runtime_error("VectorSerializer: invalid bool value");
                    return b == 1;
                }
            }
            throw std::runtime_error("VectorSerializer: unknown metadata type tag");
        }
    }

    void VectorSerializer::write(std::ostream& out, const Vector& v)
    {
        if (v.m_metadata.size() > kMaxMetadataFields)
            throw std::length_error("VectorSerializer: too many metadata fields");

        io::writePod(out, v.m_Id);
        io::writeArray(out, v.m_values.data(), v.m_values.size());

        io::writePod(out, static_cast<std::uint32_t>(v.m_metadata.size()));
        for (const auto& [key, value] : v.m_metadata) {
            io::writeString(out, key, kMaxKeyBytes);
            writeValue(out, value);
        }
    }

    Vector VectorSerializer::read(std::istream& in, std::uint32_t dimension)
    {
        const auto id = io::readPod<std::uint64_t>(in);

        std::vector<float> values(dimension);
        io::readArray(in, values.data(), values.size());

        const auto fieldCount = io::readPod<std::uint32_t>(in);
        if (fieldCount > kMaxMetadataFields)
            throw std::runtime_error("VectorSerializer: too many metadata fields");

        Metadata metadata;
        metadata.reserve(fieldCount);
        for (std::uint32_t i = 0; i < fieldCount; ++i) {
            std::string key = io::readString(in, kMaxKeyBytes);
            Value value     = readValue(in);
            if (!metadata.emplace(std::move(key), std::move(value)).second)
                throw std::runtime_error("VectorSerializer: duplicate metadata key");
        }

        return Vector(id, std::move(values), std::move(metadata));
    }
}
