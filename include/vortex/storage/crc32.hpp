#pragma once
#include <cstddef>
#include <cstdint>

namespace vortex::storage {
    std::uint32_t Crc32(const void* data, std::size_t size);
}