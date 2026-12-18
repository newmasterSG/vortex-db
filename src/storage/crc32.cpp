#include "vortex/storage/crc32.hpp"
#include <array>

namespace vortex::storage {
    namespace {
        // Table of 256 precomputed values, built once on first use.
        const std::array<std::uint32_t, 256>& Table() {
            static const auto table = [] {
                std::array<std::uint32_t, 256> t{};
                for (std::uint32_t i = 0; i < 256; ++i) {
                    std::uint32_t c = i;
                    for (int k = 0; k < 8; ++k)
                        c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : (c >> 1);
                    t[i] = c;
                }
                return t;
            }();
            return table;
        }
    }

    std::uint32_t Crc32(const void* data, std::size_t size) {
        const auto* p = static_cast<const unsigned char*>(data);
        std::uint32_t crc = 0xFFFFFFFFu;
        for (std::size_t i = 0; i < size; ++i)
            crc = Table()[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
        return crc ^ 0xFFFFFFFFu;
    }
}