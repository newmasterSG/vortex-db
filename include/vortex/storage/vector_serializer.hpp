#pragma once
#include <cstdint>
#include <istream>
#include <ostream>
#include "vortex/core/vector.hpp"

namespace vortex::storage {

    // On-disk layout of one vector (all little-endian, as written by the CPU):
    //   [uint64 id]
    //   [float x dimension]
    //   [uint32 metadata field count]
    //   per field: [string key][uint8 type tag][value]
    //     tag 0 int64  -> [int64]
    //     tag 1 double -> [double]
    //     tag 2 string -> [string]
    //     tag 3 bool   -> [uint8 0 or 1]
    //   where [string] = [uint32 byte length][bytes]
    class VectorSerializer {
        public:
            static constexpr std::uint32_t kMaxMetadataFields = 1024;
            static constexpr std::uint32_t kMaxKeyBytes       = 1024;
            static constexpr std::uint32_t kMaxStringBytes    = 1u << 20;   // 1 MiB per string value

            static void write(std::ostream& out, const core::Vector& v);
            static core::Vector read(std::istream& in, std::uint32_t dimension);
    };
}
