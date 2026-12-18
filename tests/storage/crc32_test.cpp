#include <gtest/gtest.h>
#include <string>
#include "vortex/storage/crc32.hpp"

using vortex::storage::Crc32;

TEST(Crc32Test, KnownValue) {
    // The standard check value for CRC-32 (the one ZIP and zlib use).
    EXPECT_EQ(Crc32("123456789", 9), 0xCBF43926u);
}

TEST(Crc32Test, EmptyInputIsZero) {
    EXPECT_EQ(Crc32("", 0), 0u);
}

TEST(Crc32Test, OneFlippedBitChangesIt) {
    std::string s = "hello world";
    const auto before = Crc32(s.data(), s.size());
    for (std::size_t i = 0; i < s.size(); ++i)
        for (int bit = 0; bit < 8; ++bit) {
            std::string damaged = s;
            damaged[i] = static_cast<char>(damaged[i] ^ (1 << bit));
            EXPECT_NE(Crc32(damaged.data(), damaged.size()), before) << "byte " << i << " bit " << bit;
        }
}

TEST(Crc32Test, LeadingZerosMatter) {
    const char a[] = {0, 0, 1};
    const char b[] = {1};
    EXPECT_NE(Crc32(a, sizeof a), Crc32(b, sizeof b));
}
