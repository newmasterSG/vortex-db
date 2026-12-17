#include <gtest/gtest.h>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "vortex/storage/binary_io.hpp"

using namespace vortex::storage;

template <typename T>
class BinaryIoTypedTest : public ::testing::Test {};

using PodTypes = ::testing::Types<
    std::int8_t, std::uint8_t,
    std::int32_t, std::uint32_t,
    std::int64_t, std::uint64_t,
    float, double>;

TYPED_TEST_SUITE(BinaryIoTypedTest, PodTypes);

TYPED_TEST(BinaryIoTypedTest, PodRoundTripPreservesMinAndMax) {
    std::stringstream stream;

    io::writePod(stream, std::numeric_limits<TypeParam>::min());
    io::writePod(stream, std::numeric_limits<TypeParam>::max());

    EXPECT_EQ(io::readPod<TypeParam>(stream), std::numeric_limits<TypeParam>::min());
    EXPECT_EQ(io::readPod<TypeParam>(stream), std::numeric_limits<TypeParam>::max());
}

TYPED_TEST(BinaryIoTypedTest, PodWritesExactlySizeofBytes) {
    std::stringstream stream;
    io::writePod(stream, TypeParam{});

    EXPECT_EQ(stream.str().size(), sizeof(TypeParam));
}

TYPED_TEST(BinaryIoTypedTest, ArrayRoundTrip) {
    const std::vector<TypeParam> original = {TypeParam{1}, TypeParam{2}, TypeParam{3}};
    std::stringstream stream;

    io::writeArray(stream, original.data(), original.size());

    std::vector<TypeParam> loaded(original.size());
    io::readArray(stream, loaded.data(), loaded.size());

    EXPECT_EQ(loaded, original);
}

TYPED_TEST(BinaryIoTypedTest, ReadPodThrowsOnTruncatedStream) {
    // One byte fewer than needed.
    std::stringstream stream(std::string(sizeof(TypeParam) - 1, '\0'));

    EXPECT_THROW(io::readPod<TypeParam>(stream), std::runtime_error);
}

// ---------------------------------------------------------------------------
// Plain tests for cases that are not per-type.
// ---------------------------------------------------------------------------
TEST(BinaryIoTest, ReadArrayThrowsOnTruncatedStream) {
    std::stringstream stream;
    io::writePod(stream, 1.0f);              // only 1 float available

    std::vector<float> values(3);
    EXPECT_THROW(io::readArray(stream, values.data(), values.size()), std::runtime_error);
}

TEST(BinaryIoTest, EmptyArrayWritesNothing) {
    std::stringstream stream;
    io::writeArray<float>(stream, nullptr, 0);

    EXPECT_TRUE(stream.str().empty());
}

TEST(BinaryIoTest, ValuesAreReadInWriteOrder) {
    std::stringstream stream;
    io::writePod(stream, std::int32_t{42});
    io::writePod(stream, 3.5f);
    io::writePod(stream, std::uint64_t{7});

    EXPECT_EQ(io::readPod<std::int32_t>(stream), 42);
    EXPECT_FLOAT_EQ(io::readPod<float>(stream), 3.5f);
    EXPECT_EQ(io::readPod<std::uint64_t>(stream), 7u);
}
