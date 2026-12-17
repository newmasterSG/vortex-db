#include <gtest/gtest.h>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include "vortex/storage/binary_io.hpp"
#include "vortex/storage/vector_serializer.hpp"

using namespace vortex::core;
using namespace vortex::storage;

// std::stringstream is an in-memory stream (C#: MemoryStream),
// so these tests never touch the disk.

TEST(VectorSerializerTest, RoundTripPreservesIdAndValues) {
    const Vector original(7, {1.5f, -2.0f, 3.25f});
    std::stringstream stream;

    VectorSerializer::write(stream, original);
    const Vector loaded = VectorSerializer::read(stream, 3);

    EXPECT_EQ(loaded.m_Id, original.m_Id);
    EXPECT_EQ(loaded.m_values, original.m_values);
    EXPECT_EQ(loaded.m_dimension, 3u);
    EXPECT_TRUE(loaded.m_metadata.empty());
}

TEST(VectorSerializerTest, RoundTripPreservesFull64BitId) {
    constexpr std::uint64_t big = std::numeric_limits<std::uint64_t>::max();
    std::stringstream stream;
    VectorSerializer::write(stream, Vector(big, {1.0f}));

    EXPECT_EQ(VectorSerializer::read(stream, 1).m_Id, big);
}

TEST(VectorSerializerTest, WritesIdFloatsAndEmptyMetadataCount) {
    std::stringstream stream;
    VectorSerializer::write(stream, Vector(1, {1.0f, 2.0f}));

    // Format: [uint64 id][float x dimension][uint32 metadata count = 0]
    EXPECT_EQ(stream.str().size(),
              sizeof(std::uint64_t) + 2 * sizeof(float) + sizeof(std::uint32_t));
}

TEST(VectorSerializerTest, MultipleVectorsReadBackInOrder) {
    std::stringstream stream;
    VectorSerializer::write(stream, Vector(1, {1.0f, 2.0f}));
    VectorSerializer::write(stream, Vector(2, {3.0f, 4.0f}, {{"k", std::int64_t{5}}}));

    const Vector first  = VectorSerializer::read(stream, 2);
    const Vector second = VectorSerializer::read(stream, 2);

    EXPECT_EQ(first.m_Id, 1u);
    EXPECT_EQ(second.m_Id, 2u);
    EXPECT_EQ(second.m_values, (std::vector<float>{3.0f, 4.0f}));
    EXPECT_EQ(std::get<std::int64_t>(second.m_metadata.at("k")), 5);
}

TEST(VectorSerializerTest, RoundTripPreservesEveryMetadataType) {
    const Metadata metadata = {
        {"int",      std::int64_t{-42}},
        {"bigint",   std::numeric_limits<std::int64_t>::max()},
        {"double",   3.14159},
        {"string",   std::string("hello")},
        {"empty",    std::string("")},
        {"utf8",     std::string("\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD1\x96\xD1\x82")},  // "Привіт"
        {"true",     true},
        {"false",    false},
    };
    std::stringstream stream;
    VectorSerializer::write(stream, Vector(1, {1.0f}, metadata));

    const Vector loaded = VectorSerializer::read(stream, 1);
    EXPECT_EQ(loaded.m_metadata, metadata);

    // Same value, but the type must survive too: an int 1 is not a bool true.
    EXPECT_TRUE(std::holds_alternative<bool>(loaded.m_metadata.at("true")));
    EXPECT_TRUE(std::holds_alternative<std::int64_t>(loaded.m_metadata.at("int")));
}

TEST(VectorSerializerTest, ReadThrowsOnTruncatedData) {
    std::stringstream stream;
    VectorSerializer::write(stream, Vector(1, {1.0f, 2.0f}));

    // Ask for more floats than were written.
    EXPECT_THROW(VectorSerializer::read(stream, 5), std::runtime_error);
}

TEST(VectorSerializerTest, ReadThrowsOnEmptyStream) {
    std::stringstream stream;
    EXPECT_THROW(VectorSerializer::read(stream, 3), std::runtime_error);
}

TEST(VectorSerializerTest, ReadThrowsOnTruncatedMetadata) {
    std::stringstream full;
    VectorSerializer::write(full, Vector(1, {1.0f}, {{"title", std::string("abcdef")}}));
    const std::string bytes = full.str();

    std::stringstream cut(bytes.substr(0, bytes.size() - 3));   // lose the end of the string
    EXPECT_THROW(VectorSerializer::read(cut, 1), std::runtime_error);
}

// ---------- Corrupt metadata, written by hand ----------

namespace {
    // Writes id + one float, then the caller writes the metadata part.
    std::stringstream VectorPrefix() {
        std::stringstream s;
        io::writePod(s, std::uint64_t{1});
        io::writePod(s, 1.0f);
        return s;
    }
}

TEST(VectorSerializerTest, ReadThrowsOnUnknownTypeTag) {
    auto s = VectorPrefix();
    io::writePod(s, std::uint32_t{1});
    io::writeString(s, "key", 100);
    io::writePod(s, std::uint8_t{99});    // no such type
    EXPECT_THROW(VectorSerializer::read(s, 1), std::runtime_error);
}

TEST(VectorSerializerTest, ReadThrowsOnInvalidBool) {
    auto s = VectorPrefix();
    io::writePod(s, std::uint32_t{1});
    io::writeString(s, "flag", 100);
    io::writePod(s, std::uint8_t{3});     // bool tag
    io::writePod(s, std::uint8_t{7});     // neither 0 nor 1
    EXPECT_THROW(VectorSerializer::read(s, 1), std::runtime_error);
}

TEST(VectorSerializerTest, ReadThrowsOnTooManyFields) {
    auto s = VectorPrefix();
    io::writePod(s, VectorSerializer::kMaxMetadataFields + 1);
    EXPECT_THROW(VectorSerializer::read(s, 1), std::runtime_error);
}

TEST(VectorSerializerTest, ReadThrowsOnHugeStringLength) {
    auto s = VectorPrefix();
    io::writePod(s, std::uint32_t{1});
    io::writePod(s, std::uint32_t{0xFFFFFFFF});   // key "length" of 4 GB: must not allocate
    EXPECT_THROW(VectorSerializer::read(s, 1), std::runtime_error);
}

TEST(VectorSerializerTest, ReadThrowsOnDuplicateKey) {
    auto s = VectorPrefix();
    io::writePod(s, std::uint32_t{2});
    for (int i = 0; i < 2; ++i) {
        io::writeString(s, "same", 100);
        io::writePod(s, std::uint8_t{0});
        io::writePod(s, std::int64_t{i});
    }
    EXPECT_THROW(VectorSerializer::read(s, 1), std::runtime_error);
}

TEST(VectorSerializerTest, WriteThrowsOnTooLongString) {
    std::stringstream s;
    const Vector v(1, {1.0f},
                   {{"big", std::string(VectorSerializer::kMaxStringBytes + 1, 'x')}});
    EXPECT_THROW(VectorSerializer::write(s, v), std::length_error);
}
