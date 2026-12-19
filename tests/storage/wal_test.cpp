#include <gtest/gtest.h>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include "vortex/storage/binary_io.hpp"
#include "vortex/storage/crc32.hpp"
#include "vortex/storage/wal.hpp"

namespace fs = std::filesystem;
using namespace vortex::core;
using namespace vortex::storage;

class WalTest : public ::testing::Test {
protected:
    static constexpr std::uint32_t kDim = 2;
    fs::path path;

    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path = fs::temp_directory_path() /
               (std::string("vortex_") + info->test_suite_name() + "_" + info->name() + ".log");
        fs::remove(path);
    }

    void TearDown() override { fs::remove(path); }

    // Reads every valid record until the end of the log.
    std::vector<WalRecord> ReadAll(std::uint64_t* validEnd = nullptr) const {
        WalReader reader(path.string(), kDim);
        std::vector<WalRecord> out;
        while (auto r = reader.Next())
            out.push_back(std::move(*r));
        if (validEnd)
            *validEnd = reader.ValidEnd();
        return out;
    }

    std::string ReadBytes() const {
        std::ifstream in(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), {}};
    }

    void WriteBytes(const std::string& bytes) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    // Writes three records: Add 1, Upsert 2, Remove 1. Returns the end offset of each.
    std::vector<std::uint64_t> WriteThree() const {
        WalWriter w(path.string(), 1);
        std::vector<std::uint64_t> ends;
        const Vector a(1, {1.0f, 2.0f}, {{"tag", Value{std::string("x")}}});
        const Vector b(2, {3.0f, 4.0f});
        w.Append(WalRecordType::Add, 1, &a);
        ends.push_back(fs::file_size(path));
        w.Append(WalRecordType::Upsert, 2, &b);
        ends.push_back(fs::file_size(path));
        w.Append(WalRecordType::Remove, 1, nullptr);
        ends.push_back(fs::file_size(path));
        return ends;
    }

    // A record with a correct CRC around any payload, for format-bug tests.
    void WriteRawRecord(const std::string& payload) const {
        std::ofstream out(path, std::ios::binary | std::ios::app);
        io::writePod(out, static_cast<std::uint32_t>(payload.size()));
        io::writePod(out, Crc32(payload.data(), payload.size()));
        io::writeArray(out, payload.data(), payload.size());
    }
};

// ── Round trip ──────────────────────────────────────────────────────────────

TEST_F(WalTest, RecordsRoundTrip) {
    WriteThree();
    const auto records = ReadAll();
    ASSERT_EQ(records.size(), 3u);

    EXPECT_EQ(records[0].lsn, 1u);
    EXPECT_EQ(records[0].type, WalRecordType::Add);
    EXPECT_EQ(records[0].id, 1u);
    ASSERT_TRUE(records[0].vector.has_value());
    EXPECT_EQ(records[0].vector->m_Id, 1u);
    EXPECT_EQ(records[0].vector->m_values, (std::vector<float>{1.0f, 2.0f}));
    EXPECT_EQ(std::get<std::string>(records[0].vector->m_metadata.at("tag")), "x");

    EXPECT_EQ(records[1].lsn, 2u);
    EXPECT_EQ(records[1].type, WalRecordType::Upsert);
    EXPECT_EQ(records[1].id, 2u);
    ASSERT_TRUE(records[1].vector.has_value());
    EXPECT_EQ(records[1].vector->m_values, (std::vector<float>{3.0f, 4.0f}));

    EXPECT_EQ(records[2].lsn, 3u);
    EXPECT_EQ(records[2].type, WalRecordType::Remove);
    EXPECT_EQ(records[2].id, 1u);
    EXPECT_FALSE(records[2].vector.has_value());
}

TEST_F(WalTest, AppendReturnsConsecutiveLsns) {
    WalWriter w(path.string(), 41);
    EXPECT_EQ(w.Append(WalRecordType::Remove, 1, nullptr), 41u);
    EXPECT_EQ(w.Append(WalRecordType::Remove, 2, nullptr), 42u);
    EXPECT_EQ(w.NextLsn(), 43u);
}

TEST_F(WalTest, LargeLsnSurvives) {
    const std::uint64_t big = (std::uint64_t{1} << 40) + 7;   // doesn't fit in 32 bits
    { WalWriter w(path.string(), big); w.Append(WalRecordType::Remove, 1, nullptr); }
    const auto records = ReadAll();
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0].lsn, big);
}

TEST_F(WalTest, ReopeningKeepsExistingRecords) {
    { WalWriter w(path.string(), 1); w.Append(WalRecordType::Remove, 7, nullptr); }
    { WalWriter w(path.string(), 2); w.Append(WalRecordType::Remove, 8, nullptr); }
    const auto records = ReadAll();
    ASSERT_EQ(records.size(), 2u);
    EXPECT_EQ(records[0].id, 7u);
    EXPECT_EQ(records[1].id, 8u);
}

TEST_F(WalTest, ValidEndIsFileSizeForAGoodLog) {
    const auto ends = WriteThree();
    std::uint64_t validEnd = 0;
    ReadAll(&validEnd);
    EXPECT_EQ(validEnd, ends.back());
}

// ── Missing log ─────────────────────────────────────────────────────────────

TEST_F(WalTest, MissingLogReadsAsEmptyAndIsNotCreated) {
    WalReader reader(path.string(), kDim);
    EXPECT_FALSE(reader.Next().has_value());
    EXPECT_EQ(reader.ValidEnd(), 0u);
    EXPECT_FALSE(fs::exists(path));
}

TEST_F(WalTest, ReaderRejectsADirectory) {
    fs::create_directory(path);
    EXPECT_THROW(WalReader(path.string(), kDim), std::runtime_error);
    fs::remove(path);
}

TEST_F(WalTest, WriterRejectsADirectory) {
    fs::create_directory(path);
    EXPECT_THROW(WalWriter(path.string(), 1), std::runtime_error);
    fs::remove(path);
}

// ── Argument checks ─────────────────────────────────────────────────────────

TEST_F(WalTest, AddWithoutVectorThrows) {
    WalWriter w(path.string(), 1);
    EXPECT_THROW(w.Append(WalRecordType::Add, 1, nullptr), std::invalid_argument);
    EXPECT_THROW(w.Append(WalRecordType::Upsert, 1, nullptr), std::invalid_argument);
}

TEST_F(WalTest, RemoveWithVectorThrows) {
    WalWriter w(path.string(), 1);
    const Vector v(1, {1.0f, 2.0f});
    EXPECT_THROW(w.Append(WalRecordType::Remove, 1, &v), std::invalid_argument);
}

TEST_F(WalTest, RejectedArgumentsWriteNothingAndKeepWriterUsable) {
    WalWriter w(path.string(), 1);
    EXPECT_THROW(w.Append(WalRecordType::Add, 1, nullptr), std::invalid_argument);
    EXPECT_EQ(fs::file_size(path), 0u);
    EXPECT_EQ(w.Append(WalRecordType::Remove, 1, nullptr), 1u);   // the LSN wasn't used up
    EXPECT_EQ(ReadAll().size(), 1u);
}

// ── Crash damage: the reader keeps every complete record and never throws ───

TEST_F(WalTest, TruncatedAtEveryByteKeepsCompleteRecords) {
    const auto ends = WriteThree();
    const std::string full = ReadBytes();

    for (std::size_t cut = 0; cut <= full.size(); ++cut) {
        WriteBytes(full.substr(0, cut));

        std::size_t expected = 0;
        while (expected < ends.size() && ends[expected] <= cut)
            ++expected;

        std::uint64_t validEnd = 0;
        std::vector<WalRecord> records;
        ASSERT_NO_THROW(records = ReadAll(&validEnd)) << "cut at " << cut;
        EXPECT_EQ(records.size(), expected) << "cut at " << cut;
        EXPECT_EQ(validEnd, expected == 0 ? 0 : ends[expected - 1]) << "cut at " << cut;
    }
}

TEST_F(WalTest, FlippedByteStopsAtThatRecord) {
    const auto ends = WriteThree();
    const std::string full = ReadBytes();

    for (std::size_t pos = 0; pos < full.size(); ++pos) {
        std::string damaged = full;
        damaged[pos] = static_cast<char>(damaged[pos] ^ 0x5A);
        WriteBytes(damaged);

        // The damaged record and everything after it are dropped.
        std::size_t recordIndex = 0;
        while (ends[recordIndex] <= pos)
            ++recordIndex;

        std::vector<WalRecord> records;
        ASSERT_NO_THROW(records = ReadAll()) << "byte " << pos;
        EXPECT_EQ(records.size(), recordIndex) << "byte " << pos;
    }
}

TEST_F(WalTest, GarbageLengthDoesNotAllocate) {
    std::string bytes;
    const std::uint32_t hugeLength = 0xFFFFFFF0u;
    bytes.append(reinterpret_cast<const char*>(&hugeLength), 4);
    bytes.append(4, '\0');   // crc
    WriteBytes(bytes);
    EXPECT_TRUE(ReadAll().empty());
}

// ── Recovery: cut the torn tail before appending ────────────────────────────

TEST_F(WalTest, AppendAfterTornTailIsReadableOnceTailIsCut) {
    const auto ends = WriteThree();
    const std::string full = ReadBytes();
    WriteBytes(full.substr(0, ends[1] + 5));   // record 3 torn after 5 bytes

    std::uint64_t validEnd = 0;
    ASSERT_EQ(ReadAll(&validEnd).size(), 2u);
    ASSERT_EQ(validEnd, ends[1]);

    fs::resize_file(path, validEnd);           // what recovery does
    { WalWriter w(path.string(), 3); w.Append(WalRecordType::Remove, 99, nullptr); }

    const auto records = ReadAll();
    ASSERT_EQ(records.size(), 3u);
    EXPECT_EQ(records[2].id, 99u);
    EXPECT_EQ(records[2].lsn, 3u);
}

TEST_F(WalTest, AppendAfterTornTailWithoutCuttingIsLost) {
    // Documents why the cut is needed.
    const auto ends = WriteThree();
    WriteBytes(ReadBytes().substr(0, ends[1] + 5));
    { WalWriter w(path.string(), 3); w.Append(WalRecordType::Remove, 99, nullptr); }
    EXPECT_EQ(ReadAll().size(), 2u);
}

// ── Write failures: the partial record is cut off and the writer keeps working ──

TEST_F(WalTest, FailedWriteIsRolledBackAndWriterStaysUsable) {
    WalWriter w(path.string(), 1);
    w.Append(WalRecordType::Remove, 1, nullptr);
    const auto sizeAfterFirst = fs::file_size(path);

    // Fail at every possible point inside the record, including 0 bytes written.
    const Vector v(2, {1.0f, 2.0f});
    for (std::size_t written = 0; written < 30; ++written) {
        w.FailNextWriteAfter(written);
        EXPECT_THROW(w.Append(WalRecordType::Add, 2, &v), std::runtime_error) << written;
        EXPECT_FALSE(w.IsBroken()) << written;
        EXPECT_EQ(fs::file_size(path), sizeAfterFirst) << "partial record left after " << written;
    }

    // Still usable, and the failed attempts didn't use up LSNs.
    EXPECT_EQ(w.Append(WalRecordType::Add, 2, &v), 2u);

    const auto records = ReadAll();
    ASSERT_EQ(records.size(), 2u);
    EXPECT_EQ(records[0].id, 1u);
    EXPECT_EQ(records[1].id, 2u);
    EXPECT_EQ(records[1].lsn, 2u);
}

TEST_F(WalTest, RollBackWorksOnAFreshLog) {
    WalWriter w(path.string(), 1);
    w.FailNextWriteAfter(10);
    EXPECT_THROW(w.Append(WalRecordType::Remove, 1, nullptr), std::runtime_error);
    EXPECT_EQ(fs::file_size(path), 0u);

    w.Append(WalRecordType::Remove, 1, nullptr);
    EXPECT_EQ(ReadAll().size(), 1u);
}

TEST_F(WalTest, RollBackKeepsRecordsFromBeforeReopen) {
    { WalWriter w(path.string(), 1); w.Append(WalRecordType::Remove, 1, nullptr); }

    WalWriter w(path.string(), 2);          // m_size starts at the existing file size
    w.FailNextWriteAfter(5);
    EXPECT_THROW(w.Append(WalRecordType::Remove, 2, nullptr), std::runtime_error);
    w.Append(WalRecordType::Remove, 3, nullptr);

    const auto records = ReadAll();
    ASSERT_EQ(records.size(), 2u);
    EXPECT_EQ(records[0].id, 1u);
    EXPECT_EQ(records[1].id, 3u);
}

// ── Format bugs: the CRC matches, so the reader throws ──────────────────────

TEST_F(WalTest, UnknownTypeWithValidCrcThrows) {
    std::ostringstream payload(std::ios::binary);
    io::writePod(payload, std::uint64_t{1});
    io::writePod(payload, std::uint8_t{7});
    io::writePod(payload, std::uint64_t{1});
    WriteRawRecord(payload.str());

    WalReader reader(path.string(), kDim);
    EXPECT_THROW(reader.Next(), std::runtime_error);
}

TEST_F(WalTest, ExtraBytesWithValidCrcThrows) {
    std::ostringstream payload(std::ios::binary);
    io::writePod(payload, std::uint64_t{1});
    io::writePod(payload, static_cast<std::uint8_t>(WalRecordType::Remove));
    io::writePod(payload, std::uint64_t{1});
    io::writePod(payload, std::uint32_t{0xDEAD});   // not part of a Remove
    WriteRawRecord(payload.str());

    WalReader reader(path.string(), kDim);
    EXPECT_THROW(reader.Next(), std::runtime_error);
}

TEST_F(WalTest, MissingVectorWithValidCrcThrows) {
    std::ostringstream payload(std::ios::binary);
    io::writePod(payload, std::uint64_t{1});
    io::writePod(payload, static_cast<std::uint8_t>(WalRecordType::Add));
    io::writePod(payload, std::uint64_t{1});
    WriteRawRecord(payload.str());

    WalReader reader(path.string(), kDim);
    EXPECT_THROW(reader.Next(), std::runtime_error);
}
