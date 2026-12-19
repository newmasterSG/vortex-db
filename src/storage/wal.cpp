#include "vortex/storage/wal.hpp"
#include <vortex/storage/binary_io.hpp>
#include <vortex/storage/vector_serializer.hpp>
#include <vortex/storage/crc32.hpp>
#include <vortex/storage/file_sync.hpp>
#include <vortex/storage/fail_point.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace vortex::storage {

    namespace {
        // Upper bound for one record's payload. A length above this can only be
        // garbage (a damaged length field), so the reader stops instead of
        // trying to allocate it. The writer refuses bigger records for the same reason.
        constexpr std::uint32_t kMaxRecordBytes = 64u * 1024 * 1024;   // 64 MiB

        bool HasVector(WalRecordType type)
        {
            return type == WalRecordType::Add || type == WalRecordType::Upsert;
        }
    }

    WalWriter::WalWriter(const std::string& path, std::uint64_t nextLsn, bool syncEachAppend)
        : m_path(path)
        , m_nextLsn(nextLsn)
        , m_sync(syncEachAppend)
    {
        namespace fs = std::filesystem;
        // A folder or something else with this name: refuse.
        if (fs::exists(m_path) && !fs::is_regular_file(m_path))
            throw std::runtime_error("WalWriter: path is not a regular file");

        // app = keep existing records, write new ones at the end; creates the file if missing.
        m_file.open(m_path, std::ios::binary | std::ios::app);
        if (!m_file)
            throw std::runtime_error("WalWriter: cannot open log file");

        m_size = fs::file_size(m_path);
    }

    void WalWriter::RollBack()
    {
        try {
            m_file.close();                                 // Windows: no resizing an open file
            m_file.clear();                                 // reset the stream's error flags
            std::filesystem::resize_file(m_path, m_size);   // drop the partial record
            m_file.open(m_path, std::ios::binary | std::ios::app);
            if (!m_file)
                throw std::runtime_error("WalWriter: cannot reopen log file");
        }
        catch (...) {
            m_broken = true;    // the partial record may still be there
        }
    }

    std::uint64_t WalWriter::Append(WalRecordType type, std::uint64_t id,
                                    const vortex::core::Vector* vector)
    {
        if (m_broken)
            throw std::runtime_error("WalWriter: an earlier write failed; reopen the log");

        if (type != WalRecordType::Add && type != WalRecordType::Upsert && type != WalRecordType::Remove)
            throw std::invalid_argument("WalWriter: unknown record type");
        if (HasVector(type) != (vector != nullptr))
            throw std::invalid_argument("WalWriter: Add/Upsert need a vector, Remove must not have one");

        // Payload into memory first, so its length and CRC are known.
        // Nothing has touched the file yet, so a throw here leaves the writer usable.
        std::ostringstream payload(std::ios::binary);
        io::writePod(payload, m_nextLsn);
        io::writePod(payload, static_cast<std::uint8_t>(type));
        io::writePod(payload, id);
        if (vector)
            VectorSerializer::write(payload, *vector);
        const std::string bytes = payload.str();

        if (bytes.size() > kMaxRecordBytes)
            throw std::length_error("WalWriter: record too large");

        // The whole record in one buffer: [length][crc][payload].
        std::ostringstream framed(std::ios::binary);
        io::writePod(framed, static_cast<std::uint32_t>(bytes.size()));
        io::writePod(framed, Crc32(bytes.data(), bytes.size()));
        io::writeArray(framed, bytes.data(), bytes.size());
        const std::string record = framed.str();

        // Write. On failure the file may end with part of this record: cut it off.
        try {
            if (m_failAfterBytes) {
                const std::size_t n = std::min(*m_failAfterBytes, record.size());
                m_failAfterBytes.reset();
                io::writeArray(m_file, record.data(), n);
                m_file.flush();
                throw std::runtime_error("WalWriter: injected write failure");
            }

            // Written in two halves only so a test can crash in the middle of a record.
            const std::size_t half = record.size() / 2;
            io::writeArray(m_file, record.data(), half);
            m_file.flush();
            FailPoint("wal.mid_record");
            io::writeArray(m_file, record.data() + half, record.size() - half);

            m_file.flush();                 // ofstream buffer → OS
            if (!m_file)
                throw std::runtime_error("WalWriter: write failed");
        }
        catch (const InjectedCrash&) {
            throw;                          // a crash runs no cleanup
        }
        catch (...) {
            RollBack();                     // sets m_broken only if the cleanup fails
            throw;
        }

        // Sync. If this fails, we can't know what reached the disk, and the OS may
        // have dropped the cached bytes (PostgreSQL learned this the hard way).
        // Don't try to be clever: stop accepting writes.
        try {
            FailPoint("wal.before_sync");
            if (m_sync)
                SyncFile(m_path);           // OS cache → disk
        }
        catch (const InjectedCrash&) {
            throw;
        }
        catch (...) {
            m_broken = true;
            throw;
        }
        FailPoint("wal.after_sync");        // on disk, but the caller hasn't heard yet

        // Only now is the change "logged".
        m_size += record.size();
        return m_nextLsn++;                 // returns the old value, then increments
    }

    WalReader::WalReader(const std::string& path, std::uint32_t dimension)
        : m_dimension(dimension)
    {
        namespace fs = std::filesystem;
        if (!fs::exists(path))
            return;                         // no log yet: m_file stays closed, Next() returns nullopt

        if (!fs::is_regular_file(path))
            throw std::runtime_error("WalReader: path is not a regular file");

        m_file.open(path, std::ios::binary);
        if (!m_file)
            throw std::runtime_error("WalReader: cannot open log file");
    }

    std::optional<WalRecord> WalReader::Next()
    {
        if (!m_file.is_open())
            return std::nullopt;

        // framing. If it isn't all there, the log ends here.
        std::uint32_t length = 0, crc = 0;
        if (!m_file.read(reinterpret_cast<char*>(&length), sizeof length) ||
            !m_file.read(reinterpret_cast<char*>(&crc),    sizeof crc))
            return std::nullopt;            // clean end, or a torn header

        if (length > kMaxRecordBytes)       // a garbage length: don't allocate gigabytes
            return std::nullopt;

        // payload
        std::string bytes(length, '\0');
        if (!m_file.read(bytes.data(), static_cast<std::streamsize>(length)))
            return std::nullopt;            // torn: the crash cut this record off

        // checksum, before trusting any field
        if (Crc32(bytes.data(), bytes.size()) != crc)
            return std::nullopt;            // damaged bytes

        // parse. The CRC matched, so any problem from here on is a format bug.
        std::istringstream in(bytes, std::ios::binary);
        WalRecord record;
        record.lsn = io::readPod<std::uint64_t>(in);

        const auto rawType = io::readPod<std::uint8_t>(in);
        if (rawType < 1 || rawType > 3)
            throw std::runtime_error("WalReader: unknown record type");
        record.type = static_cast<WalRecordType>(rawType);

        record.id = io::readPod<std::uint64_t>(in);
        if (HasVector(record.type))
            record.vector = VectorSerializer::read(in, m_dimension);

        if (in.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("WalReader: record has unexpected extra bytes");

        m_validEnd = static_cast<std::uint64_t>(m_file.tellg());
        return record;
    }
}
