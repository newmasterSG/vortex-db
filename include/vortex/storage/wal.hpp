#pragma once
#include "vortex/core/vector.hpp"

#include <cstdint>
#include <fstream>
#include <optional>
#include <string>

namespace vortex::storage {

    // On disk, one record is:
    //   [u32 length][u32 crc][payload]
    //   payload = [u64 lsn][u8 type][u64 id][vector, only for Add / Upsert]
    // length and crc cover the payload only.

    enum class WalRecordType : std::uint8_t {
        Add    = 1,
        Upsert = 2,
        Remove = 3,
    };

    // One change to a collection. length and crc are not here:
    // they're file framing, computed by WalWriter and checked by WalReader.
    struct WalRecord {
        std::uint64_t                       lsn {};
        WalRecordType                       type {};
        std::uint64_t                       id {};      // Remove uses only this
        std::optional<vortex::core::Vector> vector;     // Add / Upsert
    };

    class WalWriter {
    public:
        // Opens the log for appending; creates it if missing.
        // If the log may end with a torn record (after a crash), cut it to
        // WalReader::ValidEnd() first, or new records would be unreadable.
        // syncEachAppend = false: records are written but not forced to disk. They
        // survive a crashed process (the OS still has them), but not power loss.
        WalWriter(const std::string& path, std::uint64_t nextLsn, bool syncEachAppend = true);

        // Writes the record, syncs it to disk, and returns its LSN.
        //
        // If writing fails (e.g. disk full), the partial record is cut off again and
        // the writer stays usable: the call simply had no effect, and the LSN is not used up.
        // The writer becomes broken, refusing every later Append, only if that cleanup
        // fails or the sync fails: then the file's contents can't be trusted, and a
        // record appended after them might never be read. Reopening (with recovery) fixes it.
        std::uint64_t Append(WalRecordType type, std::uint64_t id,
                             const vortex::core::Vector* vector);

        std::uint64_t NextLsn() const { return m_nextLsn; }
        bool IsBroken() const { return m_broken; }

        // Test hook: the next Append writes only the first `bytes` bytes of its
        // record and then fails, like a disk that filled up mid-write.
        void FailNextWriteAfter(std::size_t bytes) { m_failAfterBytes = bytes; }

    private:
        void RollBack();    // cut the file back to m_size and reopen it

        std::string   m_path;
        std::ofstream m_file;
        std::uint64_t m_nextLsn {};
        std::uint64_t m_size    {};     // file size = end of the last good record
        bool          m_broken  {false};
        bool          m_sync    {true};
        std::optional<std::size_t> m_failAfterBytes;
    };

    class WalReader {
    public:
        // A missing log is not an error: it reads as an empty log.
        WalReader(const std::string& path, std::uint32_t dimension);

        // Returns the next complete, valid record, or nullopt at the end of the
        // log. A torn or corrupt record also counts as the end.
        // Throws if a record passes the checksum but can't be parsed: that is a
        // format bug, not crash damage.
        std::optional<WalRecord> Next();

        // Byte offset just after the last valid record read so far.
        // After reading to the end, everything past this offset is garbage.
        std::uint64_t ValidEnd() const { return m_validEnd; }

    private:
        std::ifstream m_file;
        std::uint32_t m_dimension {};
        std::uint64_t m_validEnd  {};
    };
}
