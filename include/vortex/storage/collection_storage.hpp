#pragma once

#include <vortex/core/collection.hpp>
#include <cstdint>
#include <string>

namespace vortex::storage {

    // A collection as loaded from a snapshot file, plus the LSN of the last WAL
    // record it already contains. On recovery, WAL records with lsn <= lastLsn are skipped.
    struct Snapshot {
        core::Collection collection;
        std::uint64_t    lastLsn {};
    };

    class CollectionStorage {
    private:
        static void EnsureStreamIsGood(const std::ios& stream);

    public:
        // Atomic: writes path + ".tmp", syncs it, then renames it over path.
        // lastLsn = the last WAL record included in this snapshot (0 = none).
        static void Save(
            const core::Collection& collection,
            const std::string& path,
            std::uint64_t lastLsn = 0
        );

        static Snapshot LoadSnapshot(
            const std::string& path
        );

        // Same as LoadSnapshot(path).collection, for callers that don't use a WAL.
        static core::Collection Load(
            const std::string& path
        );
    };
}
