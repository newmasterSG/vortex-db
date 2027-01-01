#include <vortex/storage/collection_storage.hpp>
#include <vortex/storage/binary_io.hpp>
#include <vortex/storage/vector_serializer.hpp>
#include <vortex/storage/file_sync.hpp>
#include <vortex/storage/fail_point.hpp>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <utility>
#include <filesystem>

namespace vortex::storage {
using core::Collection;
using core::CollectionSchema;
using core::Vector;
using index::IndexType;
using index::MetricType;

// File layout (version 4):
//   [char[4] "VRTX"][uint32 version = 4]
//   [uint64 lastLsn]   last WAL record contained in this snapshot (0 = none)
//   schema: [string name][uint32 dimension][uint8 metric][uint8 index type]
//           [uint64 hnsw.M][uint64 hnsw.efConstruction][uint64 hnsw.efSearch]
//           [uint8 hnsw.sq8 (0/1)]   new in version 4
//   [uint64 slot count]
//   per slot: [uint8 deleted (0/1)][vector, see VectorSerializer]
//             deleted slots are written too, so slot numbers match the saved index
//   index section: [uint8 index type][uint64 payload length][payload, see Index::Save]
//   nothing after the index section
// Version 3 is still read: the same, without hnsw.sq8 (= off). Older ones are rejected.
namespace {
    constexpr std::uint32_t kFormatVersion  = 4;   // written
    constexpr std::uint32_t kOldestReadable = 3;
    constexpr std::uint32_t kMaxNameBytes   = 1024;
    constexpr std::uint64_t kMaxVectorCount = 10'000'000;

    void WriteSchema(std::ostream& out, const CollectionSchema& schema)
    {
        io::writeString(out, schema.name, kMaxNameBytes);
        io::writePod(out, schema.dimension);
        io::writePod(out, static_cast<std::uint8_t>(schema.metric));
        io::writePod(out, static_cast<std::uint8_t>(schema.indexType));
        io::writePod(out, static_cast<std::uint64_t>(schema.hnsw.M));
        io::writePod(out, static_cast<std::uint64_t>(schema.hnsw.efConstruction));
        io::writePod(out, static_cast<std::uint64_t>(schema.hnsw.efSearch));
        io::writePod(out, static_cast<std::uint8_t>(schema.hnsw.sq8));
    }

    CollectionSchema ReadSchema(std::istream& in, std::uint32_t version)
    {
        CollectionSchema schema;
        schema.name      = io::readString(in, kMaxNameBytes);
        schema.dimension = io::readPod<std::uint32_t>(in);

        if (schema.dimension == 0 || schema.dimension > Collection::kMaxDimension)
            throw std::runtime_error("CollectionStorage: invalid dimension");

        const auto metric = io::readPod<std::uint8_t>(in);
        switch (static_cast<MetricType>(metric)) {
            case MetricType::Cosine:
            case MetricType::Euclidean:
            case MetricType::DotProduct:
                schema.metric = static_cast<MetricType>(metric);
                break;
            default:
                throw std::runtime_error("CollectionStorage: unknown metric");
        }

        const auto indexType = io::readPod<std::uint8_t>(in);
        switch (static_cast<IndexType>(indexType)) {
            case IndexType::Hnsw:
            case IndexType::BruteForce:
                schema.indexType = static_cast<IndexType>(indexType);
                break;
            default:
                throw std::runtime_error("CollectionStorage: unknown index type");
        }

        schema.hnsw.M              = static_cast<std::size_t>(io::readPod<std::uint64_t>(in));
        schema.hnsw.efConstruction = static_cast<std::size_t>(io::readPod<std::uint64_t>(in));
        schema.hnsw.efSearch       = static_cast<std::size_t>(io::readPod<std::uint64_t>(in));
        if (version >= 4) {
            const auto sq8 = io::readPod<std::uint8_t>(in);
            if (sq8 > 1)
                throw std::runtime_error("CollectionStorage: invalid sq8 flag");
            schema.hnsw.sq8 = sq8 == 1;
        }
        return schema;
    }
}

void CollectionStorage::Save(
    const Collection& collection,
    const std::string& path,
    std::uint64_t lastLsn
)
{
    // Something other than a file with this name (a folder, a device): refuse.
    // std::filesystem instead of _stat, so this compiles on Linux too.
    {
        std::error_code ec;
        const auto status = std::filesystem::status(path, ec);
        if (ec && ec != std::errc::no_such_file_or_directory)
            throw std::runtime_error("Failed to inspect file");
        if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
            throw std::runtime_error("Path is not a regular file");
    }
    const std::string tmpPath = path + ".tmp";
    {
        // Write to the temp file; the real file is only replaced by the rename below.
        // The block ends the stream's lifetime: Windows can't rename an open file.
        std::ofstream file(tmpPath, std::ios::binary | std::ios::trunc);
        EnsureStreamIsGood(file);

        const char magic[4] = {'V', 'R', 'T', 'X'};
        io::writeArray(file, magic, 4);
        io::writePod(file, kFormatVersion);
        io::writePod(file, lastLsn);
        WriteSchema(file, collection.GetSchema());
        io::writePod(file, static_cast<std::uint64_t>(collection.SlotCount()));  // all slots, deleted ones too

        const auto& vectors = collection.GetVectors();
        for (std::size_t slot = 0; slot < vectors.size(); ++slot) {
            io::writePod(file, static_cast<std::uint8_t>(collection.IsDeleted(slot)));   // 1 = deleted
            VectorSerializer::write(file, vectors[slot]);
        }

        file.flush();
        FailPoint("save.mid_write");    // vectors written, index section not yet

        std::ostringstream payload(std::ios::binary);
        collection.GetIndex().Save(payload);
        const std::string bytes = payload.str();

        io::writePod(file, static_cast<std::uint8_t>(collection.GetSchema().indexType));
        io::writePod(file, static_cast<std::uint64_t>(bytes.size()));   // must match the uint64 Load reads
        io::writeArray(file, bytes.data(), bytes.size());
        file.close();

        EnsureStreamIsGood(file);
    }
    
    FailPoint("save.before_sync");
    SyncFile(tmpPath);
    FailPoint("save.before_rename");
    std::filesystem::rename(tmpPath, path);
    FailPoint("save.after_rename");
}

Collection CollectionStorage::Load(
    const std::string& path
)
{
    return LoadSnapshot(path).collection;
}

Snapshot CollectionStorage::LoadSnapshot(
    const std::string& path
)
{
    std::ifstream file(path, std::ios::binary);
    EnsureStreamIsGood(file);

    char magic[4];
    io::readArray(file, magic, 4);
    if (std::memcmp(magic, "VRTX", 4) != 0)
        throw std::runtime_error("Not a VortexDB file");

    const auto version = io::readPod<std::uint32_t>(file);
    if (version < kOldestReadable || version > kFormatVersion)
        throw std::runtime_error("Unsupported file version");

    const auto lastLsn = io::readPod<std::uint64_t>(file);

    CollectionSchema schema = ReadSchema(file, version);
    const std::uint32_t dimension = schema.dimension;

    const auto count = io::readPod<std::uint64_t>(file);
    if (count > kMaxVectorCount)
        throw std::runtime_error("CollectionStorage: too many vectors");

    Collection collection(std::move(schema));
    for (std::uint64_t i = 0; i < count; ++i)
    {
        const auto flag = io::readPod<std::uint8_t>(file);
        if (flag > 1)
            throw std::runtime_error("CollectionStorage: invalid deleted flag");

        const bool deleted = flag == 1;
        Vector v = VectorSerializer::read(file, dimension);
        // Only live ids must be unique: after an Upsert, a deleted old copy
        // and the live new copy share the same id.
        if (!deleted && collection.Contains(v.m_Id))
            throw std::runtime_error("CollectionStorage: duplicate vector id in file");
        collection.RestoreSlot(std::move(v), deleted);
    }

    const auto type   = io::readPod<std::uint8_t>(file);
    const auto length = io::readPod<std::uint64_t>(file);
    if (type != static_cast<std::uint8_t>(collection.GetSchema().indexType))
        throw std::runtime_error("CollectionStorage: index section does not match the schema");

    const auto start = file.tellg();
    collection.GetIndex().Load(file, collection);
    if (file.tellg() - start != static_cast<std::streamoff>(length))
        throw std::runtime_error("CollectionStorage: index section has the wrong length");
    
    if (file.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("CollectionStorage: unexpected bytes after the index section");

    return Snapshot{std::move(collection), lastLsn};
}

void CollectionStorage::EnsureStreamIsGood(const std::ios& stream)
{
    if (!stream)
    {
        throw std::runtime_error("File stream operation failed");
    }
}
}
