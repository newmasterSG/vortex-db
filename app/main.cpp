#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "vortex/core/collection.hpp"
#include "vortex/core/vector.hpp"
#include "vortex/storage/collection_storage.hpp"

using namespace vortex::core;
using vortex::index::IndexType;
using vortex::index::MetricType;
using vortex::storage::CollectionStorage;

int main()
{
    // ── Storage demo: save and load a small collection ──────────────────────
    Collection collection(CollectionSchema{ .name = "demo", .dimension = 3, .metric = MetricType::Cosine });
    collection.AddVector(Vector(1, {1.0f, 2.0f, 3.0f}, {
        {"title", std::string("first")},
        {"year",  std::int64_t{2024}},
    }));
    collection.AddVector(Vector(2, {4.0f, 5.0f, 6.0f}, {{"title", std::string("second")}}));
    collection.AddVector(Vector(3, {7.0f, 8.0f, 9.0f}));
    collection.RemoveVector(3);   // tombstoned: skipped by Save

    std::filesystem::path path = std::filesystem::current_path() / "collection.vdb";
    std::cout << "Saving to: " << path << '\n';

    CollectionStorage::Save(collection, path.string());
    Collection loaded = CollectionStorage::Load(path.string());

    std::cout << "Collection '" << loaded.GetSchema().name << "', dimension "
              << loaded.GetDimension() << ", " << loaded.Count() << " vectors\n";

    for (const Vector& v : loaded.GetVectors()) {
        std::cout << "VectorId " << v.m_Id << ": ";
        for (float f : v.m_values) std::cout << f << ' ';
        for (const auto& [key, value] : v.m_metadata) {
            std::cout << ' ' << key << '=';
            std::visit([](const auto& x) { std::cout << x; }, value);
        }
        std::cout << '\n';
    }

    // Search the loaded collection: its index was rebuilt from the saved schema.
    for (const SearchResult& r : loaded.Search(Vector(0, {1.0f, 2.0f, 3.0f}), 2))
        std::cout << "  match id " << r.id << "  score " << r.score << '\n';

    // ── Index demo: same data and query, one collection per index type ──────
    // Enough random vectors that HNSW builds a real multi-layer graph.
    constexpr int dimension = 8;
    constexpr int count = 1000;

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    auto randomValues = [&] {
        std::vector<float> values(dimension);
        for (float& x : values) x = dist(rng);
        return values;
    };

    std::vector<Vector> vectors;
    for (int id = 1; id <= count; ++id)
        vectors.emplace_back(id, randomValues());
    const Vector query(0, randomValues());

    // Each collection creates its own index from the schema and keeps it up to date.
    const std::pair<std::string, IndexType> kinds[] = {
        {"BruteForce", IndexType::BruteForce},
        {"HNSW",       IndexType::Hnsw},
    };

    for (const auto& [name, type] : kinds) {
        Collection data(CollectionSchema{.dimension = dimension, .indexType = type});
        for (const Vector& v : vectors)
            data.AddVector(v);

        const auto results = data.Search(query, 5);

        std::cout << '\n' << name << " top " << results.size() << ":\n";
        for (const SearchResult& r : results)
            std::cout << "  id " << r.id << "  score " << r.score << '\n';
    }

    return 0;
}
