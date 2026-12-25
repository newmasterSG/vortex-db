#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <variant>
#include <vector>

#include "vortex/core/filter.hpp"
#include "vortex/core/vector.hpp"
#include "vortex/storage/database.hpp"

using namespace vortex::core;
using vortex::index::IndexType;
using vortex::index::MetricType;
using vortex::storage::CollectionSpec;
using vortex::storage::Database;
using vortex::storage::DurableCollection;

namespace {
    void PrintResults(const std::string& title, const std::vector<SearchResult>& results,
                      const DurableCollection& collection)
    {
        std::cout << '\n' << title << ":\n";
        for (const SearchResult& r : results) {
            std::cout << "  id " << r.id << "  score " << r.score;
            if (const auto v = collection.GetVector(r.id))      // a copy, or empty if deleted
                for (const auto& [key, value] : v->m_metadata) {
                    std::cout << "  " << key << '=';
                    std::visit([](const auto& x) { std::cout << x; }, value);
                }
            std::cout << '\n';
        }
    }
}

int main()
{
    // Everything lives in one folder. Run the demo twice: the second time the
    // data is already there, loaded from disk.
    const std::filesystem::path dir = std::filesystem::current_path() / "data";
    std::cout << "Database folder: " << dir << '\n';

    Database db = Database::Open(dir);

    // ── A small collection with metadata ────────────────────────────────────
    std::shared_ptr<DurableCollection> articles = db.GetCollection("articles");
    if (articles == nullptr) {
        std::cout << "Creating collection 'articles'\n";
        articles = db.CreateCollection("articles", CollectionSpec{.dimension = 3});

        articles->AddVector(Vector(1, {1.0f, 2.0f, 3.0f}, {{"title", std::string("intro")},   {"year", std::int64_t{2019}}}));
        articles->AddVector(Vector(2, {1.1f, 2.1f, 2.9f}, {{"title", std::string("update")},  {"year", std::int64_t{2023}}}));
        articles->AddVector(Vector(3, {4.0f, 5.0f, 6.0f}, {{"title", std::string("other")},   {"year", std::int64_t{2024}}}));
        articles->AddVector(Vector(4, {7.0f, 8.0f, 9.0f}, {{"title", std::string("removed")}, {"year", std::int64_t{2024}}}));
        articles->RemoveVector(4);
    }
    else {
        std::cout << "Found collection 'articles' from an earlier run\n";
    }
    std::cout << "'articles': " << articles->Count() << " vectors, about "
              << articles->MemoryBytes() << " bytes in memory\n";

    const Vector query(0, {1.0f, 2.0f, 3.0f});
    PrintResults("Nearest 2", articles->Search(query, 2), *articles);
    PrintResults("Nearest 2 with year > 2020", articles->Search(query, 2, Filter::Gt("year", 2020)), *articles);

    // ── A bigger collection: HNSW against exact search ──────────────────────
    constexpr std::uint32_t dimension = 8;
    constexpr std::uint64_t count     = 1000;

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto randomValues = [&] {
        std::vector<float> values(dimension);
        for (float& x : values) x = dist(rng);
        return values;
    };

    std::shared_ptr<DurableCollection> hnsw  = db.GetCollection("random_hnsw");
    std::shared_ptr<DurableCollection> exact = db.GetCollection("random_exact");
    if (hnsw == nullptr || exact == nullptr) {
        // Half made by an interrupted run. Let go of the pointer first:
        // a collection someone still holds can't be dropped.
        if (hnsw)  { hnsw.reset();  db.DropCollection("random_hnsw"); }
        if (exact) { exact.reset(); db.DropCollection("random_exact"); }
        hnsw  = db.CreateCollection("random_hnsw",  CollectionSpec{.dimension = dimension});
        exact = db.CreateCollection("random_exact", CollectionSpec{.dimension = dimension,
                                                                    .indexType = IndexType::BruteForce});
        for (std::uint64_t id = 1; id <= count; ++id) {
            Vector v(id, randomValues());
            hnsw->AddVector(v);
            exact->AddVector(std::move(v));
        }
    }

    const Vector randomQuery(0, randomValues());
    PrintResults("HNSW top 5",  hnsw->Search(randomQuery, 5),  *hnsw);
    PrintResults("Exact top 5", exact->Search(randomQuery, 5), *exact);

    std::cout << "\nCollections:";
    for (const std::string& name : db.ListCollections())
        std::cout << ' ' << name;
    std::cout << '\n';

    db.Close();   // checkpoint: the next run has no log to replay
    return 0;
}
