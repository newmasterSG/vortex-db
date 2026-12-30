#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "vortex/core/collection.hpp"
#include "vortex/index/brute_force_index.hpp"
#include "vortex/index/hnsw_index.hpp"

// ---------- counting memory ----------
// Every `new` in the program goes through here, so we know exactly how many bytes
// are alive. Asking Windows for the process size is not precise enough: the heap
// reuses freed blocks, and the same run gave 2.8 MB and 3.6 MB.

static std::atomic<std::size_t> g_liveBytes { 0 };
constexpr std::size_t kHeader = 16;       // room to remember the size; keeps alignment

void* operator new(std::size_t size) {
    auto* block = static_cast<unsigned char*>(std::malloc(size + kHeader));
    if (!block) throw std::bad_alloc();
    std::memcpy(block, &size, sizeof(size));
    g_liveBytes.fetch_add(size, std::memory_order_relaxed);
    return block + kHeader;
}

void operator delete(void* p) noexcept {
    if (!p) return;
    auto* block = static_cast<unsigned char*>(p) - kHeader;
    std::size_t size;
    std::memcpy(&size, block, sizeof(size));
    g_liveBytes.fetch_sub(size, std::memory_order_relaxed);
    std::free(block);
}

void operator delete(void* p, std::size_t) noexcept { operator delete(p); }

double LiveMb() { return g_liveBytes.load() / 1048576.0; }

using namespace vortex;
using Rows    = std::vector<std::vector<float>>;
using Results = std::vector<std::vector<core::SearchResult>>;

struct Options {
    std::size_t n = 20000, dim = 128, queries = 200, topK = 10;
    index::HnswConfig hnsw {};
    index::MetricType metric = index::MetricType::Euclidean;
    std::string baseFile, queryFile;      // empty = generate random data
};

// measuring
double Seconds(auto&& work) 
{
    const auto start = std::chrono::steady_clock::now();
    work();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

double Recall(const Results& truth, const Results& found) 
{
    std::size_t hits = 0, total = 0;
    for (std::size_t q = 0; q < truth.size(); ++q) 
    {
        std::unordered_set<std::uint64_t> ids;
        for (const auto& r : truth[q]) ids.insert(r.id);
        for (const auto& r : found[q]) hits += ids.count(r.id);

        total += truth[q].size();
    }

    return total == 0 ? 0.0 : static_cast<double>(hits) / total;
}


// data

// Points scattered around random centres. Real embeddings are clustered too;
// uniform noise in 128 dimensions has almost no "near" and "far".
Rows RandomRows(std::size_t count, const Rows& centres, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.0f, 0.5f);
    std::uniform_int_distribution<std::size_t> pick(0, centres.size() - 1);
    Rows rows(count);
    for (auto& row : rows) {
        row = centres[pick(rng)];
        for (float& x : row) x += noise(rng);
    }
    return rows;
}

// .fvecs: for every vector, an int32 dimension followed by that many floats.
Rows LoadFvecs(const std::string& path, std::size_t maxRows) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);

    Rows rows;
    std::int32_t dim = 0;
    while (rows.size() < maxRows && in.read(reinterpret_cast<char*>(&dim), sizeof(dim))) {
        if (dim <= 0 || dim > static_cast<std::int32_t>(core::Collection::kMaxDimension))
            throw std::runtime_error("Bad dimension in " + path);
        std::vector<float> row(dim);
        if (!in.read(reinterpret_cast<char*>(row.data()), dim * sizeof(float)))
            throw std::runtime_error("Truncated file " + path);
        rows.push_back(std::move(row));
    }
    if (rows.empty()) throw std::runtime_error("No vectors in " + path);
    return rows;
}


Options Parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[i + 1];
        const auto number = [&] {
            const long long x = std::stoll(value);
            if (x <= 0) throw std::invalid_argument(key + " must be positive");
            return static_cast<std::size_t>(x);
        };

        if      (key == "--n")       o.n = number();
        else if (key == "--dim")     o.dim = number();
        else if (key == "--queries") o.queries = number();
        else if (key == "--m")       o.hnsw.M = number();
        else if (key == "--efc")     o.hnsw.efConstruction = number();
        else if (key == "--sq8") {
            if      (value == "on")  o.hnsw.sq8 = true;
            else if (value == "off") o.hnsw.sq8 = false;
            else throw std::invalid_argument("--sq8 must be on or off");
        }
        else if (key == "--threads") o.hnsw.buildThreads = number();
        else if (key == "--base")    o.baseFile = value;
        else if (key == "--query")   o.queryFile = value;
        else if (key == "--metric") {
            if      (value == "l2")     o.metric = index::MetricType::Euclidean;
            else if (value == "cosine") o.metric = index::MetricType::Cosine;
            else if (value == "dot")    o.metric = index::MetricType::DotProduct;
            else throw std::invalid_argument("--metric must be l2, cosine or dot");
        }
        else throw std::invalid_argument("Unknown option " + key);
    }
    if (o.baseFile.empty() != o.queryFile.empty())
        throw std::invalid_argument("--base and --query must be used together");
    return o;
}

// ---------- the benchmark ----------

void Run(const Options& o) {
    const double beforeData = LiveMb();
    Rows base, queryRows;
    if (o.baseFile.empty()) {
        std::mt19937 rng(42);             // fixed seed: the same data on every run
        std::normal_distribution<float> gauss;
        Rows centres(100, std::vector<float>(o.dim));
        for (auto& c : centres) for (float& x : c) x = gauss(rng);
        base      = RandomRows(o.n, centres, rng);
        queryRows = RandomRows(o.queries, centres, rng);
    } else {
        base      = LoadFvecs(o.baseFile, o.n);
        queryRows = LoadFvecs(o.queryFile, o.queries);
    }

    // BruteForce here means "no index inside the collection". The HNSW index is
    // built separately below, so its time and memory are measured on their own.
    core::CollectionSchema schema;
    schema.name      = "bench";
    schema.dimension = static_cast<std::uint32_t>(base.front().size());
    schema.metric    = o.metric;
    schema.indexType = index::IndexType::BruteForce;
    core::Collection data(schema);
    for (std::size_t i = 0; i < base.size(); ++i)
        data.AddVector(core::Vector(i, std::move(base[i])));
    Rows().swap(base);                    // free the emptied rows

    const double dataMb = LiveMb() - beforeData;

    std::vector<core::Vector> queries;
    for (auto& row : queryRows) queries.emplace_back(0, std::move(row));

    const auto searchAll = [&](const index::Index& idx) {
        Results out;
        out.reserve(queries.size());
        for (const auto& q : queries) out.push_back(idx.Search(data, q, o.topK));
        return out;
    };

    std::printf("%zu vectors (%.1f MB), %u dimensions, %zu queries, M=%zu, efConstruction=%zu\n\n",
                data.Count(), dataMb, data.GetDimension(), queries.size(),
                o.hnsw.M, o.hnsw.efConstruction);
    std::printf("%-12s %6s %10s %10s %10s %10s\n",
                "index", "ef", "build s", "index MB", "QPS", "recall@10");

    const index::BruteForceIndex exact(o.metric);
    Results truth;
    const double exactTime = Seconds([&] { truth = searchAll(exact); });
    std::printf("%-12s %6s %10s %10s %10.0f %10.4f\n",
                "brute force", "-", "-", "-", queries.size() / exactTime, 1.0);

    index::HnswIndex hnsw(o.metric, o.hnsw);
    const double before    = LiveMb();
    const double buildTime = Seconds([&] { hnsw.Build(data); });
    const double indexMb   = LiveMb() - before;

    for (const std::size_t ef : { 10, 20, 50, 100, 200, 400 }) {
        hnsw.SetEfSearch(ef);
        Results found;
        double best = std::numeric_limits<double>::max();
        for (int pass = 0; pass < 5; ++pass)      // the fastest pass has the least noise
            best = std::min(best, Seconds([&] { found = searchAll(hnsw); }));
        std::printf("%-12s %6zu %10.2f %10.1f %10.0f %10.4f\n", "hnsw", ef,
                    buildTime, indexMb, queries.size() / best, Recall(truth, found));
    }
}


int main(int argc, char** argv) {
#ifndef NDEBUG
    std::fprintf(stderr, "This is a Debug build, its numbers mean nothing. Build Release.\n");
    return 1;
#else
    try {
        Run(Parse(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
#endif
}