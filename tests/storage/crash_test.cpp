#include <gtest/gtest.h>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "vortex/storage/durable_collection.hpp"
#include "vortex/storage/fail_point.hpp"

namespace fs = std::filesystem;
using namespace vortex::core;
using namespace vortex::storage;
using vortex::index::IndexType;

// Crash tests with failpoints.
//
// For every failpoint, and for every time the code passes it, the test:
//   1. runs the same sequence of changes on a fresh collection,
//   2. "crashes" there (FailPoint throws InjectedCrash, the object is thrown away),
//   3. reopens from disk and checks the database's promise:
//        - Open never fails,
//        - every change that returned before the crash is there,
//        - the change that was in flight is either fully there or not at all,
//        - the log still works: a new change survives another reopen.

namespace {
    constexpr std::uint32_t kDim = 2;

    // Small limits so checkpoints and compactions happen often in a short run.
    const DurableOptions kOptions{.compactWhenDeletedPercent = 20, .checkpointEveryChanges = 4};

    enum class Op { Add, Upsert, Remove };
    struct Change { Op op; std::uint64_t id; float value; };

    using Model = std::map<std::uint64_t, std::vector<float>>;   // id -> values

    // A fixed random sequence. Adds only use free ids, so every change is valid.
    std::vector<Change> MakeChanges()
    {
        std::mt19937 rng(11);
        std::vector<Change> out;
        Model model;
        for (int step = 0; step < 30; ++step) {
            const std::uint64_t id = rng() % 12;
            const float value = static_cast<float>(step);
            Op op = static_cast<Op>(rng() % 3);
            if (op == Op::Add && model.contains(id))
                op = Op::Upsert;
            out.push_back({op, id, value});
            if (op == Op::Remove) model.erase(id);
            else                  model[id] = {value, 1.0f};
        }
        return out;
    }

    void Apply(Model& m, const Change& c)
    {
        if (c.op == Op::Remove) m.erase(c.id);
        else                    m[c.id] = {c.value, 1.0f};
    }

    void Apply(DurableCollection& d, const Change& c)
    {
        switch (c.op) {
            case Op::Add:    d.AddVector(Vector(c.id, {c.value, 1.0f})); break;
            case Op::Upsert: d.Upsert(Vector(c.id, {c.value, 1.0f}));    break;
            case Op::Remove: d.RemoveVector(c.id);                       break;
        }
    }

    Model State(const Collection& c)
    {
        Model out;
        const auto& vectors = c.GetVectors();
        for (std::size_t slot = 0; slot < vectors.size(); ++slot)
            if (!c.IsDeleted(slot))
                out[vectors[slot].m_Id] = vectors[slot].m_values;
        return out;
    }

    std::string Describe(const Model& m)
    {
        std::string s = "{";
        for (const auto& [id, v] : m)
            s += " " + std::to_string(id) + ":" + std::to_string(static_cast<int>(v[0]));
        return s + " }";
    }
}

class CrashTest : public ::testing::TestWithParam<const char*> {
protected:
    fs::path dir;

    void SetUp() override {
        dir = fs::temp_directory_path() / (std::string("vortex_CrashTest_") + GetParam());
        fs::remove_all(dir);
    }

    void TearDown() override {
        DisarmFailPoints();
        fs::remove_all(dir);
    }
};

TEST_P(CrashTest, RecoversAtEveryHitOfThisFailpoint) {
    const char* failpoint = GetParam();
    const auto changes = MakeChanges();
    int crashes = 0;

    for (unsigned hit = 1; ; ++hit) {
        fs::remove_all(dir);

        Model before;                      // state after the last change that returned
        Model inFlight;                    // state if the crashing change had completed
        bool crashed = false;
        {
            std::optional<DurableCollection> d;
            d.emplace(DurableCollection::Create(
                dir, CollectionSchema{.dimension = kDim, .indexType = IndexType::Hnsw}, kOptions));

            ArmFailPoint(failpoint, hit);
            for (const Change& c : changes) {
                inFlight = before;
                Apply(inFlight, c);
                try {
                    Apply(*d, c);
                }
                catch (const InjectedCrash&) {
                    crashed = true;
                    break;
                }
                before = inFlight;
            }
            DisarmFailPoints();
        }   // the "dead process": its objects are gone, only the files remain

        if (!crashed)
            break;                         // this failpoint isn't reached `hit` times
        ++crashes;

        SCOPED_TRACE(std::string(failpoint) + ", hit " + std::to_string(hit));

        // 1. Recovery works, and the state is "before" or "before + the change in flight".
        Model recovered;
        {
            std::optional<DurableCollection> d;
            ASSERT_NO_THROW(d.emplace(DurableCollection::Open(dir, kOptions)));
            recovered = d->Read(State);
            EXPECT_TRUE(recovered == before || recovered == inFlight)
                << "recovered " << Describe(recovered)
                << "\nbefore    " << Describe(before)
                << "\nin flight " << Describe(inFlight);

            // 2. The log still works after the crash.
            d->AddVector(Vector(1000, {7.0f, 7.0f}));
        }

        // 3. ...and that new change survives another reopen, next to the old data.
        auto d = DurableCollection::Open(dir, kOptions);
        auto expected = recovered;
        expected[1000] = {7.0f, 7.0f};
        EXPECT_EQ(d.Read(State), expected);
    }

    // Every failpoint must actually be reached, or this test checks nothing.
    EXPECT_GT(crashes, 0) << failpoint << " was never reached";
}

INSTANTIATE_TEST_SUITE_P(
    EveryFailpoint, CrashTest,
    ::testing::Values(
        "wal.mid_record",              // half a record in the log
        "wal.before_sync",             // whole record written, not synced
        "wal.after_sync",              // record durable, memory not yet changed
        "save.mid_write",              // snapshot half written
        "save.before_sync",            // snapshot .tmp written
        "save.before_rename",          // snapshot .tmp synced, old snapshot still in place
        "save.after_rename",           // new snapshot in place
        "checkpoint.after_snapshot",   // new snapshot + old full log
        "checkpoint.after_truncate",   // log emptied, writer not reopened
        "maintain.after_compact"),     // memory compacted, nothing written yet
    [](const auto& info) {
        std::string name = info.param;
        for (char& ch : name) if (ch == '.') ch = '_';
        return name;
    });

TEST(FailPointTest, DoesNothingWhenNotArmed) {
    DisarmFailPoints();
    EXPECT_NO_THROW(FailPoint("anything"));
    EXPECT_FALSE(FailPointFired());
}

TEST(FailPointTest, FiresOnTheArmedHitOnly) {
    ArmFailPoint("x", 3);
    EXPECT_NO_THROW(FailPoint("y"));    // other names don't count
    EXPECT_NO_THROW(FailPoint("x"));
    EXPECT_NO_THROW(FailPoint("x"));
    EXPECT_THROW(FailPoint("x"), InjectedCrash);
    EXPECT_TRUE(FailPointFired());
    EXPECT_NO_THROW(FailPoint("x"));    // fires once
    DisarmFailPoints();
}

// ── The failpoints themselves, from many threads ────────────────────────────

TEST(FailPointThreads, ExactlyOneThreadCrashesOnTheArmedHit) {
    ArmFailPoint("test.race", 200);                 // the 200th time any thread gets there
    std::atomic<int> crashes {0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < 100; ++i) {         // 800 hits in total
                try { FailPoint("test.race"); }
                catch (const InjectedCrash&) { ++crashes; }
                FailPoint("test.other");            // a different name never fires
            }
        });
    }
    for (auto& th : threads) th.join();

    EXPECT_EQ(crashes.load(), 1);
    EXPECT_TRUE(FailPointFired());
    DisarmFailPoints();
    EXPECT_NO_THROW(FailPoint("test.race"));        // disarmed: nothing happens
}
