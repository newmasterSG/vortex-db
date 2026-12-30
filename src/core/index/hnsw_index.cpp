#include "vortex/index/hnsw_index.hpp"
#include "vortex/core/collection.hpp"
#include "vortex/core/distance.hpp"
#include <limits>
#include <queue>
#include <system_error>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include "vortex/core/collection.hpp"
#include "vortex/storage/binary_io.hpp"

namespace vortex::index {
    namespace io = vortex::storage::io;

    namespace {
        // Remembers which nodes one BeamSearch has already seen. Made to be reused:
        // Reset clears only what the previous search marked, not the whole index.
        class VisitedList {
        public:
            // Call before every search. Clearing here rather than at the end means that
            // a search stopped by an exception can't leave old marks behind.
            void Reset(std::size_t nodeCount) {
                for (const std::uint32_t n : m_marked)
                    m_bits[n / 64] = 0;
                m_marked.clear();

                const std::size_t words = (nodeCount + 63) / 64;
                if (m_bits.size() < words)
                    m_bits.resize(words, 0);
            }

            // Marks the node. Returns false if it was already marked.
            bool Mark(std::uint32_t node) {
                const std::uint64_t bit = std::uint64_t{1} << (node % 64);
                if (m_bits[node / 64] & bit)
                    return false;
                m_marked.push_back(node);
                m_bits[node / 64] |= bit;
                return true;
            }

        private:
            std::vector<std::uint64_t> m_bits;     // one bit per node
            std::vector<std::uint32_t> m_marked;   // the nodes whose bit is set
        };
    }

    std::uint32_t HnswIndex::RandomLevel() {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        double r = dist(m_rng);
        if (r == 0.0) r = std::numeric_limits<double>::min(); // avoid log(0)
        return static_cast<std::uint32_t>(-std::log(r) * m_levelMult);
    }

    std::uint32_t HnswIndex::AddNode(std::uint32_t slot) {
        const std::uint32_t level = RandomLevel();
        const auto nodeIdx = static_cast<std::uint32_t>(m_nodes.size());
        m_nodes.emplace_back(slot, level);
        return nodeIdx;
    }

    void HnswIndex::Build(const core::Collection& collection) {
        m_builtAtCompaction = collection.GetCompactionCount();
        m_nodes.clear();
        m_nodes.reserve(collection.Count());
        m_entryPoint.reset();
        m_maxLevel = 0;

        for (std::size_t slot = 0; slot < collection.SlotCount(); ++slot)
            if (!collection.IsDeleted(slot))
                AddNode(static_cast<std::uint32_t>(slot));

        EncodeAll(collection);
        if (m_nodes.empty())
            return;

        // All nodes exist now, so m_nodes doesn't grow or move while they are connected.
        // The highest node goes first: it becomes the entry point, and since no other
        // node is higher, the entry point stays the same for the whole build.
        const auto highest = std::max_element(m_nodes.begin(), m_nodes.end(),
            [](const HnswNode& a, const HnswNode& b) { return a.GetLevel() < b.GetLevel(); });
        const auto first = static_cast<std::uint32_t>(highest - m_nodes.begin());

        Connect(collection, first);
        ConnectAll(collection, first);
    }

    void HnswIndex::ConnectAll(const core::Collection& data, std::uint32_t first) {
        // Nodes connected at the same moment don't see each other. In a tiny graph that
        // would hurt, so one thread connects the first ones.
        constexpr std::size_t kSerialNodes = 1000;

        const std::size_t count = m_nodes.size();
        const std::size_t threadCount = m_config.buildThreads != 0
            ? m_config.buildThreads
            : std::max(1u, std::thread::hardware_concurrency());   // it may return 0 = unknown

        const std::size_t serialEnd = threadCount == 1 ? count : std::min(count, kSerialNodes);
        for (std::size_t i = 0; i < serialEnd; ++i)
            if (i != first)
                Connect(data, static_cast<std::uint32_t>(i));
        if (serialEnd == count)
            return;

        NodeLocks locks(count);
        std::atomic<std::size_t> next { serialEnd };
        std::exception_ptr error;
        std::mutex errorLock;

        auto work = [&] {
            try {
                // next++ gives every thread a different node.
                for (std::size_t i = next++; i < count; i = next++)
                    if (i != first)
                        Connect(data, static_cast<std::uint32_t>(i), &locks);
            } catch (...) {
                // An exception leaving a thread would end the program: keep the first one
                // for the caller, and leave no nodes for the other threads.
                const std::lock_guard guard(errorLock);
                if (!error)
                    error = std::current_exception();
                next = count;
            }
        };

        {
            std::vector<std::jthread> threads;
            const std::size_t helpers = std::min(threadCount, count - serialEnd) - 1;
            threads.reserve(helpers);
            try {
                for (std::size_t t = 0; t < helpers; ++t)
                    threads.emplace_back(work);
            } catch (const std::system_error&) {
                // The OS gave us fewer threads than we asked for: go on with those.
            }
            work();   // this thread helps too
        }             // leaving the block waits for the threads

        if (error)
            std::rethrow_exception(error);
    }

    const std::vector<std::uint32_t>& HnswIndex::ReadNeighbors(std::uint32_t nodeIdx, std::uint32_t level,
                                      std::vector<std::uint32_t>& buffer, NodeLocks* locks) const
    {
        const std::vector<std::uint32_t>& neighbors = m_nodes[nodeIdx].GetNeighbors(level);
        if (locks == nullptr)
            return neighbors;

        const std::lock_guard guard((*locks)[nodeIdx]);
        buffer = neighbors;
        return buffer;
    }

    std::vector<core::SearchResult> HnswIndex::Search(
        const core::Collection& data,
        const core::Vector& query,
        std::size_t topK,
        const core::Filter& filter
    ) const {
        // Nodes store slot numbers; Compact() renumbered them, so they point at the wrong vectors.
        if (data.GetCompactionCount() != m_builtAtCompaction)
            throw std::logic_error("Collection was compacted after Build; rebuild the index");

        if (topK == 0) return std::vector<core::SearchResult>{};

        const float queryNorm = PrepareQuery(data, query);

        if (m_nodes.size() == 0) return std::vector<core::SearchResult>{};

        const std::size_t ef = std::max(m_config.efSearch, topK);

        // A strict filter: count the matches, stopping as soon as there are "many".
        // If there are few, scoring just those is cheaper than walking the graph
        // through thousands of non-matching nodes to find them.
        if (!filter.IsAll()) {
            const std::size_t limit = ExactSearchLimit(ef);
            std::size_t matching = 0;
            const auto& vectors = data.GetVectors();
            for (std::size_t slot = 0; slot < vectors.size() && matching <= limit; ++slot)
                if (!data.IsDeleted(slot) && filter.Matches(vectors[slot].m_metadata))
                    ++matching;

            if (matching <= limit)
                return ExactSearch(data, query, queryNorm, topK, filter);
        }

        std::vector<Candidate> candidates;
        if (m_config.sq8) {
            // Rounded copies pick the candidates; exact scores decide the final order.
            // A few times topK is enough: rounding only swaps vectors that are almost
            // equally close, so a true result is never far down the list.
            constexpr std::size_t kRerankFactor = 4;
            const std::vector<std::uint8_t> code = m_codes.Encode(query.m_values.data());
            candidates = SearchGraph(data, [&](std::uint32_t n) { return m_codes.Score(m_metric, code, n); }, ef, filter);

            if (candidates.size() / kRerankFactor > topK)
                candidates.resize(topK * kRerankFactor);
            for (Candidate& c : candidates)
                c.score = ScoreNode(data, query, c.nodeIdx, queryNorm);
            std::sort(candidates.begin(), candidates.end(),
                      [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
        }
        else {
            candidates = SearchGraph(data, [&](std::uint32_t n) { return ScoreNode(data, query, n, queryNorm); }, ef, filter);
        }

        std::vector<core::SearchResult> results;
        results.reserve(std::min(topK, candidates.size()));
        for (const Candidate& c : candidates) {
            if (results.size() == topK)
                break;
            // BeamSearch already left these out; kept as a safety net.
            if (c.score == -std::numeric_limits<float>::infinity())
                continue;
            if (data.IsDeleted(m_nodes[c.nodeIdx].GetVectorId()))
                continue;
            if (!filter.Matches(VectorOf(data, c.nodeIdx).m_metadata))
                continue;

            // VectorOf: node position â†’ the Vector itself; m_Id is the user-facing id
            // (same id BruteForceIndex returns).
            results.push_back({ VectorOf(data, c.nodeIdx).m_Id, FinalScore(c.score) });
        }

        return results; 
    }

    template <typename ScoreFn>
    std::vector<Candidate> HnswIndex::SearchGraph(const core::Collection& data, const ScoreFn& score,
                                  std::size_t ef, const core::Filter& filter) const
    {
        // Greedy descent
        std::uint32_t start = *m_entryPoint;
        for (std::uint32_t l = m_maxLevel; l > 0; --l)
            start = GreedySearch(score, start, l);

        // Beam search on layer 0. Deleted and non-matching nodes are walked through but
        // never take a result place, so up to `ef` eligible results come back.
        return BeamSearch(data, score, start, 0, ef, &filter);
    }

    void HnswIndex::EncodeAll(const core::Collection& data) {
        if (!m_config.sq8)
            return;
        m_codes.Reset(data.GetDimension());
        m_codes.Reserve(m_nodes.size());
        for (std::uint32_t nodeIdx = 0; nodeIdx < m_nodes.size(); ++nodeIdx)
            m_codes.Set(nodeIdx, VectorOf(data, nodeIdx).m_values.data());
    }

    const core::Vector& HnswIndex::VectorOf(const core::Collection& data, std::uint32_t nodeIdx) const {
        return data.GetVectors()[m_nodes[nodeIdx].GetVectorId()];
    }

    float HnswIndex::ScoreNode(const core::Collection& data, const core::Vector& query, std::uint32_t nodeIdx, float queryNorm) const {
        auto s = Score(query, VectorOf(data, nodeIdx), queryNorm);
        // Unscorable = "infinitely far". NaN (e.g. a zero query vector under cosine
        // during Connect) is treated the same, so sorting and comparisons stay valid.
        if (!s || std::isnan(*s))
            return -std::numeric_limits<float>::infinity();
        return *s;
    }

    std::vector<std::uint32_t> HnswIndex::SelectNeighbors(const core::Collection& data,
                                  const std::vector<Candidate>& candidates, std::size_t maxCount) const
    {
        std::vector<std::uint32_t> kept;
        std::vector<std::uint32_t> skipped;
        kept.reserve(std::min(maxCount, candidates.size()));

        for (const Candidate& c : candidates) {
            if (kept.size() == maxCount)
                break;

            // Closer to a kept neighbor than to the node itself? Then it can be
            // reached through that neighbor, and the link is better spent elsewhere.
            const core::Vector& vector = VectorOf(data, c.nodeIdx);
            const bool reachable = std::any_of(kept.begin(), kept.end(), [&](std::uint32_t k) {
                return ScoreNode(data, vector, k, vector.m_norm) >= c.score;
            });
            (reachable ? skipped : kept).push_back(c.nodeIdx);
        }

        // Places left: fill them with the closest skipped ones, so no node is short of links.
        for (std::size_t i = 0; i < skipped.size() && kept.size() < maxCount; ++i)
            kept.push_back(skipped[i]);

        return kept;
    }

    void HnswIndex::Prune(const core::Collection& data, std::uint32_t nodeIdx, std::uint32_t layer, std::size_t maxLinks) {
        // Score every neighbor against THIS node's vector (not the newly inserted one).
        const core::Vector& base = VectorOf(data, nodeIdx);
        const float baseNorm = base.m_norm;

        std::vector<Candidate> scored;
        for (std::uint32_t n : m_nodes[nodeIdx].GetNeighbors(layer))
            scored.push_back({ ScoreNode(data, base, n, baseNorm), n });

        // Closest first, as SelectNeighbors expects.
        std::sort(scored.begin(), scored.end(),
                  [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

        // Dropped neighbors keep their link back to this node (one-way edges are fine:
        // search only follows a node's own outgoing list). Removing those backlinks
        // could leave nodes with too few links and make them unreachable.
        // Same behaviour as the HNSW paper and hnswlib.
        m_nodes[nodeIdx].SetNeighbors(layer, SelectNeighbors(data, scored, maxLinks));
    }

    template <typename ScoreFn>
    std::uint32_t HnswIndex::GreedySearch(const ScoreFn& score,
                                      std::uint32_t start, std::uint32_t level, NodeLocks* locks) const
    {
        std::vector<std::uint32_t> buffer;
        std::uint32_t current = start;        
        float beatScore = score(current);       
        
        bool improved = true;
        while (improved) {
            improved = false;
            for (std::uint32_t n : ReadNeighbors(current, level, buffer, locks)) {
                float s = score(n);
                if (s > beatScore) {
                    beatScore = s;
                    current = n;
                    improved = true;
                }
            }
        }

        return current;
    }

    template <typename ScoreFn>
    std::vector<Candidate> HnswIndex::BeamSearch(const core::Collection& data, const ScoreFn& score,
                                  std::uint32_t start, std::uint32_t level,
                                  std::size_t ef, const core::Filter* resultFilter, NodeLocks* locks) const
    {
        std::vector<std::uint32_t> buffer;
        auto bestOnTop  = [](const Candidate& a, const Candidate& b) { return a.score < b.score; };
        auto worstOnTop = [](const Candidate& a, const Candidate& b) { return a.score > b.score; };

        // toVisit: nodes to expand, closest first. Any node, deleted ones too: they are bridges.
        // best:    the result so far, worst on top so it can be dropped. Only eligible nodes.
        std::priority_queue<Candidate, std::vector<Candidate>, decltype(bestOnTop)>  toVisit(bestOnTop);
        std::priority_queue<Candidate, std::vector<Candidate>, decltype(worstOnTop)> best(worstOnTop);

        // One list per thread, so searches running at the same time never share it.
        // Indexes on the same thread do share it, which is fine: Reset starts it clean.
        thread_local VisitedList threadList;
        VisitedList& visited = threadList;   // look up the thread's copy only once
        visited.Reset(m_nodes.size());

        // May this node be returned? In a query: only live, scorable, matching nodes.
        const bool filtering = resultFilter != nullptr && !resultFilter->IsAll();
        auto eligible = [&](const Candidate& c) {
            if (resultFilter == nullptr) return true;      // Connect: any node
            if (c.score == -std::numeric_limits<float>::infinity()) return false;
            const std::uint32_t slot = m_nodes[c.nodeIdx].GetVectorId();
            if (data.IsDeleted(slot)) return false;
            return !filtering || resultFilter->Matches(data.GetVectors()[slot].m_metadata);
        };

        const Candidate first{ score(start), start };
        toVisit.push(first);
        if (eligible(first))
            best.push(first);
        visited.Mark(start);

        while (!toVisit.empty()) {
            const Candidate cur = toVisit.top();
            toVisit.pop();

            // Stop only once `best` is full: until then keep walking outward,
            // through deleted nodes if needed, to find enough live ones.
            if (best.size() >= ef && cur.score < best.top().score)
                break;

            for (std::uint32_t n : ReadNeighbors(cur.nodeIdx, level, buffer, locks)) {
                if (!visited.Mark(n)) continue;          // seen before

                const Candidate next{ score(n), n };
                if (best.size() < ef || next.score > best.top().score) {
                    toVisit.push(next);                  // always worth walking through
                    if (eligible(next)) {
                        best.push(next);
                        if (best.size() > ef)
                            best.pop();                  // drop the worst
                    }
                }
            }
        }

        std::vector<Candidate> result;
        result.reserve(best.size());
        while (!best.empty())
        {
            result.push_back(best.top());
            best.pop();
        }

        std::reverse(result.begin(), result.end());
        return result;
    }

    void HnswIndex::Add(const core::Collection& data, std::uint32_t slot) {
        
        if (data.GetCompactionCount() != m_builtAtCompaction)
            throw std::logic_error("Collection was compacted after Build; rebuild the index");

        if (slot >= data.SlotCount())
            throw std::out_of_range("HnswIndex::Add: no such slot in the collection");

        if (data.IsDeleted(slot))
            return;   // a tombstone has nothing to index

        const std::uint32_t nodeIdx = AddNode(slot);
        if (m_config.sq8 && !m_codes.IsReset())
            m_codes.Reset(data.GetDimension());          // Add without a Build before it
        if (m_config.sq8)
            m_codes.Set(nodeIdx, VectorOf(data, nodeIdx).m_values.data());
        Connect(data, nodeIdx);
    }

    void HnswIndex::Connect(const core::Collection& data, std::uint32_t nodeIdx, NodeLocks* locks) {
        const std::uint32_t level = m_nodes[nodeIdx].GetLevel();
        
        // First node: nothing to connect to, it is the graph.
        if (!m_entryPoint) {
            m_entryPoint = nodeIdx;
            m_maxLevel = level;
            return;
        }

        const core::Vector& query = VectorOf(data, nodeIdx);   
        const float queryNorm = query.m_norm;
        // Always exact, also with SQ8: a better graph, and it's only built once.
        const auto score = [&](std::uint32_t n) { return ScoreNode(data, query, n, queryNorm); };

        // GREEDY SEARCH 
        std::uint32_t start = *m_entryPoint;
        for (std::uint32_t l = m_maxLevel; l > level; --l)
            start = GreedySearch(score, start, l, locks);

        // 1. Choose the links on every layer the node shares with the graph, top to 0.
        //    Nothing in the graph changes yet, so the node can't find itself.
        const std::uint32_t topLayer = std::min(level, m_maxLevel);
        std::vector<std::vector<std::uint32_t>> links(topLayer + 1);   // links[layer]
        for (std::int64_t l = topLayer; l >= 0; l--) {
            const auto layer = static_cast<std::uint32_t>(l);
            const std::vector<Candidate> candidates = BeamSearch(data, score, start, layer, m_config.efConstruction, /*resultFilter*/ nullptr, locks);
            links[layer] = SelectNeighbors(data, candidates, m_config.M);
            start = candidates[0].nodeIdx;
        }

        // 2. Links from the new node. It is still invisible: nobody links to it,
        //    so this needs no lock.
        for (std::uint32_t layer = 0; layer <= topLayer; ++layer)
            m_nodes[nodeIdx].SetNeighbors(layer, links[layer]);

        // 3. Links to the new node, bottom to top: whoever reaches it on some layer
        //    can always continue on the layers below.
        for (std::uint32_t layer = 0; layer <= topLayer; ++layer) {
            const std::size_t maxLinks = (layer == 0) ? 2 * m_config.M : m_config.M;
            for (const std::uint32_t other : links[layer]) {
                std::unique_lock<std::mutex> guard;
                if (locks != nullptr)
                    guard = std::unique_lock((*locks)[other]);

                m_nodes[other].AddNeighbor(layer, nodeIdx);

                // If `other` now has too many links, choose again which ones to keep.
                // A close new node can replace a far old link this way.
                if (m_nodes[other].GetNeighbors(layer).size() > maxLinks)
                    Prune(data, other, layer, maxLinks);
            }
        }

        // Only now, with the node linked, may it become the entry point.
        // Never happens in a parallel build: Build connects the highest node first.
        if (level > m_maxLevel) {
            m_entryPoint = nodeIdx;
            m_maxLevel = level;
        }
    }

    void HnswIndex::Save(std::ostream& out) const {
       io::writePod(out, m_entryPoint.value_or(0));
       io::writePod(out, m_maxLevel);
       io::writePod(out, static_cast<std::uint64_t>(m_nodes.size()));

       for (const HnswNode& node : m_nodes) {
         io::writePod(out, node.GetVectorId());
         io::writePod(out, node.GetLevel());

         for (std::size_t layer = 0; layer <= node.GetLevel(); ++layer) {
            const auto& neighbors = node.GetNeighbors(layer);
            
            io::writePod(out, static_cast<std::uint32_t>(neighbors.size()));
            for (std::uint32_t n : neighbors)
                io::writePod(out, n);
         }
       }
    }

    void HnswIndex::Load(std::istream& in, const core::Collection& data) {
        const auto entry = io::readPod<std::uint32_t>(in);
        const auto maxLevel = io::readPod<std::uint32_t>(in);
        const auto nodeCount = io::readPod<std::uint64_t>(in);

        if (nodeCount > data.SlotCount())
            throw std::runtime_error("HNSW: more nodes than slots");
        if (nodeCount > 0 && entry >= nodeCount)
            throw std::runtime_error("HNSW: entry point out of range");
        std::vector<HnswNode> nodes;                    
        nodes.reserve(nodeCount);
        std::vector<bool> seen(data.SlotCount(), false); 
        for (std::size_t i = 0; i < nodeCount; ++i) {
            const auto slot = io::readPod<std::uint32_t>(in);
            const auto level = io::readPod<std::uint32_t>(in);
            if (slot >= data.SlotCount()) throw std::runtime_error("HNSW: slot out of range");
            if (seen[slot]) throw std::runtime_error("HNSW: slot used by two nodes");   // only after the range check
            if (level > 64) throw std::runtime_error("HNSW: level too high");
            seen[slot] = true;
            HnswNode node(slot, level);
            for (std::size_t layer = 0; layer <= level; ++layer) {
                const auto count = io::readPod<std::uint32_t>(in);
                const std::size_t maxLinks = (layer == 0) ? 2 * m_config.M : m_config.M;
                if (count > maxLinks)
                    throw std::runtime_error("HNSW: too many neighbors");

                std::vector<std::uint32_t> neighbors(count);
                for (auto& n: neighbors) {
                    n = io::readPod<std::uint32_t>(in);
                    if (n >= nodeCount) throw std::runtime_error("HNSW: neighbor out of range");
                }

                node.SetNeighbors(layer, std::move(neighbors));
            }

           nodes.push_back(std::move(node));
        }
        if (nodeCount > 0 && nodes[entry].GetLevel() != maxLevel)
            throw std::runtime_error("HNSW: max level does not match the entry point");

        m_nodes = std::move(nodes);                  
        m_entryPoint = nodeCount > 0 ? std::optional{entry} : std::nullopt;
        m_maxLevel = maxLevel;
        m_builtAtCompaction = data.GetCompactionCount();   
        EncodeAll(data);      // not saved: quick to compute again from the vectors
    }
}