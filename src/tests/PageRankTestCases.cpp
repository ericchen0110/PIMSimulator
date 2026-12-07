// Real directed-graph PageRank on the existing autonomous sparse-PIM model.
// Fixed Jacobi iterations: no new ranks are visible until the iteration ends.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "MultiChannelMemorySystem.h"
#include "SparsePIMEnergy.h"
#include "gtest/gtest.h"

using namespace DRAMSim;
namespace
{
using Edge = std::pair<uint32_t, uint32_t>;
struct Graph
{
    uint32_t nodes = 0;
    std::vector<uint32_t> rowPtr, sources, degree;
};
Graph buildGraph(uint32_t n, const std::vector<Edge>& edges)
{
    if (!n) throw std::invalid_argument("PageRank needs at least one vertex");
    Graph g; g.nodes = n; g.rowPtr.assign(n + 1, 0); g.degree.assign(n, 0);
    for (auto e : edges)
    {
        if (e.first >= n || e.second >= n) throw std::invalid_argument("Invalid graph endpoint");
        ++g.degree[e.first]; ++g.rowPtr[e.second + 1];
    }
    std::partial_sum(g.rowPtr.begin(), g.rowPtr.end(), g.rowPtr.begin());
    auto cursor = g.rowPtr;
    g.sources.resize(edges.size());
    for (auto e : edges) g.sources[cursor[e.second]++] = e.first;
    return g;
}
Graph loadGraph(const std::string& path)
{
    std::ifstream stream(path);
    if (!stream) throw std::invalid_argument("Cannot open graph: " + path);
    std::vector<Edge> edges;
    std::vector<uint32_t> ids;
    std::string line;
    uint64_t expectedNodes = 0, expectedEdges = 0;
    while (std::getline(stream, line))
    {
        if (line.empty()) continue;
        if (line[0] == '#')
        {
            if (line.find("# Nodes:") == 0)
            {
                std::istringstream header(line);
                std::string token;
                header >> token >> token >> expectedNodes >> token >> expectedEdges;
            }
            continue;
        }
        uint64_t from, to;
        std::string extra;
        std::istringstream row(line);
        if (!(row >> from >> to) || row >> extra || from > UINT32_MAX || to > UINT32_MAX)
            throw std::invalid_argument("Malformed directed edge: " + line);
        edges.emplace_back(from, to); ids.push_back(from); ids.push_back(to);
    }
    std::sort(ids.begin(), ids.end()); ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if ((expectedNodes && ids.size() != expectedNodes) ||
        (expectedEdges && edges.size() != expectedEdges))
        throw std::invalid_argument("Graph counts do not match SNAP header (isolated IDs need an explicit vertex list)");
    if (ids.size() > UINT32_MAX || edges.size() > UINT32_MAX)
        throw std::invalid_argument("Graph exceeds 32-bit CSR capacity");
    // Ascending original IDs define row order; retain all edges, directions and self-links.
    std::map<uint32_t, uint32_t> remap;
    for (uint32_t i = 0; i < ids.size(); ++i) remap[ids[i]] = i;
    for (auto& edge : edges) edge = {remap.at(edge.first), remap.at(edge.second)};
    return buildGraph(ids.size(), edges);
}
std::vector<double> referenceStep(const Graph& g, const std::vector<double>& old, double damping)
{
    double dangling = 0;
    for (uint32_t i = 0; i < g.nodes; ++i) if (!g.degree[i]) dangling += old[i];
    std::vector<double> next(g.nodes, (1.0 - damping + damping * dangling) / g.nodes);
    for (uint32_t row = 0; row < g.nodes; ++row)
        for (uint32_t j = g.rowPtr[row]; j < g.rowPtr[row + 1]; ++j)
        {
            const auto source = g.sources[j];
            next[row] += damping * old[source] / g.degree[source];
        }
    return next;
}
// Match the specified scalar FP32 datapath exactly; FP64 remains a quality diagnostic.
std::vector<float> fp32Step(const Graph& g, const std::vector<float>& old, double damping)
{
    double dangling = 0;
    for (uint32_t i = 0; i < g.nodes; ++i) if (!g.degree[i]) dangling += old[i];
    const double base = (1.0 - damping + damping * dangling) / g.nodes;
    std::vector<float> next(g.nodes);
    for (uint32_t row = 0; row < g.nodes; ++row)
    {
        float sum = 0;
        for (uint32_t j = g.rowPtr[row]; j < g.rowPtr[row + 1]; ++j)
        {
            const auto source = g.sources[j];
            const float weight = 1.0f / g.degree[source];
            sum = sum + weight * old[source];
        }
        next[row] = base + damping * sum;
    }
    return next;
}
uint64_t aligned(uint64_t bytes) { return (bytes + 31) / 32 * 32; }
MemoryController::Activity activity(const MultiChannelMemorySystem& memory)
{
    MemoryController::Activity result;
    for (const auto* channel : memory.channels)
    {
        const auto& a = channel->memoryController->activity;
        result.reads += a.reads; result.writes += a.writes;
        result.activates += a.activates; result.precharges += a.precharges;
        result.refreshes += a.refreshes;
    }
    return result;
}
MemoryController::Activity difference(const MemoryController::Activity& a, const MemoryController::Activity& b)
{
    MemoryController::Activity d;
    d.reads = a.reads - b.reads; d.writes = a.writes - b.writes;
    d.activates = a.activates - b.activates; d.precharges = a.precharges - b.precharges;
    d.refreshes = a.refreshes - b.refreshes; return d;
}
struct Iteration
{
    uint64_t staging = 0, compute = 0, readback = 0;
    SparsePIM::Stats stats;
    MemoryController::Activity memory;
    double energyPJ = 0, l1Error = 0, mass = 0, residual = 0;
};
class PageRankDevice
{
    const Graph& graph;
    std::shared_ptr<MultiChannelMemorySystem> memory;
    SparsePIMJob job;
    std::vector<std::vector<BurstType>> images;
    std::vector<std::vector<uint32_t>> rows;
    std::vector<BurstType> returned;
    SparsePIMEnergyModel energy;
    unsigned macLatency;
    uint64_t drain(const char* phase)
    {
        const uint64_t begin = memory->currentClockCycle;
        while (memory->hasPendingTransactions())
        {
            if (memory->currentClockCycle - begin > 1000000000ULL)
                throw std::runtime_error("PageRank phase exceeded one billion simulated cycles");
            memory->update();
            const auto elapsed = memory->currentClockCycle - begin;
            if (elapsed % 5000000ULL == 0)
                std::cout << "PAGERANK_PROGRESS," << phase << ",cycles=" << elapsed << std::endl;
        }
        return memory->currentClockCycle - begin;
    }
    void writeRange(size_t id, uint64_t begin, uint64_t end)
    {
        for (uint64_t offset = begin; offset < end; offset += 32)
            if (!memory->addTransaction(true, SparsePIM::bankAddress(job.partitions[id], offset),
                                         &images[id][offset / 32]))
                throw std::runtime_error("PageRank write rejected");
    }
  public:
    uint64_t setupCycles = 0;
    unsigned blocks = 0, ranks = 0;
    double clockNS = 0;
    PageRankDevice(const Graph& g, const std::string& system, const std::string& model, unsigned latency)
        : graph(g), returned(g.nodes), energy(SparsePIMEnergyModel::load(model)), macLatency(latency)
    {
        auto& db = ConfigurationDB::getDB(); db.initialize();
        db.updatefromFile("ini/HBM2_samsung_2M_16B_x64.ini"); db.updatefromFile(system);
        const uint64_t capacity = (uint64_t(getConfigParam(UINT, "NUM_ROWS")) *
            getConfigParam(UINT, "NUM_COLS") * getConfigParam(UINT, "NUM_BANKS") *
            getConfigParam(UINT, "JEDEC_DATA_BUS_BITS") / 8 >> 20) * getConfigParam(UINT, "NUM_CHANS");
        memory = std::make_shared<MultiChannelMemorySystem>(
            "ini/HBM2_samsung_2M_16B_x64.ini", system, ".", "pagerank", capacity);
        const unsigned perRank = getConfigParam(UINT, "NUM_PIM_BLOCKS");
        const unsigned rankCount = getConfigParam(UINT, "NUM_RANKS");
        ranks = memory->channels.size() * rankCount; blocks = ranks * perRank;
        clockNS = getConfigParam(FLOAT, "tCK");
        job.columns = graph.nodes; job.partitions.resize(blocks);
        rows.resize(blocks); images.resize(blocks);
        for (uint32_t row = 0; row < graph.nodes; ++row) rows[row % blocks].push_back(row);
        for (unsigned id = 0; id < blocks; ++id)
        {
            auto& p = job.partitions[id];
            p.channel = id / (rankCount * perRank); p.rank = (id / perRank) % rankCount; p.block = id % perRank;
            p.rows = rows[id].size();
            for (auto row : rows[id]) p.entries += graph.rowPtr[row + 1] - graph.rowPtr[row];
            p.columns = aligned(4ULL * (p.rows + 1));
            p.values = aligned(p.columns + 4ULL * p.entries);
            p.input = aligned(p.values + 4ULL * p.entries);
            p.output = aligned(p.input + 4ULL * graph.nodes);
            if (!p.rows) continue;
            // Validate the last address before issuing any setup requests for this block.
            SparsePIM::bankAddress(p, p.output + 32ULL * (p.rows - 1));
            images[id].resize((p.output + 32ULL * p.rows) / 32);
            auto putInteger = [&](uint64_t offset, uint32_t value) {
                images[id][offset / 32].u32Data_[(offset % 32) / 4] = value;
            };
            auto putFloat = [&](uint64_t offset, float value) {
                images[id][offset / 32].fp32Data_[(offset % 32) / 4] = value;
            };
            uint32_t cursor = 0, localRow = 0;
            for (auto row : rows[id])
            {
                putInteger(4ULL * localRow++, cursor);
                for (uint32_t j = graph.rowPtr[row]; j < graph.rowPtr[row + 1]; ++j, ++cursor)
                {
                    const auto source = graph.sources[j];
                    putInteger(p.columns + 4ULL * cursor, source);
                    putFloat(p.values + 4ULL * cursor, 1.0f / graph.degree[source]);
                }
            }
            putInteger(4ULL * localRow, cursor);
            writeRange(id, 0, p.input); // Immutable metadata/weights loaded only once.
        }
        setupCycles = drain("setup");
        std::cout << "PAGERANK_SETUP,cycles=" << setupCycles << std::endl;
    }
    const std::string& modelName() const { return energy.name; }
    Iteration step(std::vector<float>& score, SparsePIMPolicy policy, double damping)
    {
        Iteration result;
        const auto before = activity(*memory);
        // Current model retains per-block vector replicas; charge every refresh.
        for (unsigned id = 0; id < blocks; ++id)
        {
            const auto& p = job.partitions[id];
            if (!p.rows) continue;
            for (uint32_t col = 0; col < graph.nodes; ++col)
                images[id][(p.input + 4ULL * col) / 32].fp32Data_[col % 8] = score[col];
            writeRange(id, p.input, p.output);
        }
        result.staging = drain("staging");
        memory->submitSparsePIM(job, policy, macLatency);
        result.compute = drain("compute"); result.stats = memory->sparsePIM()->stats();
        for (unsigned id = 0; id < blocks; ++id)
            for (size_t local = 0; local < rows[id].size(); ++local)
                if (!memory->addTransaction(false, SparsePIM::bankAddress(job.partitions[id],
                        job.partitions[id].output + 32ULL * local), &returned[rows[id][local]]))
                    throw std::runtime_error("PageRank result read rejected");
        result.readback = drain("readback");
        result.memory = difference(activity(*memory), before);
        const double ns = (result.staging + result.compute + result.readback) * clockNS;
        result.energyPJ = energy.dramPJ(result.memory, ns, ranks) +
            energy.pimPJ(result.stats, ns, blocks, policy == SparsePIMPolicy::Independent);
        double dangling = 0;
        for (uint32_t row = 0; row < graph.nodes; ++row) if (!graph.degree[row]) dangling += score[row];
        const double base = (1.0 - damping + damping * dangling) / graph.nodes;
        for (uint32_t row = 0; row < graph.nodes; ++row)
        {
            const float next = base + damping * returned[row].fp32Data_[0];
            result.residual += std::abs(double(next) - score[row]);
            score[row] = next; result.mass += next;
        }
        return result;
    }
};
std::string environment(const char* key, const std::string& fallback)
{
    const auto* value = std::getenv(key); return value ? value : fallback;
}
unsigned unsignedSetting(const char* key, unsigned fallback)
{
    const auto value = environment(key, std::to_string(fallback));
    size_t used = 0; const auto number = std::stoul(value, &used);
    if (used != value.size() || !number || number > UINT32_MAX || value[0] == '-')
        throw std::invalid_argument(std::string("Invalid setting: ") + key);
    return number;
}
const char* csvHeader = "control,iteration,nodes,edges,mac_cycles,physical_blocks,setup_cycles,"
    "staging_cycles,compute_cycles,readback_cycles,recurring_cycles,runtime_ns,reads,writes,activates,"
    "precharges,refreshes,macs,memory_wait_block_cycles,barrier_block_cycles,max_row_lead,"
    "estimated_energy_pj,estimated_average_power_mw,reference_l1_error,rank_mass,l1_residual,energy_model";

std::vector<float> run(const Graph& graph, SparsePIMPolicy policy, unsigned iterations,
                       const std::string& system, const std::string& model, unsigned latency,
                       std::ostream* csv = nullptr)
{
    PageRankDevice device(graph, system, model, latency);
    std::vector<float> score(graph.nodes, 1.0f / graph.nodes);
    std::vector<double> reference(graph.nodes, 1.0 / graph.nodes);
    auto fp32Reference = score;
    if (csv) { *csv << csvHeader << '\n'; csv->flush(); }
    for (unsigned iteration = 1; iteration <= iterations; ++iteration)
    {
        reference = referenceStep(graph, reference, 0.85);
        fp32Reference = fp32Step(graph, fp32Reference, 0.85);
        auto result = device.step(score, policy, 0.85);
        for (uint32_t row = 0; row < graph.nodes; ++row)
        {
            if (!std::isfinite(score[row]) || score[row] < 0)
                throw std::runtime_error("PageRank score must be finite and nonnegative");
            if (score[row] != fp32Reference[row])
                throw std::runtime_error("Device disagrees with scalar FP32 reference at row " + std::to_string(row));
            result.l1Error += std::abs(double(score[row]) - reference[row]);
        }
        // L1 distance to a unit-mass FP64 vector bounds the possible mass error.
        EXPECT_LE(std::abs(result.mass - 1.0), result.l1Error + 1e-12);
        EXPECT_EQ(result.stats.macs, graph.sources.size());
        EXPECT_EQ(result.stats.completedRows, graph.nodes);
        if (::testing::Test::HasFailure()) throw std::runtime_error("PageRank validation failed");
        const auto cycles = result.staging + result.compute + result.readback;
        if (csv)
            *csv << std::setprecision(15) << (policy == SparsePIMPolicy::Lockstep ? "lockstep" : "independent")
                 << ',' << iteration << ',' << graph.nodes << ',' << graph.sources.size() << ',' << latency
                 << ',' << device.blocks << ',' << device.setupCycles << ',' << result.staging << ','
                 << result.compute << ',' << result.readback << ',' << cycles << ',' << cycles * device.clockNS
                 << ',' << result.memory.reads << ',' << result.memory.writes << ',' << result.memory.activates
                 << ',' << result.memory.precharges << ',' << result.memory.refreshes << ',' << result.stats.macs
                 << ',' << result.stats.memoryWaitCycles << ',' << result.stats.barrierCycles << ',' << result.stats.maxRowLead
                 << ',' << result.energyPJ << ',' << result.energyPJ / (cycles * device.clockNS)
                 << ',' << result.l1Error << ',' << result.mass << ',' << result.residual << ',' << device.modelName() << '\n';
        std::cout << "PAGERANK_ITERATION," << iteration << ",compute=" << result.compute
                  << ",recurring=" << cycles << ",reference_l1=" << result.l1Error << std::endl;
        if (csv) csv->flush();
    }
    return score;
}

TEST(PageRankControl, host_storage_index_preserves_values_and_simulated_timing)
{
    struct RestoreEnvironment
    {
        bool existed = std::getenv("PIM_FAST_STORAGE") != nullptr;
        std::string saved = existed ? std::getenv("PIM_FAST_STORAGE") : "";
        ~RestoreEnvironment()
        {
            if (existed) setenv("PIM_FAST_STORAGE", saved.c_str(), 1);
            else unsetenv("PIM_FAST_STORAGE");
        }
    } restore;
    std::vector<Edge> edges;
    for (uint32_t from = 0; from < 128; ++from)
        for (uint32_t j = 0; j < from % 13; ++j) edges.emplace_back(from, (from + 7*j) % 128);
    const auto graph = buildGraph(128, edges);
    std::ostringstream slow, fast;
    setenv("PIM_FAST_STORAGE", "0", 1);
    const auto a = run(graph, SparsePIMPolicy::Independent, 3, "system_hbm_1ch.ini",
                       "data/sparse_matrices/pim_energy_example.txt", 1, &slow);
    setenv("PIM_FAST_STORAGE", "1", 1);
    const auto b = run(graph, SparsePIMPolicy::Independent, 3, "system_hbm_1ch.ini",
                       "data/sparse_matrices/pim_energy_example.txt", 1, &fast);
    EXPECT_EQ(a, b);
    EXPECT_EQ(slow.str(), fast.str()); // All phase cycles, commands and energy match exactly.
}
TEST(PageRankControl, loader_preserves_direction_self_links_and_counts)
{
    const auto graph = loadGraph("data/pagerank/tiny-directed.txt");
    EXPECT_EQ(graph.nodes, 5U);
    EXPECT_EQ(graph.rowPtr, (std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
    EXPECT_EQ(graph.sources, (std::vector<uint32_t>{2, 0, 1, 2, 4}));
    EXPECT_EQ(graph.degree, (std::vector<uint32_t>{1, 1, 2, 0, 1}));
}
TEST(PageRankControl, reference_step_matches_hand_calculation)
{
    const auto graph = buildGraph(5, {{0,1}, {1,2}, {2,0}, {2,3}});
    const auto next = referenceStep(graph, std::vector<double>(5, 0.2), 0.85);
    const std::vector<double> expected{0.183, 0.268, 0.268, 0.183, 0.098};
    for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(next[i], expected[i], 1e-14);
    const auto modeled = fp32Step(graph, std::vector<float>(5, 0.2f), 0.85);
    for (size_t i = 0; i < expected.size(); ++i) EXPECT_NEAR(modeled[i], expected[i], 1e-7);
}
TEST(PageRankControl, dangling_and_isolated_vertices_match_reference_and_policies)
{
    const auto graph = buildGraph(5, {{0,1}, {1,2}, {2,0}, {2,3}});
    const auto a = run(graph, SparsePIMPolicy::Lockstep, 5, "system_hbm_1ch.ini",
                       "data/sparse_matrices/pim_energy_example.txt", 1);
    const auto b = run(graph, SparsePIMPolicy::Independent, 5, "system_hbm_1ch.ini",
                       "data/sparse_matrices/pim_energy_example.txt", 1);
    EXPECT_EQ(a, b);
}
TEST(PageRankControl, all_dangling_vertices_remain_uniform)
{
    const auto graph = buildGraph(3, {});
    const auto score = run(graph, SparsePIMPolicy::Independent, 3, "system_hbm_1ch.ini",
                           "data/sparse_matrices/pim_energy_example.txt", 1);
    for (float value : score) EXPECT_NEAR(value, 1.0 / 3, 1e-7);
}
TEST(PageRankBenchmark, configured_graph)
{
    if (!std::getenv("PAGERANK_GRAPH")) GTEST_SKIP() << "Set PAGERANK_GRAPH or use scripts/run_pagerank_benchmarks.sh";
    const auto graph = loadGraph(environment("PAGERANK_GRAPH", ""));
    const auto control = environment("PAGERANK_CONTROL", "lockstep");
    ASSERT_TRUE(control == "lockstep" || control == "independent");
    std::ofstream csv(environment("PAGERANK_CSV", "results/pagerank.csv"));
    ASSERT_TRUE(csv.good()) << "Create the result directory before running";
    const auto score = run(graph, control == "lockstep" ? SparsePIMPolicy::Lockstep : SparsePIMPolicy::Independent,
        unsignedSetting("PAGERANK_ITERATIONS", 3),
        environment("PAGERANK_SYSTEM_CONFIG", "data/pagerank/system_hbm_16ch_quiet.ini"),
        environment("PAGERANK_ENERGY_MODEL", "data/sparse_matrices/pim_energy_example.txt"),
        unsignedSetting("PAGERANK_MAC_CYCLES", 1), &csv);
    const auto output = environment("PAGERANK_RANKS", "");
    if (!output.empty())
    {
        std::ofstream ranks(output, std::ios::binary);
        ranks.write(reinterpret_cast<const char*>(score.data()), score.size() * sizeof(float));
        ASSERT_TRUE(ranks.good());
    }
}
} // namespace
