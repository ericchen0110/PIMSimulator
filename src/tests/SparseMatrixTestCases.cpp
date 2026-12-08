/***************************************************************************************************
 * Reproducible host-side sparse matrix/vector multiplication benchmarks.
 *
 * These tests use the existing HBM path only.  They establish a pre-PIM memory-system baseline;
 * PIMSimulator does not model host CPU instructions or caches, so cycles reported here are memory
 * service cycles rather than complete CPU execution time.
 **************************************************************************************************/

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "MultiChannelMemorySystem.h"
#include "SparsePIMEnergy.h"
#include "gtest/gtest.h"

using namespace DRAMSim;

namespace
{

struct CsrMatrix
{
    uint32_t rows;
    uint32_t cols;
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col_idx;
    std::vector<float> values;
};

struct BenchmarkSpec
{
    std::string group;
    std::string name;
    uint32_t rows;
    uint32_t cols;
    std::string pattern;
    uint32_t nnz_per_row;
    std::string format;
    std::string system_config;
    uint32_t block_size;
    uint32_t seed;
    bool sparse_scheduler = false;
};

struct PackedStream
{
    uint64_t bytes;
    SparseRequestType request_type;
};

struct TrafficPlan
{
    std::vector<PackedStream> packed_streams;
    std::vector<uint32_t> input_columns;
    uint64_t stored_entries = 0;
};

struct BenchmarkResult
{
    uint64_t cycles = 0;
    uint64_t reads = 0;
    uint64_t writes = 0;
    uint64_t active_channels = 0;
    uint64_t max_channel_transactions = 0;
    double average_channel_transactions = 0.0;
    double channel_imbalance = 0.0;
    uint64_t energy = 0;
    uint64_t stored_entries = 0;
    uint64_t sparse_scheduled = 0;
    uint64_t reordered = 0;
    uint64_t row_hit_admissions = 0;
    uint64_t starvation_promotions = 0;
    uint64_t queue_wait = 0;
    uint64_t activates = 0;
    uint64_t precharges = 0;
};

uint64_t hash64(uint64_t value)
{
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

uint32_t envUnsigned(const char* name, uint32_t default_value)
{
    const char* value = std::getenv(name);
    return value == nullptr ? default_value : static_cast<uint32_t>(std::stoul(value));
}

std::string envString(const char* name, const std::string& default_value)
{
    const char* value = std::getenv(name);
    return value == nullptr ? default_value : value;
}

BenchmarkSpec specFromEnvironment()
{
    return {envString("SPMV_GROUP", "smoke"),
            envString("SPMV_NAME", "default"),
            envUnsigned("SPMV_ROWS", 256),
            envUnsigned("SPMV_COLS", 256),
            envString("SPMV_PATTERN", "uniform"),
            envUnsigned("SPMV_NNZ_PER_ROW", 8),
            envString("SPMV_FORMAT", "csr"),
            envString("SPMV_SYSTEM_CONFIG", "system_hbm.ini"),
            envUnsigned("SPMV_BLOCK_SIZE", 4),
            envUnsigned("SPMV_SEED", 570),
            envString("SPMV_SCHEDULER", "baseline") != "baseline"};
}

uint32_t entriesInRow(const BenchmarkSpec& spec, uint32_t row)
{
    if (spec.pattern == "moderate_skew")
    {
        const uint32_t limit = std::max(2U, 2 * spec.nnz_per_row);
        return 1 + hash64(spec.seed + row) % limit;
    }
    if (spec.pattern == "heavy_skew" || spec.pattern == "social_proxy")
    {
        return row % 32 == 0 ? std::min(spec.cols, 16 * spec.nnz_per_row)
                             : std::max(1U, spec.nnz_per_row / 2);
    }
    if (spec.pattern == "road_proxy")
    {
        return 2 + hash64(spec.seed + row) % std::max(1U, spec.nnz_per_row - 1);
    }
    return std::min(spec.cols, spec.nnz_per_row);
}

uint32_t candidateColumn(const BenchmarkSpec& spec, uint32_t row, uint32_t entry,
                         uint32_t attempt, uint32_t row_entries)
{
    if (spec.pattern == "banded" || spec.pattern == "sequential" ||
        spec.pattern == "road_proxy")
    {
        const int64_t offset = static_cast<int64_t>(entry) - row_entries / 2;
        return static_cast<uint32_t>((static_cast<int64_t>(row) + offset + spec.cols) % spec.cols);
    }
    if (spec.pattern == "block" || spec.pattern == "circuit_proxy")
    {
        constexpr uint32_t locality_block = 32;
        const uint32_t block_start = (row / locality_block) * locality_block;
        if (spec.pattern == "circuit_proxy" && entry % 5 == 0)
        {
            return hash64(spec.seed + row * 131ULL + entry + attempt) % spec.cols;
        }
        return (block_start + entry + attempt) % spec.cols;
    }
    if (spec.pattern == "hotset" || spec.pattern == "social_proxy")
    {
        const uint32_t hot_columns = std::min(spec.cols, std::max(16U, spec.cols / 16));
        return hash64(spec.seed + row * 131ULL + entry * 17ULL + attempt) % hot_columns;
    }
    return hash64(spec.seed + row * 0x10001ULL + entry * 131ULL + attempt) % spec.cols;
}

CsrMatrix makeMatrix(const BenchmarkSpec& spec)
{
    CsrMatrix matrix{spec.rows, spec.cols, {0}, {}, {}};
    for (uint32_t row = 0; row < spec.rows; ++row)
    {
        const uint32_t row_entries = std::min(spec.cols, entriesInRow(spec, row));
        std::vector<uint32_t> columns;
        columns.reserve(row_entries);
        for (uint32_t entry = 0; entry < row_entries; ++entry)
        {
            uint32_t attempt = 0;
            uint32_t column = 0;
            do
            {
                column = candidateColumn(spec, row, entry, attempt++, row_entries);
            } while (std::find(columns.begin(), columns.end(), column) != columns.end());
            columns.push_back(column);
        }

        for (uint32_t entry = 0; entry < columns.size(); ++entry)
        {
            matrix.col_idx.push_back(columns[entry]);
            matrix.values.push_back(static_cast<float>((row + entry + spec.seed) % 17 + 1) / 17.0F);
        }
        matrix.row_ptr.push_back(static_cast<uint32_t>(matrix.col_idx.size()));
    }
    return matrix;
}

std::vector<float> spmvCsr(const CsrMatrix& matrix, const std::vector<float>& input)
{
    std::vector<float> output(matrix.rows, 0.0F);
    for (uint32_t row = 0; row < matrix.rows; ++row)
    {
        for (uint32_t index = matrix.row_ptr[row]; index < matrix.row_ptr[row + 1]; ++index)
        {
            output[row] += matrix.values[index] * input[matrix.col_idx[index]];
        }
    }
    return output;
}

std::vector<float> spmvDenseReference(const CsrMatrix& matrix, const std::vector<float>& input)
{
    std::vector<float> dense(static_cast<size_t>(matrix.rows) * matrix.cols, 0.0F);
    for (uint32_t row = 0; row < matrix.rows; ++row)
    {
        for (uint32_t index = matrix.row_ptr[row]; index < matrix.row_ptr[row + 1]; ++index)
        {
            dense[static_cast<size_t>(row) * matrix.cols + matrix.col_idx[index]] =
                matrix.values[index];
        }
    }

    std::vector<float> output(matrix.rows, 0.0F);
    for (uint32_t row = 0; row < matrix.rows; ++row)
    {
        for (uint32_t col = 0; col < matrix.cols; ++col)
        {
            output[row] += dense[static_cast<size_t>(row) * matrix.cols + col] * input[col];
        }
    }
    return output;
}

TrafficPlan makeTrafficPlan(const CsrMatrix& matrix, const BenchmarkSpec& spec)
{
    TrafficPlan plan;
    const uint64_t nnz = matrix.values.size();

    if (spec.format == "csr")
    {
        plan.packed_streams = {{(matrix.rows + 1ULL) * sizeof(uint32_t), SPARSE_METADATA},
                               {nnz * sizeof(uint32_t), SPARSE_INDEX},
                               {nnz * sizeof(float), SPARSE_VALUE}};
        plan.input_columns = matrix.col_idx;
        plan.stored_entries = nnz;
    }
    else if (spec.format == "coo")
    {
        plan.packed_streams = {{nnz * sizeof(uint32_t), SPARSE_METADATA},
                               {nnz * sizeof(uint32_t), SPARSE_INDEX},
                               {nnz * sizeof(float), SPARSE_VALUE}};
        plan.input_columns = matrix.col_idx;
        plan.stored_entries = nnz;
    }
    else if (spec.format == "ell")
    {
        uint64_t max_row_entries = 0;
        for (uint32_t row = 0; row < matrix.rows; ++row)
        {
            max_row_entries = std::max<uint64_t>(
                max_row_entries, matrix.row_ptr[row + 1] - matrix.row_ptr[row]);
        }
        plan.stored_entries = matrix.rows * max_row_entries;
        plan.packed_streams = {{plan.stored_entries * sizeof(uint32_t), SPARSE_INDEX},
                               {plan.stored_entries * sizeof(float), SPARSE_VALUE}};
        for (uint32_t row = 0; row < matrix.rows; ++row)
        {
            const uint32_t begin = matrix.row_ptr[row];
            const uint32_t end = matrix.row_ptr[row + 1];
            for (uint64_t slot = 0; slot < max_row_entries; ++slot)
            {
                plan.input_columns.push_back(slot < end - begin ? matrix.col_idx[begin + slot] : 0);
            }
        }
    }
    else if (spec.format == "bcsr")
    {
        const uint32_t block = std::max(1U, spec.block_size);
        const uint32_t block_rows = (matrix.rows + block - 1) / block;
        uint64_t blocks = 0;
        for (uint32_t block_row = 0; block_row < block_rows; ++block_row)
        {
            std::set<uint32_t> block_columns;
            const uint32_t row_end = std::min(matrix.rows, (block_row + 1) * block);
            for (uint32_t row = block_row * block; row < row_end; ++row)
            {
                for (uint32_t index = matrix.row_ptr[row]; index < matrix.row_ptr[row + 1]; ++index)
                {
                    block_columns.insert(matrix.col_idx[index] / block);
                }
            }
            blocks += block_columns.size();
            for (uint32_t block_col : block_columns)
            {
                for (uint32_t row_in_block = 0; row_in_block < block; ++row_in_block)
                {
                    for (uint32_t col_in_block = 0; col_in_block < block; ++col_in_block)
                    {
                        plan.input_columns.push_back(
                            std::min(matrix.cols - 1, block_col * block + col_in_block));
                    }
                }
            }
        }
        plan.stored_entries = blocks * block * block;
        plan.packed_streams = {{(block_rows + 1ULL) * sizeof(uint32_t), SPARSE_METADATA},
                               {blocks * sizeof(uint32_t), SPARSE_INDEX},
                               {plan.stored_entries * sizeof(float), SPARSE_VALUE}};
    }
    else
    {
        throw std::invalid_argument("Unsupported sparse format: " + spec.format);
    }
    return plan;
}

uint64_t alignUp(uint64_t address, uint64_t alignment)
{
    return ((address + alignment - 1) / alignment) * alignment;
}

void addPackedTraffic(const std::shared_ptr<MultiChannelMemorySystem>& memory, bool is_write,
                      uint64_t base_address, uint64_t size_in_bytes, uint64_t burst_bytes,
                      BurstType* data, SparseRequestType request_type,
                      uint64_t dependency_base = 0)
{
    for (uint64_t offset = 0; offset < size_in_bytes; offset += burst_bytes)
    {
        auto* transaction = new Transaction(is_write ? DATA_WRITE : DATA_READ,
                                            base_address + offset, data);
        transaction->setSparseMetadata(request_type, dependency_base + offset / burst_bytes);
        ASSERT_TRUE(memory->addTransaction(transaction));
    }
}

BenchmarkResult runMemoryBenchmark(const CsrMatrix& matrix, const BenchmarkSpec& spec)
{
    const TrafficPlan plan = makeTrafficPlan(matrix, spec);
    auto memory = std::make_shared<MultiChannelMemorySystem>(
        "ini/HBM2_samsung_2M_16B_x64.ini", spec.system_config, ".", spec.name, 256 * 64);
    memory->setSparseSchedulingEnabled(spec.sparse_scheduler);
    const uint64_t burst_bytes =
        getConfigParam(UINT, "JEDEC_DATA_BUS_BITS") * getConfigParam(UINT, "BL") / 8;

    BurstType data;
    uint64_t next_base = 0;
    for (const PackedStream& stream : plan.packed_streams)
    {
        next_base = alignUp(next_base, burst_bytes);
        addPackedTraffic(memory, false, next_base, stream.bytes, burst_bytes, &data,
                         stream.request_type,
                         stream.request_type == SPARSE_METADATA ? (1ULL << 63) : 0);
        next_base += stream.bytes;
    }

    const uint64_t input_base = alignUp(next_base, burst_bytes);
    for (size_t entry = 0; entry < plan.input_columns.size(); ++entry)
    {
        const uint32_t col = plan.input_columns[entry];
        const uint64_t input_offset = static_cast<uint64_t>(col) * sizeof(float);
        const uint64_t input_burst = (input_offset / burst_bytes) * burst_bytes;
        auto* transaction = new Transaction(DATA_READ, input_base + input_burst, &data);
        transaction->setSparseMetadata(SPARSE_VECTOR,
                                       entry / std::max<uint64_t>(1, burst_bytes / sizeof(float)));
        EXPECT_TRUE(memory->addTransaction(transaction));
    }

    const uint64_t output_base = alignUp(input_base + matrix.cols * sizeof(float), burst_bytes);
    addPackedTraffic(memory, true, output_base, matrix.rows * sizeof(float), burst_bytes, &data,
                     SPARSE_OUTPUT);

    BenchmarkResult result;
    result.stored_entries = plan.stored_entries;
    while (memory->hasPendingTransactions())
    {
        memory->update();
        ++result.cycles;
    }

    for (auto* channel : memory->channels)
    {
        const uint64_t channel_reads = channel->memoryController->totalReads;
        const uint64_t channel_writes = channel->memoryController->totalWrites;
        const uint64_t channel_transactions = channel_reads + channel_writes;
        result.reads += channel_reads;
        result.writes += channel_writes;
        result.active_channels += channel_transactions > 0;
        result.max_channel_transactions =
            std::max(result.max_channel_transactions, channel_transactions);
        for (uint64_t value : channel->memoryController->burstEnergy)
        {
            result.energy += value;
        }
        for (uint64_t value : channel->memoryController->actpreEnergy)
        {
            result.energy += value;
        }
        const auto& scheduler = channel->memoryController->getSparseSchedulerStats();
        result.sparse_scheduled += scheduler.sparseTransactions;
        result.reordered += scheduler.reorderedTransactions;
        result.row_hit_admissions += scheduler.rowHitAdmissions;
        result.starvation_promotions += scheduler.starvationPromotions;
        result.queue_wait += scheduler.totalQueueWait;
        result.activates += channel->memoryController->getTotalActivates();
        result.precharges += channel->memoryController->getTotalPrecharges();
    }
    result.average_channel_transactions =
        static_cast<double>(result.reads + result.writes) / memory->channels.size();
    result.channel_imbalance = result.average_channel_transactions == 0.0
                                   ? 0.0
                                   : result.max_channel_transactions /
                                         result.average_channel_transactions;
    return result;
}

void printResult(const CsrMatrix& matrix, const BenchmarkSpec& spec,
                 const BenchmarkResult& result)
{
    const double density = static_cast<double>(matrix.values.size()) /
                           (static_cast<double>(matrix.rows) * matrix.cols);
    std::cout << "SPMV_RESULT,"
              << spec.group << ',' << spec.name << ',' << spec.pattern << ',' << spec.format << ','
              << spec.system_config << ',' << matrix.rows << ',' << matrix.cols << ','
              << matrix.values.size() << ',' << density << ',' << result.stored_entries << ','
              << result.cycles << ',' << result.reads << ',' << result.writes << ','
              << result.active_channels << ',' << result.max_channel_transactions << ','
              << result.average_channel_transactions << ',' << result.channel_imbalance << ','
              << result.energy << ',' << (spec.sparse_scheduler ? "sparse" : "baseline") << ','
              << result.sparse_scheduled << ',' << result.reordered << ','
              << result.row_hit_admissions << ',' << result.starvation_promotions << ','
              << (result.sparse_scheduled == 0
                      ? 0.0
                      : static_cast<double>(result.queue_wait) / result.sparse_scheduled)
              << ',' << result.activates << ',' << result.precharges << std::endl;
}

TEST(SparseMatrixBaseline, csr_spmv_correctness)
{
    const BenchmarkSpec spec{"smoke", "csr_correctness", 256, 256, "uniform", 8,
                             "csr", "system_hbm.ini", 4, 570, true};
    const CsrMatrix matrix = makeMatrix(spec);
    std::vector<float> input(matrix.cols);
    for (uint32_t col = 0; col < matrix.cols; ++col)
    {
        input[col] = static_cast<float>(static_cast<int>(col % 13) - 6) / 7.0F;
    }

    const std::vector<float> expected = spmvDenseReference(matrix, input);
    const std::vector<float> actual = spmvCsr(matrix, input);
    ASSERT_EQ(actual.size(), expected.size());
    for (uint32_t row = 0; row < matrix.rows; ++row)
    {
        EXPECT_NEAR(actual[row], expected[row], 1.0e-5F);
    }

    const BenchmarkResult result = runMemoryBenchmark(matrix, spec);
    printResult(matrix, spec, result);
    EXPECT_GT(result.cycles, 0U);
    EXPECT_GT(result.reads, 0U);
    EXPECT_GT(result.writes, 0U);
    EXPECT_GT(result.sparse_scheduled, 0U);
    EXPECT_GT(result.reordered, 0U);
}

TEST(SparseAwareScheduler, preserves_transaction_counts)
{
    BenchmarkSpec baseline{"smoke", "scheduler_baseline", 128, 256, "hotset", 16,
                           "csr", "system_hbm.ini", 4, 570, false};
    BenchmarkSpec scheduled = baseline;
    scheduled.name = "scheduler_enabled";
    scheduled.sparse_scheduler = true;
    const CsrMatrix matrix = makeMatrix(baseline);

    const BenchmarkResult baseline_result = runMemoryBenchmark(matrix, baseline);
    const BenchmarkResult scheduled_result = runMemoryBenchmark(matrix, scheduled);
    EXPECT_EQ(scheduled_result.reads, baseline_result.reads);
    EXPECT_EQ(scheduled_result.writes, baseline_result.writes);
    EXPECT_GT(scheduled_result.sparse_scheduled, 0U);
    EXPECT_GT(scheduled_result.reordered, 0U);
}

TEST(SparseAwareScheduler, leaves_unlabelled_traffic_on_baseline_path)
{
    auto memory = std::make_shared<MultiChannelMemorySystem>(
        "ini/HBM2_samsung_2M_16B_x64.ini", "system_hbm.ini", ".", "unlabelled", 256 * 64);
    memory->setSparseSchedulingEnabled(true);
    BurstType data;
    for (uint64_t address = 0; address < 4096; address += 32)
        ASSERT_TRUE(memory->addTransaction(false, address, &data));
    while (memory->hasPendingTransactions())
        memory->update();

    for (auto* channel : memory->channels)
    {
        const auto& stats = channel->memoryController->getSparseSchedulerStats();
        EXPECT_EQ(stats.sparseTransactions, 0U);
        EXPECT_EQ(stats.reorderedTransactions, 0U);
    }
}

TEST(SparseMatrixBenchmark, configured_case)
{
    const BenchmarkSpec spec = specFromEnvironment();
    ASSERT_GT(spec.rows, 0U);
    ASSERT_GT(spec.cols, 0U);
    ASSERT_GT(spec.nnz_per_row, 0U);

    const CsrMatrix matrix = makeMatrix(spec);
    ASSERT_EQ(matrix.row_ptr.size(), matrix.rows + 1ULL);
    ASSERT_EQ(matrix.col_idx.size(), matrix.values.size());
    ASSERT_LE(matrix.values.size(), static_cast<uint64_t>(matrix.rows) * matrix.cols);

    const BenchmarkResult result = runMemoryBenchmark(matrix, spec);
    printResult(matrix, spec, result);
    EXPECT_GT(result.cycles, 0U);
    EXPECT_GT(result.reads, 0U);
    EXPECT_GT(result.writes, 0U);
}

}  // namespace

// Opt-in PIM execution. The host-traffic baseline above stays unchanged.
namespace
{
struct PimResult
{
    SparsePIM::Stats stats;
    MemoryController::Activity activity;
    std::vector<float> output;
    double dramPJ = 0, pimPJ = 0, runtimeNS = 0;
    std::string energyModel;
    unsigned macLatency = 1, physicalBlocks = 0;
};

MemoryController::Activity activitySnapshot(const MultiChannelMemorySystem& memory)
{
    MemoryController::Activity total;
    for (const auto* channel : memory.channels)
    {
        const auto& a = channel->memoryController->activity;
        total.reads += a.reads; total.writes += a.writes;
        total.activates += a.activates; total.precharges += a.precharges;
        total.refreshes += a.refreshes;
    }
    return total;
}

void drainSparseMemory(MultiChannelMemorySystem& memory)
{
    const uint64_t limit = envUnsigned("SPMV_MAX_CYCLES", 100000000);
    uint64_t cycles = 0;
    while (memory.hasPendingTransactions())
    {
        if (++cycles > limit) throw std::runtime_error("Sparse PIM watchdog exceeded SPMV_MAX_CYCLES");
        memory.update();
    }
}

PimResult runSparsePIM(const CsrMatrix& matrix, const BenchmarkSpec& spec,
                       SparsePIMPolicy policy, unsigned macLatency = 1)
{
    // Keep one rank per channel when varying channel count. The host baseline's
    // fixed 16 GiB capacity is retained only in its original path.
    auto& db = ConfigurationDB::getDB();
    db.initialize();
    db.updatefromFile("ini/HBM2_samsung_2M_16B_x64.ini");
    db.updatefromFile(spec.system_config);
    const uint64_t capacityMB = (uint64_t(getConfigParam(UINT, "NUM_ROWS")) *
        getConfigParam(UINT, "NUM_COLS") * getConfigParam(UINT, "NUM_BANKS") *
        getConfigParam(UINT, "JEDEC_DATA_BUS_BITS") / 8 >> 20) * getConfigParam(UINT, "NUM_CHANS");
    auto memory = std::make_shared<MultiChannelMemorySystem>(
        "ini/HBM2_samsung_2M_16B_x64.ini", spec.system_config, ".", spec.name + "_pim", capacityMB);
    const unsigned channels = memory->channels.size();
    const unsigned ranks = getConfigParam(UINT, "NUM_RANKS");
    const unsigned blocksPerRank = getConfigParam(UINT, "NUM_PIM_BLOCKS");
    const unsigned count = channels * ranks * blocksPerRank;
    SparsePIMJob job;
    job.columns = matrix.cols;
    job.address = SparsePIM::bankAddress;
    job.partitions.resize(count);
    std::vector<std::vector<uint32_t>> rowLists(count);
    // Static placement only: no per-operation schedules, skips, or issue times.
    for (uint32_t row = 0; row < matrix.rows; ++row) rowLists[row % count].push_back(row);
    std::vector<std::vector<BurstType>> images(count);
    std::vector<float> input(matrix.cols);
    for (uint32_t col = 0; col < matrix.cols; ++col)
        input[col] = static_cast<float>(static_cast<int>(col % 13) - 6) / 7.0F;
    const auto energy = SparsePIMEnergyModel::load(envString(
        "SPMV_ENERGY_MODEL", "data/sparse_matrices/pim_energy_example.txt"));

    for (unsigned id = 0; id < count; ++id)
    {
        auto& p = job.partitions[id];
        p.channel = id / (ranks * blocksPerRank);
        p.rank = (id / blocksPerRank) % ranks;
        p.block = id % blocksPerRank;
        p.rows = rowLists[id].size();
        for (auto row : rowLists[id]) p.entries += matrix.row_ptr[row + 1] - matrix.row_ptr[row];
        p.rowPtr = 0;
        p.columns = alignUp((p.rows + 1ULL) * 4, sizeof(BurstType));
        p.values = alignUp(p.columns + p.entries * 4ULL, sizeof(BurstType));
        p.input = alignUp(p.values + p.entries * 4ULL, sizeof(BurstType));
        p.output = alignUp(p.input + matrix.cols * 4ULL, sizeof(BurstType));
        if (!p.rows) continue;
        // Stable burst buffers live until every setup transaction has completed.
        images[id].resize((p.output + p.rows * sizeof(BurstType)) / sizeof(BurstType));
        auto putU32 = [&](uint64_t offset, uint32_t value) {
            images[id][offset / sizeof(BurstType)].u32Data_[(offset % sizeof(BurstType)) / 4] = value;
        };
        auto putFloat = [&](uint64_t offset, float value) {
            images[id][offset / sizeof(BurstType)].fp32Data_[(offset % sizeof(BurstType)) / 4] = value;
        };
        uint32_t cursor = 0, localRow = 0;
        for (auto row : rowLists[id])
        {
            putU32(p.rowPtr + 4ULL * localRow++, cursor);
            for (uint32_t entry = matrix.row_ptr[row]; entry < matrix.row_ptr[row + 1]; ++entry)
            {
                putU32(p.columns + 4ULL * cursor, matrix.col_idx[entry]);
                putFloat(p.values + 4ULL * cursor++, matrix.values[entry]);
            }
        }
        putU32(p.rowPtr + 4ULL * localRow, cursor);
        for (uint32_t col = 0; col < matrix.cols; ++col) putFloat(p.input + 4ULL * col, input[col]);
        for (size_t slot = 0; slot < images[id].size(); ++slot)
        {
            const uint64_t addr = job.address(p, slot * sizeof(BurstType));
            memory->addTransaction(true, addr, &images[id][slot]);
        }
    }
    drainSparseMemory(*memory);
    const auto before = activitySnapshot(*memory);
    memory->submitSparsePIM(job, policy, macLatency);
    // This is the entire timed execution loop. The test never schedules blocks.
    drainSparseMemory(*memory);
    PimResult result;
    result.stats = memory->sparsePIM()->stats();
    const auto after = activitySnapshot(*memory);
    result.activity.reads = after.reads - before.reads;
    result.activity.writes = after.writes - before.writes;
    result.activity.activates = after.activates - before.activates;
    result.activity.precharges = after.precharges - before.precharges;
    result.activity.refreshes = after.refreshes - before.refreshes;
    result.runtimeNS = result.stats.cycles * getConfigParam(FLOAT, "tCK");
    result.dramPJ = energy.dramPJ(result.activity, result.runtimeNS, channels * ranks);
    result.pimPJ = energy.pimPJ(result.stats, result.runtimeNS, count,
                               policy == SparsePIMPolicy::Independent);
    result.energyModel = energy.name;
    result.macLatency = macLatency; result.physicalBlocks = count;

    // Read actual simulated output after the timed region; never use host SpMV as output.
    std::vector<BurstType> readback(matrix.rows);
    for (unsigned id = 0; id < count; ++id)
        for (size_t row = 0; row < rowLists[id].size(); ++row)
        {
            const auto& p = job.partitions[id];
            memory->addTransaction(false, job.address(p, p.output + row * sizeof(BurstType)),
                                   &readback[rowLists[id][row]]);
        }
    drainSparseMemory(*memory);
    result.output.resize(matrix.rows);
    const auto expected = spmvCsr(matrix, input);
    for (uint32_t row = 0; row < matrix.rows; ++row)
    {
        result.output[row] = readback[row].fp32Data_[0];
        EXPECT_NEAR(result.output[row], expected[row], 1.0e-5F) << "row=" << row;
    }
    EXPECT_EQ(result.stats.macs, matrix.values.size());
    EXPECT_EQ(result.stats.completedRows, matrix.rows);
    return result;
}

void printPimResult(const CsrMatrix& matrix, const BenchmarkSpec& spec,
                    const PimResult& r, const std::string& mode)
{
    const double total = r.dramPJ + r.pimPJ;
    std::cout << std::setprecision(12) << "SPMV_PIM_RESULT," << spec.group << ',' << spec.name << ','
              << spec.pattern << ',' << spec.format << ",csr," << spec.system_config << ','
              << matrix.rows << ',' << matrix.cols << ',' << matrix.values.size() << ',' << mode << ','
              << spec.seed << ',' << r.macLatency << ',' << r.physicalBlocks << ',' << r.stats.cycles << ',' << r.runtimeNS << ',' << r.activity.reads << ',' << r.activity.writes << ','
              << r.stats.macs << ',' << r.stats.memoryWaitCycles << ',' << r.stats.barrierCycles << ','
              << r.stats.maxRowLead << ',' << r.dramPJ << ',' << r.pimPJ << ',' << total << ','
              << (r.runtimeNS ? total / r.runtimeNS : 0) << ',' << r.energyModel << std::endl;
}

TEST(SparsePIMBenchmark, configured_case)
{
    const auto spec = specFromEnvironment();
    ASSERT_GT(spec.rows, 0U); ASSERT_GT(spec.cols, 0U); ASSERT_GT(spec.nnz_per_row, 0U);
    const auto matrix = makeMatrix(spec);
    const auto mode = envString("SPMV_PIM_CONTROL", "lockstep");
    ASSERT_TRUE(mode == "lockstep" || mode == "independent");
    const auto result = runSparsePIM(matrix, spec,
        mode == "independent" ? SparsePIMPolicy::Independent : SparsePIMPolicy::Lockstep,
        envUnsigned("SPMV_PIM_MAC_CYCLES", 1));
    printPimResult(matrix, spec, result, mode);
}

TEST(SparsePIMControl, uneven_rows_execute_ahead_and_match_lockstep)
{
    BenchmarkSpec spec{"test", "uneven", 32, 64, "uniform", 1,
                       "csr", "system_hbm_1ch.ini", 4, 570};
    // Two waves: long rows rotate across blocks, exposing row synchronization costs.
    CsrMatrix matrix{spec.rows, spec.cols, {0}, {}, {}};
    for (uint32_t row = 0; row < matrix.rows; ++row)
    {
        const unsigned length = row % 8 == (row / 8) % 8 ? 64 : 1;
        for (unsigned col = 0; col < length; ++col)
        {
            matrix.col_idx.push_back(col);
            matrix.values.push_back(0.5F);
        }
        matrix.row_ptr.push_back(matrix.values.size());
    }
    const auto baseline = runSparsePIM(matrix, spec, SparsePIMPolicy::Lockstep, 3);
    const auto independent = runSparsePIM(matrix, spec, SparsePIMPolicy::Independent, 3);
    EXPECT_EQ(baseline.output, independent.output);
    EXPECT_EQ(baseline.activity.reads, independent.activity.reads);
    EXPECT_EQ(baseline.activity.writes, independent.activity.writes);
    EXPECT_GT(independent.stats.maxRowLead, 1U);
    EXPECT_LT(independent.stats.cycles, baseline.stats.cycles);
    EXPECT_EQ(independent.stats.barrierCycles, 0U);
    printPimResult(matrix, spec, baseline, "lockstep");
    printPimResult(matrix, spec, independent, "independent");
}

TEST(SparsePIMControl, empty_rows_tail_and_signed_values)
{
    BenchmarkSpec spec{"test", "empty_tail", 19, 11, "uniform", 1,
                       "csr", "system_hbm_1ch.ini", 4, 570};
    CsrMatrix matrix{19, 11, {0}, {}, {}};
    for (unsigned row = 0; row < matrix.rows; ++row)
    {
        if (row % 3 == 0)
        {
            matrix.col_idx.push_back(row % matrix.cols);
            matrix.values.push_back(row % 2 ? -2.0F : 3.0F);
        }
        matrix.row_ptr.push_back(matrix.values.size());
    }
    const auto a = runSparsePIM(matrix, spec, SparsePIMPolicy::Lockstep);
    const auto b = runSparsePIM(matrix, spec, SparsePIMPolicy::Independent);
    EXPECT_EQ(a.output, b.output);
    matrix.col_idx.clear(); matrix.values.clear();
    std::fill(matrix.row_ptr.begin(), matrix.row_ptr.end(), 0);
    const auto empty = runSparsePIM(matrix, spec, SparsePIMPolicy::Independent);
    EXPECT_EQ(empty.output, std::vector<float>(matrix.rows, 0));
}
} // namespace

namespace
{
TEST(SparsePIMControl, device_completion_and_shared_read_addresses)
{
    MultiChannelMemorySystem memory("ini/HBM2_samsung_2M_16B_x64.ini",
        "system_hbm_1ch.ini", ".", "completion_test", 256);
    BurstType stored, first, second;
    stored.u32Data_[0] = 0x12345678;
    unsigned completions = 0;
    auto* write = new Transaction(DATA_WRITE, 0, &stored);
    write->onComplete = [&]() { ++completions; };
    ASSERT_TRUE(memory.addTransaction(write));
    drainSparseMemory(memory);
    ASSERT_EQ(completions, 1U);
    for (auto* buffer : {&first, &second})
    {
        auto* read = new Transaction(DATA_READ, 0, buffer);
        read->onComplete = [&, buffer]() {
            EXPECT_EQ(buffer->u32Data_[0], 0x12345678U);
            ++completions;
        };
        ASSERT_TRUE(memory.addTransaction(read));
    }
    drainSparseMemory(memory);
    EXPECT_EQ(completions, 3U);
    SparsePIMJob job;
    job.columns = 1;
    job.partitions.resize(2); // Both claim the same hardware block.
    EXPECT_THROW(memory.submitSparsePIM(job, SparsePIMPolicy::Independent), std::invalid_argument);
    job.partitions.resize(1);
    job.partitions[0].rows = 1;
    EXPECT_THROW(memory.submitSparsePIM(job, SparsePIMPolicy::Independent, 0), std::invalid_argument);
    // No device progress is needed to detect a second submission while busy.
    memory.submitSparsePIM(job, SparsePIMPolicy::Independent);
    EXPECT_TRUE(memory.hasPendingTransactions());
    EXPECT_THROW(memory.submitSparsePIM(job, SparsePIMPolicy::Independent), std::logic_error);
}

TEST(SparsePIMControl, energy_units_and_independent_control_cost)
{
    SparsePIMEnergyModel model;
    model.readPJ = 2; model.macPJ = 3; model.instructionPJ = 0.5;
    model.rankMW = 4; model.blockMW = 5; model.independentMW = 1;
    MemoryController::Activity activity;
    activity.reads = 7;
    SparsePIM::Stats stats;
    stats.macs = 2; stats.instructions = 4;
    EXPECT_DOUBLE_EQ(model.dramPJ(activity, 10, 2), 94); // 7*2 + 10ns*2*4mW.
    EXPECT_DOUBLE_EQ(model.pimPJ(stats, 10, 2, false), 108);
    EXPECT_DOUBLE_EQ(model.pimPJ(stats, 10, 2, true), 128);
    EXPECT_THROW(SparsePIMEnergyModel::load("/nonexistent/pim_energy_model"), std::invalid_argument);
}
} // namespace

#include "PageRankGraph.h"
#include "SparseSIMD.h"
namespace
{
struct CombinedResult
{
    SparseSIMD::Stats stats;
    uint64_t cycles = 0, setup = 0, readback = 0, reordered = 0;
    MemoryController::Activity activity;
    double dramPJ = 0, pimPJ = 0;
    std::string model;
};

std::unique_ptr<MultiChannelMemorySystem> makeCombinedMemory(const BenchmarkSpec& spec)
{
    const std::string device = "ini/HBM2_samsung_2M_16B_x64.ini";
    auto& db = ConfigurationDB::getDB();
    db.initialize();
    db.updatefromFile(device);
    db.updatefromFile(spec.system_config);
    const uint64_t rankMB = uint64_t(getConfigParam(UINT, "NUM_ROWS")) * getConfigParam(UINT, "NUM_COLS") *
        getConfigParam(UINT, "NUM_BANKS") * getConfigParam(UINT, "JEDEC_DATA_BUS_BITS") / 8 / (1ULL << 20);
    return std::make_unique<MultiChannelMemorySystem>(
        device, spec.system_config, ".", spec.name + "_combined",
        rankMB * getConfigParam(UINT, "NUM_CHANS"));
}

enum class CombinedWriteRange { Full, Matrix, Vector };

void queueCombinedWrites(MultiChannelMemorySystem& memory, SparseSIMDImage& image, CombinedWriteRange range)
{
    for (size_t id = 0; id < image.partitions.size(); ++id)
    {
        const auto& part = image.partitions[id];
        if (!part.groups) continue;
        const auto first = range == CombinedWriteRange::Vector ? part.storage.input / 32 : 0;
        auto end = image.bursts[id].size();
        if (range == CombinedWriteRange::Matrix) end = part.storage.input / 32;
        if (range == CombinedWriteRange::Vector) end = part.storage.output / 32;
        for (size_t burst = first; burst < end; ++burst)
            if (!memory.addTransaction(true, SparsePIM::bankAddress(part.storage, burst * 32),
                                       &image.bursts[id][burst]))
                throw std::runtime_error("Sparse SIMD setup write rejected");
    }
}

struct CombinedOutput
{
    SparseSIMD::Stats stats;
    uint64_t readback = 0;
    std::vector<fp16> values;
};

CombinedOutput executeCombined(MultiChannelMemorySystem& memory, const SparseSIMDImage& image,
                               const SparseSIMD::Options& options, bool scheduling)
{
    memory.setSparseSchedulingEnabled(scheduling);
    memory.submitSparseSIMD(image, options);
    drainSparseMemory(memory);
    const auto readBegin = memory.currentClockCycle;
    std::vector<std::vector<BurstType>> outputs(image.partitions.size());
    size_t rowCount = 0;
    for (size_t id = 0; id < image.partitions.size(); ++id)
    {
        const auto& p = image.partitions[id];
        rowCount += p.rowIds.size();
        outputs[id].resize(p.groups);
        for (unsigned group = 0; group < p.groups; ++group)
            if (!memory.addTransaction(false, SparsePIM::bankAddress(p.storage, p.storage.output + group * 32ULL),
                                       &outputs[id][group]))
                throw std::runtime_error("Sparse SIMD readback rejected");
    }
    drainSparseMemory(memory);
    CombinedOutput result{memory.sparseSIMD()->stats(), memory.currentClockCycle - readBegin,
                          std::vector<fp16>(rowCount)};
    std::vector<bool> written(rowCount);
    for (size_t id = 0; id < image.partitions.size(); ++id)
        for (size_t local = 0; local < image.partitions[id].rowIds.size(); ++local)
        {
            const auto row = image.partitions[id].rowIds[local];
            if (row >= rowCount || written[row])
                throw std::runtime_error("Invalid or duplicate SIMD output row");
            written[row] = true;
            result.values[row] = outputs[id][local / 16].fp16Data_[local % 16];
        }
    return result;
}

CombinedResult runCombined(const SparseMatrixCSR& matrix, const BenchmarkSpec& spec,
                           SparseMappingPolicy mapping, const SparseSIMD::Options& options,
                           bool scheduling, bool groupRows = false)
{
    auto memory = makeCombinedMemory(spec);
    std::vector<fp16> x(matrix.numCols);
    for (uint32_t col = 0; col < matrix.numCols; ++col)
        x[col] = convertF2H(static_cast<float>(static_cast<int>(col % 13) - 6) / 7.0f);
    auto image = compileSparseSIMD(matrix, x, mapping, groupRows);
    queueCombinedWrites(*memory, image, CombinedWriteRange::Full);
    drainSparseMemory(*memory);
    CombinedResult result;
    result.setup = memory->currentClockCycle;
    const auto before = activitySnapshot(*memory);
    const auto begin = memory->currentClockCycle;
    const auto device = executeCombined(*memory, image, options, scheduling);
    result.stats = device.stats;
    result.readback = device.readback;
    result.cycles = memory->currentClockCycle - begin;
    const auto after = activitySnapshot(*memory);
    result.activity.reads=after.reads-before.reads; result.activity.writes=after.writes-before.writes;
    result.activity.activates=after.activates-before.activates;
    result.activity.precharges=after.precharges-before.precharges; result.activity.refreshes=after.refreshes-before.refreshes;
    const auto expected = sparseSIMDReference(matrix, x, options.fp32Accumulation);
    for (uint32_t row = 0; row < matrix.numRows; ++row)
    {
        EXPECT_TRUE(std::isfinite(convertH2F(expected[row]))) << "FP16 overflow at row " << row;
        EXPECT_FLOAT_EQ(convertH2F(device.values[row]), convertH2F(expected[row])) << "row=" << row;
    }
    EXPECT_EQ(result.stats.usefulMacs,matrix.nnz());
    EXPECT_EQ(result.stats.completedRows,matrix.numRows);
    for (const auto* channel:memory->channels)
        result.reordered+=channel->memoryController->getSparseSchedulerStats().reorderedTransactions;
    const auto model=SparsePIMEnergyModel::load(envString("SPMV_COMBINED_ENERGY_MODEL",
        "data/sparse_matrices/combined_energy_example.txt"));
    const double ns=result.cycles*getConfigParam(FLOAT,"tCK");
    result.dramPJ=model.dramPJ(result.activity,ns,memory->channels.size()*getConfigParam(UINT,"NUM_RANKS"));
    SparsePIM::Stats events; events.macs=result.stats.laneMacs; events.instructions=result.stats.instructions;
    // The lane-predication branch charges a check at one tenth of a lane MAC.
    const double predicationPJ = result.stats.predicationChecks * (0.1 * model.macPJ);
    result.pimPJ=model.pimPJ(events,ns,image.partitions.size(),options.control==SparsePIMPolicy::Independent)+
        result.stats.gatherOps*16*model.gatherPJ+(scheduling?ns*memory->channels.size()*model.schedulerMW:0)+
        predicationPJ;
    result.model=model.name;
    return result;
}

void printCombined(const SparseMatrixCSR& matrix,const BenchmarkSpec& spec,
                    SparseMappingPolicy mapping,const SparseSIMD::Options& options,
                    bool scheduling,const CombinedResult& r, bool groupRows = false)
{
    const double ns=r.cycles*getConfigParam(FLOAT,"tCK");
    std::cout<<std::setprecision(12)<<"SPMV_COMBINED_RESULT,"<<spec.group<<','<<spec.name<<','<<spec.pattern<<','
        <<spec.format<<",tiled,FP16,"<<spec.system_config<<','<<matrix.numRows<<','<<matrix.numCols<<','<<matrix.nnz()<<','
        <<spec.seed<<','<<(groupRows?"simd-aware":sparseMappingPolicyName(mapping))<<','
        <<(options.control==SparsePIMPolicy::Independent?"independent":"lockstep")<<','
        <<(options.gather?(options.demandGather?"adaptive":"on"):"off")<<','<<(scheduling?"sparse":"baseline")<<','<<options.macCycles<<','
        <<r.setup<<','<<r.stats.cycles<<','<<r.readback<<','<<r.cycles<<','<<ns<<','<<r.activity.reads<<','
        <<r.activity.writes<<','<<r.activity.activates<<','<<r.activity.precharges<<','<<r.stats.vectorMacs<<','
        <<r.stats.laneMacs<<','<<r.stats.usefulMacs<<','<<r.stats.memoryWait<<','<<r.stats.barrierWait<<','
        <<r.stats.queueWait<<','<<r.stats.maxGroupLead<<','<<r.stats.tileLoads<<','<<r.stats.tileHits<<','
        <<r.stats.inputReads<<','<<r.reordered<<','<<r.dramPJ<<','<<r.pimPJ<<','<<r.dramPJ+r.pimPJ<<','
        <<(ns?(r.dramPJ+r.pimPJ)/ns:0)<<','<<r.model<<','
        <<(options.lanePredication?"on":"off")<<','<<r.stats.predicationChecks<<std::endl;
}

TEST(CombinedSparseBenchmark, configured_case)
{
    const auto spec=specFromEnvironment();
    const auto path = envString("SPMV_MATRIX_MARKET", "");
    const auto matrix = [&] {
        if (!path.empty()) return SparseMatrixCSR::loadMatrixMarket(path);
        if (!spec.rows || !spec.cols) throw std::invalid_argument("Matrix dimensions must be positive");
        const auto original = makeMatrix(spec);
        std::vector<SparseCOOEntry> entries;
        for (uint32_t row = 0; row < original.rows; ++row)
            for (uint32_t k = original.row_ptr[row]; k < original.row_ptr[row + 1]; ++k)
                entries.push_back({row, original.col_idx[k], original.values[k]});
        return SparseMatrixCSR::fromCOO(original.rows, original.cols, entries);
    }();
    const bool sweep=envUnsigned("SPMV_SWEEP",0)!=0;
    const auto predication = envString("SPMV_LANE_PREDICATION", "off");
    ASSERT_TRUE(predication == "off" || predication == "on");
    ASSERT_TRUE(envString("SPMV_CONTROL","independent")=="independent" || envString("SPMV_CONTROL","independent")=="lockstep");
    ASSERT_TRUE(envString("SPMV_GATHER","adaptive")=="on" || envString("SPMV_GATHER","adaptive")=="off" ||
                envString("SPMV_GATHER","adaptive")=="adaptive");
    ASSERT_TRUE(envString("SPMV_SCHEDULER","baseline")=="baseline" || envString("SPMV_SCHEDULER","baseline")=="sparse");
    const auto mappingNames=sweep?std::vector<std::string>{"contiguous","round-robin","bank-aware","simd-aware"}:
        std::vector<std::string>{envString("SPMV_MAPPING","contiguous")};
    for (const auto& name:mappingNames)
        for (bool independent : sweep?std::vector<bool>{false,true}:std::vector<bool>{envString("SPMV_CONTROL","independent")=="independent"})
            for (const auto& gather : sweep?(envString("SPMV_GATHER_MODES", "all")=="adaptive"?
                    std::vector<std::string>{"adaptive"}:std::vector<std::string>{"off","on","adaptive"}):
                    std::vector<std::string>{envString("SPMV_GATHER","adaptive")})
                for (bool scheduling : sweep?std::vector<bool>{false,true}:std::vector<bool>{envString("SPMV_SCHEDULER","baseline")=="sparse"}) {
                    const bool grouped=name=="simd-aware";
                    const auto mapping=grouped?SparseMappingPolicy::BANK_AWARE:parseSparseMappingPolicy(name);
                    SparseSIMD::Options options;
                    options.control=independent?SparsePIMPolicy::Independent:SparsePIMPolicy::Lockstep;
                    options.gather=gather!="off"; options.demandGather=gather=="adaptive"; options.macCycles=envUnsigned("SPMV_PIM_MAC_CYCLES",1);
                    options.lanePredication = predication == "on";
                    const auto result=runCombined(matrix,spec,mapping,options,scheduling,grouped);
                    printCombined(matrix,spec,mapping,options,scheduling,result,grouped);
                }

}

TEST(CombinedPageRankBenchmark, configured_graph)
{
    const auto path = envString("PAGERANK_GRAPH", "");
    if (path.empty()) GTEST_SKIP() << "Set PAGERANK_GRAPH to a SNAP edge list";
    const auto graph = PageRankGraph::loadGraph(path);
    const auto spec = specFromEnvironment();
    const auto iterations = envUnsigned("PAGERANK_ITERATIONS", 3);
    ASSERT_GT(iterations, 0U);
    const auto mappingName = envString("SPMV_MAPPING", "round-robin");
    const bool grouped = mappingName == "simd-aware";
    const auto mapping = grouped ? SparseMappingPolicy::BANK_AWARE : parseSparseMappingPolicy(mappingName);
    const auto control = envString("SPMV_CONTROL", "lockstep");
    const auto gather = envString("SPMV_GATHER", "off");
    const auto scheduler = envString("SPMV_SCHEDULER", "baseline");
    const auto predication = envString("SPMV_LANE_PREDICATION", "off");
    ASSERT_TRUE(control == "lockstep" || control == "independent");
    ASSERT_TRUE(gather == "off" || gather == "adaptive" || gather == "on");
    ASSERT_TRUE(scheduler == "baseline" || scheduler == "sparse");
    ASSERT_TRUE(predication == "off" || predication == "on");
    SparseSIMD::Options options;
    options.control = control == "lockstep" ? SparsePIMPolicy::Lockstep : SparsePIMPolicy::Independent;
    options.gather = gather != "off";
    options.demandGather = gather == "adaptive";
    options.macCycles = envUnsigned("SPMV_PIM_MAC_CYCLES", 1);
    options.lanePredication = predication == "on";
    // High-indegree vertices lose small contributions with an FP16 accumulator.
    options.fp32Accumulation = true;

    // A(row, source) = 1 / outdegree(source). The simulator multiplies by N * rank,
    // so uniform initialization is exactly 1 even for graphs with millions of vertices.
    std::vector<SparseCOOEntry> entries;
    entries.reserve(graph.sources.size());
    for (uint32_t row = 0; row < graph.nodes; ++row)
        for (uint32_t k = graph.rowPtr[row]; k < graph.rowPtr[row + 1]; ++k)
        {
            const auto source = graph.sources[k];
            entries.push_back({row, source, 1.0f / graph.degree[source]});
        }
    const auto matrix = SparseMatrixCSR::fromCOO(graph.nodes, graph.nodes, entries);
    std::vector<fp16> scores(graph.nodes, convertF2H(1.0f));
    std::vector<double> reference(graph.nodes, 1.0 / graph.nodes);
    auto memory = makeCombinedMemory(spec);
    auto image = compileSparseSIMD(matrix, scores, mapping, grouped);
    queueCombinedWrites(*memory, image, CombinedWriteRange::Matrix);
    drainSparseMemory(*memory);
    const auto setup = memory->currentClockCycle;
    std::cout << "PAGERANK_SETUP,cycles=" << setup << std::endl;

    const double damping = 0.85;
    const double clockNS = getConfigParam(FLOAT, "tCK");
    for (unsigned iteration = 1; iteration <= iterations; ++iteration)
    {
        const auto begin = memory->currentClockCycle;
        for (size_t id = 0; id < image.partitions.size(); ++id)
        {
            const auto& p = image.partitions[id];
            if (!p.groups) continue;
            for (uint32_t col = 0; col < graph.nodes; ++col)
                image.bursts[id][p.storage.input / 32 + col / 16].fp16Data_[col % 16] = scores[col];
        }
        queueCombinedWrites(*memory, image, CombinedWriteRange::Vector);
        drainSparseMemory(*memory);
        const auto staging = memory->currentClockCycle - begin;
        const auto result = executeCombined(*memory, image, options, scheduler == "sparse");
        const auto cycles = memory->currentClockCycle - begin;
        ASSERT_EQ(result.stats.usefulMacs, matrix.nnz());
        ASSERT_EQ(result.stats.completedRows, graph.nodes);
        const auto expected = sparseSIMDReference(matrix, scores, options.fp32Accumulation);
        reference = PageRankGraph::referenceStep(graph, reference, damping);
        double dangling = 0;
        for (uint32_t row = 0; row < graph.nodes; ++row)
            if (!graph.degree[row]) dangling += convertH2F(scores[row]);
        const double base = 1.0 - damping + damping * dangling / graph.nodes;
        double error = 0, mass = 0;
        for (uint32_t row = 0; row < graph.nodes; ++row)
        {
            const float value = convertH2F(result.values[row]);
            ASSERT_EQ(value, convertH2F(expected[row])) << "row=" << row;
            scores[row] = convertF2H(base + damping * value);
            const double score = double(convertH2F(scores[row])) / graph.nodes;
            ASSERT_TRUE(std::isfinite(score) && score >= 0) << "row=" << row;
            error += std::abs(score - reference[row]);
            mass += score;
        }
        ASSERT_LE(error, 0.02) << "PageRank L1 error against FP64 reference";
        std::cout << std::setprecision(12)
                  << "PAGERANK_COMBINED_RESULT," << spec.name << ',' << iteration << ','
                  << graph.nodes << ',' << graph.sources.size() << ',' << matrix.nnz() << ','
                  << mappingName << ',' << control << ',' << gather << ',' << scheduler << ','
                  << setup << ',' << staging << ',' << cycles - staging - result.readback << ','
                  << result.readback << ',' << cycles << ',' << cycles * clockNS << ','
                  << error << ',' << mass << ',' << predication << ','
                  << result.stats.vectorMacs << ',' << result.stats.laneMacs << ','
                  << result.stats.predicationChecks << ",FP32" << std::endl;
    }
}

TEST(CombinedSparseControl, all_policies_handle_tiles_empty_rows_and_tails)
{
    std::vector<uint32_t> lengths(139);
    for (unsigned row=0;row<lengths.size();++row) lengths[row]=row%17==0?139:row%7;
    const auto matrix=SparseMatrixCSR::makeSynthetic(lengths,259,15);
    BenchmarkSpec spec{"test","simd_edges",139,259,"uniform",1,"csr","system_hbm_1ch.ini",4,570};
    uint64_t directReads[4][2][2] = {};
    uint64_t tileReads[4][2][2] = {};
    for (int candidate=0;candidate<4;++candidate)
        for (bool independent:{false,true}) for (int gather=0;gather<3;++gather) for (bool scheduler:{false,true}) {
            SparseSIMD::Options options; options.gather=gather!=0; options.demandGather=gather==2; options.macCycles=3;
            options.control=independent?SparsePIMPolicy::Independent:SparsePIMPolicy::Lockstep;
            const auto mapping=candidate==0?SparseMappingPolicy::CONTIGUOUS:candidate==1?SparseMappingPolicy::ROUND_ROBIN:SparseMappingPolicy::BANK_AWARE;
            const auto result=runCombined(matrix,spec,mapping,options,scheduler,candidate==3);
            EXPECT_EQ(result.stats.laneMacs,16*result.stats.vectorMacs);
            if(gather==0) directReads[candidate][independent][scheduler]=result.stats.inputReads;
            if(gather==1) tileReads[candidate][independent][scheduler]=result.stats.inputReads;
            if(gather==2) {
                EXPECT_LE(result.stats.inputReads,directReads[candidate][independent][scheduler]);
                EXPECT_LE(result.stats.inputReads,tileReads[candidate][independent][scheduler]);
            }
            if(independent) { EXPECT_EQ(result.stats.barrierWait,0U); }
        }
}
TEST(CombinedSparseControl, empty_matrix_has_defined_results)
{
    const auto matrix=SparseMatrixCSR::makeSynthetic({0,0,0,0,0},3,1);
    BenchmarkSpec spec{"test","simd_zero",5,3,"uniform",1,"csr","system_hbm_1ch.ini",4,570};
    SparseSIMD::Options options;
    const auto result=runCombined(matrix,spec,SparseMappingPolicy::BANK_AWARE,options,true);
    EXPECT_EQ(result.stats.vectorMacs,0U);
    EXPECT_EQ(result.stats.completedRows,5U);
}

TEST(CombinedSparseControl, lane_predication_preserves_results_and_timing)
{
    const auto matrix = SparseMatrixCSR::fromCOO(17, 129, {{0, 6, 1}, {0, 128, 2},
                                                          {1, 0, 3}, {16, 128, 4}});
    const BenchmarkSpec spec{"test", "lane_predication", 17, 129, "uniform", 1, "csr",
                             "system_hbm_1ch.ini", 4, 570};
    for (bool fp32 : {false, true})
    {
        SparseSIMD::Options options;
        options.control = SparsePIMPolicy::Lockstep;
        options.gather = false;
        options.fp32Accumulation = fp32;
        const auto baseline = runCombined(matrix, spec, SparseMappingPolicy::ROUND_ROBIN, options, false);
        options.lanePredication = true;
        const auto predicated = runCombined(matrix, spec, SparseMappingPolicy::ROUND_ROBIN, options, false);
        EXPECT_EQ(baseline.stats.laneMacs, baseline.stats.vectorMacs * 16);
        EXPECT_EQ(predicated.stats.laneMacs, 3U);
        EXPECT_EQ(predicated.stats.predicationChecks, baseline.stats.laneMacs);
        EXPECT_EQ(predicated.stats.vectorMacs, baseline.stats.vectorMacs);
        EXPECT_EQ(predicated.activity.reads, baseline.activity.reads);
        EXPECT_EQ(predicated.activity.writes, baseline.activity.writes);
        EXPECT_EQ(predicated.cycles, baseline.cycles);
    }
}
} // namespace

namespace
{
TEST(CombinedSparseControl, scheduler_keeps_control_and_barrier_epochs_ordered)
{
    MultiChannelMemorySystem memory("ini/HBM2_samsung_2M_16B_x64.ini",
        "system_hbm_1ch.ini",".","scheduler_fences",256);
    SparsePIMPartition owner;
    const auto hitAddress=SparsePIM::bankAddress(owner,0);
    const auto missAddress=SparsePIM::bankAddress(owner,2048);
    BurstType data;
    auto warm=[&]() {
        EXPECT_TRUE(memory.addTransaction(false,hitAddress,&data));
        drainSparseMemory(memory);
    };
    auto check=[&](bool control) {
        warm(); memory.setSparseSchedulingEnabled(true);
        auto* first=new Transaction(DATA_READ,missAddress,control?"CONTROL":"BAR",&data,
            control?RequestClass::PIM_CONTROL:RequestClass::MATRIX_INDEX);
        first->setSparseMetadata(control?NON_SPARSE:SPARSE_INDEX,1);
        auto* later=new Transaction(DATA_READ,hitAddress,"LATER",&data,RequestClass::DENSE_VECTOR);
        later->setSparseMetadata(SPARSE_VECTOR,2);
        EXPECT_TRUE(memory.addTransaction(first)); EXPECT_TRUE(memory.addTransaction(later));
        auto& queued=memory.channels[0]->memoryController->transactionQueue;
        ASSERT_EQ(queued.size(),2U);
        // The later request is a ready row hit, but cannot jump the fence.
        memory.update();
        ASSERT_EQ(queued.size(),1U);
        EXPECT_EQ(queued.front()->address,hitAddress);
        drainSparseMemory(memory);
    };
    check(true); check(false);
}
} // namespace

namespace
{
TEST(CombinedSparseControl, independent_simd_blocks_advance_multiple_groups_ahead)
{
    std::vector<uint32_t> lengths(512,1);
    for(unsigned row=0;row<lengths.size();row+=8) lengths[row]=128;
    auto matrix=SparseMatrixCSR::makeSynthetic(lengths,259,17);
    BenchmarkSpec spec{"test","simd_ahead",512,259,"uniform",1,"csr","system_hbm_1ch.ini",4,570};
    SparseSIMD::Options options; options.demandGather=true;
    const auto independent=runCombined(matrix,spec,SparseMappingPolicy::ROUND_ROBIN,options,false);
    options.control=SparsePIMPolicy::Lockstep;
    const auto lockstep=runCombined(matrix,spec,SparseMappingPolicy::ROUND_ROBIN,options,false);
    EXPECT_GT(independent.stats.maxGroupLead,1U);
    EXPECT_LE(lockstep.stats.maxGroupLead,1U);
    EXPECT_EQ(independent.stats.vectorMacs,lockstep.stats.vectorMacs);
    EXPECT_EQ(independent.stats.laneMacs,lockstep.stats.laneMacs);
}
}
