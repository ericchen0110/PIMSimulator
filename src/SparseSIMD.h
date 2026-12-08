#ifndef PIMSIM_SPARSE_SIMD_H
#define PIMSIM_SPARSE_SIMD_H

#include <functional>
#include <vector>
#include "PIMBlock.h"
#include "SparseMapper.h"
#include "SparsePIM.h"
#include "Transaction.h"

namespace DRAMSim
{
class MultiChannelMemorySystem;
struct SparseSIMDPartition
{
    SparsePIMPartition storage;
    uint32_t groups = 0;
    uint64_t headers = 0;
    std::vector<uint32_t> rowIds;
};
struct SparseSIMDImage
{
    uint32_t columns = 0;
    std::vector<SparseSIMDPartition> partitions;
    std::vector<std::vector<BurstType>> bursts;
};
// Static layout compilation only. The device reads these descriptors at runtime.
SparseSIMDImage compileSparseSIMD(const SparseMatrixCSR&, const std::vector<fp16>&,
                                  SparseMappingPolicy, bool groupRows = false);
std::vector<fp16> sparseSIMDReference(const SparseMatrixCSR&, const std::vector<fp16>&,
                                     bool fp32Accumulation = false);

class SparseSIMD
{
  public:
    struct Options
    {
        SparsePIMPolicy control = SparsePIMPolicy::Independent;
        bool gather = true;
        bool demandGather = false; // Fetch only missing words of the 128-entry window.
        unsigned macCycles = 1;
        bool lanePredication = false;
        bool fp32Accumulation = false;
    };
    struct Stats
    {
        uint64_t cycles = 0, vectorMacs = 0, laneMacs = 0, usefulMacs = 0;
        uint64_t predicationChecks = 0;
        uint64_t memoryWait = 0, barrierWait = 0, queueWait = 0;
        uint64_t instructions = 0, gatherOps = 0, tileLoads = 0, tileHits = 0;
        uint64_t inputReads = 0, completedRows = 0, maxGroupLead = 0;
    };
    SparseSIMD(MultiChannelMemorySystem&, const SparseSIMDImage&, const Options&);
    void update();
    bool busy() const;
    const Stats& stats() const { return stats_; }

  private:
    enum class PC { Group, Tile, Cache, Index, Value, Direct, Mac, PairBarrier,
                    TileBarrier, GroupBarrier, Store, Next, Done };
    struct Block
    {
        PC pc = PC::Group;
        PIMBlock alu{FP16};
        BurstType buffer, accumulator, values, operands;
        std::array<float, 16> wideAccumulator{};
        uint32_t group = 0, tile = 0, tiles = 0, pair = 0, pairs = 0, tileBase = 0;
        uint64_t records = 0, stream = 0, serial = 0, ready = 0;
        int64_t cachedTile = -1;
        unsigned cacheWord = 0, directWord = 0;
        uint8_t validWords = 0, neededWords = 0;
        std::vector<uint64_t> directOffsets;
        bool waiting = false;
    };
    MultiChannelMemorySystem& memory;
    std::vector<SparseSIMDPartition> partitions;
    Options options;
    Stats stats_;
    uint64_t cycle = 0;
    std::vector<Block> blocks;
    std::vector<std::vector<size_t>> groups;
    bool request(size_t, uint64_t, bool, SparseRequestType,
                 const std::function<void(Block&)>&);
    void advance(size_t);
    void release();
    void readyMac(Block&);
};
}
#endif
