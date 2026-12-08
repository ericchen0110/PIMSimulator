#include "SparseSIMD.h"
#include "MultiChannelMemorySystem.h"
#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>

using namespace DRAMSim;
namespace
{
uint64_t offsetOf(const BurstType& b) { return b.u32Data_[2] | (uint64_t(b.u32Data_[3]) << 32); }
void putOffset(BurstType& b, uint64_t n) { b.u32Data_[2] = n; b.u32Data_[3] = n >> 32; }
struct TileData { uint32_t tile; std::vector<BurstType> stream; };
}

SparseSIMDImage DRAMSim::compileSparseSIMD(const SparseMatrixCSR& matrix,
                                          const std::vector<fp16>& input,
                                          SparseMappingPolicy policy, bool groupRows)
{
    matrix.validate();
    if (input.size() != matrix.numCols || !matrix.numCols)
        throw std::invalid_argument("SIMD input length must equal the matrix width");
    const unsigned channels = getConfigParam(UINT, "NUM_CHANS");
    const unsigned ranks = getConfigParam(UINT, "NUM_RANKS");
    const unsigned perRank = getConfigParam(UINT, "NUM_PIM_BLOCKS");
    // Reuse the bank branch's atomic-row greedy assignment. Its cost describes
    // row work approximately; execution measurements, not this score, choose policy.
    SparseBankMapper mapper(channels, ranks, perRank);
    auto plan = mapper.map(matrix, policy);
    const unsigned count = plan.workers.size();
    for (uint32_t row = 0; row < matrix.numRows; ++row)
        if (matrix.rowNnz(row) == 0) plan.workers[row % count].rowIds.push_back(row);
    if (groupRows)
    {
        // SIMD-aware extension: balance complete 16-row lane groups rather than
        // individual rows. Cost counts the per-tile maximum lane length and refill.
        std::vector<uint32_t> rows(matrix.numRows);
        for (uint32_t row=0;row<matrix.numRows;++row) rows[row]=row;
        std::stable_sort(rows.begin(),rows.end(),[&](uint32_t a,uint32_t b) {
            if(matrix.rowNnz(a)!=matrix.rowNnz(b)) return matrix.rowNnz(a)>matrix.rowNnz(b);
            return a<b;
        });
        std::vector<uint64_t> load(count,0);
        for(auto& worker:plan.workers) worker.rowIds.clear();
        for(size_t first=0;first<rows.size();first+=16)
        {
            std::map<uint32_t,std::vector<unsigned>> tileCounts;
            for(unsigned lane=0;lane<16 && first+lane<rows.size();++lane)
            {
                const auto row=rows[first+lane];
                for(uint32_t k=matrix.rowPtr[row];k<matrix.rowPtr[row+1];++k) {
                    auto& counts=tileCounts[matrix.columnIndices[k]/128];
                    if(counts.empty()) counts.resize(16,0);
                    ++counts[lane];
                }
            }
            uint64_t cost=2;
            for(const auto& tile:tileCounts) cost+=9+3*(*std::max_element(tile.second.begin(),tile.second.end()));
            unsigned selected=0;
            // Interleave channel first so small jobs use channel parallelism.
            for(unsigned order=0;order<count;++order) {
                const unsigned candidate=(order%channels)*ranks*perRank+
                    ((order/channels)%ranks)*perRank+order/(channels*ranks);
                if(order==0 || load[candidate]<load[selected]) selected=candidate;
            }
            for(size_t local=first;local<std::min(first+16,rows.size());++local)
                plan.workers[selected].rowIds.push_back(rows[local]);
            load[selected]+=cost;
        }
    }
    SparseSIMDImage image;
    image.columns = matrix.numCols;
    image.partitions.resize(count); image.bursts.resize(count);
    for (unsigned id = 0; id < count; ++id)
    {
        auto& part = image.partitions[id];
        part.rowIds = plan.workers[id].rowIds;
        part.storage.channel = plan.workers[id].worker.channel;
        part.storage.rank = plan.workers[id].worker.rank;
        part.storage.block = plan.workers[id].worker.pimBlock;
        part.storage.rows = part.rowIds.size();
        part.groups = (part.rowIds.size() + 15) / 16;
        if (!part.groups) continue;
        // Group 16 rows into SIMD lanes. Each tile record describes packed
        // LDIDX/SPMAC operand pairs, not their issue cycle or inter-block order.
        std::vector<std::vector<TileData>> work(part.groups);
        uint64_t recordCount = 0, streamBursts = 0;
        for (unsigned group = 0; group < part.groups; ++group)
        {
            std::map<uint32_t, std::vector<std::pair<unsigned, uint32_t>>> byTile;
            for (unsigned lane = 0; lane < 16; ++lane)
            {
                const unsigned local = group * 16 + lane;
                if (local >= part.rowIds.size()) continue;
                const auto row = part.rowIds[local];
                for (uint32_t entry = matrix.rowPtr[row]; entry < matrix.rowPtr[row + 1]; ++entry)
                    byTile[matrix.columnIndices[entry] / 128].push_back({lane, entry});
            }
            for (const auto& entry : byTile)
            {
                std::vector<std::vector<uint32_t>> lanes(16);
                size_t pairs = 0;
                for (const auto& item : entry.second) lanes[item.first].push_back(item.second);
                for (const auto& lane : lanes) pairs = std::max(pairs, lane.size());
                TileData data{entry.first, std::vector<BurstType>(2 * pairs)};
                for (unsigned lane = 0; lane < 16; ++lane)
                    for (size_t k = 0; k < lanes[lane].size(); ++k)
                    {
                        const auto index = lanes[lane][k];
                        // The high bit records useful work for statistics only.
                        // gather() masks to seven index bits; all 16 lanes execute.
                        data.stream[2*k].u16Data_[lane] =
                            0x8000 | (matrix.columnIndices[index] % 128);
                        data.stream[2*k+1].fp16Data_[lane] = matrix.values[index];
                    }
                streamBursts += data.stream.size(); ++recordCount;
                work[group].push_back(std::move(data));
            }
        }
        const uint64_t recordsBase = part.groups * 32ULL;
        const uint64_t streamBase = recordsBase + recordCount * 32;
        part.storage.input = streamBase + streamBursts * 32;
        // Pad the vector to complete 128-element windows, so tail loads are legal.
        const uint64_t vectorBytes = ((matrix.numCols + 127ULL) / 128) * 256;
        part.storage.output = part.storage.input + vectorBytes;
        image.bursts[id].resize((part.storage.output + part.groups * 32ULL) / 32);
        auto& imageData = image.bursts[id];
        uint64_t record = 0, stream = 0;
        for (unsigned group = 0; group < part.groups; ++group)
        {
            auto& header = imageData[group];
            header.u32Data_[0] = work[group].size();
            putOffset(header, recordsBase + record * 32);
            for (const auto& tile : work[group])
            {
                auto& descriptor = imageData[recordsBase / 32 + record++];
                descriptor.u32Data_[0] = tile.tile;
                descriptor.u32Data_[1] = tile.stream.size() / 2;
                putOffset(descriptor, streamBase + stream * 32);
                for (const auto& burst : tile.stream) imageData[streamBase / 32 + stream++] = burst;
            }
        }
        for (uint32_t col = 0; col < matrix.numCols; ++col)
            imageData[part.storage.input / 32 + col / 16].fp16Data_[col % 16] = input[col];
        // Validate the last address before any loading transactions are queued.
        SparsePIM::bankAddress(part.storage, (imageData.size()-1)*32);
    }
    return image;
}

namespace
{
template <typename Accumulator>
std::vector<fp16> referenceMultiply(const SparseMatrixCSR& matrix, const std::vector<fp16>& x)
{
    std::vector<fp16> y(matrix.numRows);
    for (uint32_t row = 0; row < matrix.numRows; ++row)
    {
        Accumulator sum = static_cast<Accumulator>(0.0f);
        for (uint32_t k = matrix.rowPtr[row]; k < matrix.rowPtr[row+1]; ++k)
            sum = sum + static_cast<Accumulator>(matrix.values[k]) *
                        static_cast<Accumulator>(x[matrix.columnIndices[k]]);
        y[row] = static_cast<fp16>(sum);
    }
    return y;
}
}

std::vector<fp16> DRAMSim::sparseSIMDReference(const SparseMatrixCSR& matrix,
                                             const std::vector<fp16>& x, bool fp32Accumulation)
{
    return fp32Accumulation ? referenceMultiply<float>(matrix, x) : referenceMultiply<fp16>(matrix, x);
}

SparseSIMD::SparseSIMD(MultiChannelMemorySystem& mem, const SparseSIMDImage& image,
                       const Options& settings)
    : memory(mem), partitions(image.partitions), options(settings), blocks(partitions.size())
{
#ifdef NO_STORAGE
    throw std::logic_error("Sparse SIMD execution requires NO_STORAGE=0");
#endif
    if (!options.macCycles || !image.columns) throw std::invalid_argument("Invalid SIMD dimensions/latency");
    if (getConfigParam(UINT, "NUM_BANKS") != 2*getConfigParam(UINT,"NUM_PIM_BLOCKS") ||
        getConfigParam(UINT, "BL")*getConfigParam(UINT,"JEDEC_DATA_BUS_BITS")/8 != 32)
        throw std::invalid_argument("Sparse SIMD requires bank pairs and 32-byte bursts");
    std::map<std::pair<unsigned,unsigned>, std::vector<size_t>> rankGroups;
    std::set<std::tuple<unsigned,unsigned,unsigned>> owners;
    for (size_t id = 0; id < partitions.size(); ++id)
    {
        const auto& p = partitions[id];
        SparsePIM::bankAddress(p.storage, 0);
        if (!owners.emplace(p.storage.channel,p.storage.rank,p.storage.block).second)
            throw std::invalid_argument("Duplicate SIMD block owner");
        if (p.storage.rows != p.rowIds.size() || p.groups != (p.storage.rows+15)/16)
            throw std::invalid_argument("Invalid SIMD row ownership");
        if (!p.groups) blocks[id].pc = PC::Done;
        rankGroups[{p.storage.channel,p.storage.rank}].push_back(id);
    }
    for (const auto& entry : rankGroups) groups.push_back(entry.second);
}

bool SparseSIMD::busy() const
{
    for (const auto& b : blocks) if (b.pc != PC::Done || b.waiting) return true;
    return false;
}

bool SparseSIMD::request(size_t id, uint64_t offset, bool write, SparseRequestType kind,
                         const std::function<void(Block&)>& completed)
{
    auto& b = blocks[id];
    const auto addr = SparsePIM::bankAddress(partitions[id].storage, offset);
    if (!memory.willAcceptTransaction(addr)) { ++stats_.queueWait; return false; }
    RequestClass cls = kind == SPARSE_VALUE ? RequestClass::MATRIX_VALUE :
        kind == SPARSE_VECTOR ? RequestClass::DENSE_VECTOR :
        kind == SPARSE_OUTPUT ? RequestClass::RESULT : RequestClass::MATRIX_INDEX;
    auto* trans = new Transaction(write ? DATA_WRITE : DATA_READ, addr, "SPARSE_SIMD", &b.buffer, cls);
    trans->setSparseMetadata(kind, (uint64_t(id)<<48) | b.serial);
    trans->onComplete = [this,id,completed]() {
        auto& state = blocks[id]; state.waiting = false; completed(state);
    };
    b.waiting = true;
    if (!memory.addTransaction(trans)) { b.waiting=false; delete trans; return false; }
    ++stats_.instructions;
    if (kind == SPARSE_VECTOR) ++stats_.inputReads;
    return true;
}

void SparseSIMD::readyMac(Block& b)
{
    b.ready = cycle + options.macCycles;
    b.pc = PC::Mac;
}

void SparseSIMD::advance(size_t id)
{
    auto& b = blocks[id]; const auto& p = partitions[id];
    const uint64_t inputBase = p.storage.input;
    if (b.waiting) { ++stats_.memoryWait; return; }
    switch (b.pc)
    {
        case PC::Group:
            request(id,p.headers+b.group*32ULL,false,SPARSE_METADATA,[this](Block& s) {
                s.tiles=s.buffer.u32Data_[0]; s.records=offsetOf(s.buffer);
                s.tile=0;
                if (options.fp32Accumulation) s.wideAccumulator.fill(0.0f);
                else s.accumulator=BurstType();
                s.pc=s.tiles?PC::Tile:PC::GroupBarrier;
            }); break;
        case PC::Tile:
            request(id,b.records+b.tile*32ULL,false,SPARSE_METADATA,[this](Block& s) {
                s.tileBase=s.buffer.u32Data_[0]; s.pairs=s.buffer.u32Data_[1];
                s.stream=offsetOf(s.buffer); s.pair=0;
                if (!s.pairs) throw std::runtime_error("Empty SIMD tile record");
                if (options.gather && s.cachedTile != s.tileBase) {
                    s.validWords=0; s.cachedTile=s.tileBase;
                    if (!options.demandGather) {
                        s.cacheWord=0; s.pc=PC::Cache; ++stats_.tileLoads;
                    } else s.pc=PC::Index;
                } else {
                    if (options.gather) ++stats_.tileHits;
                    s.pc=PC::Index;
                }
            }); break;
        case PC::Cache:
            request(id,p.storage.input+b.tileBase*256ULL+b.cacheWord*32ULL,false,SPARSE_VECTOR,
                [this](Block& s) {
                    s.alu.grfA[s.cacheWord]=s.buffer;
                    s.validWords |= uint8_t(1U<<s.cacheWord);
                    if (options.demandGather) {
                        const auto missing=uint8_t(s.neededWords & ~s.validWords);
                        if (missing) {
                            for(s.cacheWord=0; !(missing & (1U<<s.cacheWord)); ++s.cacheWord) {}
                        } else {
                            s.alu.gather(s.operands); ++stats_.gatherOps; readyMac(s);
                        }
                    } else if (++s.cacheWord==8) s.pc=PC::Index;
                }); break;
        case PC::Index:
            request(id,b.stream+2*b.pair*32ULL,false,SPARSE_INDEX,[](Block& s) {
                s.alu.idx=s.buffer; s.pc=PC::Value;
            }); break;
        case PC::Value:
            request(id,b.stream+(2*b.pair+1)*32ULL,false,SPARSE_VALUE,[this,inputBase](Block& s) {
                s.values=s.buffer;
                if (options.gather) {
                    s.neededWords=0;
                    for(unsigned lane=0;lane<16;++lane)
                        s.neededWords |= uint8_t(1U<<((s.alu.idx.u16Data_[lane]&127)/16));
                    const auto missing=uint8_t(s.neededWords & ~s.validWords);
                    if (options.demandGather && missing) {
                        for(s.cacheWord=0; !(missing & (1U<<s.cacheWord)); ++s.cacheWord) {}
                        s.pc=PC::Cache; ++stats_.tileLoads;
                    } else {
                        s.alu.gather(s.operands); ++stats_.gatherOps; readyMac(s);
                    }
                } else {
                    // Coalesce duplicate addresses within a vector operand request;
                    // the no-gather baseline does not pay 16 duplicate burst reads.
                    s.directOffsets.clear(); s.directWord=0; s.operands=BurstType();
                    for (unsigned lane=0; lane<16; ++lane) {
                        const uint64_t element=s.tileBase*128ULL+(s.alu.idx.u16Data_[lane]&127);
                        const uint64_t offset=inputBase+(element/16)*32;
                        if (std::find(s.directOffsets.begin(),s.directOffsets.end(),offset)==s.directOffsets.end())
                            s.directOffsets.push_back(offset);
                    }
                    s.pc=PC::Direct;
                }
            }); break;
        case PC::Direct:
            request(id,b.directOffsets[b.directWord],false,SPARSE_VECTOR,[this,inputBase](Block& s) {
                for (unsigned lane=0; lane<16; ++lane) {
                    const uint64_t element=s.tileBase*128ULL+(s.alu.idx.u16Data_[lane]&127);
                    if (inputBase+(element/16)*32==s.directOffsets[s.directWord])
                        s.operands.fp16Data_[lane]=s.buffer.fp16Data_[element%16];
                }
                if (++s.directWord==s.directOffsets.size()) readyMac(s);
            }); break;
        case PC::Mac:
            if (cycle<b.ready) break;
            stats_.laneMacs += options.fp32Accumulation
                ? b.alu.macFP16(b.wideAccumulator, b.values, b.operands, options.lanePredication)
                : b.alu.macFP16(b.accumulator, b.values, b.operands, options.lanePredication);
            if (options.lanePredication) stats_.predicationChecks += 16;
            ++stats_.vectorMacs; ++stats_.instructions; ++b.serial;
            for (unsigned lane=0; lane<16; ++lane)
                stats_.usefulMacs += (b.alu.idx.u16Data_[lane]&0x8000)!=0;
            b.pc=++b.pair==b.pairs?PC::TileBarrier:PC::PairBarrier;
            break;
        case PC::PairBarrier: case PC::TileBarrier: case PC::GroupBarrier:
            ++stats_.barrierWait; break;
        case PC::Store:
            if (options.fp32Accumulation)
                for (unsigned lane = 0; lane < b.wideAccumulator.size(); ++lane)
                    b.buffer.fp16Data_[lane] = convertF2H(b.wideAccumulator[lane]);
            else
                b.buffer=b.accumulator;
            request(id,p.storage.output+b.group*32ULL,true,SPARSE_OUTPUT,[](Block& s) { s.pc=PC::Next; });
            break;
        case PC::Next:
            stats_.completedRows += std::min<uint32_t>(16,p.storage.rows-b.group*16);
            b.pc=++b.group==p.groups?PC::Done:PC::Group;
            break;
        case PC::Done: break;
    }
}

void SparseSIMD::release()
{
    for (const auto& group : groups)
    {
        bool pair=true,tile=true,row=true;
        for (auto id : group) {
            const auto pc=blocks[id].pc;
            pair &= pc==PC::PairBarrier||pc==PC::TileBarrier||pc==PC::GroupBarrier||pc==PC::Done;
            tile &= pc==PC::TileBarrier||pc==PC::GroupBarrier||pc==PC::Done;
            row &= pc==PC::GroupBarrier||pc==PC::Done;
        }
        for (auto id : group) {
            auto& b=blocks[id]; const bool independent=options.control==SparsePIMPolicy::Independent;
            if (b.pc==PC::PairBarrier && (independent||pair)) b.pc=PC::Index;
            else if (b.pc==PC::TileBarrier && (independent||tile))
                b.pc=++b.tile==b.tiles?(independent?PC::Store:PC::GroupBarrier):PC::Tile;
            else if (b.pc==PC::GroupBarrier && (independent||row)) b.pc=PC::Store;
        }
    }
}

void SparseSIMD::update()
{
    if (!busy()) return;
    release();
    for (size_t id=0;id<blocks.size();++id) advance(id);
    for (const auto& group : groups) {
        uint64_t low=UINT64_MAX, high=0;
        for (auto id : group) { low=std::min(low,uint64_t(blocks[id].group)); high=std::max(high,uint64_t(blocks[id].group)); }
        stats_.maxGroupLead=std::max(stats_.maxGroupLead,high-low);
    }
    stats_.cycles=++cycle;
}
