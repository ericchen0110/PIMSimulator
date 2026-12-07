/*********************************************************************************
 *  Copyright (c) 2010-2011, Elliott Cooper-Balis
 *                             Paul Rosenfeld
 *                             Bruce Jacob
 *                             University of Maryland
 *                             dramninjas [at] gmail [dot] com
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 *
 *     * Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimer.
 *
 *     * Redistributions in binary form must reproduce the above copyright notice,
 *        this list of conditions and the following disclaimer in the documentation
 *        and/or other materials provided with the distribution.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 *  ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 *  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 *  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 *  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 *  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 *  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 *  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 *  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *********************************************************************************/

#ifndef RANK_H
#define RANK_H

#include <vector>

#include "AddressMapping.h"
#include "Bank.h"
#include "BankState.h"
#include "BusPacket.h"
#include "Configuration.h"
#include "PIMRank.h"
#include "SimulatorObject.h"

using namespace std;
using namespace DRAMSim;

namespace DRAMSim
{
class MemoryController;  // forward declaration
class PIMRank;           // forward declaration
// Command counts used by the energy model in tests/SparseMatrixTestCases.cpp. Each entry
// counts commands as the DRAM receives them, split by where the data goes.
struct DramEnergyEvents
{
    uint64_t hostReads = 0;        // single-bank READ: bank -> channel I/O -> host
    uint64_t hostWrites = 0;       // single-bank WRITE: host -> channel I/O -> bank
    uint64_t pimColumnOps = 0;     // all-bank column command executed by the PIM units
    uint64_t regReads = 0;         // all-bank READ of a PIM register row, returned to host
    uint64_t regWrites = 0;        // all-bank WRITE into PIM registers (GRF, CRF, control)
    uint64_t habBankReads = 0;     // all-bank READ of a data row outside PIM execution
    uint64_t habBankWrites = 0;    // all-bank WRITE of a data row outside PIM execution
    uint64_t bankActivations = 0;  // banks opened by ACT (1 in SB mode, NUM_BANKS/2 all-bank)
    uint64_t refreshes = 0;
};

class Rank : public SimulatorObject
{
  private:
    int chanId;
    int rankId;
    ostream& dramsimLog;
    bool isPowerDown;
    Configuration& config;

  public:
    // functions
    Rank(ostream& simLog, Configuration& configuration);
    virtual ~Rank();

    void receiveFromBus(BusPacket* packet);
    void check(BusPacket* packet);
    void updateState(BusPacket* packet);
    void sendToBank(BusPacket* packet);

    void checkBank(BusPacketType type, int bank, int row);
    void updateBank(BusPacketType type, int bank, int row, bool targetBank, bool targetBankgroup);
    void attachMemoryController(MemoryController* mc);
    int getChanId() const;
    void setChanId(int id);
    int getRankId() const;
    void setRankId(int id);
    void update();
    void powerUp();
    void powerDown();

    void readSb(BusPacket* packet);
    void writeSb(BusPacket* packet);

    // fields
    MemoryController* memoryController;
    BusPacket* outgoingDataPacket;
    shared_ptr<PIMRank> pimRank;
    unsigned dataCyclesLeft;
    bool refreshWaiting;

    // these are vectors so that each element is per-bank
    vector<BusPacket*> readReturnPacket;
    vector<unsigned> readReturnCountdown;

    vector<Bank> banks;
    vector<BankState> bankStates;

    DramEnergyEvents energyEvents;

    dramMode mode_;
    bool abmr1Even_, abmr1Odd_, abmr2Even_, abmr2Odd_, sbmr1_, sbmr2_;

    const char* getModeColor()
    {
        switch (mode_)
        {
            case dramMode::SB:
                return END;
            case dramMode::HAB:
                return GREEN;
            case dramMode::HAB_PIM:
                return CYAN;
        }
        return GRAY;
    }
};
}  // namespace DRAMSim
#endif
