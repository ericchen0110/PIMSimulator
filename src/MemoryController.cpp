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

#include "MemoryController.h"

#include <iostream>
#include <limits>

#include "AddressMapping.h"
#include "MemorySystem.h"

#define SEQUENTIAL(rank, bank) (rank * config.NUM_BANKS) + bank

using namespace DRAMSim;

MemoryController::MemoryController(MemorySystem* parent, CSVWriter& csvOut_, ostream& simLog,
                                   Configuration& configuration)
    : dramsimLog(simLog),
      config(configuration),
      bankStates(getConfigParam(UINT, "NUM_RANKS"),
                 vector<BankState>(getConfigParam(UINT, "NUM_BANKS"), dramsimLog)),
      outgoingCmdPacket(NULL),
      outgoingDataPacket(NULL),
      dataCyclesLeft(0),
      cmdCyclesLeft(0),
      commandQueue(bankStates, simLog),
      poppedBusPacket(NULL),
      csvOut(csvOut_),
      totalTransactions(0),
      totalRefreshes(0),
      refreshRank(0),
      refreshBank(0),
      sparseSchedulingEnabled(false),
      lastSparseDependencyId(0),
      totalActivateCommands(0),
      totalPrechargeCommands(0),
      totalReads(0),
      totalWrites(0)
{
    // get handle on parent
    parentMemorySystem = parent;

    currentClockCycle = 0;

    // reserve memory for vectors
    transactionQueue.reserve(config.TRANS_QUEUE_DEPTH);
    powerDown = vector<bool>(config.NUM_RANKS, false);

    grandTotalBankAccesses = totalReadsPerBank = totalWritesPerBank = totalActivatesPerBank =
        vector<uint64_t>(config.NUM_RANKS * config.NUM_BANKS, 0);
    totalReadsPerRank = totalWritesPerRank = totalActivatesPerRank =
        vector<uint64_t>(config.NUM_RANKS, 0);

    writeDataCountdown.reserve(config.NUM_RANKS);
    writeDataToSend.reserve(config.NUM_RANKS);
    refreshCountdown.reserve(config.NUM_RANKS);
    refreshCountdownBank.reserve(config.NUM_BANKS);

    // Power related packets
    backgroundEnergy = burstEnergy = actpreEnergy = vector<uint64_t>(config.NUM_RANKS, 0);
    refreshEnergy = aluPIMEnergy = vector<uint64_t>(config.NUM_RANKS, 0);
    readPIMEnergy = vector<uint64_t>(config.NUM_BANKS, 0);
    totalBandwidth = 0.0;

    totalEpochLatency = vector<uint64_t>(config.NUM_RANKS * config.NUM_BANKS, 0);

    // staggers when each rank is due for a refresh
    for (size_t i = 0; i < config.NUM_RANKS; i++)
        refreshCountdown.push_back((int)((config.tREFI / config.tCK) / config.NUM_RANKS) * (i + 1));
    for (size_t i = 0; i < config.NUM_BANKS; i++)
        refreshCountdownBank.push_back((int)((config.tREFISB / config.tCK)) * (i + 1));

    memoryContStats = new MemoryControllerStats(
        parentMemorySystem, csvOut, dramsimLog, config, totalTransactions, grandTotalBankAccesses,
        totalReadsPerRank, totalWritesPerRank, totalReadsPerBank, totalWritesPerBank,
        totalActivatesPerRank, totalActivatesPerBank, totalRefreshes, backgroundEnergy, burstEnergy,
        actpreEnergy, refreshEnergy, aluPIMEnergy, refreshEnergy, pendingReadTransactions);
}

// get a bus packet from either data or cmd bus
void MemoryController::receiveFromBus(BusPacket* bpacket)
{
    if (bpacket->busPacketType != DATA)
    {
        ERROR("== Error - Memory Controller received a non-DATA bus packet from rank");
        bpacket->print();
        exit(0);
    }

    if (DEBUG_BUS)
    {
        PRINTN(" -- MC Receiving From Data Bus : ");
        bpacket->print();
    }

    // add to return read data queue
    returnTransaction.push_back(
        new Transaction(RETURN_DATA, bpacket->physicalAddress, bpacket->data));
    returnTransaction.back()->onComplete = bpacket->onComplete;

    // this delete statement saves a mindboggling amount of memory
    delete (bpacket);
}

// sends read data back to the CPU
void MemoryController::returnReadData(const Transaction* trans)
{
    if (parentMemorySystem->ReturnReadData != NULL)
        (*parentMemorySystem->ReturnReadData)(parentMemorySystem->systemID, trans->address,
                                              currentClockCycle);
    parentMemorySystem->numOnTheFlyTransactions--;
    if (trans->onComplete) trans->onComplete();
}

bool MemoryController::addBarrier()
{
    if (transactionQueue.size())
    {
        transactionQueue.back()->tag += "BAR";
        return true;
    }
    return false;
}

// gives the memory controller a handle on the rank objects
void MemoryController::attachRanks(vector<Rank*>* ranks)
{
    this->ranks = ranks;
    commandQueue.ranks = ranks;
}

void MemoryController::setBankStatesRW(size_t ra, size_t ba, uint64_t RdCycle, uint64_t WrCycle)
{
    bankStates[ra][ba].nextRead = max(bankStates[ra][ba].nextRead, currentClockCycle + RdCycle);
    bankStates[ra][ba].nextWrite = max(bankStates[ra][ba].nextWrite, currentClockCycle + WrCycle);
}

void MemoryController::setBankStates(size_t rank, size_t bank, CurrentBankState currentBankState,
                                     BusPacketType lastCommand, uint64_t stateChangeCountdown,
                                     uint64_t nextActivate)
{
    bankStates[rank][bank].currentBankState = currentBankState;
    bankStates[rank][bank].lastCommand = lastCommand;
    if (stateChangeCountdown != 0)
        bankStates[rank][bank].stateChangeCountdown = stateChangeCountdown;
    bankStates[rank][bank].nextActivate = nextActivate;
}

MemoryControllerSnapshot MemoryController::getStatsSnapshot() const
{
    MemoryControllerSnapshot snapshot;
    snapshot.cycles = currentClockCycle;
    snapshot.reads = totalReads;
    snapshot.writes = totalWrites;
    snapshot.readsPerBank = totalReadsPerBank;
    snapshot.writesPerBank = totalWritesPerBank;
    snapshot.activatesPerBank = totalActivatesPerBank;
    return snapshot;
}

void MemoryController::updateCommandQueue(BusPacket* poppedBusPacket)
{
    if (poppedBusPacket->busPacketType == WRITE)
    {
        writeDataToSend.push_back(new BusPacket(
            DATA, poppedBusPacket->physicalAddress, poppedBusPacket->column, poppedBusPacket->row,
            poppedBusPacket->rank, poppedBusPacket->bank, poppedBusPacket->data, dramsimLog,
            poppedBusPacket->requestClass));
        writeDataToSend.back()->onComplete = poppedBusPacket->onComplete;
        writeDataCountdown.push_back(config.WL);
    }

    // update each bank's state based on the command that was just popped
    // out of the command queue for readability's sake
    unsigned rank = poppedBusPacket->rank;
    unsigned bank = poppedBusPacket->bank;
    auto am = config.addrMapping;

    // Monotonic event counts for opt-in energy estimates; never reset at epochs.
    switch (poppedBusPacket->busPacketType)
    {
        case READ: ++activity.reads; break;
        case WRITE: ++activity.writes; break;
        case ACTIVATE: ++activity.activates; break;
        case PRECHARGE: ++activity.precharges; break;
        case REF: case RFCSB: ++activity.refreshes; break;
        default: break;
    }
    switch (poppedBusPacket->busPacketType)
    {
        case READ:
            bankStates[rank][bank].nextPrecharge = max(currentClockCycle + config.READ_TO_PRE_DELAY,
                                                       bankStates[rank][bank].nextPrecharge);
            bankStates[rank][bank].lastCommand = READ;
            for (size_t i = 0; i < config.NUM_RANKS; i++)
            {
                for (size_t j = 0; j < config.NUM_BANKS; j++)
                {
                    if (i != poppedBusPacket->rank)
                    {
                        if (bankStates[i][j].currentBankState == RowActive)
                        {
                            setBankStatesRW(i, j, config.BL / 2 + config.tRTRS,
                                            config.READ_TO_WRITE_DELAY);
                        }
                    }
                    else
                    {
                        uint64_t RdCycle =
                            max((am.isSameBankgroup(j, bank) ? config.tCCDL : config.tCCDS),
                                config.BL / 2);
                        setBankStatesRW(i, j, RdCycle, config.READ_TO_WRITE_DELAY);
                    }
                }
            }
            totalReads++;
            totalReadsPerBank[SEQUENTIAL(rank, bank)]++;

            break;

        case WRITE:
            bankStates[rank][bank].nextPrecharge =
                max(currentClockCycle + config.WRITE_TO_PRE_DELAY,
                    bankStates[rank][bank].nextPrecharge);
            bankStates[rank][bank].lastCommand = WRITE;
            for (size_t i = 0; i < config.NUM_RANKS; i++)
            {
                for (size_t j = 0; j < config.NUM_BANKS; j++)
                {
                    if (i != poppedBusPacket->rank)
                    {
                        if (bankStates[i][j].currentBankState == RowActive)
                        {
                            setBankStatesRW(i, j, config.WRITE_TO_READ_DELAY_R,
                                            config.BL / 2 + config.tRTRS);
                        }
                    }
                    else
                    {
                        uint64_t WrCycle =
                            max((am.isSameBankgroup(j, bank) ? config.tCCDL : config.tCCDS),
                                config.BL / 2);
                        setBankStatesRW(i, j, config.WRITE_TO_READ_DELAY_B_LONG, WrCycle);
                    }
                }
            }
            totalWrites++;
            totalWritesPerBank[SEQUENTIAL(rank, bank)]++;

            break;

        case ACTIVATE:
            totalActivateCommands++;
            totalActivatesPerBank[SEQUENTIAL(rank, bank)]++;
            setBankStates(rank, bank, RowActive, ACTIVATE, 0,
                          max(currentClockCycle + config.tRC, bankStates[rank][bank].nextActivate));
            bankStates[rank][bank].openRowAddress = poppedBusPacket->row;
            bankStates[rank][bank].nextPrecharge =
                max(currentClockCycle + config.tRAS, bankStates[rank][bank].nextPrecharge);

            // if we are using posted-CAS, the next column access can be sooner than normal
            // operation
            setBankStatesRW(rank, bank, (config.tRCDRD - config.AL), (config.tRCDWR - config.AL));

            for (size_t i = 0; i < config.NUM_BANKS; i++)
            {
                if (i != poppedBusPacket->bank)
                {
                    bankStates[rank][i].nextActivate =
                        max(currentClockCycle +
                                (am.isSameBankgroup(i, bank) ? config.tRRDL : config.tRRDS),
                            bankStates[rank][i].nextActivate);
                }
            }

            break;

        case PRECHARGE:
            totalPrechargeCommands++;
            setBankStates(rank, bank, Precharging, PRECHARGE, config.tRP,
                          max(currentClockCycle + config.tRP, bankStates[rank][bank].nextActivate));

            break;

        case REF:
            for (size_t i = 0; i < config.NUM_BANKS; i++)
                setBankStates(rank, i, Refreshing, REF, config.tRFC,
                              currentClockCycle + config.tRFC);

            break;
        default:
            ERROR("== Error - Popped a command we shouldn't have of type : "
                  << poppedBusPacket->busPacketType);
            exit(0);
    }

    // issue on bus and print debug
    if (DEBUG_BUS)
    {
        PRINTN(" -- MC Issuing On Command Bus : ");
        poppedBusPacket->print();
    }

    // check for collision on bus
    if (outgoingCmdPacket != NULL)
    {
        ERROR("== Error - Command Bus Collision");
        exit(-1);
    }
    outgoingCmdPacket = poppedBusPacket;
    cmdCyclesLeft = config.tCMD;
}

void MemoryController::updateTransactionQueue()
{
    auto am = config.addrMapping;
    size_t selectedIndex = transactionQueue.size();
    int64_t selectedScore = std::numeric_limits<int64_t>::min();
    bool selectedRowHit = false;
    uint64_t selectedAge = 0;

    // Only reorder an explicitly classified data epoch. Control/unlabelled
    // requests and BAR markers are fences, including before command admission.
    size_t reorderEnd = transactionQueue.size();
    if (sparseSchedulingEnabled)
        for (size_t i = 0; i < transactionQueue.size(); ++i)
        {
            const auto* request = transactionQueue[i];
            if (request->sparseRequestType == NON_SPARSE || request->requestClass == RequestClass::PIM_CONTROL)
            { reorderEnd = i == 0 ? 1 : i; break; }
            if (request->tag.find("BAR") != std::string::npos)
            { reorderEnd = i + 1; break; }
        }

    for (size_t i = 0; i < reorderEnd; i++)
    {
        Transaction* transaction = transactionQueue[i];
        bool conflicting = false;
        if (sparseSchedulingEnabled)
            for (size_t earlier = 0; earlier < i; ++earlier)
                if (transactionQueue[earlier]->address == transaction->address &&
                    (transaction->transactionType == DATA_WRITE || transactionQueue[earlier]->transactionType == DATA_WRITE))
                    conflicting = true;
        if (conflicting) continue;

        // map address to rank,bank,row,col
        unsigned newTransactionChan, newTransactionRank, newTransactionBank, newTransactionRow,
            newTransactionColumn;

        // pass these in as references so they get set by the addressMapping function
        am.addressMapping(transaction->address, newTransactionChan, newTransactionRank,
                          newTransactionBank, newTransactionRow, newTransactionColumn);

        // if we have room, break up the transaction into the appropriate commands
        // and add them to the command queue
        if (!commandQueue.hasRoomFor(1, newTransactionRank, newTransactionBank))
            continue;

        if (!sparseSchedulingEnabled)
        {
            selectedIndex = i;
            selectedRowHit = bankStates[newTransactionRank][newTransactionBank].currentBankState ==
                                 RowActive &&
                             bankStates[newTransactionRank][newTransactionBank].openRowAddress ==
                                 newTransactionRow;
            break;
        }

        const uint64_t age = currentClockCycle - transaction->timeAdded;
        const bool rowHit =
            transaction->sparseRequestType != NON_SPARSE &&
            bankStates[newTransactionRank][newTransactionBank].currentBankState == RowActive &&
            bankStates[newTransactionRank][newTransactionBank].openRowAddress == newTransactionRow &&
            !commandQueue.hasRowConflict(newTransactionRank, newTransactionBank,
                                         newTransactionRow);
        int64_t score = static_cast<int64_t>(std::min<uint64_t>(age, 4095));
        if (rowHit)
            score += 20000;

        if (transaction->sparseRequestType != NON_SPARSE)
        {
            static const int classPriority[] = {0, 7000, 6500, 5000, 3500, 2000};
            score += classPriority[transaction->sparseRequestType];

            const auto progress = sparseDependencyProgress.find(transaction->sparseDependencyId);
            const unsigned completedStage =
                progress == sparseDependencyProgress.end() ? 0 : progress->second;
            const unsigned requiredPreviousStage =
                transaction->sparseRequestType == SPARSE_VALUE
                    ? 2
                    : (transaction->sparseRequestType == SPARSE_VECTOR ? 3 : 0);
            if (requiredPreviousStage != 0 && completedStage >= requiredPreviousStage)
                score += 2500;
            if (transaction->sparseDependencyId == lastSparseDependencyId)
                score += 750;
        }

        // Bound latency even when a stream continually produces row hits.
        if (age >= 1024)
            score += 1000000 + static_cast<int64_t>(age);

        const bool starved = age >= 1024;
        const bool selectedStarved = selectedAge >= 1024;
        const bool shouldSelect =
            selectedIndex == transactionQueue.size() ||
            (starved && (!selectedStarved || age > selectedAge)) ||
            (!selectedStarved && rowHit && !selectedRowHit) ||
            (!selectedStarved && rowHit == selectedRowHit && rowHit && score > selectedScore);
        if (shouldSelect)
        {
            selectedIndex = i;
            selectedScore = score;
            selectedRowHit = rowHit;
            selectedAge = age;
        }
    }

    if (selectedIndex != transactionQueue.size())
    {
        Transaction* transaction = transactionQueue[selectedIndex];
        unsigned newTransactionChan, newTransactionRank, newTransactionBank, newTransactionRow,
            newTransactionColumn;
        am.addressMapping(transaction->address, newTransactionChan, newTransactionRank,
                          newTransactionBank, newTransactionRow, newTransactionColumn);

        if (DEBUG_ADDR_MAP)
        {
            PRINTN("== New Transaction - Mapping Address [0x" << hex << transaction->address << dec
                                                              << "]");
            if (transaction->transactionType == DATA_READ)
                PRINT(" (Read)");
            else
                PRINT(" (Write)");
            PRINT("  Rank : " << newTransactionRank);
            PRINT("  Bank : " << newTransactionBank);
            PRINT("  Row  : " << newTransactionRow);
            PRINT("  Col  : " << newTransactionColumn);
        }

        // now that we know there is room in the command queue, we can remove from
        // the transaction queue
        transactionQueue.erase(transactionQueue.begin() + selectedIndex);
        BusPacket* command;

        // create read or write command and enqueue it
        BusPacketType bpType = transaction->getBusPacketType();
        command = new BusPacket(bpType, transaction->address, newTransactionColumn,
                                newTransactionRow, newTransactionRank, newTransactionBank,
                                transaction->data, dramsimLog, transaction->requestClass);
        command->tag = transaction->tag;
        command->onComplete = transaction->onComplete;
        commandQueue.enqueue(command);

        if (sparseSchedulingEnabled)
        {
            const uint64_t age = currentClockCycle - transaction->timeAdded;
            if (transaction->sparseRequestType != NON_SPARSE)
            {
                sparseSchedulerStats.sparseTransactions++;
                sparseSchedulerStats.totalQueueWait += age;
                sparseSchedulerStats.reorderedTransactions += selectedIndex != 0;
                sparseSchedulerStats.rowHitAdmissions += selectedRowHit;
                sparseSchedulerStats.starvationPromotions += age >= 1024;
                unsigned stage = 0;
                if (transaction->sparseRequestType == SPARSE_METADATA)
                    stage = 1;
                else if (transaction->sparseRequestType == SPARSE_INDEX)
                    stage = 2;
                else if (transaction->sparseRequestType == SPARSE_VALUE)
                    stage = 3;
                else if (transaction->sparseRequestType == SPARSE_VECTOR)
                    stage = 4;
                sparseDependencyProgress[transaction->sparseDependencyId] =
                    max(sparseDependencyProgress[transaction->sparseDependencyId], stage);
                lastSparseDependencyId = transaction->sparseDependencyId;
            }
        }

        // If we have a read, save the transaction so when the data comes back
        // in a bus packet, we can staple it back into a transaction and return it
        if (transaction->transactionType == DATA_READ)
            pendingReadTransactions.push_back(transaction);
        else
            // just delete the transaction now that it's a buspacket
            delete transaction;
        // Only one transaction is admitted per cycle.
    }
}

void MemoryController::setSparseSchedulingEnabled(bool enabled)
{
    if (enabled && !sparseSchedulingEnabled)
    {
        sparseSchedulerStats = SparseSchedulerStats();
        sparseDependencyProgress.clear();
        lastSparseDependencyId = 0;
    }
    sparseSchedulingEnabled = enabled;
}

bool MemoryController::isSparseSchedulingEnabled() const
{
    return sparseSchedulingEnabled;
}

const MemoryController::SparseSchedulerStats& MemoryController::getSparseSchedulerStats() const
{
    return sparseSchedulerStats;
}

uint64_t MemoryController::getTotalActivates() const
{
    return totalActivateCommands;
}

uint64_t MemoryController::getTotalPrecharges() const
{
    return totalPrechargeCommands;
}

void MemoryController::printDebugOnUpate()
{
    if (DEBUG_TRANS_Q)
    {
        PRINT("== Printing transaction queue");
        for (size_t i = 0; i < transactionQueue.size(); i++)
            PRINTN("  " << i << "] " << *transactionQueue[i]);
    }

    if (DEBUG_BANKSTATE)
    {
        PRINT("== Printing bank states (According to MC)");
        for (size_t i = 0; i < config.NUM_RANKS; i++)
        {
            for (size_t j = 0; j < config.NUM_BANKS; j++)
            {
                if (bankStates[i][j].currentBankState == RowActive)
                    PRINTN("[" << bankStates[i][j].openRowAddress << "] ");
                else if (bankStates[i][j].currentBankState == Idle)
                    PRINTN("[idle] ");
                else if (bankStates[i][j].currentBankState == Precharging)
                    PRINTN("[pre] ");
                else if (bankStates[i][j].currentBankState == Refreshing)
                    PRINTN("[ref] ");
                else if (bankStates[i][j].currentBankState == PowerDown)
                    PRINTN("[lowp] ");
            }
            PRINT("");  // effectively just cout<<endl;
        }
    }

    if (DEBUG_CMD_Q)
        commandQueue.print();
}

void MemoryController::updateBankState()
{
    for (size_t i = 0; i < config.NUM_RANKS; i++)
    {
        for (size_t j = 0; j < config.NUM_BANKS; j++)
        {
            if (bankStates[i][j].stateChangeCountdown > 0)
            {
                // decrement counters
                bankStates[i][j].stateChangeCountdown--;

                // if counter has reached 0, change state
                if (bankStates[i][j].stateChangeCountdown == 0)
                {
                    switch (bankStates[i][j].lastCommand)
                    {
                        case REF:
                        case RFCSB:
                        case PRECHARGE:
                            bankStates[i][j].currentBankState = Idle;
                            break;
                        default:
                            break;
                    }
                }
            }
        }
    }
}

void MemoryController::updateRefresh()
{
    if (refreshCountdown[refreshRank] == 0)
    {
        commandQueue.needRefresh(refreshRank);
        (*ranks)[refreshRank]->refreshWaiting = true;
        // PRINT("REF request rank" << refreshRank << " @" << currentClockCycle);
        refreshCountdown[refreshRank] = config.tREFI / config.tCK;
        refreshRank++;
        if (refreshRank == config.NUM_RANKS)
            refreshRank = 0;
    }
    // if a rank is powered down, make sure we power it up in time for a refresh
    else if (powerDown[refreshRank] && refreshCountdown[refreshRank] <= config.tXP)
        (*ranks)[refreshRank]->refreshWaiting = true;
}

void MemoryController::update()
{
    updateBankState();
    // check for outgoing command packets and handle countdowns
    if (outgoingCmdPacket != NULL)
    {
        cmdCyclesLeft--;
        if (cmdCyclesLeft == 0)  // packet is ready to be received by rank
        {
            (*ranks)[outgoingCmdPacket->rank]->receiveFromBus(outgoingCmdPacket);
            outgoingCmdPacket = NULL;
        }
    }

    // check for outgoing data packets and handle countdowns
    if (outgoingDataPacket != NULL)
    {
        dataCyclesLeft--;
        if (dataCyclesLeft == 0)
        {
            // inform upper levels that a write is done
            if (parentMemorySystem->WriteDataDone != NULL)
            {
                (*parentMemorySystem->WriteDataDone)(parentMemorySystem->systemID,
                                                     outgoingDataPacket->physicalAddress,
                                                     currentClockCycle);
            }
            parentMemorySystem->numOnTheFlyTransactions--;
            auto completed = outgoingDataPacket->onComplete;
            (*ranks)[outgoingDataPacket->rank]->receiveFromBus(outgoingDataPacket);
            outgoingDataPacket = NULL;
            if (completed) completed();
        }
    }

    // if any outstanding write data needs to be sent
    // and the appropriate amount of time has passed (WL)
    // then send data on bus
    //
    // write data held in fifo vector along with countdowns
    if (writeDataCountdown.size() > 0)
    {
        for (size_t i = 0; i < writeDataCountdown.size(); i++) writeDataCountdown[i]--;

        if (writeDataCountdown[0] == 0)
        {
            // send to bus and print debug stuff
            if (DEBUG_BUS)
            {
                PRINTN(" -- MC Issuing On Data Bus    : ");
                writeDataToSend[0]->print();
            }

            // queue up the packet to be sent
            if (outgoingDataPacket != NULL)
            {
                ERROR("== Error - Data Bus Collision");
                exit(-1);
            }

            outgoingDataPacket = writeDataToSend[0];
            dataCyclesLeft = config.BL / 2;

            totalTransactions++;

            writeDataCountdown.erase(writeDataCountdown.begin());
            writeDataToSend.erase(writeDataToSend.begin());
        }
    }

    // if its time for a refresh issue a refresh
    // else pop from command queue if it's not empty
    updateRefresh();

    // pass a pointer to a poppedBusPacket
    // function returns true if there is something valid in poppedBusPacket
    if (commandQueue.pop(&poppedBusPacket))
    {
        updateCommandQueue(poppedBusPacket);
    }

    updateTransactionQueue();

    // check for outstanding data to return to the CPU
    if (returnTransaction.size() > 0)
    {
        if (DEBUG_BUS)
            PRINTN(" -- MC Issuing to CPU bus : " << *returnTransaction[0]);
        totalTransactions++;

        bool foundMatch = false;
        // find the pending read transaction to calculate latency
        for (size_t i = 0; i < pendingReadTransactions.size(); i++)
        {
            if (pendingReadTransactions[i]->address == returnTransaction[0]->address &&
                ((!pendingReadTransactions[i]->onComplete && !returnTransaction[0]->onComplete) ||
                 pendingReadTransactions[i]->data == returnTransaction[0]->data))
            {
                unsigned chan, rank, bank, row, col;
                config.addrMapping.addressMapping(returnTransaction[0]->address, chan, rank, bank,
                                                  row, col);
                memoryContStats->insertHistogram(
                    currentClockCycle - pendingReadTransactions[i]->timeAdded, rank, bank);
                // FIXME. Is it correct?
                // memcpy(pendingReadTransactions[i]->data,
                // returnTransaction[0]->data, config.BL * (JEDEC_DATA_BUS_BITS / 8));
                returnReadData(pendingReadTransactions[i]);

                delete pendingReadTransactions[i];
                pendingReadTransactions.erase(pendingReadTransactions.begin() + i);
                foundMatch = true;
                break;
            }
        }
        if (!foundMatch)
        {
            ERROR("Can't find a matching transaction for 0x" << hex << returnTransaction[0]->address
                                                             << dec);
            abort();
        }
        delete returnTransaction[0];
        returnTransaction.erase(returnTransaction.begin());
    }

    // decrement refresh counters
    for (size_t i = 0; i < config.NUM_RANKS; i++) refreshCountdown[i]--;
    for (size_t i = 0; i < config.NUM_BANKS; i++) refreshCountdownBank[i]--;

    // print debug
    printDebugOnUpate();

    commandQueue.step();
}

bool MemoryController::WillAcceptTransaction()
{
    return transactionQueue.size() < getConfigParam(UINT, "TRANS_QUEUE_DEPTH");
}

// allows outside source to make request of memory system
bool MemoryController::addTransaction(Transaction* trans)
{
    if (WillAcceptTransaction())
    {
        parentMemorySystem->numOnTheFlyTransactions++;
        trans->timeAdded = currentClockCycle;
        transactionQueue.push_back(trans);
        return true;
    }
    else
    {
        return false;
    }
}

void MemoryController::resetStats()
{
    memoryContStats->resetStats();
}

// prints statistics at the end of an epoch or simulation
void MemoryController::printStats(bool finalStats)
{
    memoryContStats->printStats(finalStats, parentMemorySystem->systemID, currentClockCycle);
}

MemoryController::~MemoryController()
{
    // ERROR("MEMORY CONTROLLER DESTRUCTOR");
    // abort();
    for (size_t i = 0; i < pendingReadTransactions.size(); i++) delete pendingReadTransactions[i];
    for (size_t i = 0; i < returnTransaction.size(); i++) delete returnTransaction[i];
    delete memoryContStats;
}

// inserts a latency into the latency histogram
void MemoryControllerStats::insertHistogram(unsigned latencyValue, unsigned rank, unsigned bank)
{
    totalEpochLatency[SEQUENTIAL(rank, bank)] += latencyValue;
    // poor man's way to bin things.
    unsigned histogram_bin_size = getConfigParam(UINT, "HISTOGRAM_BIN_SIZE");
    latencies[(latencyValue / histogram_bin_size) * histogram_bin_size]++;
}

void MemoryControllerStats::printStats(bool finalStats, unsigned myChannel,
                                       uint64_t currentClockCycle)
{
    // if we are not at the end of the epoch, make sure to adjust for the actual number of
    // cycles elapsed
    uint64_t cyclesElapsed = (currentClockCycle % config.EPOCH_LENGTH == 0)
                                 ? config.EPOCH_LENGTH
                                 : currentClockCycle % config.EPOCH_LENGTH;
    unsigned bytesPerTransaction = (getConfigParam(UINT, "JEDEC_DATA_BUS_BITS") * config.BL) / 8;
    uint64_t totalBytesTransferred = totalTransactions * bytesPerTransaction;
    double secondsThisEpoch = (double)cyclesElapsed * config.tCK * 1E-9;

    // only per rank
    vector<double> backgroundPower = vector<double>(config.NUM_RANKS, 0.0);
    vector<double> burstPower = vector<double>(config.NUM_RANKS, 0.0);
    vector<double> refreshPower = vector<double>(config.NUM_RANKS, 0.0);
    vector<double> actprePower = vector<double>(config.NUM_RANKS, 0.0);
    vector<double> averagePower = vector<double>(config.NUM_RANKS, 0.0);
    vector<double> aluPIMPower = vector<double>(config.NUM_RANKS, 0.0);

    // per bank variables
    vector<double> averageLatency = vector<double>(config.NUM_RANKS * config.NUM_BANKS, 0.0);
    vector<double> bandwidth = vector<double>(config.NUM_RANKS * config.NUM_BANKS, 0.0);

    for (size_t i = 0; i < config.NUM_RANKS; i++)
    {
        for (size_t j = 0; j < config.NUM_BANKS; j++)
        {
            bandwidth[SEQUENTIAL(i, j)] = (((double)(totalReadsPerBank[SEQUENTIAL(i, j)] +
                                                     totalWritesPerBank[SEQUENTIAL(i, j)]) *
                                            (double)bytesPerTransaction) /
                                           (1024.0 * 1024.0 * 1024.0)) /
                                          secondsThisEpoch;
            averageLatency[SEQUENTIAL(i, j)] = ((float)totalEpochLatency[SEQUENTIAL(i, j)] /
                                                (float)(totalReadsPerBank[SEQUENTIAL(i, j)])) *
                                               config.tCK;
            totalBandwidth += bandwidth[SEQUENTIAL(i, j)];
            totalReadsPerRank[i] += totalReadsPerBank[SEQUENTIAL(i, j)];
            totalWritesPerRank[i] += totalWritesPerBank[SEQUENTIAL(i, j)];
            totalActivatesPerRank[i] += totalActivatesPerBank[SEQUENTIAL(i, j)];
        }
    }
    LOG_OUTPUT ? dramsimLog.setf(ios::fixed, ios::floatfield)
               : cout.setf(ios::fixed, ios::floatfield);

    PRINTC(PRINT_CHAN_STAT, " =======================================================");
    PRINTC(PRINT_CHAN_STAT, " ============== Printing Statistics [id:"
                                << parentMemorySystem->systemID << "]==============");
    PRINTNC(PRINT_CHAN_STAT, "   Total Return Transactions : " << totalTransactions);
    PRINTC(PRINT_CHAN_STAT, " (" << totalBytesTransferred << " bytes) aggregate average bandwidth "
                                 << totalBandwidth << "GB/s");
    PRINTC(PRINT_CHAN_STAT, "   Total Refreshes : " << totalRefreshes);

    double totalAggregateBandwidth = 0.0;
    for (size_t r = 0; r < config.NUM_RANKS; r++)
    {
        PRINTC(PRINT_CHAN_STAT, "      -Rank   " << r << " : ");
        PRINTNC(PRINT_CHAN_STAT, "        -Reads  : " << totalReadsPerRank[r]);
        PRINTC(PRINT_CHAN_STAT, " (" << totalReadsPerRank[r] * bytesPerTransaction << " bytes)");
        PRINTNC(PRINT_CHAN_STAT, "        -Writes : " << totalWritesPerRank[r]);
        PRINTC(PRINT_CHAN_STAT, " (" << totalWritesPerRank[r] * bytesPerTransaction << " bytes)");
        PRINTC(PRINT_CHAN_STAT, "        -Activates  : " << totalActivatesPerRank[r]);
        // PRINT( " ("<<totalReadsPerRank[r] * bytesPerTransaction<<" bytes)");

        for (size_t j = 0; j < config.NUM_BANKS; j++)
        {
            PRINTC(PRINT_CHAN_STAT, "        -Bandwidth / Latency  (Bank "
                                        << j << "): " << bandwidth[SEQUENTIAL(r, j)] << " GB/s\t\t"
                                        << averageLatency[SEQUENTIAL(r, j)] << " ns");
        }

        burstPower[r] = ((double)burstEnergy[r] / (double)(cyclesElapsed)) / 1000.0;  // (pw)
        actprePower[r] = ((double)actpreEnergy[r] / (double)(cyclesElapsed)) / 1000.0;
        aluPIMPower[r] = ((double)aluPIMEnergy[r] / (double)cyclesElapsed) / 1000.0;
        averagePower[r] = burstPower[r] + actprePower[r] + aluPIMPower[r];

        if ((*parentMemorySystem->ReportPower) != NULL)
            (*parentMemorySystem->ReportPower)(backgroundPower[r], burstPower[r], refreshPower[r],
                                               actprePower[r]);

        PRINTC(PRINT_CHAN_STAT, " == Power Data for Rank        " << r);
        PRINTC(PRINT_CHAN_STAT, "   Average Power (watts)     : " << averagePower[r]);
        PRINTC(PRINT_CHAN_STAT, "     -Act/Pre    (watts)     : " << actprePower[r]);
        PRINTC(PRINT_CHAN_STAT, "     -Burst      (watts)     : " << burstPower[r]);
        PRINTC(PRINT_CHAN_STAT, "     -AluPIM     (watts)     : " << aluPIMPower[r]);

        if (VIS_FILE_OUTPUT)
        {
            // write the vis file output
            csvOut << CSVWriter::IndexedName("ACT_PRE_Power", myChannel, r) << actprePower[r];
            csvOut << CSVWriter::IndexedName("Burst_Power", myChannel, r) << burstPower[r];
            double totalRankBandwidth = 0.0;
            for (size_t b = 0; b < config.NUM_BANKS; b++)
            {
                csvOut << CSVWriter::IndexedName("Bandwidth", myChannel, r, b)
                       << bandwidth[SEQUENTIAL(r, b)];
                totalRankBandwidth += bandwidth[SEQUENTIAL(r, b)];
                totalAggregateBandwidth += bandwidth[SEQUENTIAL(r, b)];
                csvOut << CSVWriter::IndexedName("Average_Latency", myChannel, r, b)
                       << averageLatency[SEQUENTIAL(r, b)];
            }
            csvOut << CSVWriter::IndexedName("Rank_Aggregate_Bandwidth", myChannel, r)
                   << totalRankBandwidth;
            csvOut << CSVWriter::IndexedName("Rank_Average_Bandwidth", myChannel, r)
                   << totalRankBandwidth / config.NUM_RANKS;
        }
    }

    if (VIS_FILE_OUTPUT)
    {
        csvOut << CSVWriter::IndexedName("Aggregate_Bandwidth", myChannel)
               << totalAggregateBandwidth;
        csvOut << CSVWriter::IndexedName("Average_Bandwidth", myChannel)
               << totalAggregateBandwidth / (config.NUM_RANKS * config.NUM_BANKS);
    }

    // only print the latency histogram at the end of the simulation since it
    // clogs the output too much to print every epoch
    if (finalStats)
    {
        PRINTC(PRINT_CHAN_STAT, " ---  Latency list (" << latencies.size() << ")");
        PRINTC(PRINT_CHAN_STAT, "       [lat] : #");
        if (VIS_FILE_OUTPUT)
            csvOut.getOutputStream() << "!!HISTOGRAM_DATA" << endl;

        map<unsigned, unsigned>::iterator it;
        for (it = latencies.begin(); it != latencies.end(); it++)
        {
            auto histogram_bin_size = getConfigParam(UINT, "HISTOGRAM_BIN_SIZE");
            PRINTC(PRINT_CHAN_STAT, "       [" << it->first << "-"
                                               << it->first + (histogram_bin_size - 1)
                                               << "] : " << it->second);
            if (VIS_FILE_OUTPUT)
                csvOut.getOutputStream() << it->first << "=" << it->second << endl;
        }
        if (currentClockCycle > 0 && currentClockCycle % config.EPOCH_LENGTH == 0)
        {
            PRINTC(PRINT_CHAN_STAT, " --- Grand Total Bank usage list");
            for (size_t i = 0; i < config.NUM_RANKS; i++)
            {
                PRINTC(PRINT_CHAN_STAT, "Rank " << i << ":");
                for (size_t j = 0; j < config.NUM_BANKS; j++)
                {
                    PRINTC(PRINT_CHAN_STAT,
                           "  b" << j << ": " << grandTotalBankAccesses[SEQUENTIAL(i, j)]);
                }
            }
        }
    }

    PRINTC(PRINT_CHAN_STAT, endl << " == Pending Transactions : " << pendingReadTransactions.size()
                                 << " (" << currentClockCycle << ")==");

    if (LOG_OUTPUT)
        dramsimLog.flush();

    // do in the  mprintstate
    // resetStats();
}

void MemoryControllerStats::resetStats()
{
    totalRefreshes = 0;
    totalBandwidth = 0;
    for (size_t i = 0; i < config.NUM_RANKS; i++)
    {
        for (size_t j = 0; j < config.NUM_BANKS; j++)
        {
            // XXX: this means the bank list won't be printed for partial epochs
            grandTotalBankAccesses[SEQUENTIAL(i, j)] +=
                (totalReadsPerBank[SEQUENTIAL(i, j)] + totalWritesPerBank[SEQUENTIAL(i, j)]);
            totalReadsPerBank[SEQUENTIAL(i, j)] = 0;
            totalWritesPerBank[SEQUENTIAL(i, j)] = 0;
            totalActivatesPerBank[SEQUENTIAL(i, j)] = 0;
            totalEpochLatency[SEQUENTIAL(i, j)] = 0;
        }
        burstEnergy[i] = 0;
        actpreEnergy[i] = 0;
        refreshEnergy[i] = 0;
        backgroundEnergy[i] = 0;
        aluPIMEnergy[i] = 0;
        totalReadsPerRank[i] = 0;
        totalWritesPerRank[i] = 0;
        totalActivatesPerRank[i] = 0;
    }
}
