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

#ifndef TRANSACTION_H
#define TRANSACTION_H

#include <functional>
#include <string>

#include "BusPacket.h"
#include "RequestClass.h"
#include "SystemConfiguration.h"

using std::ostream;

namespace DRAMSim
{
enum TransactionType
{
    DATA_READ,
    DATA_WRITE,
    RETURN_DATA
};

// Optional semantic information used by sparse-aware memory scheduling.  Normal
// callers leave this as NON_SPARSE and retain the original FIFO behaviour.
enum SparseRequestType
{
    NON_SPARSE,
    SPARSE_METADATA,
    SPARSE_INDEX,
    SPARSE_VALUE,
    SPARSE_VECTOR,
    SPARSE_OUTPUT
};

class Transaction
{
    Transaction();

  public:
    // fields
    TransactionType transactionType;
    uint64_t address;
    BurstType* data;
    uint64_t timeAdded;
    uint64_t timeReturned;
    std::string tag;
    // Optional device-owned completion; legacy transactions leave this empty.
    std::function<void()> onComplete;
    RequestClass requestClass;
    SparseRequestType sparseRequestType = NON_SPARSE;
    uint64_t sparseDependencyId = 0;

    friend ostream& operator<<(ostream& os, const Transaction& t);
    // functions
    Transaction(TransactionType transType, uint64_t addr, BurstType* dat,
                RequestClass requestClass = RequestClass::OTHER);
    Transaction(TransactionType transType, uint64_t addr, const std::string& str, BurstType* dat,
                RequestClass requestClass = RequestClass::OTHER);
    Transaction(const Transaction& t);

    void setSparseMetadata(SparseRequestType requestType, uint64_t dependencyId)
    {
        sparseRequestType = requestType;
        sparseDependencyId = dependencyId;
    }

    BusPacketType getBusPacketType()
    {
        if (!isAllowedRowBufferPolicy(rowBufferPolicy))
        {
            throw invalid_argument("Unknown row buffer policy");
        }
        switch (transactionType)
        {
            case DATA_READ:
                return READ;
            case DATA_WRITE:
                return WRITE;
            default:
                throw invalid_argument(
                    "This transaction type doesn't have a corresponding bus "
                    "packet type");
        }
    }

  private:
    RowBufferPolicy rowBufferPolicy;
    bool isAllowedRowBufferPolicy(const RowBufferPolicy& policy)
    {
        return (policy == OpenPage);
    }
};

}  // namespace DRAMSim

#endif
