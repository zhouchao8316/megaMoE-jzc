/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Two-Tier (Domain/Rail Deduplicated) + 8/4_f8 In-Kernel Execution Engine for MegaMoE on Atlas A2 (910B).
 *
 * Fuses inside a single persistent MC2 kernel:
 *   1. Local domain/remote-domain token deduplication & parallel prefix-sum indexing (zero host sync)
 *   2. Cross-domain Rail Dispatch (IEEE FP8 E4M3FN or BF16) + 1-burst metadata & atomic [MAGIC, m_in] flag
 *   3. Intra-domain HCCS MoePermutePrologue + Intra-domain AllGather(tokenPerExpert)
 *   4. Intra-domain HCCS DispatchExpertGroups overlapped per-expert with AIC Cube GMM1 -> SwiGLU -> GMM2 -> CombineV2
 *   5. Intra-domain 48-AIV TokenUnpermute -> domain-reduced proxy outputs
 *   6. Cross-domain Rail Combine (Signed FWHT + INT4-g128 / FP8 / BF16) overlapped with local yOut writeback
 */

#ifndef MEGA_MOE_TIER2_A2_HPP
#define MEGA_MOE_TIER2_A2_HPP

#include "kernel_operator.h"
#include "basic_api/kernel_operator_sys_var_intf.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "utils/const_args.hpp"
#include "utils/hccl_shmem.hpp"
#include "utils/layout3d.hpp"
#include "a2_routing_helpers.hpp"
#include "mega_moe_tiling_a2a3.h"
#include "mega_moe_tier2_codec.hpp"
#include "moe_permute_prologue/moe_permute_prologue.hpp"
#include "unpermute/mc2_mega_moe_moe_token_unpermute.h"

namespace Catlass::Gemm::Kernel::Tier2A2 {

using namespace AscendC;

#ifdef DTYPE_TOPK_WEIGHTS
using TopkWeightElem = DTYPE_TOPK_WEIGHTS;
#else
using TopkWeightElem = float;
#endif

// bisheng type-checks a non-dependent if constexpr branch. Keep the Adds/Cast
// choice dependent on a template parameter so only the matching overload is instantiated.
template <typename SrcT>
CATLASS_DEVICE inline void CopyTopkWeightsToFloat(LocalTensor<float>& dst, LocalTensor<SrcT>& src, uint32_t count)
{
    if constexpr (std::is_same_v<SrcT, float>) {
        AscendC::Adds(dst, src, 0.0f, count);
    } else {
        AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, count);
    }
}

constexpr uint32_t kRailFlagSlotI32 = 16U;   // 64B cache line per domain flag
constexpr uint32_t kRailFlagPayloadI32 = 8U; // 32B MTE block: [0]=MAGIC, [1]=rowCount
constexpr uint32_t kOutIdxSlotI32 = 8U;      // 32B per entry in local workspace railOutIdx

// Partition `totalTokens` across `coreNum` in multiples of 8 tokens so every core's
// `[tokStart * topK * 4B]` is guaranteed 32-byte MTE block-aligned for ANY topK >= 1!
CATLASS_DEVICE inline void SplitTokensAligned8(int64_t totalTokens, uint32_t coreIdx, uint32_t coreNum,
                                               int64_t& tokStart, int64_t& tokEnd)
{
    const int64_t blocks8 = (totalTokens + 7) / 8;
    const int64_t baseB = blocks8 / coreNum;
    const int64_t remB = blocks8 % coreNum;
    const bool extra = coreIdx < static_cast<uint32_t>(remB);
    const int64_t myBlocks = baseB + (extra ? 1 : 0);
    const int64_t startBlock = baseB * coreIdx + (extra ? static_cast<int64_t>(coreIdx) : remB);
    tokStart = startBlock * 8;
    if (tokStart > totalTokens) {
        tokStart = totalTokens;
    }
    tokEnd = tokStart + myBlocks * 8;
    if (tokEnd > totalTokens) {
        tokEnd = totalTokens;
    }
}

// Wait via 32B MTE2 DMA read until hdr[0] == FLAG_VALUE_MAGIC, returning m_rows = hdr[1] atomically.
template <class ArchTag>
CATLASS_DEVICE inline int32_t WaitRailHeaderFlag(Arch::Resource<ArchTag>& resource, __gm__ int32_t* flagAddr,
                                                 uint32_t ubByteOffset = 0U)
{
    constexpr uint32_t kPollCheckMask = 1024U - 1U;
    constexpr uint64_t kTimeoutCycles = 5ULL * 1000ULL * 1000ULL * 50ULL; // 5s @ 50 cycles/us
    const int64_t startCycle = AscendC::GetSystemCycle();
    uint32_t polls = 0U;

    LocalTensor<int32_t> pollUb = resource.ubBuf.template GetBufferByByte<int32_t>(ubByteOffset);
    GlobalTensor<int32_t> flagGm;
    flagGm.SetGlobalBuffer(flagAddr);

    while (true) {
        AscendC::DataCopy(pollUb, flagGm, kRailFlagPayloadI32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        if (pollUb.GetValue(0) == FLAG_VALUE_MAGIC) {
            return pollUb.GetValue(1);
        }
        if ((++polls & kPollCheckMask) == 0U &&
            static_cast<uint64_t>(AscendC::GetSystemCycle() - startCycle) >= kTimeoutCycles) {
            AscendC::Trap();
            return 0;
        }
    }
}

template <class ArchTag>
CATLASS_DEVICE inline void PublishRailHeaderAndOptionalRdma(
    Arch::Resource<ArchTag>& resource, HcclShmem<true>& shmem, __gm__ HcclAiRMAInfo* qpInfo, int32_t peerRank,
    uint32_t serverId, GM_ADDR localStageBase, GM_ADDR remoteBase, uint64_t rdmaPayloadBytes, GM_ADDR localFlagStageAddr,
    __gm__ int32_t* remoteFlagAddr, int32_t rowCount, uint32_t serverRankSize = SERVER_RANK_SIZE_A2)
{
    LocalTensor<int32_t> hdrUb = resource.ubBuf.template GetBufferByByte<int32_t>(0U);
    LocalTensor<uint64_t> rdmaUbLocal = resource.ubBuf.template GetBufferByByte<uint64_t>(UB_ALIGN);
    LocalTensor<uint32_t> rdmaUbHead = resource.ubBuf.template GetBufferByByte<uint32_t>(2U * UB_ALIGN);

    AscendC::Duplicate<int32_t>(hdrUb, 0, kRailFlagPayloadI32);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    hdrUb.SetValue(0, FLAG_VALUE_MAGIC);
    hdrUb.SetValue(1, rowCount);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

    const uint32_t effServerRankSize = (serverRankSize > 0U) ? serverRankSize : SERVER_RANK_SIZE_A2;
    const bool isCrossServer = (static_cast<uint32_t>(peerRank) / effServerRankSize) != serverId;
    if (!isCrossServer) {
        GlobalTensor<int32_t> remoteHdrGm;
        remoteHdrGm.SetGlobalBuffer(remoteFlagAddr);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(remoteHdrGm, hdrUb, kRailFlagPayloadI32);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        gm_dcci(reinterpret_cast<__gm__ uint8_t*>(remoteFlagAddr));
        return;
    }

    if (rowCount > 0 && rdmaPayloadBytes > 0U) {
        AIVRDMAPostSend(localStageBase, remoteBase, static_cast<uint64_t>(peerRank), rdmaPayloadBytes, qpInfo,
                        rdmaUbLocal, rdmaUbHead);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    GlobalTensor<int32_t> localFlagGm;
    localFlagGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(localFlagStageAddr));
    AscendC::DataCopy(localFlagGm, hdrUb, kRailFlagPayloadI32);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::PipeBarrier<PIPE_ALL>();
    AIVRDMAPostSend(localFlagStageAddr, reinterpret_cast<GM_ADDR>(remoteFlagAddr), static_cast<uint64_t>(peerRank),
                    kRailFlagPayloadI32 * sizeof(int32_t), qpInfo, rdmaUbLocal, rdmaUbHead);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Intra-domain barrier across ONLY `[domStart, domStart + domainSize)` using dedicated `offsetIntraSync`.
template <class ArchTag>
CATLASS_DEVICE inline void CrossRankSyncIntraDomain(Arch::Resource<ArchTag>& resource, HcclShmem<true>& shmem,
                                                    __gm__ HcclAiRMAInfo* qpInfo, int64_t offsetIntraSync,
                                                    int32_t rank, int32_t epWorldSize, int32_t domainSize,
                                                    uint32_t serverId, uint32_t coreIdx, uint32_t coreNum,
                                                    uint32_t serverRankSize = SERVER_RANK_SIZE_A2)
{
    const uint32_t effServerRankSize = (serverRankSize > 0U) ? serverRankSize : SERVER_RANK_SIZE_A2;
    const int32_t myDom = rank / domainSize;
    const int32_t domStart = myDom * domainSize;
    const int32_t domEnd = domStart + domainSize;

    __gm__ int64_t* syncCounter = reinterpret_cast<__gm__ int64_t*>(shmem() + offsetIntraSync);
    __gm__ int64_t* syncBase = syncCounter + static_cast<int64_t>(epWorldSize) * 8;
    gm_dcci(reinterpret_cast<__gm__ uint8_t*>(syncBase));
    const int64_t count = gm_load(syncBase) + 1;

    LocalTensor<int32_t> ctrUb = resource.ubBuf.template GetBufferByByte<int32_t>(0U);
    LocalTensor<uint64_t> rdmaUbLocal = ctrUb[UB_ALIGN / sizeof(int32_t)].template ReinterpretCast<uint64_t>();
    LocalTensor<uint32_t> rdmaUbHead = ctrUb[2 * UB_ALIGN / sizeof(int32_t)].template ReinterpretCast<uint32_t>();
    GlobalTensor<int32_t> gmStage;
    gmStage.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
        shmem.windowsOutAddr() + offsetIntraSync + static_cast<uint64_t>(rank) * 64ULL));

    for (int32_t idx = static_cast<int32_t>(coreIdx); idx < domainSize; idx += static_cast<int32_t>(coreNum)) {
        const int32_t peer = domStart + idx;
        __gm__ int64_t* remoteSlot =
            reinterpret_cast<__gm__ int64_t*>(shmem(offsetIntraSync, peer)) + static_cast<int64_t>(rank) * 8;
        if ((static_cast<uint32_t>(peer) / effServerRankSize) != serverId) {
            ctrUb.template ReinterpretCast<int64_t>().SetValue(0, count);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gmStage, ctrUb, 8);
            AscendC::PipeBarrier<PIPE_ALL>();
            AIVRDMAPostSend((GM_ADDR)gmStage.GetPhyAddr(), reinterpret_cast<GM_ADDR>(remoteSlot),
                            static_cast<uint64_t>(peer), 32U, qpInfo, rdmaUbLocal, rdmaUbHead);
        } else {
            gm_store(remoteSlot, count);
            gm_dcci(reinterpret_cast<__gm__ uint8_t*>(remoteSlot));
        }
    }

    for (int32_t idx = static_cast<int32_t>(coreIdx); idx < domainSize; idx += static_cast<int32_t>(coreNum)) {
        const int32_t peer = domStart + idx;
        gm_signal_wait_until_eq_for_barrier(syncCounter + static_cast<int64_t>(peer) * 8, count);
    }

    AscendC::SyncAll<true>();
    if (coreIdx == 0U) {
        gm_store(syncBase, count);
        gm_dcci(reinterpret_cast<__gm__ uint8_t*>(syncBase));
    }
    AscendC::SyncAll<true>();
}

// Intra-domain AllGather of `tokenPerExpert`: ONLY communicates with the `domainSize` peers in `myDom`.
template <class ArchTag, class PeerInfo>
CATLASS_DEVICE inline void CrossRankAllGatherIntraDomain(
    Arch::Resource<ArchTag>& resource, HcclShmem<true>& shmem, const PeerInfo& peermemInfo,
    Layout3D& tokenPerExpertLayout, GlobalTensor<int32_t>& tokenPerExpert,
    GlobalTensor<int32_t>& preSumBeforeRankForDispatch, GlobalTensor<int32_t>& preSumBeforeRankForCombine,
    __gm__ HcclAiRMAInfo* qpInfo, int64_t localTokenPerExpertOffset, int32_t rank, uint32_t coreIdx, uint32_t coreNum,
    uint32_t serverId, int32_t paddedExpertNumAligned, int32_t EP, int32_t expertPerRank, int32_t domainSize,
    uint32_t serverRankSize = SERVER_RANK_SIZE_A2)
{
    const uint32_t effServerRankSize = (serverRankSize > 0U) ? serverRankSize : SERVER_RANK_SIZE_A2;
    const int32_t myDom = rank / domainSize;
    const int32_t domStart = myDom * domainSize;
    const int32_t domEnd = domStart + domainSize;

    const uint32_t numPerCore = static_cast<uint32_t>(paddedExpertNumAligned);
    LocalTensor<int32_t> tmpBuffer = resource.ubBuf.template GetBufferByByte<int32_t>(0);
    LocalTensor<int32_t> prevSumBuf = tmpBuffer[numPerCore];
    const uint64_t ubOff = 2ULL * numPerCore * sizeof(uint32_t);
    LocalTensor<uint64_t> rdmaUbLocal = resource.ubBuf.template GetBufferByByte<uint64_t>(ubOff);
    LocalTensor<uint32_t> rdmaUbHead = resource.ubBuf.template GetBufferByByte<uint32_t>(ubOff + UB_ALIGN);
    LocalTensor<int32_t> flagUb = resource.ubBuf.template GetBufferByByte<int32_t>(ubOff + 2U * UB_ALIGN);

    using TType = Gemm::GemmType<int32_t, layout::RowMajor>;
    using CopyGmToUb = Epilogue::Tile::CopyGm2Ub<ArchTag, TType>;
    using CopyUbToGm = Epilogue::Tile::CopyUb2Gm<ArchTag, TType>;
    CopyGmToUb copyGmToUb;
    CopyUbToGm copyUbToGm;

    // Stage 1: Send ONLY to intra-domain peers [domStart, domEnd)
    for (int32_t idx = static_cast<int32_t>(coreIdx); idx < domainSize; idx += static_cast<int32_t>(coreNum)) {
        const int32_t dstEpIdx = domStart + idx;
        const uint32_t dstServerId = static_cast<uint32_t>(dstEpIdx) / effServerRankSize;
        GlobalTensor<int32_t> srcAddr;
        srcAddr.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shmem.windowsOutAddr() + localTokenPerExpertOffset));
        GlobalTensor<int32_t> dstAddr;
        dstAddr.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shmem(localTokenPerExpertOffset, dstEpIdx)));

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        copyGmToUb(tmpBuffer, srcAddr[0], layout::RowMajor{1, numPerCore}, layout::RowMajor{1, numPerCore});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);

        if (dstEpIdx == rank) {
            copyUbToGm(dstAddr, tmpBuffer, layout::RowMajor{1, numPerCore}, layout::RowMajor{1, numPerCore});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        } else if (dstServerId == serverId) {
            copyUbToGm(dstAddr, tmpBuffer, layout::RowMajor{1, numPerCore}, layout::RowMajor{1, numPerCore});
            AscendC::PipeBarrier<PIPE_ALL>();
            __gm__ int32_t* remoteAgFlag =
                reinterpret_cast<__gm__ int32_t*>(shmem(0, dstEpIdx) + peermemInfo.offsetAllgatherFlag) +
                rank * PeerInfo::kFlagSlotI32;
            gm_store(remoteAgFlag, FLAG_VALUE_MAGIC);
            gm_dcci(reinterpret_cast<__gm__ uint8_t*>(remoteAgFlag));
        } else {
            GlobalTensor<int32_t> localDstAddr;
            localDstAddr.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                shmem.windowsOutAddr() + peermemInfo.offsetPeerTokenPerExpert +
                tokenPerExpertLayout(dstEpIdx, 0, 0) * sizeof(int32_t)));
            copyUbToGm(localDstAddr, tmpBuffer, layout::RowMajor{1, numPerCore}, layout::RowMajor{1, numPerCore});
            AscendC::PipeBarrier<PIPE_ALL>();
            AIVRDMAPostSend((GM_ADDR)localDstAddr.GetPhyAddr(),
                            (GM_ADDR)dstAddr.GetPhyAddr(), static_cast<uint64_t>(dstEpIdx),
                            numPerCore * sizeof(int32_t), qpInfo, rdmaUbLocal, rdmaUbHead);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Duplicate<int32_t>(flagUb, 0, PeerInfo::kFlagPayloadI32);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            flagUb.SetValue(0, FLAG_VALUE_MAGIC);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            GlobalTensor<int32_t> localAgFlagGm;
            localAgFlagGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t*>(shmem.windowsOutAddr() + peermemInfo.offsetAllgatherFlag) +
                rank * PeerInfo::kFlagSlotI32);
            AscendC::DataCopy(localAgFlagGm, flagUb, PeerInfo::kFlagPayloadI32);
            AscendC::PipeBarrier<PIPE_ALL>();
            GM_ADDR remoteAgFlagAddr = reinterpret_cast<GM_ADDR>(
                reinterpret_cast<uintptr_t>(shmem(0, dstEpIdx)) + static_cast<uintptr_t>(peermemInfo.offsetAllgatherFlag) +
                static_cast<uintptr_t>(rank) * static_cast<uintptr_t>(PeerInfo::kFlagSlotI32 * sizeof(int32_t)));
            AIVRDMAPostSend((GM_ADDR)localAgFlagGm.GetPhyAddr(), remoteAgFlagAddr,
                            static_cast<uint64_t>(dstEpIdx), PeerInfo::kFlagPayloadI32 * sizeof(int32_t), qpInfo,
                            rdmaUbLocal, rdmaUbHead);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    // self-copy 与 self-read 不在同一 AIV，且 self 路径不写 flag。全体 AIV 在读计数前对齐。
    AscendC::SyncAll<true>();

    // Stage 2: Collect intra-domain peers & zero preSumCombine for cross-domain peers
    for (int32_t dstEpIdx = static_cast<int32_t>(coreIdx); dstEpIdx < EP; dstEpIdx += static_cast<int32_t>(coreNum)) {
        if (dstEpIdx < domStart || dstEpIdx >= domEnd) {
            // Non-local domain peers send 0 tokens directly at intra-domain stage
            AscendC::Duplicate<int32_t>(prevSumBuf, 0, AlignUp(expertPerRank, 8));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(preSumBeforeRankForCombine[dstEpIdx * expertPerRank], prevSumBuf,
                                 AscendC::DataCopyParams{1, static_cast<uint16_t>(expertPerRank * sizeof(int32_t)), 0, 0});
            continue;
        }
        if (dstEpIdx != rank) {
            __gm__ int32_t* flagAddr = reinterpret_cast<__gm__ int32_t*>(shmem() + peermemInfo.offsetAllgatherFlag) +
                                       dstEpIdx * PeerInfo::kFlagSlotI32;
            while (true) {
                gm_dcci(flagAddr);
                if (gm_load(flagAddr) == FLAG_VALUE_MAGIC) {
                    break;
                }
            }
        }
        AscendC::DataCopy(tmpBuffer, tokenPerExpert[tokenPerExpertLayout(dstEpIdx, 0, 0)], numPerCore);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        if (dstEpIdx == rank) {
            const uint32_t realExpertNum = static_cast<uint32_t>(EP * expertPerRank);
            for (uint32_t i = 0, currentSum = 0; i < realExpertNum; ++i) {
                prevSumBuf(i) = static_cast<int32_t>(currentSum);
                currentSum += static_cast<uint32_t>(tmpBuffer(i));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(preSumBeforeRankForDispatch, prevSumBuf,
                                 AscendC::DataCopyParams{1, static_cast<uint16_t>(realExpertNum * sizeof(int32_t)), 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
        for (int32_t i = 0, j = 0, prevSum = 0; i < (rank + 1) * expertPerRank; ++i) {
            if (i >= rank * expertPerRank) {
                prevSumBuf(j) = prevSum;
                ++j;
            }
            prevSum += tmpBuffer(i);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(preSumBeforeRankForCombine[dstEpIdx * expertPerRank], prevSumBuf,
                             AscendC::DataCopyParams{1, static_cast<uint16_t>(expertPerRank * sizeof(int32_t)), 0, 0});
    }

    AscendC::SyncAll<true>();
}

struct ChunkRouteState {
    int64_t localAlignedTokens = 0;
    int64_t totalPoolTokens = 0;
    int32_t mOut[MegaMoeConfig::TIER2_MAX_DOMAINS];
    int32_t mIn[MegaMoeConfig::TIER2_MAX_DOMAINS];
    int32_t poolDomOffset[MegaMoeConfig::TIER2_MAX_DOMAINS];
    // Combine header row count actually observed. -1 until WaitRailHeaderFlag returns.
    int32_t mRetComb[MegaMoeConfig::TIER2_MAX_DOMAINS];
};

#ifdef MEGAMOE_TIER2_DEBUG
// Scratch inside the 10MB reserved window head. Each value sits on its own cache line.
// [0]=combine bytes this rank wrote, [1]=dispatch bytes this rank wrote,
// [2]=combine bytes this rank consumed, [3]=dispatch bytes this rank consumed, [4]=out_idx[0].
constexpr int64_t kRailDbgBase = 8192;
constexpr int64_t kDbgCombSend = kRailDbgBase;
constexpr int64_t kDbgDispSend = kRailDbgBase + 4096;
constexpr int64_t kDbgCombRecv = kRailDbgBase + 8192;
constexpr int64_t kDbgDispRecv = kRailDbgBase + 12288;
constexpr int64_t kDbgIdx0 = kRailDbgBase + 16384;

template <class ArchTag>
CATLASS_DEVICE int32_t XorGm64(Arch::Resource<ArchTag>& resource, GM_ADDR addr)
{
    LocalTensor<int32_t> ub = resource.ubBuf.template GetBufferByByte<int32_t>(176U * 1024U);
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(addr));
    AscendC::DataCopy(ub, gm, 16);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    int32_t x = 0;
    for (uint32_t i = 0U; i < 16U; ++i) {
        x ^= ub.GetValue(i);
    }
    return x;
}

// Every used row, first and last cache line. Also the bytes just past the payload when blobBytes > 0.
template <class ArchTag>
CATLASS_DEVICE int32_t XorPayload(Arch::Resource<ArchTag>& resource, GM_ADDR base, int32_t rows, uint32_t rowBytes,
                                  GM_ADDR blob, int64_t blobBytes)
{
    if (rows <= 0 || rowBytes < 64U) {
        return 0;
    }
    int32_t x = 0;
    for (int32_t r = 0; r < rows; ++r) {
        GM_ADDR row = base + static_cast<uint64_t>(r) * rowBytes;
        x ^= XorGm64<ArchTag>(resource, row);
        if (rowBytes > 64U) {
            x ^= XorGm64<ArchTag>(resource, row + (rowBytes - 64U));
        }
    }
    if (blob != nullptr && blobBytes >= 64) {
        const int64_t n = blobBytes > 4096 ? 4096 : blobBytes;
        for (int64_t off = 0; off + 64 <= n; off += 64) {
            x ^= XorGm64<ArchTag>(resource, blob + off);
        }
    }
    return x;
}

CATLASS_DEVICE void StoreRailDbg(GM_ADDR win, int64_t offset, int32_t val)
{
    __gm__ int32_t* p = reinterpret_cast<__gm__ int32_t*>(win + offset);
    gm_store(p, val);
    gm_dcci(reinterpret_cast<__gm__ uint8_t*>(p));
}

CATLASS_DEVICE int32_t LoadRailDbg(GM_ADDR win, int64_t offset)
{
    __gm__ int32_t* p = reinterpret_cast<__gm__ int32_t*>(win + offset);
    gm_dcci(reinterpret_cast<__gm__ uint8_t*>(p));
    return gm_load(p);
}
#endif

// Read one line this core wrote so a later flag store cannot become visible on the peer first.
// The MTE3 barrier retires the store; the load does not return until that line is readable.
template <class ArchTag>
CATLASS_DEVICE void ReadbackOwnLastRow(Arch::Resource<ArchTag>& resource, GM_ADDR slot, uint32_t rows,
                                      uint32_t rowBytes, uint32_t coreIdx, uint32_t coreNum)
{
    if (slot == nullptr || rows == 0U || coreIdx >= rows || rowBytes < 32U) {
        return;
    }
    const uint32_t last = coreIdx + ((rows - 1U - coreIdx) / coreNum) * coreNum;
    LocalTensor<uint8_t> echo = resource.ubBuf.template GetBufferByByte<uint8_t>(180U * 1024U);
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(slot + static_cast<uint64_t>(last) * rowBytes);
    AscendC::PipeBarrier<PIPE_MTE3>();
    AscendC::DataCopy(echo, gm, 32);
    AscendC::PipeBarrier<PIPE_ALL>();
    (void)echo.GetValue(0);
}

struct CompactDispLayout {
    int64_t scaleOff;
    int64_t idsOff;
    int64_t probsOff;
    int64_t totalBytes;
};

CATLASS_DEVICE inline CompactDispLayout ComputeCompactDispLayout(
    int32_t m, uint32_t H, uint32_t metaColsAligned, bool lowBitDisp, bool isQuant)
{
    CompactDispLayout L{};
    if (m <= 0) {
        return L;
    }
    const int64_t rowBytes = lowBitDisp ? static_cast<int64_t>(H) : static_cast<int64_t>(H) * 2;
    const int64_t payBytes =
        MegaMoeConfig::AlignUpI64(static_cast<int64_t>(m) * rowBytes, MegaMoeConfig::TIER2_ALIGN_128);
    const int64_t scBytes = lowBitDisp ?
                                MegaMoeConfig::AlignUpI64(MegaMoeConfig::AlignUpI64(m, 16) * (isQuant ? 4 : 2),
                                                          MegaMoeConfig::TIER2_ALIGN_128) :
                                0;
    const int64_t idsBytes =
        MegaMoeConfig::AlignUpI64(static_cast<int64_t>(m) * metaColsAligned * 4, MegaMoeConfig::TIER2_ALIGN_128);
    L.scaleOff = payBytes;
    L.idsOff = payBytes + scBytes;
    L.probsOff = L.idsOff + idsBytes;
    L.totalBytes = L.probsOff + idsBytes;
    return L;
}

struct CompactCombLayout {
    int64_t scaleOff;
    int64_t totalBytes;
};

CATLASS_DEVICE inline CompactCombLayout ComputeCompactCombLayout(
    int32_t m, uint32_t H, int32_t domainSize, uint32_t baseAlg, bool isQuant)
{
    CompactCombLayout L{};
    if (m <= 0) {
        return L;
    }
    const bool rotInt4 = (baseAlg == MegaMoeConfig::COMM_ALG_TIER2_84F8);
    const bool lowBit8 = (baseAlg == MegaMoeConfig::COMM_ALG_TIER2_F8F8);
    int64_t rowBytes = static_cast<int64_t>(H) * 2;
    if (rotInt4) {
        rowBytes = (static_cast<int64_t>(H) + 1) / 2;
    } else if (lowBit8) {
        rowBytes = static_cast<int64_t>(H);
    } else if (baseAlg == MegaMoeConfig::COMM_ALG_TIER2_BF16_CARD) {
        rowBytes = static_cast<int64_t>(domainSize < 4 ? domainSize : 4) * static_cast<int64_t>(H) * 2;
    } else if (baseAlg == MegaMoeConfig::COMM_ALG_TIER2_BF16_FP32) {
        rowBytes = static_cast<int64_t>(H) * 4;
    }
    const int64_t payBytes =
        MegaMoeConfig::AlignUpI64(static_cast<int64_t>(m) * rowBytes, MegaMoeConfig::TIER2_ALIGN_128);
    int64_t scBytes = 0;
    if (rotInt4) {
        const int64_t i4ScCols = MegaMoeConfig::AlignUpI64((static_cast<int64_t>(H) + 127) / 128, 16);
        scBytes = MegaMoeConfig::AlignUpI64(static_cast<int64_t>(m) * i4ScCols * 2, MegaMoeConfig::TIER2_ALIGN_128);
    } else if (lowBit8) {
        scBytes = MegaMoeConfig::AlignUpI64(MegaMoeConfig::AlignUpI64(m, 16) * (isQuant ? 4 : 2),
                                            MegaMoeConfig::TIER2_ALIGN_128);
    }
    L.scaleOff = payBytes;
    L.totalBytes = payBytes + scBytes;
    return L;
}

template <class ArchTag>
CATLASS_DEVICE inline void BurstCopyStageToPeer(
    Arch::Resource<ArchTag>& resource, GM_ADDR localStageBase, GM_ADDR remoteSlotBase, int64_t totalBytes,
    uint32_t slowFactor, uint32_t coreIdx, uint32_t coreNum)
{
    if (totalBytes <= 0) {
        return;
    }
    constexpr uint32_t kBurstChunk = 16U * 1024U; // 16 KB contiguous MTE burst
    LocalTensor<uint8_t> ubBuf = resource.ubBuf.template GetBufferByByte<uint8_t>(0U);
    GlobalTensor<uint8_t> srcGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(localStageBase));
    GlobalTensor<uint8_t> dstGm;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(remoteSlotBase));

    const uint64_t numChunks = (static_cast<uint64_t>(totalBytes) + kBurstChunk - 1ULL) / kBurstChunk;
    uint64_t lastOff = 0ULL;
    bool wroteAny = false;
    for (uint64_t c = coreIdx; c < numChunks; c += coreNum) {
        const uint64_t off = c * kBurstChunk;
        const uint32_t len = (off + kBurstChunk <= static_cast<uint64_t>(totalBytes)) ?
                                 kBurstChunk :
                                 static_cast<uint32_t>(static_cast<uint64_t>(totalBytes) - off);
        AscendC::DataCopy(ubBuf, srcGm[off], len);
        AscendC::PipeBarrier<PIPE_ALL>();
        Tier2Codec::WriteGmWithSlowdown(dstGm, off, ubBuf, len, slowFactor);
        AscendC::PipeBarrier<PIPE_ALL>();
        lastOff = off;
        wroteAny = true;
    }
    if (wroteAny) {
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::DataCopy(ubBuf, dstGm[lastOff], 32);
        AscendC::PipeBarrier<PIPE_ALL>();
        (void)ubBuf.GetValue(0);
    }
}

// Full Stage 1: Deduplicated Rail Dispatch + Pool Assembly -> produces `poolX`, `poolTopkIds`, `poolProbs` & `state`.
template <class ArchTag, class Params, bool IsQuant = false>
CATLASS_DEVICE inline void RunTier2RailDispatch(
    Arch::Resource<ArchTag>& resource, HcclShmem<true>& shmem, __gm__ HcclAiRMAInfo* qpInfo, const Params& params,
    const MegaMoeConfig::Tier2PeermemLayout& t2Peer, const MegaMoeConfig::Tier2WorkspaceLayout& t2Ws,
    int64_t chunkTokens, int64_t tokenBase, int32_t rank, uint32_t serverId, uint32_t coreIdx, uint32_t coreNum,
    ChunkRouteState& state)
{
    const uint32_t H = params.problemShape.k();
    const int32_t topK = static_cast<int32_t>(params.topK);
    const int32_t EP = params.EP;
    const int32_t domainSize = static_cast<int32_t>(params.domainSize);
    const int32_t numDomains = EP / domainSize;
    const int32_t myDom = rank / domainSize;
    const int32_t myLane = rank % domainSize;
    const int32_t domExpertSpan = domainSize * params.expertPerRank;
    const int32_t totalExperts = EP * params.expertPerRank;
    const uint32_t metaColsAligned = static_cast<uint32_t>(AlignUp(topK, 8));
    const uint32_t alignedDom = static_cast<uint32_t>(AlignUp(numDomains, 8));
    const uint32_t slowFactor = params.crossDomainFactor > 0U ? params.crossDomainFactor : 1U;
    const uint32_t serverRankSize = (params.serverRankSize > 0U) ? params.serverRankSize : SERVER_RANK_SIZE_A2;
    const uint32_t baseAlg = MegaMoeConfig::BaseCommAlgCode(params.commAlgCode);
    const bool forcePathB = MegaMoeConfig::HasPathBStagedFlag(params.commAlgCode);
    const bool useLowBitDisp = (baseAlg == MegaMoeConfig::COMM_ALG_TIER2_84F8 ||
                                baseAlg == MegaMoeConfig::COMM_ALG_TIER2_F8F8);

    GlobalTensor<bfloat16_t> gmX;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<GM_ADDR>(params.ptrA) +
                                                             tokenBase * H * sizeof(bfloat16_t)));
    GlobalTensor<int32_t> gmTopkIds;
    gmTopkIds.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t*>(reinterpret_cast<GM_ADDR>(params.expertIdx) + tokenBase * topK * sizeof(int32_t)));
    GlobalTensor<TopkWeightElem> gmTopkWeights;
    gmTopkWeights.SetGlobalBuffer(reinterpret_cast<__gm__ TopkWeightElem*>(
        reinterpret_cast<GM_ADDR>(params.probs) + tokenBase * topK * sizeof(TopkWeightElem)));
    const bool hasMask = (params.ptrXActiveMask != nullptr);
    GlobalTensor<bool> gmActiveMask;
    if (hasMask) {
        gmActiveMask.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(params.ptrXActiveMask + tokenBase));
    }

    GlobalTensor<bfloat16_t> gmPoolX;
    gmPoolX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.ptrWorkspace + t2Ws.offsetPoolX));
    GlobalTensor<int32_t> gmPoolIds;
    gmPoolIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.ptrWorkspace + t2Ws.offsetPoolTopkIds));
    GlobalTensor<float> gmPoolProbs;
    gmPoolProbs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.ptrWorkspace + t2Ws.offsetPoolProbs));
    GlobalTensor<int32_t> gmCoreCounts;
    gmCoreCounts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.ptrWorkspace + t2Ws.offsetRailCoreCounts));

    // ---- Step 1a: Local scan, populate local slice of Pool, and count deduplicated remote-domain hits ----
    int64_t tokStart = 0;
    int64_t tokEnd = 0;
    SplitTokensAligned8(chunkTokens, coreIdx, coreNum, tokStart, tokEnd);
    const int64_t myToks = tokEnd - tokStart;

    {
        uint32_t ubOff = 0U;
        LocalTensor<int32_t> ubDomCnt = resource.ubBuf.template GetBufferByByte<int32_t>(ubOff);
        ubOff += alignedDom * sizeof(int32_t);
        const uint32_t maxTokPerCore = 64U; // ceil(1024 / 48) aligned to 8 <= 32
        const uint32_t metaSliceElems = AlignUp(maxTokPerCore * static_cast<uint32_t>(topK), 8U);
        LocalTensor<int32_t> ubIds = resource.ubBuf.template GetBufferByByte<int32_t>(ubOff);
        ubOff += metaSliceElems * sizeof(int32_t);
        LocalTensor<int32_t> ubOutIds = resource.ubBuf.template GetBufferByByte<int32_t>(ubOff);
        ubOff += metaSliceElems * sizeof(int32_t);
        LocalTensor<float> ubProbsF = resource.ubBuf.template GetBufferByByte<float>(ubOff);
        ubOff += metaSliceElems * sizeof(float);
        LocalTensor<float> ubOutProbsF = resource.ubBuf.template GetBufferByByte<float>(ubOff);
        ubOff += metaSliceElems * sizeof(float);
        LocalTensor<TopkWeightElem> ubProbsRaw = resource.ubBuf.template GetBufferByByte<TopkWeightElem>(ubOff);
        ubOff += AlignUp(metaSliceElems * static_cast<uint32_t>(sizeof(TopkWeightElem)), 32U);
        LocalTensor<bfloat16_t> ubRowX = resource.ubBuf.template GetBufferByByte<bfloat16_t>(ubOff);

        AscendC::Duplicate<int32_t>(ubDomCnt, 0, alignedDom);
        AscendC::PipeBarrier<PIPE_ALL>();

        if (myToks > 0) {
            const uint32_t elemK = static_cast<uint32_t>(myToks * topK);
            AscendC::DataCopyPad(ubIds, gmTopkIds[tokStart * topK],
                                 {1, static_cast<uint32_t>(elemK * sizeof(int32_t)), 0, 0, 0}, {});
            AscendC::DataCopyPad(ubProbsRaw, gmTopkWeights[tokStart * topK],
                                 {1, static_cast<uint32_t>(elemK * sizeof(TopkWeightElem)), 0, 0, 0}, {});
            AscendC::PipeBarrier<PIPE_ALL>();
            CopyTopkWeightsToFloat<TopkWeightElem>(ubProbsF, ubProbsRaw, AlignUp(elemK, 8U));
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int64_t lt = 0; lt < myToks; ++lt) {
                const int64_t gTok = tokStart + lt;
                AscendC::DataCopy(ubRowX, gmX[gTok * H], H);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(gmPoolX[gTok * H], ubRowX, H);
                AscendC::PipeBarrier<PIPE_ALL>();

                const bool active = !hasMask || gmActiveMask.GetValue(gTok);
                uint64_t hitMask = 0ULL;
                for (int32_t k = 0; k < topK; ++k) {
                    const int32_t idx = static_cast<int32_t>(lt) * topK + k;
                    const int32_t e = ubIds.GetValue(idx);
                    const float w = ubProbsF.GetValue(idx);
                    if (active && e >= 0 && e < totalExperts) {
                        const int32_t d = e / domExpertSpan;
                        if (d == myDom) {
                            ubOutIds.SetValue(idx, e);
                            ubOutProbsF.SetValue(idx, w);
                        } else {
                            ubOutIds.SetValue(idx, -1);
                            ubOutProbsF.SetValue(idx, 0.0f);
                            hitMask |= (1ULL << static_cast<uint32_t>(d));
                        }
                    } else {
                        ubOutIds.SetValue(idx, -1);
                        ubOutProbsF.SetValue(idx, 0.0f);
                    }
                }
                while (hitMask != 0ULL) {
                    uint32_t d = 0U;
                    uint64_t tmp = hitMask;
                    while ((tmp & 1ULL) == 0ULL) {
                        tmp >>= 1U;
                        ++d;
                    }
                    ubDomCnt.SetValue(d, ubDomCnt.GetValue(d) + 1);
                    hitMask &= (hitMask - 1ULL);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(gmPoolIds[tokStart * topK], ubOutIds,
                                 {1, static_cast<uint32_t>(elemK * sizeof(int32_t)), 0, 0, 0});
            AscendC::DataCopyPad(gmPoolProbs[tokStart * topK], ubOutProbsF,
                                 {1, static_cast<uint32_t>(elemK * sizeof(float)), 0, 0, 0});
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // Pad [chunkTokens, AlignUp(chunkTokens, 8)) with -1 ids / 0.0f probs so next domain starts 8-row aligned
        state.localAlignedTokens = MegaMoeConfig::AlignUpI64(chunkTokens, 8);
        if (coreIdx == coreNum - 1U && state.localAlignedTokens > chunkTokens) {
            const uint32_t padRows = static_cast<uint32_t>(state.localAlignedTokens - chunkTokens);
            const uint32_t padElems = padRows * static_cast<uint32_t>(topK);
            for (uint32_t i = 0U; i < padElems; ++i) {
                ubOutIds.SetValue(i, -1);
                ubOutProbsF.SetValue(i, 0.0f);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(gmPoolIds[chunkTokens * topK], ubOutIds,
                                 {1, static_cast<uint32_t>(padElems * sizeof(int32_t)), 0, 0, 0});
            AscendC::DataCopyPad(gmPoolProbs[chunkTokens * topK], ubOutProbsF,
                                 {1, static_cast<uint32_t>(padElems * sizeof(float)), 0, 0, 0});
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        AscendC::DataCopy(gmCoreCounts[coreIdx * alignedDom], ubDomCnt, alignedDom);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#ifdef MEGAMOE_TIER2_DEBUG
    if (coreIdx == 0U) {
        for (int32_t d = 0; d < numDomains; ++d) {
            StoreRailDbg(shmem(), kDbgCombSend + static_cast<int64_t>(d) * 64, 0);
            StoreRailDbg(shmem(), kDbgDispSend + static_cast<int64_t>(d) * 64, 0);
            StoreRailDbg(shmem(), kDbgCombRecv + static_cast<int64_t>(d) * 64, 0);
            StoreRailDbg(shmem(), kDbgDispRecv + static_cast<int64_t>(d) * 64, 0);
            StoreRailDbg(shmem(), kDbgIdx0 + static_cast<int64_t>(d) * 64, 0);
        }
    }
#endif
    AscendC::SyncAll<true>();

    // ---- Step 1b: Prefix sum across cores + write deduplicated `railOutIdx` & remote metadata ----
    int32_t myDomPrefix[MegaMoeConfig::TIER2_MAX_DOMAINS];
    {
        uint32_t ubOff = 0U;
        const uint32_t allCntElems = coreNum * alignedDom;
        LocalTensor<int32_t> ubAllCnt = resource.ubBuf.template GetBufferByByte<int32_t>(ubOff);
        ubOff += AlignUp(allCntElems * static_cast<uint32_t>(sizeof(int32_t)), 32U);
        const uint32_t maxTokPerCore = 64U;
        const uint32_t metaSliceElems = AlignUp(maxTokPerCore * static_cast<uint32_t>(topK), 8U);
        LocalTensor<int32_t> ubIds = resource.ubBuf.template GetBufferByByte<int32_t>(ubOff);
        ubOff += metaSliceElems * sizeof(int32_t);
        LocalTensor<float> ubProbsF = resource.ubBuf.template GetBufferByByte<float>(ubOff);
        ubOff += metaSliceElems * sizeof(float);
        LocalTensor<TopkWeightElem> ubProbsRaw = resource.ubBuf.template GetBufferByByte<TopkWeightElem>(ubOff);
        ubOff += AlignUp(metaSliceElems * static_cast<uint32_t>(sizeof(TopkWeightElem)), 32U);
        LocalTensor<int32_t> ubMetaIdsRow = resource.ubBuf.template GetBufferByByte<int32_t>(ubOff);
        ubOff += metaColsAligned * sizeof(int32_t);
        LocalTensor<float> ubMetaProbsRow = resource.ubBuf.template GetBufferByByte<float>(ubOff);
        ubOff += metaColsAligned * sizeof(float);
        LocalTensor<int32_t> ubOutIdxSlot = resource.ubBuf.template GetBufferByByte<int32_t>(ubOff);

        AscendC::DataCopy(ubAllCnt, gmCoreCounts, allCntElems);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t d = 0; d < numDomains; ++d) {
            int32_t pre = 0;
            int32_t tot = 0;
            for (uint32_t c = 0U; c < coreNum; ++c) {
                const int32_t v = ubAllCnt.GetValue(c * alignedDom + static_cast<uint32_t>(d));
                if (c < coreIdx) {
                    pre += v;
                }
                tot += v;
            }
            myDomPrefix[d] = pre;
            state.mOut[d] = tot;
        }

        if (myToks > 0) {
            const uint32_t elemK = static_cast<uint32_t>(myToks * topK);
            AscendC::DataCopyPad(ubIds, gmTopkIds[tokStart * topK],
                                 {1, static_cast<uint32_t>(elemK * sizeof(int32_t)), 0, 0, 0}, {});
            AscendC::DataCopyPad(ubProbsRaw, gmTopkWeights[tokStart * topK],
                                 {1, static_cast<uint32_t>(elemK * sizeof(TopkWeightElem)), 0, 0, 0}, {});
            AscendC::PipeBarrier<PIPE_ALL>();
            CopyTopkWeightsToFloat<TopkWeightElem>(ubProbsF, ubProbsRaw, AlignUp(elemK, 8U));
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::Duplicate<int32_t>(ubOutIdxSlot, 0, kOutIdxSlotI32);
            AscendC::PipeBarrier<PIPE_ALL>();

            const int64_t outIdxDomStrideBytes =
                MegaMoeConfig::AlignUpI64(t2Peer.effChunkTokens * kOutIdxSlotI32 * 4, MegaMoeConfig::TIER2_ALIGN_512);

            for (int64_t lt = 0; lt < myToks; ++lt) {
                const int64_t gTok = tokStart + lt;
                if (hasMask && !gmActiveMask.GetValue(gTok)) {
                    continue;
                }
                uint64_t hitMask = 0ULL;
                for (int32_t k = 0; k < topK; ++k) {
                    const int32_t e = ubIds.GetValue(static_cast<int32_t>(lt) * topK + k);
                    if (e >= 0 && e < totalExperts) {
                        const int32_t d = e / domExpertSpan;
                        if (d != myDom) {
                            hitMask |= (1ULL << static_cast<uint32_t>(d));
                        }
                    }
                }
                while (hitMask != 0ULL) {
                    uint32_t d = 0U;
                    uint64_t tmp = hitMask;
                    while ((tmp & 1ULL) == 0ULL) {
                        tmp >>= 1U;
                        ++d;
                    }
                    const int32_t pos = myDomPrefix[d]++;
                    // 1) Record local token index in 32B-aligned workspace slot
                    ubOutIdxSlot.SetValue(0, static_cast<int32_t>(gTok));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    GlobalTensor<int32_t> gmOutIdxDom;
                    gmOutIdxDom.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                        params.ptrWorkspace + t2Ws.offsetRailOutIdx + static_cast<int64_t>(d) * outIdxDomStrideBytes));
                    AscendC::DataCopy(gmOutIdxDom[static_cast<uint64_t>(pos) * kOutIdxSlotI32], ubOutIdxSlot,
                                      kOutIdxSlotI32);

                    // 2) Build & write 32B-aligned per-row remote metadata [metaColsAligned]
                    for (uint32_t c = 0U; c < metaColsAligned; ++c) {
                        if (c < static_cast<uint32_t>(topK)) {
                            const int32_t idx = static_cast<int32_t>(lt) * topK + static_cast<int32_t>(c);
                            const int32_t e = ubIds.GetValue(idx);
                            if (e >= 0 && e < totalExperts && (e / domExpertSpan) == static_cast<int32_t>(d)) {
                                ubMetaIdsRow.SetValue(c, e);
                                ubMetaProbsRow.SetValue(c, ubProbsF.GetValue(idx));
                            } else {
                                ubMetaIdsRow.SetValue(c, -1);
                                ubMetaProbsRow.SetValue(c, 0.0f);
                            }
                        } else {
                            ubMetaIdsRow.SetValue(c, -1);
                            ubMetaProbsRow.SetValue(c, 0.0f);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();

                    const int32_t peerRank = static_cast<int32_t>(d) * domainSize + myLane;
                    const bool isCrossServer = (static_cast<uint32_t>(peerRank) / serverRankSize) != serverId;
                    const bool usePathB = isCrossServer || forcePathB;
                    GM_ADDR dstSlotBase =
                        usePathB ?
                            (shmem.windowsOutAddr() + t2Peer.offsetWinOutRailDispStage +
                             static_cast<int64_t>(d) * t2Peer.dispSlotBytes) :
                            shmem(t2Peer.offsetRailDispBuf + static_cast<int64_t>(myDom) * t2Peer.dispSlotBytes,
                                  peerRank);
                    const uint32_t metaRep = usePathB ? 1U : slowFactor;
                    int64_t idsOff = t2Peer.dispPayloadBytes + t2Peer.dispScaleBytes;
                    int64_t probsOff = idsOff + t2Peer.dispIdsBytes;
                    if (usePathB) {
                        const auto cLay =
                            ComputeCompactDispLayout(state.mOut[d], H, metaColsAligned, useLowBitDisp, IsQuant);
                        idsOff = cLay.idsOff;
                        probsOff = cLay.probsOff;
                    }

                    GlobalTensor<int32_t> dstIdsGm;
                    dstIdsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dstSlotBase + idsOff));
                    GlobalTensor<float> dstProbsGm;
                    dstProbsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstSlotBase + probsOff));

                    Tier2Codec::WriteGmWithSlowdown(dstIdsGm, static_cast<uint64_t>(pos) * metaColsAligned,
                                                    ubMetaIdsRow, metaColsAligned, metaRep);
                    Tier2Codec::WriteGmWithSlowdown(dstProbsGm, static_cast<uint64_t>(pos) * metaColsAligned,
                                                    ubMetaProbsRow, metaColsAligned, metaRep);
                    AscendC::PipeBarrier<PIPE_ALL>();

                    hitMask &= (hitMask - 1ULL);
                }
            }
        }
    }
    AscendC::SyncAll<true>();

    // ---- Step 1c: Parallel 48-AIV Rail Dispatch Payload Encode & Publish ----
    {
        Tier2Codec::CodecUbWorkspace codecWs;
        codecWs.Init(resource, H);
        // 16-int32 row index buffer placed right after codecWs (~158 KB max at H=8192)
        LocalTensor<int32_t> ubChunkRowIdx =
            resource.ubBuf.template GetBufferByByte<int32_t>(160U * 1024U);
        LocalTensor<int32_t> ubSlotRead =
            resource.ubBuf.template GetBufferByByte<int32_t>(160U * 1024U + 64U);

        const int64_t outIdxDomStrideBytes =
            MegaMoeConfig::AlignUpI64(t2Peer.effChunkTokens * kOutIdxSlotI32 * 4, MegaMoeConfig::TIER2_ALIGN_512);

        for (int32_t d = 0; d < numDomains; ++d) {
            if (d == myDom) {
                continue;
            }
            const int32_t mOut = state.mOut[d];
            const int32_t peerRank = d * domainSize + myLane;
            const bool isCrossServer = (static_cast<uint32_t>(peerRank) / serverRankSize) != serverId;
            const bool usePathB = isCrossServer || forcePathB;
            GM_ADDR dstSlotBase =
                usePathB ?
                    (shmem.windowsOutAddr() + t2Peer.offsetWinOutRailDispStage +
                     static_cast<int64_t>(d) * t2Peer.dispSlotBytes) :
                    shmem(t2Peer.offsetRailDispBuf + static_cast<int64_t>(myDom) * t2Peer.dispSlotBytes, peerRank);
            const uint32_t payRep = usePathB ? 1U : slowFactor;
            const int64_t scaleOff = usePathB ?
                                         ComputeCompactDispLayout(mOut, H, metaColsAligned, useLowBitDisp, IsQuant).scaleOff :
                                         t2Peer.dispPayloadBytes;

            GlobalTensor<int32_t> gmOutIdxDom;
            gmOutIdxDom.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                params.ptrWorkspace + t2Ws.offsetRailOutIdx + static_cast<int64_t>(d) * outIdxDomStrideBytes));

            if (mOut > 0) {
                if (useLowBitDisp) {
                    if constexpr (IsQuant) {
                        GlobalTensor<int8_t> dstInt8Gm;
                        dstInt8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstSlotBase));
                        GlobalTensor<float> dstScaleGm;
                        dstScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstSlotBase + scaleOff));

                        const uint32_t numChunks8 = (static_cast<uint32_t>(mOut) + 7U) / 8U;
                        for (uint32_t c = coreIdx; c < numChunks8; c += coreNum) {
                            const uint32_t rStart = c * 8U;
                            const uint32_t rEnd = (rStart + 8U < static_cast<uint32_t>(mOut)) ?
                                                      (rStart + 8U) :
                                                      static_cast<uint32_t>(mOut);
                            for (uint32_t r = rStart; r < rEnd; ++r) {
                                AscendC::DataCopy(ubSlotRead, gmOutIdxDom[static_cast<uint64_t>(r) * kOutIdxSlotI32],
                                                  kOutIdxSlotI32);
                                AscendC::PipeBarrier<PIPE_ALL>();
                                ubChunkRowIdx.SetValue(r - rStart, ubSlotRead.GetValue(0));
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                            Tier2Codec::EncodeInt8Chunk8AndSend(gmX, ubChunkRowIdx, rStart, rEnd, H, dstInt8Gm,
                                                                dstScaleGm, codecWs, payRep, false);
                        }
                    } else {
                        GlobalTensor<uint8_t> dstFp8Gm;
                        dstFp8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dstSlotBase));
                        GlobalTensor<half> dstScaleGm;
                        dstScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dstSlotBase + scaleOff));

                        const uint32_t numChunks16 = (static_cast<uint32_t>(mOut) + 15U) / 16U;
                        for (uint32_t c = coreIdx; c < numChunks16; c += coreNum) {
                            const uint32_t rStart = c * 16U;
                            const uint32_t rEnd = (rStart + 16U < static_cast<uint32_t>(mOut)) ?
                                                      (rStart + 16U) :
                                                      static_cast<uint32_t>(mOut);
                            for (uint32_t r = rStart; r < rEnd; ++r) {
                                AscendC::DataCopy(ubSlotRead, gmOutIdxDom[static_cast<uint64_t>(r) * kOutIdxSlotI32],
                                                  kOutIdxSlotI32);
                                AscendC::PipeBarrier<PIPE_ALL>();
                                ubChunkRowIdx.SetValue(r - rStart, ubSlotRead.GetValue(0));
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                            Tier2Codec::EncodeFp8Chunk16AndSend(gmX, ubChunkRowIdx, rStart, rEnd, H, dstFp8Gm,
                                                                dstScaleGm, codecWs, payRep, false);
                        }
                    }
                } else {
                    GlobalTensor<bfloat16_t> dstBf16Gm;
                    dstBf16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstSlotBase));
                    for (uint32_t r = coreIdx; r < static_cast<uint32_t>(mOut); r += coreNum) {
                        AscendC::DataCopy(ubSlotRead, gmOutIdxDom[static_cast<uint64_t>(r) * kOutIdxSlotI32],
                                          kOutIdxSlotI32);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint32_t srcTok = static_cast<uint32_t>(ubSlotRead.GetValue(0));
                        AscendC::DataCopy(codecWs.ubBf16, gmX[static_cast<uint64_t>(srcTok) * H], H);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        Tier2Codec::WriteGmWithSlowdown(dstBf16Gm, static_cast<uint64_t>(r) * H, codecWs.ubBf16, H,
                                                        payRep);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
            }
            if (!usePathB) {
                const uint32_t rowBytes = useLowBitDisp ? H : H * static_cast<uint32_t>(sizeof(bfloat16_t));
                ReadbackOwnLastRow<ArchTag>(resource, dstSlotBase, static_cast<uint32_t>(mOut), rowBytes, coreIdx,
                                            coreNum);
            }
        }
    }
    bool hasAnyMOut = false;
    for (int32_t d = 0; d < numDomains; ++d) {
        if (d != myDom && state.mOut[d] > 0) {
            hasAnyMOut = true;
            break;
        }
    }
    // Ensure ALL 48 AIV cores have committed outbound Rail payloads & metadata before Path-B burst / header publish!
    if (hasAnyMOut) {
        AscendC::SyncAll<true>();
    }

    // Path-B single-server staged burst transfer (:rdma / :pathb): 48-core parallel contiguous DMA of exact packet
    if (forcePathB && hasAnyMOut) {
        for (int32_t d = 0; d < numDomains; ++d) {
            if (d == myDom || state.mOut[d] <= 0) {
                continue;
            }
            const int32_t peerRank = d * domainSize + myLane;
            const bool isCrossServer = (static_cast<uint32_t>(peerRank) / serverRankSize) != serverId;
            if (!isCrossServer) {
                const auto cLay =
                    ComputeCompactDispLayout(state.mOut[d], H, metaColsAligned, useLowBitDisp, IsQuant);
                GM_ADDR localStageBase = shmem.windowsOutAddr() + t2Peer.offsetWinOutRailDispStage +
                                         static_cast<int64_t>(d) * t2Peer.dispSlotBytes;
                GM_ADDR remoteSlotBase =
                    shmem(t2Peer.offsetRailDispBuf + static_cast<int64_t>(myDom) * t2Peer.dispSlotBytes, peerRank);
                BurstCopyStageToPeer<ArchTag>(resource, localStageBase, remoteSlotBase, cLay.totalBytes, slowFactor,
                                              coreIdx, coreNum);
            }
        }
        AscendC::SyncAll<true>();
    }

    for (int32_t d = static_cast<int32_t>(coreIdx); d < numDomains; d += static_cast<int32_t>(coreNum)) {
        if (d == myDom) {
            continue;
        }
        const int32_t peerRank = d * domainSize + myLane;
        GM_ADDR localStageBase =
            shmem.windowsOutAddr() + t2Peer.offsetWinOutRailDispStage + static_cast<int64_t>(d) * t2Peer.dispSlotBytes;
        GM_ADDR remoteSlotBase =
            shmem(t2Peer.offsetRailDispBuf + static_cast<int64_t>(myDom) * t2Peer.dispSlotBytes, peerRank);
        GM_ADDR localFlagStage =
            shmem.windowsOutAddr() + t2Peer.offsetWinOutRailFlagStage + static_cast<int64_t>(d) * 64LL;
        __gm__ int32_t* remoteFlagAddr =
            reinterpret_cast<__gm__ int32_t*>(shmem(t2Peer.offsetRailDispFlag + static_cast<int64_t>(myDom) * 64LL,
                                                    peerRank));
        const auto cLay = ComputeCompactDispLayout(state.mOut[d], H, metaColsAligned, useLowBitDisp, IsQuant);
        PublishRailHeaderAndOptionalRdma(resource, shmem, qpInfo, peerRank, serverId, localStageBase, remoteSlotBase,
                                         static_cast<uint64_t>(cLay.totalBytes), localFlagStage, remoteFlagAddr,
                                         state.mOut[d], serverRankSize);
    }

    // ---- Step 1d: Wait Incoming Rail Dispatch & Parallel 48-AIV Unpack into Pool ----
    int64_t curPoolRows = state.localAlignedTokens;
    for (int32_t srcDom = 0; srcDom < numDomains; ++srcDom) {
        if (srcDom == myDom) {
            state.mIn[srcDom] = 0;
            state.poolDomOffset[srcDom] = 0;
            continue;
        }
        __gm__ int32_t* localHdrAddr =
            reinterpret_cast<__gm__ int32_t*>(shmem() + t2Peer.offsetRailDispFlag + static_cast<int64_t>(srcDom) * 64LL);
        const int32_t mIn = WaitRailHeaderFlag(resource, localHdrAddr, 0U);
#ifdef MEGAMOE_TIER2_DEBUG
        if (coreIdx == 0U) {
            const uint32_t rowBytes = useLowBitDisp ? H : H * static_cast<uint32_t>(sizeof(bfloat16_t));
            GM_ADDR slot = shmem() + t2Peer.offsetRailDispBuf + static_cast<int64_t>(srcDom) * t2Peer.dispSlotBytes;
            StoreRailDbg(shmem(), kDbgDispRecv + static_cast<int64_t>(srcDom) * 64,
                         XorPayload<ArchTag>(resource, slot, mIn, rowBytes,
                                             slot + t2Peer.dispPayloadBytes + t2Peer.dispScaleBytes,
                                             t2Peer.dispIdsBytes + t2Peer.dispProbsBytes));
        }
#endif
        state.mIn[srcDom] = mIn;
        state.poolDomOffset[srcDom] = static_cast<int32_t>(curPoolRows);
        const int64_t alignedIn = MegaMoeConfig::AlignUpI64(mIn, 8);
        curPoolRows += alignedIn;
    }
    state.totalPoolTokens = curPoolRows;
    // Every core already polled WaitRailHeaderFlag locally above; no extra SyncAll needed before unpacking.

    {
        Tier2Codec::CodecUbWorkspace codecWs;
        codecWs.Init(resource, H);
        // Metadata unpack scratch for 8 rows (8 * 16 * 4 = 512B each, placed at 160KB)
        LocalTensor<int32_t> ubMetaIds8 =
            resource.ubBuf.template GetBufferByByte<int32_t>(160U * 1024U);
        LocalTensor<float> ubMetaProbs8 =
            resource.ubBuf.template GetBufferByByte<float>(160U * 1024U + 1024U);
        LocalTensor<int32_t> ubCompactIds8 =
            resource.ubBuf.template GetBufferByByte<int32_t>(160U * 1024U + 2048U);
        LocalTensor<float> ubCompactProbs8 =
            resource.ubBuf.template GetBufferByByte<float>(160U * 1024U + 3072U);

        for (int32_t srcDom = 0; srcDom < numDomains; ++srcDom) {
            if (srcDom == myDom) {
                continue;
            }
            const int32_t mIn = state.mIn[srcDom];
            const int64_t pBase = state.poolDomOffset[srcDom];
            const int64_t alignedIn = MegaMoeConfig::AlignUpI64(mIn, 8);
            if (alignedIn == 0) {
                continue;
            }

            GM_ADDR srcSlotBase =
                shmem() + t2Peer.offsetRailDispBuf + static_cast<int64_t>(srcDom) * t2Peer.dispSlotBytes;
            const int32_t srcPeerRank = srcDom * domainSize + myLane;
            const bool srcUsePathB =
                ((static_cast<uint32_t>(srcPeerRank) / serverRankSize) != serverId) || forcePathB;
            int64_t scaleOff = t2Peer.dispPayloadBytes;
            int64_t idsOff = t2Peer.dispPayloadBytes + t2Peer.dispScaleBytes;
            int64_t probsOff = idsOff + t2Peer.dispIdsBytes;
            if (srcUsePathB) {
                const auto cLay = ComputeCompactDispLayout(mIn, H, metaColsAligned, useLowBitDisp, IsQuant);
                scaleOff = cLay.scaleOff;
                idsOff = cLay.idsOff;
                probsOff = cLay.probsOff;
            }
            GlobalTensor<int8_t> srcInt8Gm;
            srcInt8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcSlotBase));
            GlobalTensor<float> srcScaleF32Gm;
            srcScaleF32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(srcSlotBase + scaleOff));
            GlobalTensor<uint8_t> srcFp8Gm;
            srcFp8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(srcSlotBase));
            GlobalTensor<half> srcScaleGm;
            srcScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(srcSlotBase + scaleOff));
            GlobalTensor<bfloat16_t> srcBf16Gm;
            srcBf16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(srcSlotBase));
            GlobalTensor<int32_t> srcIdsGm;
            srcIdsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(srcSlotBase + idsOff));
            GlobalTensor<float> srcProbsGm;
            srcProbsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(srcSlotBase + probsOff));

            // Process in 8-row groups so `[pBase + grp*8, topK]` is ALWAYS 32B-aligned per core!
            const uint32_t numGroups8 = static_cast<uint32_t>(alignedIn / 8);
            for (uint32_t g = coreIdx; g < numGroups8; g += coreNum) {
                const int32_t rStart = static_cast<int32_t>(g * 8U);
                for (int32_t lane = 0; lane < 8; ++lane) {
                    const int32_t r = rStart + lane;
                    if (r < mIn) {
                        // Decode activation row into gmPoolX[(pBase + r) * H]
                        if (useLowBitDisp) {
                            if constexpr (IsQuant) {
                                Tier2Codec::DecodeInt8RowToFloatUb(srcInt8Gm, srcScaleF32Gm, static_cast<uint32_t>(r),
                                                                   H, codecWs);
                            } else {
                                Tier2Codec::DecodeFp8RowToFloatUb(srcFp8Gm, srcScaleGm, static_cast<uint32_t>(r), H,
                                                                  codecWs);
                            }
                            AscendC::Cast(codecWs.ubBf16, codecWs.ubX, AscendC::RoundMode::CAST_RINT, H);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        } else {
                            AscendC::DataCopy(codecWs.ubBf16, srcBf16Gm[static_cast<uint64_t>(r) * H], H);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                        AscendC::DataCopy(gmPoolX[static_cast<uint64_t>(pBase + r) * H], codecWs.ubBf16, H);

                        // Read 32B-aligned metadata row
                        AscendC::DataCopy(ubMetaIds8, srcIdsGm[static_cast<uint64_t>(r) * metaColsAligned],
                                          metaColsAligned);
                        AscendC::DataCopy(ubMetaProbs8, srcProbsGm[static_cast<uint64_t>(r) * metaColsAligned],
                                          metaColsAligned);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        for (int32_t k = 0; k < topK; ++k) {
                            ubCompactIds8.SetValue(lane * topK + k, ubMetaIds8.GetValue(k));
                            ubCompactProbs8.SetValue(lane * topK + k, ubMetaProbs8.GetValue(k));
                        }
                    } else {
                        for (int32_t k = 0; k < topK; ++k) {
                            ubCompactIds8.SetValue(lane * topK + k, -1);
                            ubCompactProbs8.SetValue(lane * topK + k, 0.0f);
                        }
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                // 8 * topK * 4B = 32 * topK bytes => EXACT multiple of 32B!
                const uint32_t groupMetaElems = static_cast<uint32_t>(8 * topK);
                AscendC::DataCopy(gmPoolIds[static_cast<uint64_t>(pBase + rStart) * topK], ubCompactIds8,
                                  groupMetaElems);
                AscendC::DataCopy(gmPoolProbs[static_cast<uint64_t>(pBase + rStart) * topK], ubCompactProbs8,
                                  groupMetaElems);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
    AscendC::SyncAll<true>();

    // Causal reset of our own Rail Dispatch flags: all 48 cores have consumed `offsetRailDispBuf`,
    // and peers cannot start the next chunk's Dispatch until we publish `offsetRailCombFlag` in Step 3.
    if (coreIdx == 0U) {
        const uint32_t railFlagInts =
            static_cast<uint32_t>(MegaMoeConfig::AlignUpI64(t2Peer.numDomains * 64, MegaMoeConfig::TIER2_ALIGN_128) / 4);
        LocalTensor<int32_t> zeroUb = resource.ubBuf.template GetBufferByByte<int32_t>(0U);
        AscendC::Duplicate<int32_t>(zeroUb, 0, railFlagInts);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<int32_t> railDispFlagsIn;
        railDispFlagsIn.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shmem() + t2Peer.offsetRailDispFlag));
        AscendC::DataCopy(railDispFlagsIn, zeroUb, railFlagInts);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
    AscendC::SyncAll<true>();
}

// Card-BF16 and domain-FP32 return paths. Dispatch is unchanged.
// cardMode: round each expert product to BF16, sum one card in FP32, store that BF16 partial,
//           return every card, then one FP32 sum of the cards and a final BF16 cast.
// !cardMode: keep the domain sum in FP32, return that one vector, cast only after the domains are added.
template <class ArchTag, class Params>
CATLASS_DEVICE void RunBf16CompatCombine(
    Arch::Resource<ArchTag>& resource, HcclShmem<true>& shmem, __gm__ HcclAiRMAInfo* qpInfo, const Params& params,
    GM_ADDR dAddr, const MegaMoeConfig::Tier2PeermemLayout& t2Peer, const MegaMoeConfig::Tier2WorkspaceLayout& t2Ws,
    GM_ADDR expandedRowIdxAddr, int64_t chunkTokens, int64_t tokenBase, int32_t rank, uint32_t serverId,
    uint32_t coreIdx, uint32_t coreNum, ChunkRouteState& state, bool cardMode)
{
    constexpr uint32_t kTile = 512U;
    constexpr int32_t kMaxK = 64;
    const uint32_t H = params.problemShape.k();
    const int32_t topK = static_cast<int32_t>(params.topK);
    const int32_t useK = topK < kMaxK ? topK : kMaxK;
    const int32_t EP = params.EP;
    const int32_t domainSize = static_cast<int32_t>(params.domainSize);
    const int32_t numDomains = EP / domainSize;
    const int32_t myDom = rank / domainSize;
    const int32_t myLane = rank % domainSize;
    const int32_t expertPerRank = static_cast<int32_t>(params.expertPerRank);
    const int32_t domBase = myDom * domainSize;
    const uint32_t slowFactor = params.crossDomainFactor > 0U ? params.crossDomainFactor : 1U;
    const uint32_t serverRankSize = (params.serverRankSize > 0U) ? params.serverRankSize : SERVER_RANK_SIZE_A2;
    const uint32_t baseAlg = MegaMoeConfig::BaseCommAlgCode(params.commAlgCode);
    const bool forcePathB = MegaMoeConfig::HasPathBStagedFlag(params.commAlgCode);
    const int64_t effPool = t2Peer.effPoolTokens;
    const int64_t maxRows = effPool * topK;

    GlobalTensor<bfloat16_t> gmD;
    gmD.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dAddr));
    GlobalTensor<int32_t> gmRows;
    gmRows.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expandedRowIdxAddr));
    GlobalTensor<int32_t> gmIds;
    gmIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.ptrWorkspace + t2Ws.offsetPoolTopkIds));
    GlobalTensor<float> gmProbs;
    gmProbs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.ptrWorkspace + t2Ws.offsetPoolProbs));
    GlobalTensor<bfloat16_t> gmPart;
    gmPart.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.ptrWorkspace + t2Ws.offsetPoolY));
    GlobalTensor<float> gmPartF;
    gmPartF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.ptrWorkspace + t2Ws.offsetPoolY));

    {
        constexpr uint32_t kMeta = 96U * 1024U;
        LocalTensor<float> acc[4];
        uint32_t off = 0U;
        for (int32_t lane = 0; lane < 4; ++lane) {
            acc[lane] = resource.ubBuf.template GetBufferByByte<float>(off);
            off += kTile * static_cast<uint32_t>(sizeof(float));
        }
        LocalTensor<float> prod = resource.ubBuf.template GetBufferByByte<float>(off);
        off += kTile * static_cast<uint32_t>(sizeof(float));
        LocalTensor<bfloat16_t> rowUb = resource.ubBuf.template GetBufferByByte<bfloat16_t>(off);
        LocalTensor<int32_t> ubRows = resource.ubBuf.template GetBufferByByte<int32_t>(kMeta);
        LocalTensor<int32_t> ubIds = resource.ubBuf.template GetBufferByByte<int32_t>(kMeta + 512U);
        LocalTensor<float> ubProb = resource.ubBuf.template GetBufferByByte<float>(kMeta + 1024U);

        for (int64_t tok = static_cast<int64_t>(coreIdx); tok < state.totalPoolTokens;
             tok += static_cast<int64_t>(coreNum)) {
            const uint32_t metaBytes = static_cast<uint32_t>(useK) * 4U;
            AscendC::DataCopyPad(ubRows, gmRows[tok * topK], {1, metaBytes, 0, 0, 0}, {});
            AscendC::DataCopyPad(ubIds, gmIds[tok * topK], {1, metaBytes, 0, 0, 0}, {});
            AscendC::DataCopyPad(ubProb, gmProbs[tok * topK], {1, metaBytes, 0, 0, 0}, {});
            AscendC::PipeBarrier<PIPE_ALL>();

            int32_t nHit = 0;
            int32_t hitExpert[kMaxK];
            int32_t hitRow[kMaxK];
            int32_t hitLane[kMaxK];
            float hitProb[kMaxK];
            for (int32_t k = 0; k < useK; ++k) {
                const int32_t e = ubIds.GetValue(k);
                const int32_t row = ubRows.GetValue(k);
                if (e < 0 || row < 0 || static_cast<int64_t>(row) >= maxRows || expertPerRank <= 0) {
                    continue;
                }
                const int32_t owner = e / expertPerRank;
                if (owner < domBase || owner >= domBase + domainSize) {
                    continue;
                }
                hitExpert[nHit] = e;
                hitRow[nHit] = row;
                hitLane[nHit] = owner - domBase;
                hitProb[nHit] = ubProb.GetValue(k);
                ++nHit;
            }
            for (int32_t i = 1; i < nHit; ++i) {
                const int32_t e = hitExpert[i];
                const int32_t row = hitRow[i];
                const int32_t lane = hitLane[i];
                const float prob = hitProb[i];
                int32_t j = i - 1;
                while (j >= 0 && hitExpert[j] > e) {
                    hitExpert[j + 1] = hitExpert[j];
                    hitRow[j + 1] = hitRow[j];
                    hitLane[j + 1] = hitLane[j];
                    hitProb[j + 1] = hitProb[j];
                    --j;
                }
                hitExpert[j + 1] = e;
                hitRow[j + 1] = row;
                hitLane[j + 1] = lane;
                hitProb[j + 1] = prob;
            }

            for (uint32_t h0 = 0U; h0 < H; h0 += kTile) {
                const uint32_t hlen = (h0 + kTile <= H) ? kTile : (H - h0);
                const int32_t nAcc = cardMode ? (domainSize < 4 ? domainSize : 4) : 1;
                for (int32_t lane = 0; lane < nAcc; ++lane) {
                    AscendC::Duplicate<float>(acc[lane], 0.0f, hlen);
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t i = 0; i < nHit; ++i) {
                    const int32_t lane = cardMode ? hitLane[i] : 0;
                    if (lane < 0 || lane >= nAcc) {
                        continue;
                    }
                    AscendC::DataCopy(rowUb, gmD[static_cast<uint64_t>(hitRow[i]) * H + h0], hlen);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(prod, rowUb, AscendC::RoundMode::CAST_NONE, hlen);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(prod, prod, hitProb[i], hlen);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (cardMode) {
                        AscendC::Cast(rowUb, prod, AscendC::RoundMode::CAST_RINT, hlen);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(prod, rowUb, AscendC::RoundMode::CAST_NONE, hlen);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Add(acc[lane], acc[lane], prod, hlen);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if (cardMode) {
                    for (int32_t lane = 0; lane < domainSize && lane < 4; ++lane) {
                        AscendC::Cast(rowUb, acc[lane], AscendC::RoundMode::CAST_RINT, hlen);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint64_t dst = (static_cast<uint64_t>(lane) * static_cast<uint64_t>(effPool) +
                                              static_cast<uint64_t>(tok)) *
                                                 H +
                                             h0;
                        AscendC::DataCopy(gmPart[dst], rowUb, hlen);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                } else {
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(gmPartF[static_cast<uint64_t>(tok) * H + h0], acc[0], hlen);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
    AscendC::SyncAll<true>();

    {
        Tier2Codec::CodecUbWorkspace codecWs;
        codecWs.Init(resource, H);
        for (int32_t srcDom = 0; srcDom < numDomains; ++srcDom) {
            if (srcDom == myDom) {
                continue;
            }
            const int32_t mIn = state.mIn[srcDom];
            const int32_t pOff = state.poolDomOffset[srcDom];
            const int32_t peerRank = srcDom * domainSize + myLane;
            const bool isCrossServer = (static_cast<uint32_t>(peerRank) / serverRankSize) != serverId;
            const bool usePathB = isCrossServer || forcePathB;
            GM_ADDR dstSlotBase =
                usePathB ? (shmem.windowsOutAddr() + t2Peer.offsetWinOutRailCombStage +
                            static_cast<int64_t>(srcDom) * t2Peer.combSlotBytes) :
                           shmem(t2Peer.offsetRailCombBuf + static_cast<int64_t>(myDom) * t2Peer.combSlotBytes,
                                 peerRank);
            if (mIn > 0) {
                if (cardMode) {
                    GlobalTensor<bfloat16_t> dstGm;
                    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstSlotBase));
                    const int32_t lanes = domainSize < 4 ? domainSize : 4;
                    const int32_t packedRows = mIn * lanes;
                    for (int32_t idx = static_cast<int32_t>(coreIdx); idx < packedRows;
                         idx += static_cast<int32_t>(coreNum)) {
                        const int32_t r = idx / lanes;
                        const int32_t lane = idx - r * lanes;
                        const uint64_t src = (static_cast<uint64_t>(lane) * static_cast<uint64_t>(effPool) +
                                              static_cast<uint64_t>(pOff + r)) *
                                             H;
                        AscendC::DataCopy(codecWs.ubBf16, gmPart[src], H);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint64_t dst = static_cast<uint64_t>(idx) * H;
                        const uint32_t combRep = usePathB ? 1U : slowFactor;
                        Tier2Codec::WriteGmWithSlowdown(dstGm, dst, codecWs.ubBf16, H, combRep);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                } else {
                    GlobalTensor<float> dstGm;
                    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstSlotBase));
                    for (int32_t r = static_cast<int32_t>(coreIdx); r < mIn; r += static_cast<int32_t>(coreNum)) {
                        AscendC::DataCopy(codecWs.ubX, gmPartF[static_cast<uint64_t>(pOff + r) * H], H);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint32_t combRep = usePathB ? 1U : slowFactor;
                        Tier2Codec::WriteGmWithSlowdown(dstGm, static_cast<uint64_t>(r) * H, codecWs.ubX, H, combRep);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
            }
            if (!usePathB) {
                const int32_t lanes = domainSize < 4 ? domainSize : 4;
                const uint32_t rows = cardMode ? static_cast<uint32_t>(mIn) * static_cast<uint32_t>(lanes) :
                                                 static_cast<uint32_t>(mIn);
                const uint32_t rowBytes = cardMode ? H * static_cast<uint32_t>(sizeof(bfloat16_t)) :
                                                     H * static_cast<uint32_t>(sizeof(float));
                ReadbackOwnLastRow<ArchTag>(resource, dstSlotBase, rows, rowBytes, coreIdx, coreNum);
            }
        }
    }
    AscendC::SyncAll<true>();

    if (forcePathB) {
        for (int32_t srcDom = 0; srcDom < numDomains; ++srcDom) {
            if (srcDom == myDom || state.mIn[srcDom] <= 0) {
                continue;
            }
            const int32_t peerRank = srcDom * domainSize + myLane;
            const bool isCrossServer = (static_cast<uint32_t>(peerRank) / serverRankSize) != serverId;
            if (!isCrossServer) {
                const auto cLay = ComputeCompactCombLayout(state.mIn[srcDom], H, domainSize, baseAlg, false);
                GM_ADDR localStageBase = shmem.windowsOutAddr() + t2Peer.offsetWinOutRailCombStage +
                                         static_cast<int64_t>(srcDom) * t2Peer.combSlotBytes;
                GM_ADDR remoteSlotBase =
                    shmem(t2Peer.offsetRailCombBuf + static_cast<int64_t>(myDom) * t2Peer.combSlotBytes, peerRank);
                BurstCopyStageToPeer<ArchTag>(resource, localStageBase, remoteSlotBase, cLay.totalBytes, slowFactor,
                                              coreIdx, coreNum);
            }
        }
        AscendC::SyncAll<true>();
    }

    for (int32_t srcDom = static_cast<int32_t>(coreIdx); srcDom < numDomains; srcDom += static_cast<int32_t>(coreNum)) {
        if (srcDom == myDom) {
            continue;
        }
        const int32_t peerRank = srcDom * domainSize + myLane;
        GM_ADDR localStageBase = shmem.windowsOutAddr() + t2Peer.offsetWinOutRailCombStage +
                                 static_cast<int64_t>(srcDom) * t2Peer.combSlotBytes;
        GM_ADDR remoteSlotBase =
            shmem(t2Peer.offsetRailCombBuf + static_cast<int64_t>(myDom) * t2Peer.combSlotBytes, peerRank);
        const int64_t flagBankBytes = MegaMoeConfig::AlignUpI64(t2Peer.numDomains * 64, MegaMoeConfig::TIER2_ALIGN_128);
        GM_ADDR localFlagStage = shmem.windowsOutAddr() + t2Peer.offsetWinOutRailFlagStage + flagBankBytes +
                                 static_cast<int64_t>(srcDom) * 64LL;
        __gm__ int32_t* remoteFlagAddr = reinterpret_cast<__gm__ int32_t*>(
            shmem(t2Peer.offsetRailCombFlag + static_cast<int64_t>(myDom) * 64LL, peerRank));
        const auto cLay = ComputeCompactCombLayout(state.mIn[srcDom], H, domainSize, baseAlg, false);
        PublishRailHeaderAndOptionalRdma(resource, shmem, qpInfo, peerRank, serverId, localStageBase, remoteSlotBase,
                                         static_cast<uint64_t>(cLay.totalBytes), localFlagStage, remoteFlagAddr,
                                         state.mIn[srcDom], serverRankSize);
    }

    GlobalTensor<bfloat16_t> gmYOut;
    gmYOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
        reinterpret_cast<GM_ADDR>(params.ptrOutput) + tokenBase * H * sizeof(bfloat16_t)));
    int32_t mUseDom[64] = {};
    const int64_t outIdxStride =
        MegaMoeConfig::AlignUpI64(t2Peer.effChunkTokens * kOutIdxSlotI32 * 4, MegaMoeConfig::TIER2_ALIGN_512);
    for (int32_t remDom = 0; remDom < numDomains; ++remDom) {
        mUseDom[remDom] = 0;
        if (remDom == myDom) {
            continue;
        }
        __gm__ int32_t* localCombHdr = reinterpret_cast<__gm__ int32_t*>(
            shmem() + t2Peer.offsetRailCombFlag + static_cast<int64_t>(remDom) * 64LL);
        const int32_t mRet = WaitRailHeaderFlag<ArchTag>(resource, localCombHdr, 160U * 1024U + 64U);
        state.mRetComb[remDom] = mRet;
        const int32_t mUse = mRet < state.mOut[remDom] ? mRet : state.mOut[remDom];
        mUseDom[remDom] = mUse > 0 ? mUse : 0;
    }
    AscendC::SyncAll<true>();

    {
        Tier2Codec::CodecUbWorkspace codecWs;
        codecWs.Init(resource, H);
        LocalTensor<int32_t> ubSlot = resource.ubBuf.template GetBufferByByte<int32_t>(160U * 1024U);
        for (int64_t t = static_cast<int64_t>(coreIdx); t < chunkTokens; t += static_cast<int64_t>(coreNum)) {
            int32_t remoteRow[64];
            for (int32_t d = 0; d < numDomains && d < 64; ++d) {
                remoteRow[d] = -1;
            }
            for (int32_t d = 0; d < numDomains; ++d) {
                if (d == myDom || mUseDom[d] <= 0) {
                    continue;
                }
                GlobalTensor<int32_t> gmOut;
                gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                    params.ptrWorkspace + t2Ws.offsetRailOutIdx + static_cast<int64_t>(d) * outIdxStride));
                for (int32_t r = 0; r < mUseDom[d]; ++r) {
                    AscendC::DataCopy(ubSlot, gmOut[static_cast<uint64_t>(r) * kOutIdxSlotI32], kOutIdxSlotI32);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (static_cast<int64_t>(ubSlot.GetValue(0)) == t) {
                        remoteRow[d] = r;
                        break;
                    }
                }
            }

            AscendC::Duplicate<float>(codecWs.ubX, 0.0f, H);
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t d = 0; d < numDomains; ++d) {
                if (d == myDom) {
                    if (cardMode) {
                        for (int32_t lane = 0; lane < domainSize && lane < 4; ++lane) {
                            const uint64_t src = (static_cast<uint64_t>(lane) * static_cast<uint64_t>(effPool) +
                                                  static_cast<uint64_t>(t)) *
                                                 H;
                            AscendC::DataCopy(codecWs.ubBf16, gmPart[src], H);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Cast(codecWs.ubWork, codecWs.ubBf16, AscendC::RoundMode::CAST_NONE, H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(codecWs.ubX, codecWs.ubX, codecWs.ubWork, H);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    } else {
                        AscendC::DataCopy(codecWs.ubWork, gmPartF[static_cast<uint64_t>(t) * H], H);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Add(codecWs.ubX, codecWs.ubX, codecWs.ubWork, H);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                } else if (remoteRow[d] >= 0) {
                    GM_ADDR srcSlot = shmem() + t2Peer.offsetRailCombBuf + static_cast<int64_t>(d) * t2Peer.combSlotBytes;
                    if (cardMode) {
                        GlobalTensor<bfloat16_t> srcGm;
                        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(srcSlot));
                        for (int32_t lane = 0; lane < domainSize && lane < 4; ++lane) {
                            const uint64_t src = (static_cast<uint64_t>(remoteRow[d]) * static_cast<uint64_t>(domainSize) +
                                                  static_cast<uint64_t>(lane)) *
                                                 H;

                            AscendC::DataCopy(codecWs.ubBf16, srcGm[src], H);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Cast(codecWs.ubWork, codecWs.ubBf16, AscendC::RoundMode::CAST_NONE, H);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(codecWs.ubX, codecWs.ubX, codecWs.ubWork, H);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    } else {
                        GlobalTensor<float> srcGm;
                        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(srcSlot));
                        AscendC::DataCopy(codecWs.ubWork, srcGm[static_cast<uint64_t>(remoteRow[d]) * H], H);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Add(codecWs.ubX, codecWs.ubX, codecWs.ubWork, H);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
            }
            AscendC::Cast(codecWs.ubBf16, codecWs.ubX, AscendC::RoundMode::CAST_RINT, H);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gmYOut[static_cast<uint64_t>(t) * H], codecWs.ubBf16, H);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    AscendC::SyncAll<true>();
}

// Stage 3: Intra-domain Unpermute + Overlapped Rail Combine (rot-INT4-g128 / INT8 / FP8 / BF16) + Causal Reset.
template <class ArchTag, class ElementD2, bool IsQuant = false, bool BatchedDispatch = false, class Params, class PeerInfo>
CATLASS_DEVICE inline void FinishTier2ChunkCombine(
    Arch::Resource<ArchTag>& resource, HcclShmem<true>& shmem, __gm__ HcclAiRMAInfo* qpInfo, const Params& params,
    const PeerInfo& peermemInfo, const MegaMoeConfig::Tier2PeermemLayout& t2Peer,
    const MegaMoeConfig::Tier2WorkspaceLayout& t2Ws, GM_ADDR expandedRowIdxAddr, GlobalTensor<int32_t>& tokenPerExpert,
    int32_t paddedExpertNumAligned, int64_t chunkTokens, int64_t tokenBase, int32_t rank, uint32_t serverId,
    uint32_t coreIdx, uint32_t coreNum, ChunkRouteState& state, bool isLastChunk = true)
{
    const uint32_t H = params.problemShape.k();
    const int32_t topK = static_cast<int32_t>(params.topK);
    const int32_t EP = params.EP;
    const int32_t domainSize = static_cast<int32_t>(params.domainSize);
    const int32_t numDomains = EP / domainSize;
    const int32_t myDom = rank / domainSize;
    const int32_t myLane = rank % domainSize;
    const uint32_t slowFactor = params.crossDomainFactor > 0U ? params.crossDomainFactor : 1U;
    const uint32_t serverRankSize = (params.serverRankSize > 0U) ? params.serverRankSize : SERVER_RANK_SIZE_A2;
    const uint32_t baseAlg = MegaMoeConfig::BaseCommAlgCode(params.commAlgCode);
    const bool forcePathB = MegaMoeConfig::HasPathBStagedFlag(params.commAlgCode);
    const bool useRotInt4Comb = (baseAlg == MegaMoeConfig::COMM_ALG_TIER2_84F8);
    const bool useLowBitComb = (baseAlg == MegaMoeConfig::COMM_ALG_TIER2_F8F8);
    for (int32_t d = 0; d < MegaMoeConfig::TIER2_MAX_DOMAINS; ++d) {
        state.mRetComb[d] = -1;
    }

    // 1) Ensure all intra-domain peers have finished writing their expert GMM2 outputs into `offsetD`.
    //    When BatchedDispatch=true, reset intra-domain TPE/Dispatch flags BEFORE the single barrier
    //    (identical to flat FinishChunkCombine), eliminating the 2 trailing CrossRankSyncIntraDomain barriers!
    AscendC::SyncAll<true>();
    if constexpr (BatchedDispatch) {
        Detail::ResetTokenPerExpertShared(resource, shmem, peermemInfo, tokenPerExpert, coreNum, coreIdx, EP,
                                          params.expertPerRank, EP * paddedExpertNumAligned);
        AscendC::SyncAll<true>();
    }
    CrossRankSyncIntraDomain(resource, shmem, qpInfo, t2Peer.offsetIntraSync, rank, EP, domainSize, serverId, coreIdx,
                             coreNum, serverRankSize);

    const bool cardPartial = baseAlg == MegaMoeConfig::COMM_ALG_TIER2_BF16_CARD;
    const bool fp32Partial = baseAlg == MegaMoeConfig::COMM_ALG_TIER2_BF16_FP32;
    if (cardPartial || fp32Partial) {
        RunBf16CompatCombine<ArchTag>(resource, shmem, qpInfo, params, shmem() + peermemInfo.offsetD, t2Peer, t2Ws,
                                      expandedRowIdxAddr, chunkTokens, tokenBase, rank, serverId, coreIdx, coreNum,
                                      state, cardPartial);
    } else {

    // 2) Parallel 48-AIV TokenUnpermute over `totalPoolTokens` -> `gmPoolY`
    if (state.totalPoolTokens > 0) {
        MoeTokenUnpermuteTilingData unpTiling;
        MoeTokenUnpermuteTiling(static_cast<int32_t>(state.totalPoolTokens * topK), static_cast<int32_t>(H), topK,
                                unpTiling, coreNum);
        KernelMoeTokenUnpermute<ElementD2, int32_t, float, true> unpermuteOp;
        unpermuteOp.Init(shmem() + peermemInfo.offsetD, expandedRowIdxAddr, params.ptrWorkspace + t2Ws.offsetPoolProbs,
                         params.ptrWorkspace + t2Ws.offsetPoolY, &unpTiling, true);
        unpermuteOp.Process();
        // CopyOut's last op is DataCopy to pool Y. SyncAll does not drain MTE3, so a later
        // core can encode the previous call's (or a partial) pool Y. Same-input repeats then
        // look correct because the leftover image matches the input.
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    AscendC::SyncAll<true>();

    GlobalTensor<bfloat16_t> gmPoolY;
    gmPoolY.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.ptrWorkspace + t2Ws.offsetPoolY));
    GlobalTensor<bfloat16_t> gmYOut;
    gmYOut.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<GM_ADDR>(params.ptrOutput) + tokenBase * H * sizeof(bfloat16_t)));

    // 3) Outbound Rail Combine: compress domain-reduced proxy outputs & push over Rail
    {
        Tier2Codec::CodecUbWorkspace codecWs;
        codecWs.Init(resource, H);
        if (useRotInt4Comb) {
            codecWs.InitFwhtTables();
        }
        LocalTensor<int32_t> dummyIdxUb = resource.ubBuf.template GetBufferByByte<int32_t>(160U * 1024U);

        for (int32_t srcDom = 0; srcDom < numDomains; ++srcDom) {
            if (srcDom == myDom) {
                continue;
            }
            const int32_t mIn = state.mIn[srcDom];
            const int32_t pOff = state.poolDomOffset[srcDom];
            const int32_t peerRank = srcDom * domainSize + myLane;
            const bool isCrossServer = (static_cast<uint32_t>(peerRank) / serverRankSize) != serverId;
            const bool usePathB = isCrossServer || forcePathB;
            GM_ADDR dstSlotBase =
                usePathB ?
                    (shmem.windowsOutAddr() + t2Peer.offsetWinOutRailCombStage +
                     static_cast<int64_t>(srcDom) * t2Peer.combSlotBytes) :
                    shmem(t2Peer.offsetRailCombBuf + static_cast<int64_t>(myDom) * t2Peer.combSlotBytes, peerRank);
            const uint32_t combRep = usePathB ? 1U : slowFactor;
            const int64_t scaleOff = usePathB ?
                                         ComputeCompactCombLayout(mIn, H, domainSize, baseAlg, IsQuant).scaleOff :
                                         t2Peer.combPayloadBytes;

            if (mIn > 0) {
                if (useRotInt4Comb) {
                    GlobalTensor<uint8_t> dstPackedGm;
                    dstPackedGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dstSlotBase));
                    GlobalTensor<half> dstScaleGm;
                    dstScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dstSlotBase + scaleOff));
                    for (uint32_t r = coreIdx; r < static_cast<uint32_t>(mIn); r += coreNum) {
                        Tier2Codec::EncodeRotInt4G128RowAndSend(gmPoolY, static_cast<uint32_t>(pOff) + r, r, H,
                                                                dstPackedGm, dstScaleGm, codecWs, combRep);
                    }
                } else if (useLowBitComb) {
                    GlobalTensor<bfloat16_t> gmProxyY;
                    gmProxyY.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                        params.ptrWorkspace + t2Ws.offsetPoolY + static_cast<uint64_t>(pOff) * H * sizeof(bfloat16_t)));
                    if constexpr (IsQuant) {
                        GlobalTensor<int8_t> dstInt8Gm;
                        dstInt8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstSlotBase));
                        GlobalTensor<float> dstScaleGm;
                        dstScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstSlotBase + scaleOff));
                        const uint32_t numChunks8 = (static_cast<uint32_t>(mIn) + 7U) / 8U;
                        for (uint32_t c = coreIdx; c < numChunks8; c += coreNum) {
                            const uint32_t rStart = c * 8U;
                            const uint32_t rEnd = (rStart + 8U < static_cast<uint32_t>(mIn)) ?
                                                      (rStart + 8U) :
                                                      static_cast<uint32_t>(mIn);
                            Tier2Codec::EncodeInt8Chunk8AndSend(gmProxyY, dummyIdxUb, rStart, rEnd, H, dstInt8Gm,
                                                                dstScaleGm, codecWs, combRep, true);
                        }
                    } else {
                        GlobalTensor<uint8_t> dstFp8Gm;
                        dstFp8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dstSlotBase));
                        GlobalTensor<half> dstScaleGm;
                        dstScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dstSlotBase + scaleOff));
                        const uint32_t numChunks16 = (static_cast<uint32_t>(mIn) + 15U) / 16U;
                        for (uint32_t c = coreIdx; c < numChunks16; c += coreNum) {
                            const uint32_t rStart = c * 16U;
                            const uint32_t rEnd = (rStart + 16U < static_cast<uint32_t>(mIn)) ?
                                                      (rStart + 16U) :
                                                      static_cast<uint32_t>(mIn);
                            Tier2Codec::EncodeFp8Chunk16AndSend(gmProxyY, dummyIdxUb, rStart, rEnd, H, dstFp8Gm,
                                                                dstScaleGm, codecWs, combRep, true);
                        }
                    }
                } else {
                    GlobalTensor<bfloat16_t> dstBf16Gm;
                    dstBf16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstSlotBase));
                    for (uint32_t r = coreIdx; r < static_cast<uint32_t>(mIn); r += coreNum) {
                        AscendC::DataCopy(codecWs.ubBf16, gmPoolY[static_cast<uint64_t>(pOff + r) * H], H);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        Tier2Codec::WriteGmWithSlowdown(dstBf16Gm, static_cast<uint64_t>(r) * H, codecWs.ubBf16, H,
                                                        combRep);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
            }
            if (!usePathB) {
                const uint32_t rowBytes = useRotInt4Comb ? (H + 1U) / 2U :
                                          (useLowBitComb ? H : H * static_cast<uint32_t>(sizeof(bfloat16_t)));
                ReadbackOwnLastRow<ArchTag>(resource, dstSlotBase, static_cast<uint32_t>(mIn), rowBytes, coreIdx,
                                            coreNum);
            }
        }
    }
    bool hasAnyMIn = false;
    bool hasAnyMOut = false;
    for (int32_t d = 0; d < numDomains; ++d) {
        if (d != myDom) {
            if (state.mIn[d] > 0) hasAnyMIn = true;
            if (state.mOut[d] > 0) hasAnyMOut = true;
        }
    }
    if (hasAnyMIn) {
        AscendC::SyncAll<true>();
    }

    if (forcePathB && hasAnyMIn) {
        for (int32_t srcDom = 0; srcDom < numDomains; ++srcDom) {
            if (srcDom == myDom || state.mIn[srcDom] <= 0) {
                continue;
            }
            const int32_t peerRank = srcDom * domainSize + myLane;
            const bool isCrossServer = (static_cast<uint32_t>(peerRank) / serverRankSize) != serverId;
            if (!isCrossServer) {
                const auto cLay = ComputeCompactCombLayout(state.mIn[srcDom], H, domainSize, baseAlg, IsQuant);
                GM_ADDR localStageBase = shmem.windowsOutAddr() + t2Peer.offsetWinOutRailCombStage +
                                         static_cast<int64_t>(srcDom) * t2Peer.combSlotBytes;
                GM_ADDR remoteSlotBase =
                    shmem(t2Peer.offsetRailCombBuf + static_cast<int64_t>(myDom) * t2Peer.combSlotBytes, peerRank);
                BurstCopyStageToPeer<ArchTag>(resource, localStageBase, remoteSlotBase, cLay.totalBytes, slowFactor,
                                              coreIdx, coreNum);
            }
        }
        AscendC::SyncAll<true>();
    }

    for (int32_t srcDom = static_cast<int32_t>(coreIdx); srcDom < numDomains; srcDom += static_cast<int32_t>(coreNum)) {
        if (srcDom == myDom) {
            continue;
        }
        const int32_t peerRank = srcDom * domainSize + myLane;
        GM_ADDR localStageBase =
            shmem.windowsOutAddr() + t2Peer.offsetWinOutRailCombStage + static_cast<int64_t>(srcDom) * t2Peer.combSlotBytes;
        GM_ADDR remoteSlotBase =
            shmem(t2Peer.offsetRailCombBuf + static_cast<int64_t>(myDom) * t2Peer.combSlotBytes, peerRank);
        const int64_t flagBankBytes = MegaMoeConfig::AlignUpI64(t2Peer.numDomains * 64, MegaMoeConfig::TIER2_ALIGN_128);
        GM_ADDR localFlagStage = shmem.windowsOutAddr() + t2Peer.offsetWinOutRailFlagStage + flagBankBytes +
                                 static_cast<int64_t>(srcDom) * 64LL;
        __gm__ int32_t* remoteFlagAddr = reinterpret_cast<__gm__ int32_t*>(
            shmem(t2Peer.offsetRailCombFlag + static_cast<int64_t>(myDom) * 64LL, peerRank));
        const auto cLay = ComputeCompactCombLayout(state.mIn[srcDom], H, domainSize, baseAlg, IsQuant);
        PublishRailHeaderAndOptionalRdma(resource, shmem, qpInfo, peerRank, serverId, localStageBase, remoteSlotBase,
                                         static_cast<uint64_t>(cLay.totalBytes), localFlagStage, remoteFlagAddr,
                                         state.mIn[srcDom], serverRankSize);
    }

    // 4) OVERLAPPED LOCAL WRITEBACK: Copy `gmPoolY[0 : chunkTokens]` -> `gmYOut[0 : chunkTokens]`
    //    while peer's compressed Rail Combine payload is in flight across the slow cross-domain link!
    {
        LocalTensor<bfloat16_t> ubCopyRow = resource.ubBuf.template GetBufferByByte<bfloat16_t>(0U);
        for (int64_t t = static_cast<int64_t>(coreIdx); t < chunkTokens; t += static_cast<int64_t>(coreNum)) {
            AscendC::DataCopy(ubCopyRow, gmPoolY[t * H], H);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gmYOut[t * H], ubCopyRow, H);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    if (hasAnyMOut) {
        AscendC::SyncAll<true>();
    }

    // 5) Wait Incoming Rail Combine, Decode & Accumulate in FP32 onto `gmYOut[localTok]`
    {
        Tier2Codec::CodecUbWorkspace codecWs;
        codecWs.Init(resource, H);
        if (useRotInt4Comb) {
            codecWs.InitFwhtTables();
        }
        LocalTensor<int32_t> ubSlotRead = resource.ubBuf.template GetBufferByByte<int32_t>(160U * 1024U);
        const int64_t outIdxDomStrideBytes =
            MegaMoeConfig::AlignUpI64(t2Peer.effChunkTokens * kOutIdxSlotI32 * 4, MegaMoeConfig::TIER2_ALIGN_512);

        for (int32_t remDom = 0; remDom < numDomains; ++remDom) {
            if (remDom == myDom) {
                continue;
            }
            __gm__ int32_t* localCombHdr = reinterpret_cast<__gm__ int32_t*>(
                shmem() + t2Peer.offsetRailCombFlag + static_cast<int64_t>(remDom) * 64LL);
            const int32_t mRet = WaitRailHeaderFlag(resource, localCombHdr, 160U * 1024U + 64U);
            state.mRetComb[remDom] = mRet;
#ifdef MEGAMOE_TIER2_DEBUG
            if (coreIdx == 0U) {
                const uint32_t rowBytes = useRotInt4Comb ? (H + 1U) / 2U :
                                          (useLowBitComb ? H : H * static_cast<uint32_t>(sizeof(bfloat16_t)));
                GM_ADDR slot = shmem() + t2Peer.offsetRailCombBuf + static_cast<int64_t>(remDom) * t2Peer.combSlotBytes;
                StoreRailDbg(shmem(), kDbgCombRecv + static_cast<int64_t>(remDom) * 64,
                             XorPayload<ArchTag>(resource, slot, mRet, rowBytes, slot + t2Peer.combPayloadBytes,
                                                 t2Peer.combScaleBytes));
                LocalTensor<int32_t> idxUb = resource.ubBuf.template GetBufferByByte<int32_t>(176U * 1024U);
                GlobalTensor<int32_t> idxGm;
                idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                    params.ptrWorkspace + t2Ws.offsetRailOutIdx + static_cast<int64_t>(remDom) * outIdxDomStrideBytes));
                AscendC::DataCopy(idxUb, idxGm, kOutIdxSlotI32);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                StoreRailDbg(shmem(), kDbgIdx0 + static_cast<int64_t>(remDom) * 64, idxUb.GetValue(0));
            }
#endif
            // min() drops a short return without failing the token. The host reads mRet and mOut after reset.
            const int32_t mUse = mRet < state.mOut[remDom] ? mRet : state.mOut[remDom];
            if (mUse > 0) {
                GM_ADDR srcSlotBase =
                    shmem() + t2Peer.offsetRailCombBuf + static_cast<int64_t>(remDom) * t2Peer.combSlotBytes;
                const int32_t remPeerRank = remDom * domainSize + myLane;
                const bool remUsePathB =
                    ((static_cast<uint32_t>(remPeerRank) / serverRankSize) != serverId) || forcePathB;
                const int64_t srcScaleOff =
                    remUsePathB ? ComputeCompactCombLayout(mRet, H, domainSize, baseAlg, IsQuant).scaleOff :
                                  t2Peer.combPayloadBytes;
                GlobalTensor<int8_t> srcInt8Gm;
                srcInt8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(srcSlotBase));
                GlobalTensor<float> srcScaleF32Gm;
                srcScaleF32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(srcSlotBase + srcScaleOff));
                GlobalTensor<uint8_t> srcPackedGm;
                srcPackedGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(srcSlotBase));
                GlobalTensor<half> srcScaleGm;
                srcScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(srcSlotBase + srcScaleOff));
                GlobalTensor<bfloat16_t> srcBf16Gm;
                srcBf16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(srcSlotBase));
                GlobalTensor<int32_t> gmOutIdxDom;
                gmOutIdxDom.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                    params.ptrWorkspace + t2Ws.offsetRailOutIdx + static_cast<int64_t>(remDom) * outIdxDomStrideBytes));

                // Within a single `remDom`, `out_idx[0 .. mUse)` are strictly distinct local token indices!
                for (uint32_t r = coreIdx; r < static_cast<uint32_t>(mUse); r += coreNum) {
                    AscendC::DataCopy(ubSlotRead, gmOutIdxDom[static_cast<uint64_t>(r) * kOutIdxSlotI32],
                                      kOutIdxSlotI32);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const uint32_t localTok = static_cast<uint32_t>(ubSlotRead.GetValue(0));

                    if (useRotInt4Comb) {
                        Tier2Codec::DecodeRotInt4G128RowToFloatUb(srcPackedGm, srcScaleGm, r, H, codecWs);
                    } else if (useLowBitComb) {
                        if constexpr (IsQuant) {
                            Tier2Codec::DecodeInt8RowToFloatUb(srcInt8Gm, srcScaleF32Gm, r, H, codecWs);
                        } else {
                            Tier2Codec::DecodeFp8RowToFloatUb(srcPackedGm, srcScaleGm, r, H, codecWs);
                        }
                    } else {
                        AscendC::DataCopy(codecWs.ubBf16, srcBf16Gm[static_cast<uint64_t>(r) * H], H);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(codecWs.ubX, codecWs.ubBf16, AscendC::RoundMode::CAST_NONE, H);
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    AscendC::DataCopy(codecWs.ubBf16, gmYOut[static_cast<uint64_t>(localTok) * H], H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(codecWs.ubWork, codecWs.ubBf16, AscendC::RoundMode::CAST_NONE, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(codecWs.ubX, codecWs.ubWork, codecWs.ubX, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(codecWs.ubBf16, codecWs.ubX, AscendC::RoundMode::CAST_RINT, H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(gmYOut[static_cast<uint64_t>(localTok) * H], codecWs.ubBf16, H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            AscendC::SyncAll<true>();
        }
    }

    }

    // 6) Causal Rail Combine flag reset + Intra-domain-only cleanup barriers (ZERO cross-domain global barriers!)
    //    `offsetRailDispFlag` was already reset causally right after Step 1d.
    //    `offsetRailCombFlag` is safe to reset here because peers cannot send the next chunk's Combine flag
    //    until they receive our next chunk's Dispatch flag.
    if (coreIdx == 0U) {
        const uint32_t railFlagInts =
            static_cast<uint32_t>(MegaMoeConfig::AlignUpI64(t2Peer.numDomains * 64, MegaMoeConfig::TIER2_ALIGN_128) / 4);
        LocalTensor<int32_t> zeroUb = resource.ubBuf.template GetBufferByByte<int32_t>(0U);
        AscendC::Duplicate<int32_t>(zeroUb, 0, 2U * railFlagInts);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<int32_t> railCombFlagsIn;
        railCombFlagsIn.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shmem() + t2Peer.offsetRailCombFlag));
        AscendC::DataCopy(railCombFlagsIn, zeroUb, railFlagInts);
        GlobalTensor<int32_t> railFlagsOut;
        railFlagsOut.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(shmem.windowsOutAddr() + t2Peer.offsetWinOutRailFlagStage));
        AscendC::DataCopy(railFlagsOut, zeroUb, 2U * railFlagInts);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
    if constexpr (BatchedDispatch) {
        if (!isLastChunk) {
            AscendC::SyncAll<true>();
        }
    } else {
        AscendC::SyncAll<true>();
        // Intra-domain barrier #1 -> reset intra-domain TPE/AllGather/Dispatch flags -> Intra-domain barrier #2
        CrossRankSyncIntraDomain(resource, shmem, qpInfo, t2Peer.offsetIntraSync, rank, EP, domainSize, serverId, coreIdx,
                                 coreNum, serverRankSize);
        Detail::ResetTokenPerExpertShared(resource, shmem, peermemInfo, tokenPerExpert, coreNum, coreIdx, EP,
                                          params.expertPerRank, EP * paddedExpertNumAligned);
        AscendC::SyncAll<true>();
        CrossRankSyncIntraDomain(resource, shmem, qpInfo, t2Peer.offsetIntraSync, rank, EP, domainSize, serverId, coreIdx,
                                 coreNum, serverRankSize);
    }
}

} // namespace Catlass::Gemm::Kernel::Tier2A2

#endif // MEGA_MOE_TIER2_A2_HPP
