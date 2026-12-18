/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_moe_tiling_a2a3.h
 * \brief
 */

#ifndef ASCENDC_MEGA_MOE_TILING_H
#define ASCENDC_MEGA_MOE_TILING_H

#include "moe_permute_prologue/moe_permute_prologue_tiling.h"
#include <cstdint>

#ifdef __CCE__
#define MEGA_MOE_POLICY_HOST_DEVICE __forceinline__[host, aicore]
#else
#define MEGA_MOE_POLICY_HOST_DEVICE
#endif

namespace MegaMoeConfig {
constexpr int64_t DEFAULT_PERMUTE_CHUNK_TOKENS = 1024;
constexpr int64_t BATCHED_PERMUTE_CHUNK_TOKENS = 8192;

enum class Platform : uint32_t {
    A2,
    A3
};

// The operator input checker validates BF16 input before either host or kernel uses this policy.
// firstProjectionWidth is the gate/up output width (2 * intermediate size).
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool MatchesBatchedDispatchShape(Platform platform, int64_t hiddenSize,
                                                                       int64_t firstProjectionWidth,
                                                                       int64_t expertCount, int64_t topK,
                                                                       int64_t epSize)
{
    const bool small = hiddenSize == 2048 && firstProjectionWidth == 1024 && expertCount == 256 && topK == 8 &&
                       (epSize == 2 || epSize == 4 || epSize == 8);
    const bool large = hiddenSize == 2560 && firstProjectionWidth == 1280 && expertCount == 512 && topK == 10 &&
                       (epSize == 8 || (platform == Platform::A3 && epSize == 16));
    const bool dsv4 = hiddenSize == 4096 && firstProjectionWidth == 4096 && expertCount == 256 && topK == 6 &&
                      (epSize == 8 || (platform == Platform::A3 && epSize == 16));
    return small || large || dsv4;
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr bool SupportsBatchedDispatch(Platform platform, int64_t hiddenSize,
                                                                   int64_t firstProjectionWidth, int64_t expertCount,
                                                                   int64_t topK, int64_t epSize, bool bf16Output)
{
    return bf16Output &&
           MatchesBatchedDispatchShape(platform, hiddenSize, firstProjectionWidth, expertCount, topK, epSize);
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t GetPermuteChunk(bool useBatchedDispatch)
{
    return useBatchedDispatch ? BATCHED_PERMUTE_CHUNK_TOKENS : DEFAULT_PERMUTE_CHUNK_TOKENS;
}
constexpr uint32_t SMALL_DISPATCH_EXPERTS = 16;
constexpr uint32_t DEFAULT_DISPATCH_EXPERTS = 8;
constexpr uint32_t FAST_PATH_MAX_BS = 64;
constexpr uint32_t SMALL_DISPATCH_MAX_BS = 1024;
constexpr uint32_t A2_DISPATCH_PEER_WORKERS = 4;

// ===== Two-Tier (Domain/Rail Deduplicated) + 8/4_f8 Compression Config =====
constexpr uint32_t COMM_ALG_FLAT = 0U;
constexpr uint32_t COMM_ALG_TIER2_BF16 = 1U;
constexpr uint32_t COMM_ALG_TIER2_84F8 = 2U; // FP8 E4M3FN dispatch + rot-INT4-g128 combine
constexpr uint32_t COMM_ALG_TIER2_F8F8 = 3U; // FP8 E4M3FN dispatch + FP8 E4M3FN combine
// Keep one BF16 partial per card until the final FP32 sum. Return path sends every card.
constexpr uint32_t COMM_ALG_TIER2_BF16_CARD = 4U;
// Domain sum stays FP32 and the return path sends that FP32 partial. One cast at the end.
constexpr uint32_t COMM_ALG_TIER2_BF16_FP32 = 5U;
// Path-B explicit local-stage + single-contiguous-packet RDMA/burst transfer flag (auto-enabled cross-server).
constexpr uint32_t COMM_ALG_FLAG_PATHB_STAGED = 0x100U;

MEGA_MOE_POLICY_HOST_DEVICE constexpr uint32_t BaseCommAlgCode(uint32_t commAlgCode)
{
    return commAlgCode & 0xFFU;
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr bool HasPathBStagedFlag(uint32_t commAlgCode)
{
    return (commAlgCode & COMM_ALG_FLAG_PATHB_STAGED) != 0U;
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t Tier2PoolYBytes(uint32_t commAlgCode, int64_t domainSize,
                                                              int64_t effPoolTokens, int64_t h)
{
    const uint32_t baseAlg = BaseCommAlgCode(commAlgCode);
    if (baseAlg == COMM_ALG_TIER2_BF16_CARD) {
        const int64_t lanes = domainSize > 0 ? domainSize : 1;
        return lanes * effPoolTokens * h * 2;
    }
    if (baseAlg == COMM_ALG_TIER2_BF16_FP32) {
        return effPoolTokens * h * 4;
    }
    return effPoolTokens * h * 2;
}

constexpr int64_t TIER2_MAX_POOL_TOKENS = 2048;
constexpr int64_t TIER2_MAX_DOMAINS = 64;
constexpr int64_t TIER2_ALIGN_128 = 128;
constexpr int64_t TIER2_ALIGN_512 = 512;
constexpr int64_t TIER2_RESERVED_SPACE = 10LL * 1024LL * 1024LL;
constexpr int64_t TIER2_PERMUTE_MAX_CORES = 128;

MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t AlignUpI64(int64_t val, int64_t align)
{
    return (val + align - 1) / align * align;
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t GetEffectiveChunkCap(uint32_t commAlgCode, int64_t epWorldSize,
                                                                   int64_t domainSize, bool useBatchedDispatch)
{
    if (BaseCommAlgCode(commAlgCode) == COMM_ALG_FLAT) {
        return GetPermuteChunk(useBatchedDispatch);
    }
    const int64_t safeDom = domainSize > 0 ? domainSize : 1;
    const int64_t numDom = (epWorldSize / safeDom) > 1 ? (epWorldSize / safeDom) : 2;
    const int64_t cap = TIER2_MAX_POOL_TOKENS / numDom;
    return cap < DEFAULT_PERMUTE_CHUNK_TOKENS ? (cap > 64 ? cap : 64) : DEFAULT_PERMUTE_CHUNK_TOKENS;
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t GetEffectivePeerChunkTokens(int64_t bs, int64_t numMaxTokensPerRank,
                                                                          int64_t chunkCap)
{
    const int64_t maxRankBs = numMaxTokensPerRank > bs ? numMaxTokensPerRank : bs;
    const int64_t eff = maxRankBs < chunkCap ? maxRankBs : chunkCap;
    return eff > 1 ? eff : 1;
}

struct Tier2PeermemLayout {
    int64_t effChunkTokens;
    int64_t effPoolTokens;
    int64_t numDomains;
    int64_t dispPayloadBytes;
    int64_t dispScaleBytes;
    int64_t dispIdsBytes;
    int64_t dispProbsBytes;
    int64_t dispSlotBytes;
    int64_t combPayloadBytes;
    int64_t combScaleBytes;
    int64_t combSlotBytes;

    // winIn offsets
    int64_t offsetA;
    int64_t offsetPeerPerTokenScale;
    int64_t offsetD;
    int64_t offsetRailDispBuf;
    int64_t offsetRailCombBuf;
    int64_t offsetRailDispFlag;
    int64_t offsetRailCombFlag;
    int64_t offsetIntraSync;
    int64_t winInFrontEnd;

    // winOut offsets
    int64_t offsetWinOutA;
    int64_t offsetWinOutPeerPerTokenScale;
    int64_t offsetWinOutD;
    int64_t offsetWinOutRailDispStage;
    int64_t offsetWinOutRailCombStage;
    int64_t offsetWinOutRailFlagStage;
    int64_t winOutFrontEnd;
};

MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t CalcTier2SyncRegionEnd(int64_t epWorldSize, int64_t domainSize)
{
    const int64_t safeDom = domainSize > 0 ? domainSize : (epWorldSize > 1 ? epWorldSize / 2 : 1);
    const int64_t numDomains = (epWorldSize / safeDom) > 1 ? (epWorldSize / safeDom) : 2;
    const int64_t flagBankBytes = AlignUpI64(numDomains * 64, TIER2_ALIGN_128);
    const int64_t intraSyncBytes = AlignUpI64((epWorldSize + 2) * 64, TIER2_ALIGN_512);
    return AlignUpI64(TIER2_RESERVED_SPACE + 2 * flagBankBytes, TIER2_ALIGN_512) + intraSyncBytes;
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr Tier2PeermemLayout CalcTier2PeermemLayout(
    int64_t maxOutputSize, int64_t h, int64_t epWorldSize, int64_t domainSize, int64_t bs,
    int64_t numMaxTokensPerRank, int64_t topK, uint32_t commAlgCode, bool isQuantRouting = false)
{
    Tier2PeermemLayout L{};
    const int64_t safeDom = domainSize > 0 ? domainSize : (epWorldSize > 1 ? epWorldSize / 2 : 1);
    L.numDomains = (epWorldSize / safeDom) > 1 ? (epWorldSize / safeDom) : 2;
    const int64_t chunkCap = GetEffectiveChunkCap(commAlgCode, epWorldSize, safeDom, false);
    L.effChunkTokens = GetEffectivePeerChunkTokens(bs, numMaxTokensPerRank, chunkCap);
    L.effPoolTokens = L.numDomains * AlignUpI64(L.effChunkTokens, 8);

    const int64_t metaColsAligned = AlignUpI64(topK, 8); // >= 8 int32/float = 32B-aligned per row!
    const int64_t i4ScColsAligned = AlignUpI64((h + 127) / 128, 16); // >= 16 half = 32B-aligned per row!
    // Inter-server RDMA posts the entire slot. Size each payload with its wire dtype.
    const uint32_t baseAlg = BaseCommAlgCode(commAlgCode);
    const bool lowBitDispatch = baseAlg == COMM_ALG_TIER2_84F8 || baseAlg == COMM_ALG_TIER2_F8F8;
    const int64_t dispatchRowBytes = lowBitDispatch ? h : h * 2;
    int64_t combineRowBytes = baseAlg == COMM_ALG_TIER2_84F8 ? (h + 1) / 2 : dispatchRowBytes;
    if (baseAlg == COMM_ALG_TIER2_BF16_CARD) {
        // One slot row holds every card in the domain: lane-major inside the token.
        combineRowBytes = safeDom * h * 2;
    } else if (baseAlg == COMM_ALG_TIER2_BF16_FP32) {
        combineRowBytes = h * 4;
    }
    L.dispPayloadBytes = AlignUpI64(L.effChunkTokens * dispatchRowBytes, TIER2_ALIGN_128);
    // W8A8 uses FP32 per-token symmetric INT8 scales (4B); BF16 FP8-E4M3FN uses FP16 scales (2B).
    L.dispScaleBytes = AlignUpI64(AlignUpI64(L.effChunkTokens, 16) * (isQuantRouting ? 4 : 2), TIER2_ALIGN_128);
    L.dispIdsBytes = AlignUpI64(L.effChunkTokens * metaColsAligned * 4, TIER2_ALIGN_128);
    L.dispProbsBytes = AlignUpI64(L.effChunkTokens * metaColsAligned * 4, TIER2_ALIGN_128);
    L.dispSlotBytes = L.dispPayloadBytes + L.dispScaleBytes + L.dispIdsBytes + L.dispProbsBytes;

    L.combPayloadBytes = AlignUpI64(L.effChunkTokens * combineRowBytes, TIER2_ALIGN_128);
    L.combScaleBytes = AlignUpI64(L.effChunkTokens * i4ScColsAligned * 2, TIER2_ALIGN_128);
    L.combSlotBytes = L.combPayloadBytes + L.combScaleBytes;

    const int64_t flagBankBytes = AlignUpI64(L.numDomains * 64, TIER2_ALIGN_128);
    const int64_t intraSyncBytes = AlignUpI64((epWorldSize + 2) * 64, TIER2_ALIGN_512);
    const int64_t dBytes = AlignUpI64(L.effPoolTokens * topK * h * 2, TIER2_ALIGN_128);
    const int64_t aBytes =
        AlignUpI64(maxOutputSize * (isQuantRouting ? (h + TIER2_ALIGN_512) : h * 2), TIER2_ALIGN_128);
    const int64_t peerScaleBytes = isQuantRouting ? AlignUpI64(maxOutputSize * 4, TIER2_ALIGN_128) : 0;

    // Place fixed/chunk-bounded peer regions before maxOutputSize-dependent A so all remote offsets
    // remain invariant even when M differs across ranks under a shared numMaxTokensPerRank.
    L.offsetRailDispFlag = TIER2_RESERVED_SPACE;
    L.offsetRailCombFlag = L.offsetRailDispFlag + flagBankBytes;
    L.offsetIntraSync = AlignUpI64(L.offsetRailCombFlag + flagBankBytes, TIER2_ALIGN_512);
    L.offsetRailDispBuf = L.offsetIntraSync + intraSyncBytes;
    L.offsetRailCombBuf = L.offsetRailDispBuf + L.numDomains * L.dispSlotBytes;
    L.offsetD = L.offsetRailCombBuf + L.numDomains * L.combSlotBytes;
    L.offsetA = L.offsetD + dBytes;
    L.offsetPeerPerTokenScale = L.offsetA + aBytes;
    L.winInFrontEnd = L.offsetPeerPerTokenScale + peerScaleBytes;

    const int64_t winOutABytes =
        AlignUpI64(L.effPoolTokens * topK * (isQuantRouting ? (h + TIER2_ALIGN_512) : h * 2), TIER2_ALIGN_128);
    const int64_t winOutDBytes = AlignUpI64(maxOutputSize * h * 2, TIER2_ALIGN_128);
    L.offsetWinOutRailFlagStage = TIER2_RESERVED_SPACE;
    // The intra-domain RDMA barrier also stages rank counters at offsetIntraSync in winOut.
    L.offsetWinOutRailDispStage = L.offsetIntraSync + intraSyncBytes;
    L.offsetWinOutRailCombStage = L.offsetWinOutRailDispStage + L.numDomains * L.dispSlotBytes;
    L.offsetWinOutA = L.offsetWinOutRailCombStage + L.numDomains * L.combSlotBytes;
    L.offsetWinOutPeerPerTokenScale = L.offsetWinOutA + winOutABytes;
    L.offsetWinOutD = L.offsetWinOutPeerPerTokenScale + peerScaleBytes;
    L.winOutFrontEnd = L.offsetWinOutD + winOutDBytes;
    return L;
}

struct Tier2WorkspaceLayout {
    int64_t offsetPoolX;
    int64_t offsetPoolY;
    int64_t offsetPoolTopkIds;
    int64_t offsetPoolProbs;
    int64_t offsetRailOutIdx;
    int64_t offsetRailCoreCounts;
    int64_t offsetRailCounts;
    int64_t totalAddonBytes;
};

MEGA_MOE_POLICY_HOST_DEVICE constexpr Tier2WorkspaceLayout CalcTier2WorkspaceLayout(
    int64_t baseOffset, int64_t effChunkTokens, int64_t effPoolTokens, int64_t numDomains, int64_t h, int64_t topK,
    int64_t poolYBytes = 0)
{
    Tier2WorkspaceLayout W{};
    const int64_t start = AlignUpI64(baseOffset, TIER2_ALIGN_512);
    int64_t cur = start;
    W.offsetPoolX = cur;
    cur += AlignUpI64(effPoolTokens * h * 2, TIER2_ALIGN_512);
    W.offsetPoolY = cur;
    const int64_t yBytes = poolYBytes > 0 ? poolYBytes : effPoolTokens * h * 2;
    cur += AlignUpI64(yBytes, TIER2_ALIGN_512);
    W.offsetPoolTopkIds = cur;
    cur += AlignUpI64(effPoolTokens * topK * 4, TIER2_ALIGN_512);
    W.offsetPoolProbs = cur;
    cur += AlignUpI64(effPoolTokens * topK * 4, TIER2_ALIGN_512);
    W.offsetRailOutIdx = cur;
    cur += numDomains * AlignUpI64(effChunkTokens * 8 * 4, TIER2_ALIGN_512);
    const int64_t alignedDom = AlignUpI64(numDomains, 8);
    W.offsetRailCoreCounts = cur;
    cur += AlignUpI64(TIER2_PERMUTE_MAX_CORES * alignedDom * 4, TIER2_ALIGN_512);
    W.offsetRailCounts = cur;
    cur += TIER2_ALIGN_512;
    W.totalAddonBytes = (start - baseOffset) + (cur - start);
    return W;
}

#if !defined(__CCE_AICORE__)
struct CommAlgSpec {
    uint32_t commAlgCode = COMM_ALG_FLAT;
    uint32_t domainSize = 0U;         // 0 => auto (epWorldSize for flat f=1, else epWorldSize/2)
    uint32_t crossDomainFactor = 1U;  // >= 1
    uint32_t serverRankSize = 8U;     // Physical ranks per server for A2 Scale-Out RDMA (:s=<N>, default 8)
    bool valid = true;
};

inline bool ParsePositiveU32(const char* s, const char* end, uint32_t& out)
{
    if (s >= end) {
        return false;
    }
    uint64_t v = 0;
    for (const char* p = s; p < end; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        v = v * 10ULL + static_cast<uint64_t>(*p - '0');
        if (v > 65535ULL) {
            return false;
        }
    }
    if (v == 0ULL) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

inline bool StrEqRange(const char* s, const char* end, const char* lit)
{
    const char* p = s;
    const char* q = lit;
    while (p < end && *q != '\0') {
        if (*p != *q) {
            return false;
        }
        ++p;
        ++q;
    }
    return p == end && *q == '\0';
}

// Formats accepted:
//   "" | "flat" | "flat_bf16" | "tier2" | "tier2_bf16" | "tier2_84f8" | "8/4_f8" | "tier2_f8f8"
//   with optional ":d=<domainSize>:f=<crossDomainFactor>:s=<serverRankSize>[:rdma|:pathb]"
//   (e.g. "tier2_f8f8:d=4:s=4:rdma" for 2x4 Scale-Out, "tier2_84f8:d=8:s=8:rdma" for 2x8/4x8 Scale-Out)
inline CommAlgSpec ParseCommAlgSpec(const char* commAlg, uint32_t epWorldSize = 0U)
{
    CommAlgSpec spec{};
    if (commAlg == nullptr || commAlg[0] == '\0') {
        spec.domainSize = epWorldSize > 0U ? epWorldSize : 0U;
        return spec;
    }
    const char* p = commAlg;
    const char* colon = p;
    while (*colon != '\0' && *colon != ':') {
        ++colon;
    }
    if (StrEqRange(p, colon, "flat") || StrEqRange(p, colon, "flat_bf16")) {
        spec.commAlgCode = COMM_ALG_FLAT;
    } else if (StrEqRange(p, colon, "tier2") || StrEqRange(p, colon, "tier2_bf16")) {
        spec.commAlgCode = COMM_ALG_TIER2_BF16;
    } else if (StrEqRange(p, colon, "tier2_84f8") || StrEqRange(p, colon, "8/4_f8")) {
        spec.commAlgCode = COMM_ALG_TIER2_84F8;
    } else if (StrEqRange(p, colon, "tier2_f8f8")) {
        spec.commAlgCode = COMM_ALG_TIER2_F8F8;
    } else if (StrEqRange(p, colon, "tier2_bf16card")) {
        spec.commAlgCode = COMM_ALG_TIER2_BF16_CARD;
    } else if (StrEqRange(p, colon, "tier2_bf16fp32")) {
        spec.commAlgCode = COMM_ALG_TIER2_BF16_FP32;
    } else {
        spec.valid = false;
        return spec;
    }

    const char* cur = colon;
    while (*cur == ':') {
        ++cur;
        const char* next = cur;
        while (*next != '\0' && *next != ':') {
            ++next;
        }
        if (next - cur >= 3 && cur[1] == '=' && (cur[0] == 'd' || cur[0] == 'D')) {
            if (!ParsePositiveU32(cur + 2, next, spec.domainSize)) {
                spec.valid = false;
                return spec;
            }
        } else if (next - cur >= 3 && cur[1] == '=' && (cur[0] == 'f' || cur[0] == 'F')) {
            if (!ParsePositiveU32(cur + 2, next, spec.crossDomainFactor) || spec.crossDomainFactor > 64U) {
                spec.valid = false;
                return spec;
            }
        } else if (next - cur >= 3 && cur[1] == '=' && (cur[0] == 's' || cur[0] == 'S')) {
            if (!ParsePositiveU32(cur + 2, next, spec.serverRankSize) || spec.serverRankSize > 64U) {
                spec.valid = false;
                return spec;
            }
        } else if (StrEqRange(cur, next, "rdma") || StrEqRange(cur, next, "pathb")) {
            if (BaseCommAlgCode(spec.commAlgCode) == COMM_ALG_FLAT) {
                spec.valid = false;
                return spec;
            }
            spec.commAlgCode |= COMM_ALG_FLAG_PATHB_STAGED;
        } else {
            spec.valid = false;
            return spec;
        }
        cur = next;
    }

    if (epWorldSize > 0U) {
        if (BaseCommAlgCode(spec.commAlgCode) != COMM_ALG_FLAT) {
            if (spec.domainSize == 0U) {
                spec.domainSize = epWorldSize >= 2U ? (epWorldSize / 2U) : 1U;
            }
            if (spec.domainSize == 0U || epWorldSize % spec.domainSize != 0U ||
                (epWorldSize / spec.domainSize) < 2U || (epWorldSize / spec.domainSize) > TIER2_MAX_DOMAINS) {
                spec.valid = false;
                return spec;
            }
        } else {
            if (spec.domainSize == 0U) {
                spec.domainSize = (spec.crossDomainFactor > 1U && epWorldSize >= 2U) ? (epWorldSize / 2U) : epWorldSize;
            }
            if (spec.domainSize == 0U || epWorldSize % spec.domainSize != 0U) {
                spec.valid = false;
                return spec;
            }
        }
    }
    // The compatibility combine currently has four UB accumulators and a
    // four-card wire layout. Reject larger domains before sizing or launch.
    if (BaseCommAlgCode(spec.commAlgCode) == COMM_ALG_TIER2_BF16_CARD && spec.domainSize > 4U) {
        spec.valid = false;
    }
    return spec;
}
#endif

} // namespace MegaMoeConfig

#undef MEGA_MOE_POLICY_HOST_DEVICE

using namespace Mc2Tiling;

#define MEGA_MOE_QUANT_MODE_NO_QUANT 0
#define MEGA_MOE_QUANT_MODE_PER_TOKEN 1

#define MEGA_MOE_QUANT_OUT_TYPE_UNDEFINED 0
#define MEGA_MOE_QUANT_OUT_TYPE_INT8 1
#define MEGA_MOE_QUANT_OUT_TYPE_INT4 2

#define SOC_ASCEND910B 0
#define SOC_ASCEND910_93 1

constexpr uint32_t MEGA_MOE_A3_MAX_SHARED_EXPERT_NUM = 2U;

struct MegaMoeA2A3TilingData {
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t expertPerRank;
    uint32_t aivNum;
    uint32_t totalUbSize;
    uint32_t topK;
    uint32_t worldSize;
    uint32_t listLen;

    uint32_t moeExpertNum;
    uint32_t epWorldSize;
    uint32_t dispatchQuantMode;
    int64_t cclBufferSize;
    uint64_t maxRecvTokenNum;

    int32_t dispatchQuantOutDtype;
    uint32_t combineQuantMode;
    uint32_t commAlgCode;
    uint32_t numMaxTokensPerRank;
    uint32_t activationCode;
    float activationClamp;
    float activationParams1;
    float activationParams2;
    uint32_t isTransposeW1;
    uint32_t isTransposeW2;

    uint32_t hasBias1;
    uint32_t hasBias2;
    uint32_t hasXActiveMask;
    uint32_t hasScales;

    uint32_t isQuantRouting;
    uint32_t isW4A8;
    uint32_t sharedExpertNum;
    uint32_t sharedGmm2Bf16;
    uint32_t sharedIsQuant;
    uint32_t sharedIsW4A8;
    uint64_t sharedWorkspaceOffset;

    int32_t activationOutDtype;
    uint32_t weight1Interleave;

    // A3 接收侧 chunk（轮次切分）：
    // recvRoundBudget = 单轮接收预算 B（route 行，= min(maxRecvTokenNum, PERMUTE_CHUNK*EP*min(topK,epr))）
    // recvRoundsMax   = 轮表份数上限 = ceil(PERMUTE_CHUNK*EP*min(topK,epr) / B)，≥1
    // A2（发送侧 chunk）：recvRoundsMax = 1，B = maxRecvTokenNum（无接收侧轮次切分；
    //   单 chunk 接收行数 <= 总接收行数 <= maxRecvTokenNum，kernel 的 maxOutputSize 取 B）。
    uint64_t recvRoundBudget;
    uint64_t recvRoundsMax;

    // ===== 通信零冗余（Dedup）=====
    // host tiling 按算子属性 combine_comm_mode（=1 且单轮可行）置位。
    // dedupOn=0 时下列字段全 0、kernel 布局与基线逐位一致；=1 时偏移由
    // host mega_moe_dedup_layout 单一口径计算并经此透传（kernel 侧重算禁止）。
    uint32_t dedupOn;
    int64_t offsetExpandedDstToSrcRow; // peermem 打包区基址（rank 段 [slots|probs]）
    int64_t dedupOffsetD;              // Dedup D 区基址
    int64_t distTokenFirstPosSize;     // workspace FP 表段字节数
    int64_t distTokenLastPosSize;      // workspace LP 表段字节数
    int64_t dedupRowMetaSize;          // workspace rowMeta 段字节数
    // Independent shared intermediate width (2 * I_s).
    uint32_t sharedN;
    uint32_t useBatchedDispatch; // Final host-selected execution policy.
    // Two-Tier + cross-domain slow-network + Scale-Out parameters (A2/A3).
    uint32_t domainSize;
    uint32_t crossDomainFactor;
    uint32_t serverRankSize; // Physical ranks per server for A2 Scale-Out RDMA (default 8)
};

struct MegaMoeTilingDataQuant {
    MegaMoeA2A3TilingData common;
};

struct MegaMoeTilingDataNonQuant {
    MegaMoeA2A3TilingData common;
};
#endif
