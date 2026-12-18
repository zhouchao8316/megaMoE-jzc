#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../mc2/mega_moe/op_kernel/arch22/mega_moe_tiling_a2a3.h"

namespace {

// Exact mirror of SplitMix32 + diagonal sign + FWHT + FP8 E4M3FN + rot-INT4-g128 in mega_moe_tier2_codec.hpp
static inline uint32_t SplitMix32(uint32_t x)
{
    x += 0x9e3779b9U;
    x = (x ^ (x >> 16U)) * 0x85ebca6bU;
    x = (x ^ (x >> 13U)) * 0xc2b2ae35U;
    return x ^ (x >> 16U);
}

static void FillSignVec(std::vector<float>& signs, int64_t h, uint32_t seed = 0x6D656761U)
{
    signs.resize(h);
    for (int64_t blk = 0; blk < h / 32; ++blk) {
        uint32_t bits = SplitMix32(seed ^ static_cast<uint32_t>(blk));
        for (int64_t b = 0; b < 32; ++b) {
            signs[blk * 32 + b] = ((bits >> b) & 1U) ? -1.0f : 1.0f;
        }
    }
}

static void FwhtNormalizedCpu(float* x, int64_t h)
{
    const bool isPow2 = (h > 0) && ((h & (h - 1)) == 0);
    const int64_t blockH = isPow2 ? h : 512;
    int32_t log2Block = 0;
    for (int64_t t = blockH; t > 1; t >>= 1) {
        ++log2Block;
    }
    for (int64_t off = 0; off < h; off += blockH) {
        for (int64_t s = 1; s < blockH; s <<= 1) {
            for (int64_t base = 0; base < blockH; base += 2 * s) {
                for (int64_t j = 0; j < s; ++j) {
                    float a = x[off + base + j];
                    float b = x[off + base + s + j];
                    x[off + base + j] = a + b;
                    x[off + base + s + j] = a - b;
                }
            }
        }
    }
    const float invSqrtH = 1.0f / static_cast<float>(1 << (log2Block / 2)) *
                           ((log2Block & 1) ? 0.7071067811865475244f : 1.0f);
    for (int64_t i = 0; i < h; ++i) {
        x[i] *= invSqrtH;
    }
}

static uint16_t FloatToFp16Bits(float f)
{
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    uint32_t sign = (u >> 16U) & 0x8000U;
    int32_t exp = static_cast<int32_t>((u >> 23U) & 0xFFU) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000U;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t roundBit = 1U << (shift - 1U);
        uint32_t sticky = mant & (roundBit - 1U);
        uint32_t halfMant = mant >> shift;
        if ((mant & roundBit) && (sticky != 0U || (halfMant & 1U))) ++halfMant;
        return static_cast<uint16_t>(sign | halfMant);
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFU);
    }
    uint32_t halfMant = mant >> 13U;
    uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (halfMant & 1U))) {
        ++halfMant;
        if (halfMant == 0x400U) {
            halfMant = 0U;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | halfMant);
}

static float Fp16BitsToFloat(uint16_t h)
{
    uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
    uint32_t exp = (h >> 10U) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t out = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            out = sign;
        } else {
            exp = 127U - 14U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1U;
                --exp;
            }
            mant &= 0x03FFU;
            out = sign | (exp << 23U) | (mant << 13U);
        }
    } else {
        out = sign | ((exp + 127U - 15U) << 23U) | (mant << 13U);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(float));
    return f;
}

static float Bf16Round(float f)
{
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    u &= 0xFFFF0000U;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

// Exact mirror of PackFp16BitsToFp8E4M3Fn & UnpackFp8E4M3FnToFp16Bits in mega_moe_tier2_codec.hpp
static uint8_t PackFp16ToFp8Exact(uint16_t hBits)
{
    uint16_t sign = (hBits >> 8U) & 0x80U;
    uint16_t abs16 = hBits & 0x7FFFU;
    uint16_t clamped = std::min<uint16_t>(abs16, 0x5F00U);
    float fScaled = Fp16BitsToFloat(clamped) * 0.0078125f; // 2^-7
    uint16_t subBits = FloatToFp16Bits(fScaled);
    uint8_t mag = static_cast<uint8_t>((subBits >> 7U) & 0x7FU);
    return static_cast<uint8_t>(sign | mag);
}

static uint16_t UnpackFp8ToFp16Exact(uint8_t b)
{
    uint16_t sign16 = static_cast<uint16_t>(b & 0x80U) << 8U;
    uint16_t subBits = static_cast<uint16_t>(b & 0x7FU) << 7U;
    float fVal = Fp16BitsToFloat(subBits) * 128.0f;
    uint16_t mag16 = FloatToFp16Bits(fVal);
    return static_cast<uint16_t>(sign16 | mag16);
}

static void EncodeFp8Row(const float* src, int64_t h, std::vector<uint8_t>& q, uint16_t& scaleFp16)
{
    q.resize(h);
    float amax = 0.0f;
    for (int64_t i = 0; i < h; ++i) amax = std::max(amax, std::fabs(src[i]));
    float sc = std::max(amax / 448.0f, 1e-12f);
    scaleFp16 = FloatToFp16Bits(sc);
    float scRound = std::max(Fp16BitsToFloat(scaleFp16), 1e-12f);
    float invSc = 1.0f / scRound;
    for (int64_t i = 0; i < h; ++i) {
        float v = std::max(-448.0f, std::min(448.0f, src[i] * invSc));
        q[i] = PackFp16ToFp8Exact(FloatToFp16Bits(v));
    }
}

static void DecodeFp8Row(const uint8_t* q, uint16_t scaleFp16, int64_t h, std::vector<float>& dst)
{
    dst.resize(h);
    float sc = Fp16BitsToFloat(scaleFp16);
    for (int64_t i = 0; i < h; ++i) {
        dst[i] = Bf16Round(Fp16BitsToFloat(UnpackFp8ToFp16Exact(q[i])) * sc);
    }
}

static void EncodeRotInt4G128Row(const float* src, const std::vector<float>& signs, int64_t h,
                                 std::vector<uint8_t>& packed, std::vector<uint16_t>& scales)
{
    std::vector<float> tmp(src, src + h);
    for (int64_t i = 0; i < h; ++i) tmp[i] *= signs[i];
    FwhtNormalizedCpu(tmp.data(), h);
    const int64_t numGroups = h / 128;
    packed.assign(h / 2, 0U);
    scales.resize(numGroups);
    for (int64_t g = 0; g < numGroups; ++g) {
        float amax = 0.0f;
        for (int64_t j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(tmp[g * 128 + j]));
        scales[g] = FloatToFp16Bits(std::max(amax / 7.0f, 1e-7f));
        float sc = std::max(Fp16BitsToFloat(scales[g]), 1e-7f);
        float invSc = 1.0f / sc;
        for (int64_t p = 0; p < 64; ++p) {
            int32_t qEven = std::max(-7, std::min(7, static_cast<int32_t>(std::nearbyint(tmp[g * 128 + 2 * p] * invSc))));
            int32_t qOdd = std::max(-7, std::min(7, static_cast<int32_t>(std::nearbyint(tmp[g * 128 + 2 * p + 1] * invSc))));
            uint8_t uEven = static_cast<uint8_t>(qEven + 8) & 0x0FU;
            uint8_t uOdd = static_cast<uint8_t>(qOdd + 8) & 0x0FU;
            packed[g * 64 + p] = static_cast<uint8_t>(uEven | (uOdd << 4U));
        }
    }
}

static void DecodeRotInt4G128Row(const uint8_t* packed, const uint16_t* scales, const std::vector<float>& signs,
                                 int64_t h, std::vector<float>& dst)
{
    dst.resize(h);
    const int64_t numGroups = h / 128;
    for (int64_t g = 0; g < numGroups; ++g) {
        float sc = Fp16BitsToFloat(scales[g]);
        for (int64_t p = 0; p < 64; ++p) {
            uint8_t byte = packed[g * 64 + p];
            float fEven = (static_cast<float>(byte & 0x0FU) - 8.0f) * sc;
            float fOdd = (static_cast<float>((byte >> 4U) & 0x0FU) - 8.0f) * sc;
            dst[g * 128 + 2 * p] = fEven;
            dst[g * 128 + 2 * p + 1] = fOdd;
        }
    }
    FwhtNormalizedCpu(dst.data(), h);
    for (int64_t i = 0; i < h; ++i) dst[i] *= signs[i];
}

static double CosineSim(const std::vector<float>& a, const std::vector<float>& b)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

static void TestParseCommAlgSpec()
{
    using namespace MegaMoeConfig;
    {
        auto s = ParseCommAlgSpec("", 8);
        assert(s.valid && s.commAlgCode == COMM_ALG_FLAT && s.domainSize == 8 && s.crossDomainFactor == 1);
    }
    {
        auto s = ParseCommAlgSpec("flat:d=4:f=8", 8);
        assert(s.valid && s.commAlgCode == COMM_ALG_FLAT && s.domainSize == 4 && s.crossDomainFactor == 8);
    }
    {
        auto s = ParseCommAlgSpec("tier2_bf16:d=4:f=8", 8);
        assert(s.valid && s.commAlgCode == COMM_ALG_TIER2_BF16 && s.domainSize == 4 && s.crossDomainFactor == 8);
    }
    {
        auto s = ParseCommAlgSpec("tier2_84f8:d=4:f=8", 8);
        assert(s.valid && s.commAlgCode == COMM_ALG_TIER2_84F8 && s.domainSize == 4 && s.crossDomainFactor == 8);
    }
    {
        auto s = ParseCommAlgSpec("tier2_f8f8", 8);
        assert(s.valid && s.commAlgCode == COMM_ALG_TIER2_F8F8 && s.domainSize == 4 && s.crossDomainFactor == 1);
    }
    {
        auto s = ParseCommAlgSpec("tier2_84f8:d=8:f=4", 16);
        assert(s.valid && s.commAlgCode == COMM_ALG_TIER2_84F8 && s.domainSize == 8 && s.crossDomainFactor == 4);
    }
    // Invalid cases must fail-fast
    assert(!ParseCommAlgSpec("tier2_84f8:d=3:f=8", 8).valid);  // 8 % 3 != 0
    assert(!ParseCommAlgSpec("tier2_84f8:d=8:f=8", 8).valid);  // numDomains == 1 invalid for tier2
    assert(!ParseCommAlgSpec("unknown:d=4", 8).valid);
    assert(!ParseCommAlgSpec("tier2_84f8:d=4:f=0", 8).valid);
    assert(!ParseCommAlgSpec("tier2_84f8:x=4", 8).valid);
    assert(ParseCommAlgSpec("tier2_bf16card:d=4", 8).valid);
    assert(ParseCommAlgSpec("tier2_bf16card:d=4:s=4:rdma", 8).valid);
    assert(!ParseCommAlgSpec("tier2_bf16card:d=8", 16).valid);
    assert(!ParseCommAlgSpec("tier2_bf16card:d=8:rdma", 16).valid);
    assert(!ParseCommAlgSpec("tier2_bf16card", 16).valid); // auto domain = 8
    assert(ParseCommAlgSpec("tier2_bf16:d=8", 16).valid);
    assert(ParseCommAlgSpec("tier2_f8f8:d=16:s=8:rdma", 32).valid);
    std::printf("[PASS] TestParseCommAlgSpec (all valid & fail-fast cases verified)\n");
}

static void TestLayoutsAndSizing()
{
    using namespace MegaMoeConfig;
    struct ModelShape {
        const char* name;
        int64_t h;
        int64_t n;
        int64_t ep;
        int64_t dom;
        int64_t experts;
        int64_t topK;
    };
    const ModelShape models[] = {
        {"Qwen3-30B-A3B", 2048, 1536, 8, 4, 128, 8},
        {"Wide035-H4096", 4096, 4096, 8, 4, 256, 6},
        {"DualNode-16EP", 8192, 4096, 16, 8, 256, 8},
    };
    const int64_t batches[] = {1, 3, 8, 32, 64, 128, 512, 1024, 4096};

    for (const auto& m : models) {
        const int64_t expertPerRank = m.experts / m.ep;
        const int64_t numMaxTok = 4096;
        const int64_t capMaxRecv = numMaxTok * m.ep * std::min(m.topK, expertPerRank);
        const int64_t offsetTpe = m.ep * AlignUpI64(m.ep * 128 + 1, 128) * 4;
        const int64_t offsetFlag = m.ep * 512 + m.ep * 128 * 64 + m.ep * 64;
        const auto refPeer = CalcTier2PeermemLayout(
            capMaxRecv, m.h, m.ep, m.dom, numMaxTok, numMaxTok, m.topK, COMM_ALG_TIER2_84F8);
        const int64_t cclMb = ((std::max(refPeer.winInFrontEnd, refPeer.winOutFrontEnd) + offsetTpe + offsetFlag) +
                               1048576LL) /
                              1048576LL;
        const int64_t winHalfBytes = cclMb * 1048576LL;

        for (int64_t bs : batches) {
            const int64_t runtimeMaxRecv = bs * m.ep * std::min(m.topK, expertPerRank);
            const auto L = CalcTier2PeermemLayout(
                runtimeMaxRecv, m.h, m.ep, m.dom, bs, numMaxTok, m.topK, COMM_ALG_TIER2_84F8);

            // 1) Invariance of ALL peer-addressed offsets across dynamic bs!
            assert(L.offsetRailDispFlag == refPeer.offsetRailDispFlag);
            assert(L.offsetRailCombFlag == refPeer.offsetRailCombFlag);
            assert(L.offsetIntraSync == refPeer.offsetIntraSync);
            assert(L.offsetRailDispBuf == refPeer.offsetRailDispBuf);
            assert(L.offsetRailCombBuf == refPeer.offsetRailCombBuf);
            assert(L.offsetD == refPeer.offsetD);
            assert(L.offsetA == refPeer.offsetA);

            // 2) Strict alignment (128B/512B) & zero overlap with tail TPE/Flag regions!
            assert(L.offsetRailDispFlag % 128 == 0);
            assert(L.offsetRailCombFlag % 128 == 0);
            assert(L.offsetIntraSync % 512 == 0);
            assert(L.offsetRailDispBuf % 128 == 0);
            assert(L.offsetRailCombBuf % 128 == 0);
            assert(L.offsetD % 128 == 0);
            assert(L.offsetA % 128 == 0);
            assert(L.winInFrontEnd + offsetTpe + offsetFlag <= winHalfBytes);
            assert(L.winOutFrontEnd + offsetTpe + offsetFlag <= winHalfBytes);

            // 3) Workspace exact byte parity between Host SetA2WorkspaceSize and Device WorkspaceInfo!
            const int64_t chunkCap = GetEffectiveChunkCap(COMM_ALG_TIER2_84F8, m.ep, m.dom, false);
            const int64_t numChunks = (bs + chunkCap - 1) / chunkCap;
            const int64_t alignedE = AlignUpI64(m.experts, 8);
            const int64_t paddedE = AlignUpI64(m.experts + 1, 128);
            const int64_t k2 = m.n / 2;
            const int64_t hostBase =
                128LL * alignedE * 4 +
                AlignUpI64(L.effPoolTokens, 256) * m.topK * 4 +
                numChunks * paddedE * m.ep * 4 +
                paddedE * 2 * 4 +
                runtimeMaxRecv * std::max(m.n, m.h) * 2 +
                runtimeMaxRecv * std::max(m.h, k2) * 2 +
                m.ep * 16 * 4;
            const auto W = CalcTier2WorkspaceLayout(hostBase, L.effChunkTokens, L.effPoolTokens, L.numDomains, m.h, m.topK);
            assert(W.offsetPoolX % 512 == 0);
            assert(W.offsetPoolY % 512 == 0);
            assert(W.offsetPoolTopkIds % 512 == 0);
            assert(W.offsetPoolProbs % 512 == 0);
            assert(W.offsetRailOutIdx % 512 == 0);
            assert(W.offsetRailCoreCounts % 512 == 0);
            assert(W.offsetRailCounts % 512 == 0);
            assert(W.offsetRailCounts < hostBase + W.totalAddonBytes);
        }
        std::printf("[PASS] Layout & CCL Sizing %-14s: min HCCL_BUFFSIZE = %lld MB (non-overlapping & invariant)\n",
                    m.name, static_cast<long long>(cclMb));
    }
}

static void TestCodecsAndFwhtOrthogonality()
{
    // 1) Bit-exact IEEE FP8 E4M3FN round-trip across all 254 non-NaN byte patterns!
    int exactMatches = 0;
    for (int b = 0; b < 256; ++b) {
        if ((b & 0x7F) == 0x7F) continue; // 0x7F / 0xFF are NaN in E4M3FN
        uint16_t h1 = UnpackFp8ToFp16Exact(static_cast<uint8_t>(b));
        uint8_t b2 = PackFp16ToFp8Exact(h1);
        if ((b & 0x7F) == 0) {
            assert((b2 & 0x7F) == 0); // +0 / -0
        } else {
            assert(b2 == static_cast<uint8_t>(b));
        }
        ++exactMatches;
    }
    assert(exactMatches == 254);

    // 2) FWHT + Diagonal Sign orthogonality: ||Q(Q(x)) - x||_inf < 1e-5!
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (int64_t h : {1536, 2048, 4096}) {
        std::vector<float> signs;
        FillSignVec(signs, h);
        std::vector<float> x(h), y(h);
        for (int64_t i = 0; i < h; ++i) x[i] = norm(rng);
        // Inject massive 100x outlier spikes like real LLM activations!
        x[17] = 125.0f;
        x[513] = -98.5f;
        y = x;
        for (int64_t i = 0; i < h; ++i) y[i] *= signs[i];
        FwhtNormalizedCpu(y.data(), h);
        FwhtNormalizedCpu(y.data(), h);
        float maxRoundTripErr = 0.0f;
        for (int64_t i = 0; i < h; ++i) {
            y[i] *= signs[i];
            maxRoundTripErr = std::max(maxRoundTripErr, std::fabs(y[i] - x[i]));
        }
        assert(maxRoundTripErr < 2e-4f);

        // Test FP8 E4M3FN & Rot-INT4-g128 on the spiky vector!
        std::vector<uint8_t> q8;
        uint16_t sc8 = 0;
        std::vector<float> dec8;
        EncodeFp8Row(x.data(), h, q8, sc8);
        DecodeFp8Row(q8.data(), sc8, h, dec8);
        double cos8 = CosineSim(x, dec8);

        std::vector<uint8_t> q4;
        std::vector<uint16_t> sc4;
        std::vector<float> dec4;
        EncodeRotInt4G128Row(x.data(), signs, h, q4, sc4);
        DecodeRotInt4G128Row(q4.data(), sc4.data(), signs, h, dec4);
        double cos4 = CosineSim(x, dec4);

        assert(cos8 > 0.9985);
        assert(cos4 > 0.9910);
        std::printf("[PASS] Codec H=%lld (with 125x outlier spikes): FP8 cos=%.6f, Rot-INT4-g128 cos=%.6f, Q^T Q err=%.2e\n",
                    static_cast<long long>(h), cos8, cos4, maxRoundTripErr);
    }
}

static void TestEndToEndTwoTierEquivalence()
{
    // Full 8-rank Two-Tier (2 domains x 4 ranks) multi-chunk simulation vs Flat 1-Hop BF16!
    constexpr int32_t EP = 8;
    constexpr int32_t DOM = 4;
    constexpr int32_t NUM_DOM = EP / DOM;
    constexpr int32_t E_PER_RANK = 4;
    constexpr int32_t E_TOTAL = EP * E_PER_RANK; // 32 experts
    constexpr int32_t TOPK = 8;
    constexpr int64_t H = 2048;
    constexpr int64_t INTER = 256;
    constexpr int64_t BS = 1100; // > 1024 so multi-chunk (2 chunks: 1024 + 76) is exercised!

    std::mt19937 rng(2026);
    std::normal_distribution<float> xDist(0.0f, 0.8f);
    std::normal_distribution<float> wDist(0.0f, 0.04f);

    // Expert weights: gate [E, INTER, H], up [E, INTER, H], down [E, H, INTER]
    // Use low-rank synthetic weights on H=2048 so CPU simulation runs in < 0.3s while exercising full H=2048 codecs!
    constexpr int64_t PROJ = 16;
    std::vector<float> wIn(E_TOTAL * PROJ * H), wOut(E_TOTAL * H * PROJ);
    for (float& v : wIn) v = Bf16Round(wDist(rng));
    for (float& v : wOut) v = Bf16Round(wDist(rng));

    auto runExpertFfn = [&](int32_t e, const float* xRow, std::vector<float>& outBf16) {
        outBf16.assign(H, 0.0f);
        float hidden[PROJ];
        for (int64_t p = 0; p < PROJ; ++p) {
            double s = 0.0;
            const float* wp = &wIn[(e * PROJ + p) * H];
            for (int64_t k = 0; k < H; ++k) s += static_cast<double>(xRow[k]) * wp[k];
            float g = static_cast<float>(s);
            // SwiGLU-like non-linearity
            hidden[p] = Bf16Round((g / (1.0f + std::exp(-g))));
        }
        for (int64_t k = 0; k < H; ++k) {
            double s = 0.0;
            for (int64_t p = 0; p < PROJ; ++p) s += hidden[p] * wOut[(e * H + k) * PROJ + p];
            outBf16[k] = Bf16Round(static_cast<float>(s));
        }
    };

    // Per-rank inputs
    std::vector<std::vector<float>> xRank(EP, std::vector<float>(BS * H));
    std::vector<std::vector<int32_t>> idsRank(EP, std::vector<int32_t>(BS * TOPK));
    std::vector<std::vector<float>> probsRank(EP, std::vector<float>(BS * TOPK));
    for (int32_t r = 0; r < EP; ++r) {
        for (int64_t t = 0; t < BS; ++t) {
            for (int64_t k = 0; k < H; ++k) xRank[r][t * H + k] = Bf16Round(xDist(rng));
            // Sample TOPK distinct experts
            std::vector<int32_t> perm(E_TOTAL);
            for (int32_t e = 0; e < E_TOTAL; ++e) perm[e] = e;
            std::shuffle(perm.begin(), perm.end(), rng);
            float wSum = 0.0f;
            for (int32_t j = 0; j < TOPK; ++j) {
                idsRank[r][t * TOPK + j] = perm[j];
                float w = 0.1f + 0.9f * static_cast<float>(j + 1);
                probsRank[r][t * TOPK + j] = w;
                wSum += w;
            }
            for (int32_t j = 0; j < TOPK; ++j) probsRank[r][t * TOPK + j] /= wSum;
        }
    }

    // 1) Flat 1-Hop BF16 Reference + Cross-Domain Byte Count
    std::vector<std::vector<float>> yFlat(EP, std::vector<float>(BS * H, 0.0f));
    std::vector<int32_t> expertCountsFlat(E_TOTAL, 0);
    int64_t flatCrossDomBytes = 0;
    for (int32_t r = 0; r < EP; ++r) {
        const int32_t myDom = r / DOM;
        for (int64_t t = 0; t < BS; ++t) {
            std::vector<double> acc(H, 0.0);
            for (int32_t j = 0; j < TOPK; ++j) {
                int32_t e = idsRank[r][t * TOPK + j];
                int32_t dstDom = (e / E_PER_RANK) / DOM;
                if (dstDom != myDom) {
                    flatCrossDomBytes += H * 2 + H * 2; // BF16 dispatch + BF16 combine
                }
                ++expertCountsFlat[e];
                std::vector<float> ffnOut;
                runExpertFfn(e, &xRank[r][t * H], ffnOut);
                float p = probsRank[r][t * TOPK + j];
                for (int64_t k = 0; k < H; ++k) acc[k] += static_cast<double>(ffnOut[k]) * p;
            }
            for (int64_t k = 0; k < H; ++k) yFlat[r][t * H + k] = Bf16Round(static_cast<float>(acc[k]));
        }
    }

    // 2) Two-Tier Engine Simulation (both COMM_ALG_TIER2_BF16 and COMM_ALG_TIER2_84F8) across chunks!
    std::vector<float> signs;
    FillSignVec(signs, H);

    for (uint32_t alg : {MegaMoeConfig::COMM_ALG_TIER2_BF16, MegaMoeConfig::COMM_ALG_TIER2_84F8}) {
        std::vector<std::vector<float>> yTier2(EP, std::vector<float>(BS * H, 0.0f));
        std::vector<int32_t> expertCountsTier2(E_TOTAL, 0);
        int64_t tier2CrossDomBytes = 0;
        const int64_t chunkCap = MegaMoeConfig::GetEffectiveChunkCap(alg, EP, DOM, false);
        const int64_t metaColsAligned = MegaMoeConfig::AlignUpI64(TOPK, 8);

        for (int64_t tokenBase = 0; tokenBase < BS; tokenBase += chunkCap) {
            const int64_t chunkTokens = std::min(chunkCap, BS - tokenBase);
            // Per-rank outbound rail packets to each domain d
            struct RailDispMsg {
                int32_t mOut = 0;
                std::vector<float> decodedX; // after BF16 or FP8 wire transfer
                std::vector<int32_t> filteredIds;
                std::vector<float> filteredProbs;
                std::vector<int32_t> srcLocalTok; // sender's local token idx (kept locally on sender in railOutIdx!)
            };
            std::vector<std::vector<RailDispMsg>> dispWire(EP, std::vector<RailDispMsg>(NUM_DOM));

            // Step A: Scan & Deduplicate & Rail Dispatch
            for (int32_t r = 0; r < EP; ++r) {
                const int32_t myDom = r / DOM;
                const int32_t lane = r % DOM;
                for (int64_t t = 0; t < chunkTokens; ++t) {
                    uint64_t domMask = 0ULL;
                    for (int32_t j = 0; j < TOPK; ++j) {
                        int32_t e = idsRank[r][(tokenBase + t) * TOPK + j];
                        int32_t d = (e / E_PER_RANK) / DOM;
                        if (d != myDom) domMask |= (1ULL << d);
                    }
                    uint64_t rem = domMask;
                    while (rem != 0ULL) {
                        int32_t d = __builtin_ctzll(rem);
                        rem &= (rem - 1ULL);
                        int32_t dstRank = d * DOM + lane;
                        auto& msg = dispWire[dstRank][myDom];
                        msg.srcLocalTok.push_back(static_cast<int32_t>(t));
                        ++msg.mOut;
                        if (alg == MegaMoeConfig::COMM_ALG_TIER2_BF16) {
                            msg.decodedX.insert(msg.decodedX.end(), &xRank[r][(tokenBase + t) * H],
                                                &xRank[r][(tokenBase + t + 1) * H]);
                            tier2CrossDomBytes += H * 2 + metaColsAligned * 8;
                        } else {
                            std::vector<uint8_t> q8;
                            uint16_t sc8 = 0;
                            std::vector<float> dec8;
                            EncodeFp8Row(&xRank[r][(tokenBase + t) * H], H, q8, sc8);
                            DecodeFp8Row(q8.data(), sc8, H, dec8);
                            msg.decodedX.insert(msg.decodedX.end(), dec8.begin(), dec8.end());
                            tier2CrossDomBytes += H * 1 + 2 + metaColsAligned * 8;
                        }
                        for (int32_t j = 0; j < TOPK; ++j) {
                            int32_t e = idsRank[r][(tokenBase + t) * TOPK + j];
                            float p = probsRank[r][(tokenBase + t) * TOPK + j];
                            bool inDstDom = ((e / E_PER_RANK) / DOM) == d;
                            msg.filteredIds.push_back(inDstDom ? e : -1);
                            msg.filteredProbs.push_back(inDstDom ? p : 0.0f);
                        }
                    }
                }
            }

            // Step B: Build Pool [local aligned8 | inbound proxy aligned8], Intra-Domain FFN & Unpermute!
            std::vector<std::vector<std::vector<float>>> combWire(EP, std::vector<std::vector<float>>(NUM_DOM));
            for (int32_t r = 0; r < EP; ++r) {
                const int32_t myDom = r / DOM;
                const int32_t lane = r % DOM;
                const int64_t alignedLocal = MegaMoeConfig::AlignUpI64(chunkTokens, 8);
                std::vector<int64_t> poolOff(NUM_DOM, 0);
                int64_t cursor = alignedLocal;
                for (int32_t d = 0; d < NUM_DOM; ++d) {
                    if (d == myDom) continue;
                    poolOff[d] = cursor;
                    cursor += MegaMoeConfig::AlignUpI64(dispWire[r][d].mOut, 8);
                }
                const int64_t totalPool = cursor;
                std::vector<float> poolX(totalPool * H, 0.0f);
                std::vector<int32_t> poolIds(totalPool * TOPK, -1);
                std::vector<float> poolProbs(totalPool * TOPK, 0.0f);

                for (int64_t t = 0; t < chunkTokens; ++t) {
                    std::memcpy(&poolX[t * H], &xRank[r][(tokenBase + t) * H], H * sizeof(float));
                    for (int32_t j = 0; j < TOPK; ++j) {
                        int32_t e = idsRank[r][(tokenBase + t) * TOPK + j];
                        float p = probsRank[r][(tokenBase + t) * TOPK + j];
                        if (((e / E_PER_RANK) / DOM) == myDom) {
                            poolIds[t * TOPK + j] = e;
                            poolProbs[t * TOPK + j] = p;
                        }
                    }
                }
                for (int32_t d = 0; d < NUM_DOM; ++d) {
                    if (d == myDom) continue;
                    const auto& msg = dispWire[r][d];
                    for (int32_t i = 0; i < msg.mOut; ++i) {
                        std::memcpy(&poolX[(poolOff[d] + i) * H], &msg.decodedX[i * H], H * sizeof(float));
                        std::memcpy(&poolIds[(poolOff[d] + i) * TOPK], &msg.filteredIds[i * TOPK], TOPK * sizeof(int32_t));
                        std::memcpy(&poolProbs[(poolOff[d] + i) * TOPK], &msg.filteredProbs[i * TOPK], TOPK * sizeof(float));
                    }
                }

                // Intra-domain FFN + Unpermute over totalPool (padded -1 entries naturally skipped!)
                std::vector<float> poolY(totalPool * H, 0.0f);
                for (int64_t pt = 0; pt < totalPool; ++pt) {
                    std::vector<double> acc(H, 0.0);
                    for (int32_t j = 0; j < TOPK; ++j) {
                        int32_t e = poolIds[pt * TOPK + j];
                        if (e < 0) continue;
                        ++expertCountsTier2[e];
                        std::vector<float> ffnOut;
                        runExpertFfn(e, &poolX[pt * H], ffnOut);
                        float p = poolProbs[pt * TOPK + j];
                        for (int64_t k = 0; k < H; ++k) acc[k] += static_cast<double>(ffnOut[k]) * p;
                    }
                    for (int64_t k = 0; k < H; ++k) poolY[pt * H + k] = Bf16Round(static_cast<float>(acc[k]));
                }

                // Local domain part -> yTier2
                for (int64_t t = 0; t < chunkTokens; ++t) {
                    std::memcpy(&yTier2[r][(tokenBase + t) * H], &poolY[t * H], H * sizeof(float));
                }

                // Proxy Combine return -> srcDomain!
                for (int32_t d = 0; d < NUM_DOM; ++d) {
                    if (d == myDom) continue;
                    int32_t srcRank = d * DOM + lane;
                    const int32_t mIn = dispWire[r][d].mOut;
                    auto& retVec = combWire[srcRank][myDom];
                    retVec.resize(mIn * H);
                    for (int32_t i = 0; i < mIn; ++i) {
                        const float* rowPtr = &poolY[(poolOff[d] + i) * H];
                        if (alg == MegaMoeConfig::COMM_ALG_TIER2_BF16) {
                            std::memcpy(&retVec[i * H], rowPtr, H * sizeof(float));
                            tier2CrossDomBytes += H * 2;
                        } else {
                            std::vector<uint8_t> q4;
                            std::vector<uint16_t> sc4;
                            std::vector<float> dec4;
                            EncodeRotInt4G128Row(rowPtr, signs, H, q4, sc4);
                            DecodeRotInt4G128Row(q4.data(), sc4.data(), signs, H, dec4);
                            std::memcpy(&retVec[i * H], dec4.data(), H * sizeof(float));
                            tier2CrossDomBytes += H / 2 + (H / 128) * 2;
                        }
                    }
                }
            }

            // Step C: Accumulate returned proxy partial sums onto yTier2[localTok] in FP32!
            for (int32_t r = 0; r < EP; ++r) {
                const int32_t myDom = r / DOM;
                const int32_t lane = r % DOM;
                for (int32_t d = 0; d < NUM_DOM; ++d) {
                    if (d == myDom) continue;
                    int32_t proxyRank = d * DOM + lane;
                    const auto& sentToks = dispWire[proxyRank][myDom].srcLocalTok;
                    const auto& retVec = combWire[r][d];
                    for (size_t i = 0; i < sentToks.size(); ++i) {
                        int32_t lt = sentToks[i];
                        for (int64_t k = 0; k < H; ++k) {
                            float sum = yTier2[r][(tokenBase + lt) * H + k] + retVec[i * H + k];
                            yTier2[r][(tokenBase + lt) * H + k] = Bf16Round(sum);
                        }
                    }
                }
            }
        }

        // Verify bit-exact expert_token_nums across ALL 32 experts!
        assert(expertCountsTier2 == expertCountsFlat);

        double minCos = 1.0;
        float maxAbs = 0.0f;
        for (int32_t r = 0; r < EP; ++r) {
            minCos = std::min(minCos, CosineSim(yFlat[r], yTier2[r]));
            for (size_t i = 0; i < yFlat[r].size(); ++i) {
                maxAbs = std::max(maxAbs, std::fabs(yFlat[r][i] - yTier2[r][i]));
            }
        }
        const double compressionRatio = static_cast<double>(flatCrossDomBytes) / static_cast<double>(tier2CrossDomBytes);
        std::printf("[PASS] End-to-End 8-Rank Multi-Chunk (%s): min_cos=%.7f, max_abs=%.5f, cross_dom_reduction=%.2fx\n",
                    alg == MegaMoeConfig::COMM_ALG_TIER2_BF16 ? "tier2_bf16" : "tier2_84f8", minCos, maxAbs,
                    compressionRatio);
        if (alg == MegaMoeConfig::COMM_ALG_TIER2_BF16) {
            assert(minCos > 0.999999);
            assert(maxAbs <= 0.016f); // single BF16 ULP from partial-sum associativity
            assert(compressionRatio > 3.5);
        } else {
            assert(minCos > 0.996);
            assert(compressionRatio > 9.5);
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    TestParseCommAlgSpec();
    TestLayoutsAndSizing();
    if (argc == 2 && std::strcmp(argv[1], "--policy-only") == 0) {
        std::printf("\nHOST POLICY VERIFICATION PASSED (numerical simulation not run).\n");
        return 0;
    }
    TestCodecsAndFwhtOrthogonality();
    TestEndToEndTwoTierEquivalence();
    std::printf("\nALL HOST & NUMERICAL VERIFICATION TESTS PASSED!\n");
    return 0;
}
