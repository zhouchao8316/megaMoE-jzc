/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * In-Kernel Pure-UB Ascend C Activation Codec for Tier2 MegaMoE on Atlas A2 (910B):
 *   1. Bit-exact IEEE FP8 E4M3FN + FP16 row scale (Dispatch leg of 8/4_f8)
 *   2. Signed Fast Walsh-Hadamard Transform (FWHT) + INT4-g128 + FP16 group scale (Combine leg of 8/4_f8)
 */

#ifndef MEGA_MOE_TIER2_CODEC_HPP
#define MEGA_MOE_TIER2_CODEC_HPP

#include "kernel_operator.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "utils/const_args.hpp"

namespace Catlass::Gemm::Kernel::Tier2Codec {

using namespace AscendC;

template <typename T>
CATLASS_DEVICE void WriteGmWithSlowdown(GlobalTensor<T>& dstGm, uint64_t dstElemOffset, const LocalTensor<T>& srcUb,
                                        uint32_t elemCount, uint32_t repeatFactor)
{
    const uint32_t reps = repeatFactor > 0U ? repeatFactor : 1U;
    for (uint32_t r = 0U; r < reps; ++r) {
        AscendC::DataCopy(dstGm[dstElemOffset], srcUb, elemCount);
        if (r + 1U < reps) {
            AscendC::PipeBarrier<PIPE_MTE3>();
        }
    }
}

struct CodecUbWorkspace {
    LocalTensor<bfloat16_t> ubBf16;
    LocalTensor<float> ubX;
    LocalTensor<float> ubWork;
    LocalTensor<int32_t> ubQi;
    LocalTensor<half> ubHalf;
    LocalTensor<uint8_t> ubU8;
    LocalTensor<float> ubScaleF;
    LocalTensor<half> ubScaleH;
    // 512-lane FWHT lookup & random-sign tables (14 KB total, initialized once per chunk)
    LocalTensor<uint32_t> ubXor1;
    LocalTensor<uint32_t> ubXor2;
    LocalTensor<uint32_t> ubXor4;
    LocalTensor<float> ubPm1;
    LocalTensor<float> ubPm2;
    LocalTensor<float> ubPm4;
    LocalTensor<float> ubRandSign512;

    template <class ArchTag>
    CATLASS_DEVICE void Init(Arch::Resource<ArchTag>& resource, uint32_t H)
    {
        uint32_t off = 0U;
        ubBf16 = resource.ubBuf.template GetBufferByByte<bfloat16_t>(off);
        off += AlignUp(H * static_cast<uint32_t>(sizeof(bfloat16_t)), 32U);
        ubX = resource.ubBuf.template GetBufferByByte<float>(off);
        off += AlignUp(H * static_cast<uint32_t>(sizeof(float)), 32U);
        ubWork = resource.ubBuf.template GetBufferByByte<float>(off);
        off += AlignUp(H * static_cast<uint32_t>(sizeof(float)), 32U);
        ubQi = resource.ubBuf.template GetBufferByByte<int32_t>(off);
        off += AlignUp(H * static_cast<uint32_t>(sizeof(int32_t)), 32U);
        ubHalf = resource.ubBuf.template GetBufferByByte<half>(off);
        off += AlignUp(H * static_cast<uint32_t>(sizeof(half)), 32U);
        ubU8 = resource.ubBuf.template GetBufferByByte<uint8_t>(off);
        off += AlignUp(H * static_cast<uint32_t>(sizeof(uint8_t)), 32U);
        ubScaleF = resource.ubBuf.template GetBufferByByte<float>(off);
        off += 1280U * static_cast<uint32_t>(sizeof(float));
        ubScaleH = resource.ubBuf.template GetBufferByByte<half>(off);
        off += 128U * static_cast<uint32_t>(sizeof(half));

        ubXor1 = resource.ubBuf.template GetBufferByByte<uint32_t>(off);
        off += 512U * static_cast<uint32_t>(sizeof(uint32_t));
        ubXor2 = resource.ubBuf.template GetBufferByByte<uint32_t>(off);
        off += 512U * static_cast<uint32_t>(sizeof(uint32_t));
        ubXor4 = resource.ubBuf.template GetBufferByByte<uint32_t>(off);
        off += 512U * static_cast<uint32_t>(sizeof(uint32_t));
        ubPm1 = resource.ubBuf.template GetBufferByByte<float>(off);
        off += 512U * static_cast<uint32_t>(sizeof(float));
        ubPm2 = resource.ubBuf.template GetBufferByByte<float>(off);
        off += 512U * static_cast<uint32_t>(sizeof(float));
        ubPm4 = resource.ubBuf.template GetBufferByByte<float>(off);
        off += 512U * static_cast<uint32_t>(sizeof(float));
        ubRandSign512 = resource.ubBuf.template GetBufferByByte<float>(off);
    }

    CATLASS_DEVICE void InitFwhtTables()
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0U; i < 512U; ++i) {
            ubXor1.SetValue(i, (i ^ 1U) * static_cast<uint32_t>(sizeof(float)));
            ubXor2.SetValue(i, (i ^ 2U) * static_cast<uint32_t>(sizeof(float)));
            ubXor4.SetValue(i, (i ^ 4U) * static_cast<uint32_t>(sizeof(float)));
            ubPm1.SetValue(i, ((i & 1U) == 0U) ? 1.0f : -1.0f);
            ubPm2.SetValue(i, ((i & 2U) == 0U) ? 1.0f : -1.0f);
            ubPm4.SetValue(i, ((i & 4U) == 0U) ? 1.0f : -1.0f);
            // Deterministic SplitMix32 +-1 sequence (identical across all ranks/cores)
            uint32_t z = (i + 0x2DBU) * 0x9E3779B9U;
            z = (z ^ (z >> 16U)) * 0x85EBCA6BU;
            z = (z ^ (z >> 13U)) * 0xC2B2AE35U;
            z = z ^ (z >> 16U);
            ubRandSign512.SetValue(i, ((z & 1U) != 0U) ? 1.0f : -1.0f);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};

CATLASS_DEVICE inline float GetInvSqrtFwhtWidth(uint32_t W)
{
    if (W == 4096U) {
        return 0.015625f;
    }
    if (W == 2048U) {
        return 0.02209708691207961f;
    }
    if (W == 1024U) {
        return 0.03125f;
    }
    if (W == 8192U) {
        return 0.011048543456039806f;
    }
    return 0.04419417382415922f; // W == 512
}

CATLASS_DEVICE inline float GetBlockSignFlip(uint32_t blkIdx)
{
    uint32_t h = (blkIdx + 17U) * 0x9E3779B9U;
    h ^= (h >> 15U);
    return ((h & 1U) != 0U) ? -1.0f : 1.0f;
}

CATLASS_DEVICE inline void ApplyDiagonalRandomSign(CodecUbWorkspace& ws, uint32_t H)
{
    for (uint32_t base = 0U, b = 0U; base < H; base += 512U, ++b) {
        AscendC::Mul(ws.ubX[base], ws.ubX[base], ws.ubRandSign512, 512);
        if (GetBlockSignFlip(b) < 0.0f) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(ws.ubX[base], ws.ubX[base], -1.0f, 512);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// Pure-UB Vectorized Fast Walsh-Hadamard Transform:
// Full H-point transform when H is a power of 2 (1024, 2048, 4096, 8192);
// 512-point block transform when H is a non-power-of-2 multiple of 512.
CATLASS_DEVICE inline void FwhtNormalizedInUb(CodecUbWorkspace& ws, uint32_t H)
{
    const uint32_t W = ((H & (H - 1U)) == 0U) ? H : 512U;

    // Stage s = 1
    for (uint32_t base = 0U; base < H; base += 512U) {
        AscendC::Gather(ws.ubWork[base], ws.ubX[base], ws.ubXor1, 0U, 512);
        AscendC::Mul(ws.ubX[base], ws.ubX[base], ws.ubPm1, 512);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(ws.ubX, ws.ubWork, ws.ubX, H);
    AscendC::PipeBarrier<PIPE_V>();

    // Stage s = 2
    for (uint32_t base = 0U; base < H; base += 512U) {
        AscendC::Gather(ws.ubWork[base], ws.ubX[base], ws.ubXor2, 0U, 512);
        AscendC::Mul(ws.ubX[base], ws.ubX[base], ws.ubPm2, 512);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(ws.ubX, ws.ubWork, ws.ubX, H);
    AscendC::PipeBarrier<PIPE_V>();

    // Stage s = 4
    for (uint32_t base = 0U; base < H; base += 512U) {
        AscendC::Gather(ws.ubWork[base], ws.ubX[base], ws.ubXor4, 0U, 512);
        AscendC::Mul(ws.ubX[base], ws.ubX[base], ws.ubPm4, 512);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(ws.ubX, ws.ubWork, ws.ubX, H);
    AscendC::PipeBarrier<PIPE_V>();

    // Stage s = 8 (32B block-aligned!)
    for (uint32_t off = 0U; off < H; off += 2048U) {
        const uint32_t chunk = (H - off < 2048U) ? (H - off) : 2048U;
        const uint8_t reps = static_cast<uint8_t>(chunk / 16U);
        AscendC::Add(ws.ubWork[off], ws.ubX[off], ws.ubX[off + 8U], 8, reps,
                     AscendC::BinaryRepeatParams(1, 1, 1, 2, 2, 2));
        AscendC::Sub(ws.ubWork[off + 8U], ws.ubX[off], ws.ubX[off + 8U], 8, reps,
                     AscendC::BinaryRepeatParams(1, 1, 1, 2, 2, 2));
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(ws.ubX, ws.ubWork, 0.0f, H);
    AscendC::PipeBarrier<PIPE_V>();

    // Stage s = 16
    for (uint32_t off = 0U; off < H; off += 4096U) {
        const uint32_t chunk = (H - off < 4096U) ? (H - off) : 4096U;
        const uint8_t reps = static_cast<uint8_t>(chunk / 32U);
        AscendC::Add(ws.ubWork[off], ws.ubX[off], ws.ubX[off + 16U], 16, reps,
                     AscendC::BinaryRepeatParams(1, 1, 1, 4, 4, 4));
        AscendC::Sub(ws.ubWork[off + 16U], ws.ubX[off], ws.ubX[off + 16U], 16, reps,
                     AscendC::BinaryRepeatParams(1, 1, 1, 4, 4, 4));
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(ws.ubX, ws.ubWork, 0.0f, H);
    AscendC::PipeBarrier<PIPE_V>();

    // Stage s = 32
    {
        const uint8_t reps = static_cast<uint8_t>(H / 64U);
        AscendC::Add(ws.ubWork[0], ws.ubX[0], ws.ubX[32U], 32, reps, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        AscendC::Sub(ws.ubWork[32U], ws.ubX[0], ws.ubX[32U], 32, reps, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(ws.ubX, ws.ubWork, 0.0f, H);
    AscendC::PipeBarrier<PIPE_V>();

    // Stage s = 64
    {
        const uint8_t reps = static_cast<uint8_t>(H / 128U);
        AscendC::Add(ws.ubWork[0], ws.ubX[0], ws.ubX[64U], 64, reps,
                     AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        AscendC::Sub(ws.ubWork[64U], ws.ubX[0], ws.ubX[64U], 64, reps,
                     AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(ws.ubX, ws.ubWork, 0.0f, H);
    AscendC::PipeBarrier<PIPE_V>();

    // Stages s = 128 .. W/2
    for (uint32_t s = 128U; s < W; s <<= 1U) {
        for (uint32_t blk = 0U; blk < H; blk += 2U * s) {
            AscendC::Add(ws.ubWork[blk], ws.ubX[blk], ws.ubX[blk + s], s);
            AscendC::Sub(ws.ubWork[blk + s], ws.ubX[blk], ws.ubX[blk + s], s);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(ws.ubX, ws.ubWork, 0.0f, H);
        AscendC::PipeBarrier<PIPE_V>();
    }

    AscendC::Muls(ws.ubX, ws.ubX, GetInvSqrtFwhtWidth(W), H);
    AscendC::PipeBarrier<PIPE_V>();
}

CATLASS_DEVICE inline void BroadcastG128ToFull(const LocalTensor<float>& dstFull, const LocalTensor<float>& tmpG16,
                                               const LocalTensor<float>& srcG128, uint32_t H)
{
    const uint32_t numG128 = H / 128U;
    const uint8_t rep1 = static_cast<uint8_t>((numG128 + 7U) / 8U);
    AscendC::BrcbRepeatParams p1(1, 8);
    AscendC::Brcb<float>(tmpG16, srcG128, rep1, p1);
    AscendC::PipeBarrier<PIPE_V>();

    const uint32_t numG16 = H / 16U;
    const uint8_t rep2 = static_cast<uint8_t>(numG16 / 8U);
    AscendC::BrcbRepeatParams p2(2, 16);
    AscendC::Brcb<float>(dstFull, tmpG16, rep2, p2);
    AscendC::Brcb<float>(dstFull[8U], tmpG16, rep2, p2);
    AscendC::PipeBarrier<PIPE_V>();
}

// Encode up to 16 BF16 rows [rStart, rEnd) into IEEE FP8 E4M3FN + 16-element (32B) FP16 scale block.
// Calling per 16-row chunk guarantees 32B-aligned scale writes with zero cross-core cache-line sharing.
CATLASS_DEVICE inline void EncodeFp8Chunk16AndSend(
    GlobalTensor<bfloat16_t> const& srcBf16Gm, const LocalTensor<int32_t>& rowIdxUb, uint32_t rStart, uint32_t rEnd,
    uint32_t H, GlobalTensor<uint8_t>& dstFp8Gm, GlobalTensor<half>& dstScaleGm, CodecUbWorkspace& ws,
    uint32_t repeatFactor, bool useIdentityIdx = false)
{
    AscendC::Duplicate(ws.ubScaleF, 0.0f, 16);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<uint16_t> ubU16 = ws.ubHalf.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubTmp0 = ws.ubQi.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubSign16 = ubTmp0;
    LocalTensor<uint16_t> ubMag16 = ubTmp0[H];
    LocalTensor<int16_t> ubMagI16 = ubMag16.ReinterpretCast<int16_t>();
    LocalTensor<int16_t> ubMasksI16 = ws.ubWork.ReinterpretCast<int16_t>();
    LocalTensor<uint16_t> ubMask0 = ubMasksI16.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubMask1 = ubMasksI16[H].ReinterpretCast<uint16_t>();

    for (uint32_t r = rStart; r < rEnd; ++r) {
        const uint32_t lane = r - rStart;
        const uint32_t srcRow = useIdentityIdx ? r : static_cast<uint32_t>(rowIdxUb.GetValue(lane));
        AscendC::DataCopy(ws.ubBf16, srcBf16Gm[static_cast<uint64_t>(srcRow) * H], H);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Cast(ws.ubX, ws.ubBf16, AscendC::RoundMode::CAST_NONE, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(ws.ubWork, ws.ubX, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax(ws.ubWork, ws.ubWork, ws.ubWork, H);
        AscendC::PipeBarrier<PIPE_ALL>();
        const float maxAbs = ws.ubWork.GetValue(0);
        ws.ubScaleF.SetValue(lane, maxAbs);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Muls(ws.ubWork, ws.ubScaleF, 1.0f / 448.0f, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ws.ubScaleH, ws.ubWork, AscendC::RoundMode::CAST_RINT, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ws.ubWork, ws.ubScaleH, AscendC::RoundMode::CAST_NONE, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(ws.ubWork, ws.ubWork, 1e-12f, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(ws.ubWork[16U], 1.0f, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(ws.ubWork, ws.ubWork[16U], ws.ubWork, 16);
        AscendC::PipeBarrier<PIPE_ALL>();
        const float invScale = ws.ubWork.GetValue(lane);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Muls(ws.ubX, ws.ubX, invScale, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(ws.ubX, ws.ubX, -448.0f, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(ws.ubX, ws.ubX, 448.0f, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ws.ubX, ws.ubX, 0.00390625f, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ws.ubHalf, ws.ubX, AscendC::RoundMode::CAST_RINT, H);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Duplicate(ubMasksI16, static_cast<int16_t>(0x0080), H);
        AscendC::Duplicate(ubMasksI16[H], static_cast<int16_t>(0x7FFF), H);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::ShiftRight(ubSign16, ubU16, static_cast<uint16_t>(8), H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(ubSign16, ubSign16, ubMask0, H);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::And(ubMag16, ubU16, ubMask1, H);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::ShiftRight(ubMask1, ubMag16, static_cast<uint16_t>(7), H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(ubMasksI16, static_cast<int16_t>(0x0001), H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(ubMask1, ubMask1, ubMask0, H);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Adds(ubMagI16, ubMagI16, static_cast<int16_t>(0x003F), H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubMagI16, ubMagI16, ubMasksI16[H], H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(ubMagI16, ubMagI16, static_cast<int16_t>(0x3F00), H);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::ShiftRight(ubMag16, ubMag16, static_cast<uint16_t>(7), H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(ubU16, ubSign16, ubMag16, H);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(ws.ubX, ws.ubHalf, AscendC::RoundMode::CAST_NONE, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ws.ubX, ws.ubX, 16777216.0f, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ws.ubHalf, ws.ubX, AscendC::RoundMode::CAST_RINT, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ws.ubU8, ws.ubHalf, AscendC::RoundMode::CAST_NONE, H);
        AscendC::PipeBarrier<PIPE_ALL>();

        WriteGmWithSlowdown(dstFp8Gm, static_cast<uint64_t>(r) * H, ws.ubU8, H, repeatFactor);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::Muls(ws.ubScaleF, ws.ubScaleF, 1.0f / 448.0f, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubScaleH, ws.ubScaleF, AscendC::RoundMode::CAST_RINT, 16);
    AscendC::PipeBarrier<PIPE_ALL>();
    WriteGmWithSlowdown(dstScaleGm, static_cast<uint64_t>(rStart / 16U) * 16U, ws.ubScaleH, 16U, repeatFactor);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Decode one IEEE FP8 E4M3FN row into ws.ubX (float32, length H) and optionally cast to ws.ubBf16.
CATLASS_DEVICE inline void DecodeFp8RowToFloatUb(GlobalTensor<uint8_t> const& srcFp8Gm,
                                                 GlobalTensor<half> const& srcScaleGm, uint32_t r, uint32_t H,
                                                 CodecUbWorkspace& ws)
{
    const uint32_t chunkIdx = r / 16U;
    const uint32_t lane = r % 16U;
    AscendC::DataCopy(ws.ubU8, srcFp8Gm[static_cast<uint64_t>(r) * H], H);
    AscendC::DataCopy(ws.ubScaleH, srcScaleGm[static_cast<uint64_t>(chunkIdx) * 16U], 16U);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::Cast(ws.ubScaleF, ws.ubScaleH, AscendC::RoundMode::CAST_NONE, 16);
    AscendC::PipeBarrier<PIPE_ALL>();
    const float sc = ws.ubScaleF.GetValue(lane) * 256.0f;
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::Cast(ws.ubHalf, ws.ubU8, AscendC::RoundMode::CAST_NONE, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubX, ws.ubHalf, AscendC::RoundMode::CAST_NONE, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(ws.ubX, ws.ubX, 5.960464477539063e-08f, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubHalf, ws.ubX, AscendC::RoundMode::CAST_RINT, H);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<uint16_t> ubU16 = ws.ubHalf.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubTmp0 = ws.ubQi.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubSign16 = ubTmp0;
    LocalTensor<uint16_t> ubEm16 = ubTmp0[H];
    LocalTensor<int16_t> ubMasksI16 = ws.ubWork.ReinterpretCast<int16_t>();
    AscendC::Duplicate(ubMasksI16, static_cast<int16_t>(0x0080), H);
    AscendC::Duplicate(ubMasksI16[H], static_cast<int16_t>(0x007F), H);
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<uint16_t> ubMask0080 = ubMasksI16.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubMask007F = ubMasksI16[H].ReinterpretCast<uint16_t>();

    AscendC::And(ubSign16, ubU16, ubMask0080, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft(ubSign16, ubSign16, static_cast<uint16_t>(8), H);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::And(ubEm16, ubU16, ubMask007F, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft(ubEm16, ubEm16, static_cast<uint16_t>(7), H);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Or(ubU16, ubSign16, ubEm16, H);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Cast(ws.ubX, ws.ubHalf, AscendC::RoundMode::CAST_NONE, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(ws.ubX, ws.ubX, sc, H);
    AscendC::PipeBarrier<PIPE_V>();
}

// Native per-token symmetric INT8 + FP32 scale encoder for W8A8_DYNAMIC Tier-2 Rail.
// Processes 8 rows per chunk so FP32 scale writes are 8 * 4B = 32B aligned with zero false sharing.
CATLASS_DEVICE inline void EncodeInt8Chunk8AndSend(
    GlobalTensor<bfloat16_t> const& srcBf16Gm, const LocalTensor<int32_t>& rowIdxUb, uint32_t rStart, uint32_t rEnd,
    uint32_t H, GlobalTensor<int8_t>& dstInt8Gm, GlobalTensor<float>& dstScaleGm, CodecUbWorkspace& ws,
    uint32_t repeatFactor, bool useIdentityIdx = false)
{
    AscendC::Duplicate(ws.ubScaleF, 0.0f, 8);
    AscendC::PipeBarrier<PIPE_V>();
    LocalTensor<int8_t> ubI8 = ws.ubU8.ReinterpretCast<int8_t>();

    for (uint32_t r = rStart; r < rEnd; ++r) {
        const uint32_t lane = r - rStart;
        const uint32_t srcRow = useIdentityIdx ? r : static_cast<uint32_t>(rowIdxUb.GetValue(lane));
        AscendC::DataCopy(ws.ubBf16, srcBf16Gm[static_cast<uint64_t>(srcRow) * H], H);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Cast(ws.ubX, ws.ubBf16, AscendC::RoundMode::CAST_NONE, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(ws.ubWork, ws.ubX, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax(ws.ubWork, ws.ubWork, ws.ubWork, H);
        AscendC::PipeBarrier<PIPE_ALL>();

        const float maxAbs = ws.ubWork.GetValue(0);
        const float scale = maxAbs * (1.0f / 127.0f);
        ws.ubScaleF.SetValue(lane, scale);
        const float invScale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Muls(ws.ubX, ws.ubX, invScale, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(ws.ubX, ws.ubX, -127.0f, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(ws.ubX, ws.ubX, 127.0f, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ws.ubHalf, ws.ubX, AscendC::RoundMode::CAST_RINT, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubI8, ws.ubHalf, AscendC::RoundMode::CAST_RINT, H);
        AscendC::PipeBarrier<PIPE_ALL>();

        WriteGmWithSlowdown(dstInt8Gm, static_cast<uint64_t>(r) * H, ubI8, H, repeatFactor);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    WriteGmWithSlowdown(dstScaleGm, static_cast<uint64_t>(rStart / 8U) * 8U, ws.ubScaleF, 8U, repeatFactor);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Decode one per-token symmetric INT8 row + FP32 scale into ws.ubX (float32, length H).
CATLASS_DEVICE inline void DecodeInt8RowToFloatUb(GlobalTensor<int8_t> const& srcInt8Gm,
                                                  GlobalTensor<float> const& srcScaleGm, uint32_t r, uint32_t H,
                                                  CodecUbWorkspace& ws)
{
    const uint32_t chunkIdx = r / 8U;
    const uint32_t lane = r % 8U;
    LocalTensor<int8_t> ubI8 = ws.ubU8.ReinterpretCast<int8_t>();
    AscendC::DataCopy(ubI8, srcInt8Gm[static_cast<uint64_t>(r) * H], H);
    AscendC::DataCopy(ws.ubScaleF, srcScaleGm[static_cast<uint64_t>(chunkIdx) * 8U], 8U);
    AscendC::PipeBarrier<PIPE_ALL>();

    const float sc = ws.ubScaleF.GetValue(lane);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::Cast(ws.ubHalf, ubI8, AscendC::RoundMode::CAST_NONE, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubX, ws.ubHalf, AscendC::RoundMode::CAST_NONE, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(ws.ubX, ws.ubX, sc, H);
    AscendC::PipeBarrier<PIPE_V>();
}

// Encode one BF16 row with Signed FWHT + symmetric INT4-g128 and write directly to destination GM.
// i4ScStrideHalf = AlignUp(H / 128, 16) >= 16 halfs (32B-aligned per row!).
CATLASS_DEVICE inline void EncodeRotInt4G128RowAndSend(
    GlobalTensor<bfloat16_t> const& srcBf16Gm, uint32_t srcRow, uint32_t dstRow, uint32_t H,
    GlobalTensor<uint8_t>& dstPackedGm, GlobalTensor<half>& dstScaleGm, CodecUbWorkspace& ws, uint32_t repeatFactor)
{
    const uint32_t halfH = H / 2U;
    const uint32_t numGroups = H / 128U;
    const uint32_t scStrideHalf = AlignUp(numGroups, 16U);

    AscendC::DataCopy(ws.ubBf16, srcBf16Gm[static_cast<uint64_t>(srcRow) * H], H);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Cast(ws.ubX, ws.ubBf16, AscendC::RoundMode::CAST_NONE, H);
    AscendC::PipeBarrier<PIPE_V>();

    // Forward signed orthogonal rotation: y = FWHT(diag(sign) * x) / sqrt(W)
    ApplyDiagonalRandomSign(ws, H);
    FwhtNormalizedInUb(ws, H);

    // Group-128 abs-max scale
    AscendC::Abs(ws.ubWork, ws.ubX, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax<float>(ws.ubScaleF[256U], ws.ubWork, static_cast<int32_t>(H / 64U), 64, 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceMax<float>(ws.ubScaleF, ws.ubScaleF[256U], 16, static_cast<int32_t>(numGroups), 1, 1, 2,
                                   AscendC::ReduceOrder::ORDER_ONLY_VALUE);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Duplicate(ws.ubScaleH, static_cast<half>(0.0f), scStrideHalf);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(ws.ubScaleF, ws.ubScaleF, 1.0f / 7.0f, numGroups);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubScaleH, ws.ubScaleF, AscendC::RoundMode::CAST_RINT, numGroups);
    AscendC::PipeBarrier<PIPE_ALL>();

    WriteGmWithSlowdown(dstScaleGm, static_cast<uint64_t>(dstRow) * scStrideHalf, ws.ubScaleH, scStrideHalf,
                        repeatFactor);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::Cast(ws.ubScaleF, ws.ubScaleH, AscendC::RoundMode::CAST_NONE, numGroups);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(ws.ubScaleF, ws.ubScaleF, 1e-12f, numGroups);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(ws.ubScaleF[256U], 1.0f, numGroups);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(ws.ubScaleF, ws.ubScaleF[256U], ws.ubScaleF, numGroups);
    AscendC::PipeBarrier<PIPE_V>();

    BroadcastG128ToFull(ws.ubWork, ws.ubScaleF[256U], ws.ubScaleF, H);

    AscendC::Mul(ws.ubX, ws.ubX, ws.ubWork, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubQi, ws.ubX, AscendC::RoundMode::CAST_RINT, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubX, ws.ubQi, AscendC::RoundMode::CAST_NONE, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(ws.ubX, ws.ubX, -7.0f, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(ws.ubX, ws.ubX, 7.0f, H);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(ws.ubX, ws.ubX, 8.0f, H);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Muls(ws.ubWork, ws.ubX[halfH], 16.0f, halfH);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(ws.ubWork, ws.ubX, ws.ubWork, halfH);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubHalf, ws.ubWork, AscendC::RoundMode::CAST_NONE, halfH);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubU8, ws.ubHalf, AscendC::RoundMode::CAST_NONE, halfH);
    AscendC::PipeBarrier<PIPE_ALL>();

    WriteGmWithSlowdown(dstPackedGm, static_cast<uint64_t>(dstRow) * halfH, ws.ubU8, halfH, repeatFactor);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Decode one rot-INT4-g128 row into ws.ubX (float32, length H) after inverse signed FWHT.
CATLASS_DEVICE inline void DecodeRotInt4G128RowToFloatUb(GlobalTensor<uint8_t> const& srcPackedGm,
                                                         GlobalTensor<half> const& srcScaleGm, uint32_t r, uint32_t H,
                                                         CodecUbWorkspace& ws)
{
    const uint32_t halfH = H / 2U;
    const uint32_t numGroups = H / 128U;
    const uint32_t scStrideHalf = AlignUp(numGroups, 16U);

    AscendC::DataCopy(ws.ubU8, srcPackedGm[static_cast<uint64_t>(r) * halfH], halfH);
    AscendC::DataCopy(ws.ubScaleH, srcScaleGm[static_cast<uint64_t>(r) * scStrideHalf], scStrideHalf);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::Cast(ws.ubScaleF, ws.ubScaleH, AscendC::RoundMode::CAST_NONE, numGroups);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubHalf, ws.ubU8, AscendC::RoundMode::CAST_NONE, halfH);
    AscendC::PipeBarrier<PIPE_V>();
    // Use ws.ubQi reinterpreted as float[halfH] for temporary unpacked nibble float buffer
    LocalTensor<float> ubP = ws.ubQi.ReinterpretCast<float>();
    LocalTensor<int32_t> ubFloorI32 = ws.ubQi[halfH];
    AscendC::Cast(ubP, ws.ubHalf, AscendC::RoundMode::CAST_NONE, halfH);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Muls(ws.ubWork, ubP, 0.0625f, halfH);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ubFloorI32, ws.ubWork, AscendC::RoundMode::CAST_FLOOR, halfH);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ws.ubX[halfH], ubFloorI32, AscendC::RoundMode::CAST_NONE, halfH);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Muls(ws.ubWork, ws.ubX[halfH], 16.0f, halfH);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(ws.ubX, ubP, ws.ubWork, halfH);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(ws.ubX, ws.ubX, -8.0f, H);
    AscendC::PipeBarrier<PIPE_V>();

    BroadcastG128ToFull(ws.ubWork, ws.ubScaleF[256U], ws.ubScaleF, H);
    AscendC::Mul(ws.ubX, ws.ubX, ws.ubWork, H);
    AscendC::PipeBarrier<PIPE_V>();

    // Inverse signed orthogonal rotation: x_hat = diag(sign) * (FWHT(y_hat) / sqrt(W))
    FwhtNormalizedInUb(ws, H);
    ApplyDiagonalRandomSign(ws, H);
}

} // namespace Catlass::Gemm::Kernel::Tier2Codec

#endif // MEGA_MOE_TIER2_CODEC_HPP
