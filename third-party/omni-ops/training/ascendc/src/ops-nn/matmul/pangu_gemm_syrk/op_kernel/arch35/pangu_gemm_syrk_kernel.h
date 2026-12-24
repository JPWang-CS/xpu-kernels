/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef PANGU_GEMM_SYRK_KERNEL_H_
#define PANGU_GEMM_SYRK_KERNEL_H_

#include "kernel_operator.h"
#include <type_traits>

#if __has_include("pangu_gemm_syrk_tiling_data.h")
#include "pangu_gemm_syrk_tiling_data.h"
#else
#include "op_kernel/arch35/pangu_gemm_syrk_tiling_data.h"
#endif

namespace PanguGemmSyrk {
using namespace AscendC;

constexpr int32_t TILE_BF16_240 = 240;
constexpr int32_t TILE_BF16_256 = 256;
constexpr int32_t TILE_FP16_FP32 = 128;
constexpr int32_t K_L0_B16 = 64;
constexpr int32_t K_L0_F32 = 32;
constexpr int32_t B16_C0 = 16;
constexpr int32_t FP32_C0 = 8;
constexpr uint32_t FP32_VECTOR_ELEMENTS = AscendC::GetVecLen() / sizeof(float);
constexpr uint32_t QUEUE_DEPTH = 2;
constexpr uint16_t CROSS_CORE_SYNC_MODE = 4;
constexpr uint16_t EPILOGUE_READY = 8;
constexpr uint16_t EPILOGUE_DONE = 10;
constexpr uint16_t SECOND_AIV_FLAG_OFFSET = 16;
constexpr uint32_t UB_BYTES = 253952;

constexpr int32_t MATRIX_ALIGN = 16;
constexpr uint32_t COMPACT_ROW_AIV_ROWS = 120;
constexpr uint32_t COMPACT_COLUMN_AIV_ROWS = 128;
constexpr uint32_t COMPACT_GRAM_ROWS = 248;
constexpr uint32_t COMPACT_STRIP_ROWS = 32;

constexpr int32_t MIN_TAIL_EXTENT = 1024;
constexpr int32_t TILE_BF16_160 = 160;
constexpr int32_t TILE_BF16_176 = 176;
constexpr int32_t TILE_BF16_192 = 192;
constexpr int32_t TILE_BF16_208 = 208;
constexpr int32_t TILE_BF16_224 = 224;
constexpr int32_t KL1_BF16_128 = 128;
constexpr int32_t KL1_BF16_256 = 256;
constexpr int32_t HALF_TILE_SIZE = 128;
constexpr int32_t MAX_COPY_STRIDE = 65535;
constexpr int32_t MIN_BALANCED_TILES_PER_SIDE = 2;
constexpr int32_t AIVS_PER_AIC = 2;
constexpr int32_t LOWER_DIAGONAL_QUADRANT = 2;

// Work is counted in square half-tiles. Off-diagonal blocks cost four units,
// the wide diagonal band costs two, and the lower diagonal square costs one.
struct DiagonalBandSchedule {
    static constexpr int64_t FULL_TILE_UNITS = 4;
    static constexpr int64_t WIDE_BAND_UNITS = 2;
    static constexpr int64_t DIAGONAL_TILE_UNITS = 3;
    int64_t offDiagonalTiles;
    int64_t diagonalTiles;
    int64_t cores;
    int64_t unitsPerCore;

    __aicore__ inline DiagonalBandSchedule(int32_t batches, int32_t rows, int32_t coreCount)
    {
        const int64_t tilesPerSide = rows / TILE_BF16_256;
        cores = coreCount;
        diagonalTiles = tilesPerSide * batches;
        offDiagonalTiles = diagonalTiles * (tilesPerSide - 1) / WIDE_BAND_UNITS;
        const int64_t offDiagonalBound = FULL_TILE_UNITS * ((offDiagonalTiles + cores - 1) / cores);
        const int64_t wideBandBound = WIDE_BAND_UNITS *
                                      ((WIDE_BAND_UNITS * offDiagonalTiles + diagonalTiles + cores - 1) / cores);
        const int64_t totalWorkBound = (FULL_TILE_UNITS * offDiagonalTiles + DIAGONAL_TILE_UNITS * diagonalTiles +
                                        cores - 1) /
                                       cores;
        unitsPerCore = totalWorkBound > wideBandBound ? totalWorkBound : wideBandBound;
        unitsPerCore = unitsPerCore > offDiagonalBound ? unitsPerCore : offDiagonalBound;
    }

    __aicore__ inline bool ImprovesBalance() const
    {
        constexpr int64_t maxUnits = 2147483647;
        return FULL_TILE_UNITS * (offDiagonalTiles + diagonalTiles) <= maxUnits &&
               unitsPerCore < FULL_TILE_UNITS * ((offDiagonalTiles + diagonalTiles + cores - 1) / cores);
    }

    __aicore__ inline void GetBandPrefix(int32_t coreEnd, int32_t& wideBandCount, int32_t& squareCount) const
    {
        const int64_t extraTileCores = offDiagonalTiles % cores;
        const int64_t assignedOffDiagonalTiles = coreEnd * (offDiagonalTiles / cores) +
                                                 (coreEnd < extraTileCores ? coreEnd : extraTileCores);
        const int64_t totalWideSlots = cores * (unitsPerCore / WIDE_BAND_UNITS) - WIDE_BAND_UNITS * offDiagonalTiles;
        const int64_t availableWideSlots = coreEnd * (unitsPerCore / WIDE_BAND_UNITS) -
                                           WIDE_BAND_UNITS * assignedOffDiagonalTiles;
        wideBandCount = static_cast<int32_t>(availableWideSlots * diagonalTiles / totalWideSlots);
        const int64_t totalSquareSlots = cores * unitsPerCore - FULL_TILE_UNITS * offDiagonalTiles -
                                         WIDE_BAND_UNITS * diagonalTiles;
        const int64_t availableSquareSlots = coreEnd * unitsPerCore - FULL_TILE_UNITS * assignedOffDiagonalTiles -
                                             WIDE_BAND_UNITS * wideBandCount;
        squareCount = static_cast<int32_t>(availableSquareSlots * diagonalTiles / totalSquareSlots);
    }
};

__aicore__ inline bool CanUseHalfTiles(const PanguGemmSyrkTilingData& tiling)
{
    return tiling.tile == TILE_BF16_256 && tiling.rows > tiling.tile && tiling.rows % tiling.tile == 0 &&
           tiling.rows <= MAX_COPY_STRIDE && tiling.kL1 == KL1_BF16_128 && tiling.baseK == K_L0_B16 &&
           tiling.reduce >= QUEUE_DEPTH * KL1_BF16_128 && tiling.reduce % KL1_BF16_128 == 0 &&
           tiling.stride == tiling.reduce && tiling.stride <= MAX_COPY_STRIDE && tiling.trans == 0 &&
           tiling.cores > 0 && tiling.alpha == 1.0f && tiling.beta == 0.0f && tiling.inplace == 0 &&
           tiling.sameView == 0 && DiagonalBandSchedule(tiling.batches, tiling.rows, tiling.cores).ImprovesBalance();
}

__aicore__ inline bool CanStreamResidual(const PanguGemmSyrkTilingData& tiling)
{
    if (tiling.beta == 0.0f || tiling.mirror != 0 || tiling.trans != 0 || tiling.stride != tiling.reduce ||
        tiling.rows > MAX_COPY_STRIDE || tiling.rows % B16_C0 != 0) {
        return false;
    }
    const int32_t tailRows = tiling.rows % tiling.tile;
    if (tiling.tile == TILE_BF16_224 || tiling.tile == TILE_BF16_208) {
        return tailRows == 0;
    }
    const bool supportsTail = tiling.tile == TILE_BF16_176 || tiling.tile == TILE_BF16_192 ||
                              tiling.tile == TILE_BF16_240 || tiling.tile == TILE_BF16_256;
    return supportsTail && (tailRows == 0 || tailRows >= QUEUE_DEPTH * MATRIX_ALIGN);
}

template <int32_t TileSize>
constexpr bool HasMirrorSlots = TileSize == TILE_BF16_176 || TileSize == TILE_BF16_192;

__aicore__ inline bool UseDoubleBufferedMirror(const PanguGemmSyrkTilingData& tiling)
{
    const bool shortTile = tiling.tile == TILE_BF16_176 || tiling.tile == TILE_BF16_192;
    return shortTile && tiling.rows == tiling.reduce && tiling.trans == 0 && tiling.stride == tiling.rows &&
           tiling.mirror != 0;
}

struct TailTileTasks {
    int64_t taskIndex;
    int64_t taskCount;
    int64_t lightCorePrefix;
    int32_t lightCoreCount;
    int32_t cores;

    __aicore__ inline TailTileTasks(int32_t batches, int32_t rows, int32_t tileSize, int32_t coreIndex,
                                    int32_t coreCount)
        : taskIndex(0), taskCount(0), lightCorePrefix(0), lightCoreCount(coreCount), cores(coreCount)
    {
        if (tileSize <= 0 || coreCount <= 0) {
            return;
        }
        const int32_t tailRows = rows % tileSize;
        if (tailRows == 0) {
            return;
        }
        const int32_t fullTilesPerSide = rows / tileSize;
        const int64_t fullTileCount = static_cast<int64_t>(batches) * fullTilesPerSide * (fullTilesPerSide + 1) / 2;
        lightCoreCount = cores - static_cast<int32_t>(fullTileCount % cores);
        const int32_t tailRank = (coreIndex + lightCoreCount) % cores;
        taskCount = static_cast<int64_t>(batches) * (fullTilesPerSide + 1);
        const int32_t maxLightRounds = (tileSize + tailRows / 2) / tailRows;
        const int64_t tailRounds = taskCount / lightCoreCount;
        lightCorePrefix = (tailRounds < maxLightRounds ? tailRounds : maxLightRounds) * lightCoreCount;
        taskIndex = tailRank < lightCoreCount ? tailRank : lightCorePrefix + tailRank;
    }

    __aicore__ inline void Next() { taskIndex += taskIndex < lightCorePrefix ? lightCoreCount : cores; }
};

template <typename ElementType>
constexpr int32_t K_C0 = sizeof(ElementType) == sizeof(float) ? FP32_C0 : B16_C0;

template <typename ElementType>
constexpr int32_t K_L0 = sizeof(ElementType) == sizeof(float) ? K_L0_F32 : K_L0_B16;

__aicore__ inline bool CanBalanceTailResidual(const PanguGemmSyrkTilingData& tiling)
{
    constexpr int64_t minWaves = 8;
    constexpr int64_t minDiagonalsPerHeavyCore = 2;
    if (tiling.tile == TILE_BF16_176) {
        const int64_t side = tiling.rows / tiling.tile;
        const int64_t full = side * (side + 1) / 2;
        if (tiling.batches != 1 || tiling.cores <= 0 || side < MIN_BALANCED_TILES_PER_SIDE || full < tiling.cores ||
            tiling.trans != 0 ||
            tiling.stride != tiling.reduce || tiling.rows % tiling.tile == 0 || tiling.rows % B16_C0 != 0 ||
            tiling.kL1 != KL1_BF16_256 || tiling.reduce % KL1_BF16_256 != 0) {
            return false;
        }
        const int64_t heavy = full % tiling.cores;
        return heavy > 0 && side >= heavy && side + 1 <= tiling.cores - heavy;
    }
    if (tiling.tile != TILE_BF16_240 || tiling.rows % tiling.tile == 0 || tiling.sameView != 0 || tiling.cores <= 0 ||
        tiling.kL1 != KL1_BF16_256 || tiling.reduce % tiling.kL1 != 0 || tiling.baseK != K_L0_B16 ||
        !CanStreamResidual(tiling)) {
        return false;
    }
    const int64_t fullTilesPerSide = tiling.rows / tiling.tile;
    const int64_t diagonalTiles = tiling.batches * fullTilesPerSide;
    const int64_t fullTileCount = diagonalTiles * (fullTilesPerSide + 1) / 2;
    const int64_t heavyCoreCount = fullTileCount % tiling.cores;
    if (fullTilesPerSide < MIN_BALANCED_TILES_PER_SIDE || fullTileCount / tiling.cores < minWaves ||
        heavyCoreCount == 0 ||
        diagonalTiles < minDiagonalsPerHeavyCore * heavyCoreCount) {
        return false;
    }
    const TailTileTasks firstHeavyCoreTails(tiling.batches, tiling.rows, tiling.tile, 0, tiling.cores);
    return firstHeavyCoreTails.taskIndex >= firstHeavyCoreTails.taskCount;
}

__aicore__ inline bool CanBalanceFullTileResidual(const PanguGemmSyrkTilingData& tiling)
{
    const bool alignedResidualTile = (tiling.tile == TILE_BF16_192 && tiling.sameView == 0) ||
                                     (tiling.tile == TILE_BF16_224 && (tiling.sameView == 0 || tiling.mirror != 0));
    const bool tail192 = tiling.tile == TILE_BF16_192 && tiling.batches == 1 && tiling.rows % tiling.tile != 0;
    if ((!alignedResidualTile && tiling.tile != TILE_BF16_256) || tiling.rows <= tiling.tile ||
        (!tail192 && tiling.rows % tiling.tile != 0) || tiling.baseK != K_L0_B16 || tiling.cores <= 0 ||
        (tiling.kL1 != KL1_BF16_128 && tiling.kL1 != KL1_BF16_256) || tiling.reduce % tiling.kL1 != 0) {
        return false;
    }
    const bool mirror = tiling.mirror != 0 && tiling.trans == 0 && tiling.rows == tiling.reduce &&
                        tiling.stride == tiling.reduce && tiling.rows <= MAX_COPY_STRIDE;
    if (!mirror && (tiling.sameView != 0 || !CanStreamResidual(tiling))) {
        return false;
    }
    const int64_t fullTilesPerSide = tiling.rows / tiling.tile;
    const int64_t diagonalTiles = fullTilesPerSide * tiling.batches;
    const int64_t fullTileCount = diagonalTiles * (fullTilesPerSide + 1) / 2;
    const int64_t heavyCoreCount = fullTileCount % tiling.cores;
    if (fullTileCount < tiling.cores || heavyCoreCount == 0 || diagonalTiles < heavyCoreCount) {
        return false;
    }
    if (tail192) {
        const int64_t tails = fullTilesPerSide + 1;
        constexpr int64_t longReductionRatio = 4;
        return tiling.kL1 == KL1_BF16_256 && fullTilesPerSide >= MIN_BALANCED_TILES_PER_SIDE &&
               tails <= tiling.cores - heavyCoreCount &&
               tiling.reduce < longReductionRatio * tiling.rows;
    }
    if (alignedResidualTile) {
        constexpr int64_t minDiagonalsPerHeavyCore = 2;
        return diagonalTiles >= minDiagonalsPerHeavyCore * heavyCoreCount;
    }
    constexpr int64_t quarters = 4;
    constexpr int64_t minWaves = 8;
    const bool enoughDiagonals = quarters * heavyCoreCount <= diagonalTiles &&
                                 quarters * heavyCoreCount <= tiling.cores;
    const bool longReduction = tiling.reduce >= quarters * tiling.rows;
    const bool singleBatchDeepQueue = tiling.batches == 1 && diagonalTiles <= tiling.cores &&
                                      fullTileCount / tiling.cores >= minWaves;
    return mirror || enoughDiagonals || longReduction || singleBatchDeepQueue;
}

template <int32_t TileSize>
struct UpperTriangleTasks {
    int32_t tilesPerSide;
    int32_t batch;
    int32_t row;
    int32_t col;
    int32_t remaining;
    int32_t taskStride;
    int32_t nextDiagonalIndex{0};
    int32_t diagonalCount{0};
    bool balancedResidual{false};

    __aicore__ inline void AdvanceDiagonal()
    {
        batch = nextDiagonalIndex / tilesPerSide;
        row = nextDiagonalIndex % tilesPerSide;
        col = row;
        ++nextDiagonalIndex;
    }

    __aicore__ inline void AssignBalancedResidualTasks(int32_t batches, int32_t coreIndex, int32_t cores,
                                                       int32_t heavyCoreCount, int64_t tasksPerCore)
    {
        constexpr int64_t quarters = 4;
        const int64_t diagonalTiles = static_cast<int64_t>(batches) * tilesPerSide;
        const int64_t heavyTasks = tasksPerCore + 1;
        const int64_t diagonalLimit = TileSize == TILE_BF16_240 || heavyTasks < quarters ? heavyTasks : quarters;
        const int64_t heavyDiagonalCapacity = diagonalLimit * heavyCoreCount;
        const int64_t minReservedDiagonals = diagonalTiles - tasksPerCore * (cores - heavyCoreCount);
        const int64_t preferredDiagonals = heavyDiagonalCapacity < diagonalTiles ? heavyDiagonalCapacity :
                                                                                   diagonalTiles;
        const int64_t reservedDiagonals = minReservedDiagonals > preferredDiagonals ? minReservedDiagonals :
                                                                                      preferredDiagonals;
        const bool isHeavyCore = coreIndex < heavyCoreCount;
        const int32_t coreInGroup = isHeavyCore ? coreIndex : coreIndex - heavyCoreCount;
        const int32_t groupSize = isHeavyCore ? heavyCoreCount : cores - heavyCoreCount;
        const int64_t groupDiagonals = isHeavyCore ? reservedDiagonals : diagonalTiles - reservedDiagonals;
        const int64_t firstDiagonal = groupDiagonals * coreInGroup / groupSize;
        nextDiagonalIndex = static_cast<int32_t>((isHeavyCore ? 0 : reservedDiagonals) + firstDiagonal);
        diagonalCount = static_cast<int32_t>(groupDiagonals * (coreInGroup + 1) / groupSize - firstDiagonal);
        balancedResidual = true;
        if (diagonalCount == remaining) {
            AdvanceDiagonal();
            return;
        }
        const int64_t pairsPerBatch = static_cast<int64_t>(tilesPerSide) * (tilesPerSide - 1) / 2;
        const int64_t firstPair = coreIndex * tasksPerCore + (isHeavyCore ? coreIndex : heavyCoreCount) -
                                  nextDiagonalIndex;
        batch = static_cast<int32_t>(firstPair / pairsPerBatch);
        int64_t pairOffset = firstPair % pairsPerBatch;
        while (pairOffset >= tilesPerSide - row - 1) {
            pairOffset -= tilesPerSide - row - 1;
            ++row;
        }
        col = row + 1 + static_cast<int32_t>(pairOffset);
    }

    __aicore__ inline UpperTriangleTasks(int32_t batches, int32_t side, int32_t coreIndex, int32_t cores,
                                         bool stridedSchedule, bool balanceResidualTasks = false)
        : tilesPerSide(side),
          batch(0),
          row(0),
          col(0),
          remaining(0),
          taskStride(stridedSchedule ? cores : 1)
    {
        if (side <= 0 || cores <= 0) {
            return;
        }
        const int64_t tasksPerBatch = static_cast<int64_t>(tilesPerSide) * (tilesPerSide + 1) / 2;
        const int64_t totalTasks = static_cast<int64_t>(batches) * tasksPerBatch;
        const int32_t extraTileCores = static_cast<int32_t>(totalTasks % cores);
        const int64_t tasksPerCore = totalTasks / cores;
        remaining = static_cast<int32_t>(tasksPerCore + (coreIndex < extraTileCores ? 1 : 0));
        if (remaining == 0) {
            return;
        }
        if constexpr (TileSize == TILE_BF16_256 || TileSize == TILE_BF16_192 || TileSize == TILE_BF16_224 ||
                      TileSize == TILE_BF16_240 || TileSize == TILE_BF16_176) {
            if (balanceResidualTasks) {
                AssignBalancedResidualTasks(batches, coreIndex, cores, extraTileCores, tasksPerCore);
                return;
            }
        }
        const int64_t firstTask = stridedSchedule ? coreIndex :
                                                    static_cast<int64_t>(coreIndex) * tasksPerCore +
                                                        (coreIndex < extraTileCores ? coreIndex : extraTileCores);
        int64_t taskOffset = firstTask;
        if (firstTask >= tasksPerBatch) {
            batch = static_cast<int32_t>(firstTask / tasksPerBatch);
            taskOffset %= tasksPerBatch;
        }
        while (taskOffset >= tilesPerSide - row) {
            taskOffset -= tilesPerSide - row;
            ++row;
        }
        col = row + taskOffset;
    }

    __aicore__ inline void Next()
    {
        --remaining;
        if (remaining == 0) {
            return;
        }
        if constexpr (TileSize == TILE_BF16_256 || TileSize == TILE_BF16_192 || TileSize == TILE_BF16_224 ||
                      TileSize == TILE_BF16_240 || TileSize == TILE_BF16_176) {
            if (balancedResidual) {
                if (remaining <= diagonalCount) {
                    AdvanceDiagonal();
                } else if (++col == tilesPerSide) {
                    if (++row == tilesPerSide - 1) {
                        ++batch;
                        row = 0;
                    }
                    col = row + 1;
                }
                return;
            }
        }
        col += taskStride;
        while (col >= tilesPerSide) {
            col -= tilesPerSide;
            if (++row == tilesPerSide) {
                ++batch;
                row = 0;
            }
            col += row;
        }
    }
};

constexpr Reg::CastTrait CAST_TO_FLOAT = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::UNKNOWN};

constexpr Reg::CastTrait CAST_FROM_FLOAT = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

template <typename ElementType, bool HasResidual, bool ScaleGram>
__simd_vf__ inline void ScaleAddTile(__ubuf__ float* gram, __ubuf__ ElementType* residual, float alpha, float beta,
                                     uint32_t elements)
{
    uint32_t remaining = elements;
    for (uint32_t elementOffset = 0; elementOffset < elements; elementOffset += FP32_VECTOR_ELEMENTS) {
        auto mask = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<float> gramReg;
        Reg::LoadAlign(gramReg, gram + elementOffset);
        if constexpr (ScaleGram) {
            Reg::Muls(gramReg, gramReg, alpha, mask);
        }
        if constexpr (HasResidual) {
            Reg::RegTensor<float> residualReg;
            if constexpr (std::is_same_v<ElementType, float>) {
                Reg::LoadAlign(residualReg, residual + elementOffset);
            } else {
                Reg::RegTensor<ElementType> packedValues;
                Reg::LoadAlign<ElementType, Reg::LoadDist::DIST_UNPACK_B16>(packedValues, residual + elementOffset);
                Reg::Cast<float, ElementType, CAST_TO_FLOAT>(residualReg, packedValues, mask);
            }
            Reg::Muls(residualReg, residualReg, beta, mask);
            Reg::Add(gramReg, gramReg, residualReg, mask);
        }
        if constexpr (std::is_same_v<ElementType, float>) {
            Reg::StoreAlign<float>(residual + elementOffset, gramReg, mask);
        } else {
            Reg::RegTensor<ElementType> packedValues;
            Reg::Cast<ElementType, float, CAST_FROM_FLOAT>(packedValues, gramReg, mask);
            Reg::StoreAlign<ElementType, Reg::StoreDist::DIST_PACK_B32>(residual + elementOffset, packedValues, mask);
        }
    }
}

template <typename ElementType, int32_t TileSize, bool MirrorResidual>
constexpr uint32_t EpilogueSlots = !MirrorResidual && sizeof(ElementType) == 2 &&
                                           (TileSize == TILE_BF16_176 || TileSize == TILE_BF16_192 ||
                                            TileSize == TILE_BF16_208 || TileSize == TILE_BF16_224 ||
                                            TileSize == TILE_BF16_240) ?
                                       2 :
                                       1;

template <typename ElementType, int32_t TileSize, bool MirrorResidual>
constexpr uint32_t TileSlotElements = EpilogueSlots<ElementType, TileSize, MirrorResidual> == 2 ?
                                          ((TileSize / 2 + MATRIX_ALIGN - 1) / MATRIX_ALIGN) * MATRIX_ALIGN * TileSize :
                                          TileSize * TileSize / 2;

template <CO2Layout Layout>
constexpr FixpipeConfig EPILOGUE_CONFIG{Layout, true};

__aicore__ inline void WaitForEpilogue(uint16_t slot)
{
    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_DONE + slot);
    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_DONE + slot + SECOND_AIV_FLAG_OFFSET);
}

template <int32_t TileSize, CO2Layout Layout, int32_t Slots, int32_t SlotElements, bool CompactTile240 = false>
__aicore__ inline void PublishTile(LocalTensor<float> accumulator, uint32_t& sequence, uint16_t rows, uint16_t cols,
                                   bool drainPipelines)
{
    const uint16_t slot = sequence % Slots;
    if (sequence >= Slots) {
        WaitForEpilogue(slot);
    }
    static_assert(!CompactTile240 || (Slots == QUEUE_DEPTH && COMPACT_ROW_AIV_ROWS == TileSize / 2 &&
                                      COMPACT_COLUMN_AIV_ROWS * TileSize == SlotElements &&
                                      COMPACT_ROW_AIV_ROWS + COMPACT_COLUMN_AIV_ROWS == COMPACT_GRAM_ROWS),
                  "Compact Gram slots must fit the row-major and column-major AIV strips");
    uint32_t targetOffsetBytes = slot * SlotElements * sizeof(float);
    uint32_t targetElements = SlotElements;
    if constexpr (CompactTile240) {
        constexpr uint32_t rowCount = COMPACT_ROW_AIV_ROWS;
        constexpr uint32_t columnCount = COMPACT_COLUMN_AIV_ROWS;
        const uint32_t targetRows = Layout == CO2Layout::ROW_MAJOR ? rowCount : columnCount;
        const uint32_t offsetRows = slot == 0 ? 0 : (Layout == CO2Layout::ROW_MAJOR ? columnCount : rowCount);
        targetOffsetBytes = offsetRows * TileSize * sizeof(float);
        targetElements = targetRows * TileSize;
    }
    LocalTensor<float> target(TPosition::VECIN, targetOffsetBytes, targetElements);
    if (drainPipelines) {
        PipeBarrier<PIPE_ALL>();
    }
    if constexpr (Layout == CO2Layout::COLUMN_MAJOR) {
        const uint16_t firstAivColumns = (cols / 2 + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN;
        FixpipeParamsC310<Layout> params(firstAivColumns, rows, rows, rows);
        params.params.dnNum = 1;
        params.params.srcNzC0Stride = 1;
        Fixpipe<float, float, EPILOGUE_CONFIG<Layout>>(target, accumulator, params);
        if (cols > firstAivColumns) {
            params.nSize = cols - firstAivColumns;
            params.subBlockId = true;
            Fixpipe<float, float, EPILOGUE_CONFIG<Layout>>(target, accumulator[firstAivColumns * rows], params);
        }
    } else {
        FixpipeParamsC310<Layout> params(cols, rows, rows, cols);
        params.dualDstCtl = 1;
        params.params.ndNum = 1;
        Fixpipe<float, float, EPILOGUE_CONFIG<Layout>>(target, accumulator, params);
    }
    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_READY + slot);
    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_READY + slot + SECOND_AIV_FLAG_OFFSET);
    ++sequence;
}

template <typename ElementType>
__aicore__ inline void CopyResidualStrip(LocalTensor<ElementType> staging, GlobalTensor<ElementType> residual,
                                         uint64_t offset, uint16_t stripRowCount, uint32_t cols, uint32_t rowPitch,
                                         int32_t matrixStride)
{
    const uint32_t rowBytes = cols * sizeof(ElementType);
    const int64_t rowGapBytes = static_cast<int64_t>(matrixStride - cols) * sizeof(ElementType);
    // DataCopyPad aligns each UB row up to 32B, so add only whole remaining blocks.
    const int64_t ubGapBlocks = (rowPitch - cols) / K_C0<ElementType>;
    DataCopyPadExtParams<ElementType> pad{false, 0, 0, 0};
    DataCopyExtParams load{stripRowCount, rowBytes, rowGapBytes, ubGapBlocks, 0};
    DataCopyPad(staging, residual[offset], load, pad);
}

template <int32_t TileSize>
__aicore__ inline bool CanStreamMirror(const PanguGemmSyrkTilingData& tiling)
{
    return tiling.mirror != 0 && tiling.trans == 0 && tiling.rows == tiling.reduce && tiling.stride == tiling.rows &&
           tiling.rows <= MAX_COPY_STRIDE && tiling.rows % B16_C0 == 0 &&
           (TileSize == TILE_BF16_256 || (TileSize == TILE_BF16_224 && tiling.rows % TileSize == 0));
}

template <int32_t TileSize>
struct EpilogueTasks {
    int32_t batch{0};
    int32_t tileRow{0};
    int32_t tileColumn{0};
    int32_t fullTilesPerSide;
    TailTileTasks tailTasks;
    UpperTriangleTasks<TileSize> tasks;

    __aicore__ inline EpilogueTasks(const PanguGemmSyrkTilingData& tiling, int32_t coreIndex, bool stridedSchedule,
                                    bool balanceResidualTasks = false)
        : fullTilesPerSide(tiling.rows / TileSize),
          tailTasks(tiling.batches, tiling.rows, TileSize, coreIndex, tiling.cores),
          tasks(tiling.batches, fullTilesPerSide, coreIndex, tiling.cores, stridedSchedule,
                balanceResidualTasks)
    {}

    __aicore__ inline bool Next()
    {
        if (tasks.remaining > 0) {
            batch = tasks.batch;
            tileRow = tasks.row;
            tileColumn = tasks.col;
            tasks.Next();
            return true;
        }
        if (tailTasks.taskIndex >= tailTasks.taskCount) {
            return false;
        }
        const int32_t tailTilesPerBatch = fullTilesPerSide + 1;
        batch = static_cast<int32_t>(tailTasks.taskIndex / tailTilesPerBatch);
        tileRow = static_cast<int32_t>(tailTasks.taskIndex % tailTilesPerBatch);
        tileColumn = fullTilesPerSide;
        tailTasks.Next();
        return true;
    }
};

template <int32_t TileSize>
struct EpilogueRange {
    int32_t outputTileRow;
    int32_t outputTileColumn;
    uint32_t cols;
    uint32_t rowPitch;
    uint32_t rowBegin;
    uint32_t rowEnd;

    __aicore__ inline EpilogueRange(int32_t size, int32_t tileRow, int32_t tileColumn, int32_t pass)
    {
        outputTileRow = pass == 0 ? tileRow : tileColumn;
        outputTileColumn = pass == 0 ? tileColumn : tileRow;
        const int32_t remainingRows = size - outputTileRow * TileSize;
        const int32_t remainingCols = size - outputTileColumn * TileSize;
        const uint32_t rows = remainingRows < TileSize ? remainingRows : TileSize;
        cols = remainingCols < TileSize ? remainingCols : TileSize;
        const uint32_t alignedRows = (rows + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN;
        rowPitch = (cols + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN;
        const uint32_t firstAivRows = pass == 0 ?
                                          alignedRows / 2 :
                                          (alignedRows / 2 + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN;
        const bool isSecondAiv = GetSubBlockIdx() != 0;
        rowBegin = isSecondAiv ? firstAivRows : 0;
        rowEnd = isSecondAiv || firstAivRows > rows ? rows : firstAivRows;
    }

    __aicore__ inline uint64_t Offset(int32_t batch, int32_t size, uint32_t row) const
    {
        return (static_cast<uint64_t>(batch) * size + outputTileRow * TileSize + row) * size +
               outputTileColumn * TileSize;
    }
};

template <typename ElementType>
__aicore__ inline void ScaleEpilogueStrip(__ubuf__ float* gramStrip, LocalTensor<ElementType> staging,
                                          const PanguGemmSyrkTilingData& tiling, uint32_t elements)
{
    auto values = reinterpret_cast<__ubuf__ ElementType*>(staging.GetPhyAddr());
    if (tiling.beta != 0.0f) {
        PipeBarrier<PIPE_ALL>();
        ScaleAddTile<ElementType, true, true>(gramStrip, values, tiling.alpha, tiling.beta, elements);
    } else if (tiling.alpha == 1.0f) {
        ScaleAddTile<ElementType, false, false>(gramStrip, values, tiling.alpha, tiling.beta, elements);
    } else {
        ScaleAddTile<ElementType, false, true>(gramStrip, values, tiling.alpha, tiling.beta, elements);
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename ElementType>
__aicore__ inline void StoreEpilogueStrip(GlobalTensor<ElementType> output, LocalTensor<ElementType> staging,
                                          uint64_t offset, uint16_t stripRowCount, uint32_t cols, uint32_t rowPitch,
                                          int32_t matrixStride)
{
    const uint32_t rowBytes = cols * sizeof(ElementType);
    const int64_t rowGapBytes = static_cast<int64_t>(matrixStride - cols) * sizeof(ElementType);
    // DataCopyPad aligns each UB row up to 32B, so add only whole remaining blocks.
    const int64_t ubGapBlocks = (rowPitch - cols) / K_C0<ElementType>;
    DataCopyExtParams store{stripRowCount, rowBytes, ubGapBlocks, rowGapBytes, 0};
    DataCopyPad(output[offset], staging, store);
}

template <typename ElementType, int32_t TileSize>
__aicore__ inline void StoreMirrorStrip(GlobalTensor<ElementType> output, LocalTensor<ElementType> mirror,
                                        int32_t size, int32_t batch, const EpilogueRange<TileSize>& area,
                                        uint32_t row, uint16_t stripRowCount)
{
    PipeBarrier<PIPE_ALL>();
    const uint64_t lowerOffset =
        (static_cast<uint64_t>(batch) * size + area.outputTileColumn * TileSize) * size +
        area.outputTileRow * TileSize + row;
    const uint32_t mirrorBytes = stripRowCount * sizeof(ElementType);
    const int64_t mirrorGap = static_cast<int64_t>(size - stripRowCount) *
                              static_cast<int64_t>(sizeof(ElementType));
    DataCopyExtParams mirrorStore{static_cast<uint16_t>(area.cols), mirrorBytes, 0, mirrorGap, 0};
    DataCopyPad(output[lowerOffset], mirror, mirrorStore);
}

template <typename ElementType, int32_t TileSize, bool MirrorResidual>
__aicore__ inline void RunEpilogueBf16(GM_ADDR residualGm, GM_ADDR outputGm, const PanguGemmSyrkTilingData& tiling,
                                       bool stridedSchedule)
{
    constexpr uint32_t slots = EpilogueSlots<ElementType, TileSize, MirrorResidual>;
    constexpr uint32_t slotElements = TileSlotElements<ElementType, TileSize, MirrorResidual>;
    constexpr bool compactTile240 = std::is_same_v<ElementType, bfloat16_t> && TileSize == TILE_BF16_240 &&
                                    !MirrorResidual;
    constexpr uint32_t stripRows = MirrorResidual ?
                                       K_C0<ElementType> :
                                       (compactTile240 ?
                                            COMPACT_STRIP_ROWS :
                                            (TileSize == TILE_BF16_240 ?
                                                 K_C0<ElementType> :
                                                 (TileSize / 2 + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN));
    constexpr uint32_t residualBytes = stripRows * TileSize * sizeof(ElementType);
    constexpr uint32_t slotBytes = slots * slotElements * sizeof(float);
    constexpr uint32_t gramBytes = compactTile240 ? COMPACT_GRAM_ROWS * TileSize * sizeof(float) : slotBytes;
    static_assert(
        stripRows * TileSize <= slotElements && gramBytes + (MirrorResidual ? 2 : 1) * residualBytes <= UB_BYTES,
        "BF16 strips must fit one Gram slot and the complete layout must fit A5 UB");

    TPipe pipe;
    constexpr bool fixedHalfTile = TileSize == TILE_BF16_224;
    const bool streamResidual = !MirrorResidual && CanStreamResidual(tiling);
    uint32_t stripSequence = 0;
    uint32_t activeSlots = slots;
    uint32_t activeStripRows = stripRows;
    uint32_t stagingOffsetBytes = gramBytes;
    uint32_t mirrorOffsetBytes = slotBytes + residualBytes;
    if constexpr (MirrorResidual && HasMirrorSlots<TileSize>) {
        constexpr uint32_t halfRows = (TileSize / 2 + B16_C0 - 1) / B16_C0 * B16_C0;
        constexpr uint32_t twoGrams = QUEUE_DEPTH * slotElements * sizeof(float);
        constexpr uint32_t halfBytes = halfRows * TileSize * sizeof(ElementType);
        static_assert(twoGrams + 2 * halfBytes <= UB_BYTES && halfRows % B16_C0 == 0,
                      "Double-buffered mirror requires C0-aligned half tiles that fit in A5 UB");
        if (UseDoubleBufferedMirror(tiling)) {
            activeSlots = QUEUE_DEPTH;
            activeStripRows = halfRows;
            stagingOffsetBytes = twoGrams;
            mirrorOffsetBytes = twoGrams + halfBytes;
        }
    }
    constexpr bool wideMirror = MirrorResidual && (TileSize == TILE_BF16_224 || TileSize == TILE_BF16_256);
    constexpr uint32_t wideRows = TileSize / 2;
    const bool streamMirror = wideMirror && CanStreamMirror<TileSize>(tiling);
    if constexpr (wideMirror) {
        static_assert(
            slots == 1 && wideRows % B16_C0 == 0 && gramBytes + wideRows * TileSize * sizeof(ElementType) <= UB_BYTES,
            "Each AIV holds one FP32 Gram half and one aligned BF16 residual half");
        if (streamMirror) {
            activeStripRows = wideRows;
        } else if (TileSize == TILE_BF16_256 && tiling.trans == 0 && tiling.rows == tiling.reduce &&
                   tiling.stride == tiling.rows && tiling.rows <= MAX_COPY_STRIDE) {
            activeStripRows = TileSize / 4;
            mirrorOffsetBytes = gramBytes + activeStripRows * TileSize * sizeof(ElementType);
        }
    }
    LocalTensor<ElementType> staging(TPosition::VECIN, stagingOffsetBytes, activeStripRows * TileSize);
    GlobalTensor<ElementType> residual;
    GlobalTensor<ElementType> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ ElementType*>(outputGm));
    if (tiling.beta != 0.0f) {
        residual.SetGlobalBuffer(reinterpret_cast<__gm__ ElementType*>(residualGm));
    }

    constexpr bool supportsBalance = TileSize == TILE_BF16_256 || TileSize == TILE_BF16_192 ||
                                     TileSize == TILE_BF16_224;
    constexpr bool shortGram = std::is_same_v<ElementType, bfloat16_t> && TileSize == TILE_BF16_176 && !MirrorResidual;
    const bool balanceResidualTasks = (compactTile240 || shortGram) ?
                                          CanBalanceTailResidual(tiling) :
                                          (supportsBalance && CanBalanceFullTileResidual(tiling));
    EpilogueTasks<TileSize> tasks(tiling, GetBlockIdx() / AIVS_PER_AIC, stridedSchedule, balanceResidualTasks);
    constexpr uint32_t addressBands = wideMirror ? wideRows / B16_C0 : 1;
    uint64_t sourceTable[addressBands][B16_C0];
    uint64_t targetTable[addressBands][B16_C0];
    uint32_t cachedColumns = 0;
    uint32_t sequence = 0;
    while (tasks.Next()) {
        const int32_t passes = MirrorResidual || tasks.tileRow == tasks.tileColumn ? 1 : 2;
        for (int32_t pass = 0; pass < passes; ++pass) {
            const EpilogueRange<TileSize> area(tiling.rows, tasks.tileRow, tasks.tileColumn, pass);
            const uint16_t slot = sequence++ & (activeSlots - 1);
            if constexpr (wideMirror) {
                if (streamMirror) {
                    LocalTensor<float> gram(TPosition::VECIN, 0, slotElements);
                    // Once the VF consumes the Gram half, its UB can hold the transposed BF16 output.
                    LocalTensor<ElementType> mirror(TPosition::VECIN, 0, wideRows * TileSize);
                    const bool offDiagonal = tasks.tileRow != tasks.tileColumn;
                    const uint16_t blocks = static_cast<uint16_t>(area.cols / B16_C0);
                    const uint16_t gap = static_cast<uint16_t>((tiling.rows - area.cols) / B16_C0);
                    const uint16_t count = static_cast<uint16_t>(area.rowEnd - area.rowBegin);
                    const uint64_t matrix = static_cast<uint64_t>(tasks.batch) * tiling.rows;
                    const uint64_t upper = (matrix + tasks.tileRow * TileSize + area.rowBegin) * tiling.rows +
                                           tasks.tileColumn * TileSize;
                    DataCopyParams load{count, blocks, gap, 0};
                    constexpr uint32_t mirrorStripRows = TileSize == TILE_BF16_256 ? wideRows / 2 : wideRows;
                    constexpr uint32_t stripBands = mirrorStripRows / B16_C0;
                    const uint16_t storeRows = offDiagonal ? mirrorStripRows : count;
                    DataCopyParams store{storeRows, blocks, 0, gap};
                    if (stripSequence != 0) {
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    }
                    DataCopy(staging, residual[upper], load);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if (offDiagonal && cachedColumns != area.cols) {
                        for (uint32_t band = 0; band < addressBands; ++band) {
#pragma unroll 16
                            for (uint32_t lane = 0; lane < B16_C0; ++lane) {
                                sourceTable[band][lane] = staging[(band * B16_C0 + lane) * area.cols].GetPhyAddr();
                                const uint32_t stripBase = (band / stripBands) * mirrorStripRows * area.cols;
                                targetTable[band][lane] = mirror[stripBase + lane * mirrorStripRows +
                                                                 (band % stripBands) * B16_C0]
                                                              .GetPhyAddr();
                            }
                        }
                        cachedColumns = area.cols;
                    }
                    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(EPILOGUE_READY + slot);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    // Each strip stores into a disjoint part of the consumed Gram buffer.
                    const uint32_t stripCount = offDiagonal ? wideRows / mirrorStripRows : 1;
                    for (uint32_t strip = 0; strip < stripCount; ++strip) {
                        const uint32_t rowOffset = strip * mirrorStripRows;
                        const uint32_t begin = rowOffset * area.cols;
                        ScaleAddTile<ElementType, true, true>(
                            reinterpret_cast<__ubuf__ float*>(gram[begin].GetPhyAddr()),
                            reinterpret_cast<__ubuf__ ElementType*>(staging[begin].GetPhyAddr()), tiling.alpha,
                            tiling.beta, storeRows * area.cols);
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        DataCopy(output[upper + rowOffset * tiling.rows], staging[begin], store);
                        if (offDiagonal) {
                            PipeBarrier<PIPE_V>();
                            const uint16_t dstStep = blocks == 1 ? 0 : mirrorStripRows;
                            const uint16_t srcStep = blocks == 1 ? 0 : 1;
                            for (uint32_t band = strip * stripBands; band < (strip + 1) * stripBands; ++band) {
                                TransDataTo5HD<ElementType>(
                                    targetTable[band], sourceTable[band],
                                    {false, false, static_cast<uint8_t>(blocks), dstStep, srcStep});
                            }
                            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                            const uint64_t lower = (matrix + tasks.tileColumn * TileSize) * tiling.rows +
                                                   tasks.tileRow * TileSize + area.rowBegin + rowOffset;
                            const uint16_t mirrorGap = static_cast<uint16_t>((tiling.rows - mirrorStripRows) / B16_C0);
                            DataCopyParams transposeStore{static_cast<uint16_t>(area.cols), mirrorStripRows / B16_C0, 0,
                                                          mirrorGap};
                            DataCopy(output[lower], mirror[begin], transposeStore);
                        }
                    }
                    // Both the next FIX write and the next Y prefetch must wait for the last UB reader.
                    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(EPILOGUE_DONE + slot);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    ++stripSequence;
                    continue;
                }
            }
            if constexpr (!MirrorResidual) {
                if (streamResidual) {
                    constexpr bool shortTile = TileSize == TILE_BF16_176 || TileSize == TILE_BF16_192;
                    constexpr uint32_t shortStripRows = shortTile ? stripRows : TileSize / 4;
                    constexpr uint32_t rowsPerStrip = compactTile240 ? B16_C0 : shortStripRows;
                    constexpr uint32_t stripElements = rowsPerStrip * TileSize;
                    constexpr uint32_t stripBytes = stripElements * sizeof(ElementType);
                    static_assert(gramBytes + QUEUE_DEPTH * stripBytes <= UB_BYTES,
                                  "BF16 Gram and pipelined residual buffers exceed A5 UB capacity");
                    const bool isColumnMajor = !MirrorResidual && tasks.tileRow != tasks.tileColumn && pass != 0;
                    const uint32_t gramOffsetBytes = compactTile240 ?
                                                         (slot == 0 ? 0 :
                                                                      (isColumnMajor ? COMPACT_ROW_AIV_ROWS :
                                                                                       COMPACT_COLUMN_AIV_ROWS) *
                                                                          TileSize * sizeof(float)) :
                                                         slot * slotElements * sizeof(float);
                    const uint32_t gramElements = compactTile240 ?
                                                      (isColumnMajor ? COMPACT_COLUMN_AIV_ROWS : COMPACT_ROW_AIV_ROWS) *
                                                          TileSize :
                                                      slotElements;
                    LocalTensor<float> accumulator(TPosition::VECIN, gramOffsetBytes, gramElements);
                    const uint32_t columns = fixedHalfTile ? TileSize : area.cols;
                    const uint16_t rowGapBlocks = static_cast<uint16_t>((tiling.rows - columns) / B16_C0);
                    const uint16_t blocksPerRow = static_cast<uint16_t>(columns / B16_C0);
                    const uint32_t assignedRows = fixedHalfTile ? TileSize / 2 : area.rowEnd - area.rowBegin;
                    for (uint32_t stripOffset = 0; stripOffset < assignedRows; stripOffset += rowsPerStrip) {
                        const uint16_t copyRows = static_cast<uint16_t>(
                            assignedRows - stripOffset < rowsPerStrip ? assignedRows - stripOffset : rowsPerStrip);
                        DataCopyParams load{copyRows, blocksPerRow, rowGapBlocks, 0};
                        DataCopyParams store{copyRows, blocksPerRow, 0, rowGapBlocks};
                        const uint32_t bank = stripSequence % QUEUE_DEPTH;
                        const auto eventId = bank == 0 ? EVENT_ID0 : EVENT_ID1;
                        LocalTensor<ElementType> residualStrip(TPosition::VECIN, gramBytes + bank * stripBytes,
                                                               stripElements);
                        const uint64_t outputOffset = (static_cast<uint64_t>(tasks.batch) * tiling.rows +
                                                       area.outputTileRow * TileSize + area.rowBegin + stripOffset) *
                                                          tiling.rows +
                                                      area.outputTileColumn * TileSize;
                        if (stripSequence >= QUEUE_DEPTH) {
                            WaitFlag<HardEvent::MTE3_MTE2>(eventId);
                        }
                        DataCopy(residualStrip, residual[outputOffset], load);
                        SetFlag<HardEvent::MTE2_V>(eventId);
                        if (stripOffset == 0) {
                            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(EPILOGUE_READY + slot);
                        }
                        WaitFlag<HardEvent::MTE2_V>(eventId);
                        ScaleAddTile<ElementType, true, true>(
                            reinterpret_cast<__ubuf__ float*>(accumulator.GetPhyAddr()) + stripOffset * columns,
                            reinterpret_cast<__ubuf__ ElementType*>(residualStrip.GetPhyAddr()), tiling.alpha,
                            tiling.beta, copyRows * columns);
                        if (stripOffset + copyRows == assignedRows) {
                            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(EPILOGUE_DONE + slot);
                        }
                        SetFlag<HardEvent::V_MTE3>(eventId);
                        WaitFlag<HardEvent::V_MTE3>(eventId);
                        DataCopy(output[outputOffset], residualStrip, store);
                        SetFlag<HardEvent::MTE3_MTE2>(eventId);
                        ++stripSequence;
                    }
                    continue;
                }
            }
            const bool hasRows = area.rowBegin < area.rowEnd;
            if (tiling.beta != 0.0f && hasRows) {
                const uint64_t prefetchOffset = area.Offset(tasks.batch, tiling.rows, area.rowBegin);
                const uint16_t prefetchCount = static_cast<uint16_t>(
                    area.rowEnd - area.rowBegin < activeStripRows ? area.rowEnd - area.rowBegin : activeStripRows);
                CopyResidualStrip<ElementType>(staging, residual, prefetchOffset, prefetchCount, area.cols,
                                               area.rowPitch, tiling.rows);
            }
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_S>(EPILOGUE_READY + slot);
            const bool isColumnMajor = !MirrorResidual && tasks.tileRow != tasks.tileColumn && pass != 0;
            const uint32_t gramOffsetBytes = compactTile240 ?
                                                 (slot == 0 ?
                                                      0 :
                                                      (isColumnMajor ? COMPACT_ROW_AIV_ROWS : COMPACT_COLUMN_AIV_ROWS) *
                                                          TileSize * sizeof(float)) :
                                                 slot * slotElements * sizeof(float);
            const uint32_t gramElements = compactTile240 ?
                                              (isColumnMajor ? COMPACT_COLUMN_AIV_ROWS : COMPACT_ROW_AIV_ROWS) *
                                                  TileSize :
                                              slotElements;
            LocalTensor<float> gram(TPosition::VECIN, gramOffsetBytes, gramElements);
            bool signaledDone = false;
            for (uint32_t row = area.rowBegin; row < area.rowEnd; row += activeStripRows) {
                const uint64_t offset = area.Offset(tasks.batch, tiling.rows, row);
                const uint16_t stripRowCount =
                    area.rowEnd - row < activeStripRows ? area.rowEnd - row : activeStripRows;
                auto gramStrip = reinterpret_cast<__ubuf__ float*>(gram.GetPhyAddr()) +
                                 (row - area.rowBegin) * area.rowPitch;
                if (tiling.beta != 0.0f && row != area.rowBegin) {
                    CopyResidualStrip<ElementType>(staging, residual, offset, stripRowCount, area.cols, area.rowPitch,
                                                   tiling.rows);
                }
                ScaleEpilogueStrip<ElementType>(gramStrip, staging, tiling, stripRowCount * area.rowPitch);
                if (row + stripRowCount >= area.rowEnd) {
                    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_S>(EPILOGUE_DONE + slot);
                    signaledDone = true;
                }
                StoreEpilogueStrip<ElementType>(output, staging, offset, stripRowCount, area.cols, area.rowPitch,
                                                tiling.rows);
                if constexpr (MirrorResidual) {
                    if (area.outputTileRow != area.outputTileColumn) {
                        LocalTensor<ElementType> mirror(TPosition::VECIN, mirrorOffsetBytes,
                                                        activeStripRows * TileSize);
                        const uint8_t repeats = static_cast<uint8_t>(area.rowPitch / K_C0<ElementType>);
                        const uint16_t dstStride = repeats == 1 ? 0 : activeStripRows;
                        const uint16_t srcStride = repeats == 1 ? 0 : 1;
                        for (uint32_t band = 0; band < activeStripRows; band += K_C0<ElementType>) {
                            uint64_t sourceRows[K_C0<ElementType>];
                            uint64_t targetRows[K_C0<ElementType>];
                            for (uint32_t lane = 0; lane < K_C0<ElementType>; ++lane) {
                                uint32_t sourceRow = band + lane;
                                if constexpr (TileSize == TILE_BF16_176) {
                                    // The last eight lanes are discarded by the unpadded GM store.
                                    if (sourceRow >= TileSize / 2) {
                                        sourceRow -= TileSize / 2;
                                    }
                                }
                                sourceRows[lane] = staging[sourceRow * area.rowPitch].GetPhyAddr();
                                targetRows[lane] = mirror[lane * activeStripRows + band].GetPhyAddr();
                            }
                            TransDataTo5HD<ElementType>(targetRows, sourceRows,
                                                        {false, false, repeats, dstStride, srcStride});
                        }
                        StoreMirrorStrip<ElementType, TileSize>(output, mirror, tiling.rows, tasks.batch, area, row,
                                                                stripRowCount);
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }
            if (!signaledDone) {
                CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_S>(EPILOGUE_DONE + slot);
            }
        }
    }
    if constexpr (wideMirror) {
        if (streamMirror && stripSequence > 0) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>();
        }
    }
    if constexpr (!MirrorResidual) {
        if (streamResidual) {
            if (stripSequence > 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            if (stripSequence > 1) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
}

template <typename ElementType, int32_t TileSize, bool MirrorResidual>
__aicore__ inline void RunEpilogue(GM_ADDR residualGm, GM_ADDR outputGm, const PanguGemmSyrkTilingData& tiling,
                                   bool stridedSchedule)
{
    constexpr uint32_t slots = EpilogueSlots<ElementType, TileSize, MirrorResidual>;
    constexpr uint32_t slotElements = TileSlotElements<ElementType, TileSize, MirrorResidual>;
    constexpr uint32_t stripRows = MirrorResidual ?
                                       K_C0<ElementType> :
                                       (TileSize == TILE_BF16_240 ?
                                            K_C0<ElementType> :
                                            (TileSize / 2 + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN);
    constexpr uint32_t residualBytes = stripRows * TileSize * sizeof(ElementType);
    constexpr uint32_t slotBytes = slots * slotElements * sizeof(float);
    static_assert(slotBytes + (MirrorResidual ? 2 : 1) * residualBytes <= UB_BYTES,
                  "SYRK epilogue exceeds A5 UB budget");

    TPipe pipe;
    LocalTensor<ElementType> staging(TPosition::VECIN, slotBytes, stripRows * TileSize);
    GlobalTensor<ElementType> residual;
    GlobalTensor<ElementType> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ ElementType*>(outputGm));
    if (tiling.beta != 0.0f) {
        residual.SetGlobalBuffer(reinterpret_cast<__gm__ ElementType*>(residualGm));
    }

    EpilogueTasks<TileSize> tasks(tiling, GetBlockIdx() / AIVS_PER_AIC, stridedSchedule);
    uint32_t sequence = 0;
    while (tasks.Next()) {
        const int32_t passes = MirrorResidual || tasks.tileRow == tasks.tileColumn ? 1 : 2;
        for (int32_t pass = 0; pass < passes; ++pass) {
            const EpilogueRange<TileSize> area(tiling.rows, tasks.tileRow, tasks.tileColumn, pass);
            const uint16_t slot = sequence++ % slots;
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_S>(EPILOGUE_READY + slot);
            LocalTensor<float> gram(TPosition::VECIN, slot * slotElements * sizeof(float), slotElements);
            for (uint32_t row = area.rowBegin; row < area.rowEnd; row += stripRows) {
                const uint64_t offset = area.Offset(tasks.batch, tiling.rows, row);
                const uint16_t stripRowCount = area.rowEnd - row < stripRows ? area.rowEnd - row : stripRows;
                auto gramStrip = reinterpret_cast<__ubuf__ float*>(gram.GetPhyAddr()) +
                                 (row - area.rowBegin) * area.rowPitch;
                if (tiling.beta != 0.0f) {
                    CopyResidualStrip<ElementType>(staging, residual, offset, stripRowCount, area.cols, area.rowPitch,
                                                   tiling.rows);
                }
                ScaleEpilogueStrip<ElementType>(gramStrip, staging, tiling, stripRowCount * area.rowPitch);
                StoreEpilogueStrip<ElementType>(output, staging, offset, stripRowCount, area.cols, area.rowPitch,
                                                tiling.rows);
                if constexpr (MirrorResidual) {
                    if (area.outputTileRow != area.outputTileColumn) {
                        LocalTensor<ElementType> mirror(TPosition::VECIN, slotBytes + residualBytes,
                                                        stripRows * TileSize);
                        uint64_t sourceRows[K_C0<ElementType>];
                        uint64_t targetRows[K_C0<ElementType>];
                        for (uint32_t lane = 0; lane < K_C0<ElementType>; ++lane) {
                            sourceRows[lane] = staging[lane * area.rowPitch].GetPhyAddr();
                            targetRows[lane] = mirror[lane * K_C0<ElementType>].GetPhyAddr();
                        }
                        const uint8_t repeats = static_cast<uint8_t>(area.rowPitch / K_C0<ElementType>);
                        const uint16_t dstStride = repeats == 1 ? 0 : K_C0<ElementType>;
                        const uint16_t srcStride = repeats == 1 ? 0 : 1;
                        TransDataTo5HD<ElementType>(targetRows, sourceRows,
                                                    {false, false, repeats, dstStride, srcStride});
                        StoreMirrorStrip<ElementType, TileSize>(output, mirror, tiling.rows, tasks.batch, area, row,
                                                                stripRowCount);
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_S>(EPILOGUE_DONE + slot);
        }
    }
}

template <typename ElementType>
__aicore__ inline void RunDegenerate(GM_ADDR residualGm, GM_ADDR outputGm, const PanguGemmSyrkTilingData& tiling)
{
    const uint64_t totalElements = static_cast<uint64_t>(tiling.batches) * tiling.rows * tiling.rows;
    if (totalElements == 0) {
        return;
    }
    constexpr uint32_t blockElements = 2048;
    const int32_t blockCount = tiling.cores > 0 ? tiling.cores * 2 : 1;
    const uint64_t blockIndex = GetBlockIdx();
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inputQueue;
    TQue<TPosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> floatBuffer;
    pipe.InitBuffer(outputQueue, 1, blockElements * sizeof(ElementType));
    if (tiling.beta != 0.0f) {
        pipe.InitBuffer(inputQueue, 1, blockElements * sizeof(ElementType));
        pipe.InitBuffer(floatBuffer, blockElements * sizeof(float));
    }
    GlobalTensor<ElementType> residual;
    GlobalTensor<ElementType> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ ElementType*>(outputGm));
    if (tiling.beta != 0.0f) {
        residual.SetGlobalBuffer(reinterpret_cast<__gm__ ElementType*>(residualGm));
    }
    const DataCopyPadExtParams<ElementType> pad{false, 0, 0, 0};
    for (uint64_t offset = blockIndex * blockElements; offset < totalElements;
         offset += static_cast<uint64_t>(blockCount) * blockElements) {
        const uint32_t elementCount = totalElements - offset < blockElements ?
                                          static_cast<uint32_t>(totalElements - offset) :
                                          blockElements;
        const uint32_t bytes = elementCount * sizeof(ElementType);
        LocalTensor<ElementType> result = outputQueue.AllocTensor<ElementType>();
        if (tiling.beta == 0.0f) {
            Duplicate(result, static_cast<ElementType>(0), elementCount);
        } else {
            LocalTensor<ElementType> input = inputQueue.AllocTensor<ElementType>();
            DataCopyPad(input, residual[offset], DataCopyExtParams{1, bytes, 0, 0, 0}, pad);
            inputQueue.EnQue(input);
            input = inputQueue.DeQue<ElementType>();
            if constexpr (std::is_same_v<ElementType, float>) {
                Muls(result, input, tiling.beta, elementCount);
            } else {
                LocalTensor<float> floatValues = floatBuffer.Get<float>();
                Cast(floatValues, input, RoundMode::CAST_NONE, elementCount);
                PipeBarrier<PIPE_V>();
                Muls(floatValues, floatValues, tiling.beta, elementCount);
                PipeBarrier<PIPE_V>();
                constexpr RoundMode outputRound = std::is_same_v<ElementType, bfloat16_t> ? RoundMode::CAST_RINT :
                                                                                            RoundMode::CAST_NONE;
                Cast(result, floatValues, outputRound, elementCount);
            }
            inputQueue.FreeTensor(input);
        }
        outputQueue.EnQue(result);
        result = outputQueue.DeQue<ElementType>();
        DataCopyPad(output[offset], result, DataCopyExtParams{1, bytes, 0, 0, 0});
        PipeBarrier<PIPE_MTE3>();
        outputQueue.FreeTensor(result);
    }
}

constexpr uint32_t HALF_TILE_ELEMENTS = HALF_TILE_SIZE * TILE_BF16_256;
constexpr uint32_t HALF_TILE_SLOTS = QUEUE_DEPTH;
static_assert(HALF_TILE_SLOTS == 2 && HALF_TILE_SLOTS * HALF_TILE_SIZE == TILE_BF16_256,
              "The two L0C half tiles must cover one BF16 tile");

__aicore__ inline void StoreHalfTiles(GM_ADDR output, const PanguGemmSyrkTilingData& tiling)
{
    constexpr uint32_t tileSize = TILE_BF16_256;
    constexpr uint32_t halfRows = HALF_TILE_SIZE;
    constexpr uint32_t slotBytes = HALF_TILE_ELEMENTS * sizeof(bfloat16_t);
    static_assert(HALF_TILE_SLOTS * slotBytes <= UB_BYTES, "BF16 half-tile output buffers exceed A5 UB capacity");
    TPipe pipe;
    GlobalTensor<bfloat16_t> outputMatrix;
    outputMatrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    const uint16_t upperGap = static_cast<uint16_t>((tiling.rows - tileSize) / B16_C0);
    const uint16_t lowerGap = static_cast<uint16_t>((tiling.rows - halfRows) / B16_C0);
    DataCopyParams upperCopy{halfRows, tileSize / B16_C0, 0, upperGap};
    DataCopyParams lowerCopy{tileSize, halfRows / B16_C0, 0, lowerGap};
    UpperTriangleTasks<tileSize> tasks(tiling.batches, (tiling.rows - 1) / tileSize,
                                      GetBlockIdx() / AIVS_PER_AIC, tiling.cores, true);
    while (tasks.remaining > 0) {
        const uint64_t batchOffset = static_cast<uint64_t>(tasks.batch) * tiling.rows * tiling.rows;
        const uint64_t columnOffset = static_cast<uint64_t>(tasks.col + 1) * tileSize;
        for (uint16_t slot = 0; slot < HALF_TILE_SLOTS; ++slot) {
            const uint64_t rowOffset = static_cast<uint64_t>(tasks.row) * tileSize + slot * halfRows;
            LocalTensor<bfloat16_t> halfTile(TPosition::VECIN, slot * slotBytes, HALF_TILE_ELEMENTS);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_S>(EPILOGUE_READY + slot);
            if (GetSubBlockIdx() == 0) {
                DataCopy(outputMatrix[batchOffset + rowOffset * tiling.rows + columnOffset], halfTile, upperCopy);
            } else {
                DataCopy(outputMatrix[batchOffset + columnOffset * tiling.rows + rowOffset], halfTile, lowerCopy);
            }
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(EPILOGUE_DONE + slot);
        }
        tasks.Next();
    }
}

template <uint16_t Rows, uint16_t Columns>
__aicore__ inline void AddHalfResidual(GlobalTensor<bfloat16_t>& residual, GlobalTensor<bfloat16_t>& output,
                                       const PanguGemmSyrkTilingData& tiling, uint64_t offset, uint32_t& sequence)
{
    constexpr uint32_t gramBytes = HALF_TILE_ELEMENTS * sizeof(float);
    constexpr uint32_t stripCapacity = HALF_TILE_ELEMENTS / QUEUE_DEPTH;
    constexpr uint32_t stripBytes = stripCapacity * sizeof(bfloat16_t);
    constexpr uint32_t tileElements = Rows * Columns;
    constexpr uint32_t stripElements = tileElements < stripCapacity ? tileElements : stripCapacity;
    constexpr uint16_t stripRows = stripElements / Columns;
    static_assert(gramBytes + QUEUE_DEPTH * stripBytes <= UB_BYTES && Rows % stripRows == 0 &&
                      tileElements <= HALF_TILE_ELEMENTS && stripRows * Columns == stripElements,
                  "A half tile needs one FP32 Gram slot and two whole BF16 strips");
    LocalTensor<float> gram(TPosition::VECIN, 0, HALF_TILE_ELEMENTS);
    const uint16_t gap = static_cast<uint16_t>((tiling.rows - Columns) / B16_C0);
    DataCopyParams load{stripRows, Columns / B16_C0, gap, 0};
    DataCopyParams store{stripRows, Columns / B16_C0, 0, gap};
    for (uint32_t row = 0; row < Rows; row += stripRows) {
        const uint32_t bank = sequence % QUEUE_DEPTH;
        const auto eventId = bank == 0 ? EVENT_ID0 : EVENT_ID1;
        LocalTensor<bfloat16_t> strip(TPosition::VECIN, gramBytes + bank * stripBytes, stripElements);
        const uint64_t start = offset + static_cast<uint64_t>(row) * tiling.rows;
        if (sequence >= QUEUE_DEPTH) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventId);
        }
        DataCopy(strip, residual[start], load);
        SetFlag<HardEvent::MTE2_V>(eventId);
        if (row == 0) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(EPILOGUE_READY);
        }
        WaitFlag<HardEvent::MTE2_V>(eventId);
        ScaleAddTile<bfloat16_t, true, true>(reinterpret_cast<__ubuf__ float*>(gram.GetPhyAddr()) + row * Columns,
                                             reinterpret_cast<__ubuf__ bfloat16_t*>(strip.GetPhyAddr()), tiling.alpha,
                                             tiling.beta, stripElements);
        if (row + stripRows == Rows) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(EPILOGUE_DONE);
        }
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        DataCopy(output[start], strip, store);
        SetFlag<HardEvent::MTE3_MTE2>(eventId);
        ++sequence;
    }
}

template <bool Diagonal>
__aicore__ inline void AddMirroredHalf(GlobalTensor<bfloat16_t>& residual, GlobalTensor<bfloat16_t>& output,
                                       const PanguGemmSyrkTilingData& tiling, uint64_t upper, uint64_t lower,
                                       uint32_t& sequence)
{
    constexpr uint16_t rows = HALF_TILE_SIZE / 2;
    constexpr uint16_t columns = TILE_BF16_256;
    constexpr uint16_t firstColumn = Diagonal ? HALF_TILE_SIZE : 0;
    constexpr uint16_t mirrorColumns = columns - firstColumn;
    constexpr uint8_t repeats = mirrorColumns / B16_C0;
    constexpr uint32_t elements = rows * columns;
    constexpr uint32_t gramBytes = elements * sizeof(float);
    constexpr uint32_t bankBytes = elements * sizeof(bfloat16_t);
    constexpr uint32_t mirrorBase = gramBytes + QUEUE_DEPTH * bankBytes;
    static_assert(mirrorBase == HALF_TILE_ELEMENTS * sizeof(float) && mirrorBase + QUEUE_DEPTH * bankBytes <= UB_BYTES,
                  "Mirror banks must match the final square's writeback banks");
    const uint32_t bank = sequence % QUEUE_DEPTH;
    const auto eventId = bank == 0 ? EVENT_ID0 : EVENT_ID1;
    LocalTensor<float> gram(TPosition::VECIN, 0, elements);
    LocalTensor<bfloat16_t> strip(TPosition::VECIN, gramBytes + bank * bankBytes, elements);
    LocalTensor<bfloat16_t> mirror(TPosition::VECIN, mirrorBase + bank * bankBytes, elements);
    const uint16_t gap = static_cast<uint16_t>((tiling.rows - columns) / B16_C0);
    const uint16_t mirrorGap = static_cast<uint16_t>((tiling.rows - rows) / B16_C0);
    DataCopyParams load{rows, columns / B16_C0, gap, 0};
    DataCopyParams store{rows, columns / B16_C0, 0, gap};
    DataCopyParams mirrorStore{mirrorColumns, rows / B16_C0, 0, mirrorGap};
    if (sequence >= QUEUE_DEPTH) {
        WaitFlag<HardEvent::MTE3_MTE2>(eventId);
    }
    DataCopy(strip, residual[upper], load);
    SetFlag<HardEvent::MTE2_V>(eventId);
    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(EPILOGUE_READY);
    WaitFlag<HardEvent::MTE2_V>(eventId);
    ScaleAddTile<bfloat16_t, true, true>(reinterpret_cast<__ubuf__ float*>(gram.GetPhyAddr()),
                                         reinterpret_cast<__ubuf__ bfloat16_t*>(strip.GetPhyAddr()), tiling.alpha,
                                         tiling.beta, elements);
    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(EPILOGUE_DONE);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output[upper], strip, store);
    PipeBarrier<PIPE_V>();
    for (uint32_t band = 0; band < rows; band += B16_C0) {
        uint64_t source[B16_C0];
        uint64_t target[B16_C0];
#pragma unroll 16
        for (uint32_t lane = 0; lane < B16_C0; ++lane) {
            source[lane] = strip[(band + lane) * columns + firstColumn].GetPhyAddr();
            target[lane] = mirror[lane * rows + band].GetPhyAddr();
        }
        TransDataTo5HD<bfloat16_t>(target, source, {false, false, repeats, rows, 1});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(output[lower], mirror, mirrorStore);
    SetFlag<HardEvent::MTE3_MTE2>(eventId);
    ++sequence;
}

template <bool MirrorHalf = false>
__aicore__ inline void StoreResidualHalves(GM_ADDR residualGm, GM_ADDR outputGm, const PanguGemmSyrkTilingData& tiling)
{
    TPipe pipe;
    GlobalTensor<bfloat16_t> residual;
    GlobalTensor<bfloat16_t> output;
    residual.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residualGm));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outputGm));
    const int32_t coreIndex = GetBlockIdx() / 2;
    const bool upper = GetSubBlockIdx() == 0;
    const uint64_t rowInHalf = upper ? 0 : HALF_TILE_SIZE / 2;
    const uint64_t pitch = tiling.rows;
    uint32_t sequence = 0;
    UpperTriangleTasks<TILE_BF16_256> tasks(tiling.batches, (tiling.rows - 1) / TILE_BF16_256, coreIndex,
                                          tiling.cores, true);
    while (tasks.remaining > 0) {
        const uint64_t batch = tasks.batch * pitch * pitch;
        const uint64_t column = static_cast<uint64_t>(tasks.col + 1) * TILE_BF16_256;
        for (uint16_t slot = 0; slot < HALF_TILE_SLOTS; ++slot) {
            const uint64_t row = static_cast<uint64_t>(tasks.row) * TILE_BF16_256 + slot * HALF_TILE_SIZE;
            if constexpr (MirrorHalf) {
                const uint64_t first = row + rowInHalf;
                AddMirroredHalf<false>(residual, output, tiling, batch + first * pitch + column,
                                       batch + column * pitch + first, sequence);
            } else if (upper) {
                AddHalfResidual<HALF_TILE_SIZE, TILE_BF16_256>(residual, output, tiling, batch + row * pitch + column,
                                                               sequence);
            } else {
                AddHalfResidual<TILE_BF16_256, HALF_TILE_SIZE>(residual, output, tiling, batch + column * pitch + row,
                                                               sequence);
            }
        }
        tasks.Next();
    }
    DiagonalBandSchedule schedule(tiling.batches, tiling.rows, tiling.cores);
    int32_t firstBand = 0;
    int32_t endBand = 0;
    int32_t firstSquare = 0;
    int32_t endSquare = 0;
    schedule.GetBandPrefix(coreIndex, firstBand, firstSquare);
    schedule.GetBandPrefix(coreIndex + 1, endBand, endSquare);
    for (int32_t band = firstBand; band < endBand; ++band) {
        const uint64_t row = static_cast<uint64_t>(band) * TILE_BF16_256;
        const uint64_t offset = row * pitch + row % pitch;
        if constexpr (MirrorHalf) {
            AddMirroredHalf<true>(residual, output, tiling, offset + rowInHalf * pitch,
                                  offset + HALF_TILE_SIZE * pitch + rowInHalf, sequence);
        } else if (upper) {
            AddHalfResidual<HALF_TILE_SIZE, TILE_BF16_256>(residual, output, tiling, offset, sequence);
        } else {
            AddHalfResidual<HALF_TILE_SIZE, HALF_TILE_SIZE>(residual, output, tiling, offset + HALF_TILE_SIZE * pitch,
                                                            sequence);
        }
    }
    constexpr uint16_t squareRowsPerAiv = HALF_TILE_SIZE / 2;
    for (int32_t square = firstSquare; square < endSquare; ++square) {
        const uint64_t row = static_cast<uint64_t>(square) * TILE_BF16_256 + HALF_TILE_SIZE;
        const uint64_t outputRow = upper ? row : row + squareRowsPerAiv;
        AddHalfResidual<squareRowsPerAiv, HALF_TILE_SIZE>(residual, output, tiling, outputRow * pitch + row % pitch,
                                                          sequence);
    }
    if (sequence > 0) {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    if (sequence > 1) {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
    PipeBarrier<PIPE_ALL>();
}

template <int32_t TileSize, bool RuntimeTile>
struct CubeTileShape {
    int32_t panelK{0};
    static constexpr int32_t width = TileSize;
};

template <int32_t TileSize>
struct CubeTileShape<TileSize, true> {
    int32_t panelK{0};
    int32_t width{TileSize};
};

template <typename ElementType, int32_t TileSize, bool UseVectorEpilogue, bool MirrorResidual,
          bool DoubleBufferL0C = false, bool RuntimeTile = false>
class SyrkCubeKernel {
    static constexpr uint32_t ACCUMULATOR_STAGES = DoubleBufferL0C ? HALF_TILE_SLOTS : 1;

public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, const PanguGemmSyrkTilingData& tiling,
                                bool stridedSchedule, bool drainPipelines)
    {
        batches_ = tiling.batches;
        rows_ = tiling.rows;
        reductionSize_ = tiling.reduce;
        inputStride_ = tiling.stride;
        transposeInput_ = tiling.trans != 0;
        coreIndex_ = GetBlockIdx();
        coreCount_ = tiling.cores > 0 ? tiling.cores : 1;
        if constexpr (RuntimeTile) {
            tile_.width = tiling.tile;
        }
        tile_.panelK = TileSize == TILE_BF16_256 ? KL1_BF16_128 : tiling.kL1;
        isHf32_ = tiling.isHf32 != 0;
        stridedSchedule_ = stridedSchedule;
        drainPipelines_ = drainPipelines;
        if constexpr (std::is_same_v<ElementType, bfloat16_t> && HasMirrorSlots<TileSize> && UseVectorEpilogue &&
                      MirrorResidual) {
            doubleBufferedMirror_ = UseDoubleBufferedMirror(tiling);
            if (doubleBufferedMirror_) {
                drainPipelines_ = false;
            }
        }
        if constexpr (std::is_same_v<ElementType, bfloat16_t> && TileSize == TILE_BF16_256 && !DoubleBufferL0C) {
            const int32_t fullTilesPerSide = rows_ / TileSize;
            const int64_t fullTileCount = static_cast<int64_t>(batches_) * fullTilesPerSide * (fullTilesPerSide + 1) /
                                          2;
            const int32_t heavyCoreCount = static_cast<int32_t>(fullTileCount % coreCount_);
            splitDiagonal_ = !transposeInput_ && reductionSize_ % tile_.panelK == 0 &&
                             (!UseVectorEpilogue || tile_.panelK == KL1_BF16_128) && coreIndex_ < heavyCoreCount;
            if constexpr (UseVectorEpilogue) {
                balanceResidualTasks_ = CanBalanceFullTileResidual(tiling);
                splitDiagonal_ = splitDiagonal_ || balanceResidualTasks_;
            }
        }
        if constexpr (std::is_same_v<ElementType, bfloat16_t> && UseVectorEpilogue &&
                      ((TileSize == TILE_BF16_192 && !MirrorResidual) || TileSize == TILE_BF16_224)) {
            balanceResidualTasks_ = CanBalanceFullTileResidual(tiling);
            splitDiagonal_ = balanceResidualTasks_;
        }
        if constexpr (std::is_same_v<ElementType, bfloat16_t> && UseVectorEpilogue && !MirrorResidual &&
                      (TileSize == TILE_BF16_240 || TileSize == TILE_BF16_176)) {
            balanceResidualTasks_ = CanBalanceTailResidual(tiling);
        }
        input_.SetGlobalBuffer(
            reinterpret_cast<__gm__ ElementType*>(input),
            static_cast<uint64_t>(batches_) * (tiling.trans ? reductionSize_ : rows_) * inputStride_);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementType*>(output),
                                static_cast<uint64_t>(batches_) * rows_ * rows_);
        const int32_t tileWidth = tile_.width;
        pipe_.InitBuffer(leftL1Queue_, QUEUE_DEPTH, tileWidth * tile_.panelK * sizeof(ElementType));
        pipe_.InitBuffer(rightL1Queue_, QUEUE_DEPTH, tileWidth * tile_.panelK * sizeof(ElementType));
        pipe_.InitBuffer(leftL0Queue_, QUEUE_DEPTH, tileWidth * K_L0<ElementType> * sizeof(ElementType));
        pipe_.InitBuffer(rightL0Queue_, QUEUE_DEPTH, tileWidth * K_L0<ElementType> * sizeof(ElementType));
        pipe_.InitBuffer(accumulatorQueue_, ACCUMULATOR_STAGES,
                         tileWidth * tileWidth * sizeof(float) / ACCUMULATOR_STAGES);
    }

    __aicore__ inline void ProcessHalves()
    {
        static_assert(DoubleBufferL0C && (UseVectorEpilogue || !MirrorResidual) &&
                          std::is_same_v<ElementType, bfloat16_t> && TileSize == TILE_BF16_256,
                      "BF16 half tiles require double-buffered L0C and vector output for residual mirroring");
        const int32_t panelCount = reductionSize_ / KL1_BF16_128;
        UpperTriangleTasks<TileSize> offDiagonalTasks(batches_, (rows_ - 1) / TileSize, coreIndex_, coreCount_, true);
        while (offDiagonalTasks.remaining > 0) {
            ComputeHalfTiles(offDiagonalTasks.batch, offDiagonalTasks.row, offDiagonalTasks.col + 1);
            offDiagonalTasks.Next();
        }
        DiagonalBandSchedule bandSchedule(batches_, rows_, coreCount_);
        int32_t firstWideBand = 0;
        int32_t endWideBand = 0;
        int32_t firstSquare = 0;
        int32_t endSquare = 0;
        bandSchedule.GetBandPrefix(coreIndex_, firstWideBand, firstSquare);
        bandSchedule.GetBandPrefix(coreIndex_ + 1, endWideBand, endSquare);
        for (int32_t diagonalIndex = firstWideBand; diagonalIndex < endWideBand; ++diagonalIndex) {
            ComputeDiagonalBand<TileSize>(static_cast<uint64_t>(diagonalIndex) * TileSize, panelCount);
        }
        for (int32_t diagonalIndex = firstSquare; diagonalIndex < endSquare; ++diagonalIndex) {
            ComputeDiagonalBand<HALF_TILE_SIZE>(static_cast<uint64_t>(diagonalIndex) * TileSize + HALF_TILE_SIZE,
                                                panelCount);
        }
        if (epilogueSequence_ != 0) {
            constexpr uint16_t activeSlots = UseVectorEpilogue ? 1 : HALF_TILE_SLOTS;
            for (uint16_t slot = 0; slot < activeSlots; ++slot) {
                WaitForEpilogue(slot);
            }
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            if constexpr (std::is_same_v<ElementType, float>) {
                if (isHf32_) {
                    SetHF32Mode(AscendC::HF32Mode::ENABLE);
                    SetHF32TransMode(AscendC::HF32TransMode::NEAREST_ZERO);
                }
            }
        }
        const int32_t tileWidth = tile_.width;
        const int32_t fullTilesPerSide = rows_ / tileWidth;
        const int32_t panelCount = static_cast<int32_t>((static_cast<int64_t>(reductionSize_) + tile_.panelK - 1) /
                                                        tile_.panelK);
        if (fullTilesPerSide > 0) {
            UpperTriangleTasks<TileSize> tasks(batches_, fullTilesPerSide, coreIndex_, coreCount_,
                                               stridedSchedule_, balanceResidualTasks_);
            while (tasks.remaining > 0) {
                ComputeTile(tasks.batch, tasks.row, tasks.col, panelCount);
                tasks.Next();
            }
        }
        TailTileTasks tailTasks(batches_, rows_, tileWidth, coreIndex_, coreCount_);
        const int32_t tailTilesPerBatch = fullTilesPerSide + 1;
        while (tailTasks.taskIndex < tailTasks.taskCount) {
            ComputeTile(static_cast<int32_t>(tailTasks.taskIndex / tailTilesPerBatch),
                        static_cast<int32_t>(tailTasks.taskIndex % tailTilesPerBatch), fullTilesPerSide, panelCount);
            tailTasks.Next();
        }
        if constexpr (UseVectorEpilogue) {
            uint32_t activeSlots = EpilogueSlots<ElementType, TileSize, MirrorResidual>;
            if constexpr (std::is_same_v<ElementType, bfloat16_t> && HasMirrorSlots<TileSize> && MirrorResidual) {
                if (doubleBufferedMirror_) {
                    activeSlots = QUEUE_DEPTH;
                }
            }
            const uint32_t begin = epilogueSequence_ > activeSlots ? epilogueSequence_ - activeSlots : 0;
            for (uint32_t sequence = begin; sequence < epilogueSequence_; ++sequence) {
                WaitForEpilogue(sequence & (activeSlots - 1));
            }
        }
        if ASCEND_IS_AIC {
            if constexpr (std::is_same_v<ElementType, float>) {
                if (isHf32_) {
                    SetHF32Mode(AscendC::HF32Mode::DISABLE);
                    SetHF32TransMode(AscendC::HF32TransMode::NEAREST_EVEN);
                }
            }
        }
    }

private:
    template <int32_t Width>
    __aicore__ inline void EnqueueBand(uint64_t row, int32_t kOffset)
    {
        LocalTensor<ElementType> inputPanel = leftL1Queue_.AllocTensor<ElementType>();
        Nd2NzParams params{};
        params.ndNum = 1;
        params.nValue = Width;
        params.dValue = KL1_BF16_128;
        params.srcDValue = inputStride_;
        params.dstNzC0Stride = Width;
        params.dstNzNStride = 1;
        DataCopy(inputPanel, input_[row * inputStride_ + kOffset], params);
        leftL1Queue_.EnQue(inputPanel);
    }

    template <int32_t Width, bool Diagonal>
    __aicore__ inline void PublishResidualHalf(LocalTensor<float> accumulator)
    {
        if constexpr (MirrorResidual) {
            constexpr int32_t gramSlots = 1;
            PublishTile<Width, CO2Layout::ROW_MAJOR, gramSlots, HALF_TILE_ELEMENTS / 2>(accumulator, epilogueSequence_,
                                                                                        HALF_TILE_SIZE, Width, false);
            return;
        }
        const bool reuseGram = epilogueSequence_ != 0;
        if (reuseGram) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_DONE);
        }
        ++epilogueSequence_;
        LocalTensor<float> target(TPosition::VECIN, 0, HALF_TILE_ELEMENTS);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> direct(Width, HALF_TILE_SIZE, HALF_TILE_SIZE, Width);
        direct.params.ndNum = 1;
        direct.dualDstCtl = 0;
        direct.subBlockId = false;
        Fixpipe<float, float, EPILOGUE_CONFIG<CO2Layout::ROW_MAJOR>>(target, accumulator, direct);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_READY);
        if (reuseGram) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_DONE + SECOND_AIV_FLAG_OFFSET);
        }
        if constexpr (Width == TILE_BF16_256) {
            constexpr uint16_t lowerRows = Diagonal ? HALF_TILE_SIZE : TILE_BF16_256;
            constexpr uint32_t sourceOffset = Diagonal ? HALF_TILE_SIZE * HALF_TILE_SIZE : 0;
            FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> transpose(lowerRows, HALF_TILE_SIZE, HALF_TILE_SIZE,
                                                                 HALF_TILE_SIZE);
            transpose.params.dnNum = 1;
            transpose.params.srcNzC0Stride = 1;
            transpose.dualDstCtl = 0;
            transpose.subBlockId = true;
            Fixpipe<float, float, EPILOGUE_CONFIG<CO2Layout::COLUMN_MAJOR>>(target, accumulator[sourceOffset],
                                                                            transpose);
        }
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_READY + SECOND_AIV_FLAG_OFFSET);
    }

    template <int32_t Width>
    __aicore__ inline void ComputeDiagonalBand(uint64_t row, int32_t panelCount)
    {
        constexpr int32_t quadrantElements = HALF_TILE_SIZE * HALF_TILE_SIZE;
        LoadData2DParamsV2 loadA(0, 0, HALF_TILE_SIZE / MATRIX_ALIGN, K_L0_B16 / B16_C0, Width / MATRIX_ALIGN,
                                 HALF_TILE_SIZE / MATRIX_ALIGN, false, 0);
        LoadData2DParamsV2 loadB(0, 0, 1, Width / MATRIX_ALIGN * (K_L0_B16 / B16_C0), 1, 1, false, 0);
        LocalTensor<float> accumulator = accumulatorQueue_.template AllocTensor<float>();
        EnqueueBand<Width>(row, 0);
        for (int32_t panelIndex = 0; panelIndex < panelCount; ++panelIndex) {
            if (panelIndex + 1 < panelCount) {
                EnqueueBand<Width>(row, (panelIndex + 1) * KL1_BF16_128);
            }
            LocalTensor<ElementType> inputPanel = leftL1Queue_.DeQue<ElementType>();
            for (int32_t kOffsetInPanel = 0; kOffsetInPanel < KL1_BF16_128; kOffsetInPanel += K_L0_B16) {
                LocalTensor<ElementType> leftL0 = leftL0Queue_.AllocTensor<ElementType>();
                LocalTensor<ElementType> rightL0 = rightL0Queue_.AllocTensor<ElementType>();
                LoadData(leftL0, inputPanel[kOffsetInPanel * Width], loadA);
                LoadData(rightL0, inputPanel[kOffsetInPanel * Width], loadB);
                leftL0Queue_.EnQue(leftL0);
                rightL0Queue_.EnQue(rightL0);
                leftL0 = leftL0Queue_.DeQue<ElementType>();
                rightL0 = rightL0Queue_.DeQue<ElementType>();
                MmadParams params{};
                params.m = HALF_TILE_SIZE;
                params.n = Width;
                params.k = K_L0_B16;
                params.cmatrixInitVal = panelIndex == 0 && kOffsetInPanel == 0;
                Mmad(accumulator, leftL0, rightL0, params);
                leftL0Queue_.FreeTensor(leftL0);
                rightL0Queue_.FreeTensor(rightL0);
            }
            leftL1Queue_.FreeTensor(inputPanel);
        }
        accumulatorQueue_.EnQue(accumulator);
        accumulator = accumulatorQueue_.template DeQue<float>();
        if constexpr (UseVectorEpilogue) {
            if constexpr (Width == HALF_TILE_SIZE) {
                constexpr int32_t gramSlots = 1;
                PublishTile<Width, CO2Layout::ROW_MAJOR, gramSlots, HALF_TILE_ELEMENTS>(accumulator, epilogueSequence_,
                                                                                        HALF_TILE_SIZE, Width, false);
            } else {
                PublishResidualHalf<Width, true>(accumulator);
            }
            accumulatorQueue_.FreeTensor(accumulator);
            return;
        }
        const uint64_t diagonalOffset = row * rows_ + row % rows_;
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> upperParams(Width, HALF_TILE_SIZE, HALF_TILE_SIZE, rows_);
        upperParams.quantPre = QuantMode_t::F322BF16;
        upperParams.params.ndNum = 1;
        Fixpipe<ElementType, float, CFG_ROW_MAJOR>(output_[diagonalOffset], accumulator, upperParams);
        if constexpr (Width == TILE_BF16_256) {
            FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> lowerParams(HALF_TILE_SIZE, HALF_TILE_SIZE, HALF_TILE_SIZE,
                                                                   rows_);
            lowerParams.quantPre = QuantMode_t::F322BF16;
            lowerParams.params.dnNum = 1;
            lowerParams.params.srcNzC0Stride = 1;
            Fixpipe<ElementType, float, CFG_COLUMN_MAJOR>(
                output_[diagonalOffset + static_cast<uint64_t>(HALF_TILE_SIZE) * rows_], accumulator[quadrantElements],
                lowerParams);
        }
        accumulatorQueue_.FreeTensor(accumulator);
    }

    __aicore__ inline void EnqueueAPanel(int32_t batch, int32_t tileIndex, int32_t kOffset, uint16_t alignedRows,
                                         bool fullK = false)
    {
        LocalTensor<ElementType> inputPanel = leftL1Queue_.AllocTensor<ElementType>();
        CopyInput(inputPanel, batch, tileIndex, kOffset, alignedRows, fullK);
        leftL1Queue_.EnQue(inputPanel);
    }

    __aicore__ inline void EnqueueBPanel(int32_t batch, int32_t tileIndex, int32_t kOffset, uint16_t alignedRows,
                                         bool fullK = false)
    {
        LocalTensor<ElementType> inputPanel = rightL1Queue_.AllocTensor<ElementType>();
        CopyInput(inputPanel, batch, tileIndex, kOffset, alignedRows, fullK);
        rightL1Queue_.EnQue(inputPanel);
    }

    __aicore__ inline void ComputeSplitDiagonal(int32_t batch, int32_t tileIndex, int32_t panelCount)
    {
        constexpr uint16_t halfTileSize = TileSize / 2;
        static_assert(TileSize % (2 * MATRIX_ALIGN) == 0 && halfTileSize % B16_C0 == 0,
                      "Diagonal halves must be aligned for both Mmad and B16 loads");
        const int32_t panelWidth = tile_.panelK;
        constexpr int32_t quadrantElements = halfTileSize * halfTileSize;
        constexpr int32_t halfOperandElements = halfTileSize * K_L0_B16;
        constexpr int32_t l1HalfOffset = halfTileSize * B16_C0;
        static_assert(ACCUMULATOR_STAGES == 1, "The three diagonal quadrants require a full-tile L0C buffer");
        LoadData2DParamsV2 halfLoad(0, 0, halfTileSize / MATRIX_ALIGN, K_L0_B16 / B16_C0, TileSize / MATRIX_ALIGN,
                                    halfTileSize / MATRIX_ALIGN, false, 0);
        LocalTensor<float> accumulator = accumulatorQueue_.template AllocTensor<float>();
        EnqueueAPanel(batch, tileIndex, 0, TileSize);
        for (int32_t panelIndex = 0; panelIndex < panelCount; ++panelIndex) {
            if (panelIndex + 1 < panelCount) {
                EnqueueAPanel(batch, tileIndex, (panelIndex + 1) * panelWidth, TileSize);
            }
            LocalTensor<ElementType> inputPanel = leftL1Queue_.DeQue<ElementType>();
            for (int32_t kOffsetInPanel = 0; kOffsetInPanel < panelWidth; kOffsetInPanel += K_L0_B16) {
                LocalTensor<ElementType> leftL0 = leftL0Queue_.AllocTensor<ElementType>();
                LocalTensor<ElementType> rightL0 = rightL0Queue_.AllocTensor<ElementType>();
                const int32_t panelOffset = kOffsetInPanel * TileSize;
                LoadData(leftL0, inputPanel[panelOffset], halfLoad);
                LoadData(leftL0[halfOperandElements], inputPanel[panelOffset + l1HalfOffset], halfLoad);
                LoadData(rightL0, inputPanel[panelOffset], halfLoad);
                LoadData(rightL0[halfOperandElements], inputPanel[panelOffset + l1HalfOffset], halfLoad);
                leftL0Queue_.EnQue(leftL0);
                rightL0Queue_.EnQue(rightL0);
                leftL0 = leftL0Queue_.DeQue<ElementType>();
                rightL0 = rightL0Queue_.DeQue<ElementType>();
                MmadParams params{};
                params.m = halfTileSize;
                params.n = halfTileSize;
                params.k = K_L0_B16;
                params.cmatrixInitVal = panelIndex == 0 && kOffsetInPanel == 0;
                Mmad(accumulator, leftL0, rightL0, params);
                Mmad(accumulator[quadrantElements], leftL0, rightL0[halfOperandElements], params);
                Mmad(accumulator[LOWER_DIAGONAL_QUADRANT * quadrantElements], leftL0[halfOperandElements],
                     rightL0[halfOperandElements], params);
                leftL0Queue_.FreeTensor(leftL0);
                rightL0Queue_.FreeTensor(rightL0);
            }
            leftL1Queue_.FreeTensor(inputPanel);
        }
        accumulatorQueue_.EnQue(accumulator);
        accumulator = accumulatorQueue_.template DeQue<float>();
        if constexpr (UseVectorEpilogue) {
            constexpr uint32_t slots = EpilogueSlots<ElementType, TileSize, MirrorResidual>;
            constexpr uint32_t slotElements = TileSlotElements<ElementType, TileSize, MirrorResidual>;
            static_assert(slotElements == halfTileSize * TileSize, "Each AIV slot must hold half a diagonal tile");
            const uint16_t slot = epilogueSequence_ % slots;
            if (epilogueSequence_ >= slots) {
                WaitForEpilogue(slot);
            }
            const uint32_t offsetBytes = slot * slotElements * sizeof(float);
            LocalTensor<float> target(TPosition::VECIN, offsetBytes, slotElements);
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> directParams(halfTileSize, halfTileSize, halfTileSize, TileSize);
            FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> transposeParams(halfTileSize, halfTileSize, halfTileSize,
                                                                       TileSize);
            directParams.params.ndNum = 1;
            directParams.dualDstCtl = 0;
            directParams.subBlockId = false;
            transposeParams.params.dnNum = 1;
            transposeParams.params.srcNzC0Stride = 1;
            transposeParams.dualDstCtl = 0;
            transposeParams.subBlockId = true;
            Fixpipe<float, float, EPILOGUE_CONFIG<CO2Layout::ROW_MAJOR>>(target, accumulator, directParams);
            Fixpipe<float, float, EPILOGUE_CONFIG<CO2Layout::ROW_MAJOR>>(target[halfTileSize],
                                                                         accumulator[quadrantElements], directParams);
            Fixpipe<float, float, EPILOGUE_CONFIG<CO2Layout::COLUMN_MAJOR>>(target, accumulator[quadrantElements],
                                                                            transposeParams);
            directParams.subBlockId = true;
            Fixpipe<float, float, EPILOGUE_CONFIG<CO2Layout::ROW_MAJOR>>(
                target[halfTileSize], accumulator[LOWER_DIAGONAL_QUADRANT * quadrantElements], directParams);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_READY + slot);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_READY + slot + SECOND_AIV_FLAG_OFFSET);
            ++epilogueSequence_;
        } else {
            const uint64_t pitch = static_cast<uint64_t>(rows_);
            const uint64_t diagonalOffset = static_cast<uint64_t>(batch) * pitch * pitch +
                                            static_cast<uint64_t>(tileIndex) * TileSize * (pitch + 1);
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> upperParams(halfTileSize, halfTileSize, halfTileSize, rows_);
            FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> lowerParams(halfTileSize, halfTileSize, halfTileSize, rows_);
            upperParams.quantPre = QuantMode_t::F322BF16;
            upperParams.params.ndNum = 1;
            lowerParams.quantPre = QuantMode_t::F322BF16;
            lowerParams.params.dnNum = 1;
            lowerParams.params.srcNzC0Stride = 1;
            Fixpipe<ElementType, float, CFG_ROW_MAJOR>(output_[diagonalOffset], accumulator, upperParams);
            Fixpipe<ElementType, float, CFG_ROW_MAJOR>(output_[diagonalOffset + halfTileSize],
                                                       accumulator[quadrantElements], upperParams);
            Fixpipe<ElementType, float, CFG_COLUMN_MAJOR>(output_[diagonalOffset + halfTileSize * pitch],
                                                          accumulator[quadrantElements], lowerParams);
            Fixpipe<ElementType, float, CFG_ROW_MAJOR>(output_[diagonalOffset + halfTileSize * (pitch + 1)],
                                                       accumulator[LOWER_DIAGONAL_QUADRANT * quadrantElements],
                                                       upperParams);
        }
        accumulatorQueue_.FreeTensor(accumulator);
    }

    __aicore__ inline void LoadHalfTiles(LocalTensor<ElementType>& leftL0, LocalTensor<ElementType>& rightL0,
                                         LocalTensor<ElementType> leftPanel, LocalTensor<ElementType> rightPanel,
                                         int32_t kOffsetInPanel)
    {
        constexpr int32_t halfOperandElements = HALF_TILE_SIZE * K_L0_B16;
        constexpr int32_t lowerHalfOffset = HALF_TILE_SIZE * B16_C0;
        LoadData2DParamsV2 leftLoadParams(0, 0, HALF_TILE_SIZE / MATRIX_ALIGN, K_L0_B16 / B16_C0,
                                          TileSize / MATRIX_ALIGN, HALF_TILE_SIZE / MATRIX_ALIGN, false, 0);
        LoadData2DParamsV2 rightLoadParams(0, 0, 1, TileSize / MATRIX_ALIGN * (K_L0_B16 / B16_C0), 1, 1, false, 0);
        leftL0 = leftL0Queue_.AllocTensor<ElementType>();
        rightL0 = rightL0Queue_.AllocTensor<ElementType>();
        const int32_t panelOffset = kOffsetInPanel * TileSize;
        LoadData(leftL0, leftPanel[panelOffset], leftLoadParams);
        LoadData(leftL0[halfOperandElements], leftPanel[panelOffset + lowerHalfOffset], leftLoadParams);
        LoadData(rightL0, rightPanel[panelOffset], rightLoadParams);
        leftL0Queue_.EnQue(leftL0);
        rightL0Queue_.EnQue(rightL0);
        leftL0 = leftL0Queue_.DeQue<ElementType>();
        rightL0 = rightL0Queue_.DeQue<ElementType>();
    }

    __aicore__ inline void PublishHalfTile(LocalTensor<float> accumulator, uint16_t slot)
    {
        accumulatorQueue_.EnQue(accumulator);
        accumulator = accumulatorQueue_.template DeQue<float>();
        if constexpr (UseVectorEpilogue) {
            PublishResidualHalf<TileSize, false>(accumulator);
            accumulatorQueue_.FreeTensor(accumulator);
            return;
        }
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> upperParams(TileSize, HALF_TILE_SIZE, HALF_TILE_SIZE, TileSize);
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> lowerParams(TileSize, HALF_TILE_SIZE, HALF_TILE_SIZE,
                                                               HALF_TILE_SIZE);
        upperParams.quantPre = QuantMode_t::F322BF16;
        upperParams.params.ndNum = 1;
        lowerParams.quantPre = QuantMode_t::F322BF16;
        lowerParams.params.dnNum = 1;
        lowerParams.params.srcNzC0Stride = 1;
        constexpr uint32_t slotBytes = HALF_TILE_ELEMENTS * sizeof(ElementType);
        LocalTensor<ElementType> target(TPosition::VECIN, slot * slotBytes, HALF_TILE_ELEMENTS);
        lowerParams.subBlockId = true;
        if (epilogueSequence_ >= HALF_TILE_SLOTS) {
            WaitForEpilogue(slot);
        }
        ++epilogueSequence_;
        Fixpipe<ElementType, float, EPILOGUE_CONFIG<CO2Layout::ROW_MAJOR>>(target, accumulator, upperParams);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_READY + slot);
        Fixpipe<ElementType, float, EPILOGUE_CONFIG<CO2Layout::COLUMN_MAJOR>>(target, accumulator, lowerParams);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(EPILOGUE_READY + slot + SECOND_AIV_FLAG_OFFSET);
        accumulatorQueue_.FreeTensor(accumulator);
    }

    __aicore__ inline void ComputeHalfTiles(int32_t batch, int32_t row, int32_t col)
    {
        const int32_t panelCount = reductionSize_ / KL1_BF16_128;
        constexpr int32_t halfOperandElements = HALF_TILE_SIZE * K_L0_B16;
        static_assert(KL1_BF16_128 == 2 * K_L0_B16, "The last L1 panel must contain exactly two L0 fragments");
        MmadParams mmadParams{};
        mmadParams.m = HALF_TILE_SIZE;
        mmadParams.n = TileSize;
        mmadParams.k = K_L0_B16;
        EnqueueAPanel(batch, row, 0, TileSize);
        EnqueueBPanel(batch, col, 0, TileSize);
        LocalTensor<float> topAccumulator = accumulatorQueue_.template AllocTensor<float>();
        LocalTensor<float> bottomAccumulator;
        for (int32_t panelIndex = 0; panelIndex < panelCount - 1; ++panelIndex) {
            EnqueueAPanel(batch, row, (panelIndex + 1) * KL1_BF16_128, TileSize);
            EnqueueBPanel(batch, col, (panelIndex + 1) * KL1_BF16_128, TileSize);
            LocalTensor<ElementType> leftPanel = leftL1Queue_.DeQue<ElementType>();
            LocalTensor<ElementType> rightPanel = rightL1Queue_.DeQue<ElementType>();
            for (int32_t kOffsetInPanel = 0; kOffsetInPanel < KL1_BF16_128; kOffsetInPanel += K_L0_B16) {
                LocalTensor<ElementType> leftL0;
                LocalTensor<ElementType> rightL0;
                LoadHalfTiles(leftL0, rightL0, leftPanel, rightPanel, kOffsetInPanel);
                mmadParams.cmatrixInitVal = panelIndex == 0 && kOffsetInPanel == 0;
                Mmad(topAccumulator, leftL0, rightL0, mmadParams);
                if (panelIndex == 0 && kOffsetInPanel == 0) {
                    bottomAccumulator = accumulatorQueue_.template AllocTensor<float>();
                }
                Mmad(bottomAccumulator, leftL0[halfOperandElements], rightL0, mmadParams);
                leftL0Queue_.FreeTensor(leftL0);
                rightL0Queue_.FreeTensor(rightL0);
            }
            leftL1Queue_.FreeTensor(leftPanel);
            rightL1Queue_.FreeTensor(rightPanel);
        }
        LocalTensor<ElementType> lastLeftPanel = leftL1Queue_.DeQue<ElementType>();
        LocalTensor<ElementType> lastRightPanel = rightL1Queue_.DeQue<ElementType>();
        LocalTensor<ElementType> firstLeftL0;
        LocalTensor<ElementType> firstRightL0;
        LocalTensor<ElementType> secondLeftL0;
        LocalTensor<ElementType> secondRightL0;
        mmadParams.cmatrixInitVal = false;
        LoadHalfTiles(firstLeftL0, firstRightL0, lastLeftPanel, lastRightPanel, 0);
        Mmad(topAccumulator, firstLeftL0, firstRightL0, mmadParams);
        LoadHalfTiles(secondLeftL0, secondRightL0, lastLeftPanel, lastRightPanel, K_L0_B16);
        Mmad(topAccumulator, secondLeftL0, secondRightL0, mmadParams);
        leftL1Queue_.FreeTensor(lastLeftPanel);
        rightL1Queue_.FreeTensor(lastRightPanel);
        PublishHalfTile(topAccumulator, 0);
        Mmad(bottomAccumulator, firstLeftL0[halfOperandElements], firstRightL0, mmadParams);
        leftL0Queue_.FreeTensor(firstLeftL0);
        rightL0Queue_.FreeTensor(firstRightL0);
        Mmad(bottomAccumulator, secondLeftL0[halfOperandElements], secondRightL0, mmadParams);
        leftL0Queue_.FreeTensor(secondLeftL0);
        rightL0Queue_.FreeTensor(secondRightL0);
        PublishHalfTile(bottomAccumulator, 1);
    }

    __aicore__ inline void ComputeTile(int32_t batch, int32_t tileRow, int32_t tileColumn, int32_t panelCount)
    {
        const bool diagonal = tileRow == tileColumn;
        constexpr bool canSplitShortDiagonal = UseVectorEpilogue && ((TileSize == TILE_BF16_192 && !MirrorResidual) ||
                                                                     TileSize == TILE_BF16_224);
        if constexpr (std::is_same_v<ElementType, bfloat16_t> && (TileSize == TILE_BF16_256 || canSplitShortDiagonal)) {
            if (diagonal && splitDiagonal_ && tileRow < rows_ / TileSize) {
                ComputeSplitDiagonal(batch, tileRow, panelCount);
                return;
            }
        }
        const int32_t tileWidth = tile_.width;
        const uint16_t validM = Min(rows_ - tileRow * tileWidth, tileWidth);
        const uint16_t validN = Min(rows_ - tileColumn * tileWidth, tileWidth);
        const uint16_t alignedM = Align(validM);
        const uint16_t alignedN = Align(validN);
        const uint16_t kBlock = static_cast<uint16_t>(K_L0<ElementType>);
        LoadData2DParamsV2 loadA(0, 0, 1, alignedM / MATRIX_ALIGN * (kBlock / K_C0<ElementType>), 1, 1, false, 0);
        constexpr int32_t minMmadBlocks = 10;
        constexpr int32_t kBlocks = K_L0<ElementType> / K_C0<ElementType>;
        const uint16_t nBlocks = alignedN / MATRIX_ALIGN;
        const uint16_t halfBlocks = nBlocks / 2;
        const int32_t panelK = tile_.panelK;
        const int32_t fullPanels = reductionSize_ / panelK;
        const bool alignedPanel = panelK % kBlock == 0;
        const bool splitN = std::is_same_v<ElementType, bfloat16_t> && alignedPanel && fullPanels > 0 &&
                            (alignedM / MATRIX_ALIGN) * halfBlocks >= minMmadBlocks;
        const uint16_t firstBlocks = splitN ? halfBlocks : nBlocks;
        const uint16_t secondBlocks = nBlocks - halfBlocks;
        const uint16_t firstN = firstBlocks * MATRIX_ALIGN;
        const int32_t rightOffset = firstN * K_C0<ElementType>;
        const int32_t resultOffset = firstN * alignedM;
        LoadData2DParamsV2 firstLoad(0, 0, firstBlocks, kBlocks, nBlocks, firstBlocks, false, 0);
        LoadData2DParamsV2 secondLoad(0, 0, secondBlocks, kBlocks, nBlocks, secondBlocks, false, 0);
        MmadParams params{};
        params.m = alignedM;
        params.n = firstN;
        params.k = kBlock;
        params.cmatrixInitVal = true;
        MmadParams secondParams = params;
        secondParams.n = secondBlocks * MATRIX_ALIGN;
        LocalTensor<float> accumulator = accumulatorQueue_.template AllocTensor<float>();
        EnqueueAPanel(batch, tileRow, 0, alignedM, alignedPanel && fullPanels > 0);
        if (!diagonal) {
            EnqueueBPanel(batch, tileColumn, 0, alignedN, alignedPanel && fullPanels > 0);
        }
        if (splitN) {
            LocalTensor<ElementType> leftPing = leftL0Queue_.AllocTensor<ElementType>();
            LocalTensor<ElementType> leftPong = leftL0Queue_.AllocTensor<ElementType>();
            LocalTensor<ElementType> rightFirst = rightL0Queue_.AllocTensor<ElementType>();
            LocalTensor<ElementType> rightSecond = rightL0Queue_.AllocTensor<ElementType>();
            const auto readyFirst = pipe_.AllocEventID<HardEvent::MTE1_M>();
            const auto readySecond = pipe_.AllocEventID<HardEvent::MTE1_M>();
            const auto freeFirst = pipe_.AllocEventID<HardEvent::M_MTE1>();
            const auto freeSecond = pipe_.AllocEventID<HardEvent::M_MTE1>();
            SetFlag<HardEvent::M_MTE1>(freeFirst);
            SetFlag<HardEvent::M_MTE1>(freeSecond);
            bool ping = true;
            for (int32_t panelIndex = 0; panelIndex < fullPanels; ++panelIndex) {
                if (panelIndex + 1 < panelCount) {
                    const bool nextFullK = panelIndex + 1 < fullPanels;
                    EnqueueAPanel(batch, tileRow, (panelIndex + 1) * panelK, alignedM, nextFullK);
                    if (!diagonal) {
                        EnqueueBPanel(batch, tileColumn, (panelIndex + 1) * panelK, alignedN, nextFullK);
                    }
                }
                LocalTensor<ElementType> leftPanel = leftL1Queue_.DeQue<ElementType>();
                LocalTensor<ElementType> rightPanel = diagonal ? leftPanel : rightL1Queue_.DeQue<ElementType>();
                for (int32_t kOffsetInPanel = 0; kOffsetInPanel < panelK; kOffsetInPanel += K_L0_B16) {
                    LocalTensor<ElementType> leftL0 = ping ? leftPing : leftPong;
                    LoadData(leftL0, leftPanel[kOffsetInPanel * alignedM], loadA);
                    const int32_t panelBase = kOffsetInPanel * alignedN;
                    WaitFlag<HardEvent::M_MTE1>(freeFirst);
                    LoadData(rightFirst, rightPanel[panelBase], firstLoad);
                    SetFlag<HardEvent::MTE1_M>(readyFirst);
                    WaitFlag<HardEvent::MTE1_M>(readyFirst);
                    Mmad(accumulator, leftL0, rightFirst, params);
                    SetFlag<HardEvent::M_MTE1>(freeFirst);
                    WaitFlag<HardEvent::M_MTE1>(freeSecond);
                    LoadData(rightSecond, rightPanel[panelBase + rightOffset], secondLoad);
                    SetFlag<HardEvent::MTE1_M>(readySecond);
                    WaitFlag<HardEvent::MTE1_M>(readySecond);
                    Mmad(accumulator[resultOffset], leftL0, rightSecond, secondParams);
                    SetFlag<HardEvent::M_MTE1>(freeSecond);
                    params.cmatrixInitVal = false;
                    secondParams.cmatrixInitVal = false;
                    ping = !ping;
                }
                leftL1Queue_.FreeTensor(leftPanel);
                if (!diagonal) {
                    rightL1Queue_.FreeTensor(rightPanel);
                }
            }
            WaitFlag<HardEvent::M_MTE1>(freeFirst);
            WaitFlag<HardEvent::M_MTE1>(freeSecond);
            pipe_.ReleaseEventID<HardEvent::MTE1_M>(readyFirst);
            pipe_.ReleaseEventID<HardEvent::MTE1_M>(readySecond);
            pipe_.ReleaseEventID<HardEvent::M_MTE1>(freeFirst);
            pipe_.ReleaseEventID<HardEvent::M_MTE1>(freeSecond);
            leftL0Queue_.FreeTensor(leftPing);
            leftL0Queue_.FreeTensor(leftPong);
            rightL0Queue_.FreeTensor(rightFirst);
            rightL0Queue_.FreeTensor(rightSecond);
        }
        const int32_t startPanel = splitN ? fullPanels : 0;
        if (startPanel < panelCount) {
            LoadData2DParamsV2 loadB(0, 0, 1, nBlocks * kBlocks, 1, 1, false, 0);
            params.n = alignedN;
            for (int32_t panelIndex = startPanel; panelIndex < panelCount; ++panelIndex) {
                if (panelIndex + 1 < panelCount) {
                    const bool nextFullK = alignedPanel && panelIndex + 1 < fullPanels;
                    EnqueueAPanel(batch, tileRow, (panelIndex + 1) * panelK, alignedM, nextFullK);
                    if (!diagonal) {
                        EnqueueBPanel(batch, tileColumn, (panelIndex + 1) * panelK, alignedN, nextFullK);
                    }
                }
                LocalTensor<ElementType> leftPanel = leftL1Queue_.DeQue<ElementType>();
                LocalTensor<ElementType> rightPanel = diagonal ? leftPanel : rightL1Queue_.DeQue<ElementType>();
                const int32_t panelLength = Min(reductionSize_ - panelIndex * panelK, panelK);
                for (int32_t kOffsetInPanel = 0; kOffsetInPanel < panelLength; kOffsetInPanel += K_L0<ElementType>) {
                    LocalTensor<ElementType> leftL0 = leftL0Queue_.AllocTensor<ElementType>();
                    LoadData(leftL0, leftPanel[kOffsetInPanel * alignedM], loadA);
                    leftL0Queue_.EnQue(leftL0);
                    const int32_t panelBase = kOffsetInPanel * alignedN;
                    LocalTensor<ElementType> rightL0 = rightL0Queue_.AllocTensor<ElementType>();
                    LoadData(rightL0, rightPanel[panelBase], loadB);
                    rightL0Queue_.EnQue(rightL0);
                    leftL0 = leftL0Queue_.DeQue<ElementType>();
                    rightL0 = rightL0Queue_.DeQue<ElementType>();
                    params.k = Min(panelLength - kOffsetInPanel, K_L0<ElementType>);
                    if (!params.cmatrixInitVal) {
                        PipeBarrier<PIPE_M>();
                    }
                    Mmad(accumulator, leftL0, rightL0, params);
                    rightL0Queue_.FreeTensor(rightL0);
                    leftL0Queue_.FreeTensor(leftL0);
                    params.cmatrixInitVal = false;
                }
                leftL1Queue_.FreeTensor(leftPanel);
                if (!diagonal) {
                    rightL1Queue_.FreeTensor(rightPanel);
                }
            }
        }
        accumulatorQueue_.EnQue(accumulator);
        accumulator = accumulatorQueue_.template DeQue<float>();
        const uint64_t batchOffset = static_cast<uint64_t>(batch) * rows_ * rows_;
        const uint64_t upperOffset = batchOffset + static_cast<uint64_t>(tileRow) * tileWidth * rows_ +
                                     tileColumn * tileWidth;
        if constexpr (UseVectorEpilogue) {
            constexpr int32_t slots = EpilogueSlots<ElementType, TileSize, MirrorResidual>;
            constexpr int32_t slotElements = TileSlotElements<ElementType, TileSize, MirrorResidual>;
            constexpr bool compactTile240 = std::is_same_v<ElementType, bfloat16_t> && TileSize == TILE_BF16_240 &&
                                            !MirrorResidual;
            if constexpr (std::is_same_v<ElementType, bfloat16_t> && HasMirrorSlots<TileSize> && MirrorResidual) {
                if (doubleBufferedMirror_) {
                    PublishTile<TileSize, CO2Layout::ROW_MAJOR, QUEUE_DEPTH, slotElements, false>(
                        accumulator, epilogueSequence_, alignedM, alignedN, false);
                    accumulatorQueue_.FreeTensor(accumulator);
                    return;
                }
            }
            PublishTile<TileSize, CO2Layout::ROW_MAJOR, slots, slotElements, compactTile240>(
                accumulator, epilogueSequence_, alignedM, alignedN, drainPipelines_);
            if constexpr (!MirrorResidual) {
                if (!diagonal) {
                    PublishTile<TileSize, CO2Layout::COLUMN_MAJOR, slots, slotElements, compactTile240>(
                        accumulator, epilogueSequence_, alignedM, alignedN, drainPipelines_);
                }
            }
        } else {
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> upperParams(validN, validM, alignedM, rows_);
            FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> lowerParams(validN, validM, alignedM, rows_);
            if constexpr (std::is_same_v<ElementType, bfloat16_t>) {
                upperParams.quantPre = QuantMode_t::F322BF16;
                lowerParams.quantPre = QuantMode_t::F322BF16;
            }
            upperParams.params.ndNum = 1;
            Fixpipe<ElementType, float, CFG_ROW_MAJOR>(output_[upperOffset], accumulator, upperParams);
            if (!diagonal) {
                const uint64_t lowerOffset = batchOffset + static_cast<uint64_t>(tileColumn) * tileWidth * rows_ +
                                             tileRow * tileWidth;
                lowerParams.params.dnNum = 1;
                lowerParams.params.srcNzC0Stride = 1;
                Fixpipe<ElementType, float, CFG_COLUMN_MAJOR>(output_[lowerOffset], accumulator, lowerParams);
            }
        }
        accumulatorQueue_.FreeTensor(accumulator);
    }

    __aicore__ inline void CopyInput(LocalTensor<ElementType> destination, int32_t batch, int32_t tileIndex,
                                     int32_t kOffset, uint16_t alignedRows, bool fullK = false)
    {
        const int32_t tileWidth = tile_.width;
        const int32_t rowOffset = tileIndex * tileWidth;
        const int32_t rows = Min(rows_ - rowOffset, tileWidth);
        const int32_t validK = fullK ? tile_.panelK : Min(reductionSize_ - kOffset, tile_.panelK);
        constexpr int32_t c0 = K_C0<ElementType>;
        constexpr int32_t kBlock = K_L0<ElementType>;
        if (!fullK || rows != alignedRows) {
            const int32_t loadedBlocks = (validK + kBlock - 1) / kBlock * (kBlock / c0);
            const int32_t fullBlocks = rows == alignedRows ? (validK + c0 - 1) / c0 : 0;
            if (fullBlocks < loadedBlocks) {
                const uint16_t padding = static_cast<uint16_t>((loadedBlocks - fullBlocks) * alignedRows);
                InitConstValueParams<ElementType> zero(1, padding, 0, static_cast<ElementType>(0));
                InitConstValue(destination[fullBlocks * alignedRows * c0], zero);
                PipeBarrier<PIPE_MTE2>();
            }
        }
        const uint64_t batchOffset = static_cast<uint64_t>(batch) *
                                     static_cast<uint64_t>(transposeInput_ ? reductionSize_ : rows_) * inputStride_;
        const uint64_t sourceOffset = batchOffset + (transposeInput_ ?
                                                         static_cast<uint64_t>(kOffset) * inputStride_ + rowOffset :
                                                         static_cast<uint64_t>(rowOffset) * inputStride_ + kOffset);
        if (transposeInput_) {
            Dn2NzParams params(1, rows, validK, 0, inputStride_, alignedRows, 1, 0);
            DataCopy(destination, input_[sourceOffset], params);
            return;
        }
        Nd2NzParams params{};
        params.ndNum = 1;
        params.nValue = rows;
        params.dValue = validK;
        params.srcDValue = inputStride_;
        params.dstNzC0Stride = alignedRows;
        params.dstNzNStride = 1;
        DataCopy(destination, input_[sourceOffset], params);
    }

    __aicore__ inline uint16_t Align(int32_t value) const
    {
        return static_cast<uint16_t>((value + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN);
    }

    __aicore__ inline int32_t Min(int32_t left, int32_t right) const { return left < right ? left : right; }

    TPipe pipe_;
    TQue<TPosition::A1, QUEUE_DEPTH> leftL1Queue_;
    TQue<TPosition::B1, QUEUE_DEPTH> rightL1Queue_;
    TQue<TPosition::A2, QUEUE_DEPTH> leftL0Queue_;
    TQue<TPosition::B2, QUEUE_DEPTH> rightL0Queue_;
    TQue<TPosition::CO1, ACCUMULATOR_STAGES> accumulatorQueue_;
    GlobalTensor<ElementType> input_;
    GlobalTensor<ElementType> output_;
    int32_t batches_{0};
    int32_t rows_{0};
    int32_t reductionSize_{0};
    int32_t inputStride_{0};
    CubeTileShape<TileSize, RuntimeTile> tile_;
    int32_t coreIndex_{0};
    int32_t coreCount_{1};
    bool transposeInput_{false};
    bool stridedSchedule_{false};
    bool isHf32_{false};
    bool splitDiagonal_{false};
    bool balanceResidualTasks_{false};
    bool doubleBufferedMirror_{false};
    bool drainPipelines_{true};
    uint32_t epilogueSequence_{0};
};

// Host assigns exactly one upper-triangle tile per AIC for a contiguous, untransposed BF16 Gram matrix.
class SingleWaveGram {
    static constexpr int32_t TILE = TILE_BF16_160;
    static constexpr int32_t BAND = HALF_TILE_SIZE;
    static constexpr int32_t PANEL = KL1_BF16_256;
    static constexpr int32_t STEP = K_L0_B16;
    static constexpr int32_t PANEL_ELEMENTS = TILE_BF16_176 * PANEL;
    static constexpr int32_t STEP_ELEMENTS = TILE_BF16_176 * STEP;
    static constexpr int32_t RIGHT_BYTES = QUEUE_DEPTH * PANEL_ELEMENTS * sizeof(bfloat16_t);

public:
    __aicore__ inline void Run(GM_ADDR input, GM_ADDR output, const PanguGemmSyrkTilingData& tiling)
    {
        const int32_t m = tiling.rows;
        const int32_t k = tiling.reduce;
        const int32_t side = (m + TILE - 1) / TILE;
        const int32_t squareTasks = side * (side + 1) / 2;
        const bool useBands = tiling.cores > squareTasks;
        int32_t task = GetBlockIdx();
        int32_t row = 0;
        int32_t bandHeight = TILE;
        int32_t bandWidth = TILE;
        while (row < m) {
            const int32_t remaining = m - row;
            const int32_t columns = (remaining + TILE - 1) / TILE;
            const int32_t wideColumns = (remaining + TILE_BF16_176 - 1) / TILE_BF16_176;
            const bool wide = useBands && wideColumns < columns;
            bandWidth = wide ? TILE_BF16_176 : TILE;
            bandHeight = useBands ? BAND + TILE - bandWidth : TILE;
            const int32_t tasks = wide ? wideColumns : columns;
            if (task < tasks) {
                break;
            }
            task -= tasks;
            row += bandHeight;
        }
        if (row >= m) {
            return;
        }
        const int32_t col = row + task * bandWidth;
        const uint16_t height = m - row < bandHeight ? m - row : bandHeight;
        const uint16_t width = m - col < bandWidth ? m - col : bandWidth;
        const uint16_t alignedM = (height + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN;
        const uint16_t alignedN = (width + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN;
        const bool diagonal = row == col;
        // On the diagonal one wide panel supplies B and its leading rows supply A.
        const uint16_t leftPitch = diagonal ? alignedN : alignedM;
        const int32_t tail = k % PANEL;
        const int32_t first = tail != 0 && tail <= PANEL / 2 ? PANEL / 2 : PANEL;
        const int32_t firstLength = first < k ? first : k;
        const int32_t leftBase = row * k;
        const int32_t rightBase = col * k;
        GlobalTensor<bfloat16_t> x;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input), static_cast<uint64_t>(m) * k);
        LocalTensor<bfloat16_t> a1(TPosition::A1, 0, QUEUE_DEPTH * PANEL_ELEMENTS);
        LocalTensor<bfloat16_t> b1(TPosition::B1, RIGHT_BYTES, QUEUE_DEPTH * PANEL_ELEMENTS);
        Nd2NzParams copyA{};
        copyA.ndNum = 1;
        copyA.nValue = diagonal ? width : height;
        copyA.dValue = firstLength;
        copyA.srcDValue = k;
        copyA.dstNzC0Stride = leftPitch;
        copyA.dstNzNStride = 1;
        DataCopy(a1, x[leftBase], copyA);
        Nd2NzParams copyB = copyA;
        copyB.nValue = width;
        copyB.dstNzC0Stride = alignedN;
        if (!diagonal) {
            DataCopy(b1, x[rightBase], copyB);
        }
        SetFlag<HardEvent::MTE2_MTE1>(0);

        GlobalTensor<bfloat16_t> result;
        result.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), static_cast<uint64_t>(m) * m);
        LocalTensor<bfloat16_t> a2(TPosition::A2, 0, QUEUE_DEPTH * STEP_ELEMENTS);
        LocalTensor<bfloat16_t> b2(TPosition::B2, 0, QUEUE_DEPTH * STEP_ELEMENTS);
        LocalTensor<float> c(TPosition::CO1, 0, TILE * TILE);
        LoadData2DParamsV2 loadA(0, 0, alignedM / MATRIX_ALIGN, STEP / B16_C0, leftPitch / MATRIX_ALIGN,
                                 alignedM / MATRIX_ALIGN, false, 0);
        LoadData2DParamsV2 loadB(0, 0, 1, alignedN / MATRIX_ALIGN * (STEP / B16_C0), 1, 1, false, 0);
        MmadParams params{};
        params.m = alignedM;
        params.n = alignedN;
        int32_t length = firstLength;
        int32_t slot = 0;
        // Starting with two K64 steps folds a short final DMA into the last panel without shifting K64 boundaries.
        for (int32_t begin = 0; begin < k;) {
            const int32_t next = begin + length;
            const int32_t nextLength = k - next < PANEL ? k - next : PANEL;
            const int32_t nextSlot = slot ^ 1;
            if (next < k) {
                if (begin != 0) {
                    WaitFlag<HardEvent::MTE1_MTE2>(nextSlot);
                }
                copyA.dValue = nextLength;
                DataCopy(a1[nextSlot * PANEL_ELEMENTS], x[leftBase + next], copyA);
                if (!diagonal) {
                    copyB.dValue = nextLength;
                    DataCopy(b1[nextSlot * PANEL_ELEMENTS], x[rightBase + next], copyB);
                }
                SetFlag<HardEvent::MTE2_MTE1>(nextSlot);
            }
            const int32_t base = slot * PANEL_ELEMENTS;
            auto panelA = a1[base];
            auto panelB = diagonal ? a1[base] : b1[base];
            WaitFlag<HardEvent::MTE2_MTE1>(slot);
            if (length == PANEL) {
                params.k = STEP;
#pragma unroll 4
                for (int32_t offset = 0; offset < PANEL; offset += STEP) {
                    const int32_t block = (offset / STEP) % QUEUE_DEPTH;
                    if (offset >= QUEUE_DEPTH * STEP || begin != 0) {
                        WaitFlag<HardEvent::M_MTE1>(block);
                    }
                    auto left = a2[block * STEP_ELEMENTS];
                    auto right = b2[block * STEP_ELEMENTS];
                    LoadData(left, panelA[offset * leftPitch], loadA);
                    LoadData(right, panelB[offset * alignedN], loadB);
                    if (offset + STEP == PANEL && next + PANEL < k) {
                        SetFlag<HardEvent::MTE1_MTE2>(slot);
                    }
                    SetFlag<HardEvent::MTE1_M>(block);
                    WaitFlag<HardEvent::MTE1_M>(block);
                    params.cmatrixInitVal = offset == 0 && begin == 0;
                    Mmad(c, left, right, params);
                    if (begin + offset + QUEUE_DEPTH * STEP < k) {
                        SetFlag<HardEvent::M_MTE1>(block);
                    }
                }
            } else {
                for (int32_t offset = 0; offset < length; offset += STEP) {
                    const int32_t block = (offset / STEP) % QUEUE_DEPTH;
                    if (begin + offset >= QUEUE_DEPTH * STEP) {
                        WaitFlag<HardEvent::M_MTE1>(block);
                    }
                    const int32_t validK = length - offset < STEP ? length - offset : STEP;
                    const int32_t fragments = (validK + B16_C0 - 1) / B16_C0;
                    LoadData2DParamsV2 lastA(0, 0, alignedM / MATRIX_ALIGN, fragments, leftPitch / MATRIX_ALIGN,
                                             alignedM / MATRIX_ALIGN, false, 0);
                    LoadData2DParamsV2 lastB(0, 0, 1, alignedN / MATRIX_ALIGN * fragments, 1, 1, false, 0);
                    auto left = a2[block * STEP_ELEMENTS];
                    auto right = b2[block * STEP_ELEMENTS];
                    LoadData(left, panelA[offset * leftPitch], lastA);
                    LoadData(right, panelB[offset * alignedN], lastB);
                    if (offset + STEP >= length && next + PANEL < k) {
                        SetFlag<HardEvent::MTE1_MTE2>(slot);
                    }
                    SetFlag<HardEvent::MTE1_M>(block);
                    WaitFlag<HardEvent::MTE1_M>(block);
                    params.k = validK;
                    params.cmatrixInitVal = begin + offset == 0;
                    Mmad(c, left, right, params);
                    if (begin + offset + QUEUE_DEPTH * STEP < k) {
                        SetFlag<HardEvent::M_MTE1>(block);
                    }
                }
            }
            slot = nextSlot;
            begin = next;
            length = nextLength;
        }
        constexpr int32_t outputEvent = 0;
        SetFlag<HardEvent::M_FIX>(outputEvent);
        WaitFlag<HardEvent::M_FIX>(outputEvent);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> upper(width, height, alignedM, m);
        upper.quantPre = QuantMode_t::F322BF16;
        upper.params.ndNum = 1;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(result[row * m + col], c, upper);
        // The upper write already owns the diagonal square. Mirror only the columns to its right.
        const uint16_t skip = diagonal ? height : 0;
        if (width > skip) {
            FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> lower(width - skip, height, alignedM, m);
            lower.quantPre = QuantMode_t::F322BF16;
            lower.params.dnNum = 1;
            lower.params.srcNzC0Stride = 1;
            Fixpipe<bfloat16_t, float, CFG_COLUMN_MAJOR>(result[(col + skip) * m + row], c[skip * alignedM], lower);
        }
        PipeBarrier<PIPE_ALL>();
    }
};

__aicore__ inline bool UseStridedSchedule(const PanguGemmSyrkTilingData& tiling)
{
    if (tiling.trans != 0) {
        return tiling.roundRobin != 0;
    }
    return tiling.sameView != 0 || tiling.rows % tiling.tile != 0 || tiling.beta != 0.0f;
}

template <int32_t TileSize>
__aicore__ inline bool ShouldDrainPipelines(const PanguGemmSyrkTilingData& tiling)
{
    if constexpr (TileSize == TILE_FP16_FP32) {
        return true;
    }
    return !CanStreamMirror<TileSize>(tiling) && TileSize != TILE_BF16_176 && !CanStreamResidual(tiling) &&
           !UseDoubleBufferedMirror(tiling) &&
           !(tiling.trans == 0 && TileSize == TILE_BF16_240 && tiling.beta == 0.0f && tiling.alpha == 1.0f);
}

template <typename ElementType, int32_t TileSize, bool UseVectorEpilogue, bool MirrorResidual, bool RuntimeTile = false>
__aicore__ inline void RunCube(GM_ADDR input, GM_ADDR residual, GM_ADDR output, const PanguGemmSyrkTilingData& tiling)
{
    const bool stridedSchedule = UseStridedSchedule(tiling);
    if ASCEND_IS_AIV {
        if constexpr (UseVectorEpilogue) {
            if constexpr (std::is_same_v<ElementType, bfloat16_t>) {
                RunEpilogueBf16<ElementType, TileSize, MirrorResidual>(residual, output, tiling, stridedSchedule);
            } else {
                RunEpilogue<ElementType, TileSize, MirrorResidual>(residual, output, tiling, stridedSchedule);
            }
        }
    }
    if ASCEND_IS_AIC {
        SyrkCubeKernel<ElementType, TileSize, UseVectorEpilogue, MirrorResidual, false, RuntimeTile> cubeKernel;
        cubeKernel.Init(input, output, tiling, stridedSchedule, ShouldDrainPipelines<TileSize>(tiling));
        cubeKernel.Process();
    }
}

template <int32_t TileSize>
__aicore__ inline void RunBf16Tile(GM_ADDR input, GM_ADDR residual, GM_ADDR output,
                                   const PanguGemmSyrkTilingData& tiling, bool mirrorResidual)
{
    const bool needsVectorEpilogue = tiling.alpha != 1.0f || tiling.beta != 0.0f ||
                                     (tiling.trans == 0 && TileSize == TILE_BF16_176 &&
                                      (tiling.rows < MIN_TAIL_EXTENT || tiling.reduce < MIN_TAIL_EXTENT ||
                                       tiling.rows % MATRIX_ALIGN == 0)) ||
                                     (tiling.trans == 0 && TileSize == TILE_BF16_240 &&
                                      tiling.rows % TILE_BF16_256 == 0);
    if constexpr (TileSize != TILE_BF16_208) {
        if (mirrorResidual) {
            RunCube<bfloat16_t, TileSize, true, true>(input, residual, output, tiling);
            return;
        }
    }
    if (needsVectorEpilogue) {
        RunCube<bfloat16_t, TileSize, true, false>(input, residual, output, tiling);
    } else {
        RunCube<bfloat16_t, TileSize, false, false>(input, residual, output, tiling);
    }
}

template <typename ElementType>
__aicore__ inline void RunKernel(GM_ADDR input, GM_ADDR residual, GM_ADDR output, const PanguGemmSyrkTilingData& tiling)
{
    if (tiling.alpha == 0.0f || tiling.batches <= 0 || tiling.rows <= 0 || tiling.reduce <= 0) {
        if ASCEND_IS_AIV {
            RunDegenerate<ElementType>(residual, output, tiling);
        }
        return;
    }
    const bool mirrorResidual = tiling.mirror != 0;
    if constexpr (std::is_same_v<ElementType, bfloat16_t>) {
        if (CanUseHalfTiles(tiling)) {
            if ASCEND_IS_AIC {
                SyrkCubeKernel<bfloat16_t, TILE_BF16_256, false, false, true> cubeKernel;
                cubeKernel.Init(input, output, tiling, false, false);
                cubeKernel.ProcessHalves();
            }
            if ASCEND_IS_AIV {
                StoreHalfTiles(output, tiling);
            }
            return;
        }
        if (tiling.tile == TILE_BF16_176) {
            RunBf16Tile<TILE_BF16_176>(input, residual, output, tiling, mirrorResidual);
        } else if (tiling.tile == TILE_BF16_192) {
            RunBf16Tile<TILE_BF16_192>(input, residual, output, tiling, mirrorResidual);
        } else if (tiling.tile == TILE_BF16_208) {
            RunBf16Tile<TILE_BF16_208>(input, residual, output, tiling, false);
        } else if (tiling.tile == TILE_BF16_224) {
            RunBf16Tile<TILE_BF16_224>(input, residual, output, tiling, mirrorResidual);
        } else if (tiling.tile == TILE_BF16_240) {
            RunBf16Tile<TILE_BF16_240>(input, residual, output, tiling, mirrorResidual);
        } else if (tiling.tile == TILE_BF16_256) {
            RunBf16Tile<TILE_BF16_256>(input, residual, output, tiling, mirrorResidual);
        } else {
            return;
        }
    } else if constexpr (std::is_same_v<ElementType, float>) {
        RunCube<ElementType, TILE_FP16_FP32, true, false>(input, residual, output, tiling);
    } else {
        if (mirrorResidual) {
            RunCube<ElementType, TILE_FP16_FP32, true, true>(input, residual, output, tiling);
        } else {
            RunCube<ElementType, TILE_FP16_FP32, true, false>(input, residual, output, tiling);
        }
    }
}

} // namespace PanguGemmSyrk

#endif
