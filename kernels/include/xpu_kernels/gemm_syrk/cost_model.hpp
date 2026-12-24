/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef XPU_KERNELS_GEMM_SYRK_COST_MODEL_HPP_
#define XPU_KERNELS_GEMM_SYRK_COST_MODEL_HPP_

#include <algorithm>
#include <cstdint>
#include <limits>

namespace xpu_kernels::gemm_syrk {

enum class DataType : uint8_t {
    BF16 = 0,
    FP16 = 1,
    FP32 = 2,
};

enum class LaunchMode : uint64_t {
    MIX_STANDARD = 0,
    AIC_ONLY_GRAM = 1,
    MIX_RESIDUAL_HALF = 2,
    AIC_ONLY_GRAM_RUNTIME = 3,
    MIX_MIRROR_HALF = 4,
};

constexpr int32_t MIX_AIC_AIV_RATIO = 2;
constexpr int32_t BASE_K_BF16_FP16 = 64;
constexpr int32_t BASE_K_FP32 = 32;
constexpr int32_t KL1_BF16_128 = 128;
constexpr int32_t KL1_BF16_192 = 192;
constexpr int32_t KL1_BF16_256 = 256;
constexpr int32_t KL1_FP16 = 128;
constexpr int32_t KL1_FP32 = 64;
constexpr int32_t TILE_FP16 = 128;
constexpr int32_t TILE_FP32 = 128;
constexpr int32_t TILE_BF16_256 = 256;
constexpr int32_t TILE_BF16_240 = 240;
constexpr int32_t TILE_BF16_224 = 224;
constexpr int32_t TILE_BF16_208 = 208;
constexpr int32_t TILE_BF16_192 = 192;
constexpr int32_t TILE_BF16_176 = 176;
constexpr int32_t TILE_BF16_160 = 160;

constexpr int32_t MIN_ACTIVE_CORES = 1;
constexpr int32_t BF16_LONG_STRIDE_LIMIT = 65535;
constexpr int32_t BATCH_ONE = 1;
constexpr int32_t CUBE_ALIGNMENT = 16;
constexpr uint64_t INPUT_QUEUE_DEPTH = 2;
constexpr int32_t QUARTERS = 4;
constexpr int32_t DIAGONAL_PARTS = 3;
constexpr int32_t HALVES = 2;
constexpr int32_t PANEL_COST = 2 * CUBE_ALIGNMENT;
constexpr int64_t RESIDUAL_WAVE_THRESHOLD = 8;
constexpr int32_t MIN_TAIL_EXTENT = 1024;

struct CoreMemory {
    uint64_t ub{0};
    uint64_t l1{0};
    uint64_t l0A{0};
    uint64_t l0B{0};
    uint64_t l0C{0};
    uint64_t l2{0};
};

struct TilingParams {
    bool transposeA{false};
    bool assumeSymmetricA{false};
    bool sameView{false};
    bool inplace{false};
    bool mirror{false};
    bool degenerate{false};
    DataType dtype{DataType::BF16};
    int32_t batches{0};
    int32_t rows{0};
    int32_t reductionSize{0};
    int32_t stride{0};
    int32_t cores{0};
    int32_t tileSize{0};
    int32_t baseK{0};
    int32_t panelK{0};
    bool aicOnly{false};
    bool roundRobin{false};
    bool halfResidual{false};
    bool widePipeline{false};
    float alpha{0.0f};
    float beta{0.0f};
    CoreMemory memory;
    uint32_t rank{0};
    int64_t physicalRows{0};
    int64_t physicalColumns{0};
};

inline int64_t DivideRoundUp(int64_t dividend, uint32_t divisor)
{
    if (divisor == 0) {
        return 0;
    }
    return (dividend + divisor - 1) / divisor;
}

inline bool TryGetTaskCount(int32_t batches, int32_t rows, int32_t tileSize, int64_t& taskCount)
{
    taskCount = 0;
    if (batches > 0 && tileSize > 0 && rows > 0) {
        const int64_t tilesPerSide = (static_cast<int64_t>(rows) + tileSize - 1) / tileSize;
        const int64_t tasksPerBatch = tilesPerSide * (tilesPerSide + 1) / 2;
        if (tasksPerBatch > std::numeric_limits<int32_t>::max() / batches) {
            return false;
        }
        taskCount = tasksPerBatch * batches;
    }
    return true;
}

inline bool CheckTensorSizes(const TilingParams& params)
{
    const int64_t batchRows = static_cast<int64_t>(params.batches) * params.rows;
    if (batchRows == 0) {
        return true;
    }
    const int64_t elementBytes = params.dtype == DataType::FP32 ? sizeof(float) : sizeof(uint16_t);
    const int64_t maxElements = std::numeric_limits<int64_t>::max() / elementBytes;
    const int64_t maxColumns = maxElements / batchRows;
    return params.reductionSize <= maxColumns && params.rows <= maxColumns;
}

inline int32_t SelectBaseK(const DataType dtype)
{
    return dtype == DataType::FP32 ? BASE_K_FP32 : BASE_K_BF16_FP16;
}

inline int32_t SelectPanelK(const TilingParams& params, int32_t tileSize)
{
    if (params.dtype != DataType::BF16) {
        return params.dtype == DataType::FP32 ? KL1_FP32 : KL1_FP16;
    }
    if (tileSize == TILE_BF16_256 || tileSize == 0 || params.reductionSize < KL1_BF16_256) {
        return KL1_BF16_128;
    }
    if (tileSize == TILE_BF16_240 && params.rows % TILE_BF16_256 == 0 &&
        (params.beta == 0.0f || (params.batches != BATCH_ONE && params.sameView) ||
         params.reductionSize % KL1_BF16_256 != 0)) {
        return KL1_BF16_128;
    }
    return KL1_BF16_256;
}

// Match CanBalanceFullTileResidual and AssignBalancedResidualTasks for a full BF16 grid.
inline int64_t PeakResidualQuarters(const TilingParams& params, int32_t tileSize, int64_t taskCount, uint32_t cores,
                                    int64_t unsplit)
{
    constexpr int64_t minDiagonalsPerHeavyCore = 2;
    const bool alignedTile = (tileSize == TILE_BF16_192 && !params.sameView) ||
                             (tileSize == TILE_BF16_224 && (!params.sameView || params.mirror));
    const int32_t panelK = SelectPanelK(params, tileSize);
    if (tileSize == 0 || cores == 0 || panelK == 0 || (!alignedTile && tileSize != TILE_BF16_256) ||
        params.rows <= tileSize || params.transposeA ||
        params.baseK != BASE_K_BF16_FP16 || params.stride != params.reductionSize ||
        params.rows > BF16_LONG_STRIDE_LIMIT || params.reductionSize % panelK != 0) {
        return unsplit;
    }
    const int64_t heavyCores = taskCount % cores;
    const int64_t diagonals = static_cast<int64_t>(params.batches) * (params.rows / tileSize);
    if ((params.sameView && !params.mirror) || heavyCores == 0 || diagonals < heavyCores) {
        return unsplit;
    }

    const int64_t tasksPerCore = taskCount / cores;
    const bool enoughDiagonals = QUARTERS * heavyCores <= std::min<int64_t>(diagonals, cores);
    const bool longReduction = params.reductionSize >= static_cast<int64_t>(params.rows) * QUARTERS;
    const bool singleBatchDeepQueue = params.batches == BATCH_ONE && diagonals <= cores &&
                                      tasksPerCore >= RESIDUAL_WAVE_THRESHOLD;
    const bool balance = alignedTile ? diagonals >= minDiagonalsPerHeavyCore * heavyCores :
                                       params.mirror || enoughDiagonals || longReduction || singleBatchDeepQueue;
    if (!balance) {
        return unsplit;
    }

    const int64_t lightCores = cores - heavyCores;
    const int64_t capacity = std::min<int64_t>(QUARTERS, tasksPerCore + 1) * heavyCores;
    const int64_t reserved = std::max(diagonals - tasksPerCore * lightCores, std::min(diagonals, capacity));
    const int64_t heavyPeak = unsplit - reserved / heavyCores;
    const int64_t lightPeak = QUARTERS * tasksPerCore - (diagonals - reserved) / lightCores;
    return std::max(heavyPeak, lightPeak);
}

// Count work in quarter tiles. Each diagonal needs one half tile and one quarter tile.
inline int64_t PeakBandQuarters(const TilingParams& params, int64_t taskCount, uint32_t cores,
                                int64_t unsplitQuarters)
{
    const int64_t diagonalCount = static_cast<int64_t>(params.batches) * (params.rows / TILE_BF16_256);
    const int64_t offDiagonalCount = taskCount - diagonalCount;
    const int64_t totalQuarters = QUARTERS * offDiagonalCount + DIAGONAL_PARTS * diagonalCount;
    const int64_t offDiagonalBound = QUARTERS * DivideRoundUp(offDiagonalCount, cores);
    const int64_t halfTileBound = HALVES * DivideRoundUp(HALVES * offDiagonalCount + diagonalCount, cores);
    return std::min(unsplitQuarters, std::max({DivideRoundUp(totalQuarters, cores), offDiagonalBound, halfTileBound}));
}

inline int64_t PeakTileQuarters(const TilingParams& params, int32_t tileSize, int64_t taskCount, uint32_t cores,
                                int64_t unsplitQuarters)
{
    if (params.beta != 0.0f) {
        const int64_t peak = PeakResidualQuarters(params, tileSize, taskCount, cores, unsplitQuarters);
        const bool singleResidual = params.batches == BATCH_ONE && !params.sameView;
        const bool deepQueue = (tileSize == TILE_BF16_192 || (tileSize == TILE_BF16_224 && !singleResidual)) &&
                               cores != 0 && taskCount / cores > RESIDUAL_WAVE_THRESHOLD;
        const bool balancedMirror = tileSize == TILE_BF16_224 && taskCount <= cores * RESIDUAL_WAVE_THRESHOLD &&
                                    peak < unsplitQuarters;
        const bool smallMirrorGain = params.mirror && !balancedMirror && unsplitQuarters - peak < QUARTERS;
        return deepQueue || smallMirrorGain ? unsplitQuarters : peak;
    }
    if (tileSize != TILE_BF16_256 || params.reductionSize % KL1_BF16_128 != 0 || params.rows <= tileSize ||
        params.reductionSize < KL1_BF16_256 || params.inplace || params.sameView || params.alpha != 1.0f ||
        params.transposeA || params.stride != params.reductionSize || params.baseK != BASE_K_BF16_FP16 ||
        taskCount > std::numeric_limits<int32_t>::max() / QUARTERS) {
        return unsplitQuarters;
    }
    return PeakBandQuarters(params, taskCount, cores, unsplitQuarters);
}

struct Bf16TileEstimate {
    int64_t cost{0};
    int64_t taskCount{0};
    int32_t tailRows{0};
    bool multipleHeavyTails{false};
    bool useHalfTiles{false};

    bool IsSingleFullWave(uint32_t cores) const { return tailRows == 0 && taskCount > 0 && taskCount <= cores; }
};

inline int64_t TailPrefixLimit(int32_t tileSize, int32_t tailRows)
{
    return tailRows == 0 ? 0 : (tileSize + tailRows / HALVES) / tailRows;
}

// Mirror the light-core prefix and cyclic tail assignment in TailTileTasks.
inline Bf16TileEstimate EstimateTailCost(const TilingParams& params, int32_t tileSize, int64_t taskCount,
                                         uint32_t cores, int32_t tailRows)
{
    if (tileSize == 0 || cores == 0) {
        return {};
    }
    const int64_t fullTilesPerSide = params.rows / tileSize;
    const int64_t alignedTailRows = DivideRoundUp(tailRows, CUBE_ALIGNMENT) * CUBE_ALIGNMENT;
    const int64_t fullTileTasks = params.batches * fullTilesPerSide * (fullTilesPerSide + 1) / HALVES;
    const int64_t tailTasks = taskCount - fullTileTasks;
    const int64_t heavyCores = fullTileTasks % cores;
    const uint32_t lightCores = cores - static_cast<uint32_t>(heavyCores);
    const int64_t tailPrefixLimit = TailPrefixLimit(tileSize, tailRows);
    const int64_t tailTasksPerLightCore = std::min(tailTasks / lightCores, tailPrefixLimit);
    const int64_t remainingTailTasks = tailTasks - tailTasksPerLightCore * lightCores;
    const int64_t fullTileWaves = fullTileTasks / cores;
    const int64_t edgeHeight = fullTilesPerSide == 0 ? alignedTailRows : tileSize;
    const int64_t edgeTileCost = edgeHeight * alignedTailRows + CUBE_ALIGNMENT * (edgeHeight + alignedTailRows);
    const int64_t fullTileCost = tileSize * (tileSize + PANEL_COST);
    const int64_t lightCoreCost = fullTileWaves * fullTileCost +
                                  (tailTasksPerLightCore + DivideRoundUp(remainingTailTasks, cores)) * edgeTileCost;
    if (heavyCores == 0) {
        return {QUARTERS * lightCoreCost, taskCount, tailRows};
    }
    const int64_t remainingHeavyTasks = remainingTailTasks > lightCores ? remainingTailTasks - lightCores : 0;
    const int64_t heavyCoreCost = (fullTileWaves + 1) * fullTileCost +
                                  DivideRoundUp(remainingHeavyTasks, cores) * edgeTileCost;
    return {QUARTERS * std::max(lightCoreCost, heavyCoreCost), taskCount, tailRows, remainingHeavyTasks > cores};
}

// Match the compact kernel's diagonal assignment and keep fringe work off the heavy cores.
inline bool CanGroupResidualTiles240(const TilingParams& params, uint32_t cores, int32_t tailRows)
{
    constexpr int64_t minDiagonalsPerHeavyCore = 2;
    if (tailRows < HALVES * CUBE_ALIGNMENT || params.rows % CUBE_ALIGNMENT != 0 || params.mirror ||
        params.stride != params.reductionSize || params.baseK != BASE_K_BF16_FP16 || cores == 0) {
        return false;
    }
    const int64_t fullTilesPerSide = params.rows / TILE_BF16_240;
    const int64_t diagonalCount = params.batches * fullTilesPerSide;
    const int64_t fullTileTasks = diagonalCount * (fullTilesPerSide + 1) / HALVES;
    const int64_t heavyCores = fullTileTasks % cores;
    if (fullTilesPerSide < HALVES || fullTileTasks / cores < RESIDUAL_WAVE_THRESHOLD || heavyCores == 0 ||
        diagonalCount < minDiagonalsPerHeavyCore * heavyCores) {
        return false;
    }
    const int64_t lightCores = cores - heavyCores;
    const int64_t tailTasks = params.batches * (fullTilesPerSide + 1);
    const int64_t tailPrefixLimit = TailPrefixLimit(TILE_BF16_240, tailRows);
    const int64_t prefixTasks = std::min(tailTasks / lightCores, tailPrefixLimit) * lightCores;
    return prefixTasks + lightCores >= tailTasks;
}

// Account for the local tensors in RunDegenerate, StoreHalfTiles and the two epilogues.
inline uint64_t RequiredUbBytes(const TilingParams& params, int32_t tileSize, bool useHalfTiles)
{
    const uint64_t elementBytes = params.dtype == DataType::FP32 ? sizeof(float) : sizeof(uint16_t);
    if (params.degenerate) {
        if (params.batches == 0 || params.rows == 0) {
            return 0;
        }
        constexpr uint64_t blockElements = 2048;
        return blockElements * (params.beta == 0.0f ? elementBytes : HALVES * elementBytes + sizeof(float));
    }

    if (tileSize == 0) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t tile = tileSize;
    if (useHalfTiles) {
        if (params.beta != 0.0f) {
            const uint64_t gramBytes = tile * tile / HALVES * sizeof(float);
            const uint64_t stripBytes = tile * tile / QUARTERS * elementBytes;
            return gramBytes + HALVES * stripBytes;
        }
        return tile * tile * elementBytes;
    }
    if (params.mirror) {
        if (!params.transposeA && (tileSize == TILE_BF16_176 || tileSize == TILE_BF16_192)) {
            const uint64_t slotRows = DivideRoundUp(tileSize / HALVES, CUBE_ALIGNMENT) * CUBE_ALIGNMENT;
            return HALVES * slotRows * tile * (sizeof(float) + elementBytes);
        }
        if (params.dtype == DataType::BF16 && !params.transposeA && params.rows <= BF16_LONG_STRIDE_LIMIT &&
            (tileSize == TILE_BF16_256 || (tileSize == TILE_BF16_224 && params.rows % TILE_BF16_224 == 0))) {
            const uint64_t copies = tileSize == TILE_BF16_224 ? HALVES : 1;
            return tile * tile / HALVES * (sizeof(float) + copies * elementBytes);
        }
        return tile * tile / HALVES * sizeof(float) + HALVES * CUBE_ALIGNMENT * tile * elementBytes;
    }
    const bool bf16 = params.dtype == DataType::BF16;
    const bool vectorStore = !params.transposeA && (tileSize == TILE_BF16_176 ||
                                                    (tileSize == TILE_BF16_240 && params.rows % TILE_BF16_256 == 0));
    if (bf16 && params.alpha == 1.0f && params.beta == 0.0f && !vectorStore) {
        return 0;
    }
    if (tileSize == TILE_BF16_240) {
        constexpr uint64_t compactGramRows = 248;
        constexpr uint64_t compactStripRows = 32;
        return tile * (compactGramRows * sizeof(float) + compactStripRows * elementBytes);
    }

    const uint64_t stripRows = DivideRoundUp(tileSize / HALVES, CUBE_ALIGNMENT) * CUBE_ALIGNMENT;
    const uint64_t gramSlots = bf16 && tileSize != TILE_BF16_256 ? HALVES : 1;
    const int32_t tailRows = params.rows % tileSize;
    const bool twoFullStrips = (tileSize == TILE_BF16_176 || tileSize == TILE_BF16_192) && params.beta != 0.0f &&
                               params.rows % CUBE_ALIGNMENT == 0 &&
                               (tailRows == 0 || tailRows >= HALVES * CUBE_ALIGNMENT);
    return stripRows * tile * (gramSlots * sizeof(float) + (twoFullStrips ? HALVES : 1) * elementBytes);
}

inline uint64_t RequiredL1Bytes(int32_t operandRows, int32_t panelK, uint64_t elementBytes)
{
    constexpr uint64_t operands = 2;
    return operands * INPUT_QUEUE_DEPTH * operandRows * panelK * elementBytes;
}

inline bool FitsMemory(const TilingParams& params, int32_t tileSize, bool useHalfTiles)
{
    if (RequiredUbBytes(params, tileSize, useHalfTiles) > params.memory.ub) {
        return false;
    }
    if (params.degenerate) {
        return true;
    }
    const uint64_t elementBytes = params.dtype == DataType::FP32 ? sizeof(float) : sizeof(uint16_t);
    const int32_t operandRows = tileSize == TILE_BF16_160 ? TILE_BF16_176 : tileSize;
    const uint64_t l1Bytes = RequiredL1Bytes(operandRows, SelectPanelK(params, tileSize), elementBytes);
    const uint64_t operandBytes = INPUT_QUEUE_DEPTH * operandRows * params.baseK * elementBytes;
    const uint64_t accumulatorBytes = sizeof(float) * tileSize * tileSize;
    return l1Bytes <= params.memory.l1 && operandBytes <= params.memory.l0A && operandBytes <= params.memory.l0B &&
           accumulatorBytes <= params.memory.l0C;
}

inline Bf16TileEstimate EstimateBf16Tile(const TilingParams& params, uint32_t cores, int32_t tileSize,
                                         bool scoreWideMirror = false)
{
    int64_t taskCount = 0;
    if (tileSize == 0 || cores == 0 || !TryGetTaskCount(params.batches, params.rows, tileSize, taskCount)) {
        return {};
    }
    const uint32_t activeCores = static_cast<uint32_t>(std::min<int64_t>(taskCount, cores));
    const int32_t tailRows = params.rows % tileSize;
    if (tailRows != 0) {
        if (!FitsMemory(params, tileSize, false)) {
            return {};
        }
        return EstimateTailCost(params, tileSize, taskCount, activeCores, tailRows);
    }
    const int64_t unsplit = QUARTERS * DivideRoundUp(taskCount, activeCores);
    const bool skipMirrorSplit = tileSize == TILE_BF16_224 && params.mirror && !scoreWideMirror;
    const int64_t peak = skipMirrorSplit ? unsplit :
                                           PeakTileQuarters(params, tileSize, taskCount, activeCores, unsplit);
    const bool useHalfTiles = params.beta == 0.0f && peak < unsplit;
    if (!FitsMemory(params, tileSize, useHalfTiles)) {
        return {};
    }
    return {peak * tileSize * (tileSize + PANEL_COST), taskCount, 0, false, useHalfTiles};
}

inline bool CanBalanceMirror224(const TilingParams& params, uint32_t cores, int64_t tasks)
{
    constexpr int64_t minDiagonalsPerHeavyCore = 2;
    if (cores == 0 || params.batches == BATCH_ONE || params.rows % TILE_BF16_192 == 0 || tasks <= cores ||
        tasks > cores * RESIDUAL_WAVE_THRESHOLD) {
        return false;
    }
    const int64_t heavyCores = tasks % cores;
    const int64_t diagonals = static_cast<int64_t>(params.batches) * (params.rows / TILE_BF16_224);
    return heavyCores > 0 && diagonals >= minDiagonalsPerHeavyCore * heavyCores;
}

struct Bf16Ranking {
    int32_t wideTile{0};
    int64_t wideCost{std::numeric_limits<int64_t>::max()};
    int32_t tile{0};
    int64_t taskCount{0};
    int64_t cost{std::numeric_limits<int64_t>::max()};
    int64_t cost192{0};
    int64_t tasks224{0};
    Bf16TileEstimate tile256{};
};

inline Bf16Ranking RankBf16Tiles(const TilingParams& params, uint32_t cores, bool singleGram)
{
    const bool rowsAlignedTo256 = params.rows % TILE_BF16_256 == 0;
    const bool fullKPanels = params.reductionSize % KL1_BF16_256 == 0;
    const bool canUseTile224 = params.rows % TILE_BF16_224 == 0 && fullKPanels;
    const bool canUseTile208 = fullKPanels && !params.sameView && params.rows % TILE_BF16_208 == 0;
    const bool singleBatchResidual = params.beta != 0.0f && !params.sameView && params.batches == BATCH_ONE &&
                                     rowsAlignedTo256 && fullKPanels;
    const int64_t shortQueueLimit = cores * RESIDUAL_WAVE_THRESHOLD;
    Bf16Ranking ranking;
    Bf16TileEstimate tile240{};
    ranking.tile256 = EstimateBf16Tile(params, cores, TILE_BF16_256);
    const bool scoreWideMirror = params.mirror &&
                                 (params.batches != BATCH_ONE || ranking.tile256.IsSingleFullWave(cores));
    const auto tile224 = canUseTile224 ? EstimateBf16Tile(params, cores, TILE_BF16_224, scoreWideMirror) :
                                         Bf16TileEstimate{};
    for (int32_t tileSize :
         {TILE_BF16_256, TILE_BF16_240, TILE_BF16_224, TILE_BF16_208, TILE_BF16_192, TILE_BF16_176, TILE_BF16_160}) {
        if (tileSize == TILE_BF16_160 && (!singleGram || ranking.tile == 0)) {
            break;
        }
        if ((tileSize == TILE_BF16_224 && !canUseTile224) || (tileSize == TILE_BF16_208 && !canUseTile208)) {
            continue;
        }
        Bf16TileEstimate estimate{};
        if (tileSize == TILE_BF16_256) {
            estimate = ranking.tile256;
        } else if (tileSize == TILE_BF16_224) {
            estimate = tile224;
        } else {
            estimate = EstimateBf16Tile(params, cores, tileSize);
        }
        if (estimate.taskCount == 0 || (tileSize == TILE_BF16_160 && estimate.taskCount > cores)) {
            continue;
        }
        if (tileSize == TILE_BF16_240) {
            tile240 = estimate;
        } else if (tileSize == TILE_BF16_224) {
            ranking.tasks224 = estimate.taskCount;
        }
        const bool shortQueue = estimate.taskCount <= shortQueueLimit;
        int64_t cost = estimate.cost;
        if (rowsAlignedTo256 && estimate.tailRows != 0 &&
            (params.beta == 0.0f || tileSize == TILE_BF16_176 || (canUseTile224 && shortQueue))) {
            cost += cost * CUBE_ALIGNMENT / tileSize;
        }
        if (scoreWideMirror && tileSize == TILE_BF16_240 && estimate.tailRows != 0 && shortQueue &&
            ((rowsAlignedTo256 && ranking.tile256.taskCount > 0) || tile224.taskCount > 0)) {
            cost += cost * PANEL_COST / tileSize;
        }
        if (singleBatchResidual) {
            const bool eligibleTail = estimate.tailRows == 0 || (shortQueue && estimate.tailRows * HALVES >= tileSize);
            if (tileSize == TILE_BF16_192 && eligibleTail &&
                (tile240.taskCount == 0 || !CanGroupResidualTiles240(params, cores, tile240.tailRows))) {
                cost -= cost * PANEL_COST / tileSize;
            } else if (tileSize == TILE_BF16_240 && !shortQueue && !canUseTile224 &&
                       params.reductionSize < params.rows * QUARTERS) {
                cost -= cost * CUBE_ALIGNMENT / tileSize;
            }
        }
        if (tileSize == TILE_BF16_192) {
            ranking.cost192 = cost;
        }
        if (tileSize >= TILE_BF16_224 && !estimate.useHalfTiles && cost < ranking.wideCost &&
            params.reductionSize % SelectPanelK(params, tileSize) == 0) {
            constexpr int64_t minWideWaves = 2;
            ranking.wideTile = estimate.taskCount >= minWideWaves * cores ? tileSize : 0;
            ranking.wideCost = cost;
        }
        if (cost < ranking.cost) {
            ranking.tile = tileSize;
            ranking.taskCount = estimate.taskCount;
            ranking.cost = cost;
        }
    }
    return ranking;
}

inline int64_t ReuseDiscount(const TilingParams& params, int32_t tile, uint32_t cores,
                             const Bf16TileEstimate& estimate)
{
    if (tile == 0 || cores == 0) {
        return 0;
    }
    const int64_t side = params.rows / tile;
    const int64_t fullTasks = params.batches * side * (side + 1) / HALVES;
    const int32_t tail = estimate.tailRows;
    const bool keepWideTail = tile == TILE_BF16_256 && tail * HALVES >= tile;
    if ((tail != 0 && !keepWideTail) || side < HALVES || fullTasks <= cores) {
        return 0;
    }
    if (params.alpha == 1.0f && params.beta == 0.0f && estimate.multipleHeavyTails) {
        return 0;
    }
    const int64_t spread = std::min<int64_t>(HALVES * cores, params.batches * side);
    const int64_t clustered = std::min(spread, side + DivideRoundUp(cores, side));
    const uint64_t bytes = static_cast<uint64_t>(spread) * tile * params.reductionSize * sizeof(uint16_t);
    const int64_t waves = DivideRoundUp(fullTasks, cores);
    if (bytes < params.memory.l2 / HALVES || (spread - clustered) * waves <= cores + clustered * waves) {
        return 0;
    }
    const int64_t transport = estimate.cost / (tile + PANEL_COST) * PANEL_COST;
    return transport / spread * (spread - clustered);
}

inline void SelectTransposedSchedule(TilingParams& params, uint32_t cores)
{
    if (params.batches == BATCH_ONE || params.sameView || params.inplace || params.memory.l2 == 0) {
        return;
    }
    int64_t best = std::numeric_limits<int64_t>::max();
    for (int32_t tile : {TILE_BF16_256, TILE_BF16_192}) {
        const auto estimate = EstimateBf16Tile(params, cores, tile);
        if (estimate.taskCount == 0) {
            continue;
        }
        const int64_t discount = ReuseDiscount(params, tile, cores, estimate);
        const int64_t cost = estimate.cost - discount;
        if (cost < best && (tile == TILE_BF16_256 || discount > 0)) {
            best = cost;
            params.tileSize = tile;
            params.roundRobin = discount > 0;
        }
    }
}

inline int64_t FullGramTasks(const TilingParams& params, int32_t tile)
{
    if (tile == 0) {
        return 0;
    }
    const int64_t side = params.rows / tile;
    return params.batches * side * (side + 1) / HALVES;
}

inline bool FitsGramWave(const TilingParams& params, uint32_t cores, int32_t tile, const Bf16TileEstimate& estimate)
{
    if (estimate.taskCount <= cores) {
        return true;
    }
    const int64_t alignedRows = DivideRoundUp(estimate.tailRows, CUBE_ALIGNMENT) * CUBE_ALIGNMENT;
    const int64_t fullTasks = FullGramTasks(params, tile);
    const int64_t tailTasks = estimate.taskCount - fullTasks;
    const int64_t spareCores = cores - fullTasks;
    return params.reductionSize % params.baseK == 0 && HALVES * alignedRows < tile && tailTasks <= HALVES * spareCores;
}

inline void RefineGramTile(TilingParams& params, uint32_t cores, const Bf16Ranking& ranking)
{
    const int32_t tile = params.tileSize;
    if (tile == 0 || (tile == TILE_BF16_176 && params.rows % CUBE_ALIGNMENT == 0) ||
        FullGramTasks(params, tile) > cores) {
        return;
    }

    int64_t bestCost = tile == TILE_BF16_256 ? ranking.tile256.cost : ranking.cost;
    for (int32_t candidate : {TILE_BF16_224, TILE_BF16_208}) {
        if (params.rows % candidate == 0 && params.reductionSize % KL1_BF16_256 == 0) {
            continue;
        }
        const auto estimate = EstimateBf16Tile(params, cores, candidate);
        if (estimate.taskCount > 0 && estimate.cost < bestCost && FitsGramWave(params, cores, candidate, estimate)) {
            bestCost = estimate.cost;
            params.tileSize = candidate;
        }
    }
}

inline bool CanSpreadGramTails(const TilingParams& params, uint32_t cores, const Bf16Ranking& ranking)
{
    const auto& tile256 = ranking.tile256;
    if (tile256.taskCount == 0 || tile256.taskCount > cores || params.rows % TILE_BF16_240 == 0) {
        return false;
    }
    if (ranking.tile != TILE_BF16_240) {
        constexpr int64_t twoWaves = 2;
        const int64_t alignmentCost = tile256.cost * CUBE_ALIGNMENT / TILE_BF16_256;
        if (tile256.tailRows == 0 || ranking.taskCount <= twoWaves * cores ||
            tile256.cost - ranking.cost > alignmentCost) {
            return false;
        }
    }
    const int64_t spareCores = cores - FullGramTasks(params, TILE_BF16_240);
    const int64_t fullTilesPerSide = params.rows / TILE_BF16_240;
    const int64_t tailTasks = params.batches * (fullTilesPerSide + 1);
    return spareCores > 0 && tailTasks > HALVES * spareCores;
}

inline int32_t SelectSingleWaveGramTile(const TilingParams& params, uint32_t cores, int64_t bestCost)
{
    int32_t tile = TILE_BF16_256;
    for (int32_t candidate : {TILE_BF16_224, TILE_BF16_208}) {
        const auto estimate = EstimateBf16Tile(params, cores, candidate);
        if (estimate.taskCount == 0 || estimate.taskCount > cores) {
            continue;
        }
        const int64_t tailCost = estimate.tailRows == 0 ? 0 : estimate.cost * CUBE_ALIGNMENT / candidate;
        const int64_t cost = estimate.cost + tailCost;
        if (cost < bestCost) {
            tile = candidate;
            bestCost = cost;
        }
    }
    return tile;
}

inline bool PreferMirrorHalves(const TilingParams& params, uint32_t cores, int64_t peak)
{
    const int32_t tile = params.tileSize;
    if (tile == TILE_BF16_256) {
        return true;
    }
    const auto current = EstimateBf16Tile(params, cores, tile, true);
    const int64_t currentWork = current.cost * tile / (tile + PANEL_COST);
    const int64_t halfWork = peak * TILE_BF16_256 * TILE_BF16_256;
    const int64_t side = params.rows / TILE_BF16_256;
    const int64_t tolerance = currentWork / (HALVES * (side + 1));
    return halfWork <= currentWork + tolerance;
}

inline bool PreferResidualHalves(const TilingParams& params, uint32_t cores, const Bf16Ranking& ranking)
{
    const int64_t tasks = ranking.tile256.taskCount;
    if (params.beta == 0.0f || (params.sameView && !params.mirror) || params.rows <= TILE_BF16_256 ||
        ranking.tile256.tailRows != 0 || params.reductionSize < KL1_BF16_256 ||
        params.reductionSize % KL1_BF16_128 != 0 || tasks == 0 ||
        tasks > std::numeric_limits<int32_t>::max() / QUARTERS) {
        return false;
    }
    const uint32_t activeCores = static_cast<uint32_t>(std::min<int64_t>(tasks, cores));
    const int64_t unsplit = QUARTERS * DivideRoundUp(tasks, activeCores);
    const int64_t peak = PeakBandQuarters(params, tasks, activeCores, unsplit);
    if ((!params.mirror && peak >= unsplit) || !FitsMemory(params, TILE_BF16_256, true)) {
        return false;
    }
    if (params.mirror) {
        return PreferMirrorHalves(params, cores, peak);
    }
    const bool deepQueue = HALVES * tasks > RESIDUAL_WAVE_THRESHOLD * activeCores;
    const int64_t cost = peak * TILE_BF16_256 * (TILE_BF16_256 + PANEL_COST);
    const int64_t waitCost = cost * (deepQueue ? PANEL_COST : CUBE_ALIGNMENT) / TILE_BF16_256;
    const int64_t longReduction = static_cast<int64_t>(params.rows) * QUARTERS;
    if (params.reductionSize >= longReduction) {
        return false;
    }
    int64_t panelCost = 0;
    if (params.reductionSize > params.rows && SelectPanelK(params, ranking.tile) > KL1_BF16_128) {
        panelCost = waitCost * (params.reductionSize - params.rows) / longReduction;
    }
    return cost + waitCost + panelCost < ranking.cost;
}

inline void SelectBf16Schedule(TilingParams& params, uint32_t cores)
{
    const bool longStride = params.rows > BF16_LONG_STRIDE_LIMIT || params.reductionSize > BF16_LONG_STRIDE_LIMIT;
    const bool largeGram = params.rows >= MIN_TAIL_EXTENT && params.reductionSize >= MIN_TAIL_EXTENT;
    const bool pureGram = largeGram && !params.inplace && !params.sameView && params.alpha == 1.0f &&
                          params.beta == 0.0f;
    if (longStride || params.transposeA) {
        params.tileSize = FitsMemory(params, TILE_BF16_256, false) ? TILE_BF16_256 : 0;
        if (params.tileSize == 0 || longStride) {
            return;
        }
        if (params.reductionSize % params.baseK == 0) {
            SelectTransposedSchedule(params, cores);
            return;
        }
        if (!pureGram) {
            return;
        }
    }

    const bool singleGram = pureGram && !params.transposeA && params.batches == BATCH_ONE;
    const auto ranking = RankBf16Tiles(params, cores, singleGram);
    if (params.transposeA) {
        if (ranking.tile == TILE_BF16_176 && params.rows % TILE_BF16_176 != 0 && params.rows % TILE_BF16_192 == 0 &&
            ranking.cost192 > 0 && ranking.cost192 < ranking.tile256.cost) {
            params.tileSize = TILE_BF16_192;
        }
        return;
    }

    int32_t selectedTile = ranking.tile;
    if (pureGram && ((selectedTile == TILE_BF16_240 && ranking.tile256.IsSingleFullWave(cores)) ||
                     CanSpreadGramTails(params, cores, ranking))) {
        selectedTile = SelectSingleWaveGramTile(params, cores, ranking.tile256.cost);
    }
    constexpr int32_t mirrorCostTolerance = CUBE_ALIGNMENT / QUARTERS;
    if (params.mirror && (selectedTile == TILE_BF16_224 || selectedTile == TILE_BF16_240) && ranking.cost192 > 0 &&
        ranking.cost192 - ranking.cost <= ranking.cost * mirrorCostTolerance / TILE_BF16_192) {
        selectedTile = TILE_BF16_192;
    }
    const bool mirror = params.mirror && largeGram;
    if (mirror && selectedTile == TILE_BF16_192 && CanBalanceMirror224(params, cores, ranking.tasks224)) {
        selectedTile = TILE_BF16_224;
    }

    const bool tailGrid = params.batches == BATCH_ONE && params.rows % TILE_BF16_256 != 0;
    const bool alignedMirror = mirror && params.rows % CUBE_ALIGNMENT == 0;
    const int64_t fullTileCost = QUARTERS * TILE_BF16_256 * (TILE_BF16_256 + PANEL_COST);
    if (selectedTile == TILE_BF16_176 && (singleGram || alignedMirror) && tailGrid &&
        FullGramTasks(params, TILE_BF16_256) < cores && ranking.tile256.taskCount >= cores &&
        ranking.tile256.cost <= fullTileCost) {
        selectedTile = TILE_BF16_256;
    }
    params.tileSize = selectedTile;
    if (PreferResidualHalves(params, cores, ranking)) {
        params.tileSize = TILE_BF16_256;
        params.halfResidual = true;
        return;
    }
    if (pureGram && selectedTile != TILE_BF16_160 && params.rows % TILE_BF16_256 != 0) {
        RefineGramTile(params, cores, ranking);
    }
    const int64_t longReduction = static_cast<int64_t>(params.rows) * QUARTERS;
    if (largeGram && params.reductionSize >= longReduction && !params.sameView && !params.inplace &&
        params.tileSize >= TILE_BF16_176 && params.tileSize < TILE_BF16_224 && ranking.wideTile != 0) {
        params.tileSize = ranking.wideTile;
        params.widePipeline = true;
    }
    const bool useHalfTiles = params.tileSize == TILE_BF16_256 && ranking.tile256.useHalfTiles;
    params.aicOnly = pureGram && params.tileSize != 0 && !useHalfTiles;
}

inline int64_t CountRectangularGramTasks(int32_t rows)
{
    constexpr int32_t bandRows = 128;
    int64_t tasks = 0;
    while (rows > 0) {
        const auto narrow = DivideRoundUp(rows, TILE_BF16_160);
        const auto wide = DivideRoundUp(rows, TILE_BF16_176);
        tasks += std::min(narrow, wide);
        rows -= wide < narrow ? bandRows - CUBE_ALIGNMENT : bandRows;
    }
    return tasks;
}

inline bool PreferGramPanel192(const TilingParams& params, int64_t taskCount)
{
    if (!params.aicOnly || params.tileSize != TILE_BF16_240 ||
        RequiredL1Bytes(params.tileSize, KL1_BF16_192, sizeof(uint16_t)) > params.memory.l1) {
        return false;
    }
    if (taskCount <= params.cores) {
        return true;
    }
    const int64_t tailRows = DivideRoundUp(params.rows % params.tileSize, CUBE_ALIGNMENT) * CUBE_ALIGNMENT;
    const bool longReduction = params.panelK == KL1_BF16_128 &&
                               params.reductionSize >= static_cast<int64_t>(params.rows) * HALVES &&
                               HALVES * tailRows <= params.tileSize;
    const int64_t fullTasks = FullGramTasks(params, params.tileSize);
    if (fullTasks >= params.cores) {
        return longReduction;
    }
    constexpr int64_t maxTailsPerSpareCore = 2;
    const uint32_t spareCores = static_cast<uint32_t>(params.cores - fullTasks);
    const int64_t maxTailTasks = DivideRoundUp(taskCount - fullTasks, spareCores);
    return maxTailTasks <= maxTailsPerSpareCore &&
           (longReduction || HALVES * maxTailTasks * tailRows <= params.tileSize);
}

inline bool SelectSchedule(TilingParams& params, uint32_t availableCores)
{
    if (availableCores == 0) {
        return false;
    }
    params.baseK = SelectBaseK(params.dtype);
    if (params.degenerate) {
        params.tileSize = 0;
    } else if (params.dtype == DataType::BF16) {
        SelectBf16Schedule(params, availableCores);
    } else {
        params.tileSize = params.dtype == DataType::FP16 ? TILE_FP16 : TILE_FP32;
    }
    if ((!params.degenerate && params.tileSize == 0) ||
        ((params.degenerate || params.dtype != DataType::BF16) && !FitsMemory(params, params.tileSize, false))) {
        return false;
    }
    params.panelK = SelectPanelK(params, params.tileSize);

    int64_t taskCount = 0;
    if (!TryGetTaskCount(params.batches, params.rows, params.tileSize, taskCount)) {
        return false;
    }

    if (params.tileSize == TILE_BF16_160) {
        const int64_t rectangularTasks = CountRectangularGramTasks(params.rows);
        if (rectangularTasks <= availableCores) {
            taskCount = rectangularTasks;
        }
    }
    params.cores = params.degenerate
                       ? MIN_ACTIVE_CORES
                       : static_cast<int32_t>(std::min<int64_t>(taskCount, static_cast<int64_t>(availableCores)));
    if ((!params.widePipeline || params.reductionSize % KL1_BF16_192 == 0) && PreferGramPanel192(params, taskCount)) {
        params.panelK = KL1_BF16_192;
    }
    return true;
}

inline LaunchMode SelectLaunchMode(const TilingParams& params)
{
    const LaunchMode halfKey = params.mirror ? LaunchMode::MIX_MIRROR_HALF : LaunchMode::MIX_RESIDUAL_HALF;
    const LaunchMode mixKey = params.halfResidual ? halfKey : LaunchMode::MIX_STANDARD;
    const bool runtimeTile = params.tileSize >= TILE_BF16_176 && params.tileSize <= TILE_BF16_240;
    const LaunchMode gramKey = runtimeTile ? LaunchMode::AIC_ONLY_GRAM_RUNTIME : LaunchMode::AIC_ONLY_GRAM;
    return params.aicOnly ? gramKey : mixKey;
}

} // namespace xpu_kernels::gemm_syrk

#endif // XPU_KERNELS_GEMM_SYRK_COST_MODEL_HPP_
