/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pangu_gemm_syrk_tiling.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include "securec.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/pangu_gemm_syrk_tiling_data.h"

namespace optiling {
namespace {

using namespace pangu_gemm_syrk;

constexpr uint32_t RANK_2D = 2;
constexpr uint32_t RANK_3D = 3;
constexpr int32_t MIN_ACTIVE_CORES = 1;
constexpr int32_t BF16_LONG_STRIDE_LIMIT = 65535;
constexpr int32_t BATCH_ONE = 1;
constexpr int32_t CUBE_ALIGNMENT = 16;
constexpr int32_t TILE_BF16_208 = 208;
constexpr int32_t KL1_BF16_192 = 192;
constexpr uint64_t INPUT_QUEUE_DEPTH = 2;
constexpr int32_t QUARTERS = 4;
constexpr int32_t DIAGONAL_PARTS = 3;
constexpr int32_t HALVES = 2;
constexpr int32_t PANEL_COST = 2 * CUBE_ALIGNMENT;
constexpr int64_t RESIDUAL_WAVE_THRESHOLD = 8;
constexpr uint64_t RESIDUAL_HALF_KEY = 2;
constexpr uint64_t MIRROR_HALF_KEY = 4;
constexpr int32_t MIN_TAIL_EXTENT = 1024;
constexpr int32_t TILE_BF16_160 = 160;
constexpr uint64_t GRAM_AIC_ONLY_KEY = 1;
constexpr uint64_t GRAM_RUNTIME_KEY = 3;

struct CompileInfo {};

const char* DtypeName(const ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_BF16:
            return "BF16";
        case ge::DT_FLOAT16:
            return "FP16";
        case ge::DT_FLOAT:
            return "FP32";
        default:
            return "unsupported";
    }
}

bool IsSupportedDtype(const ge::DataType dtype)
{
    return dtype == ge::DT_BF16 || dtype == ge::DT_FLOAT16 || dtype == ge::DT_FLOAT;
}

bool IsSupportedStorageFormat(const ge::Format format, uint32_t rank)
{
    return format == ge::FORMAT_ND || (rank == RANK_3D && format == ge::FORMAT_NCL);
}

bool TryGetTaskCount(int32_t batches, int32_t rows, int32_t tileSize, int64_t& taskCount)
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
    ge::DataType dtype{};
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

int64_t DivideRoundUp(int64_t dividend, uint32_t divisor)
{
    if (divisor == 0) {
        OP_LOGE("PanguGemmSyrk", "expected a nonzero divisor for rounded division");
        return 0;
    }
    return (dividend + divisor - 1) / divisor;
}

int32_t SelectPanelK(const TilingParams& params, int32_t tileSize)
{
    if (params.dtype != ge::DT_BF16) {
        return params.dtype == ge::DT_FLOAT ? KL1_FP32 : KL1_FP16;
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
int64_t PeakResidualQuarters(const TilingParams& params, int32_t tileSize, int64_t taskCount, uint32_t cores,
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
        // T256/K128 can still split strided diagonals, but a heavy core may receive none.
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
int64_t PeakBandQuarters(const TilingParams& params, int64_t taskCount, uint32_t cores,
                         int64_t unsplitQuarters)
{
    const int64_t diagonalCount = static_cast<int64_t>(params.batches) * (params.rows / TILE_BF16_256);
    const int64_t offDiagonalCount = taskCount - diagonalCount;
    const int64_t totalQuarters = QUARTERS * offDiagonalCount + DIAGONAL_PARTS * diagonalCount;
    const int64_t offDiagonalBound = QUARTERS * DivideRoundUp(offDiagonalCount, cores);
    const int64_t halfTileBound = HALVES * DivideRoundUp(HALVES * offDiagonalCount + diagonalCount, cores);
    return std::min(unsplitQuarters, std::max({DivideRoundUp(totalQuarters, cores), offDiagonalBound, halfTileBound}));
}

int64_t PeakTileQuarters(const TilingParams& params, int32_t tileSize, int64_t taskCount, uint32_t cores,
                         int64_t unsplitQuarters)
{
    if (params.beta != 0.0f) {
        const int64_t peak = PeakResidualQuarters(params, tileSize, taskCount, cores, unsplitQuarters);
        // Deep double-buffered queues and mirror traffic can hide the diagonal savings.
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
    int64_t cost;
    int64_t taskCount;
    int32_t tailRows;
    bool multipleHeavyTails{false};
    bool useHalfTiles{false};

    bool IsSingleFullWave(uint32_t cores) const { return tailRows == 0 && taskCount > 0 && taskCount <= cores; }
};

int64_t TailPrefixLimit(int32_t tileSize, int32_t tailRows)
{
    return tailRows == 0 ? 0 : (tileSize + tailRows / HALVES) / tailRows;
}

// Mirror the light-core prefix and cyclic tail assignment in TailTileTasks.
Bf16TileEstimate EstimateTailCost(const TilingParams& params, int32_t tileSize, int64_t taskCount, uint32_t cores,
                                  int32_t tailRows)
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
bool CanGroupResidualTiles240(const TilingParams& params, uint32_t cores, int32_t tailRows)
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
uint64_t RequiredUbBytes(const TilingParams& params, int32_t tileSize, bool useHalfTiles)
{
    const uint64_t elementBytes = params.dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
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
        if (params.dtype == ge::DT_BF16 && !params.transposeA && params.rows <= BF16_LONG_STRIDE_LIMIT &&
            (tileSize == TILE_BF16_256 || (tileSize == TILE_BF16_224 && params.rows % TILE_BF16_224 == 0))) {
            const uint64_t copies = tileSize == TILE_BF16_224 ? HALVES : 1;
            return tile * tile / HALVES * (sizeof(float) + copies * elementBytes);
        }
        return tile * tile / HALVES * sizeof(float) + HALVES * CUBE_ALIGNMENT * tile * elementBytes;
    }
    const bool bf16 = params.dtype == ge::DT_BF16;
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

uint64_t RequiredL1Bytes(int32_t operandRows, int32_t panelK, uint64_t elementBytes)
{
    constexpr uint64_t operands = 2;
    return operands * INPUT_QUEUE_DEPTH * operandRows * panelK * elementBytes;
}

bool FitsMemory(const TilingParams& params, int32_t tileSize, bool useHalfTiles)
{
    if (RequiredUbBytes(params, tileSize, useHalfTiles) > params.memory.ub) {
        return false;
    }
    if (params.degenerate) {
        return true;
    }
    // Both input queues are double buffered. The accumulator stages share one full FP32 tile.
    const uint64_t elementBytes = params.dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
    const int32_t operandRows = tileSize == TILE_BF16_160 ? TILE_BF16_176 : tileSize;
    const uint64_t l1Bytes = RequiredL1Bytes(operandRows, SelectPanelK(params, tileSize), elementBytes);
    const uint64_t operandBytes = INPUT_QUEUE_DEPTH * operandRows * params.baseK * elementBytes;
    const uint64_t accumulatorBytes = sizeof(float) * tileSize * tileSize;
    return l1Bytes <= params.memory.l1 && operandBytes <= params.memory.l0A && operandBytes <= params.memory.l0B &&
           accumulatorBytes <= params.memory.l0C;
}

Bf16TileEstimate EstimateBf16Tile(const TilingParams& params, uint32_t cores, int32_t tileSize,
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

bool CanBalanceMirror224(const TilingParams& params, uint32_t cores, int64_t tasks)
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

Bf16Ranking RankBf16Tiles(const TilingParams& params, uint32_t cores, bool singleGram)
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
        // The single-wave kernel only refines a feasible standard schedule.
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
        // Favor aligned panels when a small reduction in tail area would add another transfer.
        if (rowsAlignedTo256 && estimate.tailRows != 0 &&
            (params.beta == 0.0f || tileSize == TILE_BF16_176 || (canUseTile224 && shortQueue))) {
            cost += cost * CUBE_ALIGNMENT / tileSize;
        }
        // A narrow mirror strip needs extra transfers compared with a full wide strip.
        if (scoreWideMirror && tileSize == TILE_BF16_240 && estimate.tailRows != 0 && shortQueue &&
            ((rowsAlignedTo256 && ranking.tile256.taskCount > 0) || tile224.taskCount > 0)) {
            cost += cost * PANEL_COST / tileSize;
        }
        if (singleBatchResidual) {
            // Wide K panels amortize the transfer overhead of single-batch residuals.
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
            // Keep the original schedule if the cheapest wide tile cannot fill two waves.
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

// One wave covers either scattered input panels or adjacent triangular tasks.
int64_t ReuseDiscount(const TilingParams& params, int32_t tile, uint32_t cores, const Bf16TileEstimate& estimate)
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
    // With direct stores, a second tail wave on busy cores can outweigh the shared reads.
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
    // Discount the transport term only. Keep the peak compute and tail costs.
    const int64_t transport = estimate.cost / (tile + PANEL_COST) * PANEL_COST;
    return transport / spread * (spread - clustered);
}

void SelectTransposedSchedule(TilingParams& params, uint32_t cores)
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

int64_t FullGramTasks(const TilingParams& params, int32_t tile)
{
    if (tile == 0) {
        return 0;
    }
    const int64_t side = params.rows / tile;
    return params.batches * side * (side + 1) / HALVES;
}

bool FitsGramWave(const TilingParams& params, uint32_t cores, int32_t tile, const Bf16TileEstimate& estimate)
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

void RefineGramTile(TilingParams& params, uint32_t cores, const Bf16Ranking& ranking)
{
    const int32_t tile = params.tileSize;
    if (tile == 0 || (tile == TILE_BF16_176 && params.rows % CUBE_ALIGNMENT == 0) ||
        FullGramTasks(params, tile) > cores) {
        return;
    }

    // Complete grids with full K panels already participated in the standard ranking.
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

bool CanSpreadGramTails(const TilingParams& params, uint32_t cores, const Bf16Ranking& ranking)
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

int32_t SelectSingleWaveGramTile(const TilingParams& params, uint32_t cores, int64_t bestCost)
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

bool PreferMirrorHalves(const TilingParams& params, uint32_t cores, int64_t peak)
{
    const int32_t tile = params.tileSize;
    if (tile == TILE_BF16_256) {
        return true;
    }
    // Re-estimate the chosen tile before ranking adjustments, including its existing diagonal split.
    const auto current = EstimateBf16Tile(params, cores, tile, true);
    const int64_t currentWork = current.cost * tile / (tile + PANEL_COST);
    const int64_t halfWork = peak * TILE_BF16_256 * TILE_BF16_256;
    // Use one quarter of the diagonal share as an estimated scheduling tolerance.
    const int64_t side = params.rows / TILE_BF16_256;
    const int64_t tolerance = currentWork / (HALVES * (side + 1));
    return halfWork <= currentWork + tolerance;
}

bool PreferResidualHalves(const TilingParams& params, uint32_t cores, const Bf16Ranking& ranking)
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
    // Each task publishes twice to one Gram slot. Charge extra wait time for deep queues.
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

void SelectBf16Schedule(TilingParams& params, uint32_t cores)
{
    const bool longStride = params.rows > BF16_LONG_STRIDE_LIMIT || params.reductionSize > BF16_LONG_STRIDE_LIMIT;
    const bool largeGram = params.rows >= MIN_TAIL_EXTENT && params.reductionSize >= MIN_TAIL_EXTENT;
    const bool pureGram = largeGram && !params.inplace && !params.sameView && params.alpha == 1.0f &&
                          params.beta == 0.0f;
    if (longStride || params.transposeA) {
        // The transposed reduction-tail route always requires a valid T256 fallback.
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

int32_t SelectBaseK(const ge::DataType dtype) { return dtype == ge::DT_FLOAT ? BASE_K_FP32 : BASE_K_BF16_FP16; }

bool ReadAttributes(const gert::TilingContext* context, TilingParams& params)
{
    const auto* attributes = context->GetAttrs();
    if (attributes == nullptr) {
        OP_LOGE(context->GetNodeName(), "invalid attrs: expected SYRK attributes, actual nullptr");
        return false;
    }
    const bool* transposeAPtr = attributes->GetAttrPointer<bool>(ATTR_TRANSPOSE_A);
    const bool* assumeSymmetricAPtr = attributes->GetAttrPointer<bool>(ATTR_ASSUME_SYMMETRIC_A);
    const float* alphaPtr = attributes->GetAttrPointer<float>(ATTR_ALPHA);
    const float* betaPtr = attributes->GetAttrPointer<float>(ATTR_BETA);
    const bool* sameViewPtr = attributes->GetAttrPointer<bool>(ATTR_SAME_VIEW);
    const bool* inplacePtr = attributes->GetAttrPointer<bool>(ATTR_INPLACE);
    if (transposeAPtr == nullptr || assumeSymmetricAPtr == nullptr || alphaPtr == nullptr || betaPtr == nullptr ||
        sameViewPtr == nullptr || inplacePtr == nullptr) {
        OP_LOGE(context->GetNodeName(),
                "invalid attrs: expected all six attributes, actual presence transpose_a=%d assume_symmetric_a=%d "
                "alpha=%d beta=%d same_view=%d inplace=%d",
                transposeAPtr != nullptr, assumeSymmetricAPtr != nullptr, alphaPtr != nullptr, betaPtr != nullptr,
                sameViewPtr != nullptr, inplacePtr != nullptr);
        return false;
    }
    params.transposeA = *transposeAPtr;
    params.assumeSymmetricA = *assumeSymmetricAPtr;
    params.alpha = *alphaPtr;
    params.beta = *betaPtr;
    params.sameView = *sameViewPtr;
    params.inplace = *inplacePtr;
    return true;
}

std::string ShapeString(const gert::Shape& shape)
{
    std::string text = "[";
    for (size_t index = 0; index < shape.GetDimNum(); ++index) {
        if (index != 0) {
            text += ",";
        }
        text += std::to_string(shape.GetDim(index));
    }
    return text + "]";
}

bool CheckOutputShape(const gert::TilingContext* context, const char* name, const gert::Shape& shape,
                      const TilingParams& params)
{
    if (shape.GetDimNum() != params.rank) {
        OP_LOGE(context->GetNodeName(), "invalid %s rank: expected %u, actual %zu", name, params.rank,
                static_cast<size_t>(shape.GetDimNum()));
        return false;
    }
    const bool batched = params.rank == RANK_3D;
    if ((batched && shape.GetDim(0) != params.batches) || shape.GetDim(params.rank - RANK_2D) != params.rows ||
        shape.GetDim(params.rank - 1) != params.rows) {
        OP_LOGE(context->GetNodeName(), "invalid %s shape: expected rank=%u batches=%d square=%dx%d, actual %s", name,
                params.rank, params.batches, params.rows, params.rows, ShapeString(shape).c_str());
        return false;
    }
    return true;
}

bool CheckTensorSizes(const gert::TilingContext* context, const TilingParams& params)
{
    const int64_t batchRows = static_cast<int64_t>(params.batches) * params.rows;
    if (batchRows == 0) {
        return true;
    }
    const int64_t elementBytes = params.dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
    const int64_t maxElements = std::numeric_limits<int64_t>::max() / elementBytes;
    const int64_t maxColumns = maxElements / batchRows;
    if (params.reductionSize > maxColumns || params.rows > maxColumns) {
        OP_LOGE(context->GetNodeName(),
                "tensor size overflow: expected at most %ld elements per %s tensor (%ld columns for %ld rows), "
                "actual batches=%d rows=%d input columns=%d output columns=%d",
                maxElements, DtypeName(params.dtype), maxColumns, batchRows, params.batches, params.rows,
                params.reductionSize, params.rows);
        return false;
    }
    return true;
}

bool ValidateOptionalInput(const gert::TilingContext* context, TilingParams& params)
{
    const auto* residualShape = context->GetOptionalInputShape(INPUT_C);
    const auto* residualDesc = context->GetOptionalInputDesc(INPUT_C);
    if ((residualShape == nullptr) != (residualDesc == nullptr)) {
        OP_LOGE(context->GetNodeName(),
                "invalid optional c: expected matching shape and desc presence, actual shape=%d desc=%d",
                residualShape != nullptr, residualDesc != nullptr);
        return false;
    }
    const bool hasResidual = residualShape != nullptr;
    if (hasResidual) {
        const auto format = residualDesc->GetFormat().GetStorageFormat();
        const auto dtype = residualDesc->GetDataType();
        if (!IsSupportedStorageFormat(format, params.rank) || dtype != params.dtype) {
            OP_LOGE(context->GetNodeName(), "invalid c: expected ND/NCL(rank3) and dtype=%s, actual format=%d dtype=%d",
                    DtypeName(params.dtype), static_cast<int32_t>(format), static_cast<int32_t>(dtype));
            return false;
        }
        if (!CheckOutputShape(context, "c", residualShape->GetStorageShape(), params)) {
            return false;
        }
    }
    if (params.beta != 0.0f && !hasResidual) {
        OP_LOGE(context->GetNodeName(), "invalid c presence: expected c for nonzero beta=%g, actual absent",
                params.beta);
        return false;
    }
    if (params.inplace && params.sameView) {
        OP_LOGE(context->GetNodeName(),
                "invalid alias contract: expected distinct a and c for inplace, actual inplace=1 same_view=1");
        return false;
    }
    if (params.assumeSymmetricA && params.physicalRows != params.physicalColumns) {
        OP_LOGE(context->GetNodeName(), "invalid assume_symmetric_a: expected square physical a, actual %ldx%ld",
                params.physicalRows, params.physicalColumns);
        return false;
    }

    params.mirror = params.dtype != ge::DT_FLOAT && params.assumeSymmetricA && params.sameView && hasResidual &&
                    params.beta != 0.0f && !params.inplace && !params.degenerate;
    return true;
}

bool ValidateInputs(const gert::TilingContext* context, TilingParams& params)
{
    const auto* inputShapePtr = context->GetInputShape(INPUT_A);
    const auto* inputDesc = context->GetInputDesc(INPUT_A);
    const auto* outputShapePtr = context->GetOutputShape(OUTPUT_OUT);
    const auto* outputDesc = context->GetOutputDesc(OUTPUT_OUT);
    if (inputShapePtr == nullptr || inputDesc == nullptr || outputShapePtr == nullptr || outputDesc == nullptr) {
        OP_LOGE(context->GetNodeName(),
                "invalid tiling context: expected a/out shape and desc, actual presence a_shape=%d a_desc=%d "
                "out_shape=%d out_desc=%d",
                inputShapePtr != nullptr, inputDesc != nullptr, outputShapePtr != nullptr, outputDesc != nullptr);
        return false;
    }

    if (!ReadAttributes(context, params)) {
        return false;
    }

    const auto& inputShape = inputShapePtr->GetStorageShape();
    const auto& outputShape = outputShapePtr->GetStorageShape();
    params.rank = inputShape.GetDimNum();
    if (params.rank != RANK_2D && params.rank != RANK_3D) {
        OP_LOGE(context->GetNodeName(), "invalid a rank: expected 2 or 3, actual %u", params.rank);
        return false;
    }

    const ge::Format inputFormat = inputDesc->GetFormat().GetStorageFormat();
    const ge::Format outputFormat = outputDesc->GetFormat().GetStorageFormat();
    if (!IsSupportedStorageFormat(inputFormat, params.rank) || !IsSupportedStorageFormat(outputFormat, params.rank)) {
        OP_LOGE(context->GetNodeName(), "invalid format: expected ND/NCL(rank3) for a/out, actual a=%d out=%d",
                static_cast<int32_t>(inputFormat), static_cast<int32_t>(outputFormat));
        return false;
    }

    params.dtype = inputDesc->GetDataType();
    if (!IsSupportedDtype(params.dtype) || outputDesc->GetDataType() != params.dtype) {
        OP_LOGE(context->GetNodeName(), "invalid dtype: expected BF16/FP16/FP32 and matching out, actual a=%d out=%d",
                static_cast<int32_t>(params.dtype), static_cast<int32_t>(outputDesc->GetDataType()));
        return false;
    }

    const int64_t batchValue = params.rank == RANK_3D ? inputShape.GetDim(0) : BATCH_ONE;
    params.physicalRows = inputShape.GetDim(params.rank - RANK_2D);
    params.physicalColumns = inputShape.GetDim(params.rank - 1);
    const int64_t logicalRows = params.transposeA ? params.physicalColumns : params.physicalRows;
    const int64_t logicalReductionSize = params.transposeA ? params.physicalRows : params.physicalColumns;
    const int64_t maxDimension = std::numeric_limits<int32_t>::max();
    if (batchValue < 0 || logicalRows < 0 || logicalReductionSize < 0 || batchValue > maxDimension ||
        logicalRows > maxDimension || logicalReductionSize > maxDimension) {
        OP_LOGE(context->GetNodeName(), "invalid a shape: expected dimensions in [0,%ld], actual %s", maxDimension,
                ShapeString(inputShape).c_str());
        return false;
    }
    params.batches = static_cast<int32_t>(batchValue);
    params.rows = static_cast<int32_t>(logicalRows);
    params.reductionSize = static_cast<int32_t>(logicalReductionSize);
    params.stride = static_cast<int32_t>(params.physicalColumns);
    if (!CheckOutputShape(context, "out", outputShape, params) || !CheckTensorSizes(context, params)) {
        return false;
    }
    params.degenerate = params.batches == 0 || params.rows == 0 || params.reductionSize == 0 || params.alpha == 0.0f;
    return ValidateOptionalInput(context, params);
}

bool ReadResources(gert::TilingContext* context, CoreMemory& memory, uint32_t& cores)
{
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "invalid platform info: expected A5 platform resources, actual nullptr");
        return false;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const auto soc = platform.GetSocVersion();
    if (soc != platform_ascendc::SocVersion::ASCEND950) {
        OP_LOGE(context->GetNodeName(), "expected Ascend950, actual SoC=%d", static_cast<int32_t>(soc));
        return false;
    }
    const uint32_t aic = platform.GetCoreNumAic();
    const uint32_t aiv = platform.GetCoreNumAiv();
    // KERNEL_TYPE_MIX_AIC_1_2 reserves one pair of AIVs per launched block.
    cores = std::min(aic, aiv / MIX_AIC_AIV_RATIO);
    if (cores == 0) {
        OP_LOGE(context->GetNodeName(), "expected at least one MIX group, actual AIC=%u AIV=%u", aic, aiv);
        return false;
    }
    using platform_ascendc::CoreMemType;
    platform.GetCoreMemSize(CoreMemType::UB, memory.ub);
    platform.GetCoreMemSize(CoreMemType::L1, memory.l1);
    platform.GetCoreMemSize(CoreMemType::L0_A, memory.l0A);
    platform.GetCoreMemSize(CoreMemType::L0_B, memory.l0B);
    platform.GetCoreMemSize(CoreMemType::L0_C, memory.l0C);
    platform.GetCoreMemSize(CoreMemType::L2, memory.l2);
    return true;
}

int64_t CountRectangularGramTasks(int32_t rows)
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

// Tune the reduction panel after ranking so the original tile and core distribution stay intact.
bool PreferGramPanel192(const TilingParams& params, int64_t taskCount)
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

bool SelectSchedule(gert::TilingContext* context, TilingParams& params)
{
    uint32_t cores = 0;
    if (!ReadResources(context, params.memory, cores)) {
        return false;
    }
    params.baseK = SelectBaseK(params.dtype);
    if (params.degenerate) {
        params.tileSize = 0;
    } else if (params.dtype == ge::DT_BF16) {
        SelectBf16Schedule(params, cores);
    } else {
        params.tileSize = params.dtype == ge::DT_FLOAT16 ? TILE_FP16 : TILE_FP32;
    }
    if ((!params.degenerate && params.tileSize == 0) ||
        ((params.degenerate || params.dtype != ge::DT_BF16) && !FitsMemory(params, params.tileSize, false))) {
        const auto& memory = params.memory;
        OP_LOGE(context->GetNodeName(),
                "expected a feasible tile within device limits, actual dtype=%s shape=(%d,%d,%d) cores=%u UB=%lu "
                "L1=%lu L0A=%lu L0B=%lu L0C=%lu",
                DtypeName(params.dtype), params.batches, params.rows, params.reductionSize, cores, memory.ub, memory.l1,
                memory.l0A, memory.l0B, memory.l0C);
        return false;
    }
    params.panelK = SelectPanelK(params, params.tileSize);

    int64_t taskCount = 0;
    if (!TryGetTaskCount(params.batches, params.rows, params.tileSize, taskCount)) {
        OP_LOGE(context->GetNodeName(), "task count overflow: expected <= %d, actual batches=%d rows=%d tile=%d",
                std::numeric_limits<int32_t>::max(), params.batches, params.rows, params.tileSize);
        return false;
    }

    if (params.tileSize == TILE_BF16_160) {
        const int64_t rectangularTasks = CountRectangularGramTasks(params.rows);
        if (rectangularTasks <= cores) {
            taskCount = rectangularTasks;
        }
    }
    params.cores = params.degenerate ? MIN_ACTIVE_CORES :
                                       static_cast<int32_t>(std::min<int64_t>(taskCount, static_cast<int64_t>(cores)));
    if ((!params.widePipeline || params.reductionSize % KL1_BF16_192 == 0) && PreferGramPanel192(params, taskCount)) {
        params.panelK = KL1_BF16_192;
    }
    return true;
}

ge::graphStatus WriteTiling(gert::TilingContext* context, const TilingParams& params)
{
    auto* rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr) {
        OP_LOGE(context->GetNodeName(), "invalid tiling context: expected raw tiling data, actual nullptr");
        return ge::GRAPH_FAILED;
    }

    PanguGemmSyrkTilingData tilingData{params.batches,
                                       params.rows,
                                       params.reductionSize,
                                       params.cores,
                                       static_cast<int32_t>(params.transposeA),
                                       static_cast<int32_t>(params.mirror),
                                       params.tileSize,
                                       params.stride,
                                       params.baseK,
                                       params.panelK,
                                       static_cast<int32_t>(params.dtype == ge::DT_FLOAT),
                                       static_cast<uint16_t>(params.assumeSymmetricA),
                                       static_cast<uint16_t>(params.roundRobin),
                                       static_cast<int32_t>(params.sameView),
                                       static_cast<int32_t>(params.inplace),
                                       params.alpha,
                                       params.beta};
    if (rawTilingData->GetCapacity() < sizeof(tilingData)) {
        OP_LOGE(context->GetNodeName(), "tiling buffer too small: expected >= %zu, actual=%zu", sizeof(tilingData),
                rawTilingData->GetCapacity());
        return ge::GRAPH_FAILED;
    }
    const auto copyResult = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData,
                                     sizeof(tilingData));
    if (copyResult != EOK) {
        OP_LOGE(context->GetNodeName(), "failed to save tiling data: memcpy_s returned %d", copyResult);
        return ge::GRAPH_FAILED;
    }
    rawTilingData->SetDataSize(sizeof(tilingData));
    context->SetBlockDim(params.cores);
    const uint64_t halfKey = params.mirror ? MIRROR_HALF_KEY : RESIDUAL_HALF_KEY;
    const uint64_t mixKey = params.halfResidual ? halfKey : TILING_KEY;
    const bool runtimeTile = params.tileSize >= TILE_BF16_176 && params.tileSize <= TILE_BF16_240;
    const uint64_t gramKey = runtimeTile ? GRAM_RUNTIME_KEY : GRAM_AIC_ONLY_KEY;
    const uint64_t key = params.aicOnly ? gramKey : mixKey;
    context->SetTilingKey(key);
    auto* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        OP_LOGE(context->GetNodeName(), "workspace query failed: expected one workspace slot, actual nullptr");
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = 0;
    const char* halfPath = params.mirror ? "mirror_half" : "residual_half";
    const char* mixPath = params.halfResidual ? halfPath : "triangle_fast";
    OP_LOGI(context->GetNodeName(),
            "tiling selected: dtype=%s shape=(%d,%d,%d) attrs=(trans=%d assume=%d same=%d inplace=%d alpha=%g beta=%g) "
            "data=(cores=%d tile=%d baseK=%d kL1=%d mirror=%d hf32=%d stride=%d) expected=(key=%lu mix=1:%d ub=%lu "
            "path=%s)",
            DtypeName(params.dtype), params.batches, params.rows, params.reductionSize,
            static_cast<int32_t>(params.transposeA), static_cast<int32_t>(params.assumeSymmetricA),
            static_cast<int32_t>(params.sameView), static_cast<int32_t>(params.inplace), params.alpha, params.beta,
            params.cores, params.tileSize, params.baseK, params.panelK, static_cast<int32_t>(params.mirror),
            static_cast<int32_t>(params.dtype == ge::DT_FLOAT), params.stride, static_cast<unsigned long>(key),
            params.aicOnly ? 0 : MIX_AIC_AIV_RATIO, params.memory.ub,
            params.aicOnly ? "aic_only" : (params.degenerate ? "aiv_degenerate" : mixPath));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Parse(gert::TilingParseContext* context)
{
    return context == nullptr ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    TilingParams params;
    if (!ValidateInputs(context, params) || !SelectSchedule(context, params)) {
        return ge::GRAPH_FAILED;
    }
    return WriteTiling(context, params);
}

} // namespace

IMPL_OP_OPTILING(PanguGemmSyrk).Tiling(Tiling).TilingParse<CompileInfo>(Parse);

} // namespace optiling
