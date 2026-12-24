/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <type_traits>
#include <kernel_operator.h>

__aicore__ inline int CubeTile(int m, int n) { return m % 256 == 0 && n % 256 == 0 ? 256 : 128; }

namespace GramCube {
using namespace AscendC;

constexpr int PANEL = 128;
constexpr int LONG_PANEL = 256;
constexpr int STEP = 64;
constexpr int FRACTAL = 16;
constexpr int SLOTS = 2;
constexpr uint16_t PEER = 4;
constexpr uint16_t READY = 8;
constexpr uint16_t DONE = 10;
constexpr uint16_t SECOND = 16;
constexpr FixpipeConfig WIDE_CONFIG{CO2Layout::ROW_MAJOR, true};

// Assign a wave to a short band of output rows to share both input panels.
// This is the same permutation on the producing AIC and its two AIVs.
__aicore__ inline int WideIndex(int localTask, int core, int cores, int rows, int cols)
{
    const int id = localTask * cores + core;
    const int band = 8;
    const int start = id / (band * cols) * band;
    const int height = rows - start < band ? rows - start : band;
    const int index = id - start * cols;
    return (start + index % height) * cols + index / height;
}

// The full waves keep the original permutation. Each tail worker gets one
// quadrant of its parent's output and reduces the same complete K range.
struct WidePlan {
    int tile;
    int tasks;
    int child = -1;

    __aicore__ inline WidePlan(int m, int n, int core, int cores)
    {
        tile = CubeTile(m, n);
        const int rows = m / tile;
        const int cols = n / tile;
        tasks = rows * cols;
        const int extra = tasks % cores;
        constexpr int children = 4;
        if (tile != 256 || extra == 0 || children * extra > cores)
            return;
        tasks -= extra;
        const int lane = core;
        if (lane >= children * extra)
            return;
        const int parent = WideIndex(0, tasks + lane / children, cores, rows, cols);
        const int row = 2 * (parent / cols) + lane % children / 2;
        const int col = 2 * (parent % cols) + lane % 2;
        child = row * (2 * cols) + col;
    }
};

// Each band contains a triangular head and the rectangular columns to its right.
// Reserved diagonals are issued separately by SplitDiagonal.
template <int band>
__aicore__ inline int SymIndex(int index, int cols, int reserved)
{
    int start = 0;
    while (start < cols) {
        const int height = band == 1 ? 1 : (cols - start < band ? cols - start : band);
        const int skip = reserved > start ? reserved - start : 0;
        const int head = height * (height + 1) / 2 - (skip < height ? skip : height);
        const int span = head + height * (cols - start - height);
        if (index >= span) {
            index -= span;
            start += height;
            continue;
        }
        if (index >= head) {
            index -= head;
            return (start + index % height) * cols + start + height + index / height;
        }
        int row = start;
        while (index >= start + height - row - (row < reserved)) {
            index -= start + height - row - (row < reserved);
            ++row;
        }
        return row * cols + row + (row < reserved) + index;
    }
    return 0;
}

struct Work {
    int begin, end;
    __aicore__ inline Work(int tasks, int core, int cores)
    {
        const int base = tasks / cores;
        const int extra = tasks % cores;
        begin = base * core + (core < extra ? core : extra);
        end = begin + base + (core < extra ? 1 : 0);
    }
};

__aicore__ inline void WaitWide()
{
    CrossCoreWaitFlag<PEER, PIPE_S>(DONE);
    CrossCoreWaitFlag<PEER, PIPE_S>(DONE + SECOND);
}

__aicore__ inline void PublishWide(LocalTensor<float> c, int tile)
{
    LocalTensor<float> target(TPosition::VECIN, 0, tile * tile / 2);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> params(tile, tile, tile, tile);
    params.dualDstCtl = 1;
    params.params.ndNum = 1;
    Fixpipe<float, float, WIDE_CONFIG>(target, c, params);
    CrossCoreSetFlag<PEER, PIPE_FIX>(READY);
    CrossCoreSetFlag<PEER, PIPE_FIX>(READY + SECOND);
}

// Each panel holds either A or B transpose as NZ [tile, depth].
template <int depth, class T>
__aicore__ inline void ReadPanel(LocalTensor<T> dst, GlobalTensor<T>& src, int row, int startK, int stride, int tile,
                                 bool transposed)
{
    if (transposed) {
        Dn2NzParams p(1, tile, depth, 0, stride, tile, 1, 0);
        DataCopy(dst, src[static_cast<uint64_t>(startK) * stride + row], p);
    } else {
        Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = tile;
        p.dValue = depth;
        p.srcDValue = stride;
        p.dstNzC0Stride = tile;
        p.dstNzNStride = 1;
        DataCopy(dst, src[static_cast<uint64_t>(row) * stride + startK], p);
    }
}

enum class DiagonalPart { All, Corners, Cross };

// The cross product supplies both TR and its transpose BL.
template <int depth, DiagonalPart part = DiagonalPart::All, class T, class Out, class Mode>
__aicore__ inline void SplitDiagonal(GlobalTensor<T>& input, GlobalTensor<Out>& output, LocalTensor<T> l1,
                                     LocalTensor<T> l0a, LocalTensor<T> l0b, LocalTensor<float> acc, int row, int n,
                                     int k, bool transposed, Mode mode)
{
    constexpr int side = 256;
    constexpr int halfSide = side / 2;
    constexpr int area = halfSide * halfSide;
    constexpr int operand = halfSide * STEP;
    LoadData2DParamsV2 load(0, 0, halfSide / FRACTAL, STEP / FRACTAL, side / FRACTAL, halfSide / FRACTAL, false, 0);
    MmadParams mm{};
    mm.m = halfSide;
    mm.n = halfSide;
    mm.k = STEP;
    for (int nextK = 0; nextK <= k; nextK += depth) {
        const int next = nextK / depth % SLOTS;
        if (nextK < k) {
            WaitFlag<HardEvent::MTE1_MTE2>(next);
            ReadPanel<depth>(l1[next * side * depth], input, row, nextK, transposed ? n : k, side, transposed);
            SetFlag<HardEvent::MTE2_MTE1>(next);
        }
        if (nextK == 0)
            continue;
        const int slot = next ^ 1;
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        for (int sub = 0; sub < depth / STEP; ++sub) {
            const int bank = sub % SLOTS;
            const int src = slot * side * depth + sub * side * STEP;
            const int dst = bank * side * STEP;
            WaitFlag<HardEvent::M_MTE1>(bank);
            LoadData(l0a[dst], l1[src], load);
            if constexpr (part != DiagonalPart::Cross) {
                LoadData(l0a[dst + operand], l1[src + halfSide * FRACTAL], load);
                LoadData(l0b[dst], l1[src], load);
            }
            LoadData(l0b[dst + operand], l1[src + halfSide * FRACTAL], load);
            SetFlag<HardEvent::MTE1_M>(bank);
            WaitFlag<HardEvent::MTE1_M>(bank);
            mm.cmatrixInitVal = nextK == depth && sub == 0;
            if (nextK == depth && sub == 0)
                WaitFlag<HardEvent::FIX_M>(0);
            if constexpr (part != DiagonalPart::Cross)
                Mmad(acc, l0a[dst], l0b[dst], mm);
            if constexpr (part != DiagonalPart::Corners)
                Mmad(acc[area], l0a[dst], l0b[dst + operand], mm);
            if constexpr (part != DiagonalPart::Cross) {
                Mmad(acc[2 * area], l0a[dst + operand], l0b[dst + operand], mm);
            }
            SetFlag<HardEvent::M_MTE1>(bank);
        }
        SetFlag<HardEvent::MTE1_MTE2>(slot);
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> direct(halfSide, halfSide, halfSide, n);
    FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> mirror(halfSide, halfSide, halfSide, n);
    direct.quantPre = mode;
    direct.params.ndNum = 1;
    mirror.quantPre = mode;
    mirror.params.dnNum = 1;
    mirror.params.srcNzC0Stride = 1;
    const uint64_t offset = static_cast<uint64_t>(row) * (n + 1);
    const uint64_t bottom = offset + static_cast<uint64_t>(halfSide) * n;
    if constexpr (part != DiagonalPart::Cross) {
        Fixpipe<Out, float, CFG_ROW_MAJOR>(output[offset], acc, direct);
    }
    if constexpr (part != DiagonalPart::Corners) {
        Fixpipe<Out, float, CFG_ROW_MAJOR>(output[offset + halfSide], acc[area], direct);
        Fixpipe<Out, float, CFG_COLUMN_MAJOR>(output[bottom], acc[area], mirror);
    }
    if constexpr (part != DiagonalPart::Cross) {
        Fixpipe<Out, float, CFG_ROW_MAJOR>(output[bottom + halfSide], acc[2 * area], direct);
    }
    SetFlag<HardEvent::FIX_M>(0);
}

template <int depth, class T, class Out, bool wide>
__aicore__ inline void RunPanels(GM_ADDR a, GM_ADDR b, GM_ADDR out, int m, int n, int k, bool ta, bool tb, int core,
                                 int cores, bool triangle, GM_ADDR transposeOut, int wideTasks = 0, int child = -1,
                                 int mixedTile = 0)
{
    const int tile = mixedTile ? mixedTile : (wide && child >= 0 ? 128 : CubeTile(m, n));
    const int cols = n / tile;
    const int tasks = (wide || mixedTile) ? wideTasks : (triangle ? cols * (cols + 1) / 2 : m / tile * cols);
    const bool alias = a == b && m == n && ta != tb;
    // Reserve one diagonal for each core with an extra task. The remainder divides evenly.
    const int extra = tasks % cores;
    const int reserved = !wide && mixedTile == 0 && triangle && alias && transposeOut == nullptr && tile == 256 &&
                                 extra <= cols ?
                             extra :
                             0;
    Work work(tasks - reserved, core, cores);
    GlobalTensor<T> left, right;
    GlobalTensor<Out> result;
    GlobalTensor<Out> transposed;
    if (transposeOut != nullptr) {
        transposed.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(transposeOut), static_cast<uint64_t>(m) * n);
    }
    left.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a), static_cast<uint64_t>(m) * k);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b), static_cast<uint64_t>(n) * k);
    if constexpr (!wide)
        result.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(out), static_cast<uint64_t>(m) * n);

    const int panelElems = tile * depth;
    const int stepElems = tile * STEP;
    LocalTensor<T> a1(TPosition::A1, 0, SLOTS * panelElems);
    LocalTensor<T> b1(TPosition::B1, SLOTS * panelElems * sizeof(T), SLOTS * panelElems);
    LocalTensor<T> a2(TPosition::A2, 0, SLOTS * stepElems);
    LocalTensor<T> b2(TPosition::B2, 0, SLOTS * stepElems);
    LocalTensor<float> c(TPosition::CO1, 0, tile * tile);
    LoadData2DParamsV2 load(0, 0, 1, stepElems / (FRACTAL * FRACTAL), 1, 1, false, 0);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> store(tile, tile, tile, n);
    store.quantPre = std::is_same_v<Out, bfloat16_t> ?
                         QuantMode_t::F322BF16 :
                         (std::is_same_v<Out, half> ? QuantMode_t::F322F16 : QuantMode_t::NoQuant);
    store.deqScalar = 0;
    store.reluScalar = 0;
    store.vectorRelu = 0;
    store.params.ndNum = 1;
    store.params.srcNdStride = 0;
    store.params.dstNdStride = 0;
    MmadParams mm{};
    mm.m = tile;
    mm.n = tile;
    mm.k = STEP;

    for (int i = 0; i < SLOTS; ++i) {
        SetFlag<HardEvent::MTE1_MTE2>(i);
        SetFlag<HardEvent::M_MTE1>(i);
    }
    SetFlag<HardEvent::FIX_M>(0);
    for (int task = work.begin; task < work.end; ++task) {
        int index = task;
        if (mixedTile == 256) {
            index = SymIndex<8>((task - work.begin) * cores + core, cols, cols);
        } else if (mixedTile == 128) {
            const int edge = cols - 1;
            const int diagonalTasks = 3 * (edge / 2);
            if (task < diagonalTasks) {
                const int base = 2 * (task / 3);
                const int sub = task % 3;
                index = (base + (sub == 2)) * cols + base + (sub != 0);
            } else {
                index = (task - diagonalTasks) * cols + edge;
            }
        } else if (wide && child >= 0) {
            index = child;
        } else if (triangle) {
            const int id = (task - work.begin) * cores + core;
            index = SymIndex<8>(id, cols, reserved);
        } else if (wide || (std::is_same_v<T, half> && m > n && tb && !ta)) {
            index = WideIndex(task - work.begin, core, cores, m / tile, cols);
        }
        const int row = index / cols;
        const int col = index % cols;
        const bool reuse = alias && row == col;
        if constexpr (!wide && std::is_same_v<T, bfloat16_t> && std::is_same_v<Out, bfloat16_t>) {
            if (reuse && triangle && tile == 256 && transposeOut == nullptr) {
                SplitDiagonal<depth>(left, result, a1, a2, b2, c, row * tile, n, k, ta, store.quantPre);
                continue;
            }
        }
        // Prologue fills slot zero. The final iteration only drains the last panel.
        for (int nextK = 0; nextK <= k; nextK += depth) {
            const int next = (nextK / depth) % SLOTS;
            if (nextK < k) {
                const int dst = next * panelElems;
                WaitFlag<HardEvent::MTE1_MTE2>(next);
                ReadPanel<depth>(a1[dst], left, row * tile, nextK, ta ? m : k, tile, ta);
                if (!reuse) {
                    ReadPanel<depth>(b1[dst], right, col * tile, nextK, tb ? k : n, tile, !tb);
                }
                SetFlag<HardEvent::MTE2_MTE1>(next);
            }
            if (nextK == 0)
                continue;
            const int slot = next ^ 1;
            WaitFlag<HardEvent::MTE2_MTE1>(slot);
#pragma unroll
            for (int sub = 0; sub < depth / STEP; ++sub) {
                const int l0 = sub % SLOTS;
                const int off = l0 * stepElems;
                const int src = slot * panelElems + sub * stepElems;
                WaitFlag<HardEvent::M_MTE1>(l0);
                LoadData(a2[off], a1[src], load);
                LoadData(b2[off], reuse ? a1[src] : b1[src], load);
                SetFlag<HardEvent::MTE1_M>(l0);
                WaitFlag<HardEvent::MTE1_M>(l0);
                mm.cmatrixInitVal = nextK == depth && sub == 0;
                if (nextK == depth && sub == 0) {
                    WaitFlag<HardEvent::FIX_M>(0);
                }
                Mmad(c, a2[off], b2[off], mm);
                SetFlag<HardEvent::M_MTE1>(l0);
            }
            SetFlag<HardEvent::MTE1_MTE2>(slot);
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        if constexpr (wide) {
            if (task != work.begin)
                WaitWide();
            PublishWide(c, tile);
        } else {
            Fixpipe<Out, float, CFG_ROW_MAJOR>(result[static_cast<uint64_t>(row) * tile * n + col * tile], c, store);
            if ((triangle && row != col) || transposeOut != nullptr) {
                FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> mirror(tile, tile, tile, n);
                mirror.quantPre = store.quantPre;
                mirror.params.dnNum = 1;
                mirror.params.srcNzC0Stride = 1;
                const uint64_t lower = static_cast<uint64_t>(col) * tile * n + row * tile;
                if (transposeOut != nullptr) {
                    Fixpipe<Out, float, CFG_COLUMN_MAJOR>(transposed[lower], c, mirror);
                } else {
                    Fixpipe<Out, float, CFG_COLUMN_MAJOR>(result[lower], c, mirror);
                }
            }
        }
        SetFlag<HardEvent::FIX_M>(0);
    }
    if constexpr (!wide) {
        if (reserved > 0 && 2 * reserved <= cores) {
            if (core < reserved) {
                SplitDiagonal<depth, DiagonalPart::Corners>(left, result, a1, a2, b2, c, core * tile, n, k, ta,
                                                            store.quantPre);
            } else if (core < 2 * reserved) {
                SplitDiagonal<depth, DiagonalPart::Cross>(left, result, a1, a2, b2, c, (core - reserved) * tile, n, k,
                                                          ta, store.quantPre);
            }
        } else if (core < reserved) {
            SplitDiagonal<depth>(left, result, a1, a2, b2, c, core * tile, n, k, ta, store.quantPre);
        }
    }
    WaitFlag<HardEvent::FIX_M>(0);
    if constexpr (wide) {
        if (work.begin != work.end)
            WaitWide();
    }
    for (int i = 0; i < SLOTS; ++i) {
        WaitFlag<HardEvent::MTE1_MTE2>(i);
        WaitFlag<HardEvent::M_MTE1>(i);
    }
    PipeBarrier<PIPE_ALL>();
}

template <int depth, class T, class Out, bool wide>
__aicore__ inline void DispatchPanels(GM_ADDR a, GM_ADDR b, GM_ADDR out, int m, int n, int k, bool ta, bool tb,
                                      int core, int cores, bool triangle, GM_ADDR transposeOut)
{
    if constexpr (wide) {
        const WidePlan plan(m, n, core, cores);
        if (plan.tasks > 0) {
            RunPanels<depth, T, Out, true>(a, b, out, m, n, k, ta, tb, core, cores, false, nullptr, plan.tasks);
        }
        // RunPanels drains both DONE flags and all local events before the retile.
        if (plan.child >= 0) {
            RunPanels<depth, T, Out, true>(a, b, out, m, n, k, ta, tb, 0, 1, false, nullptr, 1, plan.child);
        }
    } else {
        if constexpr (std::is_same_v<T, bfloat16_t> && std::is_same_v<Out, bfloat16_t>) {
            if (triangle && m == n && a == b && ta != tb && transposeOut == nullptr && m % 256 == 128) {
                const int pairs = m / 256;
                const int large = pairs * (pairs - 1) / 2;
                const int fine = 3 * pairs + m / 128;
                const int heavy = large % cores;
                const int light = cores - heavy;
                const int peak = (4 * large + fine + cores - 1) / cores;
                if (heavy && fine <= 4 * light && 4 * (large / cores + 1) == peak) {
                    RunPanels<depth, T, Out, false>(a, b, out, m, n, k, ta, tb, core, cores, true, nullptr, large, -1,
                                                    256);
                    if (core >= heavy) {
                        RunPanels<depth, T, Out, false>(a, b, out, m, n, k, ta, tb, core - heavy, light, true, nullptr,
                                                        fine, -1, 128);
                    }
                    return;
                }
            }
        }
        RunPanels<depth, T, Out, false>(a, b, out, m, n, k, ta, tb, core, cores, triangle, transposeOut);
    }
}

template <class T, class Out = float, bool wide = false>
__aicore__ inline void Run(GM_ADDR a, GM_ADDR b, GM_ADDR out, int m, int n, int k, bool ta, bool tb, int core,
                           int cores, bool triangle, GM_ADDR transposeOut = nullptr)
{
    if (k % LONG_PANEL == 0) {
        DispatchPanels<LONG_PANEL, T, Out, wide>(a, b, out, m, n, k, ta, tb, core, cores, triangle, transposeOut);
    } else {
        DispatchPanels<PANEL, T, Out, wide>(a, b, out, m, n, k, ta, tb, core, cores, triangle, transposeOut);
    }
}
} // namespace GramCube

// BF16 output is complete even in triangle mode. Only self-products may use it.
__aicore__ inline void MultiplyBF16(GM_ADDR a, GM_ADDR b, GM_ADDR out, int m, int n, int k, bool ta, bool tb, int core,
                                    int cores, bool triangle)
{
    if ASCEND_IS_AIC {
        const bool selfProduct = a == b && m == n && ta != tb;
        GramCube::Run<bfloat16_t, bfloat16_t>(a, b, out, m, n, k, ta, tb, core, cores, triangle && selfProduct);
    }
}
