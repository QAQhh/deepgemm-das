// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// BF16 host selectors for both output modes; included only by launch.cu.

#pragma once
#include "config.hpp"
#include "../kernels/dense/small_kv.hpp"
#include "../kernels/dense/split_head.hpp"
#include "../kernels/dense/tiled.hpp"
#include "../kernels/compact/small_kv.hpp"
#include "../kernels/compact/split_head.hpp"
#include "../kernels/compact/tiled.hpp"

namespace deepgemm::mqa::bf16 {
namespace dense {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
// Host-side BM16 entry into the common tiled kernel in kernels/dense/tiled.hpp.
template <int BN, int GroupHeads, bool EvenM, bool EvenN, bool CleanLogits>
inline auto select_m16_kernel() {
    return tiled<16, BN, GroupHeads, EvenM, EvenN, CleanLogits>;
}

// Host-side BM32 entry into the common tiled kernel in kernels/dense/tiled.hpp.
template <int BN, int GroupHeads, bool EvenM, bool EvenN, bool CleanLogits>
inline auto select_m32_kernel() {
    return tiled<32, BN, GroupHeads, EvenM, EvenN, CleanLogits>;
}

// Host-side BM64 entry into the common tiled kernel in kernels/dense/tiled.hpp.
template <int BN, int GroupHeads, bool EvenM, bool EvenN, bool CleanLogits>
inline auto select_m64_kernel() {
    return tiled<64, BN, GroupHeads, EvenM, EvenN, CleanLogits>;
}
#endif

namespace {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
template <int H, int TN, int Waves, bool Pair, bool CleanLogits>
Kernel select_small(const MqaBf16Params &p) {
    constexpr int BM = Waves * (Pair ? 2 : 1);
    if (p.m % BM == 0) {
        if (p.n % TN == 0)
            return small_kv<H, TN, Waves, Pair, true, true, CleanLogits>;
        return small_kv<H, TN, Waves, Pair, true, false, CleanLogits>;
    }
    if (p.n % TN == 0)
        return small_kv<H, TN, Waves, Pair, false, true, CleanLogits>;
    return small_kv<H, TN, Waves, Pair, false, false, CleanLogits>;
}

template <int H, bool CleanLogits>
Kernel select_small_n(const MqaBf16Params &p, const KernelConfig &c) {
    if constexpr (H == 8) {
        if (c.paired_queries)
            return select_small<8, 16, 1, true, CleanLogits>(p);
    }
    if (c.block_n == 16)
        return select_small<H, 16, 1, false, CleanLogits>(p);
    if (c.block_n == 32)
        return select_small<H, 32, 1, false, CleanLogits>(p);
    return select_small<H, 64, 1, false, CleanLogits>(p);
}

template <bool CleanLogits>
Kernel select_small_kv_kernel(const MqaBf16Params &p, const KernelConfig &c) {
    switch (p.h) {
    case 1:
        return select_small_n<1, CleanLogits>(p, c);
    case 2:
        return select_small_n<2, CleanLogits>(p, c);
    case 4:
        return select_small_n<4, CleanLogits>(p, c);
    case 8:
        return select_small_n<8, CleanLogits>(p, c);
    case 16:
        return select_small_n<16, CleanLogits>(p, c);
    case 32:
        return select_small_n<32, CleanLogits>(p, c);
    case 64:
        return select_small_n<64, CleanLogits>(p, c);
    case 128:
        return select_small_n<128, CleanLogits>(p, c);
    }
    return nullptr;
}

// Choose a host-side BM entry without adding a device-call layer.
template <int BM, int BN, int GH, bool EvenM, bool EvenN, bool CleanLogits>
Kernel select_tiled_kernel() {
    static_assert(BM == 16 || BM == 32 || BM == 64);
    if constexpr (BM == 16)
        return select_m16_kernel<BN, GH, EvenM, EvenN, CleanLogits>();
    else if constexpr (BM == 32)
        return select_m32_kernel<BN, GH, EvenM, EvenN, CleanLogits>();
    else
        return select_m64_kernel<BN, GH, EvenM, EvenN, CleanLogits>();
}

template <int BM, int BN, int GH, bool CleanLogits>
Kernel select_tiled_tile(const MqaBf16Params &p) {
    if (p.m % BM == 0) {
        if (p.n % BN == 0)
            return select_tiled_kernel<BM, BN, GH, true, true, CleanLogits>();
        return select_tiled_kernel<BM, BN, GH, true, false, CleanLogits>();
    }
    if (p.n % BN == 0)
        return select_tiled_kernel<BM, BN, GH, false, true, CleanLogits>();
    return select_tiled_kernel<BM, BN, GH, false, false, CleanLogits>();
}

template <int BM, int GH, bool CleanLogits>
Kernel select_tiled_n(const MqaBf16Params &p, int bn) {
    switch (bn) {
    case 64:
        return select_tiled_tile<BM, 64, GH, CleanLogits>(p);
    case 128:
        return select_tiled_tile<BM, 128, GH, CleanLogits>(p);
    case 256:
        if constexpr (BM == 64 && GH == 2)
            return nullptr;
        else
            return select_tiled_tile<BM, 256, GH, CleanLogits>(p);
    default:
        return nullptr;
    }
}

template <int BM, bool CleanLogits>
Kernel select_tiled_group(const MqaBf16Params &p, const KernelConfig &c) {
    switch (c.group_heads) {
    case 1:
        return select_tiled_n<BM, 1, CleanLogits>(p, c.block_n);
    case 2:
        return select_tiled_n<BM, 2, CleanLogits>(p, c.block_n);
    case 4:
        if constexpr (BM <= 32)
            return select_tiled_n<BM, 4, CleanLogits>(p, c.block_n);
    }
    return nullptr;
}

template <bool CleanLogits>
Kernel select_split_head_tile(const MqaBf16Params &p) {
    if (p.m % 16 == 0) {
        if (p.n % 64 == 0)
            return split_head<16, 64, 4, true, true, CleanLogits>;
        return split_head<16, 64, 4, true, false, CleanLogits>;
    }
    if (p.n % 64 == 0)
        return split_head<16, 64, 4, false, true, CleanLogits>;
    return split_head<16, 64, 4, false, false, CleanLogits>;
}

template <bool CleanLogits>
Kernel select_kernel(const MqaBf16Params &p, const KernelConfig &c) {
    if (c.kind == KernelKind::SmallKV)
        return select_small_kv_kernel<CleanLogits>(p, c);
    if (c.kind == KernelKind::SplitHead)
        return select_split_head_tile<CleanLogits>(p);
    switch (c.block_m) {
    case 16:
        return select_tiled_group<16, CleanLogits>(p, c);
    case 32:
        return select_tiled_group<32, CleanLogits>(p, c);
    case 64:
        return select_tiled_group<64, CleanLogits>(p, c);
    }
    return nullptr;
}
// The Tensor entry requires ks/ke, so every specialization uses row windows.
Kernel select_kernel(const MqaBf16Params &p, const KernelConfig &config) {
    return p.clean_logits ? select_kernel<true>(p, config) : select_kernel<false>(p, config);
}
#endif
} // namespace
} // namespace dense

namespace compact {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
// Host-side BM16 entry into the common tiled kernel in kernels/compact/tiled.hpp.
template <int BN, int GroupHeads, bool EvenM, bool EvenN, bool CleanLogits, bool Compact = false>
inline auto select_m16_kernel() {
    return tiled<16, BN, GroupHeads, EvenM, EvenN, CleanLogits, Compact>;
}

// Host-side BM32 entry into the common tiled kernel in kernels/compact/tiled.hpp.
template <int BN, int GroupHeads, bool EvenM, bool EvenN, bool CleanLogits, bool Compact = false>
inline auto select_m32_kernel() {
    return tiled<32, BN, GroupHeads, EvenM, EvenN, CleanLogits, Compact>;
}

// Host-side BM64 entry into the common tiled kernel in kernels/compact/tiled.hpp.
template <int BN, int GroupHeads, bool EvenM, bool EvenN, bool CleanLogits, bool Compact = false>
inline auto select_m64_kernel() {
    return tiled<64, BN, GroupHeads, EvenM, EvenN, CleanLogits, Compact>;
}
#endif

namespace {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
template <int H, int TN, int Waves, bool Pair, bool CleanLogits>
Kernel select_small(const MqaBf16Params &p) {
    constexpr int BM = Waves * (Pair ? 2 : 1);
    if (p.m % BM == 0) {
        if (p.n % TN == 0)
            return small_kv<H, TN, Waves, Pair, true, true, CleanLogits, true>;
        return small_kv<H, TN, Waves, Pair, true, false, CleanLogits, true>;
    }
    if (p.n % TN == 0)
        return small_kv<H, TN, Waves, Pair, false, true, CleanLogits, true>;
    return small_kv<H, TN, Waves, Pair, false, false, CleanLogits, true>;
}

template <int H, bool CleanLogits>
Kernel select_small_n(const MqaBf16Params &p, const KernelConfig &c) {
    if constexpr (H == 8) {
        if (c.paired_queries)
            return select_small<8, 16, 1, true, CleanLogits>(p);
    }
    if (c.block_n == 16)
        return select_small<H, 16, 1, false, CleanLogits>(p);
    if (c.block_n == 32)
        return select_small<H, 32, 1, false, CleanLogits>(p);
    return select_small<H, 64, 1, false, CleanLogits>(p);
}

template <bool CleanLogits>
Kernel select_small_kv_kernel(const MqaBf16Params &p, const KernelConfig &c) {
    switch (p.h) {
    case 1:
        return select_small_n<1, CleanLogits>(p, c);
    case 2:
        return select_small_n<2, CleanLogits>(p, c);
    case 4:
        return select_small_n<4, CleanLogits>(p, c);
    case 8:
        return select_small_n<8, CleanLogits>(p, c);
    case 16:
        return select_small_n<16, CleanLogits>(p, c);
    case 32:
        return select_small_n<32, CleanLogits>(p, c);
    case 64:
        return select_small_n<64, CleanLogits>(p, c);
    case 128:
        return select_small_n<128, CleanLogits>(p, c);
    }
    return nullptr;
}

// Choose a host-side BM entry without adding a device-call layer.
template <int BM, int BN, int GH, bool EvenM, bool EvenN, bool CleanLogits>
Kernel select_tiled_kernel() {
    static_assert(BM == 16 || BM == 32 || BM == 64);
    if constexpr (BM == 16)
        return select_m16_kernel<BN, GH, EvenM, EvenN, CleanLogits, true>();
    else if constexpr (BM == 32)
        return select_m32_kernel<BN, GH, EvenM, EvenN, CleanLogits, true>();
    else
        return select_m64_kernel<BN, GH, EvenM, EvenN, CleanLogits, true>();
}

template <int BM, int BN, int GH, bool CleanLogits>
Kernel select_tiled_tile(const MqaBf16Params &p) {
    if (p.m % BM == 0) {
        if (p.n % BN == 0)
            return select_tiled_kernel<BM, BN, GH, true, true, CleanLogits>();
        return select_tiled_kernel<BM, BN, GH, true, false, CleanLogits>();
    }
    if (p.n % BN == 0)
        return select_tiled_kernel<BM, BN, GH, false, true, CleanLogits>();
    return select_tiled_kernel<BM, BN, GH, false, false, CleanLogits>();
}

template <int BM, int GH, bool CleanLogits>
Kernel select_tiled_n(const MqaBf16Params &p, int bn) {
    switch (bn) {
    case 64:
        return select_tiled_tile<BM, 64, GH, CleanLogits>(p);
    case 128:
        return select_tiled_tile<BM, 128, GH, CleanLogits>(p);
    case 256:
        if constexpr (BM == 64 && GH == 2)
            return nullptr;
        else
            return select_tiled_tile<BM, 256, GH, CleanLogits>(p);
    default:
        return nullptr;
    }
}

template <int BM, bool CleanLogits>
Kernel select_tiled_group(const MqaBf16Params &p, const KernelConfig &c) {
    switch (c.group_heads) {
    case 1:
        return select_tiled_n<BM, 1, CleanLogits>(p, c.block_n);
    case 2:
        return select_tiled_n<BM, 2, CleanLogits>(p, c.block_n);
    case 4:
        if constexpr (BM <= 32)
            return select_tiled_n<BM, 4, CleanLogits>(p, c.block_n);
    }
    return nullptr;
}

template <bool CleanLogits>
Kernel select_split_head_tile(const MqaBf16Params &p) {
    if (p.m % 16 == 0) {
        if (p.n % 64 == 0)
            return split_head<16, 64, 4, true, true, CleanLogits, true>;
        return split_head<16, 64, 4, true, false, CleanLogits, true>;
    }
    if (p.n % 64 == 0)
        return split_head<16, 64, 4, false, true, CleanLogits, true>;
    return split_head<16, 64, 4, false, false, CleanLogits, true>;
}

template <bool CleanLogits>
Kernel select_kernel(const MqaBf16Params &p, const KernelConfig &c) {
    if (c.kind == KernelKind::SmallKV)
        return select_small_kv_kernel<CleanLogits>(p, c);
    if (c.kind == KernelKind::SplitHead)
        return select_split_head_tile<CleanLogits>(p);
    switch (c.block_m) {
    case 16:
        return select_tiled_group<16, CleanLogits>(p, c);
    case 32:
        return select_tiled_group<32, CleanLogits>(p, c);
    case 64:
        return select_tiled_group<64, CleanLogits>(p, c);
    }
    return nullptr;
}
// Compact output defines only the valid prefix and never cleans skipped values.
Kernel select_kernel(const MqaBf16Params &p, const KernelConfig &config) {
    return select_kernel<false>(p, config);
}
#endif
} // namespace
} // namespace compact
} // namespace deepgemm::mqa::bf16
