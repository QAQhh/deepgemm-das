#pragma once

#include "paged_mqa_logits_fp8_impl.hpp"

namespace deepgemm {

// gfx938 FP8 prefill for 4/8-token pages: 32 queries x 128 KV positions
// using native E4M3FN MMAC. Each wave
// retains 32 KV rows in registers and reuses them across all query heads.
// Two Q buffers prevent overwriting data still consumed by another wave.
template <int NumHeads, int BlockKV>
__device__ __forceinline__ void paged_mqa_logits_prefill_fp8_vector_device(
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ packed_cache,
    const float* __restrict__ weights, const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_table, float* __restrict__ logits,
    int tokens, int max_context_len, int num_physical_pages) {
    constexpr int Rows = 32, Cols = 128, Dim = 128, Threads = 256;
    constexpr int Pages = Cols / BlockKV;
    static_assert(BlockKV == 4 || BlockKV == 8 || BlockKV == 16 || BlockKV == 32 || BlockKV == 64);
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const int row_start = blockIdx.y * Rows, col_start = blockIdx.x * Cols;
    __shared__ int lengths[Rows], page_ids[Pages], tile_max_len;
    __shared__ float scales[Cols];
    __shared__ __align__(16) union {
        struct {
            uint8_t q[2][Rows][136];
            // Keep two groups of eight heads, with adjacent row weights per head.
            float weights[2][8][Rows];
        } input;
        // Reuse the transpose buffer for two 64-column output halves.
        float output[Rows][68];
    } shared;

    int length = 0;
    if (wave == 0 && lane < Rows && row_start + lane < tokens) {
        length = context_lens[row_start + lane];
    }
    // Drain predicated context loads before publishing lengths and reducing them.
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    if (wave == 0) {
        if (lane < Rows) lengths[lane] = length;
        #pragma unroll
        for (int delta = 32; delta > 0; delta /= 2) {
            length = ::max(length, __shfl_down(length, delta));
        }
        if (lane == 0) tile_max_len = length;
    }
    __syncthreads();

    // This branch is CTA-uniform and derived from all 32 endpoints, so it
    // remains valid for graph replay with nonmonotonic or changed lengths.
    if (col_start >= tile_max_len) {
        for (int index = tid; index < Rows * Cols; index += Threads) {
            const int row = row_start + index / Cols, col = col_start + index % Cols;
            if (row < tokens && col < max_context_len) {
                logits[static_cast<int64_t>(row) * max_context_len + col] = -INFINITY;
            }
        }
        return;
    }

    int page_id = -1;
    if (wave == 0 && lane < Pages && col_start + lane * BlockKV < max_context_len &&
        col_start + lane * BlockKV < tile_max_len) {
        // One wave reads consecutive logical pages of row zero. Other waves
        // obtain these IDs exclusively through CTA shared memory.
        page_id = block_table[col_start / BlockKV + lane];
    }
    // Publish page IDs only after predicated page-table loads complete.
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    if (wave == 0 && lane < Pages) page_ids[lane] = page_id;
    __syncthreads();

    fp8x8 key[2][4];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int local_col = wave * 32 + n * 16 + lane % 16;
        const int physical = page_ids[local_col / BlockKV];
        const bool valid = col_start + local_col < max_context_len &&
                           col_start + local_col < tile_max_len &&
                           physical >= 0 && physical < num_physical_pages;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            key[n][k] = {};
            if (valid) {
                const int64_t offset = static_cast<int64_t>(physical) * BlockKV * (Dim + 4) +
                                       (local_col % BlockKV) * Dim + (lane / 16) * 8 + k * 32;
                key[n][k] = *reinterpret_cast<const fp8x8*>(packed_cache + offset);
            }
        }
    }
    // Retain completed K loads in registers for all query heads.
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");

    const auto load_weight_group = [&](int first_head, int buffer) {
        const int row = tid / 8, head = tid % 8;
        float value = 0.0f;
        if (row_start + row < tokens) {
            value = weights[static_cast<int64_t>(row_start + row) * NumHeads + first_head + head];
        }
        // Drain predicated weight loads before the LDS write.
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        shared.input.weights[buffer][head][row] = value;
    };
    load_weight_group(0, 0);
    if (wave == 0) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int col = lane + n * 64, physical = page_ids[col / BlockKV];
            float scale = 0.0f;
            if (col_start + col < max_context_len && col_start + col < tile_max_len &&
                physical >= 0 && physical < num_physical_pages) {
                const auto* page_scales = reinterpret_cast<const float*>(
                    packed_cache + static_cast<int64_t>(physical) * BlockKV * (Dim + 4) + BlockKV * Dim);
                scale = page_scales[col % BlockKV];
            }
            scales[col] = scale;
        }
    }
    // Complete scale loads before the CTA publishes weights and scales.
    asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
    __syncthreads();

    fp32x4 result[2][2] = {};
    const int load_row = tid / 8, load_col = (tid % 8) * 16;
    #pragma unroll 1
    for (int head = 0; head < NumHeads; ++head) {
        // Keep the 16-byte transfer in 32-bit lanes: AICC otherwise expands
        // the predicated byte vector into byte extraction/repacking per head.
        v4i query = {};
        if (row_start + load_row < tokens) {
            query = *reinterpret_cast<const v4i*>(
                q + (static_cast<int64_t>(row_start + load_row) * NumHeads + head) * Dim + load_col);
        }
        // Complete Q loads before writing the shared buffer.
        asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
        // The 136-byte LDS row stride guarantees only 8-byte alignment.
        __builtin_memcpy(&shared.input.q[head % 2][load_row][load_col], &query, sizeof(query));
        __syncthreads();

        if (head % 8 == 0 && head + 8 < NumHeads) {
            // The current Q barrier retires all readers of the group that
            // occupied this slot two groups ago. The next Q barrier will
            // publish this write, seven heads before its first consumer.
            load_weight_group(head + 8, 1 - (head / 8) % 2);
        }

        fp32x4 dot[2][2] = {};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const auto operand = *reinterpret_cast<const fp8x8*>(
                    &shared.input.q[head % 2][lane % 16 + m * 16][lane / 16 * 8 + k * 32]);
                builtin_fp8_mmac(operand, key[0][k], dot[m][0]);
                builtin_fp8_mmac(operand, key[1][k], dot[m][1]);
            }
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float weight = shared.input.weights[(head / 8) % 2][head % 8][lane % 16 + m * 16];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    result[m][n][j] += fmaxf(static_cast<float>(dot[m][n][j]), 0.0f) * weight;
                }
            }
        }
    }

    // All waves finish reading Q/weights before the union becomes output.
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (wave / 2 == half) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        shared.output[lane % 16 + m * 16][(wave % 2) * 32 + n * 16 + lane / 16 + j * 4] =
                            result[m][n][j];
                    }
                }
            }
        }
        __syncthreads();
        for (int index = tid * 4; index < Rows * 64; index += Threads * 4) {
            const int row = index / 64, local_col = index % 64;
            const int col = half * 64 + local_col;
            if (row_start + row < tokens && col_start + col < max_context_len) {
                fp32x4 value = *reinterpret_cast<const fp32x4*>(&shared.output[row][local_col]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    value[j] = col_start + col + j < lengths[row] ? value[j] * scales[col + j] : -INFINITY;
                }
                auto* output = logits + static_cast<int64_t>(row_start + row) * max_context_len + col_start + col;
                if (max_context_len % 4 == 0 && col_start + col + 3 < max_context_len) {
                    *reinterpret_cast<fp32x4*>(output) = value;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col_start + col + j < max_context_len) output[j] = value[j];
                    }
                }
            }
        }
        // Every wave finishes reading the first half before another wave
        // overwrites the shared transpose buffer with the second half.
        if (half == 0) __syncthreads();
    }
}

__device__ __forceinline__ void paged_mqa_prefill_fp8_wait_vm() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void paged_mqa_prefill_fp8_wait_lds() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ v4i paged_mqa_prefill_fp8_read_matrix(uint8_t* ptr) {
    v4i value = {};
    const int offset = __builtin_amdgcn_readfirstlane(static_cast<int>(reinterpret_cast<uintptr_t>(ptr)));
    // The address addition modifies SCC and M0; declare both to protect loop conditions.
    asm volatile("s_add_u32 m0, %1, 0x80000000\n\t"
                 "s_nop 0\n\t"
                 "ds_read_matrix_trans_format %0, m0 offset:0 element:0x1 "
                 "row:0x3 col:0x1 alt:0x0\n\t"
                 : "=v"(value)
                 : "s"(offset)
                 : "memory", "scc", "m0");
    return value;
}

// gfx938 FP8 prefill for 16/32/64-token pages uses MLS Q/K staging and
// transposed LDS reads with native E4M3FN MMAC.
template <int NumHeads, int BlockKV>
__device__ __forceinline__ void paged_mqa_logits_prefill_fp8_mls_device(
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ packed_cache,
    const float* __restrict__ weights, const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_table, float* __restrict__ logits,
    int tokens, int max_context_len, int num_physical_pages) {
    constexpr int Rows = 32, Cols = 128, Dim = 128, Threads = 256;
    constexpr int Pages = Cols / BlockKV;
    static_assert(BlockKV == 16 || BlockKV == 32 || BlockKV == 64);
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const int row_start = blockIdx.y * Rows, col_start = blockIdx.x * Cols;
    __shared__ int lengths[Rows], page_ids[Pages], tile_max_len;
    __shared__ float scales[Cols];
    // MLS tiles require 1024-byte LDS alignment. KV staging first uses the
    // Q buffers; a CTA barrier ends that lifetime before Q staging begins.
    __shared__ __align__(1024) union {
        struct {
            uint8_t q[2][Rows * Dim];
            float weights[2][8][Rows];
        } input;
        float output[Rows][68];
    } shared;
    int length = 0;
    if (wave == 0 && lane < Rows && row_start + lane < tokens) {
        length = context_lens[row_start + lane];
    }
    paged_mqa_prefill_fp8_wait_vm();
    if (wave == 0) {
        if (lane < Rows) lengths[lane] = length;
        #pragma unroll
        for (int delta = 32; delta > 0; delta /= 2) {
            length = ::max(length, __shfl_down(length, delta));
        }
        if (lane == 0) tile_max_len = length;
    }
    __syncthreads();
    if (col_start >= tile_max_len) {
        for (int index = tid; index < Rows * Cols; index += Threads) {
            const int row = row_start + index / Cols, col = col_start + index % Cols;
            if (row < tokens && col < max_context_len) {
                logits[static_cast<int64_t>(row) * max_context_len + col] = -INFINITY;
            }
        }
        return;
    }
    int physical = -1;
    if (wave == 0 && lane < Pages && col_start + lane * BlockKV < max_context_len &&
        col_start + lane * BlockKV < tile_max_len) {
        physical = block_table[col_start / BlockKV + lane];
    }
    paged_mqa_prefill_fp8_wait_vm();
    if (wave == 0 && lane < Pages) page_ids[lane] = physical;
    __syncthreads();

    f8x16_t key[2][2] = {};
    auto* key_tile = reinterpret_cast<uint8_t*>(&shared) + wave * 2048;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int first_col = wave * 32 + n * 16;
        const int page = __builtin_amdgcn_readfirstlane(page_ids[first_col / BlockKV]);
        const bool active = col_start + first_col < max_context_len &&
                            col_start + first_col < tile_max_len &&
                            page >= 0 && page < num_physical_pages;
        if (active) {
            const auto* address = packed_cache + static_cast<int64_t>(page) * BlockKV * (Dim + 4) +
                                  first_col % BlockKV * Dim;
            const auto descriptor = make_mls_128x16_b8_srsrc(address, Dim, 0);
            matrix_load_128x16_b8_t(key_tile, descriptor);
        }
        paged_mqa_prefill_fp8_wait_vm();
        if (active) {
            key[n][0].data = __builtin_bit_cast(fp8x16, paged_mqa_prefill_fp8_read_matrix(key_tile));
            key[n][1].data = __builtin_bit_cast(fp8x16, paged_mqa_prefill_fp8_read_matrix(key_tile + 1024));
        }
        // Complete both DS reads before this wave overwrites its KV tile.
        paged_mqa_prefill_fp8_wait_lds();
    }
    __syncthreads();

    const auto load_weight_group = [&](int first_head, int buffer) {
        const int row = tid / 8, head = tid % 8;
        float value = 0;
        if (row_start + row < tokens) {
            value = weights[static_cast<int64_t>(row_start + row) * NumHeads + first_head + head];
        }
        paged_mqa_prefill_fp8_wait_vm();
        shared.input.weights[buffer][head][row] = value;
    };
    load_weight_group(0, 0);
    if (wave == 0) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int col = lane + n * 64, page = page_ids[col / BlockKV];
            float scale = 0;
            if (col_start + col < max_context_len && col_start + col < tile_max_len &&
                page >= 0 && page < num_physical_pages) {
                scale = reinterpret_cast<const float*>(packed_cache +
                    static_cast<int64_t>(page) * BlockKV * (Dim + 4) + BlockKV * Dim)[col % BlockKV];
            }
            scales[col] = scale;
        }
    }
    paged_mqa_prefill_fp8_wait_vm();
    __syncthreads();

    const auto issue_query = [&](int head) {
        if (wave < 2) {
            const int rows = ::min(16, ::max(0, tokens - row_start - wave * 16));
            if (rows > 0) {
                const auto* address = q + (static_cast<int64_t>(row_start + wave * 16) * NumHeads + head) * Dim;
                const auto descriptor = make_mls_128x16_b8_srsrc(address, NumHeads * Dim, 16 - rows);
                matrix_load_128x16_b8_t(shared.input.q[head % 2] + wave * 2048, descriptor);
            }
        }
    };
    fp32x4 result[2][2] = {};
    #pragma unroll 1
    for (int head = 0; head < NumHeads; ++head) {
        issue_query(head);
        // MLS is VMEM. Drain every producer before the CTA publishes Q.
        paged_mqa_prefill_fp8_wait_vm();
        __syncthreads();
        if (head % 8 == 0 && head + 8 < NumHeads) {
            load_weight_group(head + 8, 1 - (head / 8) % 2);
        }
        f8x16_t query[2][2];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            query[m][0].data = __builtin_bit_cast(fp8x16,
                paged_mqa_prefill_fp8_read_matrix(shared.input.q[head % 2] + m * 2048));
            query[m][1].data = __builtin_bit_cast(fp8x16,
                paged_mqa_prefill_fp8_read_matrix(shared.input.q[head % 2] + m * 2048 + 1024));
        }
        paged_mqa_prefill_fp8_wait_lds();
        fp32x4 dot[2][2] = {};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    builtin_fp8_mmac_mls(query[m][k].front, key[n][k].front, dot[m][n]);
                    builtin_fp8_mmac_mls(query[m][k].rear, key[n][k].rear, dot[m][n]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float weight = shared.input.weights[(head / 8) % 2][head % 8][lane % 16 + m * 16];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    result[m][n][j] += fmaxf(dot[m][n][j], 0.0f) * weight;
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (wave / 2 == half) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        // MLS MMAC uses four consecutive columns per lane group.
                        shared.output[lane % 16 + m * 16][(wave % 2) * 32 + n * 16 + lane / 16 * 4 + j] = result[m][n][j];
                    }
                }
            }
        }
        __syncthreads();
        for (int index = tid * 4; index < Rows * 64; index += Threads * 4) {
            const int row = index / 64, local_col = index % 64, col = half * 64 + local_col;
            if (row_start + row < tokens && col_start + col < max_context_len) {
                fp32x4 value = *reinterpret_cast<const fp32x4*>(&shared.output[row][local_col]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    value[j] = col_start + col + j < lengths[row] ? value[j] * scales[col + j] : -INFINITY;
                }
                auto* output = logits + static_cast<int64_t>(row_start + row) * max_context_len + col_start + col;
                if (max_context_len % 4 == 0 && col_start + col + 3 < max_context_len) {
                    *reinterpret_cast<fp32x4*>(output) = value;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (col_start + col + j < max_context_len) output[j] = value[j];
                    }
                }
            }
        }
        if (half == 0) __syncthreads();
    }
}

template <int NumHeads, int BlockKV>
__global__ __launch_bounds__(256) void paged_mqa_logits_prefill_fp8_kernel(
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ packed_cache,
    const float* __restrict__ weights, const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_table, float* __restrict__ logits,
    int tokens, int max_context_len, int num_physical_pages) {
    if constexpr (BlockKV >= 16) {
        paged_mqa_logits_prefill_fp8_mls_device<NumHeads, BlockKV>(
            q, packed_cache, weights, context_lens, block_table, logits, tokens, max_context_len, num_physical_pages);
    } else {
        // Small pages cross physical boundaries inside a 16-row MLS tile.
        // Gather bytes using the native vector/MMAC implementation instead.
        paged_mqa_logits_prefill_fp8_vector_device<NumHeads, BlockKV>(
            q, packed_cache, weights, context_lens, block_table, logits, tokens, max_context_len, num_physical_pages);
    }
}

}  // namespace deepgemm
