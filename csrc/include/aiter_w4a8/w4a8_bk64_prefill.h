#pragma once

#ifndef W4A8_S_BARRIER
#define W4A8_S_BARRIER asm volatile("s_barrier" ::: "memory")
#endif

template<
    int WARP_NUM,
    int BLOCK_M,
    int BLOCK_N,
    int BLOCK_K,
    int WARP_M,
    int WARP_N,
    int WARP_K,
    int SIZE_K,
    typename Element,
    typename scalar_t,
    int N_LOOP_NUM>
__forceinline__ __device__ void gemm_nt_marlin_prefill_w4a8_bk64_pipe(
    const Element* input_ptr,
    const Element* weight_ptr,
    Element* A_lds,
    union_vec_opt<Element, WARP_K / 4> A_reg[][1],
    union_vec_opt<Element, WARP_K / 4> B_reg[][2][1],
    intx4 C_reg[][(WARP_M / 16) * (WARP_N / 16)],
    int warp_id,
    int size_m,
    int size_n,
    int expert_id,
    int block_in_expert) {
  constexpr int MFMA_M = 16;
  constexpr int MFMA_N = 16;
  constexpr int MFMA_K = 32;
  constexpr int READ_K = 64;
  constexpr int warp_k_num = BLOCK_K / WARP_K;
  static_assert(BLOCK_K == 64 && WARP_K == 64, "bk64 pipe expects BK/WK=64");
  static_assert(WARP_NUM == MFMA_M / 4, "direct W4A8 bk64 pipe expects 4 waves");

  const int lane_id = threadIdx.x & 63;
  const int row_id = lane_id % 16;
  const int col_id = lane_id / 16;
  const int warp_k_id = warp_id % warp_k_num;
  const int warp_n_id = warp_id / warp_k_num;
  const int A_index = warp_id;
  const int stage_offset = warp_k_num * WARP_K;
  const int stage_offset_b = warp_k_num * (WARP_K / 2) * size_n;

  int g_row_A[WARP_M / MFMA_M];
  int g_row_B[WARP_N / 32];
  auto g_input = tcp_cache_swizzle_func_b8<128, Element>(input_ptr);

  #pragma unroll
  for (int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++) {
    const int row = std::min(
        block_in_expert * BLOCK_M + m_tile * MFMA_M + col_id + A_index * 4,
        size_m - 1);
    g_row_A[m_tile] = (expert_id * size_m + row) * SIZE_K + row_id * 4;
  }

  #pragma unroll
  for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
    const int s_index = (warp_n_id * (WARP_N / 32) + n_tile) * 32 * 32;
    g_row_B[n_tile] = s_index + row_id * 2 * 8 + col_id * 32 * 8;
  }

  union {
    vec<int, 4> v;
    uint32_t i[4];
  } weight_reg_tmp[WARP_N / 32][2];

  constexpr int k64_loop_num = SIZE_K / READ_K;
  for (int k64_loop = 0; k64_loop < k64_loop_num; k64_loop++) {
    const int k_start = warp_k_id * WARP_K + k64_loop * stage_offset;
    const int k_start_b =
        warp_k_id * (WARP_K / 2) * size_n + k64_loop * stage_offset_b;

    if constexpr (N_LOOP_NUM == 1) {
      #pragma unroll
      for (int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++) {
        inline_buffer_load_dword_lds(
            A_lds,
            g_input,
            (m_tile * MFMA_M * WARP_K + A_index * 4 * WARP_K) / 4,
            0,
            (g_row_A[m_tile] + k_start) / 4);
      }
    } else if (k64_loop == 0) {
      #pragma unroll
      for (int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++) {
        inline_buffer_load_dword_lds(
            A_lds,
            g_input,
            (m_tile * MFMA_M * WARP_K + A_index * 4 * WARP_K) / 4,
            0,
            (g_row_A[m_tile] + k_start) / 4);
      }
    }

    const Element* cur_weight_ptr = weight_ptr;
    int stage_b_flag = 0;

    #pragma unroll
    for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
      buffer_load_reg_dwordx4_w4a8(
          cur_weight_ptr,
          weight_reg_tmp[n_tile][stage_b_flag].v,
          k_start_b,
          g_row_B[n_tile]);
    }

    if constexpr (N_LOOP_NUM == 1) {
      vmcnt_wait(0);
    } else {
      vmcnt_wait(WARP_N / 32);
    }

    #pragma unroll
    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++) {
      A_reg[m_tile][0].int4_array[0] =
          *(vec<Element, 16>*)(&A_lds[m_tile * MFMA_M * WARP_K +
                                      row_id * WARP_K + col_id * 16]);
    }

    if constexpr (N_LOOP_NUM == 1) {
      #pragma unroll
      for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
        #pragma unroll
        for (int it = 0; it < 2; it++) {
          uint32_t packed_val[WARP_K / MFMA_K];
          #pragma unroll
          for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
            packed_val[k_tile] =
                *(uint32_t*)(&weight_reg_tmp[n_tile][stage_b_flag].i[it * 2 + k_tile]);
          }
          #pragma unroll
          for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
            const uint32_t first = packed_val[k_tile] & 0xf0f0f0f0u;
            const uint32_t second = (packed_val[k_tile] << 4) & 0xf0f0f0f0u;
            B_reg[n_tile * 2 + it][stage_b_flag][0].int2_array[k_tile][0] =
                *(const int*)&first;
            B_reg[n_tile * 2 + it][stage_b_flag][0].int2_array[k_tile][1] =
                *(const int*)&second;
          }
        }
      }

      #pragma unroll
      for (int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++) {
        #pragma unroll
        for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
          #pragma unroll
          for (int it = 0; it < 2; it++) {
            #pragma unroll
            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
              C_reg[0][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] =
                  mmac<Element>(
                      *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][stage_b_flag][0].int8t_array[k_tile]),
                      *(vec<Element, 8>*)(&A_reg[m_tile][0].int8t_array[k_tile]),
                      C_reg[0][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
            }
          }
        }
      }

      W4A8_S_BARRIER;
      continue;
    }

    for (int n_loop = 1; n_loop < N_LOOP_NUM; n_loop++) {
      const int next_stage_b_flag = stage_b_flag ^ 1;
      cur_weight_ptr += BLOCK_N * 32;

      #pragma unroll
      for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
        buffer_load_reg_dwordx4_w4a8(
            cur_weight_ptr,
            weight_reg_tmp[n_tile][next_stage_b_flag].v,
            k_start_b,
            g_row_B[n_tile]);
      }

      vmcnt_wait(WARP_N / 32);

      #pragma unroll
      for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
        #pragma unroll
        for (int it = 0; it < 2; it++) {
          uint32_t packed_val[WARP_K / MFMA_K];
          #pragma unroll
          for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
            packed_val[k_tile] =
                *(uint32_t*)(&weight_reg_tmp[n_tile][stage_b_flag].i[it * 2 + k_tile]);
          }
          #pragma unroll
          for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
            const uint32_t first = packed_val[k_tile] & 0xf0f0f0f0u;
            const uint32_t second = (packed_val[k_tile] << 4) & 0xf0f0f0f0u;
            B_reg[n_tile * 2 + it][stage_b_flag][0].int2_array[k_tile][0] =
                *(const int*)&first;
            B_reg[n_tile * 2 + it][stage_b_flag][0].int2_array[k_tile][1] =
                *(const int*)&second;
          }
        }
      }

      #pragma unroll
      for (int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++) {
        #pragma unroll
        for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
          #pragma unroll
          for (int it = 0; it < 2; it++) {
            #pragma unroll
            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
              C_reg[n_loop - 1][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] =
                  mmac<Element>(
                      *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][stage_b_flag][0].int8t_array[k_tile]),
                      *(vec<Element, 8>*)(&A_reg[m_tile][0].int8t_array[k_tile]),
                      C_reg[n_loop - 1][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
            }
          }
        }
      }

      stage_b_flag = next_stage_b_flag;
    }

    vmcnt_wait(0);

    if (k64_loop + 1 < k64_loop_num) {
      W4A8_S_BARRIER;
      const int next_k_start =
          warp_k_id * WARP_K + (k64_loop + 1) * stage_offset;
      #pragma unroll
      for (int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++) {
        inline_buffer_load_dword_lds(
            A_lds,
            g_input,
            (m_tile * MFMA_M * WARP_K + A_index * 4 * WARP_K) / 4,
            0,
            (g_row_A[m_tile] + next_k_start) / 4);
      }
    }

    #pragma unroll
    for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
      #pragma unroll
      for (int it = 0; it < 2; it++) {
        uint32_t packed_val[WARP_K / MFMA_K];
        #pragma unroll
        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
          packed_val[k_tile] =
              *(uint32_t*)(&weight_reg_tmp[n_tile][stage_b_flag].i[it * 2 + k_tile]);
        }
        #pragma unroll
        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
          const uint32_t first = packed_val[k_tile] & 0xf0f0f0f0u;
          const uint32_t second = (packed_val[k_tile] << 4) & 0xf0f0f0f0u;
          B_reg[n_tile * 2 + it][stage_b_flag][0].int2_array[k_tile][0] =
              *(const int*)&first;
          B_reg[n_tile * 2 + it][stage_b_flag][0].int2_array[k_tile][1] =
              *(const int*)&second;
        }
      }
    }

    #pragma unroll
    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++) {
      #pragma unroll
      for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
        #pragma unroll
        for (int it = 0; it < 2; it++) {
          #pragma unroll
          for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
            C_reg[N_LOOP_NUM - 1][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] =
                mmac<Element>(
                    *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][stage_b_flag][0].int8t_array[k_tile]),
                    *(vec<Element, 8>*)(&A_reg[m_tile][0].int8t_array[k_tile]),
                    C_reg[N_LOOP_NUM - 1][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
          }
        }
      }
    }
  }
}

template<
    typename scalar_t,
    typename Element,
    int WARP_NUM,
    int BLOCK_SIZE_M,
    int BLOCK_SIZE_N,
    int BLOCK_SIZE_K,
    int WARP_M,
    int WARP_N,
    int WARP_K,
    int N_LOOP_NUM>
__global__ void __launch_bounds__(512, 1) MOE_W4A8_BK64_PREFILL_MASKED_DIRECT(
    const Element* __restrict__ input,
    const Element* __restrict__ qweight,
    scalar_t* __restrict__ output,
    float* __restrict__ input_scale,
    float* __restrict__ weight_scale,
    const int32_t* __restrict__ masked_m,
    uint32_t experts,
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t stride_asm,
    uint32_t stride_bse,
    uint32_t blocks_per_expert) {
  const int bidx = blockIdx.z;
  const int bidy = blockIdx.y;
  const int expert_id = bidx / blocks_per_expert;
  const int block_in_expert = bidx - expert_id * blocks_per_expert;
  if (expert_id >= experts) {
    return;
  }

  const int valid_m = masked_m[expert_id];
  if (block_in_expert * BLOCK_SIZE_M >= valid_m) {
    return;
  }

  constexpr int mfma_m = 16;
  constexpr int mfma_n = 16;
  const int warp_id_vec = threadIdx.x / 64;
  const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
  const int lane_id = threadIdx.x & 63;
  const int row_id = lane_id % 16;
  const int col_id = lane_id / 16;
  const int warp_n_id = warp_id;

  extern __shared__ Element smem[];
  Element* input_lds = reinterpret_cast<Element*>(smem);

  union_vec_opt<Element, WARP_K / 4> A_reg[WARP_M / mfma_m][1];
  union_vec_opt<Element, WARP_K / 4> B_reg[WARP_N / mfma_n][2][1];
  intx4 C_reg[N_LOOP_NUM][(WARP_M / mfma_m) * (WARP_N / mfma_n)] = {0, 0, 0, 0};

  float a_scale[WARP_M / mfma_m][4];
  #pragma unroll
  for (int m_tile = 0; m_tile < WARP_M / mfma_m; m_tile++) {
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const int row =
          block_in_expert * BLOCK_SIZE_M + m_tile * mfma_m + col_id + i * 4;
      const int row_safe = std::min(row, valid_m - 1);
      a_scale[m_tile][i] =
          input_scale[(expert_id * size_m + row_safe) * stride_asm];
    }
  }

  float b_scale[N_LOOP_NUM][WARP_N / mfma_n];
  const uint64_t weight_scale_offset =
      static_cast<uint64_t>(stride_bse) * expert_id + bidy * BLOCK_SIZE_N * N_LOOP_NUM;
  float* b_scale_ptr = weight_scale + weight_scale_offset + warp_n_id * WARP_N;
  #pragma unroll
  for (int n_loop = 0; n_loop < N_LOOP_NUM; n_loop++) {
    #pragma unroll
    for (int min_tile_n = 0; min_tile_n < WARP_N / 32; min_tile_n++) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        b_scale[n_loop][min_tile_n * 2 + i] =
            b_scale_ptr[BLOCK_SIZE_N * n_loop + min_tile_n * 32 + i + row_id * 2];
      }
    }
  }

  const uint64_t expert_offset =
      static_cast<uint64_t>(size_n) * size_k / 2 * expert_id;
  const uint64_t qweight_offset =
      expert_offset + bidy * 32 * BLOCK_SIZE_N * N_LOOP_NUM;
  const Element* g_qweight = qweight + qweight_offset;

  if (size_k == 7168) {
    gemm_nt_marlin_prefill_w4a8_bk64_pipe<
        WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N,
        WARP_K, 7168, Element, scalar_t, N_LOOP_NUM>(
        input, g_qweight, input_lds, A_reg, B_reg, C_reg, warp_id, size_m,
        size_n, expert_id, block_in_expert);
  } else if (size_k == 6144) {
    gemm_nt_marlin_prefill_w4a8_bk64_pipe<
        WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N,
        WARP_K, 6144, Element, scalar_t, N_LOOP_NUM>(
        input, g_qweight, input_lds, A_reg, B_reg, C_reg, warp_id, size_m,
        size_n, expert_id, block_in_expert);
  } else if (size_k == 4096) {
    gemm_nt_marlin_prefill_w4a8_bk64_pipe<
        WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N,
        WARP_K, 4096, Element, scalar_t, N_LOOP_NUM>(
        input, g_qweight, input_lds, A_reg, B_reg, C_reg, warp_id, size_m,
        size_n, expert_id, block_in_expert);
  } else if (size_k == 3072) {
    gemm_nt_marlin_prefill_w4a8_bk64_pipe<
        WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N,
        WARP_K, 3072, Element, scalar_t, N_LOOP_NUM>(
        input, g_qweight, input_lds, A_reg, B_reg, C_reg, warp_id, size_m,
        size_n, expert_id, block_in_expert);
  } else if (size_k == 2048) {
    gemm_nt_marlin_prefill_w4a8_bk64_pipe<
        WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N,
        WARP_K, 2048, Element, scalar_t, N_LOOP_NUM>(
        input, g_qweight, input_lds, A_reg, B_reg, C_reg, warp_id, size_m,
        size_n, expert_id, block_in_expert);
  }

  scalar_t* g_output =
      output + static_cast<uint64_t>(expert_id) * size_m * size_n +
      bidy * BLOCK_SIZE_N * N_LOOP_NUM;

  #pragma unroll
  for (int n_loop = 0; n_loop < N_LOOP_NUM; n_loop++) {
    #pragma unroll
    for (int m_tile = 0; m_tile < WARP_M / mfma_m; m_tile++) {
      #pragma unroll
      for (int min_tile_n = 0; min_tile_n < WARP_N / 32; min_tile_n++) {
        const int n_index =
            row_id * 2 + min_tile_n * 32 + warp_id * WARP_N +
            BLOCK_SIZE_N * n_loop;
        #pragma unroll
        for (int reg_id = 0; reg_id < 4; reg_id++) {
          const int row =
              block_in_expert * BLOCK_SIZE_M + m_tile * mfma_m + reg_id * 4 + col_id;
          if (row < valid_m) {
            const int tile_idx = m_tile * (WARP_N / mfma_n) + min_tile_n * 2;
            scalar_t store_pair[2];
            #pragma unroll
            for (int pair_id = 0; pair_id < 2; pair_id++) {
              const int acc = C_reg[n_loop][tile_idx + pair_id][reg_id] / 16;
              const float scaled =
                  static_cast<float>(acc) * a_scale[m_tile][reg_id] *
                  b_scale[n_loop][min_tile_n * 2 + pair_id];
              store_pair[pair_id] = b32_to_b16<scalar_t>(scaled);
            }
            *(vec_element_2<scalar_t>*)(&g_output[row * size_n + n_index]) =
                *(vec_element_2<scalar_t>*)(&store_pair[0]);
          }
        }
      }
    }
  }
}

template<
    int BLOCK_SIZE_M,
    int BLOCK_SIZE_N,
    int BLOCK_SIZE_K,
    int WARP_M,
    int WARP_N,
    int WARP_K,
    typename T,
    typename T_hidden,
    int N_LOOP_NUM>
void launch_moe_w4a8_bk64_prefill_masked_direct(
    const GemmParams_w4a8<T, T_hidden>& params) {
  constexpr int WARP_NUM = (BLOCK_SIZE_N / WARP_N) * (BLOCK_SIZE_K / WARP_K);
  dim3 blockDim(WARP_NUM * 64, 1, 1);
  dim3 gridDim(1,
               DIVIDE(params.size_n, BLOCK_SIZE_N * N_LOOP_NUM),
               params.num_tokens_post_pad * params.sorted_token_lens);
  const int shared_mem_size = BLOCK_SIZE_M * WARP_K;
  const hipStream_t stream = at::cuda::getCurrentHIPStream();

  MOE_W4A8_BK64_PREFILL_MASKED_DIRECT<
      T_hidden, char, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
      WARP_M, WARP_N, WARP_K, N_LOOP_NUM>
      <<<gridDim, blockDim, shared_mem_size, stream>>>(
          params.ptr_A,
          params.ptr_B0,
          params.ptr_C,
          params.ptr_A_scale,
          params.ptr_B_scale,
          params.expert_ids,
          params.num_tokens_post_pad,
          params.size_m,
          params.size_n,
          params.size_k,
          params.stride_asm,
          params.stride_bse,
          params.sorted_token_lens);
}
