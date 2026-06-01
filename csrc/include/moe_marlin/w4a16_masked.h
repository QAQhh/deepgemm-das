#pragma once


#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <hip/hip_runtime.h>
#include <iostream>  


#include "moe_wna16_utils.h"
#include "intrinsic_2.h"
#include "intrinsic.h"

#ifndef W4A16_DEBUG_PRINT
#define W4A16_DEBUG_PRINT 1
#endif


template<
  typename Element, 
  uint16_t WARP_NUM, 
  uint16_t BLOCK_SIZE_N, 
  uint16_t BLOCK_SIZE_K, 
  uint16_t WARP_M, 
  uint16_t WARP_N, 
  uint16_t WARP_K, 
  int STAGE> 
__global__ void __launch_bounds__(256, 1) MOE_W4A16__DECODE(
    const Element* input,
    const uint32_t* __restrict__ qweight,
    Element* __restrict__ output,
    Element* __restrict__ weight_scale,
    const int32_t *__restrict__ actual_M,
    uint32_t size_n, 
    uint32_t size_k,
    int32_t *__restrict__ signal
) {
    // ====================== 原 kernel 头部变量定义 ======================
    const int32_t expert_id = blockIdx.z; // 专家索引
    const int32_t n_tile_idx = blockIdx.x; // pid_n

    // 修正原代码空if错误：无效专家或无效tile直接返回
    using Dtype = ScalarType<Element>;
    using scalar_t2 = typename ScalarType<Element>::scalar_t2;
    const int32_t num_experts = gridDim.z;
    const int32_t num_n_tile_idx = (size_n + BLOCK_SIZE_N - 1) / BLOCK_SIZE_N;
    if (expert_id >= num_experts || n_tile_idx >= num_n_tile_idx) return;
    
    const int32_t GROUP_WISE = 32;
    const int32_t size_m = 16; // 修正原代码未定义的size_m变量

    const uint64_t input_offset = ((uint64_t)size_m) * size_k * expert_id;
    const uint64_t output_offset = ((uint64_t)size_m) * size_n * expert_id + n_tile_idx * BLOCK_SIZE_N; 
    const uint64_t qweight_offset = ((uint64_t)size_n) * size_k * expert_id + n_tile_idx * BLOCK_SIZE_N * 128;
    const uint64_t weight_scale_offset = ((uint64_t)size_n) * size_k * expert_id / GROUP_WISE + n_tile_idx * BLOCK_SIZE_N * size_k / GROUP_WISE; // groupwise
    // const uint64_t weight_zeros_offset = (size_n * size_k * expert_id / GROUP_WISE + n_tile_idx * BLOCK_SIZE_N * size_k / GROUP_WISE) / 8; 

    auto g_input = input + input_offset;
    Element* g_output = output + output_offset;  
    auto g_qweight = qweight + qweight_offset / 8;
    auto g_weight_scale = weight_scale + weight_scale_offset;

    // if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.z == 0) {
    //     uint32_t first_val = g_qweight[0];
    //     printf("First weight uint32: 0x%08X (expected: 0x11111111)\n", first_val);
    // }

    constexpr int mfma_m = 16;
    constexpr int mfma_n = 16;
    constexpr int mfma_k = 16;

    int warp_id_vec = threadIdx.x / 64; // warp id in a block
    int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec); // 用于对warp id直接进行广播
    int lane_id = threadIdx.x & 63; // thread_id
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;
    const int warp_n_num = BLOCK_SIZE_N / WARP_N;
    const int warp_k_num = BLOCK_SIZE_K / WARP_K;
    int warp_k_id = warp_id % warp_k_num;
    int warp_n_id = warp_id / warp_k_num;

    // 合并共享内存声明（原两个函数的共享内存合并为一个，避免冲突）
    extern __shared__ char shared_mem[];
    // if (warp_id == 0 && lane_id == 0) {
    //     printf("size_m=%d \n", size_m);
    //     printf("size_n=%d \n", size_n);
    //     printf("size_k=%d \n", size_k);
    // }
    // 计算规约部分需要的大小（编译期常量）
    constexpr int pading_nn = WARP_N + 1;
    constexpr int smem_reduce_size = 
        (WARP_M / mfma_m) * mfma_m * pading_nn * 
        (warp_k_num - 1 + warp_n_num * (warp_k_num - 1)) * 
        sizeof(floatx4);

    // 分区：前半部分给规约，后半部分给输出
    float* out_smem_w4a16 = reinterpret_cast<float*>(shared_mem);
    Element* output_lds = reinterpret_cast<Element*>(shared_mem + smem_reduce_size);

    union_vec_opt_w4a16_A<Element, WARP_K / 4> A_reg[WARP_M / mfma_m][STAGE]; 
    union_vec_opt_w4a16<uint32_t, WARP_K / 32> B_int_reg[WARP_N / mfma_n][STAGE];
    Element B_scale_reg[WARP_N / mfma_n][STAGE];
    uint32_t B_zeros_reg[WARP_N / mfma_n][STAGE];
    reg_bf16_fp16<scalar_t2> B_reg[WARP_N / mfma_n][STAGE][WARP_K / 32];


    // auto g_weight_zeros = weight_zeros + weight_zeros_offset;

    floatx4 C_reg[1][(WARP_M / 16) * (WARP_N / 16)] = {0, 0, 0, 0};

    // ====================== GEMM 核心逻辑 ======================
    {
        // 原 gemm_nt_marlin_decode_w4a16 函数内部变量
        constexpr int MFMA_M = 16;
        constexpr int MFMA_N = 16;
        constexpr int MFMA_K = 32;
        constexpr int READ_K_A = 32; // k方向 4个线程 每个线程读16个int8
        constexpr int READ_K_B = 128; // k方向 4个线程 每个线程读16个int8

        using Dtype = ScalarType<Element>;
        using scalar_t2 = typename ScalarType<Element>::scalar_t2;

        // 全局统一零点向量初始化（编译期根据类型自动选择）
        scalar_t2 qzero_f2_vec;
        if constexpr (std::is_same_v<scalar_t2, __hip_bfloat162>) {
            // bfloat16的8.0表示为0x4100，两个元素组成32位值
            qzero_f2_vec = *reinterpret_cast<const scalar_t2*>(&(const uint32_t&)0x41004100u);
        } else if constexpr (std::is_same_v<scalar_t2, __half2>) {
            // float16的8.0表示为0x4400，两个元素组成32位值
            qzero_f2_vec = *reinterpret_cast<const scalar_t2*>(&(const uint32_t&)0x44004400u);
        }
        
        // // 全局统一零点向量初始化（DEBUG版本：值为1.0，用于验证计算链路）
        // // 全局统一零点向量初始化（编译期根据类型自动选择）
        // scalar_t2 qzero_f2_vec;
        // if constexpr (std::is_same_v<scalar_t2, __hip_bfloat162>) {
        //     // bfloat16的0.0表示为0x0000，两个元素组成32位值0x00000000
        //     qzero_f2_vec = *reinterpret_cast<const scalar_t2*>(&(const uint32_t&)0x00000000u);
        // } else if constexpr (std::is_same_v<scalar_t2, __half2>) {
        //     // float16的0.0表示为0x0000，两个元素组成32位值0x00000000
        //     qzero_f2_vec = *reinterpret_cast<const scalar_t2*>(&(const uint32_t&)0x00000000u);
        // }

        int k_start = warp_k_id * WARP_K;
        int k_start_b = warp_k_id * WARP_K * size_n;
        int k_start_scale_zeros = warp_k_id * WARP_K / 32 + col_id;
        const int stage_offset = warp_k_num * WARP_K;
        const int stage_offset_b = warp_k_num * WARP_K * size_n;
        const int stage_offset_scale_zeros = warp_k_num * WARP_K / 32;
        
        auto g_expert_scales = tcp_cache_swizzle_func<1, Element>(g_weight_scale); 

        // 提前读取token_idx到reg
        int g_row_A[WARP_M / MFMA_M];
        int g_row_B[WARP_N / MFMA_N];
        union_vec<Element, WARP_N / MFMA_N> expert_scales_groups;
        scalar_t2 scale_f2[WARP_N / MFMA_N];

        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            // 必须包含 row_id 偏移, 否则同 col_id 的 16 个 lane 全部读 row 0 (broadcast),
            // 对非全 1 输入会出错. 加 row_id 后, A 的 per-lane 地址跨度可达 (WARP_M - 1) * size_k * 2 字节,
            // 因此 A 的 buffer_load 不能再使用 cache_swizzle (见下方使用 _linear 版本).
            g_row_A[m_tile] = ((m_tile * MFMA_M + row_id) * size_k + col_id * 32) * 2;
        }

        #pragma unroll
        for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
            g_row_B[n_tile] = ((warp_n_id * WARP_N + n_tile * MFMA_N) * 128 + row_id * 32 + col_id * 32 * 16) / 2;
        }

        // --------------------------------------------------------------- prefetch ------------------------------------------------------------------------------------------------
        // read 0
        #pragma unroll
        for(int i = 0; i < STAGE - 1; ++i){
            #pragma unroll
            for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
                #pragma unroll
                for(int k_tile = 0; k_tile < WARP_K / READ_K_A; k_tile++){ 
                    // A 的 per-lane 地址跨多个 cacheline (按 row_id 分布), 必须使用 linear 版本
                    buffer_load_reg_dwordx4_half8_linear(g_input, A_reg[m_tile][i].input_half8[k_tile], 0, g_row_A[m_tile] + k_tile * 8 * 2 + k_start * 2);
                }
            }

            #pragma unroll
            for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                #pragma unroll
                for(int k_tile = 0; k_tile < WARP_K / READ_K_B; k_tile++){
                    int scale_offset_n = (warp_n_id * WARP_N + row_id + n_tile * MFMA_N) * size_k / 32; 
                    {
                        int scales_offset_tmp = scale_offset_n + k_tile * 4 + k_start_scale_zeros; 
                        B_scale_reg[n_tile][i] = g_weight_scale[scales_offset_tmp]; 
                    }  
                }
            }

            // load B
            #pragma unroll
            for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                #pragma unroll
                for(int k_tile = 0; k_tile < WARP_K / READ_K_B; k_tile++){
                    buffer_load_reg_dwordx4_uint32_linear(g_qweight, B_int_reg[n_tile][i].int4_array[k_tile], 0, g_row_B[n_tile] + k_tile * 128 * size_n / 2 + k_start_b / 2);
                }
            }
            k_start += stage_offset;
            k_start_b += stage_offset_b;
            k_start_scale_zeros += stage_offset_scale_zeros;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_barrier\n");
            __builtin_amdgcn_sched_barrier(0);
        }
        k_start -= stage_offset;
        k_start_b -= stage_offset_b;
        k_start_scale_zeros -= stage_offset_scale_zeros;  

        #pragma unroll
        for(int lll = 0; lll < (size_k - STAGE * stage_offset + 2 * stage_offset - 1)/(STAGE * stage_offset); lll++){
            #pragma unroll
            for(int i = 0; i < STAGE; ++i){
                ///////////////////////////////////////////////////////////// read 1 ////////////////////////////////////////////////////////////
                // load A
                #pragma unroll
                for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
                    #pragma unroll
                    for(int k_tile = 0; k_tile < WARP_K / READ_K_A; k_tile++){ 
                        buffer_load_reg_dwordx4_half8_linear(g_input, A_reg[m_tile][(i+STAGE-1)%STAGE].input_half8[k_tile], 0, g_row_A[m_tile] + (i + 1) * stage_offset * 2 + k_tile * 8 * 2 + k_start * 2);
                    }
                }

                #pragma unroll
                for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                    #pragma unroll
                    for(int k_tile = 0; k_tile < WARP_K / READ_K_B; k_tile++){
                        int scale_offset_n = (warp_n_id * WARP_N + row_id + n_tile * MFMA_N) * size_k / 32; 
                        {
                            int scales_offset_tmp = scale_offset_n + k_tile * 4 + k_start_scale_zeros + (i + 1) * stage_offset_scale_zeros; 
                            B_scale_reg[n_tile][(i+STAGE-1)%STAGE] = g_weight_scale[scales_offset_tmp]; 
                        }  
                    }
                }

                // load B
                #pragma unroll
                for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                    #pragma unroll
                    for(int k_tile = 0; k_tile < WARP_K / READ_K_B; k_tile++){
                        buffer_load_reg_dwordx4_uint32_linear(g_qweight, B_int_reg[n_tile][(i+STAGE-1)%STAGE].int4_array[k_tile], 0, g_row_B[n_tile] + (i + 1) * stage_offset_b / 2 + k_tile * 128 * size_n / 2 + k_start_b / 2);
                    }
                }
                vmcnt_wait((WARP_M / MFMA_M * WARP_K / READ_K_A  +  WARP_N / MFMA_N * WARP_K / READ_K_B * 2) * (STAGE - 1));
                // vmcnt_wait(0);
                
                #pragma unroll
                for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                    scale_f2[n_tile] = Dtype::num2num2(B_scale_reg[n_tile][i]);  
                }

                #pragma unroll
                for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                    #pragma unroll 
                    for(int j = 0; j < 4; j++) {   /*k direction,K_TILE=64, (t0,t16,t32,t48) load 16 int8 data per loop*/ 
                        dequant<scalar_t2, 4>(B_int_reg[n_tile][i].uint_array[j], B_reg[n_tile][i][j].bf162); 
                    } 
                }

                if constexpr (std::is_same_v<scalar_t2, __hip_bfloat162>)
                {
                    #pragma unroll
                    for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                        scalar_t2 scale_f2_vec = scale_f2[n_tile];
                        scalar_t2 bias = -qzero_f2_vec * scale_f2_vec;
                        #pragma unroll
                        for(int j = 0; j < 4; j++) {   /*k direction,K_TILE=128, (t0,t16,t32,t48) load 32 int4 data per loop*/ 
                            #pragma unroll
                            for (int pack_id = 0; pack_id < 4; pack_id++) { 
                                scalar_t2 B_reg_vec = B_reg[n_tile][i][j].bf162[pack_id];
                                scalar_t2 result_vec = B_reg_vec * scale_f2_vec + bias;
                                B_reg[n_tile][i][j].bf162[pack_id] = result_vec;
                            } 
                        } 
                    }
                } else {
                    #pragma unroll
                    for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                        scalar_t2 scale_f2_vec = scale_f2[n_tile];
                        scalar_t2 bias = -qzero_f2_vec * scale_f2_vec;
                        #pragma unroll
                        for(int j = 0; j < 4; j++) {   /*k direction,K_TILE=128, (t0,t16,t32,t48) load 32 int4 data per loop*/ 
                            #pragma unroll
                            for (int pack_id = 0; pack_id < 4; pack_id++) { 
                                scalar_t2 B_reg_vec = B_reg[n_tile][i][j].bf162[pack_id];
                                scalar_t2 result_vec = B_reg_vec * scale_f2_vec + bias;
                                B_reg[n_tile][i][j].bf162[pack_id] = result_vec;
                            } 
                        } 
                    }
                }

                ///////////////////////////////////////////////////////////// mmac 0 ////////////////////////////////////////////////////////////
                #pragma unroll
                for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
                    #pragma unroll
                    for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                        #pragma unroll
                        for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                            C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile] = mmac<Element, float>(
                                vec4_Element<Element>{ 
                                    A_reg[m_tile][i].input_half[k_tile*8+0],
                                    A_reg[m_tile][i].input_half[k_tile*8+4],
                                    A_reg[m_tile][i].input_half[k_tile*8+1],
                                    A_reg[m_tile][i].input_half[k_tile*8+5]
                                }, 
                                vec4_Element<Element>{
                                    B_reg[n_tile][i][k_tile].vec2_i16[0][0],
                                    B_reg[n_tile][i][k_tile].vec2_i16[0][1],
                                    B_reg[n_tile][i][k_tile].vec2_i16[1][0],
                                    B_reg[n_tile][i][k_tile].vec2_i16[1][1]
                                }, 
                                C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile]
                            ); 

                            C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile] = mmac<Element, float>(
                                vec4_Element<Element>{ 
                                    A_reg[m_tile][i].input_half[k_tile*8+2],
                                    A_reg[m_tile][i].input_half[k_tile*8+6],
                                    A_reg[m_tile][i].input_half[k_tile*8+3],
                                    A_reg[m_tile][i].input_half[k_tile*8+7]
                                }, 
                                vec4_Element<Element>{
                                    B_reg[n_tile][i][k_tile].vec2_i16[2][0],
                                    B_reg[n_tile][i][k_tile].vec2_i16[2][1],
                                    B_reg[n_tile][i][k_tile].vec2_i16[3][0],
                                    B_reg[n_tile][i][k_tile].vec2_i16[3][1]
                                }, 
                                C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile]
                            ); 
                        }
                    }
                }
            } // stage end
            k_start += stage_offset * STAGE;
            k_start_b += stage_offset_b * STAGE;
            k_start_scale_zeros += stage_offset_scale_zeros * STAGE;
        } // k_loop end

        int i = 0;
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K_A; k_tile++){ 
                buffer_load_reg_dwordx4_half8_linear(g_input, A_reg[m_tile][(i+STAGE-1)%STAGE].input_half8[k_tile], 0, g_row_A[m_tile] + (i + 1) * stage_offset * 2 + k_tile * 8 * 2 + k_start * 2);
            }
        }

        #pragma unroll
        for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K_B; k_tile++){
                int scale_offset_n = (warp_n_id * WARP_N + row_id + n_tile * MFMA_N) * size_k / 32; 
                {
                    int scales_offset_tmp = scale_offset_n + k_tile * 4 + k_start_scale_zeros + (i + 1) * stage_offset_scale_zeros; 
                    B_scale_reg[n_tile][(i+STAGE-1)%STAGE] = g_weight_scale[scales_offset_tmp]; 
                }  
            }
        }

        // load B
        #pragma unroll
        for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K_B; k_tile++){
                buffer_load_reg_dwordx4_uint32_linear(g_qweight, B_int_reg[n_tile][(i+STAGE-1)%STAGE].int4_array[k_tile], 0, g_row_B[n_tile] + (i + 1) * stage_offset_b / 2 + k_tile * 128 * size_n / 2 + k_start_b / 2);
            }
        }

        vmcnt_wait((WARP_M / MFMA_M * WARP_K / READ_K_A  +  WARP_N / MFMA_N * WARP_K / READ_K_B * 2) * (STAGE - 1));
        // vmcnt_wait(0);
        
        #pragma unroll
        for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
            scale_f2[n_tile] = Dtype::num2num2(B_scale_reg[n_tile][i]);  
        }
        
        #pragma unroll
        for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
            #pragma unroll 
            for(int j = 0; j < 4; j++) {   /*k direction,K_TILE=64, (t0,t16,t32,t48) load 16 int8 data per loop*/ 
                dequant<scalar_t2, 4>(B_int_reg[n_tile][i].uint_array[j], B_reg[n_tile][i][j].bf162); 
            } 
        }

        if constexpr (std::is_same_v<scalar_t2, __hip_bfloat162>)
        {
            #pragma unroll
            for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                scalar_t2 scale_f2_vec = scale_f2[n_tile];
                scalar_t2 bias = -qzero_f2_vec * scale_f2_vec;
                #pragma unroll
                for(int j = 0; j < 4; j++) {   /*k direction,K_TILE=128, (t0,t16,t32,t48) load 32 int4 data per loop*/ 
                    #pragma unroll
                    for (int pack_id = 0; pack_id < 4; pack_id++) { 
                        scalar_t2 B_reg_vec = B_reg[n_tile][i][j].bf162[pack_id];
                        scalar_t2 result_vec = B_reg_vec * scale_f2_vec + bias;
                        B_reg[n_tile][i][j].bf162[pack_id] = result_vec;
                    } 
                } 
            }
        } else {
            #pragma unroll
            for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                scalar_t2 scale_f2_vec = scale_f2[n_tile];
                scalar_t2 bias = -qzero_f2_vec * scale_f2_vec;
                #pragma unroll
                for(int j = 0; j < 4; j++) {   /*k direction,K_TILE=128, (t0,t16,t32,t48) load 32 int4 data per loop*/ 
                    #pragma unroll
                    for (int pack_id = 0; pack_id < 4; pack_id++) { 
                        scalar_t2 B_reg_vec = B_reg[n_tile][i][j].bf162[pack_id];
                        scalar_t2 result_vec = B_reg_vec * scale_f2_vec + bias;
                        B_reg[n_tile][i][j].bf162[pack_id] = result_vec;
                    } 
                } 
            }
        }

#if W4A16_DEBUG_PRINT
        // if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
        //     lane_id < 4 && warp_id < 4) {
        //     uint16_t a0_bits = *reinterpret_cast<uint16_t*>(&A_reg[0][0].input_half[0]);
        //     uint16_t a1_bits = *reinterpret_cast<uint16_t*>(&A_reg[0][1].input_half[0]);
        //     float a0_f = 0.0f;
        //     float a1_f = 0.0f;
        //     if constexpr (std::is_same_v<Element, __hip_bfloat16>) {
        //         uint32_t a0_u32 = static_cast<uint32_t>(a0_bits) << 16;
        //         uint32_t a1_u32 = static_cast<uint32_t>(a1_bits) << 16;
        //         a0_f = *reinterpret_cast<float*>(&a0_u32);
        //         a1_f = *reinterpret_cast<float*>(&a1_u32);
        //     } else {
        //         __half a0_h = *reinterpret_cast<__half*>(&a0_bits);
        //         __half a1_h = *reinterpret_cast<__half*>(&a1_bits);
        //         a0_f = __half2float(a0_h);
        //         a1_f = __half2float(a1_h);
        //     }

        //     float2 b0_f2 = Dtype::num22float2(B_reg[0][0][0].bf162[0]);
        //     float scale_f = Dtype::num2float(B_scale_reg[0][0]);
        //     printf("[W4A16 DBG stage0] warp=%d warp_k=%d lane=%d row=%d col=%d "
        //            "A0_bits=0x%04x A0=%f A1_bits=0x%04x A1=%f "
        //            "Braw0=0x%08x scale0=%f B0=(%f,%f) gA=%d gB=%d\n",
        //            warp_id, warp_k_id, lane_id, row_id, col_id,
        //            static_cast<unsigned>(a0_bits), a0_f,
        //            static_cast<unsigned>(a1_bits), a1_f,
        //            B_int_reg[0][0].uint_array[0], scale_f,
        //            b0_f2.x, b0_f2.y,
        //            g_row_A[0] + k_start * 2,
        //            g_row_B[0] + k_start_b / 2);
        // }
#endif

        ///////////////////////////////////////////////////////////// mmac 0 ////////////////////////////////////////////////////////////
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                #pragma unroll
                for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                    C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile] = mmac<Element, float>(
                        vec4_Element<Element>{ 
                            A_reg[m_tile][i].input_half[k_tile*8+0],
                            A_reg[m_tile][i].input_half[k_tile*8+4],
                            A_reg[m_tile][i].input_half[k_tile*8+1],
                            A_reg[m_tile][i].input_half[k_tile*8+5]
                        }, 
                        vec4_Element<Element>{
                            B_reg[n_tile][i][k_tile].vec2_i16[0][0],
                            B_reg[n_tile][i][k_tile].vec2_i16[0][1],
                            B_reg[n_tile][i][k_tile].vec2_i16[1][0],
                            B_reg[n_tile][i][k_tile].vec2_i16[1][1]
                        }, 
                        C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile]
                    ); 

                    C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile] = mmac<Element, float>(
                        vec4_Element<Element>{ 
                            A_reg[m_tile][i].input_half[k_tile*8+2],
                            A_reg[m_tile][i].input_half[k_tile*8+6],
                            A_reg[m_tile][i].input_half[k_tile*8+3],
                            A_reg[m_tile][i].input_half[k_tile*8+7]
                        }, 
                        vec4_Element<Element>{
                            B_reg[n_tile][i][k_tile].vec2_i16[2][0],
                            B_reg[n_tile][i][k_tile].vec2_i16[2][1],
                            B_reg[n_tile][i][k_tile].vec2_i16[3][0],
                            B_reg[n_tile][i][k_tile].vec2_i16[3][1]
                        }, 
                        C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile]
                    ); 
                }
            }
        }
        i++;

        // --------------------------------------------- load mmac ---------------------------------- //
        //---------------------------------------------------- mmac --------------------------------------------------------------------//
        #pragma unroll
        for(int ii = 1; ii < STAGE; ++ii){
            vmcnt_wait((WARP_M / MFMA_M * WARP_K / READ_K_A  +  WARP_N / MFMA_N * WARP_K / READ_K_B * 3) * (STAGE - 1 - ii));
            // vmcnt_wait(0);
            
            #pragma unroll
            for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                scale_f2[n_tile] = Dtype::num2num2(B_scale_reg[n_tile][(i+ii-1)%STAGE]);  
            }
            
            #pragma unroll
            for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                #pragma unroll 
                for(int j = 0; j < 4; j++) {   /*k direction,K_TILE=64, (t0,t16,t32,t48) load 16 int8 data per loop*/ 
                    dequant<scalar_t2, 4>(B_int_reg[n_tile][(i+ii-1)%STAGE].uint_array[j], B_reg[n_tile][(i+ii-1)%STAGE][j].bf162); 
                } 
            }

            if constexpr (std::is_same_v<scalar_t2, __hip_bfloat162>)
            {
                #pragma unroll
                for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                    scalar_t2 scale_f2_vec = scale_f2[n_tile];
                    scalar_t2 bias = -qzero_f2_vec * scale_f2_vec;
                    #pragma unroll
                    for(int j = 0; j < 4; j++) {   /*k direction,K_TILE=128, (t0,t16,t32,t48) load 32 int4 data per loop*/ 
                        #pragma unroll
                        for (int pack_id = 0; pack_id < 4; pack_id++) { 
                            scalar_t2 B_reg_vec = B_reg[n_tile][(i+ii-1)%STAGE][j].bf162[pack_id];
                            scalar_t2 result_vec = B_reg_vec * scale_f2_vec + bias;
                            B_reg[n_tile][(i+ii-1)%STAGE][j].bf162[pack_id] = result_vec;
                        } 
                    } 
                }
            } else {
                #pragma unroll
                for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                    scalar_t2 scale_f2_vec = scale_f2[n_tile];
                    scalar_t2 bias = -qzero_f2_vec * scale_f2_vec;
                    #pragma unroll
                    for(int j = 0; j < 4; j++) {   /*k direction,K_TILE=128, (t0,t16,t32,t48) load 32 int4 data per loop*/ 
                        #pragma unroll
                        for (int pack_id = 0; pack_id < 4; pack_id++) { 
                            scalar_t2 B_reg_vec = B_reg[n_tile][(i+ii-1)%STAGE][j].bf162[pack_id];
                            scalar_t2 result_vec = B_reg_vec * scale_f2_vec + bias;
                            B_reg[n_tile][(i+ii-1)%STAGE][j].bf162[pack_id] = result_vec;
                        } 
                    } 
                }
            }

#if W4A16_DEBUG_PRINT
            // if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
            //     lane_id < 4 && warp_id < 4) {
            //     constexpr int dbg_stage = (1 + 1 - 1) % STAGE; // 当前 ii=1 时参与 epilogue mmac 的 stage
            //     uint16_t a_bits = *reinterpret_cast<uint16_t*>(&A_reg[0][dbg_stage].input_half[0]);
            //     float a_f = 0.0f;
            //     if constexpr (std::is_same_v<Element, __hip_bfloat16>) {
            //         uint32_t a_u32 = static_cast<uint32_t>(a_bits) << 16;
            //         a_f = *reinterpret_cast<float*>(&a_u32);
            //     } else {
            //         __half a_h = *reinterpret_cast<__half*>(&a_bits);
            //         a_f = __half2float(a_h);
            //     }

            //     float2 b_f2 = Dtype::num22float2(B_reg[0][dbg_stage][0].bf162[0]);
            //     float scale_f = Dtype::num2float(B_scale_reg[0][dbg_stage]);
            //     printf("[W4A16 DBG stage1] warp=%d warp_k=%d lane=%d row=%d col=%d "
            //            "A_bits=0x%04x A=%f Braw0=0x%08x scale=%f B=(%f,%f)\n",
            //            warp_id, warp_k_id, lane_id, row_id, col_id,
            //            static_cast<unsigned>(a_bits), a_f,
            //            B_int_reg[0][dbg_stage].uint_array[0], scale_f,
            //            b_f2.x, b_f2.y);
            // }
#endif

            #pragma unroll
            for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
                #pragma unroll
                for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                    #pragma unroll
                    for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                        C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile] = mmac<Element, float>(
                            vec4_Element<Element>{ 
                                A_reg[m_tile][(i+ii-1)%STAGE].input_half[k_tile*8+0],
                                A_reg[m_tile][(i+ii-1)%STAGE].input_half[k_tile*8+4],
                                A_reg[m_tile][(i+ii-1)%STAGE].input_half[k_tile*8+1],
                                A_reg[m_tile][(i+ii-1)%STAGE].input_half[k_tile*8+5]
                            }, 
                            vec4_Element<Element>{
                                B_reg[n_tile][(i+ii-1)%STAGE][k_tile].vec2_i16[0][0],
                                B_reg[n_tile][(i+ii-1)%STAGE][k_tile].vec2_i16[0][1],
                                B_reg[n_tile][(i+ii-1)%STAGE][k_tile].vec2_i16[1][0],
                                B_reg[n_tile][(i+ii-1)%STAGE][k_tile].vec2_i16[1][1]
                            }, 
                            C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile]
                        ); 

                        C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile] = mmac<Element, float>(
                            vec4_Element<Element>{ 
                                A_reg[m_tile][(i+ii-1)%STAGE].input_half[k_tile*8+2],
                                A_reg[m_tile][(i+ii-1)%STAGE].input_half[k_tile*8+6],
                                A_reg[m_tile][(i+ii-1)%STAGE].input_half[k_tile*8+3],
                                A_reg[m_tile][(i+ii-1)%STAGE].input_half[k_tile*8+7]
                            }, 
                            vec4_Element<Element>{
                                B_reg[n_tile][(i+ii-1)%STAGE][k_tile].vec2_i16[2][0],
                                B_reg[n_tile][(i+ii-1)%STAGE][k_tile].vec2_i16[2][1],
                                B_reg[n_tile][(i+ii-1)%STAGE][k_tile].vec2_i16[3][0],
                                B_reg[n_tile][(i+ii-1)%STAGE][k_tile].vec2_i16[3][1]
                            }, 
                            C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile]
                        );  
                    }
                }
            }
        }

        // warp间的规约 
        if constexpr (warp_k_num > 1){
            constexpr int pading_n = WARP_N + 1;

            if(warp_k_id > 0){ //0和1 只需要 warpk_id为1去拷贝数据
                #pragma unroll
                for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
                    #pragma unroll
                    for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){                  
                        *(floatx4*)(&out_smem_w4a16[(m_tile * MFMA_M + row_id) * pading_n  + n_tile * 16 + col_id * 4 + (warp_k_id-1 +  warp_n_id * (warp_k_num-1))  * pading_n * 16])  = C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile];
                    }
                }
            }

            __syncthreads();

            if(warp_k_id == 0){
                #pragma unroll
                for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
                    #pragma unroll
                    for(int n_tile = 0; n_tile < WARP_N / MFMA_N; n_tile++){
                        #pragma unroll
                        for(int k_tile = 0; k_tile < warp_k_num - 1; k_tile++){
                            floatx4 temp = *(floatx4*)(&out_smem_w4a16[(m_tile * MFMA_M + row_id) * pading_n  + n_tile * 16 + col_id * 4 + (k_tile +  warp_n_id * (warp_k_num-1))  * pading_n * 16]);
                            // floatx4 temp = {1, 1, 1, 1};
                            #pragma unroll
                            for(int i = 0; i < 4; ++i){
                                C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile][i] += temp[i];
                                // C_reg[0][m_tile*(WARP_N/MFMA_N) + n_tile][i] = 1.0f;
                            }
                        }
                    }
                }
            }
        }
    }

    // ====================== 尾部输出逻辑 ======================
    // save output to lds 
    #if 1
    if(warp_k_id == 0 || warp_k_num == 1)
    {
        for(int min_tile_m = 0; min_tile_m < WARP_M / mfma_m; min_tile_m++){
            for(int min_tile_n = 0; min_tile_n < WARP_N / mfma_n; min_tile_n++){
                #pragma unroll
                for(int reg_id = 0; reg_id < 4; reg_id++){
                    int index = min_tile_m * mfma_m * BLOCK_SIZE_N + min_tile_n * mfma_n + warp_n_id * WARP_N + (lane_id & 15 ) * BLOCK_SIZE_N + reg_id * 4 + lane_id / 16 + (min_tile_m * mfma_m + (lane_id % 16) )/2 * 2/*padding*/;
                    output_lds[index] = Dtype::float2num(C_reg[0][min_tile_m * WARP_N/mfma_n + min_tile_n][reg_id]);  
                    // output_lds[index] = Dtype::float2num(1.0f);             
                }
            }
        }
    }
    
    __syncthreads();

    {
        // 最大化利用dwordx4 通用
        const int tid = threadIdx.x;
        constexpr int N_thread = BLOCK_SIZE_N / 8;  //N方向需要的线程数 使用dwordx4即8个bf16
        int m_idx = threadIdx.x / N_thread; 
        int n_idx = threadIdx.x % N_thread;  
        for(; m_idx < size_m; m_idx += (WARP_NUM*64) / N_thread) {
            *reinterpret_cast<vec_element_8<Element>*>(&g_output[m_idx * size_n + n_idx * 8]) = 
            *reinterpret_cast<vec_element_8<Element>*>(&output_lds[m_idx * BLOCK_SIZE_N + n_idx * 8 + m_idx/2 * 2/*padding*/]);
        } 
    }  
    #endif
  }

void masked_w4a16_gemm(
    const torch::Tensor &matrix_a,
    const torch::Tensor &matrix_b,
    const torch::Tensor &matrixb_scale,
    const torch::Tensor &actual_tokens,
    torch::Tensor &matrix_c,
    int64_t max_tokens,
    int64_t experts,
    bool b_overlap,
    const c10::optional<torch::Tensor> &signal)
{
  
    // // ====================== 完整的类型+形状打印 ======================
    // std::cout << "\n========================================" << std::endl;
    // std::cout << "[C++算子入口] 张量信息汇总" << std::endl;
    // std::cout << "========================================" << std::endl;

    // // 打印matrix_a（激活张量）
    // std::cout << "  matrix_a (激活):" << std::endl;
    // std::cout << "    类型: " << at::toString(matrix_a.scalar_type()) 
    //           << " (" << (matrix_a.scalar_type() == at::kHalf ? "float16" : 
    //                       matrix_a.scalar_type() == at::kBFloat16 ? "bfloat16" : "其他") << ")" << std::endl;
    // std::cout << "    形状: [";
    // for (int i = 0; i < matrix_a.dim(); ++i) {
    //     if (i > 0) std::cout << ", ";
    //     std::cout << matrix_a.size(i);
    // }
    // std::cout << "] (预期: [num_experts, max_tokens, K])" << std::endl;

    // // 打印matrix_b（权重张量）
    // std::cout << "  matrix_b (权重):" << std::endl;
    // std::cout << "    类型: " << at::toString(matrix_b.scalar_type()) << std::endl;
    // std::cout << "    形状: [";
    // for (int i = 0; i < matrix_b.dim(); ++i) {
    //     if (i > 0) std::cout << ", ";
    //     std::cout << matrix_b.size(i);
    // }
    // std::cout << "] (预期: [num_experts, N, K//8] uint32 或 [num_experts, N, K//2] uint8)" << std::endl;

    // // 打印matrixb_scale（权重scale张量）
    // std::cout << "  matrixb_scale (权重scale):" << std::endl;
    // std::cout << "    类型: " << at::toString(matrixb_scale.scalar_type()) << std::endl;
    // std::cout << "    形状: [";
    // for (int i = 0; i < matrixb_scale.dim(); ++i) {
    //     if (i > 0) std::cout << ", ";
    //     std::cout << matrixb_scale.size(i);
    // }
    // std::cout << "] (预期: [num_experts, N, K//32])" << std::endl;

    // // 打印matrix_c（输出张量）
    // std::cout << "  matrix_c (输出):" << std::endl;
    // std::cout << "    类型: " << at::toString(matrix_c.scalar_type()) << std::endl;
    // std::cout << "    形状: [";
    // for (int i = 0; i < matrix_c.dim(); ++i) {
    //     if (i > 0) std::cout << ", ";
    //     std::cout << matrix_c.size(i);
    // }
    // std::cout << "] (预期: [num_experts, max_tokens, N])" << std::endl;

    // // 打印其他关键参数
    // std::cout << "  其他参数:" << std::endl;
    // std::cout << "    max_tokens: " << max_tokens << std::endl;
    // std::cout << "    num_experts: " << experts << std::endl;
    // std::cout << "    b_overlap: " << (b_overlap ? "true" : "false") << std::endl;

    // // 类型一致性检查
    // std::cout << "  类型一致性检查: " 
    //           << (matrix_a.scalar_type() == matrixb_scale.scalar_type() && 
    //               matrix_a.scalar_type() == matrix_c.scalar_type() ? "✅ 全部一致" : "❌ 不一致") 
    //           << std::endl;
    // std::cout << "========================================" << std::endl;
    // // ======================================================================
  
    // check basic info 待添加
    TORCH_CHECK(
        matrix_a.scalar_type() == at::ScalarType::Half || matrix_a.scalar_type() == at::ScalarType::BFloat16,
        "low_latency_w4a16_gemm only supports float16 and bfloat16, got ", matrix_a.scalar_type()
    );
    TORCH_CHECK(
        matrix_a.scalar_type() == matrixb_scale.scalar_type(),
        "matrix_a and matrixb_scale must have the same dtype, got ", matrix_a.scalar_type(), " vs ", matrixb_scale.scalar_type()
    );
    TORCH_CHECK(
        matrix_a.scalar_type() == matrix_c.scalar_type(),
        "matrix_a and matrix_c must have the same dtype, got ", matrix_a.scalar_type(), " vs ", matrix_c.scalar_type()
    );

  // get device ptr

    int32_t *d_signal = nullptr;
    if (b_overlap)
    {
        TORCH_CHECK(signal.has_value(), "tensor signal empty");
        d_signal = reinterpret_cast<int32_t *>(signal.value().data_ptr());
    }
    const uint32_t* matrixB = (uint32_t*)matrix_b.data_ptr<uint32_t>();
    const int32_t *actual_M = reinterpret_cast<const int32_t *>(actual_tokens.data_ptr());
    const int lds_size = 64*1024;//max(BLOCK_SIZE_M * BLOCK_SIZE_N * 2, BLOCK_SIZE_M * BLOCK_SIZE_N * 2);
    const int shared_mem_size = lds_size;

    const int size_m = max_tokens; //matrix_a.size(0) = max_tokens
    int32_t size_n = matrix_c.size(2);
    int32_t size_k = matrix_a.size(2);
    const int32_t num_expert = experts;
    constexpr int32_t NUM_WARPS = 4;
    constexpr int32_t WARP_SIZE = 64;
    dim3 block(NUM_WARPS * WARP_SIZE, 1, 1);
    dim3 grid(DIVIDE(size_n, 16), 1, num_expert);
    const hipStream_t stream = at::cuda::getCurrentHIPStream();

    
    auto launch_kernel = [&](auto dummy) {
        using T = decltype(dummy);
        T* matrixA = reinterpret_cast<T*>(matrix_a.data_ptr());
        T* matrixB_scale = reinterpret_cast<T*>(matrixb_scale.data_ptr());
        T* d_MatrixC = reinterpret_cast<T*>(matrix_c.data_ptr());

        // tempalte第五个参数WARP_M = max_len ，kernel内部WARP_M替换为actual_M[blockIdx.z]性能最佳
        MOE_W4A16__DECODE<T, NUM_WARPS, 16, 512, 16, 16, 128, 2>
            <<<grid, block, shared_mem_size, stream>>>(matrixA, matrixB, d_MatrixC, matrixB_scale, actual_M, size_n, size_k, d_signal);
    };

    // 类型分发
    if (matrix_a.scalar_type() == at::ScalarType::Half) {
        launch_kernel(half{});
    } else { // 前面已经检查过，这里只能是 BFloat16
        launch_kernel(__hip_bfloat16{});
    }
}
