#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "hip/hip_bf16.h"
#include <torch/all.h>
#include <ATen/hip/HIPContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_hcc.h>
#include <vector>
#include <cstdlib>

#include "hip_common.h"
#include "m_grouped_gemm_nt_masked.h"
#include "aiter_w4a8/w4a8_intrinsics.h"
#include "m_grouped_gemm_config.h"
#define DEBUG 0

using half_t = __half;
using bhalf_t = __hip_bfloat16;

#define DIVIDE(x, size) (((x) + (size) - 1) / (size))

#define DG_HIP_CHECK(call)                                                   \
  do {                                                                       \
    hipError_t err = (call);                                                  \
    TORCH_CHECK(                                                              \
        err == hipSuccess, #call " failed: ", hipGetErrorString(err));       \
  } while (0)


template <typename T>
struct HipFunctionArgs {
  uint32_t num_MBlocks;
  uint32_t num_NBlocks;
  T* ptr_C;
  const int32_t* ptr_A;
  const int8_t* ptr_B;
  float* ptr_A_scale;
  float* ptr_B_scale;

  const int32_t* masked_m;
  uint32_t experts_num;
  uint32_t size_m;
  uint32_t size_n;
  uint32_t size_k;
  uint32_t stride_ase;
  uint32_t stride_asm;
  uint32_t stride_ask;
  uint32_t stride_bse;
  uint32_t stride_bsn;
  uint32_t stride_bsk;
  uint32_t numFullBlocks;
  uint32_t wgmRemainder1;
  uint32_t magicNumberWgmRemainder1;
  void *debugBuffer;
};

template <typename T, typename T_hidden = bhalf_t>
struct GemmParams_w4a8 {
    GemmParams_w4a8(const T* ptr_A,
               const T* ptr_B0,
               T_hidden* ptr_C,
               float* ptr_A_scale,
               float* ptr_B_scale,
               const float* topk_weights,
               const int32_t* sorted_token_ids,
               const int32_t* expert_ids,
               const int32_t num_tokens_post_pad,
               const int32_t* num_tokens_post_pad_ptr,
               uint32_t size_m,
               uint32_t size_n, 
               uint32_t size_k, 
               uint32_t stride_asm,
               uint32_t stride_ask,
               uint32_t stride_bse,
               uint32_t stride_bsn, 
               uint32_t stride_bsk,
               uint32_t sorted_token_lens,
               uint32_t top_k,
               uint32_t real_topk,
               bool is_marlin
            )
        : ptr_A(ptr_A),
          ptr_B0(ptr_B0),
          ptr_C(ptr_C),
          ptr_A_scale(ptr_A_scale),
          ptr_B_scale(ptr_B_scale),
          topk_weights(topk_weights),
          sorted_token_ids(sorted_token_ids),
          expert_ids(expert_ids),
          num_tokens_post_pad(num_tokens_post_pad),
          num_tokens_post_pad_ptr(num_tokens_post_pad_ptr),
          size_m(size_m),
          size_n(size_n),
          size_k(size_k),
          stride_asm(stride_asm),
          stride_ask(stride_ask),
          stride_bse(stride_bse),
          stride_bsn(stride_bsn),
          stride_bsk(stride_bsk),
          sorted_token_lens(sorted_token_lens),
          top_k(top_k),
          real_topk(real_topk),
          is_marlin(is_marlin)
         {}

    const T* ptr_A;
    const T* ptr_B0;
    T_hidden* ptr_C;
    float* ptr_A_scale;
    float* ptr_B_scale;
    const float* topk_weights;
    const int32_t* sorted_token_ids;
    const int32_t* expert_ids;
    const int32_t num_tokens_post_pad;
    const int32_t* num_tokens_post_pad_ptr;
    uint32_t size_m;
    uint32_t size_n;
    uint32_t size_k;
    uint32_t stride_asm;
    uint32_t stride_ask;
    uint32_t stride_bse;
    uint32_t stride_bsn;
    uint32_t stride_bsk;
    uint32_t sorted_token_lens;
    uint32_t top_k;
    uint32_t real_topk;
    bool is_marlin;
};

template<int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, int STAGES, typename T,typename T_hidden>
void launch_moe_w4a8_first_stage_prefill(const GemmParams_w4a8<T,T_hidden>& params);

template<int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, int STAGES, typename T,typename T_hidden, int N_LOOP_NUM = 4>
void launch_moe_w4a8_first_stage_prefill_masked_direct(const GemmParams_w4a8<T,T_hidden>& params);

template<bool Is_store_A, 
    int A_prefetch_level, 
    int B_prefetch_level, 
    int WARP_NUM,
    int BLOCK_M, 
    int BLOCK_N, 
    int BLOCK_K, 
    int WARP_M,  
    int WARP_N,  
    int WARP_K,  
    int STAGE,  
    int GROUP_N,
    int GROUP_K,
    int SIZE_K,
    typename Element, 
    typename ElementAccum = int32_t,
    int N_LOOP_NUM = 4>                                                                                                            
__forceinline__ __device__ void  gemm_nt_marlin_prefill_w4a8(
    const Element* input_ptr, 
    const Element* weight_ptr, 
    Element* A_lds,
    Element* B_lds,
    float* input_scale_ptr,
    float* weight_scale_ptr,
    int max_n_len_offset, 
    union_vec_opt<Element,WARP_K/4> A_reg[][STAGE],
    union_vec_opt<Element,WARP_K/4> B_reg[][2][STAGE],
    intx4 C_reg[][(WARP_M/16)*(WARP_N/16)],
    int warp_id, 
    int seqlen_A_stride,
    int seqlen_B_stride,
    int scale_A_stride_m,
    int scale_A_stride_k,
    int scale_B_stride_e,
    int scale_B_stride_n,
    int scale_B_stride_k,
    int top_k,
    const int32_t* sorted_token_ids_offset,
    int sorted_token_lens,
    const int32_t expert_id,
    const int bidx,
    uint32_t real_topk

    ) {

        constexpr int n_loop_num = N_LOOP_NUM;
        
    const int size_k = (SIZE_K == 0) ? seqlen_A_stride : SIZE_K;
    const int k_loop_count = size_k / 128;

    int lane_id = threadIdx.x & 63;
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;
    constexpr int MFMA_M = 16;
    constexpr int MFMA_N = 16;
    constexpr int MFMA_K = 32;
    constexpr int READ_K = 64;
    constexpr int warp_k_num = BLOCK_K / WARP_K;
    constexpr int warp_n_num = BLOCK_N / WARP_N;
    int warp_k_id = warp_id % warp_k_num;
    int warp_n_id = warp_id / warp_k_num;

    const int size_n = scale_B_stride_e;

    const int stage_offset = warp_k_num * WARP_K;
    const int stage_offset_b = warp_k_num * (WARP_K / 2 ) * size_n;
    const int lds_stage_offset = WARP_M * WARP_K;

    int g_row_A[WARP_M / MFMA_M];
    int g_row_B[WARP_N / MFMA_N];

    auto g_input = tcp_cache_swizzle_func_b8<128, Element>(input_ptr);

    int32_t sorted_token_ids_element[WARP_M / MFMA_M];

            
            

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        int s_index = (warp_n_id  * (WARP_N / 32)  + n_tile ) * 32 * 32;
        int index = s_index + row_id  * 2 * 8  + col_id * 32 * 8;

            g_row_B[n_tile ] = index ;

    }

    int A_index = warp_id;
    

    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){

           

            int s_offset = bidx * BLOCK_M + m_tile * MFMA_M + A_index*4;
            if (sorted_token_ids_offset == nullptr) {
                int row = std::min(s_offset + col_id, max_n_len_offset - 1);
                sorted_token_ids_element[m_tile] = row;
                g_row_A[m_tile] = (expert_id * max_n_len_offset + row) * size_k + row_id * 4;
            } else {
                sorted_token_ids_element[m_tile] = sorted_token_ids_offset[std::min( s_offset +   col_id , int(sorted_token_lens - 1))];
                g_row_A[m_tile] = (std::min(sorted_token_ids_element[m_tile] / top_k ,  max_n_len_offset - 1))  * size_k + row_id * 4 ;
            }
            

    }

    int kloop = 0;
    int k_start = warp_k_id * (WARP_K ) + kloop * (128);
    
    int i =0;

    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                inline_buffer_load_dword_lds( A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K ) / 4 +  (0) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4 , (g_row_A[m_tile] )/4);
            

        }
    }
    

    i = 1;

    
    k_start += stage_offset;

    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                inline_buffer_load_dword_lds(  A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K) / 4 +  (1) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4, (g_row_A[m_tile] )/4);

        }
    }

for(kloop  ;kloop < k_loop_count ;kloop++){

    int k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (128 / 2) * size_n;
    

    
    

    
    

        

        

    

    

   

    

    
    union {
        vec<int, 4> v;
        uint32_t i[4];
    } weight_reg_tmp[ WARP_N / 32][2][STAGE];
    

if constexpr (STAGE == 2){

const Element* cur_weight_ptr = weight_ptr ;

int i =0;        
int stage_b_flag =0;
int n_loop =0;

__builtin_amdgcn_sched_barrier(0);
#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ] );
        
        }

}

__builtin_amdgcn_sched_barrier(0);

i = 1;

k_start_b += stage_offset_b;

      
__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b, g_row_B[n_tile ]   );
            
        }

}
__builtin_amdgcn_sched_barrier(0);

vmcnt_wait(2 *( WARP_N / 32 ) );

    #pragma unroll
    for(int i =0;i<2;i++){
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 
                int s_index = m_tile * (16) * 64 + + (i) * WARP_M / 16 * (16) * WARP_K;
                A_reg[m_tile][i].int4_array[k_tile] = *( vec<Element, 16> *) (&A_lds[ s_index + row_id * 64 + col_id * 16      ]);

            }
        } 
    }

k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (WARP_K * 2 / 2) * size_n;

n_loop ++;

for(n_loop;n_loop < n_loop_num;n_loop++)
{

stage_b_flag ^= 1;
cur_weight_ptr  +=   BLOCK_N * 32;
int i =0;

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ]);
        

        }

}
__builtin_amdgcn_sched_barrier(0);

i = 1;

k_start_b += stage_offset_b;
        
__builtin_amdgcn_sched_barrier(0);
#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        buffer_load_reg_dwordx4_w4a8(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ] );
        
        }

}
__builtin_amdgcn_sched_barrier(0);

   

__builtin_amdgcn_sched_barrier(0);
vmcnt_only_wait( 3* ( WARP_N / 32 ));

    
n_loop--;
i = 0;
stage_b_flag ^= 1;

__builtin_amdgcn_sched_barrier(0);

__builtin_amdgcn_sched_barrier(0);

    

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll 
for(int m_tile = 0; m_tile <  WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                       
                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                            *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                            *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                            C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);  
            }
        }
    }
}

__builtin_amdgcn_sched_barrier(0);

vmcnt_only_wait( 2* ( WARP_N / 32 ));

i = 1;

__builtin_amdgcn_sched_barrier(0);

    

            

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                
                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                            *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                            *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                            C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);  
            }
        }
    }
}

    
__builtin_amdgcn_sched_barrier(0);
stage_b_flag ^= 1;
n_loop ++;

k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (WARP_K * 2 / 2) * size_n;
   
}

    n_loop--;   
    if(kloop <  k_loop_count - 1 ) {

        kloop++;
        k_start = warp_k_id * (WARP_K ) + kloop * (128);

        i =0;

        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                    inline_buffer_load_dword_lds( A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K ) / 4 +  (0) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4 , (g_row_A[m_tile] )/4);
                    

            }
        }
        

        i = 1;

        
        k_start += stage_offset;

        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                    inline_buffer_load_dword_lds(  A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K) / 4 +  (1) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4, (g_row_A[m_tile] )/4);

            }
        }
        kloop --;
    }
    
    

    vmcnt_only_wait(  ( WARP_N / 32 ) + (2 * (WARP_M / MFMA_M) * (WARP_K / READ_K)) );

if(kloop == k_loop_count - 1 ){
    vmcnt_wait(  ( WARP_N / 32 ) );
}

i = 0;

__builtin_amdgcn_sched_barrier(0);

    

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
            
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                            *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                            *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                            C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);  
            }
        }
    }
}

__builtin_amdgcn_sched_barrier(0);

    vmcnt_wait(2 * (WARP_M / MFMA_M) * (WARP_K / READ_K));

    if(kloop == k_loop_count - 1 ){
        vmcnt_wait(  0 );
    }
    

i = 1;

__builtin_amdgcn_sched_barrier(0);

    

            
     
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){

                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;

            }  
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
        }
    }

  

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                            *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]), 
                            *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]), 
                            C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);  
            }
        }
    }
}
__builtin_amdgcn_sched_barrier(0);

__builtin_amdgcn_sched_barrier(0);

    }
else if constexpr (STAGE == 1){
;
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
  int GROUP_N,
  int GROUP_K,
  int STAGES,
  bool mul_topk_weight,
  int N_LOOP_NUM = 4>
__global__ void __launch_bounds__(512,1) MOE_W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_PREFILL_UP(
  const Element* __restrict__ input,
  const Element* __restrict__ qweight,
  scalar_t* __restrict__ output,
  float* __restrict__ input_scale,
  float* __restrict__ weight_scale,
  const float* __restrict__ topk_weights,
  const int32_t*  sorted_token_ids,
  const int32_t* __restrict__ expert_ids,
  const int32_t* __restrict__ num_tokens_post_pad,
  uint32_t size_m,
  uint32_t size_n, 
  uint32_t size_k, 
  uint32_t stride_asm,
  uint32_t stride_ask,
  uint32_t stride_bse,
  uint32_t stride_bsn, 
  uint32_t stride_bsk,
  uint32_t sorted_token_lens,
  uint32_t top_k,
  uint32_t real_topk 
) {

  const int bidx = blockIdx.z;
  const int bidy = blockIdx.y;
  const int bidz = blockIdx.x;
  const bool direct_masked = sorted_token_ids == nullptr;
  const int32_t* masked_m = expert_ids;
  const int direct_blocks_per_expert = sorted_token_lens;
  const int blocks_per_expert = direct_masked ? direct_blocks_per_expert : 0;
  const int expert_id = direct_masked ? (bidx / blocks_per_expert) : expert_ids[bidx];
  const int block_in_expert = direct_masked ? (bidx - expert_id * blocks_per_expert) : bidx;
  const int block_m_base = direct_masked ? block_in_expert * BLOCK_SIZE_M : 0;
  const int valid_m = direct_masked ? masked_m[expert_id] : 0;

  if (direct_masked) {
    if (block_m_base >= valid_m) return;
  } else {
    if (sorted_token_ids[bidx * BLOCK_SIZE_M] >= size_m*top_k || bidx * BLOCK_SIZE_M >= num_tokens_post_pad[0]) return;
  }

  const uint32_t input_offset = bidz * BLOCK_SIZE_K;
  const int32_t delta_bidx = bidx ;

   

  const uint64_t expert_offset = ((uint64_t)size_n) * size_k / 2* expert_id;
  

  auto g_input = input  ;
  auto g_input_scale = input_scale;

  constexpr int mfma_m = 16;
  constexpr int mfma_n = 16;
  constexpr int mfma_k = 32;

  int warp_id_vec = threadIdx.x / 64;
  int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
  int lane_id = threadIdx.x & 63;
  int row_id = lane_id % 16;
  int col_id = lane_id / 16;
  const int warp_n_num = BLOCK_SIZE_N / WARP_N;
  const int warp_k_num = BLOCK_SIZE_K / WARP_K;
  int warp_k_id = warp_id % warp_k_num;
  int warp_n_id = warp_id / warp_k_num;
  extern __shared__ Element smem[];
  Element* input_lds = (Element*)&(smem);
  Element* qweight_lds = input_lds;
  scalar_t* output_lds = reinterpret_cast<scalar_t*>(&(smem));

  float* b_scale_lds = (float*)&(smem);

  union_vec_opt<Element, WARP_K / 4> A_reg[WARP_M / mfma_m][STAGES]; 
  union_vec_opt<Element, WARP_K / 4> B_reg[WARP_N / mfma_n][2][STAGES];

  float weight_dot_a_scale[WARP_M / mfma_m][4];

  

  

  #pragma unroll
  for(int idx = 0; idx < WARP_M / mfma_m; idx++){
    for(int i = 0 ;i< 4;i++){
      int row = block_m_base + idx * mfma_m + col_id + i * 4;
      int32_t sorted_token_ids_element = direct_masked ? row : sorted_token_ids[std::min(bidx * BLOCK_SIZE_M+ idx * mfma_m + col_id + i * 4, int(sorted_token_lens - 1))];

      int token_index_safe = direct_masked ? std::min(row, valid_m - 1) : std::min((uint32_t)sorted_token_ids_element, (size_m  - 1) * top_k);
      float input_scale_value = direct_masked ? *(input_scale + (expert_id * size_m + token_index_safe) * stride_asm) : *(input_scale + (token_index_safe / top_k) * stride_asm);
      weight_dot_a_scale[idx][i] =   input_scale_value;
  
    }
  }

  

  constexpr  int  n_loop_num = N_LOOP_NUM;

  const uint64_t qweight_offset = expert_offset + bidy * 32 * BLOCK_SIZE_N * n_loop_num  ;
  const uint32_t output_offset = bidy * BLOCK_SIZE_N * n_loop_num ;

  const uint64_t weight_scale_offset = stride_bse  * expert_id + bidy * BLOCK_SIZE_N * n_loop_num ;
  scalar_t* g_output;
  g_output = direct_masked ? output + expert_id * size_m * size_n + output_offset : output + output_offset;

  if(expert_id == -1){
    const int tid = threadIdx.x;
    constexpr int N_thread = BLOCK_SIZE_N / 8;
    vec_element_8<scalar_t> zero_element_8;
    

    #pragma unroll
    for(int i = 0; i < 8; ++i)
      zero_element_8.data[i] = 0;

    int m_idx = threadIdx.x / N_thread; 
    int n_idx = threadIdx.x % N_thread;  
    for(; m_idx < BLOCK_SIZE_M; m_idx += (WARP_NUM*64) / N_thread) {
      const int32_t sorted_token_ids_element = sorted_token_ids[std::min(bidx * BLOCK_SIZE_M + m_idx, int(sorted_token_lens - 1))] ;
      const int32_t token_ids = sorted_token_ids_element & 0x00FFFFFF;
      const int32_t topk_ids   = sorted_token_ids_element & 0xFF000000;
      int token_index = token_ids * real_topk  + topk_ids;
      
      if(topk_ids < real_topk ) {
        *reinterpret_cast<vec_element_8<scalar_t>*>(&g_output[(token_index) * size_n + n_idx * 8]) = zero_element_8;
      }
    } 
    return;
  } 

constexpr int store_size = WARP_M  / 4;
  int token_index_store[store_size];
  int tok_ids_store[store_size];
  int32_t sorted_token_ids_element_store[store_size];

  {

  for(int min_tile_m = 0 ; min_tile_m < WARP_M / mfma_m; min_tile_m ++){
  for(int i = 0; i < 4 ; i++){
    int m_idx = min_tile_m * 16 + i * 4 + col_id ;
    int it =  m_idx / 4;

    sorted_token_ids_element_store[it] = direct_masked ? (block_m_base + m_idx) : sorted_token_ids[bidx * BLOCK_SIZE_M+m_idx];

  }
  }
  }

  

  auto g_qweight = qweight + qweight_offset;
  auto g_weight_scale = weight_scale + weight_scale_offset;
  float *b_scale_ptr = weight_scale + weight_scale_offset + warp_n_id*WARP_N;

  float b_scale[n_loop_num][(WARP_N / mfma_n) ];

  {
    #pragma unroll
    for(int n_loop=0;n_loop < n_loop_num;n_loop++){

      #pragma unroll
      for(int min_tile_n = 0; min_tile_n < WARP_N / 32; min_tile_n++){
        for(int i = 0 ;i < 32 / mfma_n ;i++){
        

        

            b_scale[n_loop][min_tile_n * 2 + i ] = b_scale_ptr[BLOCK_SIZE_N* n_loop +min_tile_n * 32 + i  +  row_id *  2];
            
        
        }
      }
    }

  }
    
   

  

    
    intx4 C_reg[n_loop_num][(WARP_M/16)*(WARP_N/16)] = {0,0,0,0};
    __builtin_amdgcn_sched_barrier(0);
      

      constexpr int SIZE_K = 0;
      gemm_nt_marlin_prefill_w4a8<false, 0, 0, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES, GROUP_N, GROUP_K, SIZE_K, Element, scalar_t, N_LOOP_NUM>
      (g_input, g_qweight, input_lds, qweight_lds, g_input_scale, g_weight_scale, size_m, A_reg, B_reg, C_reg, warp_id, size_k, size_k, stride_asm, stride_ask, stride_bse, stride_bsn, stride_bsk, top_k, sorted_token_ids, sorted_token_lens, expert_id, block_in_expert, real_topk);
    __builtin_amdgcn_sched_barrier(0);
    

    

  

    const bool full_direct_block = direct_masked && (block_m_base + BLOCK_SIZE_M <= valid_m);

    #pragma unroll
    for(int n_loop=0;n_loop < n_loop_num;n_loop++){
      #pragma unroll
      for(int min_tile_m =0 ; min_tile_m < (WARP_M / mfma_m) ; min_tile_m ++){
        
          
          #pragma unroll
          for(int min_tile_n = 0; min_tile_n < (WARP_N / 32) ; min_tile_n ++ ){
              int index =  row_id * 2 + min_tile_n * 32   + warp_id * WARP_N + BLOCK_SIZE_N* n_loop;
              const int tile_idx = min_tile_m * (WARP_N / mfma_n) + min_tile_n * 2;
              if (full_direct_block) {
                #pragma unroll
                for(int reg_id =0; reg_id < 4 ; reg_id ++){
                  int it = (min_tile_m * 16 + reg_id * 4 + col_id) / 4;
                  scalar_t store_pair[2];
                  #pragma unroll
                  for (int pair_id = 0; pair_id < 2; pair_id++) {
                    const int acc = C_reg[n_loop][tile_idx + pair_id][reg_id] / 16;
                    const float scaled = static_cast<float>(acc) *
                                         weight_dot_a_scale[min_tile_m][reg_id] *
                                         b_scale[n_loop][min_tile_n * 2 + pair_id];
                    store_pair[pair_id] = b32_to_b16<scalar_t>(scaled);
                  }
                  *(vec_element_2<scalar_t>*)(&g_output[sorted_token_ids_element_store[it] * size_n + index]) =
                      *(vec_element_2<scalar_t>*)(&store_pair[0]);
                }
              } else {
                #pragma unroll
                for(int reg_id =0; reg_id < 4 ; reg_id ++){
                  int it = (min_tile_m * 16 + reg_id * 4 + col_id) / 4;
                  bool valid_store = direct_masked ? (sorted_token_ids_element_store[it] < valid_m) : (sorted_token_ids_element_store[it] < size_m * top_k);
                  if(valid_store){
                    scalar_t store_pair[2];
                    #pragma unroll
                    for (int pair_id = 0; pair_id < 2; pair_id++) {
                      const int acc = C_reg[n_loop][tile_idx + pair_id][reg_id] / 16;
                      const float scaled = static_cast<float>(acc) *
                                           weight_dot_a_scale[min_tile_m][reg_id] *
                                           b_scale[n_loop][min_tile_n * 2 + pair_id];
                      store_pair[pair_id] = b32_to_b16<scalar_t>(scaled);
                    }
                    *(vec_element_2<scalar_t>*)(&g_output[sorted_token_ids_element_store[it] * size_n + index]) =
                        *(vec_element_2<scalar_t>*)(&store_pair[0]);
                  }
                }
              }
          }
          
              
            

      }

    }

}

template<int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, int STAGES, typename T, typename T_hidden>
void launch_moe_w4a8_first_stage_prefill(const  GemmParams_w4a8<T,T_hidden>& params) {

    const int WARP_NUM = (BLOCK_SIZE_N / WARP_N) * (BLOCK_SIZE_K / WARP_K);
    const bool mul_topk_weight = true;
    constexpr int GROUP_N = 1;
    constexpr int GROUP_K = 1;
    dim3 blockDim, gridDim;
    blockDim.x = WARP_NUM*64;
    blockDim.y = 1;
    blockDim.z = 1;

    constexpr int n_loop_num = 4;
    gridDim.z =std::min(params.size_m * params.top_k, DIVIDE( params.sorted_token_lens, BLOCK_SIZE_M)) ;

    gridDim.y = DIVIDE(params.size_n, BLOCK_SIZE_N * n_loop_num);

    gridDim.x = 1;

    const int lds_size =  BLOCK_SIZE_M * WARP_K * 2 ;

    

    const int shared_mem_size = lds_size;
    const hipStream_t stream = at::cuda::getCurrentHIPStream();

    MOE_W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_PREFILL_UP<T_hidden,char, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K,
    GROUP_N, GROUP_K, STAGES, mul_topk_weight><<<gridDim, blockDim, shared_mem_size, stream>>>(
    params.ptr_A,
    params.ptr_B0,
    params.ptr_C,
    params.ptr_A_scale,
    params.ptr_B_scale,
    params.topk_weights,
    params.sorted_token_ids,
    params.expert_ids,
    params.num_tokens_post_pad_ptr,
    params.size_m,
    params.size_n,
    params.size_k,
    params.stride_asm,
    params.stride_ask,
    params.stride_bse,
    params.stride_bsn,
    params.stride_bsk,
    params.sorted_token_lens,
    params.top_k,
    params.real_topk);

}

template<int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, int STAGES, typename T, typename T_hidden, int N_LOOP_NUM>
void launch_moe_w4a8_first_stage_prefill_masked_direct(const GemmParams_w4a8<T,T_hidden>& params) {
    const int WARP_NUM = (BLOCK_SIZE_N / WARP_N) * (BLOCK_SIZE_K / WARP_K);
    const bool mul_topk_weight = true;
    constexpr int GROUP_N = 1;
    constexpr int GROUP_K = 1;
    constexpr int n_loop_num = N_LOOP_NUM;
    dim3 blockDim(WARP_NUM * 64, 1, 1);
    dim3 gridDim(1, DIVIDE(params.size_n, BLOCK_SIZE_N * n_loop_num), params.num_tokens_post_pad * params.sorted_token_lens);
    const int shared_mem_size = BLOCK_SIZE_M * WARP_K * 2;
    const hipStream_t stream = at::cuda::getCurrentHIPStream();

    MOE_W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_PREFILL_UP<T_hidden,char, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K,
    GROUP_N, GROUP_K, STAGES, mul_topk_weight, N_LOOP_NUM><<<gridDim, blockDim, shared_mem_size, stream>>>(
    params.ptr_A,
    params.ptr_B0,
    params.ptr_C,
    params.ptr_A_scale,
    params.ptr_B_scale,
    params.topk_weights,
    nullptr,
    params.expert_ids,
    nullptr,
    params.size_m,
    params.size_n,
    params.size_k,
    params.stride_asm,
    params.stride_ask,
    params.stride_bse,
    params.stride_bsn,
    params.stride_bsk,
    params.sorted_token_lens,
    params.top_k,
    params.real_topk);
}

#include "aiter_w4a8/w4a8_nwave_bm128_bn512.h"
#include "aiter_w4a8/w4a8_bk64_prefill.h"

namespace deepgemm {

constexpr int kAiterBlockM = 64;

__global__ void build_grouped_masked_topk1_metadata_kernel(
    const int32_t* __restrict__ masked_m,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_pad,
    int experts,
    int size_m,
    int blocks_per_expert) {
  const int block_id = blockIdx.x;
  const int e = block_id / blocks_per_expert;
  const int block_in_expert = block_id - e * blocks_per_expert;
  const int lane = threadIdx.x;
  const int row = block_in_expert * kAiterBlockM + lane;
  const int total_tokens = experts * size_m;
  const int base = block_id * kAiterBlockM;

  if (e < experts && lane < kAiterBlockM) {
    const int valid_m = masked_m[e];
    sorted_token_ids[base + lane] =
        row < valid_m ? e * size_m + row : total_tokens;
  }
  if (lane == 0) {
    expert_ids[block_id] = e < experts ? e : -1;
    if (block_id == 0) {
      num_tokens_post_pad[0] = experts * blocks_per_expert * kAiterBlockM;
    }
  }
}

template <typename scalar_t>
void launch_aiter_prefill(
    const torch::Tensor& input,
    const torch::Tensor& b_qweight,
    torch::Tensor& output,
    const torch::Tensor& a_scale,
    const torch::Tensor& b_scale,
    const torch::Tensor& masked_m,
    const torch::Tensor& sorted_token_ids,
    const torch::Tensor& expert_ids,
    const torch::Tensor& num_tokens_post_pad,
    bool direct_masked,
    bool use_nwave_bm128_bn512,
    bool use_bk64_n160,
    bool use_bk64_pipe,
    bool use_bk64_pipe_nloop1,
    bool use_bk64_n160_nloop1,
    bool use_bk64_n160_nloop2) {
  const int experts = input.size(0);
  const int size_m = input.size(1);
  const int size_k = input.size(2);
  const int size_n = output.size(2);
  const int flat_m = experts * size_m;

  GemmParams_w4a8<char, scalar_t> params(
      reinterpret_cast<const char*>(input.data_ptr<int8_t>()),
      reinterpret_cast<const char*>(b_qweight.data_ptr<int8_t>()),
      reinterpret_cast<scalar_t*>(output.data_ptr()),
      a_scale.data_ptr<float>(),
      b_scale.data_ptr<float>(),
      nullptr,
      direct_masked ? nullptr : sorted_token_ids.data_ptr<int32_t>(),
      direct_masked ? masked_m.data_ptr<int32_t>() : expert_ids.data_ptr<int32_t>(),
      direct_masked ? experts : 0,
      direct_masked ? nullptr : num_tokens_post_pad.data_ptr<int32_t>(),
      direct_masked ? size_m : flat_m,
      size_n,
      size_k,
      1,
      1,
      b_scale.stride(0),
      b_scale.stride(1),
      b_scale.stride(2),
      direct_masked ? DIVIDE(size_m, (use_bk64_n160 || use_bk64_pipe || use_bk64_pipe_nloop1 || use_bk64_n160_nloop1 || use_bk64_n160_nloop2) ? 128 : kAiterBlockM) : sorted_token_ids.numel(),
      1,
      1,
      true);

  if (direct_masked) {
    if (use_bk64_pipe) {
      launch_moe_w4a8_bk64_prefill_masked_direct<128, 128, 64, 128, 32, 64, char, scalar_t, 2>(params);
    } else if (use_bk64_pipe_nloop1) {
      launch_moe_w4a8_bk64_prefill_masked_direct<128, 128, 64, 128, 32, 64, char, scalar_t, 1>(params);
    } else if (use_bk64_n160_nloop1) {
      launch_moe_w4a8_first_stage_prefill_masked_direct<128, 128, 64, 128, 32, 64, 2, char, scalar_t, 1>(params);
    } else if (use_bk64_n160_nloop2) {
      launch_moe_w4a8_first_stage_prefill_masked_direct<128, 128, 64, 128, 32, 64, 2, char, scalar_t, 2>(params);
    } else if (use_bk64_n160) {
      launch_moe_w4a8_first_stage_prefill_masked_direct<128, 128, 64, 128, 32, 64, 2>(params);
    } else if (use_nwave_bm128_bn512) {
      launch_moe_w4a8_nwave_bm128_bn512_masked_direct(params);
    } else {
      launch_moe_w4a8_first_stage_prefill_masked_direct<64, 128, 64, 64, 32, 64, 2>(params);
    }
  } else {
    launch_moe_w4a8_first_stage_prefill<64, 128, 64, 64, 32, 64, 2>(params);
  }
}

void launch_m_grouped_w4a8_aiter_fastpath(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor masked_m) {
  const int experts = input.size(0);
  const int size_m = input.size(1);
  const bool direct_masked = std::getenv("DG_W4A8_COMPAT") == nullptr;
  const int blocks_per_expert = DIVIDE(size_m, kAiterBlockM);
  const int total_blocks = experts * blocks_per_expert;
  const bool use_nwave_bm128_bn512 =
      direct_masked && std::getenv("DG_W4A8_NWAVE_FORCE") != nullptr &&
      output.scalar_type() == at::ScalarType::BFloat16 &&
      output.size(2) % 512 == 0 &&
      (input.size(2) == 2048 || input.size(2) == 3072 ||
       input.size(2) == 4096 || input.size(2) == 6144 ||
       input.size(2) == 7168);
  const bool use_bk64_n160 =
      direct_masked && std::getenv("DG_W4A8_BK64_N160_FORCE") != nullptr &&
      output.size(2) % 512 == 0 &&
      (input.size(2) == 2048 || input.size(2) == 3072 ||
       input.size(2) == 4096 || input.size(2) == 6144 ||
       input.size(2) == 7168);
  const bool use_bk64_pipe =
      direct_masked && std::getenv("DG_W4A8_BK64_PIPE_FORCE") != nullptr &&
      output.size(2) % 256 == 0 &&
      (input.size(2) == 2048 || input.size(2) == 3072 ||
       input.size(2) == 4096 || input.size(2) == 6144 ||
       input.size(2) == 7168);
  const bool use_bk64_pipe_nloop1 =
      direct_masked && std::getenv("DG_W4A8_BK64_PIPE_NLOOP1_FORCE") != nullptr &&
      output.size(2) % 128 == 0 &&
      (input.size(2) == 2048 || input.size(2) == 3072 ||
       input.size(2) == 4096 || input.size(2) == 6144 ||
       input.size(2) == 7168);
  const bool use_bk64_n160_nloop1 =
      direct_masked && std::getenv("DG_W4A8_BK64_N160_NLOOP1_FORCE") != nullptr &&
      output.size(2) % 512 == 0 &&
      (input.size(2) == 2048 || input.size(2) == 3072 ||
       input.size(2) == 4096 || input.size(2) == 6144 ||
       input.size(2) == 7168);
  const bool use_bk64_n160_nloop2 =
      direct_masked && std::getenv("DG_W4A8_BK64_N160_NLOOP2_FORCE") != nullptr &&
      output.size(2) % 512 == 0 &&
      (input.size(2) == 2048 || input.size(2) == 3072 ||
       input.size(2) == 4096 || input.size(2) == 6144 ||
       input.size(2) == 7168);
  auto int_opts = masked_m.options().dtype(torch::kInt32);
  torch::Tensor sorted_token_ids;
  torch::Tensor expert_ids;
  torch::Tensor num_tokens_post_pad;

  const hipStream_t stream = at::cuda::getCurrentHIPStream();
  if (!direct_masked) {
    sorted_token_ids = torch::empty({total_blocks * kAiterBlockM}, int_opts);
    expert_ids = torch::empty({total_blocks}, int_opts);
    num_tokens_post_pad = torch::empty({1}, int_opts);
    build_grouped_masked_topk1_metadata_kernel<<<
        dim3(total_blocks), dim3(kAiterBlockM), 0, stream>>>(
        masked_m.data_ptr<int32_t>(),
        sorted_token_ids.data_ptr<int32_t>(),
        expert_ids.data_ptr<int32_t>(),
        num_tokens_post_pad.data_ptr<int32_t>(),
        experts,
        size_m,
        blocks_per_expert);
    DG_HIP_CHECK(hipGetLastError());
  }

  const size_t output_bytes = output.numel() * output.element_size();
  DG_HIP_CHECK(hipMemsetAsync(output.data_ptr(), 0, output_bytes, stream));

  if (output.scalar_type() == at::ScalarType::BFloat16) {
    launch_aiter_prefill<bhalf_t>(
        input, b_qweight, output, a_scale, b_scale, masked_m,
        sorted_token_ids, expert_ids, num_tokens_post_pad, direct_masked,
        use_nwave_bm128_bn512, use_bk64_n160, use_bk64_pipe, use_bk64_pipe_nloop1, use_bk64_n160_nloop1,
        use_bk64_n160_nloop2);
  } else if (output.scalar_type() == at::ScalarType::Half) {
    launch_aiter_prefill<half_t>(
        input, b_qweight, output, a_scale, b_scale, masked_m,
        sorted_token_ids, expert_ids, num_tokens_post_pad, direct_masked,
        use_nwave_bm128_bn512, use_bk64_n160, use_bk64_pipe, use_bk64_pipe_nloop1, use_bk64_n160_nloop1,
        use_bk64_n160_nloop2);
  } else {
    TORCH_CHECK(false, "AITER W4A8 fastpath supports fp16/bf16 output only");
  }
  DG_HIP_CHECK(hipGetLastError());
}

__device__ __forceinline__ int8_t unpack_w4a8_marlin2_weight(
    const int32_t* __restrict__ packed,
    int expert,
    int n,
    int k,
    int size_n,
    int size_k) {
  const int k64 = k >> 6;
  const int k_in64 = k & 63;
  const int k4 = k_in64 >> 4;
  const int k16 = k_in64 & 15;
  const int n16 = n >> 4;
  const int n_in16 = n & 15;
  const int pack = k16 >> 3;
  const int lane = k16 & 7;

  int packed_lane;
  switch (lane) {
    case 0: packed_lane = 0; break;
    case 1: packed_lane = 2; break;
    case 2: packed_lane = 4; break;
    case 3: packed_lane = 6; break;
    case 4: packed_lane = 1; break;
    case 5: packed_lane = 3; break;
    case 6: packed_lane = 5; break;
    default: packed_lane = 7; break;
  }

  const int k64_tiles = size_k >> 6;
  const int n16_tiles = size_n >> 4;
  int64_t offset = static_cast<int64_t>(expert);
  offset = offset * k64_tiles + k64;
  offset = offset * n16_tiles + n16;
  offset = offset * 4 + k4;
  offset = offset * 16 + n_in16;
  offset = offset * 2 + pack;
  const uint32_t word = static_cast<uint32_t>(packed[offset]);
  const uint32_t nibble = (word >> (4 * packed_lane)) & 0xFu;
  return static_cast<int8_t>(static_cast<uint8_t>(nibble << 4));
}

template <typename scalar_t>
__global__ void m_grouped_w4a8_masked_reference_kernel(
    const int8_t* __restrict__ input,
    const int32_t* __restrict__ packed_weight,
    scalar_t* __restrict__ output,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const int32_t* __restrict__ masked_m,
    int experts,
    int size_m,
    int size_n,
    int size_k,
    int64_t input_stride_e,
    int64_t input_stride_m,
    int64_t output_stride_e,
    int64_t output_stride_m,
    int64_t a_scale_stride_e,
    int64_t a_scale_stride_m,
    int64_t b_scale_stride_e,
    int64_t b_scale_stride_n) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y * blockDim.y + threadIdx.y;
  const int e = blockIdx.z;
  if (e >= experts || m >= size_m || n >= size_n) {
    return;
  }

  scalar_t* out_ptr = output + static_cast<int64_t>(e) * output_stride_e +
                      static_cast<int64_t>(m) * output_stride_m + n;
  if (m >= masked_m[e]) {
    *out_ptr = static_cast<scalar_t>(0.0f);
    return;
  }

  int32_t acc = 0;
  const int8_t* a_row =
      input + static_cast<int64_t>(e) * input_stride_e + static_cast<int64_t>(m) * input_stride_m;
  for (int k = 0; k < size_k; ++k) {
    const int8_t a = a_row[k];
    const int8_t b = unpack_w4a8_marlin2_weight(packed_weight, e, n, k, size_n, size_k);
    acc += static_cast<int32_t>(a) * static_cast<int32_t>(b);
  }

  const float scale_a = a_scale[static_cast<int64_t>(e) * a_scale_stride_e +
                                static_cast<int64_t>(m) * a_scale_stride_m];
  const float scale_b = b_scale[static_cast<int64_t>(e) * b_scale_stride_e +
                                static_cast<int64_t>(n) * b_scale_stride_n];
  *out_ptr = static_cast<scalar_t>(static_cast<float>(acc) * scale_a * scale_b);
}

template <typename scalar_t>
void launch_m_grouped_w4a8_masked_reference(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor masked_m) {
  const int experts = input.size(0);
  const int size_m = input.size(1);
  const int size_k = input.size(2);
  const int size_n = output.size(2);
  constexpr int kBlockN = 16;
  constexpr int kBlockM = 16;
  dim3 block(kBlockN, kBlockM);
  dim3 grid(DIVIDE(size_n, kBlockN), DIVIDE(size_m, kBlockM), experts);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  hipLaunchKernelGGL(
      (m_grouped_w4a8_masked_reference_kernel<scalar_t>),
      grid,
      block,
      0,
      stream,
      input.data_ptr<int8_t>(),
      b_qweight.data_ptr<int32_t>(),
      output.data_ptr<scalar_t>(),
      a_scale.data_ptr<float>(),
      b_scale.data_ptr<float>(),
      masked_m.data_ptr<int32_t>(),
      experts,
      size_m,
      size_n,
      size_k,
      input.stride(0),
      input.stride(1),
      output.stride(0),
      output.stride(1),
      a_scale.stride(0),
      a_scale.stride(1),
      b_scale.stride(0),
      b_scale.stride(1));
}

template <int BLOCKM, int BLOCKN, int BLOCKK, typename OutputType, int BLOCKDIM = 768>
void _m_grouped_marlin_w4a8_gemm_nt_masked_asm_impl(
  torch::Tensor input,
  torch::Tensor b_qweight,
  torch::Tensor output,
  torch::Tensor a_scale,
  torch::Tensor b_scale,
  torch::Tensor masked_m,
  uint32_t expected_m_per_group, 
  uint32_t experts_num) {

  const int size_m = input.size(1); 
  const int size_n = b_scale.size(1);
  const int size_k = input.size(2);
  const int workgroupmapping = 8;

  
  size_t localWorkSize[3] = {BLOCKDIM, 1, 1};
  size_t globalWorkSize[3] = {1, 1, 1};
  auto need_size_m = std::min(size_m, expected_m_per_group*1.3);

  globalWorkSize[0] = 128;

  unsigned int problemNumGroupTiles0 = globalWorkSize[0];
  unsigned int problemNumGroupTiles1 = globalWorkSize[1];
  const unsigned smallNumMagicShift = 31;
  unsigned numFullBlocks =  problemNumGroupTiles1 / workgroupmapping;
  unsigned wgmRemainder1 =  problemNumGroupTiles1 % workgroupmapping;
  if (wgmRemainder1 == 0) wgmRemainder1 = workgroupmapping;
  unsigned magicNumberWgmRemainder1 = ((1L<<smallNumMagicShift) / wgmRemainder1 + 1);

  HipFunctionArgs<OutputType> hipFunctionArgs;
  hipFunctionArgs.num_MBlocks = DIVIDE(size_m, BLOCKN);
  hipFunctionArgs.num_NBlocks = DIVIDE(size_n, BLOCKM);
  
  hipFunctionArgs.ptr_C = static_cast<OutputType*>(output.data_ptr());
  hipFunctionArgs.ptr_A = b_qweight.data_ptr<int32_t>();
  hipFunctionArgs.ptr_B = input.data_ptr<int8_t>();
  hipFunctionArgs.ptr_A_scale = b_scale.data_ptr<float>();
  hipFunctionArgs.ptr_B_scale = a_scale.data_ptr<float>();

  hipFunctionArgs.masked_m = masked_m.data_ptr<int32_t>();
  hipFunctionArgs.experts_num = experts_num;
  hipFunctionArgs.size_m = size_m;
  hipFunctionArgs.size_n = size_n;
  hipFunctionArgs.size_k = size_k;
  hipFunctionArgs.stride_ase = b_scale.stride(0);
  hipFunctionArgs.stride_asm = b_scale.stride(1);
  hipFunctionArgs.stride_ask = b_scale.stride(2);
  hipFunctionArgs.stride_bse = a_scale.stride(0);
  hipFunctionArgs.stride_bsn = a_scale.stride(1);
  hipFunctionArgs.stride_bsk = a_scale.stride(2);
  hipFunctionArgs.numFullBlocks  = numFullBlocks;
  hipFunctionArgs.wgmRemainder1  = wgmRemainder1;
  hipFunctionArgs.magicNumberWgmRemainder1 = magicNumberWgmRemainder1;
  void * debug_host = nullptr, * debug_device = nullptr;
  #if DEBUG
  int bytes = 64;
  int debug_size = BLOCKDIM * bytes;
  debug_host = malloc(debug_size);
  hipMalloc((void **)&debug_device, debug_size);
  #endif
  hipFunctionArgs.debugBuffer = debug_device;
  size_t argsSize = sizeof(hipFunctionArgs);

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  char funcName[1024], w4a8_groupgemm_co_file[1024];
  memset(funcName, 0x0, sizeof(funcName));
  memset(w4a8_groupgemm_co_file, 0x0, sizeof(w4a8_groupgemm_co_file));
  
  if (output.scalar_type() == at::ScalarType::BFloat16) {
    sprintf(funcName, "DEEPGEMM_W4A8_BF16_PERCHANNEL_MARLIN_ASM_TN_MT%dx%dx%d_WGM8_GROUPGEMM_MASKED", BLOCKM, BLOCKN, BLOCKK);
    sprintf(w4a8_groupgemm_co_file, "deepgemm_groupgemm_masked_w4a8_marlin_%dx%dx%d_TN_BF16_WGM8.co", BLOCKM, BLOCKN, BLOCKK);
  } else {
    TORCH_CHECK(false, "moe_groupgemm_w4a8 only supports outputType in [BFloat16]");
  }

  static AiterAsmKernel moe_groupgemm_marlin_w4a8(funcName, w4a8_groupgemm_co_file);
  moe_groupgemm_marlin_w4a8.launch_kernel_ext({
    &hipFunctionArgs,
    &argsSize,
    globalWorkSize[0],
    globalWorkSize[1],
    globalWorkSize[2],
    localWorkSize[0],
    localWorkSize[1],
    localWorkSize[2],
    stream
  });
  
  #if DEBUG

  
  printf("%s:%d gdx:%d gdy:%d gdz:%d bdx:%d bdy:%d bdz:%d argsSize:%ld\n", __FILE__, __LINE__, globalWorkSize[0], globalWorkSize[1], globalWorkSize[2],
    localWorkSize[0], localWorkSize[1], localWorkSize[2], argsSize);
  printf("numWorkGroups0:%p\nnumWorkGroups1:%p\nptr_C:%p\nptr_A:%p\nptr_B:%p\nptr_A_scale:%p\nptr_B_scale:%p\nproblem_size:%p\nexperts_num:%p\n"
    "size_m:%p\nsize_n:%p\nsize_k:%p\nstride_ase:%p\nstride_asm:%p\nstride_ask:%p\nstride_bse:%p\nstride_bsn:%p\nstride_bsk:%p\nnumFullBlocks:%p\nwgmRemainder1:%p\nmagicNumberWgmRemainder1:%p\ndebugBuffer%p\n",
    &hipFunctionArgs.numWorkGroups0, &hipFunctionArgs.numWorkGroups1, &hipFunctionArgs.ptr_C,
    &hipFunctionArgs.ptr_A, &hipFunctionArgs.ptr_B, &hipFunctionArgs.ptr_A_scale,
    &hipFunctionArgs.ptr_B_scale,
    &hipFunctionArgs.masked_m, &hipFunctionArgs.experts_num, &hipFunctionArgs.size_m,
    &hipFunctionArgs.size_n, &hipFunctionArgs.size_k, &hipFunctionArgs.stride_ase, &hipFunctionArgs.stride_asm, 
    &hipFunctionArgs.stride_ask, &hipFunctionArgs.stride_bse, &hipFunctionArgs.stride_bsn,
    &hipFunctionArgs.stride_bsk, &hipFunctionArgs.numFullBlocks, &hipFunctionArgs.wgmRemainder1, &hipFunctionArgs.magicNumberWgmRemainder1, &hipFunctionArgs.debugBuffer
  );
  printf("\ndebug:\n");
  hipMemcpy(debug_host, hipFunctionArgs.debugBuffer, debug_size, hipMemcpyDeviceToHost);
  using DEBUG_TYPE = int8_t;

  int split = bytes / sizeof(DEBUG_TYPE);
  DEBUG_TYPE *p_debug = reinterpret_cast<DEBUG_TYPE*>(debug_host);
  for (int i = 0; i < debug_size / sizeof(DEBUG_TYPE); ++i) {

    if (i % 16 == 0) printf("\ni:%d ", i / 16);

    printf("%6d\t", p_debug[i]);

  }
  printf("\n");
  HIP_CALL(hipFree(debug_device));
  free(debug_host);
  #endif
  
  return;
}

torch::Tensor m_grouped_marlin_w4a8_gemm_nt_masked(
  torch::Tensor input,
  torch::Tensor b_qweight,
  torch::Tensor output,
  torch::Tensor a_scale,
  torch::Tensor b_scale,
  torch::Tensor masked_m, 
  int expected_m_per_group,
  int mode) {
	  
		const at::cuda::OptionalCUDAGuard device_guard(device_of(input));

  TORCH_CHECK(mode == 1002, mode, " mode error.");
  TORCH_CHECK(input.is_cuda() && b_qweight.is_cuda() && output.is_cuda() &&
                  a_scale.is_cuda() && b_scale.is_cuda() && masked_m.is_cuda(),
              "m_grouped_marlin_w4a8_gemm_nt_masked expects CUDA tensors");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::Char, "input must be int8");
  const bool use_aiter_fastpath = b_qweight.scalar_type() == at::ScalarType::Char;
  const bool use_marlin2_reference = b_qweight.scalar_type() == at::ScalarType::Int;
  TORCH_CHECK(
      use_aiter_fastpath || use_marlin2_reference,
      "b_qweight must be int8 AITER-shuffled W4 or int32 packed marlin2 W4");
  TORCH_CHECK(a_scale.scalar_type() == at::ScalarType::Float, "a_scale must be float32");
  TORCH_CHECK(b_scale.scalar_type() == at::ScalarType::Float, "b_scale must be float32");
  TORCH_CHECK(masked_m.scalar_type() == at::ScalarType::Int, "masked_m must be int32");
  TORCH_CHECK(input.dim() == 3, "input must be [E, M, K]");
  TORCH_CHECK(output.dim() == 3, "output must be [E, M, N]");
  TORCH_CHECK(a_scale.dim() == 3 && a_scale.size(2) == 1, "a_scale must be [E, M, 1]");
  TORCH_CHECK(b_scale.dim() == 3 && b_scale.size(2) == 1, "b_scale must be [E, N, 1]");
  TORCH_CHECK(masked_m.dim() == 1, "masked_m must be [E]");
  TORCH_CHECK(input.size(0) == output.size(0) && input.size(0) == b_qweight.size(0) &&
                  input.size(0) == a_scale.size(0) && input.size(0) == b_scale.size(0) &&
                  input.size(0) == masked_m.size(0),
              "expert dimension mismatch");
  TORCH_CHECK(input.size(1) == output.size(1) && input.size(1) == a_scale.size(1),
              "M dimension mismatch");
  TORCH_CHECK(output.size(2) == b_scale.size(1), "N dimension mismatch");
  TORCH_CHECK(input.size(2) % 64 == 0, "K must be divisible by 64 for current W4A8 packed layout");
  TORCH_CHECK(output.size(2) % 16 == 0, "N must be divisible by 16 for current W4A8 packed layout");
  if (use_marlin2_reference) {
    TORCH_CHECK(b_qweight.dim() == 6, "b_qweight must be [E, K/64, N/16, 4, 16, 2]");
    TORCH_CHECK(b_qweight.size(1) == input.size(2) / 64 &&
                    b_qweight.size(2) == output.size(2) / 16 &&
                    b_qweight.size(3) == 4 && b_qweight.size(4) == 16 &&
                    b_qweight.size(5) == 2,
                "unexpected b_qweight packed shape");
  } else {
    TORCH_CHECK(
        b_qweight.numel() == input.size(0) * output.size(2) * input.size(2) / 2,
        "unexpected AITER-shuffled b_qweight size");
  }
  TORCH_CHECK(input.is_contiguous() && b_qweight.is_contiguous() && output.is_contiguous() &&
                  a_scale.is_contiguous() && b_scale.is_contiguous() && masked_m.is_contiguous(),
              "all tensors must be contiguous");

  if (mode == 1002) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      output.scalar_type(), "m_groupgemm_w4a8_TN_impl",[&] {
        if (use_aiter_fastpath) {
          launch_m_grouped_w4a8_aiter_fastpath(
              input, b_qweight, output, a_scale, b_scale, masked_m);
        } else {
          launch_m_grouped_w4a8_masked_reference<scalar_t>(
              input, b_qweight, output, a_scale, b_scale, masked_m);
        }
      }
    );
  }
  HIP_CALL(hipGetLastError());
  return output;
}

}
