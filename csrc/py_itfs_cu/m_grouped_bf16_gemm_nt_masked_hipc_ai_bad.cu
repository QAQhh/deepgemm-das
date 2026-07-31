#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "hip/hip_bf16.h"
#include <torch/all.h>
#include <ATen/hip/HIPContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_hcc.h>
#include <vector>

#include "hip_common.h"
#include "m_grouped_gemm_nt_masked.h"

#include "hipc_w16a16/w16a16_utils.h"

#define DEBUG 0

using half_t = __half;
using bhalf_t = __hip_bfloat16;

#define DIVIDE(x, size) (((x) + (size) - 1) / (size))

/* module function args */
template <typename T>
struct HipFunctionArgs {
  uint32_t numWorkGroups0;
  uint32_t numWorkGroups1;
  T* ptr_C;                          // output
  const T* ptr_A;              // input
  const T* ptr_B;               // weight
  float* ptr_A_scale;                // input scale
  float* ptr_B_scale;                // weight scale
  // const float* topk_weights;         // topk weights
  // const int32_t* expert_offsets;     // null
  const int32_t* masked_m;       // tokens per expert
  uint32_t experts_num;              // num of experts
  uint32_t size_m;                   // input size m
  uint32_t size_n;                   // output size n
  uint32_t size_k;                   // input size k
  uint32_t stride_ase;               // weight scale stride expert
  uint32_t stride_asm;               // input scale stride m
  uint32_t stride_ask;               // input scale stride k
  uint32_t stride_bse;               // weight scale stride expert
  uint32_t stride_bsn;               // weight scale stride n
  uint32_t stride_bsk;               // weight scale stride k
  uint32_t numFullBlocks;
  uint32_t wgmRemainder1;
  uint32_t magicNumberWgmRemainder1;
  void *debugBuffer;
};

namespace deepgemm {

#define BOOL_SWITCH(COND, CONST_NAME, ...)      \
[&] {                                         \
  if (COND) {                                 \
    constexpr static bool CONST_NAME = true;  \
    return __VA_ARGS__();                     \
  } else {                                    \
    constexpr static bool CONST_NAME = false; \
    return __VA_ARGS__();                     \
  }                                           \
}()

#define DG_HIP_CHECK(call)                                                   \
  do {                                                                       \
    hipError_t err = (call);                                                  \
    TORCH_CHECK(                                                              \
        err == hipSuccess, #call " failed: ", hipGetErrorString(err));       \
  } while (0)


template <typename T>
struct GemmParams3 {
    GemmParams3(const T* ptr_A,
                const T* ptr_B0,
                T* ptr_C,
                const float* topk_weights,
                const int32_t* sorted_token_ids,
                const int32_t* expert_ids,
                const int32_t num_tokens_post_pad,
                const int32_t* num_tokens_post_pad_ptr,
                uint32_t size_m,
                uint32_t size_n,
                uint32_t size_k,
                uint32_t size_kofb,
                uint32_t sorted_token_lens,
                uint32_t top_k,
                uint32_t delta,
                uint32_t expert_num)
        : ptr_A(ptr_A),
          ptr_B0(ptr_B0),
          ptr_C(ptr_C),
          topk_weights(topk_weights),
          sorted_token_ids(sorted_token_ids),
          expert_ids(expert_ids),
          num_tokens_post_pad(num_tokens_post_pad),
          num_tokens_post_pad_ptr(num_tokens_post_pad_ptr),
          size_m(size_m),
          size_n(size_n),
          size_k(size_k),
          size_kofb(size_kofb),
          sorted_token_lens(sorted_token_lens),
          top_k(top_k),
          delta(delta),
          expert_num(expert_num) {}

    const T* ptr_A;
    const T* ptr_B0;
    T* ptr_C;
    const float* topk_weights;
    const int32_t* sorted_token_ids;
    const int32_t* expert_ids;
    const int32_t num_tokens_post_pad;
    const int32_t* num_tokens_post_pad_ptr;
    uint32_t size_m;
    uint32_t size_n;
    uint32_t size_k;
    uint32_t size_kofb;
    uint32_t sorted_token_lens;
    uint32_t top_k;
    uint32_t delta;
    uint32_t expert_num;
};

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
    int STAGES,
    typename Element,
    typename ElementAccum = int32_t>
    __forceinline__ __device__ void  MOE_W16A16_MARLIN_HIP_NT_prefill_kernel(
    const Element* input_ptr,
    const Element* weight_ptr,
    Element* A_lds,
    Element* B_lds,
    int max_n_len_offset,
    w16_union_vec<Element,4> A_reg[][WARP_K/16],
    w16_union_vec<Element,8> B_reg[][WARP_K/16],
    floatx4 C_reg[][(WARP_M/16)*(WARP_N/16)],
    int warp_id,
    int seqlen_A_k,  //2048
    int seqlen_B_k,  //2048
    int top_k,
    const int* sorted_token_ids_offset,
    int sorted_token_lens,
    const int32_t expert_id,
    const int bidx) {

    const int size_k = seqlen_A_k;
    int lane_id = threadIdx.x & 63; // thread_id
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;
    constexpr int MFMA_M = 16;
    constexpr int MFMA_N = 16;
    constexpr int MFMA_K = 16;

    constexpr int bytes_per_element = 2;
    constexpr int bytes_per_dword = 4;
    const int seqlen_A_stride = seqlen_A_k * bytes_per_element;
    const int seqlen_B_stride = seqlen_B_k * bytes_per_element;

    const int marlin_warp_k = 16;// marlin weight tile: 16x32
    const int marlin_warp_n = 32;
    const int marlin_warp_stride = marlin_warp_k * marlin_warp_n * bytes_per_element/*bytes*/;

    const int warp_n_num = BLOCK_N / WARP_N; //1
    int warp_n_id = warp_id % warp_n_num;//0
    int warp_m_id = warp_id / warp_n_num;//0
    int weight_vec_size = 8;

    int precompute_A_lds_offset[(WARP_M/MFMA_M)*(WARP_K/MFMA_K)];
    int precompute_B_lds_offset[(WARP_N/MFMA_N)*(WARP_K/MFMA_K)];

    typename w16_vec<Element,4>::type *B_lds_v4bf16 = (typename w16_vec<Element,4>::type *)(B_lds);
    typename w16_vec<Element,4>::type *A_lds_v4bf16 = (typename w16_vec<Element,4>::type *)(A_lds);

    const int type_width_in_bit = 16;
    const int num_banks = 32;
    const int bank_bit_width = 32;
    const int elems_per_one_banks_row = (num_banks * bank_bit_width) / type_width_in_bit;
    const int simd_width = 16;
    const int inner_dim_length = WARP_K;
    const int vec_size = 4;
    const int per_phase = std::max(1, elems_per_one_banks_row / inner_dim_length); //4
    const int max_phase = std::min(simd_width / per_phase, inner_dim_length / vec_size); //4
    // const int max_phase = 32 / (vec_size * type_width_in_bit / bank_bit_width); // 32
    int A_lds_stage_offset = STAGES == 1 ? 0 : BLOCK_M * WARP_K * bytes_per_element;
    int B_lds_stage_offset = STAGES == 1 ? 0 : BLOCK_N * WARP_K * bytes_per_element;
    int stage_id_reg_A = 0;
    int stage_id_reg_B = 0;

    {
        auto A_ptr = (input_ptr + 0);
        auto B_ptr = (weight_ptr + 0);

        #pragma unroll
        for(int stage_id_num=0; stage_id_num<STAGES-1; stage_id_num++){

            if(A_prefetch_level == 0) { // 预加载A矩阵
                int A_block_buffer_load_global_offset = stage_id_num * WARP_K * bytes_per_element;
                int A_lds_stage_offset_loop = stage_id_num * A_lds_stage_offset;
                buffer_load_lds_tile_pad_sorted_token_dwordx2(WARP_NUM, seqlen_A_stride, BLOCK_M, WARP_K, Element, A_ptr, A_lds, A_block_buffer_load_global_offset, A_lds_stage_offset_loop, BLOCK_K, warp_id, lane_id,
                                                            vec_size, per_phase, max_phase);
            }

            if(B_prefetch_level == 0) { // 预加载B矩阵
                int B_block_buffer_load_global_offset = stage_id_num * (WARP_K/marlin_warp_k) * seqlen_B_stride;
                int B_lds_stage_offset_loop = stage_id_num * B_lds_stage_offset;
                buffer_load_lds_tile_pad_weight_marlin(WARP_NUM, seqlen_B_stride, BLOCK_N, WARP_K, Element, B_ptr, B_lds, B_block_buffer_load_global_offset, B_lds_stage_offset_loop,
                                                            marlin_warp_stride, warp_id, lane_id, marlin_warp_n, marlin_warp_k);
            }
        }
    }

    // 构建A矩阵读取索引
    #pragma unroll
    for(int min_tile_m=0; min_tile_m<(WARP_M/MFMA_M); min_tile_m++) {
        #pragma unroll
        for(int min_tile_k=0; min_tile_k<(WARP_K/MFMA_K); min_tile_k++) {
            int lds_row = (lane_id & 15);
            int lds_col = (min_tile_k * MFMA_K) / 4 + lane_id/16;

            int vec_size_dword = vec_size/2/*dword*/;
            int phase = (lds_row/per_phase) % max_phase;
            int col_swizzle = (lds_col ^ phase) * vec_size_dword;
            int lds_offset = warp_m_id * (WARP_M*WARP_K)/2 + (min_tile_m * MFMA_M + lds_row)*WARP_K/2/*dword*/ + col_swizzle/*dword*/;
            precompute_A_lds_offset[min_tile_m * (WARP_K/MFMA_K) + min_tile_k] = lds_offset; // 装载了两次,
        }
    }
    // 构建B矩阵读取索引,完成一个warp读取WARP_NxWARP_K个元素
    #pragma unroll
    for(int min_tile_n=0; min_tile_n<(WARP_N/marlin_warp_n); min_tile_n++) {
        #pragma unroll
        for(int min_tile_k=0; min_tile_k<(WARP_K/marlin_warp_k); min_tile_k++) {
            int warp_offset = lane_id * weight_vec_size * bytes_per_element/*bytes*/;
            int lds_offset = warp_n_id * (WARP_N/marlin_warp_n) * (WARP_K/marlin_warp_k) * marlin_warp_stride +
                                min_tile_n * (WARP_K/marlin_warp_k) * marlin_warp_stride + min_tile_k * marlin_warp_stride + warp_offset;
            precompute_B_lds_offset[min_tile_n*(WARP_K/marlin_warp_k) + min_tile_k] = lds_offset;
        }
    }

    //main loop 2048/16 = 128次迭代
    for(int k=0; k < size_k/WARP_K - (STAGES - 1); k++){

        int k_offset = k * WARP_K;
        int kb_offset = k * (WARP_K/marlin_warp_k) * seqlen_B_k;
        auto A_ptr = (input_ptr + k_offset); // 配置全局显存信息
        auto B_ptr = (weight_ptr + kb_offset); // 配置全局显存信息

        {
            // 预加载A矩阵
            int A_block_buffer_load_global_offset = (STAGES - 1) * WARP_K * bytes_per_element;
            int A_lds_stage_offset_loop = ((k+(STAGES - 1)) & (STAGES - 1)) * A_lds_stage_offset;
            buffer_load_lds_tile_pad_sorted_token_dwordx2(WARP_NUM, seqlen_A_stride, BLOCK_M, WARP_K, Element, A_ptr, A_lds, A_block_buffer_load_global_offset, A_lds_stage_offset_loop, BLOCK_K, warp_id, lane_id,
                                                        vec_size, per_phase, max_phase);

            // 预加载B矩阵
            int B_block_buffer_load_global_offset = (STAGES - 1) * (WARP_K/marlin_warp_k) * seqlen_B_stride;
            int B_lds_stage_offset_loop = ((k+(STAGES - 1)) & (STAGES - 1)) * B_lds_stage_offset;
            buffer_load_lds_tile_pad_weight_marlin(WARP_NUM, seqlen_B_stride, BLOCK_N, WARP_K, Element, B_ptr, B_lds, B_block_buffer_load_global_offset,
                                                        B_lds_stage_offset_loop, marlin_warp_stride, warp_id, lane_id, marlin_warp_n, marlin_warp_k);
        }

        vmcnt_wait((std::max(1, (BLOCK_N * WARP_K) / (8*64)/WARP_NUM) + (BLOCK_M*WARP_K) / (4*64)/WARP_NUM) * (STAGES - 1));

        stage_id_reg_A = k & (STAGES-1);
        int A_lds_stage_offset_loop = stage_id_reg_A * A_lds_stage_offset;
        int B_lds_stage_offset_loop = stage_id_reg_A * B_lds_stage_offset;
        // 这里就开始从lds里面读取出来到vgpr了
        for(int k_idx = 0; k_idx < WARP_K / MFMA_K; k_idx++){
            { // 加载A矩阵
                ds_read2_tile_pad_no_wait(WARP_M, k_idx, WARP_NUM, Element, A_lds_v4bf16, precompute_A_lds_offset, A_lds_stage_offset_loop/bytes_per_dword, A_reg, stage_id_reg_A); // stage_id_reg_A: 0, 1
            }

            { // 加载B矩阵
                ds_read_b128_tile_pad_no_wait(WARP_N, k_idx, WARP_NUM, Element, B_lds_v4bf16, precompute_B_lds_offset, B_lds_stage_offset_loop, B_reg);
            }
        }

        lgkmcnt_wait_barrier(0);

        #pragma unroll
        for(int min_tile_k=0; min_tile_k<WARP_K/MFMA_K; min_tile_k++) {
            #pragma unroll
            for(int min_tile_m=0; min_tile_m<(WARP_M/MFMA_M); min_tile_m++) {
                #pragma unroll
                for(int min_tile_n=0; min_tile_n<(WARP_N/marlin_warp_n); min_tile_n++) {
                    #pragma unroll
                    for(int n_tile=0; n_tile<marlin_warp_n/MFMA_N; n_tile++) {
                        C_reg[0][min_tile_m*(WARP_N / marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile] = mmac<Element>(
                            *(typename w16_vec<Element, 4>::type*)(&A_reg[stage_id_reg_A * (WARP_M/MFMA_M) + min_tile_m][min_tile_k].scalar_array[0]),
                            *(typename w16_vec<Element, 4>::type*)(&B_reg[min_tile_n][min_tile_k].int2_array[n_tile]),
                            C_reg[0][min_tile_m*(WARP_N/marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile]);
                    }
                }
            }
        }
    }

    ///////////////////////////////////////////////////// for 迭代完 ///////////////////////////////////////////////////////////////////////////
    #pragma unroll
    for(int stage_id=0; stage_id<STAGES-2; stage_id++){
        vmcnt_wait((std::max(1, (BLOCK_N * WARP_K) / (8*64)/WARP_NUM) + (BLOCK_M*WARP_K) / (4*64)/WARP_NUM) * (STAGES-2-stage_id));
        {
            stage_id_reg_A = stage_id+1;
            int A_lds_stage_offset_loop = stage_id_reg_A * A_lds_stage_offset;
            int B_lds_stage_offset_loop = stage_id_reg_A * B_lds_stage_offset;
            // 这里就开始从lds里面读取出来到vgpr了
            for(int k_idx = 0; k_idx < WARP_K / MFMA_K; k_idx++){
                // 加载A矩阵
                ds_read2_tile_pad_no_wait(WARP_M, k_idx, WARP_NUM, Element, A_lds_v4bf16, precompute_A_lds_offset, A_lds_stage_offset_loop/bytes_per_dword, A_reg, stage_id_reg_A); // stage_id_reg_A: 0, 1
                // 加载B矩阵
                ds_read_b128_tile_pad_no_wait(WARP_N, k_idx, WARP_NUM, Element, B_lds_v4bf16, precompute_B_lds_offset, B_lds_stage_offset_loop, B_reg);
            }
        }

        lgkmcnt_wait_barrier(0);

        #pragma unroll
        for(int min_tile_k=0; min_tile_k<WARP_K/MFMA_K; min_tile_k++) {
            #pragma unroll
            for(int min_tile_m=0; min_tile_m<(WARP_M/MFMA_M); min_tile_m++) {
                #pragma unroll
                for(int min_tile_n=0; min_tile_n < (WARP_N/marlin_warp_n); min_tile_n++) {
                    #pragma unroll
                    for(int n_tile=0; n_tile<marlin_warp_n/MFMA_N; n_tile++) {
                        C_reg[0][min_tile_m*(WARP_N/marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile] = mmac<Element>(
                            *(typename w16_vec<Element, 4>::type*)(&A_reg[stage_id_reg_A * (WARP_M/MFMA_M) + min_tile_m][min_tile_k].scalar_array[0]),
                            *(typename w16_vec<Element, 4>::type*)(&B_reg[min_tile_n][min_tile_k].int2_array[n_tile]),
                            C_reg[0][min_tile_m*(WARP_N/marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile]);
                    }
                }
            }
        }
    }

    // 为了最后一次等到vmcnt_wait=0
    vmcnt_wait(0);
    {
        stage_id_reg_A = ((size_k/WARP_K-1))%STAGES;
        int A_lds_stage_offset_loop = stage_id_reg_A * A_lds_stage_offset;
        int B_lds_stage_offset_loop = stage_id_reg_A * B_lds_stage_offset;
        // 这里就开始从lds里面读取出来到vgpr了
        for(int k_idx = 0; k_idx < WARP_K / MFMA_K; k_idx++){
            // 加载A矩阵
            ds_read2_tile_pad_no_wait(WARP_M, k_idx, WARP_NUM, Element, A_lds_v4bf16, precompute_A_lds_offset, A_lds_stage_offset_loop/bytes_per_dword, A_reg, stage_id_reg_A); // stage_id_reg_A: 0, 1
            // 加载B矩阵
            ds_read_b128_tile_pad_no_wait(WARP_N, k_idx, WARP_NUM, Element, B_lds_v4bf16, precompute_B_lds_offset, B_lds_stage_offset_loop, B_reg);
        }
    }

    lgkmcnt_wait_barrier(0);

    #pragma unroll
    for(int min_tile_k=0; min_tile_k<WARP_K/MFMA_K; min_tile_k++) {
        #pragma unroll
        for(int min_tile_m=0; min_tile_m<(WARP_M/MFMA_M); min_tile_m++) {
            #pragma unroll
            for(int min_tile_n=0; min_tile_n < (WARP_N/marlin_warp_n); min_tile_n++) {
                #pragma unroll
                for(int n_tile=0; n_tile<marlin_warp_n/MFMA_N; n_tile++) {
                    C_reg[0][min_tile_m*(WARP_N/marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile] = mmac<Element>(
                        *(typename w16_vec<Element, 4>::type*)(&A_reg[stage_id_reg_A * (WARP_M/MFMA_M) + min_tile_m][min_tile_k].scalar_array[0]),
                        *(typename w16_vec<Element, 4>::type*)(&B_reg[min_tile_n][min_tile_k].int2_array[n_tile]),
                        C_reg[0][min_tile_m*(WARP_N/marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile]);
                }
            }
        }
    }
    lgkmcnt_wait_barrier(0);
}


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
    int STAGES,
    typename Element,
    typename ElementAccum = int32_t>
__forceinline__ __device__ void  MOE_W16A16_MARLIN_HIP_NT_prefill_kernel_remainder(
    const Element* input_ptr,
    const Element* weight_ptr,
    Element* A_lds,
    Element* B_lds,
    int max_n_len_offset,
    w16_union_vec<Element,4> A_reg[][WARP_K/16],
    w16_union_vec<Element,8> B_reg[][WARP_K/16],
    floatx4 C_reg[][(WARP_M/16)*(WARP_N/16)],
    int warp_id,
    int seqlen_A_k,  //2048
    int seqlen_B_k,  //2048
    int top_k,
    const int* sorted_token_ids_offset,
    int sorted_token_lens,
    const int32_t expert_id,
    const int bidx,
    const int bidy) {

    const int size_k = seqlen_A_k;
    int lane_id = threadIdx.x & 63; // thread_id
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;
    constexpr int MFMA_M = 16;
    constexpr int MFMA_N = 16;
    constexpr int MFMA_K = 16;

    constexpr int bytes_per_element = 2;
    constexpr int bytes_per_dword = 4;
    const int seqlen_A_stride = seqlen_A_k * bytes_per_element;
    const int seqlen_B_stride = seqlen_B_k * bytes_per_element;

    const int marlin_warp_k = 16;// marlin weight tile: 16x32
    const int marlin_warp_n = 32;
    const int marlin_warp_stride = marlin_warp_k * marlin_warp_n * bytes_per_element/*bytes*/;

    const int warp_n_num = BLOCK_N / WARP_N; //1
    int warp_n_id = warp_id % warp_n_num;//0
    int warp_m_id = warp_id / warp_n_num;//0
    int weight_vec_size = 8;
    int warp_n_id_1 = warp_n_id;
    if((bidy * (BLOCK_N* marlin_warp_k)) + warp_n_id *marlin_warp_k * marlin_warp_n >= seqlen_B_k){
        warp_n_id_1 =0;
    }
    int precompute_A_lds_offset[(WARP_M/MFMA_M)*(WARP_K/MFMA_K)];
    int precompute_B_lds_offset[(WARP_N/MFMA_N)*(WARP_K/MFMA_K)];

    typename w16_vec<Element,4>::type *B_lds_v4bf16 = (typename w16_vec<Element,4>::type *)(B_lds);
    typename w16_vec<Element,4>::type *A_lds_v4bf16 = (typename w16_vec<Element,4>::type *)(A_lds);

    const int type_width_in_bit = 16;
    const int num_banks = 32;
    const int bank_bit_width = 32;
    const int elems_per_one_banks_row = (num_banks * bank_bit_width) / type_width_in_bit;
    const int simd_width = 16;
    const int inner_dim_length = WARP_K;
    const int vec_size = 4;
    const int per_phase = std::max(1, elems_per_one_banks_row / inner_dim_length); //4
    const int max_phase = std::min(simd_width / per_phase, inner_dim_length / vec_size); //4
    // const int max_phase = 32 / (vec_size * type_width_in_bit / bank_bit_width); // 32
    int A_lds_stage_offset = STAGES == 1 ? 0 : BLOCK_M * WARP_K * bytes_per_element;
    int B_lds_stage_offset = STAGES == 1 ? 0 : BLOCK_N * WARP_K * bytes_per_element;
    int stage_id_reg_A = 0;
    int stage_id_reg_B = 0;

    {
        auto A_ptr = (input_ptr + 0);
        auto B_ptr = (weight_ptr + 0);

        #pragma unroll
        for(int stage_id_num=0; stage_id_num<STAGES-1; stage_id_num++){

            if(A_prefetch_level == 0) { // 预加载A矩阵
                int A_block_buffer_load_global_offset = stage_id_num * WARP_K * bytes_per_element;
                int A_lds_stage_offset_loop = stage_id_num * A_lds_stage_offset;
                buffer_load_lds_tile_pad_sorted_token_dwordx2(WARP_NUM, seqlen_A_stride, BLOCK_M, WARP_K, Element, A_ptr, A_lds, A_block_buffer_load_global_offset, A_lds_stage_offset_loop, BLOCK_K, warp_id, lane_id,
                                                            vec_size, per_phase, max_phase);
            }

            if(B_prefetch_level == 0) { // 预加载B矩阵
                int B_block_buffer_load_global_offset = stage_id_num * (WARP_K/marlin_warp_k) * seqlen_B_stride;
                int B_lds_stage_offset_loop = stage_id_num * B_lds_stage_offset;
                buffer_load_lds_tile_pad_weight_marlin_remiander(WARP_NUM, seqlen_B_stride, BLOCK_N, WARP_K, Element, B_ptr, B_lds, B_block_buffer_load_global_offset, B_lds_stage_offset_loop,
                                                            marlin_warp_stride, warp_id, lane_id, marlin_warp_n, marlin_warp_k,warp_n_id_1);
            }
        }
    }

    // 构建A矩阵读取索引
    #pragma unroll
    for(int min_tile_m=0; min_tile_m<(WARP_M/MFMA_M); min_tile_m++) {
        #pragma unroll
        for(int min_tile_k=0; min_tile_k<(WARP_K/MFMA_K); min_tile_k++) {
            int lds_row = (lane_id & 15);
            int lds_col = (min_tile_k * MFMA_K) / 4 + lane_id/16;

            int vec_size_dword = vec_size/2/*dword*/;
            int phase = (lds_row/per_phase) % max_phase;
            int col_swizzle = (lds_col ^ phase) * vec_size_dword;
            int lds_offset = warp_m_id * (WARP_M*WARP_K)/2 + (min_tile_m * MFMA_M + lds_row)*WARP_K/2/*dword*/ + col_swizzle/*dword*/;
            precompute_A_lds_offset[min_tile_m * (WARP_K/MFMA_K) + min_tile_k] = lds_offset; // 装载了两次,
        }
    }
    // 构建B矩阵读取索引,完成一个warp读取WARP_NxWARP_K个元素
    #pragma unroll
    for(int min_tile_n=0; min_tile_n<(WARP_N/marlin_warp_n); min_tile_n++) {
        #pragma unroll
        for(int min_tile_k=0; min_tile_k<(WARP_K/marlin_warp_k); min_tile_k++) {
            int warp_offset = lane_id * weight_vec_size * bytes_per_element/*bytes*/;
            int lds_offset = warp_n_id * (WARP_N/marlin_warp_n) * (WARP_K/marlin_warp_k) * marlin_warp_stride +
                                min_tile_n * (WARP_K/marlin_warp_k) * marlin_warp_stride + min_tile_k * marlin_warp_stride + warp_offset;
            precompute_B_lds_offset[min_tile_n*(WARP_K/marlin_warp_k) + min_tile_k] = lds_offset;
        }
    }

    //main loop 2048/16 = 128次迭代
    for(int k=0; k < size_k/WARP_K - (STAGES - 1); k++){

        int k_offset = k * WARP_K;
        int kb_offset = k * (WARP_K/marlin_warp_k) * seqlen_B_k;
        auto A_ptr = (input_ptr + k_offset); // 配置全局显存信息
        auto B_ptr = (weight_ptr + kb_offset); // 配置全局显存信息
        {
            // 预加载A矩阵
            int A_block_buffer_load_global_offset = (STAGES - 1) * WARP_K * bytes_per_element;
            int A_lds_stage_offset_loop = ((k+(STAGES - 1)) & (STAGES - 1)) * A_lds_stage_offset;
            buffer_load_lds_tile_pad_sorted_token_dwordx2(WARP_NUM, seqlen_A_stride, BLOCK_M, WARP_K, Element, A_ptr, A_lds, A_block_buffer_load_global_offset, A_lds_stage_offset_loop, BLOCK_K, warp_id, lane_id,
                                                        vec_size, per_phase, max_phase);

            // 预加载B矩阵
            int B_block_buffer_load_global_offset = (STAGES - 1) * (WARP_K/marlin_warp_k) * seqlen_B_stride;
            int B_lds_stage_offset_loop = ((k+(STAGES - 1)) & (STAGES - 1)) * B_lds_stage_offset;
            buffer_load_lds_tile_pad_weight_marlin_remiander(WARP_NUM, seqlen_B_stride, BLOCK_N, WARP_K, Element, B_ptr, B_lds, B_block_buffer_load_global_offset,
                                                        B_lds_stage_offset_loop, marlin_warp_stride, warp_id, lane_id, marlin_warp_n, marlin_warp_k,warp_n_id_1);

        }

        vmcnt_wait((std::max(1, (BLOCK_N * WARP_K) / (8*64)/WARP_NUM) + (BLOCK_M*WARP_K) / (4*64)/WARP_NUM) * (STAGES - 1));

        stage_id_reg_A = k & (STAGES-1);
        int A_lds_stage_offset_loop = stage_id_reg_A * A_lds_stage_offset;
        int B_lds_stage_offset_loop = stage_id_reg_A * B_lds_stage_offset;
        // 这里就开始从lds里面读取出来到vgpr了
        for(int k_idx = 0; k_idx < WARP_K / MFMA_K; k_idx++){
            { // 加载A矩阵
                ds_read2_tile_pad_no_wait(WARP_M, k_idx, WARP_NUM, Element, A_lds_v4bf16, precompute_A_lds_offset, A_lds_stage_offset_loop/bytes_per_dword, A_reg, stage_id_reg_A); // stage_id_reg_A: 0, 1
            }

            { // 加载B矩阵
                ds_read_b128_tile_pad_no_wait(WARP_N, k_idx, WARP_NUM, Element, B_lds_v4bf16, precompute_B_lds_offset, B_lds_stage_offset_loop, B_reg);
            }
        }

        lgkmcnt_wait_barrier(0);

        #pragma unroll
        for(int min_tile_k=0; min_tile_k<WARP_K/MFMA_K; min_tile_k++) {
            #pragma unroll
            for(int min_tile_m=0; min_tile_m<(WARP_M/MFMA_M); min_tile_m++) {
                #pragma unroll
                for(int min_tile_n=0; min_tile_n<(WARP_N/marlin_warp_n); min_tile_n++) {
                    #pragma unroll
                    for(int n_tile=0; n_tile<marlin_warp_n/MFMA_N; n_tile++) {
                        C_reg[0][min_tile_m*(WARP_N / marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile] = mmac<Element>(
                            *(typename w16_vec<Element, 4>::type*)(&A_reg[stage_id_reg_A * (WARP_M/MFMA_M) + min_tile_m][min_tile_k].scalar_array[0]),
                            *(typename w16_vec<Element, 4>::type*)(&B_reg[min_tile_n][min_tile_k].int2_array[n_tile]),
                            C_reg[0][min_tile_m*(WARP_N/marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile]);
                    }
                }
            }
        }
    }

    ///////////////////////////////////////////////////// for 迭代完 ///////////////////////////////////////////////////////////////////////////
    #pragma unroll
    for(int stage_id=0; stage_id<STAGES-2; stage_id++){
        vmcnt_wait((std::max(1, (BLOCK_N * WARP_K) / (8*64)/WARP_NUM) + (BLOCK_M*WARP_K) / (4*64)/WARP_NUM) * (STAGES-2-stage_id));
        {
            stage_id_reg_A = stage_id+1;
            int A_lds_stage_offset_loop = stage_id_reg_A * A_lds_stage_offset;
            int B_lds_stage_offset_loop = stage_id_reg_A * B_lds_stage_offset;
            // 这里就开始从lds里面读取出来到vgpr了
            for(int k_idx = 0; k_idx < WARP_K / MFMA_K; k_idx++){
                // 加载A矩阵
                ds_read2_tile_pad_no_wait(WARP_M, k_idx, WARP_NUM, Element, A_lds_v4bf16, precompute_A_lds_offset, A_lds_stage_offset_loop/bytes_per_dword, A_reg, stage_id_reg_A); // stage_id_reg_A: 0, 1
                // 加载B矩阵
                ds_read_b128_tile_pad_no_wait(WARP_N, k_idx, WARP_NUM, Element, B_lds_v4bf16, precompute_B_lds_offset, B_lds_stage_offset_loop, B_reg);
            }
        }

        lgkmcnt_wait_barrier(0);

        #pragma unroll
        for(int min_tile_k=0; min_tile_k<WARP_K/MFMA_K; min_tile_k++) {
            #pragma unroll
            for(int min_tile_m=0; min_tile_m<(WARP_M/MFMA_M); min_tile_m++) {
                #pragma unroll
                for(int min_tile_n=0; min_tile_n < (WARP_N/marlin_warp_n); min_tile_n++) {
                    #pragma unroll
                    for(int n_tile=0; n_tile<marlin_warp_n/MFMA_N; n_tile++) {
                        C_reg[0][min_tile_m*(WARP_N/marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile] = mmac<Element>(
                            *(typename w16_vec<Element, 4>::type*)(&A_reg[stage_id_reg_A * (WARP_M/MFMA_M) + min_tile_m][min_tile_k].scalar_array[0]),
                            *(typename w16_vec<Element, 4>::type*)(&B_reg[min_tile_n][min_tile_k].int2_array[n_tile]),
                            C_reg[0][min_tile_m*(WARP_N/marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile]);
                    }
                }
            }
        }
    }
    vmcnt_wait(0);
    {
        stage_id_reg_A = ((size_k/WARP_K-1))%STAGES;
        int A_lds_stage_offset_loop = stage_id_reg_A * A_lds_stage_offset;
        int B_lds_stage_offset_loop = stage_id_reg_A * B_lds_stage_offset;
        // 这里就开始从lds里面读取出来到vgpr了
        for(int k_idx = 0; k_idx < WARP_K / MFMA_K; k_idx++){
            // 加载A矩阵
            ds_read2_tile_pad_no_wait(WARP_M, k_idx, WARP_NUM, Element, A_lds_v4bf16, precompute_A_lds_offset, A_lds_stage_offset_loop/bytes_per_dword, A_reg, stage_id_reg_A); // stage_id_reg_A: 0, 1
            // 加载B矩阵
            ds_read_b128_tile_pad_no_wait(WARP_N, k_idx, WARP_NUM, Element, B_lds_v4bf16, precompute_B_lds_offset, B_lds_stage_offset_loop, B_reg);
        }
    }

    lgkmcnt_wait_barrier(0);

    #pragma unroll
    for(int min_tile_k=0; min_tile_k<WARP_K/MFMA_K; min_tile_k++) {
        #pragma unroll
        for(int min_tile_m=0; min_tile_m<(WARP_M/MFMA_M); min_tile_m++) {
            #pragma unroll
            for(int min_tile_n=0; min_tile_n < (WARP_N/marlin_warp_n); min_tile_n++) {
                #pragma unroll
                for(int n_tile=0; n_tile<marlin_warp_n/MFMA_N; n_tile++) {
                    C_reg[0][min_tile_m*(WARP_N/marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile] = mmac<Element>(
                        *(typename w16_vec<Element, 4>::type*)(&A_reg[stage_id_reg_A * (WARP_M/MFMA_M) + min_tile_m][min_tile_k].scalar_array[0]),
                        *(typename w16_vec<Element, 4>::type*)(&B_reg[min_tile_n][min_tile_k].int2_array[n_tile]),
                        C_reg[0][min_tile_m*(WARP_N/marlin_warp_n) * (marlin_warp_n/MFMA_N) + min_tile_n * (marlin_warp_n/MFMA_N) + n_tile]);
                }
            }
        }
    }

    __syncthreads();
}


template<
  typename Element,
  uint16_t WARP_NUM,
  uint16_t BLOCK_SIZE_M,
  uint16_t BLOCK_SIZE_N,
  uint16_t BLOCK_SIZE_K,
  uint16_t WARP_M,
  uint16_t WARP_N,
  uint16_t WARP_K,
  bool mul_topk_weight,
  bool tail_N_process>
__global__ void __launch_bounds__(1024) MOE_W16A16_MARLIN_HIP_NT_PREFILL_UP(
  const Element* __restrict__ input,
  const Element* __restrict__ weight,
  Element* __restrict__ output,
  const int32_t* __restrict__ masked_m,
  uint32_t size_m,
  uint32_t size_n,
  uint32_t size_k,
  uint32_t expert_num
) {
  (void)WARP_NUM;
  (void)BLOCK_SIZE_K;
  (void)WARP_M;
  (void)WARP_N;
  (void)WARP_K;
  (void)mul_topk_weight;
  (void)tail_N_process;

  const uint32_t expert_id = blockIdx.z;
  const uint32_t block_m_base = blockIdx.x * BLOCK_SIZE_M;
  const uint32_t block_n_base = blockIdx.y * BLOCK_SIZE_N;
  if (expert_id >= expert_num) return;

  const int32_t valid_m_raw = masked_m[expert_id];
  if (valid_m_raw <= 0 || block_m_base >= static_cast<uint32_t>(valid_m_raw)) return;
  const uint32_t valid_m = min(static_cast<uint32_t>(valid_m_raw), size_m);

  const uint64_t a_expert_stride = static_cast<uint64_t>(size_m) * size_k;
  const uint64_t b_expert_stride = static_cast<uint64_t>(size_n) * size_k;
  const uint64_t c_expert_stride = static_cast<uint64_t>(size_m) * size_n;

  const Element* expert_input = input + static_cast<uint64_t>(expert_id) * a_expert_stride;
  const Element* expert_weight = weight + static_cast<uint64_t>(expert_id) * b_expert_stride;
  Element* expert_output = output + static_cast<uint64_t>(expert_id) * c_expert_stride;

  const uint32_t tile_elems = BLOCK_SIZE_M * BLOCK_SIZE_N;
  for (uint32_t linear = threadIdx.x; linear < tile_elems; linear += blockDim.x) {
    const uint32_t local_m = linear / BLOCK_SIZE_N;
    const uint32_t local_n = linear - local_m * BLOCK_SIZE_N;
    const uint32_t global_m = block_m_base + local_m;
    const uint32_t global_n = block_n_base + local_n;

    if (global_m >= valid_m || global_n >= size_n) continue;

    const Element* a_row = expert_input + static_cast<uint64_t>(global_m) * size_k;
    const Element* b_row = expert_weight + static_cast<uint64_t>(global_n) * size_k;
    float acc = 0.0f;
    for (uint32_t k = 0; k < size_k; ++k) {
      acc += w16_UpCast<Element, float>(a_row[k]) * w16_UpCast<Element, float>(b_row[k]);
    }

    Element out;
    *reinterpret_cast<uint16_t*>(&out) = w16_f32_to_f16<Element>(acc);
    expert_output[static_cast<uint64_t>(global_m) * size_n + global_n] = out;
  }
}


template<int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, typename T>
void launch_moe_w16a16_first_stage_prefill_masked_direct(
    const T* input,
    const T* weight,
    T* output,
    const int32_t* masked_m,
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t expert_num) {

  constexpr int WARP_NUM = (BLOCK_SIZE_M / WARP_M) * (BLOCK_SIZE_N / WARP_N);
  const bool mul_topk_weight = false;

  dim3 blockDim, gridDim;
  blockDim.x = WARP_NUM * 64;
  blockDim.y = 1;
  blockDim.z = 1;
  gridDim.x = DIVIDE(size_m, BLOCK_SIZE_M);
  gridDim.y = DIV_ceil(size_n, BLOCK_SIZE_N);
  gridDim.z = expert_num;

  const hipStream_t stream = at::cuda::getCurrentHIPStream();

  BOOL_SWITCH(((size_n % BLOCK_SIZE_N) != 0), tail_N_process, [&] {
    MOE_W16A16_MARLIN_HIP_NT_PREFILL_UP<T, WARP_NUM, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K,
      mul_topk_weight, tail_N_process><<<gridDim, blockDim, 0, stream>>>(
      input,
      weight,
      output,
      masked_m,
      size_m,
      size_n,
      size_k,
      expert_num);
  });
}


template <typename scalar_t>
void launch_aiter_prefill(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    torch::Tensor& output,
    const torch::Tensor& masked_m) {
  const int experts = input.size(0);
  const int size_m = input.size(1);
  const int size_k = input.size(2);
  const int size_n = output.size(2);

  launch_moe_w16a16_first_stage_prefill_masked_direct<
      64, 128, 64, 64, 32, 64, scalar_t>(
      reinterpret_cast<const scalar_t*>(input.data_ptr()),
      reinterpret_cast<const scalar_t*>(weight.data_ptr()),
      reinterpret_cast<scalar_t*>(output.data_ptr()),
      masked_m.data_ptr<int32_t>(),
      size_m,
      size_n,
      size_k,
      experts);
}

void launch_m_grouped_w16a16_aiter_fastpath(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor output,
    torch::Tensor masked_m,
    int expected_m_per_group) {
  (void)expected_m_per_group;

  if (output.scalar_type() == at::ScalarType::BFloat16) {
    launch_aiter_prefill<bhalf_t>(input, weight, output, masked_m);
  } else {
    TORCH_CHECK(false, "HIPC W16A16 fastpath supports bf16 output only");
  }
  DG_HIP_CHECK(hipGetLastError());
}

torch::Tensor m_grouped_bf16_gemm_nt_masked_hipc(
  torch::Tensor input,
  torch::Tensor b_qweight,
  torch::Tensor output,
  torch::Tensor masked_m,
  int expected_m_per_group,
  int mode) {

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));

  TORCH_CHECK(mode == 1000, mode, " mode error. HIPC BF16 path supports mode 1000 only.");
  TORCH_CHECK(input.is_cuda() && b_qweight.is_cuda() && output.is_cuda() && masked_m.is_cuda(),
              "m_grouped_bf16_gemm_nt_masked_hipc expects CUDA tensors");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16, "input must be bf16");
  TORCH_CHECK(b_qweight.scalar_type() == at::ScalarType::BFloat16, "b_qweight must be bf16");
  TORCH_CHECK(output.scalar_type() == at::ScalarType::BFloat16, "output must be bf16");
  TORCH_CHECK(masked_m.scalar_type() == at::ScalarType::Int, "masked_m must be int32");
  TORCH_CHECK(input.dim() == 3, "input must be [E, M, K]");
  TORCH_CHECK(b_qweight.dim() == 3, "b_qweight must be [E, N, K]");
  TORCH_CHECK(output.dim() == 3, "output must be [E, M, N]");
  TORCH_CHECK(masked_m.dim() == 1, "masked_m must be [E]");
  TORCH_CHECK(input.size(0) == b_qweight.size(0) && input.size(0) == output.size(0) &&
                  input.size(0) == masked_m.size(0),
              "expert dimension mismatch");
  TORCH_CHECK(output.size(1) == input.size(1), "M dimension mismatch");
  TORCH_CHECK(output.size(2) == b_qweight.size(1), "N dimension mismatch");
  TORCH_CHECK(input.size(2) == b_qweight.size(2), "K dimension mismatch");
  TORCH_CHECK(input.size(2) % 64 == 0, "K must be divisible by 64");
  TORCH_CHECK(output.size(2) % 8 == 0, "N must be divisible by 8");
  TORCH_CHECK(expected_m_per_group > 0, "expected_m_per_group must be positive");
  TORCH_CHECK(input.is_contiguous() && b_qweight.is_contiguous() && output.is_contiguous() && masked_m.is_contiguous(),
              "all tensors must be contiguous");

  launch_m_grouped_w16a16_aiter_fastpath(
      input, b_qweight, output, masked_m,
      expected_m_per_group);

  return output;
}

} // namespace deepgemm
