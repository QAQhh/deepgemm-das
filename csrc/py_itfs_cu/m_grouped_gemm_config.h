#pragma once
#include <unordered_map>
#include <functional>
#include <cstdint>
#include "hip/hip_bf16.h"

namespace deepgemm {

// 类型别名
using bhalf_t = __hip_bfloat16;

///////////////////////////////////////////////////////////////////////GroupGemm params///////////////////////////////////////////////////////////////////////////////////////

// GroupGemmParams结构体定义 - 用于 grouped gemm masked 的参数
template <typename T, typename OutputType = bhalf_t>
struct GroupGemmParams {
    GroupGemmParams(
        const T* ptr_A,               // input
        const T* ptr_B,               // weight  
        OutputType* ptr_C,            // output
        float* ptr_A_scale,           // input scale
        float* ptr_B_scale,           // weight scale
        const int32_t* masked_m,      // tokens per expert
        uint32_t experts_num,         // num of experts
        uint32_t size_m,              // input size m
        uint32_t size_n,              // output size n
        uint32_t size_k,              // input size k
        uint32_t expected_m_per_group // expected m per group
    )
        : ptr_A(ptr_A),
          ptr_B(ptr_B),
          ptr_C(ptr_C),
          ptr_A_scale(ptr_A_scale),
          ptr_B_scale(ptr_B_scale),
          masked_m(masked_m),
          experts_num(experts_num),
          size_m(size_m),
          size_n(size_n),
          size_k(size_k),
          expected_m_per_group(expected_m_per_group)
    {}

    const T* ptr_A;                    // input
    const T* ptr_B;                    // weight
    OutputType* ptr_C;                 // output
    float* ptr_A_scale;                // input scale
    float* ptr_B_scale;                // weight scale
    const int32_t* masked_m;           // tokens per expert
    uint32_t experts_num;              // num of experts
    uint32_t size_m;                   // input size m
    uint32_t size_n;                   // output size n
    uint32_t size_k;                   // input size k
    uint32_t expected_m_per_group;     // expected m per group
};

///////////////////////////////////////////////////////////////////////launch function declarations///////////////////////////////////////////////////////////////////////////////////////

// 函数声明 - CUDA 版本 decode
template<int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, int STAGES, typename T, typename OutputType>
void launch_grouped_marlin_w8a8_gemm_nt_masked_decode(const GroupGemmParams<T, OutputType>& params);

template<int BLOCK_SIZE_M, int BLOCK_SIZE_N, int BLOCK_SIZE_K, int WARP_M, int WARP_N, int WARP_K, int STAGES, typename T, typename OutputType>
void launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent(const GroupGemmParams<T, OutputType>& params);
///////////////////////////////////////////////////////////////////////kernel maps///////////////////////////////////////////////////////////////////////////////////////

// 定义函数类型
using GroupGemmKernelFunc = std::function<void(const GroupGemmParams<int8_t, bhalf_t>&)>;

// GroupGemm decode 映射
// 配置格式: BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, WARP_M, WARP_N, WARP_K, STAGES
static std::unordered_map<int, GroupGemmKernelFunc> kernel_maps_groupgemm1_decode = {
    //////////////////////////////////////////////////////////////// BLOCK_SIZE_K = 64 ////////////////////////////////////////////////////////////////
    // 基础配置 BLOCK_M=16, BLOCK_N=32, BLOCK_K=64
    //{0, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    
    {0, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 64, 16, 16,  64, 2, int8_t, bhalf_t>(p); }},
    {1, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {2, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 256, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {3, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向两个warp
    {4, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 16,  64, 2, int8_t, bhalf_t>(p); }},
    {5, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {6, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 256, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {7, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向重复算
    {8, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {9, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {10, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 256, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {11, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    // MN 16 64 N方向两个warp+重复算两次
    {12, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {13, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {14, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 256, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {15, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 512, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    // /////////////////////////////////////////////////// warpk 128/////////////////////////////////////////////////////////////
    {16, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 128, 16, 16, 128, 2,int8_t, bhalf_t>(p); }},
    {17, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 256, 16, 16, 128, 2,int8_t, bhalf_t>(p); }},
    {18, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 512, 16, 16, 128, 2,int8_t, bhalf_t>(p); }}, //8提升明显
    {19, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 1024, 16, 16, 128,2, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向两个warp
    {20, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 16, 128, 2,int8_t, bhalf_t>(p); }},
    {21, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 256, 16, 16, 128, 2,int8_t, bhalf_t>(p); }},
    {22, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 128, 2,int8_t, bhalf_t>(p); }},
    {23, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 1024, 16, 16, 128,2, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向重复算
    {24, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {25, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 256, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {26, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {27, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 1024, 16, 32, 128,2,  int8_t, bhalf_t>(p); }},
    // 16 warp
    {28, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 1024, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {29, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 1024, 16, 32, 64, 2, int8_t, bhalf_t>(p); }}, //8提升明显
    {30, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 1024, 16, 16, 128,2,  int8_t, bhalf_t>(p); }},
    {31, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 1024, 16, 32, 128,2,  int8_t, bhalf_t>(p); }},

    {32, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 384, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {33, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 384, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {34, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 384, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {35, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 384, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {36, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 1024, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {37, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 1024, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {38, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {39, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},

    {40, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {41, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 512, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {42, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 256, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {43, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 256, 32, 16, 64, 2, int8_t, bhalf_t>(p); }},

    // MN 16 64 N方向两个warp+重复算两次
    {44, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {45, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 256, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {46, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 512, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {47, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 1024, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},

    {48, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 128, 16,  64, 128, 2, int8_t, bhalf_t>(p); }},
    {49, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 256, 16,  64, 128, 2, int8_t, bhalf_t>(p); }},
    {50, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 512, 16,  64, 128, 2, int8_t, bhalf_t>(p); }},
    {51, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 1024, 16, 64, 128, 2, int8_t, bhalf_t>(p); }},

    {52, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 256, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {53, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 512, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {54, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 1024, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {55, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 2048, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},

    {56, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 256, 16, 32, 256, 2, int8_t, bhalf_t>(p); }}, 
    {57, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {58, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 1024, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {59, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 2048, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    
// stages 4
    {60, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {61, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 128, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {62, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 256, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {63, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 512, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向两个warp
    {64, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {65, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {66, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 256, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {67, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向重复算
    {68, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {69, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {70, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 256, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {71, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    // MN 4, 16 64 N方向两个warp+重复算两次
    {72, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {73, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 128, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {74, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 256, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {75, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 512, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    // /////////////////////////////////////////////////// warpk 128/////////////////////////////////////////////////////////////
    {76, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 128, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    {77, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 256, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    {78, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 512, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向两个warp
    {79, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    {80, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 256, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    {81, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
     // MN 16 32  N方向重复算
    {82, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 32, 128, 4, int8_t, bhalf_t>(p); }},
    {83, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 256, 16, 32, 128, 4, int8_t, bhalf_t>(p); }},
    {84, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 32, 128, 4, int8_t, bhalf_t>(p); }},

    // persistent

    {100 + 0, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 64, 16, 16,  64, 2, int8_t, bhalf_t>(p); }},
    {100 + 1, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 2, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 256, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 3, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 4, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 16,  64, 2, int8_t, bhalf_t>(p); }},
    {100 + 5, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 6, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 256, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 7, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 8, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 9, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 10, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 256, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 11, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 12, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 13, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 14, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 256, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 15, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 512, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 16, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 128, 16, 16, 128, 2,int8_t, bhalf_t>(p); }},
    {100 + 17, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 256, 16, 16, 128, 2,int8_t, bhalf_t>(p); }},
    {100 + 18, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 512, 16, 16, 128, 2,int8_t, bhalf_t>(p); }}, //8提升明显
    {100 + 19, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 1024, 16, 16, 128,2, int8_t, bhalf_t>(p); }},
    {100 + 20, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 16, 128, 2,int8_t, bhalf_t>(p); }},
    {100 + 21, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 256, 16, 16, 128, 2,int8_t, bhalf_t>(p); }},
    {100 + 22, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 128, 2,int8_t, bhalf_t>(p); }},
    {100 + 23, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 1024, 16, 16, 128,2, int8_t, bhalf_t>(p); }},
    {100 + 24, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 25, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 256, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 26, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 27, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 1024, 16, 32, 128,2,  int8_t, bhalf_t>(p); }},
    {100 + 28, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 1024, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 29, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 1024, 16, 32, 64, 2, int8_t, bhalf_t>(p); }}, //8提升明显
    {100 + 30, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 1024, 16, 16, 128,2,  int8_t, bhalf_t>(p); }},
    {100 + 31, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 1024, 16, 32, 128,2,  int8_t, bhalf_t>(p); }},
    {100 + 32, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 384, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 33, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 384, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 34, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 384, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 35, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 384, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 36, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 1024, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 37, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 1024, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 38, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 39, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 40, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 41, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 512, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 42, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 256, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 43, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 256, 32, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 44, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 45, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 256, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 46, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 512, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 47, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 1024, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 48, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 128, 16,  64, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 49, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 256, 16,  64, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 50, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 512, 16,  64, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 51, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 1024, 16, 64, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 52, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 256, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {100 + 53, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 512, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {100 + 54, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 1024, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {100 + 55, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 2048, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {100 + 56, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 256, 16, 32, 256, 2, int8_t, bhalf_t>(p); }}, 
    {100 + 57, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {100 + 58, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 1024, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {100 + 59, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 2048, 16, 32, 256, 2, int8_t, bhalf_t>(p); }},
    {100 + 60, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 61, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 128, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 62, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 256, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 63, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 512, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 64, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 65, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 66, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 256, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 67, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 68, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 69, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 70, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 256, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 71, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 72, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 73, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 128, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 74, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 256, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 75, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 512, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 76, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 128, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    {100 + 77, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 256, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    {100 + 78, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 512, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    {100 + 79, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    {100 + 80, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 256, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    {100 + 81, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 128, 4, int8_t, bhalf_t>(p); }},
    {100 + 82, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 32, 128, 4, int8_t, bhalf_t>(p); }},
    {100 + 83, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 256, 16, 32, 128, 4, int8_t, bhalf_t>(p); }},
    {100 + 84, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 32, 128, 4, int8_t, bhalf_t>(p); }},

    
 
};

static std::unordered_map<int, GroupGemmKernelFunc> kernel_maps_groupgemm2_decode = {
    //////////////////////////////////////////////////////////////// BLOCK_SIZE_K = 64 ////////////////////////////////////////////////////////////////
    // 基础配置 BLOCK_M=16, BLOCK_N=32, BLOCK_K=64
    //{0, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    
    {0, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {1, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向多个warp 2-8
    {2, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {3, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {4, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {5, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {6, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {7, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向重复算 + 多个warp
    {8, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {9, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {10, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {11, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {12, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {13, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {14, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {15, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    // warpk 128
    {16, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {17, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {18, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {19, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {20, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {21, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {22, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {23, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {24, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向重复算 + 多个warp
    {25, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {26, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {27, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {28, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},

    {29, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {30, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {31, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},

    {32, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 384, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {33, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 384, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {34, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 384, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {35, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 384, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},

    {36, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 1024, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {37, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 1024, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {38, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {39, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},

    {40, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 1024, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {41, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 1024, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {42, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {43, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},

    {44, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 128, 16, 64, 128, 2, int8_t, bhalf_t>(p); }},
    {45, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 1024, 128, 16, 64, 128, 2, int8_t, bhalf_t>(p); }},
    {46, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {47, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},

    {48, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 64, 64, 2, int8_t, bhalf_t>(p); }},
    {49, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 64, 64, 2, int8_t, bhalf_t>(p); }},
    {50, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {51, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},

    {52, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 64, 16, 128, 64, 2, int8_t, bhalf_t>(p); }},
    {53, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 64, 16, 128, 64, 2, int8_t, bhalf_t>(p); }},
    {54, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 128, 64, 2, int8_t, bhalf_t>(p); }},
    {55, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 128, 64, 2, int8_t, bhalf_t>(p); }},

    {56, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 128, 16, 64, 128, 2, int8_t, bhalf_t>(p); }},
    {57, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 128, 16, 64, 128, 2, int8_t, bhalf_t>(p); }},
    {58, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 128, 64, 4, int8_t, bhalf_t>(p); }},
    {59, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 128, 64, 4, int8_t, bhalf_t>(p); }},

// stage4
    {60, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 16, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {61, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 64, 16, 128, 64, 4, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向多个warp 2-8
    {62, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {63, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {64, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {65, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {66, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {67, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    // MN 16 32  N方向重复算 + 多个warp
    {68, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {69, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {70, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {71, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 64, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {72, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {73, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {74, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {75, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 128, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    // warpk 128
    {76, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 32, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {77, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {78, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {79, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},

    {80, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 64, 64, 4, int8_t, bhalf_t>(p); }},
    {81, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 64, 64, 4, int8_t, bhalf_t>(p); }},
    {82, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 512, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {83, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 256, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},

    {84, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode<16, 128, 64, 16, 128, 64, 4, int8_t, bhalf_t>(p); }},

    // persistent
    
    {100 + 0, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 1, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 2, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 3, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 4, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 5, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 6, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 7, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 128, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 8, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 9, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 10, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 11, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 12, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 13, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 14, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 15, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 128, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 16, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 17, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 18, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 19, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 20, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 21, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 22, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 23, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 24, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 25, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 26, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 27, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 28, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 29, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 30, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 31, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 32, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 384, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 33, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 384, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 34, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 384, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 35, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 384, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 36, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 1024, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 37, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 1024, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 38, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 39, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 40, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 1024, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 41, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 1024, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 42, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 43, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 512, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 44, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 128, 16, 64, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 45, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 1024, 128, 16, 64, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 46, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 128, 16, 32, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 47, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 128, 16, 16, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 48, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 64, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 49, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 64, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 50, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 32, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 51, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 64, 16, 16, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 52, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 64, 16, 128, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 53, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 64, 16, 128, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 54, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 128, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 55, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 128, 64, 2, int8_t, bhalf_t>(p); }},
    {100 + 56, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 128, 16, 64, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 57, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 128, 16, 64, 128, 2, int8_t, bhalf_t>(p); }},
    {100 + 58, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 128, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 59, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 128, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 60, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 16, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 61, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 64, 16, 128, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 62, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 63, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 64, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 65, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 66, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 67, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 68, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 69, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 70, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 71, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 64, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 72, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 73, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 74, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 75, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 128, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 76, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 32, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 77, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 78, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 79, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 80, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 64, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 81, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 64, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 82, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 512, 64, 16, 32, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 83, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 256, 64, 16, 16, 64, 4, int8_t, bhalf_t>(p); }},
    {100 + 84, [](const GroupGemmParams<int8_t, bhalf_t>& p) { launch_grouped_marlin_w8a8_gemm_nt_masked_decode_persistent<16, 128, 64, 16, 128, 64, 4, int8_t, bhalf_t>(p); }},
};

} // namespace deepgemm
