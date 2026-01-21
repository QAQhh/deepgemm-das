#include <hip/hip_runtime.h>
#include "hipblaslt/hipblaslt.h"
#include <hip/hip_bf16.h>
#include <library_types.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>

#include <torch/extension.h>

#include <mutex>
#include <unordered_map>
#include <vector>
#include <tuple>
#include <sstream>


hipblasOperation_t get_transpose(char trans){
    if(trans == 'N' || trans == 'n')
        return HIPBLAS_OP_N;           
    else
        return HIPBLAS_OP_T;
}

#define MAX_GPU 16

class BlasltHandle {
public:
    static hipblasLtHandle_t get() {
        int dev;
        hipGetDevice(&dev);
        hipSetDevice(dev);
        std::call_once(init_flags_[dev], [&](){
             hipblasLtCreate(&handles_[dev]);
        });
        return handles_[dev];
    }

    static void destroy_all() {
        for (int i = 0; i < MAX_GPU; ++i) {
            if (handles_[i]) {
                hipblasLtDestroy(handles_[i]);
                handles_[i] = nullptr;
            }
        }
    }

private:
    static inline std::once_flag init_flags_[MAX_GPU];
    static inline hipblasLtHandle_t handles_[MAX_GPU] = {nullptr};
};

class BlasltMatmulDesc {
public:
    static hipblasLtMatmulDesc_t get() {
        int dev;
        hipGetDevice(&dev);
        hipSetDevice(dev);
        std::call_once(init_flags_[dev], [&](){
            hipblasLtMatmulDescCreate(&desc_[dev], HIPBLAS_COMPUTE_32I, HIP_R_32F);
            hipblasLtMatmulDescSetAttribute(desc_[dev],
                    HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, (void*)&mode_, sizeof(void*));
            hipblasLtMatmulDescSetAttribute(desc_[dev],
                    HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, (void*)&mode_, sizeof(void*));
            hipblasLtMatmulDescSetAttribute(desc_[dev], 
                    HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a_, sizeof(int32_t));
            hipblasLtMatmulDescSetAttribute(desc_[dev], 
                    HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b_, sizeof(int32_t));
        });
        return desc_[dev];
    }
private:
    static inline hipblasOperation_t trans_a_ = HIPBLAS_OP_T;
    static inline hipblasOperation_t trans_b_ = HIPBLAS_OP_N;
    static inline hipblasLtMatmulMatrixScale_t mode_ = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    static inline std::once_flag init_flags_[MAX_GPU];
    static inline hipblasLtMatmulDesc_t desc_[MAX_GPU] = {nullptr};

};


hipDataType getDataType(const at::Tensor& t )
{
    switch (t.scalar_type())
    {
        case at::kHalf:           return HIP_R_16F;
        case at::kBFloat16:       return HIP_R_16BF;
        case at::kFloat:          return HIP_R_32F;
        case at::kDouble:         return HIP_R_64F;
        case at::kChar:           return HIP_R_8I;
        case at::kInt:            return HIP_R_32I;
        case at::kFloat8_e4m3fn:  return HIP_R_8F_E4M3;
        case at::kFloat8_e5m2:    return HIP_R_8F_E5M2;
        default:
            std::cerr << "Unsupported tensor dtype for hipDataType" << std::endl;
            std::exit(EXIT_FAILURE); 
    }
  
}


namespace deepgemm {
void fp8_gemm_nt(
                    torch::Tensor mat_a,
                    torch::Tensor mat_b,
                    torch::Tensor scale_a,
                    torch::Tensor scale_b,
                    torch::Tensor output,
                    const int64_t m, 
                    const int64_t n, 
                    const int64_t k, 
                    const int64_t batch,
                    const std::string& transpose_flag,
                    const torch::Tensor& alpha,
                    const torch::Tensor& beta,
                    const std::optional<torch::Tensor>& bias) {
    hipblasLtHandle_t handle = BlasltHandle::get();
    hipblasOperation_t trans_a = get_transpose(transpose_flag[0]);
    hipblasOperation_t trans_b = get_transpose(transpose_flag[1]);

    int64_t stride_a = n * k;
    int64_t stride_b = m * k;
    int64_t stride_c = m * n;
    int64_t stride_output = m * n;

    size_t row_a = k;
    size_t col_a = n;
    size_t row_b = k;
    size_t col_b = m;
    size_t lda = k;
    size_t ldb = k;
    size_t ldc = n;
    size_t ldd = n;

    hipDataType A_type = getDataType(mat_a);
    hipDataType B_type = getDataType(mat_b);
    hipDataType C_type = getDataType(output);
    hipDataType D_type = getDataType(output);

    if(A_type == HIP_R_8I &&  B_type == HIP_R_8I ) {
        C_type= HIP_R_32I;
    }

    hipblasLtMatrixLayout_t mat_a_layout, mat_b_layout, mat_c_layout, output_layout;
    hipblasLtMatrixLayoutCreate(&mat_a_layout, A_type, row_a, col_a, lda);
    hipblasLtMatrixLayoutCreate(&mat_b_layout, B_type, row_b, col_b, ldb);
    hipblasLtMatrixLayoutCreate(&mat_c_layout, C_type, n, m, ldc);
    hipblasLtMatrixLayoutCreate(&output_layout, D_type, n, m, ldd);

    hipblasLtMatrixLayoutSetAttribute(mat_a_layout, 
            HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, 
            &batch, sizeof(int32_t));
    hipblasLtMatrixLayoutSetAttribute(mat_a_layout, 
            HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, 
            &(stride_a), sizeof(int64_t));

    hipblasLtMatrixLayoutSetAttribute(mat_b_layout, 
            HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, 
            &batch, sizeof(int32_t));
    hipblasLtMatrixLayoutSetAttribute(mat_b_layout, 
            HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, 
            &(stride_b), sizeof(int64_t));

    hipblasLtMatrixLayoutSetAttribute(mat_c_layout, 
            HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, 
            &batch, sizeof(int32_t));
    hipblasLtMatrixLayoutSetAttribute(mat_c_layout, 
            HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, 
            &(stride_c), sizeof(int64_t));

    hipblasLtMatrixLayoutSetAttribute(output_layout, 
            HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, 
            &batch, sizeof(int32_t));
    hipblasLtMatrixLayoutSetAttribute(output_layout, 
            HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, 
            &(stride_output), sizeof(int64_t));

    hipblasLtMatmulDesc_t matmul_desc = BlasltMatmulDesc::get();

    void* scale_a_ptr = reinterpret_cast<void*>(scale_a.data_ptr());
    void* scale_b_ptr = reinterpret_cast<void*>(scale_b.data_ptr());

    hipblasLtMatmulDescSetAttribute(matmul_desc, 
            HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, 
            reinterpret_cast<void*>(&scale_a_ptr), 
            sizeof(void*));
    hipblasLtMatmulDescSetAttribute(matmul_desc,
            HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, 
            reinterpret_cast<void*>(&scale_b_ptr), 
            sizeof(void*));

    if (bias.has_value()) {
        hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_BIAS;
        void* bias_ptr = reinterpret_cast<void*>(bias.value().data_ptr());
        hipDataType bias_type = HIP_R_16BF;
        hipblasLtMatmulDescSetAttribute(matmul_desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(int32_t));
        hipblasLtMatmulDescSetAttribute(matmul_desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(int32_t));
        hipblasLtMatmulDescSetAttribute(matmul_desc,
                HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                reinterpret_cast<void*>(&bias_ptr),
                sizeof(void*));
    }

    hipblasLtMatmulHeuristicResult_t heuristicResult[1];
    hipblasLtMatmulPreference_t pref;
    int returnedAlgoCount = 0;
    hipblasLtMatmulPreferenceCreate(&pref);
    int max_workspace_size=0;
    hipblasLtMatmulPreferenceSetAttribute(
            pref, 
            HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, 
            &max_workspace_size, 
            sizeof(max_workspace_size));
    auto ret = hipblasLtMatmulAlgoGetHeuristic(
            handle, matmul_desc, 
            mat_a_layout, mat_b_layout, mat_c_layout, output_layout, 
            pref, 1, heuristicResult, &returnedAlgoCount);

    void* mat_c_fake_ptr = reinterpret_cast<void*>(0x01);
    const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    hipblasLtMatmul(
            handle, matmul_desc, alpha.data_ptr(), 
            mat_a.data_ptr(), mat_a_layout,
            mat_b.data_ptr(), mat_b_layout,
            beta.data_ptr(),
            mat_c_fake_ptr, mat_c_layout,
            output.data_ptr(), output_layout,
            &heuristicResult[0].algo, nullptr, 0, stream);
    hipblasLtMatrixLayoutDestroy(mat_a_layout);
    hipblasLtMatrixLayoutDestroy(mat_b_layout);
    hipblasLtMatrixLayoutDestroy(mat_c_layout);
    hipblasLtMatrixLayoutDestroy(output_layout);
    hipblasLtMatmulPreferenceDestroy(pref);
    return ;
}
}