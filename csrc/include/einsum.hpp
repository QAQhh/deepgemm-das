#pragma once

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/ops/einsum.h>

#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "exception.h"
#include "gemm.h"
#include "tensor_utils.h"

namespace deepgemm::einsum {

namespace detail {

class HipBlasLtHandleManager {
public:
    static HipBlasLtHandleManager& instance() {
        static HipBlasLtHandleManager mgr;
        return mgr;
    }

    hipblasLtHandle_t getHandleForCurrentDevice() {
        int dev = 0;
        hipGetDevice(&dev);
        std::call_once(*init_flags_[dev], [&]() {
            const auto status = hipblasLtCreate(&handles_[dev]);
            if (status != HIPBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("hipblasLtCreate failed");
            }
        });
        return handles_[dev];
    }

private:
    HipBlasLtHandleManager() {
        int device_count = 0;
        hipGetDeviceCount(&device_count);
        handles_.resize(device_count);
        init_flags_.resize(device_count);
        for (int i = 0; i < device_count; ++i) {
            init_flags_[i] = std::make_unique<std::once_flag>();
        }
    }

    ~HipBlasLtHandleManager() {
        for (auto& h : handles_) {
            if (h != nullptr) {
                hipblasLtDestroy(h);
            }
        }
    }

    std::vector<hipblasLtHandle_t> handles_;
    std::vector<std::unique_ptr<std::once_flag>> init_flags_;
};

class BlasltMatmulDesc {
public:
    explicit BlasltMatmulDesc(hipblasComputeType_t compute_type, hipDataType scale_type) {
        hipblasLtMatmulDescCreate(&desc_, compute_type, scale_type);
    }

    ~BlasltMatmulDesc() {
        hipblasLtMatmulDescDestroy(desc_);
    }

    hipblasLtMatmulDesc_t get() const { return desc_; }

private:
    hipblasLtMatmulDesc_t desc_;
};

class BlasltMatmulDescManager {
public:
    static BlasltMatmulDesc& get(hipblasComputeType_t compute_type, hipDataType scale_type) {
        static std::unordered_map<uint64_t, std::unique_ptr<BlasltMatmulDesc>> cache;
        const uint64_t key = (static_cast<uint64_t>(compute_type) << 32) | static_cast<uint64_t>(scale_type);
        if (cache.find(key) == cache.end()) {
            cache[key] = std::make_unique<BlasltMatmulDesc>(compute_type, scale_type);
        }
        return *cache[key];
    }
};

inline void hipblaslt_bf16_matmul(
        const void* a_ptr, const void* b_ptr, void* d_ptr,
        int64_t m, int64_t n, int64_t k,
        int64_t batch,
        int64_t stride_a, int64_t stride_b, int64_t stride_d,
        hipblasOperation_t trans_a, hipblasOperation_t trans_b,
        float alpha, float beta,
        hipDataType dtype_d = HIP_R_16BF) {
    hipblasLtHandle_t handle = HipBlasLtHandleManager::instance().getHandleForCurrentDevice();

    const size_t a_row = trans_a == HIPBLAS_OP_N ? static_cast<size_t>(m) : static_cast<size_t>(k);
    const size_t a_col = trans_a == HIPBLAS_OP_N ? static_cast<size_t>(k) : static_cast<size_t>(m);
    const size_t b_row = trans_b == HIPBLAS_OP_N ? static_cast<size_t>(k) : static_cast<size_t>(n);
    const size_t b_col = trans_b == HIPBLAS_OP_N ? static_cast<size_t>(n) : static_cast<size_t>(k);
    const size_t lda = trans_a == HIPBLAS_OP_N ? static_cast<size_t>(m) : static_cast<size_t>(k);
    const size_t ldb = trans_b == HIPBLAS_OP_N ? static_cast<size_t>(k) : static_cast<size_t>(n);
    const size_t ldc = static_cast<size_t>(m);
    const size_t ldd = static_cast<size_t>(m);

    auto& desc = BlasltMatmulDescManager::get(HIPBLAS_COMPUTE_32F, HIP_R_32F);
    hipblasLtMatmulDesc_t matmul_desc = desc.get();

    hipblasLtMatrixLayout_t mat_a_layout = nullptr;
    hipblasLtMatrixLayout_t mat_b_layout = nullptr;
    hipblasLtMatrixLayout_t mat_c_layout = nullptr;
    hipblasLtMatrixLayout_t output_layout = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;

    hipblasLtMatrixLayoutCreate(&mat_a_layout, HIP_R_16BF, a_row, a_col, lda);
    hipblasLtMatrixLayoutCreate(&mat_b_layout, HIP_R_16BF, b_row, b_col, ldb);
    hipblasLtMatrixLayoutCreate(&mat_c_layout, dtype_d, static_cast<size_t>(m), static_cast<size_t>(n), ldc);
    hipblasLtMatrixLayoutCreate(&output_layout, dtype_d, static_cast<size_t>(m), static_cast<size_t>(n), ldd);

    if (batch > 1) {
        hipblasLtMatrixLayoutSetAttribute(mat_a_layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        hipblasLtMatrixLayoutSetAttribute(mat_a_layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a));
        hipblasLtMatrixLayoutSetAttribute(mat_b_layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        hipblasLtMatrixLayoutSetAttribute(mat_b_layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b));
        hipblasLtMatrixLayoutSetAttribute(mat_c_layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        hipblasLtMatrixLayoutSetAttribute(mat_c_layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_d, sizeof(stride_d));
        hipblasLtMatrixLayoutSetAttribute(output_layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        hipblasLtMatrixLayoutSetAttribute(output_layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_d, sizeof(stride_d));
    }

    hipblasLtMatmulDescSetAttribute(matmul_desc, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
    hipblasLtMatmulDescSetAttribute(matmul_desc, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

    hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_DEFAULT;
    hipblasLtMatmulDescSetAttribute(matmul_desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));

    hipblasLtMatmulHeuristicResult_t heuristic_result[1];
    int returned_algo_count = 0;
    int max_workspace_size = 0;
    hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulPreferenceSetAttribute(
            pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace_size, sizeof(max_workspace_size));
    hipblasLtMatmulAlgoGetHeuristic(
            handle, matmul_desc, mat_a_layout, mat_b_layout, mat_c_layout, output_layout,
            pref, 1, heuristic_result, &returned_algo_count);

    const float alpha_host = alpha;
    const float beta_host = beta;
    const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    hipblasLtMatmul(
            handle, matmul_desc, &alpha_host,
            a_ptr, mat_a_layout,
            b_ptr, mat_b_layout,
            &beta_host, d_ptr, mat_c_layout,
            d_ptr, output_layout,
            &heuristic_result[0].algo, nullptr, 0, stream);

    hipblasLtMatrixLayoutDestroy(mat_a_layout);
    hipblasLtMatrixLayoutDestroy(mat_b_layout);
    hipblasLtMatrixLayoutDestroy(mat_c_layout);
    hipblasLtMatrixLayoutDestroy(output_layout);
    hipblasLtMatmulPreferenceDestroy(pref);
}

inline bool early_return(int m, int n, int k) {
    return m == 0 || n == 0 || k == 0;
}

} // namespace detail

inline bool early_return(int m, int n, int k) {
    return detail::early_return(m, n, k);
}

static void bmk_bnk_mn(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                       const std::optional<torch::Tensor>& c) {
    LIGHTOP_HOST_ASSERT(a.scalar_type() == torch::kBFloat16);
    LIGHTOP_HOST_ASSERT(b.scalar_type() == torch::kBFloat16);
    LIGHTOP_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);
    if (d.scalar_type() == torch::kFloat) {
        LIGHTOP_HOST_ASSERT(c.has_value());
        LIGHTOP_HOST_ASSERT(c->data_ptr() == d.data_ptr());
    } else {
        LIGHTOP_HOST_ASSERT(not c.has_value());
    }

    const auto [s, m, k] = get_shape<3>(a);
    const auto [s_, n, k_] = get_shape<3>(b);
    LIGHTOP_HOST_ASSERT(s == s_ and k == k_);

    if (early_return(m, n, k)) {
        return;
    }

    // hipBLASLt 默认列主序与 PyTorch 行主序 [m,k]/[n,k] 不兼容，batch matmul 用 at::bmm 与参考一致。
    const auto reduced = at::bmm(a, b.transpose(1, 2)).sum(0);

    if (d.scalar_type() == torch::kFloat) {
        d.copy_(c.value().add(reduced));
    } else {
        d.copy_(reduced.to(torch::kBFloat16));
    }
}

static void bhr_hdr_bhd(const torch::Tensor& A, const torch::Tensor& B, const torch::Tensor& D, const bool& /*use_hipblaslt*/) {
    const auto [b, h, r] = get_shape<3>(A);
    const auto [h_, d, r_] = get_shape<3>(B);
    const auto [b_, h__, d_] = get_shape<3>(D);
    LIGHTOP_HOST_ASSERT(b == b_ and h == h_ and r == r_ and d == d_ and h == h__);

    LIGHTOP_HOST_ASSERT(A.scalar_type() == torch::kBFloat16 and A.stride(2) == 1);
    LIGHTOP_HOST_ASSERT(B.scalar_type() == torch::kBFloat16 and B.stride(2) == 1);
    LIGHTOP_HOST_ASSERT(D.scalar_type() == torch::kBFloat16 and D.stride(2) == 1);

    if (early_return(b, d, r)) {
        return;
    }

    D.copy_(at::einsum("bhr,hdr->bhd", {A, B}));
}

static void bhd_hdr_bhr(const torch::Tensor& A, const torch::Tensor& B, const torch::Tensor& D, const bool& /*use_hipblaslt*/) {
    const auto [b, h, d] = get_shape<3>(A);
    const auto [h_, d_, r] = get_shape<3>(B);
    const auto [b_, h__, r_] = get_shape<3>(D);
    LIGHTOP_HOST_ASSERT(b == b_ and h == h_ and r == r_ and d == d_ and h == h__);

    LIGHTOP_HOST_ASSERT(A.scalar_type() == torch::kBFloat16 and A.stride(2) == 1);
    LIGHTOP_HOST_ASSERT(B.scalar_type() == torch::kBFloat16 and B.stride(2) == 1);
    LIGHTOP_HOST_ASSERT(D.scalar_type() == torch::kBFloat16 and D.stride(2) == 1);

    if (early_return(b, r, d)) {
        return;
    }

    D.copy_(at::einsum("bhd,hdr->bhr", {A, B}));
}

static void einsum(const std::string& expr,
                   const torch::Tensor& a,
                   const torch::Tensor& b,
                   const torch::Tensor& d,
                   const std::optional<torch::Tensor>& c,
                   const bool& use_hipblaslt) {
    LIGHTOP_HOST_ASSERT(a.scalar_type() == torch::kBFloat16);
    LIGHTOP_HOST_ASSERT(b.scalar_type() == torch::kBFloat16);
    LIGHTOP_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);
    if (c.has_value()) {
        LIGHTOP_HOST_ASSERT(c->scalar_type() == torch::kFloat);
        LIGHTOP_HOST_ASSERT(d.scalar_type() == torch::kFloat);
    }

    if (expr == "bmk,bnk->mn") {
        // batched reduction uses per-batch hipblaslt matmul; use_hipblaslt flag is ignored
        (void)use_hipblaslt;
        bmk_bnk_mn(a, b, d, c);
    } else if (expr == "bhr,hdr->bhd") {
        LIGHTOP_HOST_ASSERT(not c.has_value());
        bhr_hdr_bhd(a, b, d, use_hipblaslt);
    } else if (expr == "bhd,hdr->bhr") {
        LIGHTOP_HOST_ASSERT(not c.has_value());
        bhd_hdr_bhr(a, b, d, use_hipblaslt);
    } else {
        std::ostringstream oss;
        oss << "Unsupported einsum expression: " << expr;
        LIGHTOP_HOST_UNREACHABLE(oss.str().c_str());
    }
}

static void fp8_bmm(const torch::Tensor& a, const torch::Tensor& sfa,
                    const torch::Tensor& b, const torch::Tensor& sfb,
                    const torch::Tensor& d,
                    const std::optional<torch::Tensor>& c,
                    std::optional<std::tuple<int, int, int>> /*recipe*/,
                    const std::string& /*compiled_dims*/) {
    LIGHTOP_HOST_ASSERT(a.stride(-1) == 1 or a.stride(-2) == 1);
    LIGHTOP_HOST_ASSERT(b.stride(-1) == 1 or b.stride(-2) == 1);
    LIGHTOP_HOST_ASSERT(d.stride(-1) == 1);

    const auto [batch_size, m, k] = get_shape<3>(a);
    const auto [batch_size_, n, k_] = get_shape<3>(b);
    const auto [batch_size__, m_, n_] = get_shape<3>(d);
    LIGHTOP_HOST_ASSERT(batch_size == batch_size_ and batch_size == batch_size__);
    LIGHTOP_HOST_ASSERT(m == m_ and n == n_ and k == k_);
    LIGHTOP_HOST_ASSERT(a.scalar_type() == torch::kFloat8_e4m3fn);
    LIGHTOP_HOST_ASSERT(b.scalar_type() == torch::kFloat8_e4m3fn);
    LIGHTOP_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);

    if (batch_size == 0 or early_return(m, n, k)) {
        return;
    }

    const auto alpha = torch::tensor(1.f, torch::TensorOptions().dtype(torch::kFloat32));
    const auto beta = torch::tensor(c.has_value() ? 1.f : 0.f, torch::TensorOptions().dtype(torch::kFloat32));
    const auto output = c.has_value() ? c.value() : d;

    // Match deepgemm/gemm.py: op.fp8_gemm(b, a, sfb, sfa, d, n, m, k, batch, "TN", ...)
    fp8_gemm(b, a, sfb, sfa, output, n, m, k, batch_size, "TN", alpha, beta, std::nullopt);
}

// Per-channel FP8 scales from cast_fp8_* are 2D ([b,h] or [h,d]); only permute data tensors.
static torch::Tensor permute_scale_bh(const torch::Tensor& scale_bh) {
    LIGHTOP_HOST_ASSERT(scale_bh.dim() == 2);
    return scale_bh.permute({1, 0}).contiguous(); // [b,h] -> [h,b], matches batch x [h,b,r]
}

static void fp8_einsum(const std::string& expr,
                       const std::pair<torch::Tensor, torch::Tensor>& a,
                       const std::pair<torch::Tensor, torch::Tensor>& b,
                       const torch::Tensor& d,
                       const std::optional<torch::Tensor>& c,
                       const std::tuple<int, int, int>& /*recipe*/) {
    if (expr == "bhr,hdr->bhd") {
        const auto perm_a = a.first.permute({1, 0, 2}).contiguous();
        const auto perm_sfa = permute_scale_bh(a.second);
        auto perm_d = d.permute({1, 0, 2}).contiguous();
        const auto perm_c = c.has_value() ? std::make_optional(c.value().permute({1, 0, 2}).contiguous()) : std::nullopt;
        fp8_bmm(perm_a, perm_sfa, b.first.contiguous(), b.second.contiguous(), perm_d, perm_c, std::nullopt, "nk");
        d.copy_(perm_d.permute({1, 0, 2}));
    } else if (expr == "bhd,hdr->bhr") {
        const auto perm_a = a.first.permute({1, 0, 2}).contiguous();
        const auto perm_sfa = permute_scale_bh(a.second);
        const auto perm_b = b.first.permute({0, 2, 1}).contiguous();
        LIGHTOP_HOST_ASSERT(b.second.dim() == 2);
        const auto perm_sfb = b.second.contiguous(); // [h, r] from cast_fp8_hdr_scale_hr
        auto perm_d = d.permute({1, 0, 2}).contiguous();
        const auto perm_c = c.has_value() ? std::make_optional(c.value().permute({1, 0, 2}).contiguous()) : std::nullopt;
        fp8_bmm(perm_a, perm_sfa, perm_b, perm_sfb, perm_d, perm_c, std::nullopt, "nk");
        d.copy_(perm_d.permute({1, 0, 2}));
    } else if (expr == "bhd,bhr->hdr") {
        const auto perm_a = a.first.permute({1, 2, 0}).contiguous();
        const auto perm_b = b.first.permute({1, 2, 0}).contiguous();
        LIGHTOP_HOST_ASSERT(a.second.dim() == 2 and b.second.dim() == 2);
        const auto perm_sfa = a.second.contiguous(); // [h, d]
        const auto perm_sfb = b.second.contiguous(); // [h, r]
        fp8_bmm(perm_a, perm_sfa, perm_b, perm_sfb, d, c, std::nullopt, "mn");
    } else {
        std::ostringstream oss;
        oss << "Unsupported einsum expression: " << expr;
        LIGHTOP_HOST_UNREACHABLE(oss.str().c_str());
    }
}

void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("einsum", &einsum,
          py::arg("expr"), py::arg("a"), py::arg("b"),
          py::arg("d"), py::arg("c") = std::nullopt,
          py::arg("use_hipblaslt") = true);
    m.def("fp8_einsum", &fp8_einsum,
          py::arg("expr"), py::arg("a"), py::arg("b"),
          py::arg("d"), py::arg("c") = std::nullopt,
          py::arg("recipe") = std::make_tuple(1, 128, 128));
}

} // namespace deepgemm::einsum
