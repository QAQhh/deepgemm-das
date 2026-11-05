// SPDX-License-Identifier: MIT
// Stub definitions for the gfx936 kernel library.
//
// The main library references the full DeepGEMM op symbol set, so every
// per-arch kernel library must export all of them. This file defines the
// symbols whose real kernels live in the gfx938-only source group
// (see SOURCE_GROUPS in setup.py). Each stub only raises a TORCH_CHECK
// error; there is no HIP/torch business logic here.
//
// Signatures are copied verbatim from the declaring headers (or the real
// definition sites) so the C++ mangled names match across shared objects.
#include <torch/extension.h>

#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "kernel_registry_decls.h"

#include "asm_m_grouped_w8a8_gemm_nt_contiguous.h"
#include "gemm.h"
#include "tf32_hc_pernorm_gemm.h"
#include "einsum.h"
#include "mega_mhc.h"

namespace {

[[noreturn]] void unsupported_unbuilt_op(const char* op_name) {
    TORCH_CHECK(false, op_name,
                " was not built for this GPU architecture's DeepGEMM kernel library");
}

}  // namespace

namespace deepgemm {

namespace mega_mhc {

void mega_mhc_launch_gfx938(const MegaMhcLaunchArgs&) {
    unsupported_unbuilt_op("mega_mhc");
}

void mega_mhc_pack_fn_gfx938(const MegaMhcLaunchArgs&) {
    unsupported_unbuilt_op("mega_mhc_prepare_fn");
}

}

// real definition: csrc/arch/gfx938/asm_m_grouped_fp8_gemm_nt_contiguous.cu
torch::Tensor m_grouped_fp8_gemm_nt_contiguous(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor m_indices,
    int mode) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)m_indices; (void)mode;
    unsupported_unbuilt_op("m_grouped_fp8_gemm_nt_contiguous");
}

// real definition: csrc/arch/gfx938/fp8_gemm.cu
void fp8_gemm(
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
    (void)mat_a; (void)mat_b; (void)scale_a; (void)scale_b; (void)output;
    (void)m; (void)n; (void)k; (void)batch; (void)transpose_flag;
    (void)alpha; (void)beta; (void)bias;
    unsupported_unbuilt_op("fp8_gemm");
}

// real definition: csrc/arch/gfx938/fp8_gemm_hipc.cu
void fp8_gemm_hipc(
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
    (void)mat_a; (void)mat_b; (void)scale_a; (void)scale_b; (void)output;
    (void)m; (void)n; (void)k; (void)batch; (void)transpose_flag;
    (void)alpha; (void)beta; (void)bias;
    unsupported_unbuilt_op("fp8_gemm_hipc");
}

// real definition: csrc/arch/gfx938/tf32_hc_pernorm_gemm.cu
void tf32_hc_pernorm_gemm(
    const torch::Tensor& A,
    const torch::Tensor& B,
    const torch::Tensor& D,
    const torch::Tensor& sqr_sum,
    const std::optional<int>& num_splits) {
    (void)A; (void)B; (void)D; (void)sqr_sum; (void)num_splits;
    unsupported_unbuilt_op("tf32_hc_pernorm_gemm");
}

// real definition: csrc/arch/gfx938/einsum.cu
namespace einsum {

void einsum(const std::string& expr,
            const torch::Tensor& a,
            const torch::Tensor& b,
            const torch::Tensor& d,
            const std::optional<torch::Tensor>& c) {
    (void)expr; (void)a; (void)b; (void)d; (void)c;
    unsupported_unbuilt_op("einsum");
}

void fp8_einsum(const std::string& expr,
                const std::pair<torch::Tensor, torch::Tensor>& a,
                const std::pair<torch::Tensor, torch::Tensor>& b,
                const torch::Tensor& d,
                const std::optional<torch::Tensor>& c,
                const std::tuple<int, int, int>& recipe) {
    (void)expr; (void)a; (void)b; (void)d; (void)c; (void)recipe;
    unsupported_unbuilt_op("fp8_einsum");
}

}  // namespace einsum

}  // namespace deepgemm

// --- kernel_registry_decls.h symbols without a gfx936 definition

// real definition: csrc/arch/gfx938/m_grouped_fp8_gemm_nt_contiguous/dispatch.inc.cuh
namespace m_grouped_fp8_contiguous {

torch::Tensor m_grouped_fp8_gemm_nt_contiguous(torch::Tensor input,
                                                torch::Tensor b_qweight,
                                                torch::Tensor output,
                                                torch::Tensor a_scale,
                                                torch::Tensor b_scale,
                                                torch::Tensor m_indices,
                                                int64_t block_m,
                                                int64_t block_n,
                                                int64_t n_loop_num) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)m_indices; (void)block_m; (void)block_n; (void)n_loop_num;
    unsupported_unbuilt_op("m_grouped_fp8_gemm_nt_contiguous");
}

}  // namespace m_grouped_fp8_contiguous

// real definitions: csrc/arch/gfx938/m_grouped_fp8_gemm_nt_contiguous.cu
namespace m_grouped_fp8_contig {

torch::Tensor m_grouped_fp8_gemm_nt_contiguous_marlin(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor m_indices,
    int64_t mode,
    int64_t n_loop_num) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)m_indices; (void)mode; (void)n_loop_num;
    unsupported_unbuilt_op("m_grouped_fp8_gemm_nt_contiguous_marlin");
}

}  // namespace m_grouped_fp8_contig

// real definition: csrc/include/m_grouped_i8_gemm_nt_contiguous/dispatch.inc.cuh
// (compiled into the gfx938 kernel library)
namespace m_grouped_i8_contiguous {

torch::Tensor m_grouped_i8_gemm_nt_contiguous(torch::Tensor input,
                                               torch::Tensor b_qweight,
                                               torch::Tensor output,
                                               torch::Tensor a_scale,
                                               torch::Tensor b_scale,
                                               torch::Tensor m_indices,
                                               int64_t block_m,
                                               int64_t block_n,
                                               int64_t n_loop_num) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)m_indices; (void)block_m; (void)block_n; (void)n_loop_num;
    unsupported_unbuilt_op("m_grouped_i8_gemm_nt_contiguous");
}

}  // namespace m_grouped_i8_contiguous

// real definition: csrc/arch/gfx938/moe_w8a8_marlin_prefill_down_fp8.cu
namespace moe_marlin {

torch::Tensor moe_marlin_w8a8_gemm2_prefill_down_fp8(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t top_k,
    int64_t real_topk) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale; (void)b_scale;
    (void)topk_weights; (void)sorted_token_ids; (void)expert_ids; (void)num_tokens_post_pad;
    (void)top_k; (void)real_topk;
    unsupported_unbuilt_op("moe_marlin_w8a8_gemm2_prefill_down_fp8");
}

}  // namespace moe_marlin

// real definition: csrc/arch/gfx938/m_grouped_fp8_gemm_nt_masked_pair32/dispatch.inc.cuh
namespace m_grouped_fp8_gemm_nt_masked_pair32 {

std::tuple<int64_t, int64_t> m_grouped_fp8_gemm_nt_masked_pair32(torch::Tensor input,
                                                torch::Tensor b_qweight,
                                                torch::Tensor a_scale,
                                                torch::Tensor b_scale,
                                                torch::Tensor masked_m,
                                                torch::Tensor output,
                                                bool enable_overlap,
                                                torch::Tensor signal,
                                                int64_t mode) {
    (void)input; (void)b_qweight; (void)a_scale; (void)b_scale;
    (void)masked_m; (void)output; (void)enable_overlap; (void)signal; (void)mode;
    unsupported_unbuilt_op("m_grouped_fp8_gemm_nt_masked_pair32");
}

}  // namespace m_grouped_fp8_gemm_nt_masked_pair32

// real definition: csrc/arch/gfx938/m_grouped_fp8_gemm_nt_contiguous_wasp_pair32/dispatch.inc.cuh
namespace m_grouped_fp8_gemm_nt_contiguous_wasp_pair32 {

torch::Tensor m_grouped_fp8_gemm_nt_contiguous_wasp_pair32(torch::Tensor input,
                                                torch::Tensor b_qweight,
                                                torch::Tensor output,
                                                torch::Tensor a_scale,
                                                torch::Tensor b_scale,
                                                torch::Tensor m_indices,
                                                int64_t mode) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)m_indices; (void)mode;
    unsupported_unbuilt_op("m_grouped_fp8_gemm_nt_contiguous_wasp_pair32");
}

}  // namespace m_grouped_fp8_gemm_nt_contiguous_wasp_pair32
