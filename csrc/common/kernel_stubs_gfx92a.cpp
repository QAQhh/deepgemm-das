// SPDX-License-Identifier: MIT
// Stub definitions for the gfx92a kernel library.
//
// The main library references the full DeepGEMM op symbol set, so every
// per-arch kernel library must export all of them. This file defines the
// symbols whose real kernels live outside the gfx92a source group
// (see SOURCE_EXCLUDED_ARCHS / SOURCE_GROUPS in setup.py). Each stub only
// raises a TORCH_CHECK error; there is no HIP/torch business logic here.
//
// Signatures are copied verbatim from the declaring headers (or the real
// definition sites) so the C++ mangled names match across shared objects.
#include <torch/extension.h>

#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "kernel_registry_decls.h"

#include "asm_m_grouped_w8a8_gemm_nt_contiguous.h"
#include "asm_m_grouped_w16a16_gemm_nt_contiguous.h"
#include "gemm.h"
#include "m_grouped_gemm_nt_masked.h"
#include "tf32_hc_pernorm_gemm.h"
#include "einsum.h"
#include "paged_mqa_logits/dispatch.h"
#include "paged_mqa_logits/paged_sparse_mqa.h"
#include "mega_mhc.h"

namespace {

[[noreturn]] void unsupported_unbuilt_op(const char* op_name) {
    TORCH_CHECK(false, op_name,
                " was not built for this GPU architecture's DeepGEMM kernel library");
}

}  // namespace

namespace deepgemm {

namespace mega_mhc {

void mega_mhc_launch(const MegaMhcLaunchArgs&) {
    unsupported_unbuilt_op("mega_mhc");
}

void mega_mhc_pack_fn(const MegaMhcLaunchArgs&) {
    unsupported_unbuilt_op("mega_mhc_prepare_fn");
}

}  // namespace mega_mhc

// --- asm_m_grouped_w8a8_gemm_nt_contiguous.h
// real definition: csrc/arch/gfx936_gfx938_shared/asm_m_grouped_w8a8_gemm_nt_contiguous.cu
torch::Tensor m_grouped_w8a8_gemm_nt_nopad_contiguous(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor m_indices,
    torch::Tensor token_per_expert) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)m_indices; (void)token_per_expert;
    unsupported_unbuilt_op("m_grouped_w8a8_gemm_nt_nopad_contiguous");
}

// real definition: csrc/arch/gfx936_gfx938_shared/asm_m_grouped_w8a8_gemm_nt_contiguous.cu
torch::Tensor m_grouped_w8a8_gemm_nt_contiguous(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor m_indices,
    int mode) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)m_indices; (void)mode;
    unsupported_unbuilt_op("m_grouped_w8a8_gemm_nt_contiguous");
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

// --- m_grouped_gemm_nt_masked.h
// real definition: csrc/arch/gfx936_gfx938_shared/m_grouped_w8a8_gemm_nt_masked.cu
torch::Tensor m_grouped_marlin_w8a8_gemm_nt_compact_masked(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor masked_m,
    torch::Tensor expert_offsets,
    int expected_m_per_group) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)masked_m; (void)expert_offsets; (void)expected_m_per_group;
    unsupported_unbuilt_op("m_grouped_marlin_w8a8_gemm_nt_compact_masked");
}

// real definition: csrc/arch/gfx936_gfx938_shared/m_grouped_w4a8_gemm_nt_masked.cu
torch::Tensor m_grouped_marlin_w4a8_gemm_nt_masked(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor masked_m,
    int expected_m_per_group,
    int mode) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)masked_m; (void)expected_m_per_group; (void)mode;
    unsupported_unbuilt_op("m_grouped_marlin_w4a8_gemm_nt_masked");
}

// real definition: csrc/arch/gfx936_gfx938_shared/m_grouped_w8a8_gemm_nt_masked.cu
torch::Tensor m_grouped_marlin_w8a8_gemm_nt_masked(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor masked_m,
    int expected_m_per_group,
    int mode) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)masked_m; (void)expected_m_per_group; (void)mode;
    unsupported_unbuilt_op("m_grouped_marlin_w8a8_gemm_nt_masked");
}

// real definition: csrc/arch/gfx936_gfx938_shared/m_grouped_bf16_gemm_nt_masked.cu
torch::Tensor m_grouped_bf16_gemm_nt_masked(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor masked_m,
    int expected_m_per_group,
    int mode) {
    (void)input; (void)b_qweight; (void)output; (void)masked_m;
    (void)expected_m_per_group; (void)mode;
    unsupported_unbuilt_op("m_grouped_bf16_gemm_nt_masked");
}

// real definition: csrc/arch/gfx936_gfx938_shared/low_latency_grouped_gemm.cu
torch::Tensor group_gemm_fp8_masked(
    const torch::Tensor& matrix_a,
    const torch::Tensor& matrix_b,
    const torch::Tensor& matri_a_scale,
    const torch::Tensor& matrixb_scale,
    const torch::Tensor& actual_tokens,
    torch::Tensor& matrix_c,
    int64_t max_tokens,
    int64_t experts,
    int64_t cu_s,
    bool block_wise,
    bool b_overlap,
    const c10::optional<torch::Tensor>& signal,
    int64_t mode) {
    (void)matrix_a; (void)matrix_b; (void)matri_a_scale; (void)matrixb_scale;
    (void)actual_tokens; (void)matrix_c; (void)max_tokens; (void)experts;
    (void)cu_s; (void)block_wise; (void)b_overlap; (void)signal; (void)mode;
    unsupported_unbuilt_op("group_gemm_fp8_masked");
}

// real definition: csrc/arch/gfx936_gfx938_shared/asm_m_grouped_w16a16_gemm_nt_contiguous.cu
torch::Tensor m_grouped_w16a16_gemm_nt_contiguous(
    torch::Tensor input,
    torch::Tensor b_qweight,
    torch::Tensor output,
    torch::Tensor a_scale,
    torch::Tensor b_scale,
    torch::Tensor m_indices,
    int mode) {
    (void)input; (void)b_qweight; (void)output; (void)a_scale;
    (void)b_scale; (void)m_indices; (void)mode;
    unsupported_unbuilt_op("m_grouped_w16a16_gemm_nt_contiguous");
}

// --- gemm.h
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

// --- tf32_hc_pernorm_gemm.h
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

// --- einsum.h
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

// --- paged_mqa_logits/dispatch.h
// real definition: csrc/common/paged_mqa_logits_dispatch.cu (excluded from gfx92a)
torch::Tensor paged_mqa_logits(
    const torch::Tensor& q,
    const torch::Tensor& fused_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int64_t max_model_len,
    std::optional<torch::Tensor> out,
    bool clean_logits,
    const std::string& implementation,
    int64_t kernel_id,
    bool is_prefill) {
    (void)q; (void)fused_kv_cache; (void)weights; (void)context_lens; (void)block_table;
    (void)max_model_len; (void)out; (void)clean_logits; (void)implementation; (void)kernel_id;
    (void)is_prefill;
    unsupported_unbuilt_op("paged_mqa_logits");
}

std::vector<torch::Tensor> page_mqa_logits_sparse_mask(
    const torch::Tensor& q,
    const torch::Tensor& fused_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int64_t max_model_len,
    bool clean_logits,
    int64_t num_warps,
    int64_t persistent_ctas) {
    (void)q; (void)fused_kv_cache; (void)weights; (void)context_lens; (void)block_table;
    (void)max_model_len; (void)clean_logits; (void)num_warps; (void)persistent_ctas;
    unsupported_unbuilt_op("page_mqa_logits_sparse_mask");
}

std::vector<torch::Tensor> page_mqa_logits_sparse_mask_grouped(
    const torch::Tensor& q,
    const torch::Tensor& fused_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int64_t max_model_len,
    bool clean_logits,
    int64_t num_warps,
    int64_t persistent_ctas,
    int64_t group_size) {
    (void)q; (void)fused_kv_cache; (void)weights; (void)context_lens; (void)block_table;
    (void)max_model_len; (void)clean_logits; (void)num_warps; (void)persistent_ctas;
    (void)group_size;
    unsupported_unbuilt_op("page_mqa_logits_sparse_mask_grouped");
}

std::vector<torch::Tensor> page_mqa_logits_sparse_mask_grouped_int8(
    const torch::Tensor& q,
    const torch::Tensor& packed_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int64_t max_model_len,
    bool clean_logits,
    int64_t num_warps,
    int64_t persistent_ctas,
    int64_t group_size) {
    (void)q; (void)packed_kv_cache; (void)weights; (void)context_lens; (void)block_table;
    (void)max_model_len; (void)clean_logits; (void)num_warps; (void)persistent_ctas;
    (void)group_size;
    unsupported_unbuilt_op("page_mqa_logits_sparse_mask_grouped_int8");
}

torch::Tensor get_paged_mqa_logits_fp4_metadata(
    const torch::Tensor& context_lens, int64_t block_kv, std::optional<int64_t> num_sms, int64_t rows_per_request) {
    (void)context_lens; (void)block_kv; (void)num_sms; (void)rows_per_request;
    unsupported_unbuilt_op("get_paged_mqa_logits_fp4_metadata");
}

torch::Tensor fp8_fp4_paged_mqa_logits(
    const torch::Tensor& q,
    const torch::Tensor& q_sf,
    const torch::Tensor& kv,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    const std::optional<torch::Tensor>& schedule_meta,
    int64_t max_context_len,
    int64_t table_block_size,
    const std::optional<torch::Tensor>& output,
    int64_t rows_per_request) {
    (void)q; (void)q_sf; (void)kv; (void)weights; (void)context_lens; (void)block_table;
    (void)schedule_meta; (void)max_context_len; (void)table_block_size; (void)output;
    (void)rows_per_request;
    unsupported_unbuilt_op("fp8_fp4_paged_mqa_logits");
}

// --- paged_mqa_logits/paged_sparse_mqa.h
// real definition: csrc/common/paged_sparse_mqa_dispatch.cu (excluded from gfx92a)
torch::Tensor get_paged_sparse_mqa_logits_metadata(const torch::Tensor& context_lens, const torch::Tensor& block_table,
                                                   const torch::Tensor& indices, int64_t page_kv,
                                                   const torch::Tensor& candidates, at::ScalarType qk_dtype,
                                                   int64_t block_kv) {
    (void)context_lens; (void)block_table; (void)indices; (void)page_kv;
    (void)candidates; (void)qk_dtype; (void)block_kv;
    unsupported_unbuilt_op("get_paged_sparse_mqa_logits_metadata");
}

torch::Tensor fp8_fp4_paged_sparse_mqa_logits(const torch::Tensor& q, const torch::Tensor& q_scales,
                                              const torch::Tensor& kv, const torch::Tensor& weights,
                                              const std::optional<torch::Tensor>& metadata, int64_t capacity,
                                              int64_t block_kv, const std::optional<torch::Tensor>& context_lens,
                                              const std::optional<torch::Tensor>& candidates,
                                              const std::optional<torch::Tensor>& output,
                                              const std::optional<torch::Tensor>& block_table,
                                              const std::optional<bool>& mask_tail) {
    (void)q; (void)q_scales; (void)kv; (void)weights; (void)metadata; (void)capacity;
    (void)block_kv; (void)context_lens; (void)candidates; (void)output; (void)block_table;
    (void)mask_tail;
    unsupported_unbuilt_op("fp8_fp4_paged_sparse_mqa_logits");
}

}  // namespace deepgemm

// --- kernel_registry_decls.h symbols without a gfx92a definition

// real definition: csrc/arch/gfx938/m_grouped_fp8_gemm_nt_contiguous/dispatch.inc.cuh
namespace m_grouped_fp8_contiguous {

torch::Tensor m_grouped_fp8_gemm_nt_contiguous(
    torch::Tensor input,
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

// real definition: csrc/arch/gfx936_gfx938_shared/m_grouped_w8a8_gemm_nt_contiguous_gfx936.cu
// (compiled into the gfx936 kernel library)
namespace i8_contig_ll_v92 {

torch::Tensor i8_contig_ll(
    torch::Tensor input,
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
    unsupported_unbuilt_op("m_grouped_w8a8_gemm_nt_contiguous_gfx936");
}

}  // namespace i8_contig_ll_v92

// real definition: csrc/arch/gfx938/m_grouped_fp8_gemm_nt_contiguous.cu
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

// real definitions: csrc/arch/gfx936_gfx938_shared/m_grouped_wfp4a16_nt_contiguous.cu
//                   csrc/arch/gfx936_gfx938_shared/m_grouped_wfp4a16_nt_masked.cu
//                   csrc/arch/gfx936_gfx938_shared/m_grouped_w4a16_nt_masked.cu
// (the gfx92a wfp4a16_*_launch.cu files only define the arch-dispatch helpers,
//  not these entry points)
torch::Tensor group_gemm_wfp4a16_contiguous(
    const torch::Tensor& matrix_a,
    const torch::Tensor& matrix_b,
    torch::Tensor& matrix_c,
    const torch::Tensor& matrixb_scale,
    const torch::Tensor& m_indices) {
    (void)matrix_a; (void)matrix_b; (void)matrix_c; (void)matrixb_scale; (void)m_indices;
    unsupported_unbuilt_op("group_gemm_wfp4a16_contiguous");
}

torch::Tensor group_gemm_wfp4a16_masked(
    const torch::Tensor& matrix_a,
    const torch::Tensor& matrix_b,
    const torch::Tensor& matrixb_scale,
    const torch::Tensor& actual_tokens,
    torch::Tensor& matrix_c,
    int64_t max_tokens,
    int64_t experts) {
    (void)matrix_a; (void)matrix_b; (void)matrixb_scale; (void)actual_tokens;
    (void)matrix_c; (void)max_tokens; (void)experts;
    unsupported_unbuilt_op("group_gemm_wfp4a16_masked");
}

torch::Tensor group_gemm_w4a16_masked(
    const torch::Tensor& matrix_a,
    const torch::Tensor& matrix_b,
    const torch::Tensor& matrixb_scale,
    const torch::Tensor& actual_tokens,
    torch::Tensor& matrix_c,
    int64_t max_tokens,
    int64_t experts) {
    (void)matrix_a; (void)matrix_b; (void)matrixb_scale; (void)actual_tokens;
    (void)matrix_c; (void)max_tokens; (void)experts;
    unsupported_unbuilt_op("group_gemm_w4a16_masked");
}
