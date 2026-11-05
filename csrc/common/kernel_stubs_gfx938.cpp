// SPDX-License-Identifier: MIT
// Stub definitions for the gfx938 kernel library.
//
// The main library references the full DeepGEMM op symbol set, so every
// per-arch kernel library must export all of them. The gfx938 kernel library
// is built from csrc/arch/gfx936_gfx938_shared + csrc/arch/gfx938; symbols
// missing from that set are supplied here as stubs.
//
// The stub signature is copied verbatim from the real definition site so the
// C++ mangled name matches across shared objects. The stub body only raises a
// TORCH_CHECK error; there is no HIP/torch business logic here.
#include <torch/extension.h>

#include "kernel_registry_decls.h"
#include "mega_mhc.h"

namespace {

[[noreturn]] void unsupported_unbuilt_op(const char* op_name) {
    TORCH_CHECK(false, op_name,
                " was not built for this GPU architecture's DeepGEMM kernel library");
}

}  // namespace

namespace deepgemm::mega_mhc {

void mega_mhc_launch_gfx936(const MegaMhcLaunchArgs&) {
    unsupported_unbuilt_op("mega_mhc");
}

void mega_mhc_pack_fn_gfx936(const MegaMhcLaunchArgs&) {
    unsupported_unbuilt_op("mega_mhc_prepare_fn");
}

}

// real definition: csrc/arch/gfx936_gfx938_shared/m_grouped_w8a8_gemm_nt_contiguous_gfx936.cu
namespace i8_contig_ll_v92 {

torch::Tensor i8_contig_ll(torch::Tensor input,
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
