# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
import os
import subprocess
import importlib
from pathlib import Path
from torch.utils.cpp_extension import ROCM_HOME
ROOT_DIR = Path(__file__).parent.resolve()

def _run_cmd(cmd, shell=False):
    try:
        return subprocess.check_output(cmd, cwd=ROOT_DIR, stderr=subprocess.DEVNULL, shell=shell).decode("ascii").strip()
    except Exception:
        return None
    
def get_dtk_version(ROCM_HOME):
    dtk_version = _run_cmd(["cat", os.path.join(ROCM_HOME, '.info/rocm_version')])
    dtk_version = ''.join(dtk_version.split('.'))
    dtk_version = int(dtk_version)
    return dtk_version

dtk_version = get_dtk_version(ROCM_HOME)
def _preload_kernel_library():
    """dlopen the per-arch kernel library with RTLD_GLOBAL *before* the main
    ``deepgemm.op`` library is imported.

    The main library keeps every ``deepgemm::*`` kernel symbol undefined; with
    the matching kernel library already in the global symbol namespace, those
    references resolve to the implementation compiled for the current GPU
    architecture (missing ops resolve to stubs that raise TORCH_CHECK).
    """
    import ctypes
    import glob as _glob

    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    build_only = (
        os.environ.get('DEEPGEMM_BUILD_ONLY_W8A16') == '1'
        or os.environ.get('DEEPGEMM_BUILD_ONLY_W4A8_MASKED') == '1'
    )
    candidates = []
    if not build_only:
        try:
            import torch as _torch
            if _torch.cuda.is_available():
                arch = _torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
                candidates = (
                    sorted(_glob.glob(os.path.join(pkg_dir, f'_k_{arch}.*.so')))
                    + sorted(_glob.glob(os.path.join(pkg_dir, f'_k_{arch}.so')))
                )
        except Exception:
            pass
    if not candidates:
        # Fallback (e.g. build machines without a visible GPU): pick the
        # first kernel library shipped in the package. Calls into ops that
        # are unsupported on the actual GPU fail gracefully via stubs.
        pattern = '_k_only*.so' if build_only else '_k_gfx*.so'
        candidates = sorted(_glob.glob(os.path.join(pkg_dir, pattern)))
    if not candidates:
        raise ImportError(
            f'No DeepGEMM kernel library found in {pkg_dir}; the package may '
            'have been built or installed incorrectly.')
    return ctypes.CDLL(candidates[0], mode=ctypes.RTLD_GLOBAL)


_kernel_library = _preload_kernel_library()
op = importlib.import_module('.op', __name__)
from .print_size import install_op_size_printer
install_op_size_printer(op)

from .utils import gfx, DEEPGEMM_ROOT_DIR, DEEPGEMM_ASM_DIR
from .m_group_gemm_nt_contiguous import (
    m_grouped_i8_gemm_nt_contiguous, 
    m_grouped_i8_gemm_nt_contiguous_nopad,
    m_grouped_bf16_gemm_nt_contiguous, 
    m_grouped_fp8_gemm_nt_contiguous,
    m_grouped_wfp4a16_gemm_nt_contiguous,
    m_grouped_w4a8_gemm_nt_contiguous_hipc, 
    get_m_grouped_fp8_contiguous_config
) 
      
from .group_gemm_weight_pack import (
    marlin_fp8_contiguous_weight,
    marlin_fp8_masked_weight,
    marlin_i8_contiguous_weight,
    marlin_i8_masked_weight,
    pack_i8_contiguous_weight_gfx936_asm_inplace,
    pack_i8_weight_gfx936_asm,
    pack_w4a8_moe_hipc_weight,
    pack_w4a8_moe_hipc_weight_inplace,
    view_w4a8_moe_hipc_weight_n32_layout,
    pack_bf16_masked_weight,
    pack_w4a8_contiguous_weight,
    pack_w4a8_masked_weight,
    pack_i8_contiguous_weight,
    pack_i8_masked_weight,
    pack_fp8_contiguous_weight,
    pack_fp8_masked_weight,
)
from .moe_marlin_prefill import (
    assert_moe_prefill_down_fp8_shapes,
    moe_w8a8_marlin_prefill_down_fp8,
)
from .m_group_gemm_nt_masked import (
    m_grouped_fp8_gemm_nt_masked,
    m_grouped_w4a8_gemm_nt_masked,
    m_grouped_w4a8_gemm_nt_masked_hipc, 
    m_grouped_w8a8_gemm_nt_masked, 
    m_grouped_i8_gemm_nt_masked, 
    m_grouped_w8a8_gemm_nt_masked_gfx936, 
    m_grouped_bf16_gemm_nt_masked, 
    m_grouped_w8a8_gemm_nt_masked_impl, 
    m_grouped_w8a8_gemm_nt_compact_masked
)

from .gemm import (
    fp8_gemm,
    fp8_gemm_hipc,
)
if hasattr(op, "einsum") and hasattr(op, "fp8_einsum"):
    from .op import einsum, fp8_einsum
from .tf32_hc_pernorm_gemm import tf32_hc_pernorm_gemm
if os.environ.get("DEEPGEMM_BUILD_ONLY_W8A16") == "1" or not hasattr(op, "fp8_einsum"):
    from .w8a16_linear import (
        clear_w8a16_dequant_cache,
        get_w8a16_linear_config,
        w8a16_linear,
        w8a16_marlin_weight,
    )
    from .m_group_gemm_nt_masked import (
        m_grouped_w4a8_gemm_nt_masked,
        m_grouped_w4a8_gemm_nt_masked_hipc,
        m_grouped_w8a8_gemm_nt_masked,
        m_grouped_i8_gemm_nt_masked,
        m_grouped_w8a8_gemm_nt_masked_impl,
        m_grouped_w8a8_gemm_nt_masked_gfx936,
    )
    from .m_group_gemm_nt_contiguous import (
        get_m_grouped_fp8_contiguous_config,
        m_grouped_bf16_gemm_nt_contiguous,
        m_grouped_fp8_gemm_nt_contiguous,
        m_grouped_wfp4a16_gemm_nt_contiguous,
        m_grouped_w4a8_gemm_nt_contiguous_hipc,
        m_grouped_i8_gemm_nt_contiguous,
        m_grouped_i8_gemm_nt_contiguous_nopad,
    )
else:

    from .utils import gfx, DEEPGEMM_ROOT_DIR, DEEPGEMM_ASM_DIR
    from .m_group_gemm_nt_contiguous import (
        m_grouped_i8_gemm_nt_contiguous,
        m_grouped_i8_gemm_nt_contiguous_nopad,
        m_grouped_bf16_gemm_nt_contiguous,
        m_grouped_fp8_gemm_nt_contiguous,
        m_grouped_wfp4a16_gemm_nt_contiguous,
        m_grouped_w4a8_gemm_nt_contiguous_hipc,
        get_m_grouped_fp8_contiguous_config,
    )
    from .moe_marlin_prefill import (
        assert_moe_prefill_down_fp8_shapes,
        moe_w8a8_marlin_prefill_down_fp8,
    )
    from .m_group_gemm_nt_masked import (
        m_grouped_w4a8_gemm_nt_masked,
        m_grouped_w4a8_gemm_nt_masked_hipc,
        m_grouped_w8a8_gemm_nt_masked,
        m_grouped_i8_gemm_nt_masked,
        m_grouped_w8a8_gemm_nt_masked_gfx936,
        m_grouped_w8a8_gemm_nt_masked_gfx936_pack_permute,
        m_grouped_bf16_gemm_nt_masked,
        m_grouped_w8a8_gemm_nt_masked_impl,
        m_grouped_w8a8_gemm_nt_compact_masked,
    )
    from .gemm import (
    fp8_gemm,
    fp8_gemm_hipc,
)
    from .w8a16_linear import (
        clear_w8a16_dequant_cache,
        get_w8a16_linear_config,
        w8a16_linear,
        w8a16_marlin_weight,
    )
    from .op import einsum, fp8_einsum
    from .tf32_hc_pernorm_gemm import tf32_hc_pernorm_gemm

from .legacy_compat import *
from .paged_mqa_logits import (
    paged_mqa_logits,
    page_mqa_logits_sparse_mask,
    page_mqa_logits_sparse_mask_grouped,
    page_mqa_logits_sparse_mask_grouped_int8,
    get_paged_sparse_mqa_logits_metadata,
    fp8_fp4_paged_sparse_mqa_logits,
    sparse_fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_fp4_metadata,
    fp8_fp4_paged_mqa_logits,
)
from .m_group_gemm import (
    grouped_gemm_w4a16_nt_masked_entry,
    grouped_gemm_wfp4a16_nt_masked_entry,
    grouped_gemm_w4a16_nt_masked_triton_ref_entry,
    moe_w4a16_groupwise_triton,
    w4a16_marlin_weight,
)

from .mega_mhc import mega_mhc, mega_mhc_prepare_fn

# Mega kernels
try:
    from .mega import (
        SymmBuffer,
        get_symm_buffer_for_mega_moe,
        transform_weights_for_mega_moe,
        transform_fp8_weights_for_mega_moe,
        transform_int8_weights_for_mega_moe,
        interleave_gate_up_weights,
        interleave_gate_up_scales,
        fp8_mega_moe,
        mega_moe_preprocess,
    )
except ImportError:
    # deepgemm.mega._C not built (build_ext --inplace or install required)
    pass
