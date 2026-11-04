// SPDX-License-Identifier: MIT
// Dummy module init for the per-arch DeepGEMM kernel libraries
// (deepgemm._k_gfx92a / deepgemm._k_gfx936 / deepgemm._k_gfx938).
//
// These libraries are loaded by deepgemm/__init__.py via
// ctypes.CDLL(..., RTLD_GLOBAL) BEFORE the main `deepgemm.op` library is
// imported, so that every `deepgemm::*` / pair32-namespace symbol referenced
// by the main library resolves against the kernel library that matches the
// current GPU architecture. The pybind module object itself is unused;
// building this as a CUDAExtension simply gets us correct wheel packaging
// and a well-known on-disk location next to the main library.
#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    (void)m;
}
