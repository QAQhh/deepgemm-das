import os,hashlib,json
from pathlib import Path
from torch.utils.cpp_extension import load
r=Path(os.environ['RUN_ROOT']);r.mkdir(parents=True,exist_ok=True)
repo=Path(os.environ['REPO_ROOT'])
base=repo/'csrc/arch/gfx936_gfx938_shared/m_grouped_int8_gemm_nt_masked_pair32'
hashes={}
for bm in (64,128,256):
 p=base/f'bm{bm}_bn256_bk128.inc.cuh';s=p.read_text()
 hashes[p.name]=hashlib.sha256(s.encode()).hexdigest()
 (r/p.name).write_text(s.replace("C10_CUDA_KERNEL_LAUNCH_CHECK", "C10_HIP_KERNEL_LAUNCH_CHECK").replace("hipDeviceProp_t properties", "hipDeviceProp_t_v2 properties").replace("hipGetDeviceProperties(&properties", "hipGetDeviceProperties_v2(&properties"))
(r/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
parts=[f'#include "bm{bm}_bn256_bk128.inc.cuh"' for bm in (64,128,256)]
parts.insert(0, '#include <c10/hip/HIPException.h>\n#ifndef C10_HIP_KERNEL_LAUNCH_CHECK\n#define C10_HIP_KERNEL_LAUNCH_CHECK C10_CUDA_KERNEL_LAUNCH_CHECK\n#endif')
parts+=['PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {']
for mode,bm in zip((1000,1001,1002),(64,128,256)):
 ns=f'gfx936_gfx938_shared::m_grouped_int8_gemm_nt_masked_pair32_bm{bm}_bn256_bk128'
 func='run' if bm==64 else 'launch'
 parts.append(f'm.def("run{mode}", [](torch::Tensor a, torch::Tensor b, torch::Tensor sa, torch::Tensor sb, torch::Tensor mask, torch::Tensor out) {{ {ns}::{func}(a,b,sa,sb,mask,out); }});')
parts+=['}','// '+hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()]
p=r/'bindings.cu';text='\n'.join(parts)+'\n'
if not p.exists() or p.read_text()!=text:p.write_text(text)
(r/'build').mkdir(exist_ok=True)
mod=load(name='int8_tune_current',sources=[str(p)],build_directory=str(r/'build'),extra_cuda_cflags=['-O3','-w','-mllvm','-support-768-vgprs=true','-mllvm','-amdgpu-early-inline-all=true','-mllvm','-amdgpu-function-calls=false'],verbose=True)
print('BUILT',mod.__file__,flush=True)
