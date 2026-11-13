import os,sys,importlib.util,json
from pathlib import Path
import torch,triton,triton.testing
r=Path(os.environ['RUN_ROOT'])
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
ext=module('int8_tune_current',r/'build/int8_tune_current.so')
tune=module('int8_original_tuner',r/'tune_w8a8_int8.py')
def pack(w,shuffle_unique=0):
 assert shuffle_unique==0
 e,n,k=w.shape;sn,sk=w.stride()[1:]
 return torch.stack([torch.as_strided(x,(n//32,2,4,4,k//64,4,16),(32*sn,sn,8*sn,2*sn,64*sk,16*sk,sk)).permute(4,0,1,5,3,2,6).contiguous().reshape(k//64,n//32,2,4,16,16) for x in w])
def op(a,b,out,mask,expected,cfg,shuffle_unique=0):
 assert shuffle_unique==0
 getattr(ext,'run'+str(cfg['MODE']))(a[0],b[0],a[1],b[1],mask,out)
 return out
def deps():
 tune.torch=torch;tune.triton=triton;tune.m_grouped_i8_gemm_nt_masked=op;tune.marlin_i8_masked_weight=pack
# Verify all candidate launch paths before tuning. Small integer values permit exact BF16 reference comparison.
device=int(os.environ.get('TUNE_GPU','2'));torch.cuda.set_device(device);torch.manual_seed(1)
p=torch.cuda.get_device_properties(device)
print('DEVICE',p,'EXTENSION',ext.__file__,flush=True)
(r/'device.json').write_text(json.dumps(dict(arch=p.gcnArchName,cus=p.multi_processor_count,torch=torch.__version__,extension=ext.__file__),indent=2)+'\n')
for k in (1024,2048,4096,6144):
 a=torch.randint(-4,5,(2,2048,k),device='cuda',dtype=torch.int8);b=torch.randint(-4,5,(2,256,k),device='cuda',dtype=torch.int8)
 sa=torch.rand((2,2048,1),device='cuda')+.25;sb=torch.rand((2,256,1),device='cuda')+.25
 bp=pack(b)
 ref=((a.float()@b.float().transpose(1,2))*sa*sb.transpose(1,2)).bfloat16()
 for mode in (1000,1001,1002):
  for valid in (1,2,4,6,8,14,16,32,56,64,84,112,128,256,512,1024,2048):
   mask=torch.full((2,),valid,device='cuda',dtype=torch.int32)
   out=torch.full((2,2048,256),-123,device='cuda',dtype=torch.bfloat16)
   op((a,sa),(bp,sb),out,mask,0,{'MODE':mode})
   torch.cuda.synchronize()
   torch.testing.assert_close(out[:,:valid],ref[:,:valid],rtol=0,atol=0)
   assert bool((out[:,valid:]==-123).all())
  print('ALL MASKS PASS K',k,'mode',mode,flush=True)
print('ALL CORRECTNESS PASS',flush=True)
