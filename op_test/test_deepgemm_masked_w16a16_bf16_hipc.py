from pathlib import Path

import torch
import pandas as pd
import random
import math
import torch
import triton
from typing import Type
from deepgemm import m_grouped_bf16_gemm_nt_masked_hipc
from deepgemm.group_gemm_weight_pack import marlin_bf16_masked_weight
from deepgemm_marlin_quant import weight8bit_nt_kpack2_marlin   # pyright: ignore[reportMissingImports]

import os
import numpy as np

num_cus= torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count

# 保存目录
SAVE_ROOT = "/root/marlin_dump"

# 文件前缀
PREFIX = "ALL_ONE"

# 是否保存 numpy
SAVE_NPY = True

def save_tensor(tensor, name):
    """
    保存 tensor:
    1. pt: 保留原始dtype，用于复现
    2. npy: 转float32，方便可视化
    """

    os.makedirs(SAVE_ROOT, exist_ok=True)

    t = tensor.cpu()

    # 保存pt
    pt_path = os.path.join(
        SAVE_ROOT,
        f"{PREFIX}_{name}.pt"
    )

    torch.save(
        t,
        pt_path
    )

    print("[SAVE PT]", pt_path)


    # 保存npy
    if SAVE_NPY:

        if t.dtype == torch.bfloat16:
            arr = t.int().numpy()
        else:
            arr = t.numpy()


        npy_path = os.path.join(
            SAVE_ROOT,
            f"{PREFIX}_{name}.npy"
        )

        np.save(
            npy_path,
            arr
        )

        print("[SAVE NPY]", npy_path)


def native_bf16_perChannel_batch_matmul(q_a1_all, weight, output_dtype):

    A = q_a1_all.to(torch.float32)
    B = weight.to(torch.float32)

    print("A shape:", A.shape)
    print("B shape:", B.shape)

    assert A.shape[-1] == B.shape[-1], "Dimension mismatch"

    C = torch.bmm(A, B.transpose(1,2))  # [E, M, K]
    print("C shape after bmm:", C.shape)
    C = C.to(output_dtype)
    return C
           
def deepgemm_masked_impl_bf16_correctness(input, weight, masked_m, expected_m_per_group, verify_precision=True):
    
    
    # -------- 处理 gemm1 权重矩阵 ------------------
    inter_out_gemm = []
    

    inter_out_gemm = native_bf16_perChannel_batch_matmul(input, weight, output_dtype=input.dtype)

    torch.cuda.synchronize()

    if len(inter_out_gemm) > 0:
        gemm_out_cuda = torch.zeros_like(inter_out_gemm)

    dtype = input.dtype
    
    save_tensor(inter_out_gemm, "ref_output")

    save_tensor(weight, "weight_before")
    weight = marlin_bf16_masked_weight(weight)
    save_tensor(weight, "weight_after")
  
    m_grouped_bf16_gemm_nt_masked_hipc(input, 
                                  weight,
                                    gemm_out_cuda,
                                    masked_m, 
                                    expected_m_per_group,
                                    )
    torch.cuda.synchronize()

    save_tensor(gemm_out_cuda, "my_output")

    # # gemm
    # asm_gemm_cost = triton.testing.do_bench(
    #         lambda: m_grouped_bf16_gemm_nt_masked(input, 
    #         weight,
    #         gemm_out_cuda,
    #         masked_m, 
    #         expected_m_per_group,
    #         ), quantiles=None, return_mode="mean")*1000
    if(verify_precision):
        correct = torch.allclose(inter_out_gemm[:,0:math.floor(expected_m_per_group * 0.7),:], gemm_out_cuda[:,0:math.floor(expected_m_per_group * 0.7),:], rtol=1e-2, atol=1e-2)
        if not correct:
            print("error moe_groupgemm_w4a8 gemm1 精度检查不合格！！！")
            # torch.set_printoptions(profile="full") 
            # print("rocblas:", inter_out_gemm)
            # print("asm:", gemm_out_cuda)
            # # diff_indices = torch.where(inter_out_gemm != gemm_out_cuda)[0]
            # # diff_indices = diff_indices.view(-1, inter_out_gemm.shape[1])
            # # print("不同元素的索引:", diff_indices)
            # # torch.set_printoptions(profile="full")  
            # diff_mask = inter_out_gemm != gemm_out_cuda
            # diff_indices = torch.nonzero(diff_mask, as_tuple=False)
            # print("存在差异的坐标与值如下：")
            # count = 0
            # for idx in diff_indices:
            #     count += 1
            #     if count > 33:
            #         break
            #     _, i, j = idx.tolist()
            #     print(f"坐标 ({_}, {i}, {j}): rocblas={inter_out_gemm[_, i, j]}, asm={gemm_out_cuda[_, i, j]}")
            # # fasm = open('asm_output.txt', 'w')   
            # # print(f'asm_output: {gemm_out_cuda}', file=fasm)
            # # fasm.close
            # # ftorch = open('torch_output.txt', 'w')   
            # # print(f'torch_output: {inter_out_gemm1_out_ref}', file=ftorch)
            # # ftorch.close
        else:
            print("success moe_groupgemm_w4a8 gemm1 精度检查合格")
        status = "PASS" if correct else "FAILED"
        print(f"[{status}] deepgemm_masked_w16a16_bf16")

    return
    # return asm_gemm_cost, status if verify_precision else None

def _deepgemm_masked_generate(m: int,
                             n: int,
                             k: int,
                             E:int,
                             out_dtype: Type[torch.dtype] = torch.bfloat16,
                             expected_m_per_group: int = 256,
                             device: str = "cuda",
                             ):
    # Test for a cutlass kernel with per-token activation quantization
    # and per-output channel weight quantization.
    
    input = (torch.randn((E, m, k), device=device) * 5).to(dtype=out_dtype)
    weight = torch.randn((E, n, k), device=device).to(dtype=out_dtype)

    # input = torch.ones((E, m, k), device=device).to(dtype=out_dtype)
    # weight = torch.ones((E, n, k), device=device).to(dtype=out_dtype)

    # cuts = torch.randint(1, m + 1, (E - 1,))
    # print("cuts:", cuts)
    # cuts, _ = torch.sort(cuts)
    # print("sorted cuts:", cuts)
    # tokens_per_expert = torch.diff(torch.cat([torch.tensor([0]), cuts, torch.tensor([m])]))
    masked_m = torch.empty((E, ), device='cuda', dtype=torch.int)
    for j in range(E):
        masked_m[j] = int(expected_m_per_group * random.uniform(0.7, 1.3))
        # masked_m[j] = int(256)
    return input,weight,masked_m




def main():


    # PyTorch CPU随机种子
    seed = 0
    torch.manual_seed(seed)
    
    # PyTorch GPU随机种子
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 多GPU情况
    
    # m_list=4096
    # n_list=[4096, 7168]
    # k_list=[7168, 2048]
    # E=8 
    # expected_m_per_group_list=[32,64,128,256,512,1024]

    m_list=128
    n_list=[128, 256]
    k_list=[128, 128]
    E=1
    expected_m_per_group_list=[32]
    out_dtype=torch.bfloat16
    
    for expected_m_per_group in expected_m_per_group_list:
        for i in range(0,len(k_list),1):
            print("expected_m_per_group:{} n:{} k:{} ".format(expected_m_per_group, n_list[i],k_list[i]))
            input,weight,masked_m=_deepgemm_masked_generate(m=m_list,n=n_list[i],
                    k=k_list[i], E=E,out_dtype=out_dtype,expected_m_per_group=expected_m_per_group)
            
            print("masked_m:", masked_m)
            print("input:",input.shape, input.dtype)
            print("weight:",weight.shape,weight.dtype)
            print("masked_m:", masked_m.shape, masked_m.dtype, masked_m)
 
            deepgemm_masked_impl_bf16_correctness(input, weight, masked_m, expected_m_per_group)


if __name__ == "__main__":
    main()
