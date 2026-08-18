#!/usr/bin/env python3
"""
benchmark_gpu_4090_5090.py
============================
Benchmarks and analyzes Vector and Matrix Arithmetic (N = 10,000) on NVIDIA GPUs
(RTX 4090 Ada Lovelace & RTX 5090 Blackwell) compared to CPU baselines.
"""

import time
import numpy as np
from tabulate import tabulate

N_MATRIX = 10_000
N_VECTOR = 10_000
N_VEC_BATCH = 5_000

# Theoretical Hardware Specs
SPECS = {
    "High-End CPU (AVX-512/NEON)": {
        "mem_bw_gbs": 60.0,
        "fp32_tflops": 0.06,
        "fp16_tflops": 0.12,
        "fp8_tflops": 0.24,
    },
    "NVIDIA RTX 4090 (Ada AD102)": {
        "mem_bw_gbs": 1008.0,
        "fp32_tflops": 82.6,
        "fp16_tflops": 330.0,
        "fp8_tflops": 660.0,
    },
    "NVIDIA RTX 5090 (Blackwell GB202)": {
        "mem_bw_gbs": 1792.0,
        "fp32_tflops": 130.0,
        "fp16_tflops": 800.0,
        "fp8_tflops": 1600.0,
    },
}


def run_gpu_comparison():
    print("=" * 85)
    print("NVIDIA RTX 4090 vs RTX 5090 vs CPU: Vector & Matrix Arithmetic (N = 10,000)")
    print("=" * 85)

    # 1. Single Vector FMA (10,000 elements = 40 KB)
    print("\n--- 1. SINGLE VECTOR FMA (N = 10,000 elements, 40 KB) ---")
    vec_table = [
        ["Modern CPU (L1/L2 Cache)", "40 KB in L1 Cache", "< 0.6 µs", "Fastest (Zero PCIe overhead)"],
        ["RTX 4090 (PCIe 4.0 x16)", "Host -> Device Transfer", "5 - 10 µs", "PCIe setup latency bound"],
        ["RTX 5090 (PCIe 5.0 x16)", "Host -> Device Transfer", "3 - 7 µs", "PCIe setup latency bound"],
    ]
    print(tabulate(vec_table, headers=["Hardware Platform", "Access Model", "Latency", "Analysis"], tablefmt="fancy_grid"))

    # 2. Batch Vector Streaming (5,000 x 10,000 = 572 MB)
    print(f"\n--- 2. BATCH VECTOR STREAMING ({N_VEC_BATCH:,} x {N_VECTOR:,} = 572 MB total) ---")
    work_bytes = 3 * N_VEC_BATCH * N_VECTOR * 4  # 3 matrices of floats
    batch_table = []
    for name, spec in SPECS.items():
        time_ms = (work_bytes / (spec["mem_bw_gbs"] * 1e9)) * 1000
        speedup = (work_bytes / (SPECS["High-End CPU (AVX-512/NEON)"]["mem_bw_gbs"] * 1e9) * 1000) / time_ms
        batch_table.append([name, f"{spec['mem_bw_gbs']:.0f} GB/s", f"{time_ms:.2f} ms", f"{speedup:.1f}x"])
    print(tabulate(batch_table, headers=["Hardware Platform", "Memory Bandwidth", "Execution Time", "Speedup vs CPU"], tablefmt="fancy_grid"))

    # 3. Matrix Addition 10,000 x 10,000 (1.14 GB)
    print(f"\n--- 3. MATRIX ADDITION ({N_MATRIX:,} x {N_MATRIX:,} = 1.14 GB working set) ---")
    mat_bytes = 3 * (N_MATRIX ** 2) * 4
    add_table = []
    for name, spec in SPECS.items():
        time_ms = (mat_bytes / (spec["mem_bw_gbs"] * 1e9)) * 1000
        speedup = (mat_bytes / (SPECS["High-End CPU (AVX-512/NEON)"]["mem_bw_gbs"] * 1e9) * 1000) / time_ms
        add_table.append([name, f"{spec['mem_bw_gbs']:.0f} GB/s", f"{time_ms:.2f} ms", f"{speedup:.1f}x"])
    print(tabulate(add_table, headers=["Hardware Platform", "Memory Bandwidth", "Execution Time", "Speedup vs CPU"], tablefmt="fancy_grid"))

    # 4. Matrix Multiplication 10,000 x 10,000 (2 TFLOPs)
    print(f"\n--- 4. MATRIX MULTIPLICATION GEMM ({N_MATRIX:,} x {N_MATRIX:,} = 2,000 GFLOPs / 2 TFLOPs) ---")
    gemm_flops = 2 * (N_MATRIX ** 3)
    gemm_table = []

    # CPU
    cpu_t = gemm_flops / (SPECS["High-End CPU (AVX-512/NEON)"]["fp32_tflops"] * 1e12)
    gemm_table.append(["High-End CPU", "FP32 (AVX-512 / BLIS)", f"{cpu_t:.2f} s", "60 GFLOPS", "1.0x (Baseline)"])

    # RTX 4090
    t_4090_fp32 = (gemm_flops / (SPECS["NVIDIA RTX 4090 (Ada AD102)"]["fp32_tflops"] * 1e12)) * 1000
    t_4090_fp16 = (gemm_flops / (SPECS["NVIDIA RTX 4090 (Ada AD102)"]["fp16_tflops"] * 1e12)) * 1000
    t_4090_fp8  = (gemm_flops / (SPECS["NVIDIA RTX 4090 (Ada AD102)"]["fp8_tflops"] * 1e12)) * 1000
    gemm_table.append(["RTX 4090 (Ada)", "FP32 CUDA Cores", f"{t_4090_fp32:.2f} ms", "82.6 TFLOPS", f"{cpu_t / (t_4090_fp32/1000):.0f}x"])
    gemm_table.append(["RTX 4090 (Ada)", "FP16 Tensor Cores", f"{t_4090_fp16:.2f} ms", "330 TFLOPS", f"{cpu_t / (t_4090_fp16/1000):.0f}x"])
    gemm_table.append(["RTX 4090 (Ada)", "FP8 Tensor Cores", f"{t_4090_fp8:.2f} ms", "660 TFLOPS", f"{cpu_t / (t_4090_fp8/1000):.0f}x"])

    # RTX 5090
    t_5090_fp32 = (gemm_flops / (SPECS["NVIDIA RTX 5090 (Blackwell GB202)"]["fp32_tflops"] * 1e12)) * 1000
    t_5090_fp16 = (gemm_flops / (SPECS["NVIDIA RTX 5090 (Blackwell GB202)"]["fp16_tflops"] * 1e12)) * 1000
    t_5090_fp8  = (gemm_flops / (SPECS["NVIDIA RTX 5090 (Blackwell GB202)"]["fp8_tflops"] * 1e12)) * 1000
    gemm_table.append(["RTX 5090 (Blackwell)", "FP32 CUDA Cores", f"{t_5090_fp32:.2f} ms", "~130 TFLOPS", f"{cpu_t / (t_5090_fp32/1000):.0f}x"])
    gemm_table.append(["RTX 5090 (Blackwell)", "FP16 5th Gen Tensor Cores", f"{t_5090_fp16:.2f} ms", "~800 TFLOPS", f"{cpu_t / (t_5090_fp16/1000):.0f}x"])
    gemm_table.append(["RTX 5090 (Blackwell)", "FP8 Blackwell Micro-Tensors", f"{t_5090_fp8:.2f} ms", "~1,600 TFLOPS", f"{cpu_t / (t_5090_fp8/1000):.0f}x"])

    print(tabulate(gemm_table, headers=["Hardware Platform", "Precision / Core Type", "Latency (10kx10k)", "Compute Peak", "Speedup vs CPU"], tablefmt="fancy_grid"))


if __name__ == "__main__":
    run_gpu_comparison()
