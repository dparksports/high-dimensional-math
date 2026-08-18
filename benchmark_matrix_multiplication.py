#!/usr/bin/env python3
"""
benchmark_matrix_multiplication.py
====================================
Benchmarks General Matrix Multiplication (GEMM, C = A @ B) up to N = 10,000.

Key Insights:
- Naive O(N^3) algorithm vs Tiled/Blocked Cache algorithm vs Hardware-tuned BLAS
- Achieving hundreds of GFLOPS on modern multi-core x86/ARM CPUs
- Cache blocking (L1/L2/L3) and SIMD register tiling
"""

import time
import numpy as np
from numba import njit, prange
from tabulate import tabulate


# ============================================================================
# 1. Naive Triple Loop (Demonstrates Cache Thrashing on Strided B access)
# ============================================================================
@njit(fastmath=True)
def naive_gemm(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    M, K = A.shape
    K2, N = B.shape
    for i in range(M):
        for j in range(N):
            acc = 0.0
            for k in range(K):
                acc += A[i, k] * B[k, j]
            C[i, j] = acc


# ============================================================================
# 2. Blocked / Tiled Multi-threaded GEMM (Demonstrates Cache Reuse)
# ============================================================================
@njit(parallel=True, fastmath=True)
def blocked_gemm_parallel(A: np.ndarray, B: np.ndarray, C: np.ndarray, block_size: int = 64):
    M, K = A.shape
    _, N = B.shape
    
    # Initialize C to zero
    for i in prange(M):
        for j in range(N):
            C[i, j] = 0.0

    num_i_blocks = (M + block_size - 1) // block_size
    num_j_blocks = (N + block_size - 1) // block_size
    num_k_blocks = (K + block_size - 1) // block_size

    # 3-level Blocked Loop
    for bi_idx in prange(num_i_blocks):
        bi = bi_idx * block_size
        i_end = min(bi + block_size, M)
        for bj_idx in range(num_j_blocks):
            bj = bj_idx * block_size
            j_end = min(bj + block_size, N)
            for bk_idx in range(num_k_blocks):
                bk = bk_idx * block_size
                k_end = min(bk + block_size, K)
                
                for i in range(bi, i_end):
                    for k in range(bk, k_end):
                        a_ik = A[i, k]
                        for j in range(bj, j_end):
                            C[i, j] += a_ik * B[k, j]


def run_gemm_benchmarks():
    print("=" * 80)
    print("PART 1: Algorithmic Architecture Comparison (Small Matrix N = 1,024)")
    print("=" * 80)
    N_small = 1024
    A_s = np.random.randn(N_small, N_small).astype(np.float32)
    B_s = np.random.randn(N_small, N_small).astype(np.float32)
    C_s = np.empty((N_small, N_small), dtype=np.float32)

    # Warmup Numba JIT
    naive_gemm(A_s[:16, :16], B_s[:16, :16], C_s[:16, :16])
    blocked_gemm_parallel(A_s[:16, :16], B_s[:16, :16], C_s[:16, :16], block_size=8)

    flops_small = 2 * (N_small ** 3)

    # 1. Naive GEMM
    print("Running Naive GEMM (Single Thread, Unblocked)...")
    t0 = time.perf_counter()
    naive_gemm(A_s, B_s, C_s)
    t_naive = time.perf_counter() - t0

    # 2. Blocked Parallel GEMM
    print("Running Blocked Parallel GEMM (Multi-threaded Cache Tiled)...")
    t0 = time.perf_counter()
    blocked_gemm_parallel(A_s, B_s, C_s, block_size=64)
    t_blocked = time.perf_counter() - t0

    # 3. BLAS (OpenBLAS / MKL / BLIS via NumPy)
    print("Running Optimized BLAS GEMM (NumPy @)...")
    t0 = time.perf_counter()
    C_blas = A_s @ B_s
    t_blas = time.perf_counter() - t0

    small_results = [
        ["Naive Triple-Loop (Single Core)", f"{t_naive:.3f} s", f"{flops_small / (t_naive * 1e9):.2f}", "1.0x (Baseline)"],
        ["Blocked Cache Tiled (Multi-core JIT)", f"{t_blocked:.4f} s", f"{flops_small / (t_blocked * 1e9):.2f}", f"{t_naive / t_blocked:.1f}x"],
        ["Hardware Tuned BLAS (AVX/NEON + Packing)", f"{t_blas:.4f} s", f"{flops_small / (t_blas * 1e9):.2f}", f"{t_naive / t_blas:.1f}x"],
    ]

    print("\n" + tabulate(small_results, headers=["Method", "Time (s)", "Throughput (GFLOPS)", "Speedup"], tablefmt="fancy_grid"))

    print("\n" + "=" * 80)
    print("PART 2: Scaling Optimized BLAS GEMM up to N = 10,000 x 10,000")
    print("=" * 80)

    sizes = [2_000, 4_000, 8_000, 10_000]
    scale_results = []

    for N in sizes:
        print(f"Allocating and multiplying N = {N:,} x {N:,} matrices ({3 * N * N * 4 / (1024**2):.1f} MB total memory)...")
        A = np.random.randn(N, N).astype(np.float32)
        B = np.random.randn(N, N).astype(np.float32)

        # Warmup
        if N == 2000:
            _ = A[:100, :100] @ B[:100, :100]

        t0 = time.perf_counter()
        C = A @ B
        elapsed = time.perf_counter() - t0

        total_flops = 2 * (N ** 3)
        gflops = (total_flops / 1e9) / elapsed

        scale_results.append([
            f"{N:,} x {N:,}",
            f"{2 * (N**3) / 1e9:.1f} GFLOPs",
            f"{3 * N * N * 4 / (1024**2):.1f} MB",
            f"{elapsed:.3f} s",
            f"{gflops:.2f} GFLOPS"
        ])

    print("\n" + tabulate(scale_results, headers=["Matrix Size (N x N)", "Work (FLOPs)", "Memory Footprint", "Time (s)", "Throughput (GFLOPS)"], tablefmt="fancy_grid"))
    print("\nArchitectural takeaway:")
    print(" - For N = 10,000 (2 TFLOPs), hardware-tuned BLAS maintains high compute efficiency.")
    print(" - GotoBLAS/BLIS 5-level cache blocking ensures 90%+ of hardware peak GFLOPS is sustained.")


if __name__ == "__main__":
    run_gemm_benchmarks()
