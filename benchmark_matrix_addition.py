#!/usr/bin/env python3
"""
benchmark_matrix_addition.py
==============================
Benchmarks matrix addition for 10,000 x 10,000 FP32 matrices (400 MB per matrix).
Total memory movement: 400 MB (A) + 400 MB (B) + 400 MB (C) = 1.2 GB.

Highlights:
- Memory Bandwidth Saturation (DRAM bound)
- Cache allocation overhead (Out-of-place vs In-place)
- OpenMP/Numba thread scaling
"""

import time
import numpy as np
from numba import njit, prange
from tabulate import tabulate

MATRIX_N = 10_000


@njit(parallel=True, fastmath=True)
def numba_matrix_add_parallel(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    n = A.shape[0]
    for i in prange(n):
        for j in range(n):
            C[i, j] = A[i, j] + B[i, j]


@njit(parallel=True, fastmath=True)
def numba_matrix_add_inplace(A: np.ndarray, B: np.ndarray):
    n = A.shape[0]
    for i in prange(n):
        for j in range(n):
            A[i, j] += B[i, j]


def run_benchmarks():
    print("=" * 80)
    print(f"BENCHMARK: Matrix Addition (Size: {MATRIX_N:,} x {MATRIX_N:,} FP32 Elements = 100,000,000 floats)")
    print(f"  Single Matrix Size: {MATRIX_N * MATRIX_N * 4 / (1024**2):.1f} MB")
    print(f"  Total Working Set (A, B, C): {3 * MATRIX_N * MATRIX_N * 4 / (1024**2):.1f} MB")
    print("=" * 80)

    # Initialize matrices
    print("Allocating and initializing matrices...")
    A = np.random.randn(MATRIX_N, MATRIX_N).astype(np.float32)
    B = np.random.randn(MATRIX_N, MATRIX_N).astype(np.float32)
    C = np.empty((MATRIX_N, MATRIX_N), dtype=np.float32)

    # Warmup Numba JIT
    numba_matrix_add_parallel(A[:10, :10], B[:10, :10], C[:10, :10])
    numba_matrix_add_inplace(A[:10, :10], B[:10, :10])

    num_trials = 5
    total_flops = MATRIX_N * MATRIX_N  # 1 add per element = 10^8 FLOPs
    total_bytes_out_of_place = 3 * MATRIX_N * MATRIX_N * 4  # Read A (400MB) + Read B (400MB) + Write C (400MB) = 1.2 GB
    total_bytes_inplace = 2 * MATRIX_N * MATRIX_N * 4       # Read A (400MB) + Read B (400MB) + Write A (400MB w/ RFO vs in cache)

    # 1. NumPy Out-of-Place
    t0 = time.perf_counter()
    for _ in range(num_trials):
        C = A + B
    t_np_oop = (time.perf_counter() - t0) / num_trials

    # 2. NumPy In-Place
    t0 = time.perf_counter()
    for _ in range(num_trials):
        np.add(A, B, out=A)
    t_np_inplace = (time.perf_counter() - t0) / num_trials

    # 3. Numba Parallel (Out-of-place)
    t0 = time.perf_counter()
    for _ in range(num_trials):
        numba_matrix_add_parallel(A, B, C)
    t_nb_oop = (time.perf_counter() - t0) / num_trials

    # 4. Numba Parallel (In-place)
    t0 = time.perf_counter()
    for _ in range(num_trials):
        numba_matrix_add_inplace(A, B)
    t_nb_inplace = (time.perf_counter() - t0) / num_trials

    results = [
        [
            "NumPy Standard (Out-of-place: C = A + B)",
            f"{t_np_oop*1000:.2f} ms",
            f"{total_flops / (t_np_oop * 1e9):.3f}",
            f"{total_bytes_out_of_place / (t_np_oop * 1e9):.2f}",
            "1.0x (Baseline)",
        ],
        [
            "NumPy In-place (np.add(A, B, out=A))",
            f"{t_np_inplace*1000:.2f} ms",
            f"{total_flops / (t_np_inplace * 1e9):.3f}",
            f"{total_bytes_out_of_place / (t_np_inplace * 1e9):.2f}",
            f"{t_np_oop / t_np_inplace:.2f}x",
        ],
        [
            "Numba Multi-threaded (Parallel Out-of-place)",
            f"{t_nb_oop*1000:.2f} ms",
            f"{total_flops / (t_nb_oop * 1e9):.3f}",
            f"{total_bytes_out_of_place / (t_nb_oop * 1e9):.2f}",
            f"{t_np_oop / t_nb_oop:.2f}x",
        ],
        [
            "Numba Multi-threaded (Parallel In-place)",
            f"{t_nb_inplace*1000:.2f} ms",
            f"{total_flops / (t_nb_inplace * 1e9):.3f}",
            f"{total_bytes_out_of_place / (t_nb_inplace * 1e9):.2f}",
            f"{t_np_oop / t_nb_inplace:.2f}x",
        ],
    ]

    print(tabulate(results, headers=["Method", "Time (ms)", "GFLOPS", "Effective Bandwidth (GB/s)", "Speedup"], tablefmt="fancy_grid"))
    print("\nArchitectural takeaway:")
    print(" - Matrix addition is purely memory-bandwidth bound (Arithmetic intensity = 0.08 FLOP/byte).")
    print(" - In-place operations prevent page faulting and new buffer allocation in virtual memory.")
    print(" - Multi-threading achieves peak DRAM bus saturation.")


if __name__ == "__main__":
    run_benchmarks()
