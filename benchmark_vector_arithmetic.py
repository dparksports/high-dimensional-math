#!/usr/bin/env python3
"""
benchmark_vector_arithmetic.py
================================
Demonstrates and benchmarks high-efficiency vector arithmetic of size N = 10,000
across single vectors and large multi-vector batches.

Key Metrics:
- Latency (ms / us)
- Throughput (GFLOPS)
- Memory Bandwidth (GB/s)
"""

import time
import numpy as np
from numba import njit, prange
from tabulate import tabulate

VECTOR_SIZE = 10_000
BATCH_SIZE = 5_000  # 5,000 vectors of size 10,000 = 50,000,000 floats (200 MB per operand)


# ============================================================================
# 1. Pure Python baseline (for a single vector of 10,000 elements)
# ============================================================================
def pure_python_vector_fma(a: list, b: list, c: list) -> list:
    return [a[i] + b[i] * c[i] for i in range(len(a))]


# ============================================================================
# 2. Numba Single-Threaded JIT (SIMD Auto-Vectorization & Fastmath)
# ============================================================================
@njit(fastmath=True)
def numba_single_vector_fma(a: np.ndarray, b: np.ndarray, c: np.ndarray, out: np.ndarray):
    for i in range(a.shape[0]):
        out[i] = a[i] + b[i] * c[i]


# ============================================================================
# 3. Numba Multi-Threaded Batch Vector FMA (Parallel Work Sharing across Cores)
# ============================================================================
@njit(parallel=True, fastmath=True)
def numba_batch_vector_fma(a: np.ndarray, b: np.ndarray, c: np.ndarray, out: np.ndarray):
    num_vectors = a.shape[0]
    vec_len = a.shape[1]
    for i in prange(num_vectors):
        for j in range(vec_len):
            out[i, j] = a[i, j] + b[i, j] * c[i, j]


def run_benchmarks():
    print("=" * 80)
    print(f"BENCHMARK 1: Single Vector Arithmetic (N = {VECTOR_SIZE:,} FP32 elements, ~40 KB)")
    print("  Working set fits inside CPU L1/L2 cache.")
    print("=" * 80)

    # 40 KB per array -> L1/L2 cache resident
    a_single = np.random.randn(VECTOR_SIZE).astype(np.float32)
    b_single = np.random.randn(VECTOR_SIZE).astype(np.float32)
    c_single = np.random.randn(VECTOR_SIZE).astype(np.float32)
    out_single = np.empty_like(a_single)

    a_list = a_single.tolist()
    b_list = b_single.tolist()
    c_list = c_single.tolist()

    # Warmup Numba JIT
    numba_single_vector_fma(a_single, b_single, c_single, out_single)

    # 1. Pure Python
    iters_py = 500
    t0 = time.perf_counter()
    for _ in range(iters_py):
        _ = pure_python_vector_fma(a_list, b_list, c_list)
    t_py = (time.perf_counter() - t0) / iters_py

    # 2. NumPy (SIMD C-level)
    iters_np = 10_000
    t0 = time.perf_counter()
    for _ in range(iters_np):
        out_single = a_single + b_single * c_single
    t_np = (time.perf_counter() - t0) / iters_np

    # 3. Numba JIT (Single thread SIMD)
    iters_nb = 10_000
    t0 = time.perf_counter()
    for _ in range(iters_nb):
        numba_single_vector_fma(a_single, b_single, c_single, out_single)
    t_nb = (time.perf_counter() - t0) / iters_nb

    # Arithmetic: 2 FLOPs per element (1 mul + 1 add = FMA)
    flops_single = 2 * VECTOR_SIZE
    bytes_single = 4 * 4 * VECTOR_SIZE  # Read A, B, C + Write Out (4 bytes/float)

    single_results = [
        ["Pure Python (List)", f"{t_py*1e6:.2f} µs", f"{flops_single / (t_py * 1e9):.3f}", f"{bytes_single / (t_py * 1e9):.2f}", "1.0x (Baseline)"],
        ["NumPy (SIMD Vectorized)", f"{t_np*1e6:.2f} µs", f"{flops_single / (t_np * 1e9):.3f}", f"{bytes_single / (t_np * 1e9):.2f}", f"{t_py / t_np:.1f}x"],
        ["Numba JIT (Fused SIMD Loop)", f"{t_nb*1e6:.2f} µs", f"{flops_single / (t_nb * 1e9):.3f}", f"{bytes_single / (t_nb * 1e9):.2f}", f"{t_py / t_nb:.1f}x"],
    ]

    print(tabulate(single_results, headers=["Implementation", "Avg Latency", "Throughput (GFLOPS)", "Bandwidth (GB/s)", "Speedup"], tablefmt="fancy_grid"))
    print("\n")

    print("=" * 80)
    print(f"BENCHMARK 2: Batch of Vectors ({BATCH_SIZE:,} vectors of size {VECTOR_SIZE:,} = {BATCH_SIZE*VECTOR_SIZE:,} elements)")
    print(f"  Memory Footprint: 3 x {BATCH_SIZE*VECTOR_SIZE*4 / (1024**2):.1f} MB = {3*BATCH_SIZE*VECTOR_SIZE*4 / (1024**2):.1f} MB (Exceeds L3 Cache)")
    print("=" * 80)

    A_batch = np.random.randn(BATCH_SIZE, VECTOR_SIZE).astype(np.float32)
    B_batch = np.random.randn(BATCH_SIZE, VECTOR_SIZE).astype(np.float32)
    C_batch = np.random.randn(BATCH_SIZE, VECTOR_SIZE).astype(np.float32)
    Out_batch = np.empty_like(A_batch)

    # Warmup Numba parallel JIT
    numba_batch_vector_fma(A_batch[:10], B_batch[:10], C_batch[:10], Out_batch[:10])

    # 1. NumPy Out-of-place (Allocates temporary arrays)
    iters_np_batch = 10
    t0 = time.perf_counter()
    for _ in range(iters_np_batch):
        Out_batch = A_batch + B_batch * C_batch
    t_np_batch = (time.perf_counter() - t0) / iters_np_batch

    # 2. NumPy In-place (Avoids extra allocation and reduces memory traffic)
    t0 = time.perf_counter()
    for _ in range(iters_np_batch):
        np.multiply(B_batch, C_batch, out=Out_batch)
        np.add(A_batch, Out_batch, out=Out_batch)
    t_np_inplace = (time.perf_counter() - t0) / iters_np_batch

    # 3. Numba Multi-threaded Parallel JIT
    t0 = time.perf_counter()
    for _ in range(iters_np_batch):
        numba_batch_vector_fma(A_batch, B_batch, C_batch, Out_batch)
    t_nb_batch = (time.perf_counter() - t0) / iters_np_batch

    total_flops_batch = 2 * BATCH_SIZE * VECTOR_SIZE
    total_bytes_batch = 4 * 4 * BATCH_SIZE * VECTOR_SIZE  # Read A, B, C + Write Out

    batch_results = [
        ["NumPy Standard (Out-of-place)", f"{t_np_batch*1e3:.2f} ms", f"{total_flops_batch / (t_np_batch * 1e9):.3f}", f"{total_bytes_batch / (t_np_batch * 1e9):.2f}", "1.0x (Baseline)"],
        ["NumPy In-place (Memory Reused)", f"{t_np_inplace*1e3:.2f} ms", f"{total_flops_batch / (t_np_inplace * 1e9):.3f}", f"{total_bytes_batch / (t_np_inplace * 1e9):.2f}", f"{t_np_batch / t_np_inplace:.2f}x"],
        ["Numba Parallel SIMD (Multi-threaded)", f"{t_nb_batch*1e3:.2f} ms", f"{total_flops_batch / (t_nb_batch * 1e9):.3f}", f"{total_bytes_batch / (t_nb_batch * 1e9):.2f}", f"{t_np_batch / t_nb_batch:.2f}x"],
    ]

    print(tabulate(batch_results, headers=["Implementation", "Avg Latency", "Throughput (GFLOPS)", "Bandwidth (GB/s)", "Speedup"], tablefmt="fancy_grid"))
    print("\nArchitectural takeaway:")
    print(" - For a single vector (40 KB), latency is sub-microsecond because it fits entirely in L1/L2 cache.")
    print(" - For large batches (600+ MB), the arithmetic intensity is 0.25 FLOP/byte, making DRAM bandwidth the fundamental bottleneck.")


if __name__ == "__main__":
    run_benchmarks()
