#!/usr/bin/env python3
"""
benchmark_batch_vector_capacity.py
====================================
Measures empirical scaling and efficiency when adding batches of vectors of size N = 10,000
across different memory/cache regimes:
- L1/L2 Cache (K = 1 to 20 vectors)
- L3 / LLC Cache (K = 50 to 800 vectors)
- Main Memory Streaming (K = 1,000 to 10,000+ vectors)
"""

import time
import numpy as np
from numba import njit, prange
from tabulate import tabulate

VECTOR_LEN = 10_000


@njit(parallel=True, fastmath=True)
def batch_vector_reduction_parallel(vectors: np.ndarray, out: np.ndarray):
    """Adds K vectors of size N=10,000 into a single accumulator vector."""
    num_vecs, vec_len = vectors.shape
    for j in prange(vec_len):
        acc = 0.0
        for i in range(num_vecs):
            acc += vectors[i, j]
        out[j] = acc


@njit(parallel=True, fastmath=True)
def batch_pairwise_addition_parallel(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    """Adds K pairs of vectors of size N=10,000."""
    num_vecs, vec_len = A.shape
    for i in prange(num_vecs):
        for j in range(vec_len):
            C[i, j] = A[i, j] + B[i, j]


def run_capacity_benchmarks():
    print("=" * 90)
    print("BENCHMARK: Batch Vector Addition Scaling across Cache & Memory Regimes (N = 10,000)")
    print("=" * 90)

    # Test batch sizes
    batch_sizes = [5, 20, 100, 500, 1_000, 5_000, 10_000]

    out_vec = np.empty(VECTOR_LEN, dtype=np.float32)

    # Warmup
    warmup_data = np.random.randn(10, VECTOR_LEN).astype(np.float32)
    batch_vector_reduction_parallel(warmup_data, out_vec)

    results_reduction = []
    results_pairwise = []

    for K in batch_sizes:
        data_bytes = K * VECTOR_LEN * 4
        mb = data_bytes / (1024 ** 2)

        # Classify Cache Regime
        if mb <= 1.0:
            regime = "L1/L2 Cache Resident"
        elif mb <= 32.0:
            regime = "L3 / LLC Cache Resident"
        else:
            regime = "DRAM Streaming"

        # 1. Reduction Sum
        A = np.random.randn(K, VECTOR_LEN).astype(np.float32)
        iters = max(5, int(50_000 / (K + 1)))
        
        t0 = time.perf_counter()
        for _ in range(iters):
            batch_vector_reduction_parallel(A, out_vec)
        t_red = (time.perf_counter() - t0) / iters

        red_flops = (K - 1) * VECTOR_LEN
        red_bytes = (K + 1) * VECTOR_LEN * 4  # Read K vectors + Write 1 accumulator
        red_bw = (red_bytes / 1e9) / t_red
        red_gflops = (red_flops / 1e9) / t_red

        results_reduction.append([
            f"{K:,} vectors",
            f"{mb:.2f} MB",
            regime,
            f"{t_red*1e3:.3f} ms" if t_red >= 1e-3 else f"{t_red*1e6:.1f} µs",
            f"{red_bw:.2f} GB/s",
            f"{red_gflops:.2f} GFLOPS"
        ])

        # 2. Pairwise Addition
        if K <= 5_000:
            B = np.random.randn(K, VECTOR_LEN).astype(np.float32)
            C = np.empty((K, VECTOR_LEN), dtype=np.float32)
            t0 = time.perf_counter()
            for _ in range(iters):
                batch_pairwise_addition_parallel(A, B, C)
            t_pair = (time.perf_counter() - t0) / iters

            pair_flops = K * VECTOR_LEN
            pair_bytes = 3 * K * VECTOR_LEN * 4
            pair_bw = (pair_bytes / 1e9) / t_pair
            pair_gflops = (pair_flops / 1e9) / t_pair

            results_pairwise.append([
                f"{K:,} pairs ({2*K:,} vecs)",
                f"{3 * mb:.2f} MB",
                regime,
                f"{t_pair*1e3:.3f} ms" if t_pair >= 1e-3 else f"{t_pair*1e6:.1f} µs",
                f"{pair_bw:.2f} GB/s",
                f"{pair_gflops:.2f} GFLOPS"
            ])

    print("\n--- PART 1: Multi-Vector Reduction Addition (S = sum(V_1 ... V_K)) ---")
    print(tabulate(results_reduction, headers=["Batch Size (K)", "Working Set", "Memory Regime", "Avg Latency", "Bandwidth", "Throughput"], tablefmt="fancy_grid"))

    print("\n--- PART 2: Pairwise Batch Addition (C_k = A_k + B_k) ---")
    print(tabulate(results_pairwise, headers=["Batch Size (K)", "Working Set", "Memory Regime", "Avg Latency", "Bandwidth", "Throughput"], tablefmt="fancy_grid"))


if __name__ == "__main__":
    run_capacity_benchmarks()
