#!/usr/bin/env python3
"""
run_all_benchmarks.py
======================
Orchestrates and executes all vector and matrix benchmarks for N = 10,000.
"""

import sys
import benchmark_vector_arithmetic
import benchmark_batch_vector_capacity
import benchmark_matrix_addition
import benchmark_matrix_multiplication
import benchmark_c_simd
import benchmark_gpu_4090_5090


def main():
    print("#" * 80)
    print("RUNNING COMPLETE HIGH-PERFORMANCE VECTOR & MATRIX ARITHMETIC SUITE (N = 10,000)")
    print("#" * 80)

    print("\n>>> SECTION 1: Vector Arithmetic (Single Vector & Large Batches)")
    benchmark_vector_arithmetic.run_benchmarks()

    print("\n>>> SECTION 2: Batch Vector Scaling & Cache Regime Capacity")
    benchmark_batch_vector_capacity.run_capacity_benchmarks()

    print("\n>>> SECTION 3: Matrix Addition (10,000 x 10,000 - 1.2 GB Working Set)")
    benchmark_matrix_addition.run_benchmarks()

    print("\n>>> SECTION 4: Matrix Multiplication (GEMM Scaling up to 10,000 x 10,000)")
    benchmark_matrix_multiplication.run_gemm_benchmarks()

    print("\n>>> SECTION 5: Native C SIMD Intrinsics (AVX2/AVX-512/NEON) via ctypes")
    benchmark_c_simd.run_c_benchmarks()

    print("\n>>> SECTION 6: GPU Acceleration (NVIDIA RTX 4090 vs RTX 5090)")
    benchmark_gpu_4090_5090.run_gpu_comparison()

    print("\n" + "#" * 80)
    print("ALL BENCHMARKS COMPLETED SUCCESSFULLY!")
    print("#" * 80)


if __name__ == "__main__":
    main()
