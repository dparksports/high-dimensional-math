#!/usr/bin/env python3
"""
benchmark_c_simd.py
====================
Compiles custom_simd_kernel.c with native host vector extensions (AVX2/AVX-512 on x86, NEON on ARM)
and benchmarks performance through Python ctypes.
"""

import ctypes
import os
import shutil
import subprocess
import time
import numpy as np
from tabulate import tabulate

C_SRC = os.path.join(os.path.dirname(__file__), "custom_simd_kernel.c")
SO_LIB = os.path.join(os.path.dirname(__file__), "libcustom_simd.so")


def find_c_compiler():
    for cc in ["gcc", "clang", "cc"]:
        if shutil.which(cc):
            return cc
    return None


def compile_c_library():
    cc = find_c_compiler()
    if not cc:
        print("Note: No C compiler (gcc/clang) found in system PATH.")
        print(f"  Source code is preserved in: {C_SRC}")
        print("  When gcc/clang is available, compile with:")
        print(f"    gcc -O3 -march=native -ffast-math -fopenmp -fPIC -shared -o {SO_LIB} {C_SRC}")
        return False

    print(f"Compiling C SIMD kernel with {cc} -O3 -march=native -fopenmp...")
    cmd = [
        cc,
        "-O3",
        "-march=native",
        "-ffast-math",
        "-fopenmp",
        "-fPIC",
        "-shared",
        "-o",
        SO_LIB,
        C_SRC,
    ]
    subprocess.check_call(cmd)
    print("Compilation successful -> libcustom_simd.so")
    return True


def load_c_library():
    if not os.path.exists(SO_LIB):
        if not compile_c_library():
            return None
    
    try:
        lib = ctypes.CDLL(SO_LIB)
    except Exception as e:
        print(f"Could not load shared library: {e}")
        return None

    # 1. vector_fma_simd
    lib.vector_fma_simd.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.c_int,
    ]
    lib.vector_fma_simd.restype = None

    # 2. batch_vector_fma_parallel
    lib.batch_vector_fma_parallel.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.batch_vector_fma_parallel.restype = None

    # 3. matrix_add_simd_parallel
    lib.matrix_add_simd_parallel.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.matrix_add_simd_parallel.restype = None

    return lib


def run_c_benchmarks():
    print("\n" + "=" * 80)
    print("BENCHMARK: Native C SIMD (AVX2/AVX-512/NEON) via Python ctypes")
    print("=" * 80)

    lib = load_c_library()
    if lib is None:
        print("[INFO] Native C compiler not found in current container environment.")
        print(f"       C SIMD source code is available at: {C_SRC}")
        print("       The C file contains explicit AVX-512, AVX2, and ARM NEON intrinsics.")
        return

    # Test 1: Single Vector FMA (N = 10,000)
    VEC_N = 10_000
    a_v = np.random.randn(VEC_N).astype(np.float32)
    b_v = np.random.randn(VEC_N).astype(np.float32)
    c_v = np.empty(VEC_N, dtype=np.float32)
    scale = 2.5

    a_ptr = a_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    b_ptr = b_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    c_ptr = c_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    # Warmup
    lib.vector_fma_simd(a_ptr, b_ptr, c_ptr, scale, VEC_N)

    iters = 20_000
    t0 = time.perf_counter()
    for _ in range(iters):
        lib.vector_fma_simd(a_ptr, b_ptr, c_ptr, scale, VEC_N)
    t_single = (time.perf_counter() - t0) / iters

    # Test 2: Batch Vector FMA (5,000 x 10,000)
    NUM_VECS = 5_000
    A_batch = np.random.randn(NUM_VECS, VEC_N).astype(np.float32)
    B_batch = np.random.randn(NUM_VECS, VEC_N).astype(np.float32)
    C_batch = np.empty((NUM_VECS, VEC_N), dtype=np.float32)

    A_b_ptr = A_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    B_b_ptr = B_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    C_b_ptr = C_batch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    # Warmup
    lib.batch_vector_fma_parallel(A_b_ptr, B_b_ptr, C_b_ptr, scale, NUM_VECS, VEC_N)

    iters_batch = 10
    t0 = time.perf_counter()
    for _ in range(iters_batch):
        lib.batch_vector_fma_parallel(A_b_ptr, B_b_ptr, C_b_ptr, scale, NUM_VECS, VEC_N)
    t_batch = (time.perf_counter() - t0) / iters_batch

    # Test 3: Matrix Addition 10,000 x 10,000
    MAT_N = 10_000
    print(f"\nAllocating matrices for 10,000 x 10,000 C SIMD addition (1.2 GB working set)...")
    A_mat = np.random.randn(MAT_N, MAT_N).astype(np.float32)
    B_mat = np.random.randn(MAT_N, MAT_N).astype(np.float32)
    C_mat = np.empty((MAT_N, MAT_N), dtype=np.float32)

    A_m_ptr = A_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    B_m_ptr = B_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    C_m_ptr = C_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    # Warmup
    lib.matrix_add_simd_parallel(A_m_ptr, B_m_ptr, C_m_ptr, 100)

    iters_mat = 5
    t0 = time.perf_counter()
    for _ in range(iters_mat):
        lib.matrix_add_simd_parallel(A_m_ptr, B_m_ptr, C_m_ptr, MAT_N)
    t_mat = (time.perf_counter() - t0) / iters_mat

    # Verification
    expected_c = a_v + b_v * scale
    np.testing.assert_allclose(c_v, expected_c, rtol=1e-5, atol=1e-5)
    print("✓ Numerical correctness verified against NumPy reference!")

    summary = [
        [
            "Single Vector FMA (10,000 elements)",
            f"{t_single*1e6:.2f} µs",
            f"{(2 * VEC_N) / (t_single * 1e9):.2f} GFLOPS",
            f"{(3 * VEC_N * 4) / (t_single * 1e9):.2f} GB/s",
        ],
        [
            f"Batch Vector FMA ({NUM_VECS:,} x {VEC_N:,})",
            f"{t_batch*1e3:.2f} ms",
            f"{(2 * NUM_VECS * VEC_N) / (t_batch * 1e9):.2f} GFLOPS",
            f"{(3 * NUM_VECS * VEC_N * 4) / (t_batch * 1e9):.2f} GB/s",
        ],
        [
            f"Matrix Addition ({MAT_N:,} x {MAT_N:,})",
            f"{t_mat*1e3:.2f} ms",
            f"{(MAT_N * MAT_N) / (t_mat * 1e9):.2f} GFLOPS",
            f"{(3 * MAT_N * MAT_N * 4) / (t_mat * 1e9):.2f} GB/s",
        ],
    ]

    print("\n" + tabulate(summary, headers=["Operation", "Time", "Throughput (GFLOPS)", "Bandwidth (GB/s)"], tablefmt="fancy_grid"))


if __name__ == "__main__":
    run_c_benchmarks()
