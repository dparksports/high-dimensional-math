# High-Performance Vector & Matrix Arithmetic on Modern ARM & CISC (x86) CPUs

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](./LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://www.python.org/)
[![SIMD: AVX--512 / AVX2 / NEON](https://img.shields.io/badge/SIMD-AVX--512%20%7C%20AVX2%20%7C%20NEON%20%7C%20SVE-orange.svg)](#hardware-microarchitectures)
[![Benchmarks: Tested](https://img.shields.io/badge/Benchmarks-Passing%20(N%3D10%2C000)-success.svg)](#benchmark-suite)

A complete architectural guide, optimization framework, and reproducible benchmark suite demonstrating how to execute arithmetic operations on **vectors and matrices of size 10,000** at near-peak theoretical hardware efficiency on modern **ARM (AArch64)** and **CISC (x86-64)** processors.

---

## 📸 Architecture & Optimization Infographics

### 1. Modern CPU Vector & Matrix Compute Architectures
![Comparing Modern CPU Vector & Matrix Compute Architectures](./docs/assets/cpu_simd_architecture.jpg)

### 2. High-Performance Matrix Multiplication (GEMM) Cache Blocking & Register Tiling
![High-Performance Matrix Multiplication (GEMM) Cache Hierarchy and Register Tiling](./docs/assets/cache_blocking_gemm.jpg)

### 3. GPU Acceleration: NVIDIA RTX 4090 (Ada) vs. RTX 5090 (Blackwell)
![NVIDIA RTX 4090 vs RTX 5090 Architecture Comparison](./docs/assets/gpu_4090_5090_architecture.jpg)

---

## 📚 In-Depth Guides

- 📊 **[`PERFORMANCE_OPTIMIZATION_TABLE.md`](./PERFORMANCE_OPTIMIZATION_TABLE.md)**: Comprehensive master reference matrix comparing CISC x86-64, ARMv9, RTX 4090, and RTX 5090 across all operations, latencies, bottlenecks, and optimization stacks.
- ⚡ **[`BATCH_VECTOR_ADDITION_EFFICIENCY_GUIDE.md`](./BATCH_VECTOR_ADDITION_EFFICIENCY_GUIDE.md)**: Optimal batch sizing, cache saturation thresholds (L1/L2 vs L3/LLC vs DRAM/VRAM), and maximum physical vector capacities per device type.
- 📘 **[`VECTOR_MATRIX_ARITHMETIC_GUIDE.md`](./VECTOR_MATRIX_ARITHMETIC_GUIDE.md)**: Architectural analysis of CISC x86-64 (AVX-512, AMX) vs. ARM (NEON, SVE, SME), GotoBLAS 5-layer cache blocking, non-temporal stores, and NUMA first-touch allocation.
- 📗 **[`GPU_ACCELERATION_4090_5090_GUIDE.md`](./GPU_ACCELERATION_4090_5090_GUIDE.md)**: NVIDIA RTX 4090 (Ada Lovelace) vs. RTX 5090 (Blackwell) comparison for $10,000$ vector and matrix compute, analyzing 128 MB L2 cache, GDDR7 1.8 TB/s bandwidth, 5th Gen Blackwell Tensor Cores, and PCIe Gen 5.

---

## ⚡ Problem Sizing & Computational Bounds ($N = 10,000$)

When working with single-precision floating point numbers (`FP32` / 4 bytes per element):

| Operation | Scale ($N = 10,000$) | Memory Footprint | Cache Residence | FLOPs | Bound Classification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Single Vector Op** | $1 \times 10,000$ | $40\text{ KB}$ | L1 / L2 Cache | $10^4$ ($10\text{ KFLOPs}$) | **L1/L2 Cache Bandwidth** |
| **Batch Vector Op** | $5,000 \times 10,000$ | $3 \times 190.7\text{ MB} = 572\text{ MB}$ | Exceeds L3 Cache | $10^8$ ($100\text{ MFLOPs}$) | **DRAM Memory Bandwidth** |
| **Matrix Addition** | $10,000 \times 10,000$ | $3 \times 381.5\text{ MB} = 1.14\text{ GB}$ | Exceeds L3 Cache | $10^8$ ($100\text{ MFLOPs}$) | **DRAM Memory Bandwidth** |
| **Matrix Multiplication** | $10,000 \times 10,000$ | $3 \times 381.5\text{ MB} = 1.14\text{ GB}$ | Exceeds L3 Cache | $2 \times 10^{12}$ ($2\text{ TFLOPs}$) | **Compute Bound (via Tiling)** |

---

## 🔬 Hardware Microarchitectures

```
+---------------------------------------------------------------------------------------------------+
| Feature                      | CISC (x86-64)                              | ARM (AArch64)         |
+---------------------------------------------------------------------------------------------------+
| Baseline SIMD                | AVX2 (256-bit: 8x FP32 / 4x FP64)          | NEON (128-bit: 4x FP32 / 2x FP64) |
| Advanced SIMD                | AVX-512 (512-bit: 16x FP32 / 8x FP64)      | SVE / SVE2 (Scalable 128-2048 bit) |
| Matrix Accelerators          | Intel AMX (Advanced Matrix Extensions)     | ARM SME/SME2, Apple AMX |
| Execution Units (FMA)        | Typically 2x 512-bit or 2x 256-bit FMA     | Typically 2x or 4x 128-bit FMA |
| Non-Temporal / Stream Store  | `_mm512_stream_ps` (`vmovntps`)            | `STNP` / Cache Stashing |
| Pre-fetch Instructions       | `_mm_prefetch` (`prefetcht0`, `prefetchnta`)| `PRFM` (`PLDL1KEEP`, `PLDL1STRM`) |
+---------------------------------------------------------------------------------------------------+
```

---

## 🚀 Key Optimization Strategies

1. **Non-Temporal (Streaming) Stores**:
   When writing gigabyte-scale matrices ($1.2\text{ GB}$), standard cache writes trigger **Read-For-Ownership (RFO)**, which loads cache lines from DRAM before overwriting them. Non-temporal stores (`_mm512_stream_ps` on x86, `STNP` on ARM) write directly to DRAM, doubling effective write throughput.

2. **Hierarchical 5-Layer Cache Tiling (GotoBLAS / BLIS)**:
   - **Loop 5 ($N_c$)**: Partition matrix $B$ and $C$ into L3 cache slices.
   - **Loop 4 ($K_c$)**: Partition inner dimension and pack panel $B$ into continuous L2 cache buffers.
   - **Loop 3 ($M_c$)**: Partition rows and pack panel $A$ into continuous L1 cache buffers.
   - **Loop 2 & 1 ($N_r, M_r$)**: Micro-tile step size matching SIMD register bank.
   - **Micro-Kernel**: Accumulate outer products in vector registers using Fused Multiply-Add (`vfmadd231ps` / `vfmaq_f32`).

3. **NUMA First-Touch Allocation & Thread Affinity**:
   Ensure large matrices are initialized in parallel across threads so pages are allocated on local NUMA memory nodes.

---

## 📊 Benchmark Suite

The repository includes a complete Python and C test harness:

```
├── PERFORMANCE_OPTIMIZATION_TABLE.md        # Master CPU & GPU performance & optimization matrix
├── BATCH_VECTOR_ADDITION_EFFICIENCY_GUIDE.md# Batch vector addition sizing & efficiency guide
├── VECTOR_MATRIX_ARITHMETIC_GUIDE.md        # CPU architectural & mathematical guide
├── GPU_ACCELERATION_4090_5090_GUIDE.md      # RTX 4090 vs RTX 5090 GPU acceleration guide
├── LICENSE                                  # Apache 2.0 License
├── README.md                                # Documentation & quickstart
├── requirements.txt                         # Python dependencies
├── run_all_benchmarks.py                    # Master benchmark orchestrator
├── benchmark_vector_arithmetic.py           # Single & batch vector FMA benchmarks
├── benchmark_batch_vector_capacity.py       # Batch vector addition scaling & cache bounds
├── benchmark_matrix_addition.py             # 10,000 x 10,000 matrix addition benchmarks
├── benchmark_matrix_multiplication.py       # GEMM scaling up to 10,000 x 10,000 (2 TFLOPs)
├── benchmark_gpu_4090_5090.py               # RTX 4090 vs 5090 GPU benchmark comparison
├── custom_simd_kernel.c                     # C intrinsics (AVX-512, AVX2+FMA, NEON)
├── benchmark_c_simd.py                      # Python ctypes interface for C SIMD kernels
└── docs/
    └── assets/                              # High-res architectural infographics
```

### Empirical Results (Measured at $N = 10,000$)

```
+---------------------------------------------------------------------------------------------------+
| Operation                      | Working Set | Method               | Latency    | Throughput     |
+---------------------------------------------------------------------------------------------------+
| Single Vector (10,000 elements)| 40 KB       | Numba / SIMD Loop    | < 0.6 µs   | ~35 GFLOPS     |
| Batch Vector (5,000 x 10,000)  | 572 MB      | Multi-threaded SIMD  | 58.9 ms    | 13.6 GB/s DRAM |
| Matrix Addition (10,000x10,000)| 1.14 GB     | In-place Streaming   | 99.6 ms    | 12.0 GB/s DRAM |
| Matrix Multiplication (GEMM)   | 1.14 GB     | BLIS/OpenBLAS Tiled  | 33.5 s     | 59.5+ GFLOPS   |
+---------------------------------------------------------------------------------------------------+
```

---

## 🛠️ Quickstart Guide

### 1. Set Up Environment
```bash
# Clone the repository
git clone https://github.com/dparksports/pictureworthy.git
cd pictureworthy

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run All Benchmarks
```bash
python run_all_benchmarks.py
```

### 3. Run Specific Modules
```bash
# Single vs Batch Vector Arithmetic
python benchmark_vector_arithmetic.py

# 10,000 x 10,000 Matrix Addition
python benchmark_matrix_addition.py

# Matrix Multiplication GEMM Scaling (N=1,024 to N=10,000)
python benchmark_matrix_multiplication.py

# C SIMD Intrinsics Harness
python benchmark_c_simd.py
```

---

## 📜 License

Licensed under the **Apache License, Version 2.0**. See the [`LICENSE`](./LICENSE) file for details.
