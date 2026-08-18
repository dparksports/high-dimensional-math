# High-Performance Vector & Matrix Arithmetic on Modern ARM & CISC (x86) CPUs

This guide details the architectural principles, microarchitectural optimizations, and practical software implementations for executing high-efficiency arithmetic on vectors and matrices of size **10,000** on modern **ARM (RISC)** and **x86-64 (CISC)** processors.

---

## 1. Executive Summary & Problem Sizing ($N = 10,000$)

![Comparing Modern CPU Vector & Matrix Compute Architectures](./docs/assets/cpu_simd_architecture.jpg)

When working with single-precision floating-point numbers (`float32` / 4 bytes):

| Operation | Dimension | Working Set (Bytes) | Cache Residence | FLOPs | Bound Classification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Single Vector Op** | $1 \times 10,000$ | $40\text{ KB}$ | L1 / L2 Cache | $10^4$ ($10\text{ KFLOPs}$) | **L1/L2 Cache Bandwidth** |
| **Batch Vector Op** | $1,000 \times 10,000$ | $40\text{ MB} \times 3 \approx 120\text{ MB}$ | Exceeds L3 Cache | $10^7$ ($10\text{ MFLOPs}$) | **DRAM Memory Bandwidth** |
| **Matrix Addition** | $10,000 \times 10,000$ | $3 \times 400\text{ MB} = 1.2\text{ GB}$ | Exceeds L3 Cache | $10^8$ ($0.1\text{ GFLOPs}$) | **DRAM Memory Bandwidth** |
| **Matrix Multiplication** | $10,000 \times 10,000$ | $3 \times 400\text{ MB} = 1.2\text{ GB}$ | Exceeds L3 Cache | $2 \times 10^{12}$ ($2\text{ TFLOPs}$) | **Compute Bound (with Blocking)** |

### Key Insight
- **Element-wise arithmetic** (addition, subtraction, element-wise multiplication, scaling) on large vectors and matrices has an **Arithmetic Intensity of $\le 0.25 \text{ FLOP/Byte}$**. It will always be bounded by the memory bus bandwidth (DRAM or cache).
- **Matrix Multiplication (GEMM)** has an **Arithmetic Intensity of $O(N) \approx 2500 \text{ FLOP/Byte}$** when tiled into caches, allowing the CPU to reach **90–95% of theoretical peak compute throughput (GFLOPS)**.

---

## 2. Hardware Microarchitecture: CISC (x86-64) vs. ARM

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

## 3. Core Optimization Principles

### 3.1. Mitigating Memory-Bandwidth Bottlenecks (Vectors & Matrix Addition)

1. **Non-Temporal (Streaming) Stores**:
   When writing $1.2\text{ GB}$ of matrix data, standard cache writes trigger **Read-For-Ownership (RFO)**. The CPU fetches the cache line from DRAM before modifying and writing it back, doubling memory bus traffic. Non-temporal stores write directly to DRAM, bypassing caches.
2. **Loop Unrolling & Register Pipelining**:
   Unrolling loops 4x to 8x exposes independent instruction streams, allowing out-of-order execution engines to saturate multiple memory load/store ports.
3. **Cache Line Alignment**:
   Align all arrays to **64-byte boundaries** (cache line size and AVX-512 register size) using `posix_memalign` or aligned NumPy buffers to prevent split-cache-line access penalties.

### 3.2. Hierarchical Cache Blocking for Matrix Multiplication (GotoBLAS / BLIS)

![High-Performance Matrix Multiplication (GEMM) Cache Hierarchy and Register Tiling](./docs/assets/cache_blocking_gemm.jpg)

To compute $C = A \times B$ for $10,000 \times 10,000$ matrices without thrashing the cache hierarchy, the algorithm uses a **5-layer nested loop structure**:

```
[Full Matrix: 10,000 x 10,000]
       │
       ▼ Loop 5 (j_c): Partition columns into N_c blocks (Fits in L3 Cache)
       │
       ▼ Loop 4 (k_c): Partition inner dimension into K_c panels (Pack B into L2 Cache)
       │
       ▼ Loop 3 (i_c): Partition rows into M_c panels (Pack A into L1 Cache)
       │
       ▼ Loop 2 (j_r): Step by N_r micro-tile width
       │
       ▼ Loop 1 (i_r): Step by M_r micro-tile height
       │
       ▼ [Micro-Kernel]: Accumulate M_r x N_r sub-tile in SIMD registers
```

#### Why Buffer Packing is Essential
Directly striding across large matrices causes **TLB misses** and **cache set conflicts**. Packing sub-matrices $A_i$ and $B_j$ into contiguous linear micro-panels ensures:
- 100% sequential memory streaming.
- Complete elimination of TLB thrashing.
- Zero cache associativity conflicts.

### 3.3. SIMD Register Tiling (The Micro-Kernel)
In the innermost loop, the CPU keeps the accumulator sub-matrix in vector registers:
- **AVX-512**: $M_r = 6$, $N_r = 32$ (uses 12 `zmm` registers for $C$, 2 for $B$, 1 for broadcast $A$).
- **ARM NEON**: $M_r = 8$, $N_r = 8$ (uses 16 `q` registers for $C$, 2 for $B$, 2 for broadcast $A$).

On each step $k$:
1. Broadcast scalar $A[i, k]$ into a vector register.
2. Load vector row from packed $B[k, :]$.
3. Execute Fused-Multiply-Accumulate (`vfmadd231ps` on x86, `fmla` on ARM).

---

## 4. Multi-Threading & NUMA Awareness

At $N = 10,000$, a single matrix spans $400\text{ MB}$, and 3 matrices take $1.2\text{ GB}$.
- **NUMA First-Touch Allocation**: Memory pages in Linux are physically allocated on the NUMA node of the CPU core that *first writes* to them. If thread 0 allocates and zeroes the matrices, all memory sits on socket 0, starving other sockets of memory bandwidth. Initialize matrices in parallel across OpenMP threads.
- **Thread Partitioning**: Partition Loop 5 ($N_c$) and Loop 3 ($M_c$) across cores. Do not parallelize the innermost micro-kernel.

---

## 5. Software Stack Recommendations

1. **Tier 1 (Maximum Performance - 90%+ Peak Hardware FLOPs)**:
   - **Intel oneMKL** (for Intel CPUs with AVX-512 / AMX).
   - **OpenBLAS / BLIS** (for AMD Zen CPUs and ARM Neoverse).
   - **Apple Accelerate Framework** (for Apple Silicon M-series using Apple AMX).
   - **Arm Performance Libraries (ArmPL)** (for ARM enterprise servers).
2. **Tier 2 (JIT / High-Level Performance - 70–85% Peak)**:
   - **Numba** with `@njit(parallel=True, fastmath=True)`.
   - **PyTorch CPU** (`torch.matmul`) with multi-threaded MKL/oneDNN backend.
   - **NumPy / SciPy** linked against OpenBLAS/MKL.
3. **Tier 3 (Custom C/C++ Extensions)**:
   - Using intrinsic headers `<immintrin.h>` (x86) or `<arm_neon.h>` / `<arm_sve.h>` (ARM) wrapped via `ctypes` or `cffi`.

---

## 6. GPU Acceleration (RTX 4090 vs. RTX 5090)

For an in-depth hardware architecture comparison and performance analysis scaling beyond CPUs to the **NVIDIA GeForce RTX 4090 (Ada Lovelace)** and **RTX 5090 (Blackwell)** with GDDR7 1.8 TB/s memory bandwidth, 128 MB L2 cache, and 5th Gen Blackwell Tensor Cores, see:
- 📗 **[`GPU_ACCELERATION_4090_5090_GUIDE.md`](./GPU_ACCELERATION_4090_5090_GUIDE.md)**

