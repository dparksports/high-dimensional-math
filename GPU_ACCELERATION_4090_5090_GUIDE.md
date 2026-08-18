# GPU Acceleration Guide: RTX 4090 vs. RTX 5090 ($N = 10,000$ Vector & Matrix Arithmetic)

[![Architecture: Ada vs Blackwell](https://img.shields.io/badge/Architecture-Ada%20Lovelace%20%7C%20Blackwell-76B900.svg?logo=nvidia)](#1-hardware-specifications-comparison)
[![Compute: CUDA & Tensor Cores](https://img.shields.io/badge/Compute-FP32%20%7C%20FP16%20%7C%20BF16%20%7C%20FP8%20%7C%20FP4-blue.svg)](#3-performance-on-n--10000-operations)

This document provides a comprehensive microarchitectural analysis and performance benchmark guide comparing **Modern CPUs (ARM / x86-64)** with the **NVIDIA GeForce RTX 4090 (Ada Lovelace)** and the **NVIDIA GeForce RTX 5090 (Blackwell)** for vector and matrix arithmetic at scale ($N = 10,000$).

---

## 📸 Architecture & Hardware Comparison Infographic

![NVIDIA RTX 4090 vs RTX 5090 Architecture Comparison](./docs/assets/gpu_4090_5090_architecture.jpg)

---

## 1. Hardware Specifications Comparison

| Architectural Feature | Server/Desktop CPU (x86/ARM) | NVIDIA RTX 4090 (Ada Lovelace AD102) | NVIDIA RTX 5090 (Blackwell GB202) |
| :--- | :--- | :--- | :--- |
| **Compute Architecture** | x86-64 / ARMv9 Out-of-Order | Ada Lovelace (4N TSMC) | Blackwell (4NP TSMC) |
| **Compute Units** | 16–64 Cores (SIMD / FMA) | 128 SMs (16,384 CUDA Cores) | 170+ SMs (~21,760 CUDA Cores) |
| **Tensor Cores** | AMX / SME Tiles | 512 (4th Gen: FP16, BF16, FP8, INT8) | 680+ (5th Gen: FP16, BF16, FP8, FP6, FP4) |
| **Shader FP32 Throughput** | 1.0 – 3.5 TFLOPs | **82.6 TFLOPs** | **~125–135 TFLOPs** |
| **Dense Tensor Compute (FP16)** | 2.0 – 10.0 TFLOPs | **330 TFLOPs** (660 TF with Sparsity) | **~800+ TFLOPs** (1,600+ TF with Sparsity) |
| **Dense Tensor Compute (FP8/FP4)**| N/A | **660 TFLOPs** (FP8) | **~1,600 TFLOPs (FP8) / ~3,200 TFLOPs (FP4)** |
| **VRAM Capacity** | 32–128 GB System DDR5 | **24 GB GDDR6X** | **32 GB GDDR7** |
| **Memory Bus Width** | 128-bit – 256-bit DDR5 | 384-bit | **512-bit** |
| **Memory Bandwidth** | 50 – 100 GB/s (DDR5) | **1,008 GB/s (~1.0 TB/s)** | **~1,792 GB/s (~1.8 TB/s)** |
| **On-Chip L2 Cache** | 16 – 64 MB L3 Cache | **72 MB L2 Cache** | **128 MB L2 Cache** |
| **Host Interconnect** | Direct System Bus | PCIe 4.0 x16 (31.5 GB/s) | **PCIe 5.0 x16 (63.0 GB/s)** |
| **TDP / Power Limit** | 65W – 250W | 450W | 575W – 600W |

---

## 2. Key Microarchitectural Advances: Ada Lovelace to Blackwell

```
+---------------------------------------------------------------------------------------------------+
| RTX 4090 (Ada Lovelace AD102)             | RTX 5090 (Blackwell GB202)                            |
+---------------------------------------------------------------------------------------------------+
| 4th Gen Tensor Cores:                      | 5th Gen Blackwell Tensor Cores:                       |
| - FP16 / BF16 / FP8 / INT8 / INT4          | - Native 2nd Gen Transformer Engine                   |
| - Fixed execution pipe per sub-core        | - Micro-tensor scaling (FP4, FP6, FP8, FP16, BF16)    |
|                                            | - Double FP4/FP8 math throughput per SM               |
|                                            |                                                       |
| Memory Subsystem (GDDR6X):                 | Memory Subsystem (GDDR7):                             |
| - PAM4 signaling, 21 Gbps                  | - PAM3 signaling, 28-32 Gbps                          |
| - 384-bit bus -> 1,008 GB/s                | - 512-bit bus -> 1,792 GB/s (78% higher bandwidth)     |
| - 72 MB L2 Cache                           | - 128 MB L2 Cache (77% larger cache capacity)          |
|                                            |                                                       |
| Host Interconnect:                         | Host Interconnect:                                    |
| - PCIe 4.0 x16 (31.5 GB/s bi-directional)  | - PCIe 5.0 x16 (63.0 GB/s bi-directional)             |
+---------------------------------------------------------------------------------------------------+
```

---

## 3. Performance on $N = 10,000$ Operations

### 3.1. Single Vector Arithmetic ($1 \times 10,000$ elements, 40 KB)
- **CPU (L1/L2 Cache)**: $\approx \mathbf{0.6\ \mu s}$ (No data transfer; operates directly inside L1 data cache).
- **GPU PCIe Transfer Overhead**:
  - Sending $40\text{ KB}$ across PCIe Gen 4/5 takes $\approx 5\text{–}10\ \mu\text{s}$ (driver launch latency + PCIe transfer).
  - **Verdict**: For a single tiny vector of $10,000$ elements, the **CPU wins on raw latency** because the GPU cannot hide PCIe setup and kernel launch overhead.

### 3.2. Batch Vector Arithmetic ($5,000 \times 10,000 = 50,000,000$ elements, 572 MB)
- **Arithmetic Intensity**: $0.25\text{ FLOP/Byte}$ (DRAM bandwidth bound).
- **Multi-Core CPU (DDR5 @ 60 GB/s)**: $\approx 58.9\text{ ms}$.
- **RTX 4090 (GDDR6X @ 1,008 GB/s)**:
  $$\text{Execution Time} = \frac{572\text{ MB} \times 3}{1,008\text{ GB/s}} \approx \mathbf{1.70\text{ ms}}\quad (\mathbf{34\times\ \text{faster than CPU}})$$
- **RTX 5090 (GDDR7 @ 1,792 GB/s)**:
  $$\text{Execution Time} = \frac{572\text{ MB} \times 3}{1,792\text{ GB/s}} \approx \mathbf{0.95\text{ ms}}\quad (\mathbf{62\times\ \text{faster than CPU}})$$

---

### 3.3. Matrix Addition ($10,000 \times 10,000$, 1.14 GB working set)
$C[i, j] = A[i, j] + B[i, j]$ requires moving $3 \times 381.5\text{ MB} = 1.144\text{ GB}$ of data.

- **Multi-Core CPU (DDR5 @ 12 GB/s effective streaming)**: $\approx \mathbf{99.6\text{ ms}}$.
- **RTX 4090**:
  $$\text{Latency} \approx \frac{1.144\text{ GB}}{1,008\text{ GB/s}} \approx \mathbf{1.13\text{ ms}}\quad (\mathbf{88\times\ \text{speedup}})$$
- **RTX 5090**:
  $$\text{Latency} \approx \frac{1.144\text{ GB}}{1,792\text{ GB/s}} \approx \mathbf{0.64\text{ ms}}\quad (\mathbf{155\times\ \text{speedup}})$$

---

### 3.4. Matrix Multiplication ($10,000 \times 10,000$, $2\text{ TFLOPs}$)
Computing $C = A \times B$ performs $2 \times 10,000^3 = 2.0\times 10^{12}\text{ FLOPs} = 2\text{ TFLOPs}$.

| Processor | Precision / Engine | Effective Compute | Latency ($10k \times 10k$) | Speedup vs CPU |
| :--- | :--- | :--- | :--- | :--- |
| **High-End CPU** | FP32 (AVX-512 / BLIS) | 60 GFLOPS | **33.50 seconds** | $1.0\times$ (Baseline) |
| **RTX 4090** | FP32 CUDA Cores | 82.6 TFLOPS | **24.2 milliseconds** | **$1,384\times$** |
| **RTX 4090** | FP16 Tensor Cores (cuBLAS) | ~300 TFLOPS | **6.6 milliseconds** | **$5,075\times$** |
| **RTX 4090** | FP8 Tensor Cores (Transformer Engine)| ~600 TFLOPS | **3.3 milliseconds** | **$10,150\times$** |
| **RTX 5090** | FP32 CUDA Cores | ~130 TFLOPS | **15.4 milliseconds** | **$2,175\times$** |
| **RTX 5090** | FP16 Tensor Cores (Blackwell) | ~750 TFLOPS | **2.6 milliseconds** | **$12,880\times$** |
| **RTX 5090** | FP8 Tensor Cores (Blackwell) | ~1,500 TFLOPS | **1.3 milliseconds** | **$25,760\times$** |
| **RTX 5090** | FP4 Micro-Tensor Cores | ~3,000 TFLOPS | **0.67 milliseconds**| **$50,000\times$** |

---

## 4. Why the 128 MB L2 Cache on RTX 5090 Changes Matrix Arithmetic

In $10,000 \times 10,000$ matrix multiplication, GEMM kernels (e.g. CUTLASS / cuBLAS) split matrices into threadblock tiles ($128 \times 256$ or $256 \times 256$).
- **RTX 4090 (72 MB L2 Cache)**: Fits intermediate tile working sets, but large $K$-slices must frequently evict and reload from GDDR6X.
- **RTX 5090 (128 MB L2 Cache)**: **1.77x larger cache capacity** with over **6.0 TB/s on-chip L2 bandwidth**. Entire panels of $A$ and $B$ remain resident inside the L2 cache throughout the computation, drastically reducing GDDR7 memory bus traffic and maximizing sustained Tensor Core occupancy.

---

## 5. Sample PyTorch GPU Acceleration Code

```python
import torch
import time

def benchmark_gpu_gemm_10000(device="cuda"):
    N = 10_000
    print(f"Allocating 10,000 x 10,000 matrices on {torch.cuda.get_device_name(0)}...")

    # FP32 CUDA Core GEMM
    A_fp32 = torch.randn(N, N, device=device, dtype=torch.float32)
    B_fp32 = torch.randn(N, N, device=device, dtype=torch.float32)

    # Warmup
    _ = torch.matmul(A_fp32[:100, :100], B_fp32[:100, :100])
    torch.cuda.synchronize()

    # Benchmark FP32
    start = time.perf_counter()
    C_fp32 = torch.matmul(A_fp32, B_fp32)
    torch.cuda.synchronize()
    elapsed_fp32 = time.perf_counter() - start
    gflops_fp32 = (2 * (N ** 3) / 1e12) / elapsed_fp32

    # FP16 Tensor Core GEMM
    A_fp16 = A_fp32.half()
    B_fp16 = B_fp32.half()
    torch.cuda.synchronize()

    start = time.perf_counter()
    C_fp16 = torch.matmul(A_fp16, B_fp16)
    torch.cuda.synchronize()
    elapsed_fp16 = time.perf_counter() - start
    tflops_fp16 = (2 * (N ** 3) / 1e12) / elapsed_fp16

    print(f"FP32 GEMM (10,000 x 10,000): {elapsed_fp32*1000:.2f} ms ({gflops_fp32:.2f} TFLOPS)")
    print(f"FP16 Tensor Core GEMM:      {elapsed_fp16*1000:.2f} ms ({tflops_fp16:.2f} TFLOPS)")

if __name__ == "__main__":
    if torch.cuda.is_available():
        benchmark_gpu_gemm_10000()
    else:
        print("CUDA GPU not detected. Use CPU fallback or run on a system with RTX 4090/5090.")
```

---

## 6. Summary: When to Use CPU vs. RTX 4090 vs. RTX 5090

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│ SINGLE SMALL VECTOR (N = 10,000 / 40 KB):                                               │
│  ➜ Use CPU (L1/L2 cache resident, sub-microsecond latency, 0 PCIe transfer overhead).   │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│ STREAMING VECTORS & MATRIX ADDITION (10,000 x 10,000 / 1.14 GB):                        │
│  ➜ RTX 4090: 1.1 ms (1,008 GB/s GDDR6X)                                                 │
│  ➜ RTX 5090: 0.6 ms (1,792 GB/s GDDR7) -> Best for extreme memory streaming throughput. │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│ MATRIX MULTIPLICATION (10,000 x 10,000 / 2 TFLOPs):                                     │
│  ➜ CPU: ~33.5 seconds                                                                   │
│  ➜ RTX 4090: ~6.6 ms (FP16 Tensor Cores)                                                │
│  ➜ RTX 5090: ~2.6 ms (FP16) / ~1.3 ms (FP8) -> 12,000x - 25,000x faster than CPU!      │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```
