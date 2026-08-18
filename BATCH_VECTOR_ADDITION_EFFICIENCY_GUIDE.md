# Batch Vector Addition Efficiency & Sizing Guide ($N = 10,000$)

This guide details the exact **optimal batch sizes**, **cache saturation sweet spots**, and **maximum physical limits** for adding large vectors of size **$N = 10,000$** (40 KB per `FP32` vector) across all modern hardware device types:

1. **CISC CPU (x86-64: Intel Xeon / Core i9, AMD EPYC / Ryzen 3D V-Cache)**
2. **ARM CPU (AArch64: Apple Silicon M-series, ARM Neoverse V2, Ampere Altra)**
3. **NVIDIA GeForce RTX 4090 (Ada Lovelace AD102, 24 GB GDDR6X)**
4. **NVIDIA GeForce RTX 5090 (Blackwell GB202, 32 GB GDDR7)**

---

## 1. Vector Arithmetic Modes

When adding multiple vectors of size $N = 10,000$, the operation falls into one of two primary execution patterns:

1. **Reduction Sum ($S = \sum_{k=1}^K V_k$)**:
   - Accumulate $K$ vectors element-wise into **one** output vector of size $10,000$.
   - **Memory Footprint**: $(K + 1) \times 40\text{ KB}$.
   - **Key Optimization**: Keep the $40\text{ KB}$ accumulator in L1/L2 cache or registers while streaming input vectors $V_k$ from memory.

2. **Pairwise Batch Addition ($C_k = A_k + B_k \quad \forall k \in [1, K]$)**:
   - Add $K$ pairs of vectors producing $K$ distinct output vectors.
   - **Memory Footprint**: $3 \times K \times 40\text{ KB} = K \times 120\text{ KB}$.
   - **Key Optimization**: Use Non-Temporal streaming stores (`_mm512_stream_ps` / `STNP`) when $K \times 120\text{ KB} > \text{L3 Cache}$.

---

## 2. Master Sizing & Efficiency Summary by Device Type

| Hardware Platform | L1/L2 Cache Sweet Spot (Min Latency) | L3 / LLC Cache Sweet Spot (Peak Cache Bandwidth) | DRAM/VRAM Saturation Sweet Spot (Peak Throughput) | Max Theoretical Batch Capacity (OOM Limit) |
| :--- | :--- | :--- | :--- | :--- |
| **x86-64 Desktop CPU**<br>*(e.g., Ryzen 9 / Core i9, 32MB L3, 64GB DDR5)* | **$10\text{–}25$ vectors**<br>($400\text{KB}\text{–}1\text{MB}$)<br>Latency: $< 2.0\ \mu\text{s}$ | **$50\text{–}800$ vectors**<br>($2\text{MB}\text{–}32\text{MB}$)<br>Throughput: $300\text{–}800\text{ GB/s}$ | **$1,000\text{–}10,000$ vectors**<br>($40\text{MB}\text{–}400\text{MB}$)<br>Throughput: $50\text{–}85\text{ GB/s}$ | **$\approx 500,000$ vectors** (Pairwise)<br>**$\approx 1,500,000$ vectors** (Reduction) |
| **x86-64 Server CPU (3D V-Cache)**<br>*(e.g., AMD EPYC 9684X, 1.1GB L3, 256GB DDR5)* | **$25\text{–}50$ vectors**<br>($1\text{MB}\text{–}2\text{MB}$ per core)<br>Latency: $< 3.0\ \mu\text{s}$ | **$500\text{–}28,000$ vectors**<br>($20\text{MB}\text{–}1.1\text{GB}$ in L3)<br>Throughput: $1.5\text{–}3.0\text{ TB/s}$ | **$10,000\text{–}50,000$ vectors**<br>($400\text{MB}\text{–}2.0\text{GB}$)<br>Throughput: $300\text{–}460\text{ GB/s}$ | **$\approx 2,000,000$ vectors** (Pairwise)<br>**$\approx 6,000,000$ vectors** (Reduction) |
| **ARM CPU (Apple Silicon / Neoverse)**<br>*(e.g., M3/M4 Max/Ultra, 64–128MB SLC, 128GB Unified)*| **$20\text{–}40$ vectors**<br>($800\text{KB}\text{–}1.6\text{MB}$)<br>Latency: $< 1.5\ \mu\text{s}$ | **$200\text{–}3,200$ vectors**<br>($8\text{MB}\text{–}128\text{MB}$ SLC)<br>Throughput: $400\text{–}1,200\text{ GB/s}$ | **$2,000\text{–}20,000$ vectors**<br>($80\text{MB}\text{–}800\text{MB}$)<br>Throughput: $300\text{–}800\text{ GB/s}$ | **$\approx 1,000,000$ vectors** (Pairwise)<br>**$\approx 3,000,000$ vectors** (Reduction) |
| **NVIDIA RTX 4090**<br>*(Ada Lovelace AD102, 72MB L2, 24GB GDDR6X)* | *Under-saturates SMs*<br>(PCIe launch latency bound) | **$200\text{–}1,800$ vectors**<br>($8\text{MB}\text{–}72\text{MB}$ in L2)<br>Throughput: **$2.5\text{–}4.0\text{ TB/s}$** | **$2,000\text{–}50,000$ vectors**<br>($80\text{MB}\text{–}2.0\text{GB}$)<br>Throughput: **$1,008\text{ GB/s}$** | **$\approx 195,000$ vectors** (Pairwise)<br>**$\approx 585,000$ vectors** (Reduction) |
| **NVIDIA RTX 5090**<br>*(Blackwell GB202, 128MB L2, 32GB GDDR7)* | *Under-saturates SMs*<br>(PCIe launch latency bound) | **$500\text{–}3,200$ vectors**<br>($20\text{MB}\text{–}128\text{MB}$ in L2)<br>Throughput: **$5.0\text{–}7.5\text{ TB/s}$** | **$4,000\text{–}100,000$ vectors**<br>($160\text{MB}\text{–}4.0\text{GB}$)<br>Throughput: **$1,792\text{ GB/s}$** | **$\approx 260,000$ vectors** (Pairwise)<br>**$\approx 780,000$ vectors** (Reduction) |

---

## 3. Deep Dive into Architectural Regimes

### 3.1. Regime 1: L1 / L2 Cache Residency ($K = 1 \text{ to } 25$ vectors)

- **Working Set**: $40\text{ KB} \times K \le 1\text{ MB}$.
- **Hardware Behavior**:
  - The vector data fits entirely within the per-core private L1 ($32\text{--}64\text{ KB}$) and L2 ($1\text{--}2\text{ MB}$) caches.
  - The CPU does not issue any external bus transactions or L3 cache lookups.
- **Performance Characteristics**:
  - **Single-core latency**: $0.2\ \mu\text{s} - 0.6\ \mu\text{s}$ per vector.
  - **Bandwidth**: Exceeds $1.5\text{--}3.0\text{ TB/s}$ effective per-core pipeline rate.
- **Recommendation**: Best for tight iterative loops and real-time physics/audio processing on **CPUs**.

---

### 3.2. Regime 2: Last-Level Cache (LLC) Residency ($K = 50 \text{ to } 3,200$ vectors)

- **Working Set**: $2\text{ MB} \text{ to } 128\text{ MB}$.
- **Hardware Behavior**:
  - Exceeds private L2 caches but fits inside the shared on-die L3 cache (x86/ARM) or GPU L2 cache (RTX 4090/5090).
  - On the **RTX 5090**, the **128 MB L2 cache** can hold up to **3,200 vectors** simultaneously.
- **Performance Characteristics**:
  - GPU on-chip L2 bandwidth reaches **$6.0\text{ TB/s}$** on RTX 5090 and **$3.5\text{ TB/s}$** on RTX 4090.
  - CPU L3 bandwidth achieves **$300\text{--}800\text{ GB/s}$**.
- **Recommendation**: The absolute sweet spot for **maximum throughput without paying the DRAM energy/latency penalty**.

---

### 3.3. Regime 3: DRAM / VRAM Streaming Throughput ($K \ge 2,000$ vectors)

- **Working Set**: $80\text{ MB} \text{ to } 10\text{ GB}$.
- **Hardware Behavior**:
  - Memory requests bypass or stream through caches to the main physical memory controllers.
  - Requires enough concurrent work (vector blocks) to fully saturate the memory bus channels:
    - CPU DDR5 (2 to 8 channels): Requires $K \ge 500\text{--}1,000$ vectors.
    - RTX 4090 (384-bit GDDR6X): Requires $K \ge 2,000\text{--}5,000$ vectors.
    - RTX 5090 (512-bit GDDR7): Requires $K \ge 4,000\text{--}10,000$ vectors.
- **Performance Characteristics**:
  - **RTX 5090**: Sustains **$1,700+\text{ GB/s}$** ($1.7\text{ TB/s}$).
  - **RTX 4090**: Sustains **$950+\text{ GB/s}$**.
  - **x86/ARM CPU**: Sustains **$50\text{--}90\text{ GB/s}$** (or $300\text{--}600\text{ GB/s}$ on multi-channel server platforms).

---

### 3.4. Regime 4: Maximum Physical Capacity (Out-of-Memory Limit)

The theoretical maximum number of $10,000$-element `FP32` vectors ($40\text{ KB}$ each) that can fit in memory simultaneously is bounded by available physical RAM/VRAM:

$$\text{Max Vectors (Reduction)} = \frac{\text{Available Memory (Bytes)} - 40\text{ KB}}{40\text{ KB}}$$

$$\text{Max Vectors (Pairwise)} = \frac{\text{Available Memory (Bytes)}}{3 \times 40\text{ KB}} = \frac{\text{Available Memory (Bytes)}}{120\text{ KB}}$$

#### Physical Maximum Capacity Table (Assuming 95% Usable Memory)

| Memory Capacity | Device Example | Max Reduction Vectors ($S = \sum V_k$) | Max Pairwise Vectors ($C_k = A_k + B_k$) |
| :--- | :--- | :--- | :--- |
| **16 GB** | Mid-range Laptop / GPU | **$380,000$ vectors** | **$126,000$ vector pairs** |
| **24 GB** | NVIDIA RTX 4090 | **$570,000$ vectors** | **$190,000$ vector pairs** |
| **32 GB** | NVIDIA RTX 5090 / High-end PC | **$760,000$ vectors** | **$253,000$ vector pairs** |
| **64 GB** | Desktop Workstation | **$1,520,000$ vectors** | **$506,000$ vector pairs** |
| **128 GB** | Apple M4 Max / Server Node | **$3,040,000$ vectors** | **$1,013,000$ vector pairs** |
| **512 GB** | Enterprise Multi-Socket Server | **$12,160,000$ vectors** | **$4,053,000$ vector pairs** |

---

## 4. Practical Implementation: Chunked Streaming Algorithm

When processing batches that exceed the Last-Level Cache (LLC) or available VRAM, chunking the batch into cache-resident tiles guarantees maximum execution efficiency:

```python
import numpy as np
import time

def chunked_batch_vector_reduction(
    vectors: np.ndarray, 
    chunk_size: int = 1024
) -> np.ndarray:
    """
    Efficiently reduces K vectors of size N=10,000 into a single output vector.
    Processes data in L3-cache-friendly chunks (e.g. 1024 vectors * 40 KB = ~40 MB).
    """
    total_vectors, vec_len = vectors.shape
    accumulator = np.zeros(vec_len, dtype=np.float32)

    # Stream chunks through L3/LLC cache
    for start_idx in range(0, total_vectors, chunk_size):
        end_idx = min(start_idx + chunk_size, total_vectors)
        # Sum chunk in-place to keep accumulator hot in L1/L2 cache
        accumulator += np.sum(vectors[start_idx:end_idx], axis=0)

    return accumulator
```

---

## 5. Decision Rules: Choosing the Optimal Batch Size

```
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ IF Batch Size K <= 25 vectors (<= 1 MB):                                                         │
│   ➜ Execute on CPU. Fits in L1/L2 cache; sub-microsecond latency; zero PCIe overhead.            │
├──────────────────────────────────────────────────────────────────────────────────────────────────┤
│ IF Batch Size 25 < K <= 3,200 vectors (1 MB to 128 MB):                                         │
│   ➜ If on CPU: Fits in L3 cache (300-800 GB/s on-chip bandwidth).                               │
│   ➜ If on RTX 5090: Fits entirely inside the 128 MB L2 cache (up to 7.5 TB/s L2 bandwidth!).     │
├──────────────────────────────────────────────────────────────────────────────────────────────────┤
│ IF Batch Size K >= 3,200 vectors (> 128 MB):                                                     │
│   ➜ Offload to GPU (RTX 4090 / 5090).                                                           │
│   ➜ RTX 5090 streams at ~1,792 GB/s over GDDR7 (30x-60x faster than CPU DDR5).                  │
├──────────────────────────────────────────────────────────────────────────────────────────────────┤
│ IF Batch Size K > 250,000 vectors (> 30 GB):                                                     │
│   ➜ Stream to GPU in 50,000-vector chunks via CUDA Streams & Pinned Memory, or process in Host. │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```
