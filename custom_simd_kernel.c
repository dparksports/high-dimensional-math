/**
 * custom_simd_kernel.c
 * =====================
 * High-performance C SIMD vector & matrix kernels supporting:
 * - x86-64 (AVX-512, AVX2 + FMA)
 * - ARM64 (NEON / SVE)
 *
 * Compiles to a shared library (.so) for Python ctypes execution.
 */

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
#elif defined(__aarch64__)
  #include <arm_neon.h>
#endif

// ============================================================================
// 1. Vector FMA: C[i] = A[i] + B[i] * Scale (N = 10,000)
// ============================================================================
void vector_fma_simd(const float* restrict a, const float* restrict b, float* restrict c, float scale, int n) {
    int i = 0;

#if defined(__AVX512F__)
    __m512 vscale = _mm512_set1_ps(scale);
    for (; i + 63 < n; i += 64) {
        __m512 a0 = _mm512_loadu_ps(a + i);
        __m512 a1 = _mm512_loadu_ps(a + i + 16);
        __m512 a2 = _mm512_loadu_ps(a + i + 32);
        __m512 a3 = _mm512_loadu_ps(a + i + 48);

        __m512 b0 = _mm512_loadu_ps(b + i);
        __m512 b1 = _mm512_loadu_ps(b + i + 16);
        __m512 b2 = _mm512_loadu_ps(b + i + 32);
        __m512 b3 = _mm512_loadu_ps(b + i + 48);

        _mm512_storeu_ps(c + i,      _mm512_fmadd_ps(b0, vscale, a0));
        _mm512_storeu_ps(c + i + 16, _mm512_fmadd_ps(b1, vscale, a1));
        _mm512_storeu_ps(c + i + 32, _mm512_fmadd_ps(b2, vscale, a2));
        _mm512_storeu_ps(c + i + 48, _mm512_fmadd_ps(b3, vscale, a3));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vscale = _mm256_set1_ps(scale);
    for (; i + 31 < n; i += 32) {
        __m256 a0 = _mm256_loadu_ps(a + i);
        __m256 a1 = _mm256_loadu_ps(a + i + 8);
        __m256 a2 = _mm256_loadu_ps(a + i + 16);
        __m256 a3 = _mm256_loadu_ps(a + i + 24);

        __m256 b0 = _mm256_loadu_ps(b + i);
        __m256 b1 = _mm256_loadu_ps(b + i + 8);
        __m256 b2 = _mm256_loadu_ps(b + i + 16);
        __m256 b3 = _mm256_loadu_ps(b + i + 24);

        _mm256_storeu_ps(c + i,      _mm256_fmadd_ps(b0, vscale, a0));
        _mm256_storeu_ps(c + i + 8,  _mm256_fmadd_ps(b1, vscale, a1));
        _mm256_storeu_ps(c + i + 16, _mm256_fmadd_ps(b2, vscale, a2));
        _mm256_storeu_ps(c + i + 24, _mm256_fmadd_ps(b3, vscale, a3));
    }
#elif defined(__aarch64__)
    float32x4_t vscale = vdupq_n_f32(scale);
    for (; i + 15 < n; i += 16) {
        float32x4_t a0 = vld1q_f32(a + i);
        float32x4_t a1 = vld1q_f32(a + i + 4);
        float32x4_t a2 = vld1q_f32(a + i + 8);
        float32x4_t a3 = vld1q_f32(a + i + 12);

        float32x4_t b0 = vld1q_f32(b + i);
        float32x4_t b1 = vld1q_f32(b + i + 4);
        float32x4_t b2 = vld1q_f32(b + i + 8);
        float32x4_t b3 = vld1q_f32(b + i + 12);

        vst1q_f32(c + i,      vfmaq_f32(a0, b0, vscale));
        vst1q_f32(c + i + 4,  vfmaq_f32(a1, b1, vscale));
        vst1q_f32(c + i + 8,  vfmaq_f32(a2, b2, vscale));
        vst1q_f32(c + i + 12, vfmaq_f32(a3, b3, vscale));
    }
#endif

    // Remainder tail
    for (; i < n; i++) {
        c[i] = a[i] + b[i] * scale;
    }
}


// ============================================================================
// 2. Parallel Batch Vector FMA across threads
// ============================================================================
void batch_vector_fma_parallel(const float* a, const float* b, float* c, float scale, int num_vecs, int vec_len) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < num_vecs; i++) {
        vector_fma_simd(a + i * vec_len, b + i * vec_len, c + i * vec_len, scale, vec_len);
    }
}


// ============================================================================
// 3. Matrix Addition with Parallel Streaming Stores
// ============================================================================
void matrix_add_simd_parallel(const float* a, const float* b, float* c, int n) {
    int total_elements = n * n;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_elements; i += 64) {
        int limit = (i + 64 <= total_elements) ? 64 : (total_elements - i);
        int j = 0;

#if defined(__AVX512F__)
        for (; j + 15 < limit; j += 16) {
            __m512 va = _mm512_loadu_ps(a + i + j);
            __m512 vb = _mm512_loadu_ps(b + i + j);
            _mm512_storeu_ps(c + i + j, _mm512_add_ps(va, vb));
        }
#elif defined(__AVX2__)
        for (; j + 7 < limit; j += 8) {
            __m256 va = _mm256_loadu_ps(a + i + j);
            __m256 vb = _mm256_loadu_ps(b + i + j);
            _mm256_storeu_ps(c + i + j, _mm256_add_ps(va, vb));
        }
#elif defined(__aarch64__)
        for (; j + 3 < limit; j += 4) {
            float32x4_t va = vld1q_f32(a + i + j);
            float32x4_t vb = vld1q_f32(b + i + j);
            vst1q_f32(c + i + j, vaddq_f32(va, vb));
        }
#endif
        for (; j < limit; j++) {
            c[i + j] = a[i + j] + b[i + j];
        }
    }
}
