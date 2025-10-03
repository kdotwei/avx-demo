// avx_demo.cpp
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

// 32-byte aligned allocation (std::aligned_alloc available in C++17)
static void* aligned_alloc32(size_t nbytes) {
#if defined(_MSC_VER)
    return _aligned_malloc(nbytes, 32);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 32, nbytes) != 0) return nullptr;
    return p;
#endif
}

static void aligned_free32(void* p) {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    free(p);
#endif
}

// Use AVX2 to store A + B into C (single precision)
void vec_add_avx(const float* A, const float* B, float* C, size_t n) {
#if defined(__AVX__)
    size_t i = 0;
    const size_t step = 8; // __m256 holds 8 floats
    for (; i + step <= n; i += step) {
        __m256 a = _mm256_loadu_ps(A + i);
        __m256 b = _mm256_loadu_ps(B + i);
        __m256 c = _mm256_add_ps(a, b);
        _mm256_storeu_ps(C + i, c);
    }
    // Handle remaining elements with scalar operations
    for (; i < n; ++i) C[i] = A[i] + B[i];
#else
    // Fallback when AVX is not available
    for (size_t i = 0; i < n; ++i) C[i] = A[i] + B[i];
#endif
}

// Calculate dot product of doubles using AVX/FMA
double dot_avx(const double* x, const double* y, size_t n) {
#if defined(__AVX__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    size_t i = 0;
    const size_t step = 8; // Process 8 doubles at once (two 256-bit registers)
    for (; i + step <= n; i += step) {
        __m256d x0 = _mm256_loadu_pd(x + i);
        __m256d y0 = _mm256_loadu_pd(y + i);
        __m256d x1 = _mm256_loadu_pd(x + i + 4);
        __m256d y1 = _mm256_loadu_pd(y + i + 4);
    #if defined(__FMA__)
        acc0 = _mm256_fmadd_pd(x0, y0, acc0); // acc0 += x0*y0
        acc1 = _mm256_fmadd_pd(x1, y1, acc1);
    #else
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(x0, y0));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(x1, y1));
    #endif
    }
    __m256d acc = _mm256_add_pd(acc0, acc1);
    // Horizontal sum
    __m128d lo = _mm256_castpd256_pd128(acc);
    __m128d hi = _mm256_extractf128_pd(acc, 1);
    __m128d sum128 = _mm_add_pd(lo, hi);
    double sum[2];
    _mm_storeu_pd(sum, sum128);
    double res = sum[0] + sum[1];

    // Handle remaining elements
    for (; i < n; ++i) res += x[i] * y[i];
    return res;
#else
    // Fallback when AVX is not available
    double res = 0.0;
    for (size_t i = 0; i < n; ++i) res += x[i] * y[i];
    return res;
#endif
}

int main() {
    const size_t n = 1 << 20; // 1M elements
    float* A = (float*)aligned_alloc32(n * sizeof(float));
    float* B = (float*)aligned_alloc32(n * sizeof(float));
    float* C = (float*)aligned_alloc32(n * sizeof(float));
    double* D = (double*)aligned_alloc32(n * sizeof(double));
    double* E = (double*)aligned_alloc32(n * sizeof(double));

    for (size_t i = 0; i < n; ++i) {
        A[i] = std::sin((float)i * 0.001f);
        B[i] = std::cos((float)i * 0.001f);
        C[i] = 0.0f;
        D[i] = std::sin((double)i * 0.001);
        E[i] = std::cos((double)i * 0.001);
    }

    vec_add_avx(A, B, C, n);
    double d = dot_avx(D, E, n);

    // Simple verification
    printf("C[0]=%f C[1]=%f C[n-1]=%f\n", C[0], C[1], C[n-1]);
    printf("dot(D,E)=%f\n", d);

    aligned_free32(A); aligned_free32(B); aligned_free32(C);
    aligned_free32(D); aligned_free32(E);
    return 0;
}