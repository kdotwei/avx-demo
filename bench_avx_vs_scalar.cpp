// bench_avx_vs_scalar.cpp
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(_MSC_VER)
  #include <intrin.h>
#endif

// --------- Alignment Allocation Utilities ----------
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

// --------- Utility: Time Measurement ----------
using clk = std::chrono::high_resolution_clock;
static double sec_since(const clk::time_point& t0, const clk::time_point& t1){
    return std::chrono::duration<double>(t1 - t0).count();
}

// --------- Prevent Compiler from Eliminating Results (DCE) ----------
static volatile double g_sink = 0.0;

// =======================================================
// Pure SCALAR Version (Explicitly Disable Auto-vectorization)
// =======================================================

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
static void axpy_scalar(float a, const float* x, float* y, size_t n) {
#if defined(__clang__)
    #pragma clang loop vectorize(disable)
#endif
    for (size_t i = 0; i < n; ++i) {
        y[i] = a * x[i] + y[i];
    }
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
static double dot_scalar(const double* x, const double* y, size_t n) {
#if defined(__clang__)
    #pragma clang loop vectorize(disable)
#endif
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += x[i] * y[i];
    }
    return acc;
}

// =======================================================
// AVX2 + FMA Version (intrinsics)
// =======================================================

static void axpy_avx2_fma(float a, const float* x, float* y, size_t n) {
#if defined(__AVX2__)
    const size_t step = 8; // 8 floats per __m256
    size_t i = 0;
    __m256 aa = _mm256_set1_ps(a);
    for (; i + step <= n; i += step) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 yv = _mm256_loadu_ps(y + i);
    #if defined(__FMA__)
        __m256 zv = _mm256_fmadd_ps(aa, xv, yv); // y = a*x + y
    #else
        __m256 zv = _mm256_add_ps(_mm256_mul_ps(aa, xv), yv);
    #endif
        _mm256_storeu_ps(y + i, zv);
    }
    for (; i < n; ++i) y[i] = a * x[i] + y[i];
#else
    // Fallback to scalar when AVX2 not available
    axpy_scalar(a, x, y, n);
#endif
}

static double dot_avx2_fma(const double* x, const double* y, size_t n) {
#if defined(__AVX__)
    const size_t step = 4; // 4 doubles per __m256d
    size_t i = 0;
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();

    // Process in groups of 8 doubles (two 256-bit accumulators)
    for (; i + 8 <= n; i += 8) {
        __m256d x0 = _mm256_loadu_pd(x + i);
        __m256d y0 = _mm256_loadu_pd(y + i);
        __m256d x1 = _mm256_loadu_pd(x + i + 4);
        __m256d y1 = _mm256_loadu_pd(y + i + 4);
    #if defined(__FMA__)
        acc0 = _mm256_fmadd_pd(x0, y0, acc0);
        acc1 = _mm256_fmadd_pd(x1, y1, acc1);
    #else
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(x0, y0));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(x1, y1));
    #endif
    }
    // Merge two accumulators
    __m256d acc = _mm256_add_pd(acc0, acc1);

    // Handle remaining 0-7 elements
    for (; i + step <= n; i += step) {
        __m256d x0 = _mm256_loadu_pd(x + i);
        __m256d y0 = _mm256_loadu_pd(y + i);
    #if defined(__FMA__)
        acc = _mm256_fmadd_pd(x0, y0, acc);
    #else
        acc = _mm256_add_pd(acc, _mm256_mul_pd(x0, y0));
    #endif
    }

    // Horizontal sum: 256 → 128 → scalar
    __m128d lo = _mm256_castpd256_pd128(acc);
    __m128d hi = _mm256_extractf128_pd(acc, 1);
    __m128d sum128 = _mm_add_pd(lo, hi);
    double tmp[2];
    _mm_storeu_pd(tmp, sum128);
    double res = tmp[0] + tmp[1];

    for (; i < n; ++i) res += x[i] * y[i];
    return res;
#else
    return dot_scalar(x, y, n);
#endif
}

// =======================================================
// Simple CPUID Detection (avoid using AVX instructions on unsupported machines)
// =======================================================
static bool cpu_supports_avx() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4];
    __cpuid(info, 1);
    bool osxsave = (info[2] & (1 << 27)) != 0;
    bool avx     = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 0x6) == 0x6; // XMM & YMM state enabled by OS
#elif defined(__x86_64__) || defined(__i386__)
    unsigned int a, b, c, d;
    a = 1;
    __asm__ volatile ("cpuid"
                      : "+a"(a), "=b"(b), "=c"(c), "=d"(d));
    bool osxsave = (c & (1u << 27)) != 0;
    bool avx     = (c & (1u << 28)) != 0;
    if (!osxsave || !avx) return false;
    unsigned int eax, edx;
    __asm__ volatile (".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    unsigned long long xcr0 = ((unsigned long long)edx << 32) | eax;
    return (xcr0 & 0x6) == 0x6;
#else
    return false;
#endif
}

// =======================================================
// Benchmark Main Program
// =======================================================
int main(int argc, char** argv) {
    size_t Nf = 8ull * 1024 * 1024; // 8M floats  (~32 MB)
    size_t Nd = 4ull * 1024 * 1024; // 4M doubles (~32 MB)
    int iters = 10;                 // Number of iterations

    if (argc >= 2) Nf = std::stoull(argv[1]);
    if (argc >= 3) Nd = std::stoull(argv[2]);
    if (argc >= 4) iters = std::stoi(argv[3]);

    printf("Nf(float)=%zu, Nd(double)=%zu, iters=%d\n", Nf, Nd, iters);

    // Allocation
    float* x = (float*)aligned_alloc32(Nf * sizeof(float));
    float* y = (float*)aligned_alloc32(Nf * sizeof(float));
    double* xd = (double*)aligned_alloc32(Nd * sizeof(double));
    double* yd = (double*)aligned_alloc32(Nd * sizeof(double));
    if (!x || !y || !xd || !yd) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }

    // Initialize random data
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_real_distribution<double> ud(-1.0, 1.0);
    for (size_t i = 0; i < Nf; ++i) { x[i] = uf(rng); y[i] = uf(rng); }
    for (size_t i = 0; i < Nd; ++i) { xd[i] = ud(rng); yd[i] = ud(rng); }

    const float alpha = 1.2345f;

    // Warmup (avoid cold start bias)
    axpy_scalar(alpha, x, y, Nf);
    double d0 = dot_scalar(xd, yd, Nd);
    g_sink += d0;

    // ---- Scalar Test ----
    double t_axpy_s = 1e9, t_dot_s = 1e9;
    for (int it = 0; it < iters; ++it) {
        // AXPY
        // Reset values to avoid accumulated errors affecting the same y
        for (size_t i = 0; i < Nf; ++i) y[i] = uf(rng);
        auto t0 = clk::now();
        axpy_scalar(alpha, x, y, Nf);
        auto t1 = clk::now();
        t_axpy_s = std::min(t_axpy_s, sec_since(t0, t1));
        g_sink += y[0];

        // DOT
        auto t2 = clk::now();
        double res = dot_scalar(xd, yd, Nd);
        auto t3 = clk::now();
        t_dot_s = std::min(t_dot_s, sec_since(t2, t3));
        g_sink += res;
    }

    // ---- AVX Test (if supported) ----
    bool can_avx = cpu_supports_avx();
#if !defined(__AVX__)
    // Consider AVX unsupported if compiler flags don't enable it
    can_avx = false;
#endif

    double t_axpy_v = -1.0, t_dot_v = -1.0;
    if (can_avx) {
        t_axpy_v = 1e9; t_dot_v = 1e9;
        for (int it = 0; it < iters; ++it) {
            for (size_t i = 0; i < Nf; ++i) y[i] = uf(rng);
            auto t0 = clk::now();
            axpy_avx2_fma(alpha, x, y, Nf);
            auto t1 = clk::now();
            t_axpy_v = std::min(t_axpy_v, sec_since(t0, t1));
            g_sink += y[1];

            auto t2 = clk::now();
            double res = dot_avx2_fma(xd, yd, Nd);
            auto t3 = clk::now();
            t_dot_v = std::min(t_dot_v, sec_since(t2, t3));
            g_sink += res;
        }
    }

    // ---- Report ----
    // AXPY FLOPs: 2 flops per element (1 mul + 1 add)
    double axpy_flops = 2.0 * (double)Nf;
    // DOT FLOPs: 2 flops per element (1 mul + 1 add)
    double dot_flops  = 2.0 * (double)Nd;

    printf("\n===== Results (minimum seconds, reduced jitter) =====\n");
    printf("Scalar  AXPY: %.6f s,  %.2f GFLOPS\n", t_axpy_s, (axpy_flops / t_axpy_s) / 1e9);
    printf("Scalar   DOT: %.6f s,  %.2f GFLOPS\n", t_dot_s,  (dot_flops  / t_dot_s)  / 1e9);
    if (can_avx) {
        printf("AVX2/FMA AXPY: %.6f s,  %.2f GFLOPS\n", t_axpy_v, (axpy_flops / t_axpy_v) / 1e9);
        printf("AVX2/FMA  DOT: %.6f s,  %.2f GFLOPS\n", t_dot_v,  (dot_flops  / t_dot_v)  / 1e9);
        printf("\nSpeedup (AVX / Scalar)\n");
        printf("AXPY speedup: %.2fx\n", t_axpy_s / t_axpy_v);
        printf("DOT  speedup: %.2fx\n", t_dot_s  / t_dot_v);
    } else {
        printf("\nAVX not supported on this machine or this build. Showing Scalar results only (check CPU/OS/compiler flags).\n");
    }

    aligned_free32(x); aligned_free32(y);
    aligned_free32(xd); aligned_free32(yd);
    // Prevent optimization removal
    if (g_sink == 123456.789) puts("sink");
    return 0;
}