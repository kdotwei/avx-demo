# AVX Vector Operations Demo & Benchmark

This project demonstrates and benchmarks AVX (Advanced Vector Extensions) SIMD operations in C++, comparing scalar vs vectorized implementations of common numerical operations.

## Overview

The project includes two main components:

1. **AVX Demo** (`avx_demo.cpp`): Demonstrates basic AVX vector operations:
   - Vector addition (single precision)
   - Dot product (double precision)

2. **Performance Benchmark** (`bench_avx_vs_scalar.cpp`): Compares performance between:
   - Scalar (non-vectorized) operations
   - AVX2+FMA vectorized operations

## Building

The project uses a simple makefile system. Requirements:
- GCC/G++ with AVX2 and FMA support
- Make build system
- x86_64 CPU with AVX2 support

```bash
# Build all targets
make

# Build individual targets
make avx_demo
make bench_avx
make bench_scalar
```

## Running

```bash
# Run AVX demo
make run_avx_demo

# Run benchmarks
make run_bench_avx     # AVX-enabled benchmark
make run_bench_scalar  # Scalar-only benchmark

# Run all tests
make run_all
```

## Implementation Details

### Vector Operations

- **AXPY** (alpha * X plus Y):
  - Scalar version: Regular loop with compiler vectorization disabled
  - AVX version: Uses `__m256` intrinsics with FMA when available

- **DOT Product**:
  - Scalar version: Simple accumulator loop
  - AVX version: Uses `__m256d` intrinsics with dual accumulators

### Benchmark Features

- Memory alignment handling for optimal AVX performance
- CPU feature detection to ensure AVX availability
- Multiple iterations with minimum time reporting
- GFLOPS calculation for performance metrics
- Warmup runs to avoid cold-start bias

### Key Files

- `avx_demo.cpp`: Basic AVX operations demonstration
- `bench_avx_vs_scalar.cpp`: Performance benchmark implementation
- `makefile`: Build configuration and targets

## Performance Notes

The benchmark compares:
- Single-precision AXPY operation
- Double-precision dot product
- Reports timing and GFLOPS for both scalar and AVX implementations
- Shows speedup ratios when AVX is available

## Compilation Flags

- `-O3`: High optimization
- `-march=native`: Use all available CPU features
- `-mavx2 -mfma`: Enable AVX2 and FMA instructions
- `-fno-tree-vectorize`: Disable auto-vectorization (for scalar benchmark)

## System Requirements

- Linux/Unix-based system (tested on Ubuntu)
- x86_64 CPU with AVX2 support
- GCC version supporting AVX2 and FMA
- GNU Make

## License

MIT License

## Contributing

Feel free to submit issues and enhancement requests.

## AI Generation Notice

This project leverages multiple AI tools:
- Core AVX implementation: Generated with ChatGPT
- Documentation and README: Created with GitHub Copilot and Sonnet 3.5

### AI Contribution Details:
- Code structure and implementation
- Documentation and README content
- Build system configuration
- Performance benchmarking methodology
