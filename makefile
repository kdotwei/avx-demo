CXX = g++
CXXFLAGS_COMMON = -O3

all: avx_demo bench_avx bench_scalar

avx_demo: avx_demo.cpp
	$(CXX) $(CXXFLAGS_COMMON) -march=native $< -o $@

bench_avx: bench_avx_vs_scalar.cpp
	$(CXX) $(CXXFLAGS_COMMON) -march=x86-64-v3 -mavx2 -mfma $< -o $@

bench_scalar: bench_avx_vs_scalar.cpp
	$(CXX) $(CXXFLAGS_COMMON) -fno-tree-vectorize $< -o $@

run_avx_demo:
	./avx_demo

run_bench_avx:
	./bench_avx

run_bench_scalar:
	./bench_scalar

run_all: run_avx_demo run_bench_avx run_bench_scalar

clean:
	rm -f avx_demo bench_avx bench_scalar

.PHONY: all clean run_avx_demo run_bench_avx run_bench_scalar run_all