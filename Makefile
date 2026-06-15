# gpu_sql_DEV top-level Makefile
#
# Targets H100 sm_90a by default; override with CUDA_ARCH=80 etc.
# nvcc is sourced from the user's CUDA module (PATH must include it).

CUDA_ARCH    ?= 90a
NVCC         ?= nvcc
NVCCFLAGS    ?= -O3 -std=c++17 -arch=sm_$(CUDA_ARCH) \
                --extended-lambda \
                -Xcompiler -Wall -Xcompiler -Wextra \
                --expt-relaxed-constexpr \
                -lineinfo

BIN_DIR      := build

SRCS         := microbench/atomic_throughput.cu \
                join/hash_join.cu \
                txn/txn_stm.cu \
                txn/txn_stm_v2.cu \
                ssb/ssb_q11.cu \
                ssb/ssb_q21.cu \
                ssb/ssb_q_multi.cu
BINS         := $(patsubst %.cu,$(BIN_DIR)/%,$(SRCS))

CXX          ?= g++
CXXFLAGS     ?= -O3 -std=c++17 -march=native -Wall -Wextra -fopenmp

CPU_SRCS     := cpu/hash_join_cpu.cpp \
                cpu/ssb_q21_cpu.cpp \
                ssb/ssb_gen.cpp
CPU_BINS     := $(patsubst %.cpp,$(BIN_DIR)/%,$(CPU_SRCS))

all: $(BINS) $(CPU_BINS)

$(BIN_DIR)/%: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $< \
	    $(if $(findstring ssb/,$<),-Xcompiler -fopenmp -ldl,)

$(BIN_DIR)/%: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -rf $(BIN_DIR)

.PHONY: all clean
