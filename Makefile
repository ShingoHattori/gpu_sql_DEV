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
                txn/txn_stm.cu
BINS         := $(patsubst %.cu,$(BIN_DIR)/%,$(SRCS))

all: $(BINS)

$(BIN_DIR)/%: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

clean:
	rm -rf $(BIN_DIR)

.PHONY: all clean
