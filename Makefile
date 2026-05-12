# Build requires: ml course/cme213/nvhpc/24.1

CXX        = nvc++
CXXFLAGS   = -O2 -tp=px -gpu=cuda12.3,cc75,sm_75 -cuda \
             --diag_suppress unrecognized_attribute \
             --diag_suppress if_constexpr_is_cpp17 \
             --diag_suppress inline_variables_nonstandard \
             -std=c++17
LDFLAGS    = -gpu=cuda12.3,cc75,sm_75 -cuda -lblas \
             -L$(NVHPC_ROOT)/math_libs/12.3/targets/x86_64-linux/lib \
             -lcublas

INCFLAGS   = -I. -I./cuda_helper -I./armadillo-12.8.2/include

.DEFAULT_GOAL := default

# gtest
GTEST_DIR  = ./googletest-main/googletest
GTEST_INC  = $(GTEST_DIR)/include
GTEST_FLAGS = -isystem $(GTEST_INC) -O2

GTEST_SRCS = $(GTEST_DIR)/src/gtest-all.cc \
             $(GTEST_DIR)/include/gtest/gtest.h
gtest-all.o: $(GTEST_SRCS)
	$(CXX) $(GTEST_FLAGS) -I$(GTEST_DIR) -c $(GTEST_DIR)/src/gtest-all.cc
gtest_main.o: $(GTEST_SRCS)
	$(CXX) $(GTEST_FLAGS) -I$(GTEST_DIR) -c $(GTEST_DIR)/src/gtest_main.cc
gtest_main.a: gtest-all.o gtest_main.o
	$(AR) $(ARFLAGS) $@ $^

# Core sources
CORE_SRCS  = src/gating.cu src/dispatch.cu src/gemm.cu src/combine.cu src/moe_forward.cu
CORE_OBJS  = $(CORE_SRCS:.cu=.o)

REF_SRCS   = src/cpu_reference.cpp
REF_OBJS   = $(REF_SRCS:.cpp=.o)

%.o: %.cu
	$(CXX) $(CXXFLAGS) $(INCFLAGS) -c $< -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCFLAGS) -c $< -o $@

# Tests need the gtest include path.
tests/%.o: tests/%.cpp
	$(CXX) $(CXXFLAGS) $(INCFLAGS) -isystem $(GTEST_INC) -c $< -o $@

# Binaries
TARGETS = test_all bench_dispatch bench_gemm bench_e2e
default: $(TARGETS)

test_all: tests/test_all.o $(CORE_OBJS) $(REF_OBJS) gtest_main.a
	$(CXX) $^ -o $@ $(LDFLAGS)

bench_dispatch: bench/bench_dispatch.o $(CORE_OBJS) $(REF_OBJS)
	$(CXX) $^ -o $@ $(LDFLAGS)

bench_gemm: bench/bench_gemm.o $(CORE_OBJS) $(REF_OBJS)
	$(CXX) $^ -o $@ $(LDFLAGS)

bench_e2e: bench/bench_e2e.o $(CORE_OBJS) $(REF_OBJS)
	$(CXX) $^ -o $@ $(LDFLAGS)

clean:
	rm -f $(CORE_OBJS) $(REF_OBJS) tests/*.o bench/*.o *.o *.a $(TARGETS)
	rm -f results/*.csv results/figs/*.pdf

.PHONY: default clean
