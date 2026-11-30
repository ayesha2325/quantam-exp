NVCC ?= $(or $(wildcard /usr/local/cuda/bin/nvcc),nvcc)
CUDA_ARCH ?= native
NVCCFLAGS ?= -O2
CUDA_ROOT ?= /usr/local/cuda
MPI_CXX ?= $(or $(wildcard build/openmpi/bin/mpicxx),mpicxx)
QUBITS ?= 2
BASIS ?= 1
CUQUANTUM_ROOT ?= $(or $(wildcard build/cuquantum/cuquantum),/usr/local/cuda)
CUSTATEVEC_LIB ?= $(firstword $(wildcard $(CUQUANTUM_ROOT)/lib/libcustatevec.so \
    $(CUQUANTUM_ROOT)/lib/libcustatevec.so.1 $(CUQUANTUM_ROOT)/lib64/libcustatevec.so \
    $(CUQUANTUM_ROOT)/lib64/libcustatevec.so.1))
CUSTATEVEC_HEADERS = quantam/qft_custatevec.cuh quantam/qft.cuh quantam/gates.cuh \
    $(wildcard $(CUQUANTUM_ROOT)/include/custatevecEx.h)

.PHONY: all gates qft qft-multi qft-mpi run-gates run-qft run-qft-multi clean

all: gates qft

gates: build/quantam-gates

qft: build/quantam-qft

qft-multi: build/quantam-qft-multi

qft-mpi: build/quantam-qft-mpi

build/quantam-gates: quantam/gates.cu quantam/gates.cuh | build
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) quantam/gates.cu -o $@

build/quantam-qft: quantam/gates.cu quantam/qft.cu quantam/gates.cuh quantam/qft.cuh | build
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -DQUANTAM_NO_GATE_DEMO \
	  quantam/gates.cu quantam/qft.cu -o $@

build/quantam-qft-multi: quantam/qft_multi.cu $(CUSTATEVEC_HEADERS) $(CUSTATEVEC_LIB) | build
	@test -n "$(CUSTATEVEC_LIB)" && test -f "$(CUQUANTUM_ROOT)/include/custatevecEx.h" || { \
	  printf '%s\n' 'cuStateVec Ex SDK required. Set CUQUANTUM_ROOT to its installation.' >&2; exit 1; }
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -I"$(CUQUANTUM_ROOT)/include" $< \
	  -Xlinker "$(abspath $(CUSTATEVEC_LIB))" \
	  -Xlinker -rpath -Xlinker "$(abspath $(dir $(CUSTATEVEC_LIB)))" -o $@

build/quantam-qft-mpi: quantam/qft_mpi.cpp $(CUSTATEVEC_HEADERS) $(CUSTATEVEC_LIB) | build
	@test -n "$(CUSTATEVEC_LIB)" && test -f "$(CUQUANTUM_ROOT)/include/custatevecEx.h" || { \
	  printf '%s\n' 'cuStateVec Ex SDK required. Set CUQUANTUM_ROOT to its installation.' >&2; exit 1; }
	$(MPI_CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O2 -DOMPI_SKIP_MPICXX \
	  -I"$(CUDA_ROOT)/include" -I"$(CUQUANTUM_ROOT)/include" $< \
	  "$(abspath $(CUSTATEVEC_LIB))" -L"$(CUDA_ROOT)/lib64" -lcudart \
	  -Wl,-rpath,"$(abspath $(dir $(CUSTATEVEC_LIB)))" -Wl,-rpath,"$(CUDA_ROOT)/lib64" $(LDFLAGS) -o $@

build:
	mkdir -p $@

run-gates: gates
	./build/quantam-gates

run-qft: qft
	./build/quantam-qft $(QUBITS) $(BASIS)

run-qft-multi: qft-multi
	./build/quantam-qft-multi $(QUBITS) $(BASIS)

clean:
	rm -f build/quantam-gates build/quantam-qft build/quantam-qft-multi build/quantam-qft-mpi
