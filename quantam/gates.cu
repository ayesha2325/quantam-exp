
#include <cuda_runtime.h>
#include "gates.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                              \
            fprintf(stderr, "CUDA error: %s\n",                 \
                    cudaGetErrorString(err));                  \
            exit(EXIT_FAILURE);                               \
        }                                                     \
    } while (0)

// Convention:
// Qubit 0 is the least significant bit.
// For 2 qubits:
// index 0 = |00>, index 1 = |01>
// index 2 = |10>, index 3 = |11>.

// --------------------------------------------------
// 1. HADAMARD GATE
// --------------------------------------------------

__global__ void hadamard_kernel(
    cuFloatComplex* state,
    unsigned long long size,
    int target
) {
    unsigned long long tid =
        blockIdx.x * (unsigned long long)blockDim.x
        + threadIdx.x;

    if (tid >= size / 2) return;

    unsigned long long stride = 1ULL << target;

    // Find the two amplitudes affected by this thread.
    unsigned long long i0 =
        (tid / stride) * (2 * stride)
        + (tid % stride);

    unsigned long long i1 = i0 + stride;

    cuFloatComplex a = state[i0];
    cuFloatComplex b = state[i1];

    const float inv_sqrt2 = 0.7071067811865475f;

    state[i0] = make_cuFloatComplex(
        (cuCrealf(a) + cuCrealf(b)) * inv_sqrt2,
        (cuCimagf(a) + cuCimagf(b)) * inv_sqrt2
    );

    state[i1] = make_cuFloatComplex(
        (cuCrealf(a) - cuCrealf(b)) * inv_sqrt2,
        (cuCimagf(a) - cuCimagf(b)) * inv_sqrt2
    );
}

// --------------------------------------------------
// 2. CONTROLLED PHASE GATE
// --------------------------------------------------

__global__ void controlled_phase_kernel(
    cuFloatComplex* state,
    unsigned long long size,
    int control,
    int target,
    float angle
) {
    unsigned long long i =
        blockIdx.x * (unsigned long long)blockDim.x
        + threadIdx.x;

    if (i >= size) return;

    // Check whether both selected qubit bits are 1.
    bool control_is_one = (i >> control) & 1ULL;
    bool target_is_one  = (i >> target) & 1ULL;

    if (control_is_one && target_is_one) {
        cuFloatComplex phase = make_cuFloatComplex(
            cosf(angle),
            sinf(angle)
        );

        state[i] = cuCmulf(state[i], phase);
    }
}

// --------------------------------------------------
// 3. SWAP GATE
// --------------------------------------------------

__global__ void swap_kernel(
    cuFloatComplex* state,
    unsigned long long size,
    int qubit_a,
    int qubit_b
) {
    unsigned long long i =
        blockIdx.x * (unsigned long long)blockDim.x
        + threadIdx.x;

    if (i >= size) return;

    bool bit_a = (i >> qubit_a) & 1ULL;
    bool bit_b = (i >> qubit_b) & 1ULL;

    // Each pair must be swapped exactly once.
    if (!bit_a && bit_b) {
        unsigned long long j =
            i ^ (1ULL << qubit_a)
              ^ (1ULL << qubit_b);

        cuFloatComplex temp = state[i];
        state[i] = state[j];
        state[j] = temp;
    }
}

// --------------------------------------------------
// HOST FUNCTIONS
// --------------------------------------------------

void hadamard(
    cuFloatComplex* state,
    int num_qubits,
    int target
) {
    if (num_qubits < 1 || num_qubits > max_state_qubits ||
        target < 0 || target >= num_qubits) {
        fprintf(stderr, "Invalid Hadamard arguments\n");
        exit(EXIT_FAILURE);
    }

    unsigned long long size = 1ULL << num_qubits;

    const int threads = gate_block_threads;
    int blocks = (int)((size / 2 + threads - 1) / threads);

    hadamard_kernel<<<blocks, threads>>>(
        state, size, target
    );

    CUDA_CHECK(cudaGetLastError());
}

void controlled_phase(
    cuFloatComplex* state,
    int num_qubits,
    int control,
    int target,
    float angle
) {
    if (num_qubits < 2 || num_qubits > max_state_qubits ||
        control < 0 || control >= num_qubits ||
        target < 0 || target >= num_qubits ||
        control == target) {
        fprintf(stderr, "Invalid controlled-phase arguments\n");
        exit(EXIT_FAILURE);
    }

    unsigned long long size = 1ULL << num_qubits;

    const int threads = gate_block_threads;
    int blocks = (int)((size + threads - 1) / threads);

    controlled_phase_kernel<<<blocks, threads>>>(
        state, size, control, target, angle
    );

    CUDA_CHECK(cudaGetLastError());
}

void swap_gate(
    cuFloatComplex* state,
    int num_qubits,
    int qubit_a,
    int qubit_b
) {
    if (num_qubits < 2 || num_qubits > max_state_qubits ||
        qubit_a < 0 || qubit_a >= num_qubits ||
        qubit_b < 0 || qubit_b >= num_qubits ||
        qubit_a == qubit_b) {
        fprintf(stderr, "Invalid SWAP arguments\n");
        exit(EXIT_FAILURE);
    }

    unsigned long long size = 1ULL << num_qubits;

    const int threads = gate_block_threads;
    int blocks = (int)((size + threads - 1) / threads);

    swap_kernel<<<blocks, threads>>>(
        state, size, qubit_a, qubit_b
    );

    CUDA_CHECK(cudaGetLastError());
}

// --------------------------------------------------
// PRINT QUANTUM STATE
// --------------------------------------------------

void print_state(
    cuFloatComplex* d_state,
    int num_qubits
) {
    if (num_qubits < 1 || num_qubits > max_state_qubits) {
        fprintf(stderr, "Invalid state size\n");
        exit(EXIT_FAILURE);
    }
    unsigned long long size = 1ULL << num_qubits;

    std::vector<cuFloatComplex> h_state(size);

    CUDA_CHECK(cudaMemcpy(
        h_state.data(),
        d_state,
        size * sizeof(cuFloatComplex),
        cudaMemcpyDeviceToHost
    ));

    print_amplitudes(h_state.data(), num_qubits);
}

// --------------------------------------------------
// TEST PROGRAM
// --------------------------------------------------

#ifndef QUANTAM_NO_GATE_DEMO
int main() {
    const int num_qubits = 2;
    const unsigned long long size = 1ULL << num_qubits;

    cuFloatComplex* d_state;

    CUDA_CHECK(cudaMalloc(
        (void**)&d_state,
        size * sizeof(cuFloatComplex)
    ));

    std::vector<cuFloatComplex> h_state(
        size, make_cuFloatComplex(0.0f, 0.0f)
    );

    // Test 1: Hadamard on q0, input |00>.
    h_state[0] = make_cuFloatComplex(1.0f, 0.0f);

    CUDA_CHECK(cudaMemcpy(
        d_state, h_state.data(),
        size * sizeof(cuFloatComplex),
        cudaMemcpyHostToDevice
    ));

    printf("\n--- Hadamard on q0 ---\n");
    hadamard(d_state, num_qubits, 0);
    print_state(d_state, num_qubits);

    // Test 2: Controlled phase on |11>.
    // Use angle pi/2, so amplitude 1 becomes i.
    for (auto& a : h_state)
        a = make_cuFloatComplex(0.0f, 0.0f);

    h_state[3] = make_cuFloatComplex(1.0f, 0.0f);

    CUDA_CHECK(cudaMemcpy(
        d_state, h_state.data(),
        size * sizeof(cuFloatComplex),
        cudaMemcpyHostToDevice
    ));

    printf("\n--- Controlled phase pi/2 ---\n");
    controlled_phase(
        d_state, num_qubits, 0, 1,
        3.14159265358979323846f / 2.0f
    );
    print_state(d_state, num_qubits);

    // Test 3: SWAP on |01>.
    for (auto& a : h_state)
        a = make_cuFloatComplex(0.0f, 0.0f);

    h_state[1] = make_cuFloatComplex(1.0f, 0.0f);

    CUDA_CHECK(cudaMemcpy(
        d_state, h_state.data(),
        size * sizeof(cuFloatComplex),
        cudaMemcpyHostToDevice
    ));

    printf("\n--- SWAP q0 and q1 ---\n");
    swap_gate(d_state, num_qubits, 0, 1);
    print_state(d_state, num_qubits);

    CUDA_CHECK(cudaFree(d_state));
    return 0;
}
#endif

