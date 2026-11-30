#pragma once

#include <cuComplex.h>
#include <cstddef>
#include <cstdio>
#include <limits>

// The largest gate launches one thread per amplitude. CUDA permits
// at most 2^31 - 1 blocks in grid.x, with 256 threads per block here.
constexpr int gate_block_threads = 256;
constexpr int max_grid_qubits = 38;
static_assert(sizeof(cuFloatComplex) == 8, "Expected 8-byte complex amplitudes");
constexpr int max_size_qubits = std::numeric_limits<std::size_t>::digits - 4;
constexpr int max_state_qubits = max_size_qubits < max_grid_qubits
    ? max_size_qubits : max_grid_qubits;

// The state points to 2^num_qubits amplitudes in device memory.
// Qubit 0 is the least significant bit of each amplitude index.
void hadamard(cuFloatComplex* state, int num_qubits, int target);
void controlled_phase(cuFloatComplex* state, int num_qubits, int control, int target, float angle);
void swap_gate(cuFloatComplex* state, int num_qubits, int qubit_a, int qubit_b);
void print_state(cuFloatComplex* state, int num_qubits);

inline void print_amplitudes(const cuFloatComplex* state, int num_qubits) {
    for (unsigned long long i = 0; i < (1ULL << num_qubits); ++i) {
        std::printf("|");
        for (int qubit = num_qubits - 1; qubit >= 0; --qubit) {
            std::printf("%llu", (i >> qubit) & 1ULL);
        }
        std::printf("> : %.4f %+.4fi\n", cuCrealf(state[i]), cuCimagf(state[i]));
    }
}
