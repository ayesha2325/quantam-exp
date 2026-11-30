#include "gates.cuh"
#include "qft.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

void apply_qft(cuFloatComplex* state, int num_qubits) {
    apply_qft_rotations(
        num_qubits,
        [&](int target) { hadamard(state, num_qubits, target); },
        [&](int control, int target, float angle) {
            controlled_phase(state, num_qubits, control, target, angle);
        });

    // Reverse the qubit order to put amplitudes in standard Fourier order.
    for (int low = 0; low < num_qubits / 2; ++low) {
        swap_gate(state, num_qubits, low, num_qubits - 1 - low);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int num_qubits = 0;
    unsigned long long basis_index = 0;
    if (!parse_qft_args(argc, argv, 1, max_state_qubits, num_qubits, basis_index)) {
        return EXIT_FAILURE;
    }

    const unsigned long long amplitude_count = 1ULL << num_qubits;
    const std::size_t bytes = amplitude_count * sizeof(cuFloatComplex);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (bytes > free_bytes) {
        std::fprintf(stderr, "%d qubits require %zu bytes, but the selected GPU has "
                     "%zu bytes free (%zu bytes total).\n",
                     num_qubits, bytes, free_bytes, total_bytes);
        return EXIT_FAILURE;
    }
    cuFloatComplex* state = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&state), bytes));
    check_cuda(cudaMemset(state, 0, bytes));

    // A computational basis state has one amplitude equal to 1.
    const cuFloatComplex one = make_cuFloatComplex(1.0f, 0.0f);
    check_cuda(cudaMemcpy(state + basis_index, &one, sizeof(one), cudaMemcpyHostToDevice));

    apply_qft(state, num_qubits);
    check_cuda(cudaDeviceSynchronize());

    std::printf("QFT complete: %d qubits, input basis index %llu, %llu amplitudes\n",
                num_qubits, basis_index, amplitude_count);
    if (num_qubits <= 6) {
        print_state(state, num_qubits);
    }

    check_cuda(cudaFree(state));
    return EXIT_SUCCESS;
}
