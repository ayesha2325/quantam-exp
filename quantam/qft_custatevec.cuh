#pragma once

#include "qft.cuh"

#include <cuComplex.h>
#include <custatevecEx.h>

#include <cstdint>
#include <vector>

template <typename CheckStatus>
void apply_custatevec_qft(custatevecExStateVectorDescriptor_t state, int num_qubits,
                         CheckStatus check) {
    constexpr float h = 0.7071067811865475f;
    const cuFloatComplex hadamard[] = {{h, 0}, {h, 0}, {h, 0}, {-h, 0}};
    apply_qft_rotations(
        num_qubits,
        [&](int32_t target) {
            check(custatevecExApplyMatrix(
                state, hadamard, CUDA_C_32F, CUSTATEVEC_EX_MATRIX_DENSE,
                CUSTATEVEC_MATRIX_LAYOUT_ROW, 0, &target, 1, nullptr, nullptr, 0),
                "Hadamard");
        },
        [&](int32_t control, int32_t target, float angle) {
            const cuFloatComplex phase[] = {{1, 0}, {std::cos(angle), std::sin(angle)}};
            check(custatevecExApplyMatrix(
                state, phase, CUDA_C_32F, CUSTATEVEC_EX_MATRIX_DIAGONAL,
                CUSTATEVEC_MATRIX_LAYOUT_ROW, 0, &target, 1, &control, nullptr, 1),
                "Controlled phase");
        });

    // Gate application may move logical wires. Gather them in reverse order
    // to store the final state in standard Fourier order.
    std::vector<int32_t> reversed_wires(num_qubits);
    for (int wire = 0; wire < num_qubits; ++wire) {
        reversed_wires[wire] = num_qubits - 1 - wire;
    }
    check(custatevecExStateVectorPermuteIndexBits(
        state, reversed_wires.data(), num_qubits, CUSTATEVEC_EX_PERMUTATION_GATHER),
        "QFT bit reversal");
}
