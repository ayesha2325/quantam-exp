#pragma once

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>

inline bool parse_qft_index(const char* text, unsigned long long& value) {
    if (*text < '0' || *text > '9') {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    value = std::strtoull(text, &end, 10);
    return errno == 0 && *end == '\0';
}

inline bool parse_qft_args(int argc, char** argv, int min_qubits, int max_qubits,
                           int& num_qubits, unsigned long long& basis_index) {
    unsigned long long qubits = 0;
    if (argc != 3 || !parse_qft_index(argv[1], qubits) ||
        qubits < static_cast<unsigned>(min_qubits) ||
        qubits > static_cast<unsigned>(max_qubits) ||
        !parse_qft_index(argv[2], basis_index) || basis_index >= (1ULL << qubits)) {
        std::fprintf(stderr, "Usage: %s <qubits: %d-%d> <basis index: 0 to 2^qubits-1>\n",
                     argv[0], min_qubits, max_qubits);
        return false;
    }
    num_qubits = static_cast<int>(qubits);
    return true;
}

// QFT gate sequence before reversing the output bits.
template <typename Hadamard, typename ControlledPhase>
void apply_qft_rotations(int num_qubits, Hadamard hadamard, ControlledPhase controlled_phase) {
    constexpr float pi = 3.14159265358979323846f;
    for (int qubit = num_qubits - 1; qubit >= 0; --qubit) {
        hadamard(qubit);
        for (int lower = qubit - 1; lower >= 0; --lower) {
            controlled_phase(lower, qubit, std::ldexp(pi, lower - qubit));
        }
    }
}
