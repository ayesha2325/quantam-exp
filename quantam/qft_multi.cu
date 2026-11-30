#include "gates.cuh"
#include "qft_custatevec.cuh"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>

namespace {

constexpr int device_count = 2;
constexpr int max_multi_qubits = 38;  // cuStateVec Ex single-process multi-device limit.

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

void check_custatevec(custatevecStatus_t status, const char* operation) {
    if (status != CUSTATEVEC_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: %s\n", operation, custatevecGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

bool check_devices(std::size_t shard_bytes) {
    int visible_devices = 0;
    check_cuda(cudaGetDeviceCount(&visible_devices));
    if (visible_devices < device_count) {
        std::fprintf(stderr, "Two CUDA GPUs must be visible.\n");
        return false;
    }

    for (int device = 0; device < device_count; ++device) {
        int peer_access = 0;
        check_cuda(cudaDeviceCanAccessPeer(&peer_access, device, 1 - device));
        if (!peer_access) {
            std::fprintf(stderr, "CUDA peer access is unavailable from GPU %d to GPU %d.\n",
                         device, 1 - device);
            return false;
        }
        check_cuda(cudaSetDevice(device));
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (shard_bytes > free_bytes) {
            std::fprintf(stderr, "Each shard requires %zu bytes, but GPU %d has %zu bytes free.\n",
                         shard_bytes, device, free_bytes);
            return false;
        }
    }
    check_cuda(cudaSetDevice(0));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int num_qubits = 0;
    unsigned long long basis_index = 0;
    if (!parse_qft_args(argc, argv, 2, max_multi_qubits, num_qubits, basis_index)) {
        return EXIT_FAILURE;
    }
    const auto amplitude_count = 1ULL << num_qubits;
    const auto shard_bytes = amplitude_count / device_count * sizeof(cuFloatComplex);
    if (!check_devices(shard_bytes)) {
        return EXIT_FAILURE;
    }

    const int32_t devices[] = {0, 1};
    custatevecExDictionaryDescriptor_t config = nullptr;
    check_custatevec(custatevecExConfigureStateVectorMultiDevice(
        &config, CUDA_C_32F, num_qubits, num_qubits - 1, devices, device_count,
        CUSTATEVEC_DEVICE_NETWORK_TYPE_FULLMESH, 0), "Configure distributed state vector");
    custatevecExStateVectorDescriptor_t state = nullptr;
    check_custatevec(custatevecExStateVectorCreateSingleProcess(
        &state, config, nullptr, 0, nullptr), "Allocate distributed state vector");
    check_custatevec(custatevecExDictionaryDestroy(config), "Destroy configuration");

    // Creation initializes |0...0>. Replace the zero-index entry when starting elsewhere.
    if (basis_index != 0) {
        const cuFloatComplex zero = {0, 0};
        const cuFloatComplex one = {1, 0};
        check_custatevec(custatevecExStateVectorSetState(
            state, &zero, CUDA_C_32F, 0, 1, 1), "Clear amplitude zero");
        check_custatevec(custatevecExStateVectorSetState(
            state, &one, CUDA_C_32F, basis_index, basis_index + 1, 1), "Set input amplitude");
        check_custatevec(custatevecExStateVectorSynchronize(state), "Initialize basis state");
    }

    apply_custatevec_qft(state, num_qubits, check_custatevec);
    check_custatevec(custatevecExStateVectorSynchronize(state), "Complete QFT");

    std::printf("QFT complete on %d GPUs: %d qubits, input basis index %llu, %llu amplitudes\n",
                device_count, num_qubits, basis_index, amplitude_count);
    if (num_qubits <= 6) {
        std::array<cuFloatComplex, 1 << 6> amplitudes;
        check_custatevec(custatevecExStateVectorGetState(
            state, amplitudes.data(), CUDA_C_32F, 0, amplitude_count, device_count),
            "Read amplitudes");
        check_custatevec(custatevecExStateVectorSynchronize(state), "Complete readback");
        print_amplitudes(amplitudes.data(), num_qubits);
    }
    check_custatevec(custatevecExStateVectorDestroy(state), "Destroy state vector");
    return EXIT_SUCCESS;
}
