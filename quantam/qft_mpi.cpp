#include "gates.cuh"
#include "qft_custatevec.cuh"

#include <cuda_runtime.h>
#include <mpi.h>
#include <mpi-ext.h>

#include <array>

namespace {

constexpr int gpus_per_host = 2;
constexpr int max_qubits = 38;

[[noreturn]] void abort_job(const char* operation, const char* detail) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::fprintf(stderr, "Rank %d, %s: %s\n", rank, operation, detail);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    std::abort();
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        abort_job("CUDA", cudaGetErrorString(status));
    }
}

void check_custatevec(custatevecStatus_t status, const char* operation) {
    if (status != CUSTATEVEC_STATUS_SUCCESS) {
        abort_job(operation, custatevecGetErrorString(status));
    }
}

int select_gpu(std::size_t shard_bytes) {
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
    int local_rank = 0;
    int local_size = 0;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);
    MPI_Comm_free(&local);

    int visible_devices = 0;
    check_cuda(cudaGetDeviceCount(&visible_devices));
    if (local_size != gpus_per_host || visible_devices < gpus_per_host) {
        abort_job("GPU mapping", "launch two ranks per host with both GPUs visible");
    }
    check_cuda(cudaSetDevice(local_rank));
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (shard_bytes > free_bytes) {
        char detail[160];
        std::snprintf(detail, sizeof(detail), "GPU %d has %zu bytes free, shard requires %zu bytes",
                      local_rank, free_bytes, shard_bytes);
        abort_job("State allocation", detail);
    }
    return local_rank;
}

void initialize_basis(custatevecExStateVectorDescriptor_t state, int rank,
                      custatevecIndex_t shard_size, custatevecIndex_t basis) {
    if (basis == 0) {
        return;
    }
    const cuFloatComplex zero = {0, 0};
    const cuFloatComplex one = {1, 0};
    if (rank == 0) {
        check_custatevec(custatevecExStateVectorSetState(
            state, &zero, CUDA_C_32F, 0, 1, 1), "Clear amplitude zero");
    }
    if (rank == basis / shard_size) {
        check_custatevec(custatevecExStateVectorSetState(
            state, &one, CUDA_C_32F, basis, basis + 1, 1), "Set input amplitude");
    }
    check_custatevec(custatevecExStateVectorSynchronize(state), "Initialize basis state");
    MPI_Barrier(MPI_COMM_WORLD);
}

void print_distributed_state(custatevecExStateVectorDescriptor_t state, int rank,
                             custatevecIndex_t shard_size, int num_qubits) {
    std::array<cuFloatComplex, 1 << 6> local;
    std::array<cuFloatComplex, 1 << 6> all;
    const custatevecIndex_t begin = rank * shard_size;
    check_custatevec(custatevecExStateVectorGetState(
        state, local.data(), CUDA_C_32F, begin, begin + shard_size, 1),
        "Read local amplitudes");
    check_custatevec(custatevecExStateVectorSynchronize(state), "Complete readback");
    const int bytes = static_cast<int>(shard_size * sizeof(cuFloatComplex));
    MPI_Gather(local.data(), bytes, MPI_BYTE, all.data(), bytes, MPI_BYTE, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        print_amplitudes(all.data(), num_qubits);
    }
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    int ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks != 2 && ranks != 4) {
        abort_job("MPI layout", "use two ranks on one host or four ranks across two hosts");
    }
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
    if (!MPIX_Query_cuda_support()) {
        abort_job("MPI CUDA support", "CUDA-aware Open MPI is required");
    }
#else
    abort_job("MPI CUDA support", "CUDA-aware Open MPI is required");
#endif

    const int global_bits = ranks == 4 ? 2 : 1;
    int num_qubits = 0;
    unsigned long long basis_index = 0;
    if (!parse_qft_args(argc, argv, global_bits + 1, max_qubits, num_qubits, basis_index)) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    const auto amplitude_count = 1ULL << num_qubits;
    const custatevecIndex_t shard_size = amplitude_count / ranks;
    const int device = select_gpu(shard_size * sizeof(cuFloatComplex));

    custatevecExCommunicatorStatus_t mpi_status;
    check_custatevec(custatevecExCommunicatorInitialize(
        CUSTATEVEC_COMMUNICATOR_TYPE_OPENMPI, nullptr, nullptr, nullptr, &mpi_status),
        "Initialize cuStateVec communicator");
    custatevecExCommunicatorDescriptor_t communicator = nullptr;
    check_custatevec(custatevecExCommunicatorCreate(&communicator), "Create cuStateVec communicator");

    // Let CUDA-aware MPI choose the transport for both local and remote transfers.
    const custatevecExGlobalIndexBitClass_t layer = CUSTATEVEC_EX_GLOBAL_INDEX_BIT_CLASS_COMMUNICATOR;
    const int32_t layer_bits = global_bits;
    custatevecExDictionaryDescriptor_t config = nullptr;
    check_custatevec(custatevecExConfigureStateVectorMultiProcess(
        &config, CUDA_C_32F, num_qubits, num_qubits - global_bits, device,
        CUSTATEVEC_EX_MEMORY_SHARING_METHOD_NONE, &layer, &layer_bits, 1, 0, nullptr, 0),
        "Configure MPI state vector");
    custatevecExStateVectorDescriptor_t state = nullptr;
    check_custatevec(custatevecExStateVectorCreateMultiProcess(
        &state, config, nullptr, communicator, nullptr), "Allocate MPI state vector");
    check_custatevec(custatevecExDictionaryDestroy(config), "Destroy configuration");

    initialize_basis(state, rank, shard_size, basis_index);
    apply_custatevec_qft(state, num_qubits, check_custatevec);
    check_custatevec(custatevecExStateVectorSynchronize(state), "Complete QFT");
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        std::printf("QFT complete on %d GPUs across %d host(s): %d qubits, input basis index %llu, "
                    "%llu amplitudes\n", ranks, ranks / gpus_per_host, num_qubits, basis_index,
                    amplitude_count);
    }
    if (num_qubits <= 6) {
        print_distributed_state(state, rank, shard_size, num_qubits);
    }
    check_custatevec(custatevecExStateVectorDestroy(state), "Destroy state vector");
    check_custatevec(custatevecExCommunicatorDestroy(communicator), "Destroy cuStateVec communicator");
    check_custatevec(custatevecExCommunicatorFinalize(&mpi_status), "Finalize cuStateVec communicator");
    MPI_Finalize();
    return EXIT_SUCCESS;
}
