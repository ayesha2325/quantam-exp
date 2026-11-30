#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
workspace=$PWD
cuda_root=${CUDA_ROOT:-/usr/local/cuda}
cuda_arch=${CUDA_ARCH:-native}
jobs=${JOBS:-16}

custatevec_version=1.15.1
openmpi_version=5.0.9
openmpi_sha256=dfb72762531170847af3e4a0f21d77d7b23cf36f67ce7ce9033659273677d80b
custatevec_root="$workspace/build/cuquantum/cuquantum"
mpi_prefix="$workspace/build/openmpi"
mpi_build="$workspace/build/openmpi-src"
archive_name="openmpi-${openmpi_version}.tar.bz2"
archive="$mpi_build/$archive_name"

if [[ ! -x "$cuda_root/bin/nvcc" || $("$cuda_root/bin/nvcc" --version) != *"release 12."* ]]; then
  printf 'CUDA 12 Toolkit required. Set CUDA_ROOT to the toolkit directory.\n' >&2
  exit 1
fi
if ! [[ $jobs =~ ^[1-9][0-9]*$ ]]; then
  printf 'JOBS must be a positive integer.\n' >&2
  exit 1
fi

if ! [[ -f "$custatevec_root/include/custatevecEx.h" &&
        -f "$custatevec_root/lib/libcustatevec.so.1" &&
        -d "$workspace/build/cuquantum/custatevec_cu12-${custatevec_version}.dist-info" ]]; then
  printf 'Installing cuStateVec %s for CUDA 12\n' "$custatevec_version"
  python3 -m pip --disable-pip-version-check install --no-deps --upgrade \
    --target "$workspace/build/cuquantum" "custatevec-cu12==$custatevec_version"
fi

mpi_ready() {
  [[ -x "$mpi_prefix/bin/mpicxx" && -x "$mpi_prefix/bin/mpirun" &&
     -x "$mpi_prefix/bin/ompi_info" ]] &&
    "$mpi_prefix/bin/ompi_info" --version | awk -v version="$openmpi_version" '
      $0 == "Open MPI v" version { found = 1 }
      END { exit !found }
    ' &&
    "$mpi_prefix/bin/ompi_info" --parsable --all | awk -F: '
      $(NF-2) == "mpi_built_with_cuda_support" && $(NF-1) == "value" && $NF == "true" { found = 1 }
      END { exit !found }
    '
}

if ! mpi_ready; then
  printf 'Building CUDA-aware Open MPI %s\n' "$openmpi_version"
  mkdir -p "$mpi_build"
  if [[ ! -f "$archive" ]] ||
     ! printf '%s  %s\n' "$openmpi_sha256" "$archive" | sha256sum --check --status; then
    curl --fail --location --silent --show-error \
      "https://download.open-mpi.org/release/open-mpi/v5.0/$archive_name" -o "$archive.part"
    printf '%s  %s\n' "$openmpi_sha256" "$archive.part" | sha256sum --check
    mv "$archive.part" "$archive"
  fi
  tar -xjf "$archive" -C "$mpi_build"
  if ! (
    cd "$mpi_build/openmpi-$openmpi_version" &&
    ./configure --prefix="$mpi_prefix" --with-cuda="$cuda_root" \
      --disable-mpi-fortran --disable-oshmem --disable-man-pages > "$mpi_build/configure.log" 2>&1 &&
    make -j "$jobs" > "$mpi_build/build.log" 2>&1 &&
    make install > "$mpi_build/install.log" 2>&1
  ); then
    printf 'Open MPI build failed. See logs in %s\n' "$mpi_build" >&2
    exit 1
  fi
  if ! mpi_ready; then
    printf 'The Open MPI installation did not report CUDA support. See %s/configure.log\n' \
      "$mpi_build" >&2
    exit 1
  fi
fi

make -j "$jobs" all qft-multi qft-mpi \
  "NVCC=$cuda_root/bin/nvcc" "CUDA_ROOT=$cuda_root" "CUDA_ARCH=$cuda_arch" \
  "CUQUANTUM_ROOT=$custatevec_root" "MPI_CXX=$mpi_prefix/bin/mpicxx"
