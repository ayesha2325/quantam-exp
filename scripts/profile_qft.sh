#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if (( $# == 0 )); then
  set -- 12 18 24
fi

for qubits in "$@"; do
  if [[ ! "$qubits" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Invalid qubit count: %s (expected a positive integer)\n' "$qubits" >&2
    exit 1
  fi
done

if ! command -v nsys >/dev/null 2>&1; then
  export PATH="$PATH:/usr/local/cuda/bin"
fi
if ! command -v nsys >/dev/null 2>&1; then
  printf 'Nsight Systems (nsys) is required to profile QFT.\n' >&2
  exit 1
fi

make -B qft
mkdir -p build/profiles
report_dir=$(mktemp -d build/profiles/qft.XXXXXX)
printf 'Reports: %s\n' "$report_dir"

trial=0
for qubits in "$@"; do
  trial=$((trial + 1))
  report="$report_dir/qft-${qubits}q-${trial}"
  nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    -o "$report" ./build/quantam-qft "$qubits" 1
  nsys stats --report cuda_gpu_kern_sum "$report.nsys-rep" | tee "$report-kernels.txt"
done
