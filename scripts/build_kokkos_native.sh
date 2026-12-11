#!/usr/bin/env bash
# Builds and installs Kokkos from the ext/kokkos git submodule into ${KOKKOS_ROOT}
# using the host environment script ${TYPHOON_NATIVE_ENV} (default scripts/env/native_env.sh).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TYPHOON_NATIVE_ENV="${TYPHOON_NATIVE_ENV:-${REPO_ROOT}/scripts/env/native_env.sh}"
if [[ ! -f "${TYPHOON_NATIVE_ENV}" ]]; then
    echo "build_kokkos_native.sh needs a host environment script at ${TYPHOON_NATIVE_ENV}; see docs/WORKFLOW.md." >&2
    exit 1
fi
source "${TYPHOON_NATIVE_ENV}"

kokkos_source_dir="${REPO_ROOT}/ext/kokkos"
[[ -f "${kokkos_source_dir}/CMakeLists.txt" ]] || git -C "${REPO_ROOT}" submodule update --init ext/kokkos
kokkos_build_dir="${TYPHOON_LOCAL_PREFIX}/kokkos-build"

cmake -S "${kokkos_source_dir}" -B "${kokkos_build_dir}" \
    -DCMAKE_CXX_COMPILER="${kokkos_source_dir}/bin/nvcc_wrapper" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${KOKKOS_ROOT}" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DKokkos_ENABLE_CUDA=ON \
    -DKokkos_ENABLE_CUDA_LAMBDA=ON \
    -DKokkos_ENABLE_CUDA_CONSTEXPR=ON \
    -DKokkos_ENABLE_OPENMP=ON \
    -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ENABLE_TESTS=OFF \
    -DKokkos_ENABLE_EXAMPLES=OFF \
    "-DKokkos_ARCH_${TYPHOON_KOKKOS_ARCH}=ON"
cmake --build "${kokkos_build_dir}" -j"${TYPHOON_BUILD_JOBS:-16}"
cmake --install "${kokkos_build_dir}"
