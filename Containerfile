FROM julia:1.11 AS julia-dist

FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        git \
        libopenmpi-dev \
        openmpi-bin \
        pkg-config \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

ARG HDF5_VERSION=1.14.5
RUN curl -fsSL "https://github.com/HDFGroup/hdf5/releases/download/hdf5_${HDF5_VERSION}/hdf5-${HDF5_VERSION}.tar.gz" \
        -o /tmp/hdf5.tar.gz \
    && tar -xzf /tmp/hdf5.tar.gz -C /tmp \
    && cmake -S "/tmp/hdf5-${HDF5_VERSION}" -B /tmp/hdf5-build \
        -DCMAKE_C_COMPILER=mpicc \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/hdf5 \
        -DBUILD_SHARED_LIBS=ON \
        -DBUILD_STATIC_LIBS=OFF \
        -DBUILD_TESTING=OFF \
        -DHDF5_ENABLE_PARALLEL=ON \
        -DHDF5_ENABLE_Z_LIB_SUPPORT=ON \
        -DHDF5_ENABLE_ROS3_VFD=OFF \
        -DHDF5_BUILD_HL_LIB=ON \
        -DHDF5_BUILD_CPP_LIB=OFF \
        -DHDF5_BUILD_FORTRAN=OFF \
        -DHDF5_BUILD_TOOLS=OFF \
        -DHDF5_BUILD_EXAMPLES=OFF \
    && cmake --build /tmp/hdf5-build -j"$(nproc)" \
    && cmake --install /tmp/hdf5-build \
    && rm -rf /tmp/hdf5.tar.gz "/tmp/hdf5-${HDF5_VERSION}" /tmp/hdf5-build \
    && chmod -R a+rX /opt/hdf5

COPY --from=julia-dist /usr/local/julia /opt/julia
RUN chmod -R a+rX /opt/julia

ARG KOKKOS_VERSION=4.5.01
ARG KOKKOS_ARCH=ADA89
RUN curl -fsSL "https://github.com/kokkos/kokkos/releases/download/${KOKKOS_VERSION}/kokkos-${KOKKOS_VERSION}.tar.gz" \
        -o /tmp/kokkos.tar.gz \
    && tar -xzf /tmp/kokkos.tar.gz -C /tmp \
    && cmake -S "/tmp/kokkos-${KOKKOS_VERSION}" -B /tmp/kokkos-build \
        -DCMAKE_CXX_COMPILER="/tmp/kokkos-${KOKKOS_VERSION}/bin/nvcc_wrapper" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/kokkos \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DBUILD_SHARED_LIBS=ON \
        -DKokkos_ENABLE_CUDA=ON \
        -DKokkos_ENABLE_CUDA_LAMBDA=ON \
        -DKokkos_ENABLE_CUDA_CONSTEXPR=ON \
        -DKokkos_ENABLE_OPENMP=ON \
        -DKokkos_ENABLE_SERIAL=ON \
        -DKokkos_ENABLE_TESTS=OFF \
        -DKokkos_ENABLE_EXAMPLES=OFF \
        "-DKokkos_ARCH_${KOKKOS_ARCH}=ON" \
    && cmake --build /tmp/kokkos-build -j"$(nproc)" \
    && cmake --install /tmp/kokkos-build \
    && rm -rf /tmp/kokkos.tar.gz "/tmp/kokkos-${KOKKOS_VERSION}" /tmp/kokkos-build \
    && chmod -R a+rX /opt/kokkos

ENV PATH="/opt/julia/bin:/opt/hdf5/bin:/opt/kokkos/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/hdf5/lib:/opt/kokkos/lib:${LD_LIBRARY_PATH}" \
    KOKKOS_ROOT="/opt/kokkos" \
    TYPHOON_KOKKOS_ARCH="${KOKKOS_ARCH}" \
    JULIA_DEPOT_PATH="/depot" \
    JULIA_NUM_THREADS="auto" \
    OMPI_ALLOW_RUN_AS_ROOT="1" \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1" \
    TYPHOON_SYSTEM_MPI_LIB="/usr/lib/x86_64-linux-gnu/libmpi.so" \
    TYPHOON_SYSTEM_HDF5_LIB="/opt/hdf5/lib/libhdf5.so" \
    TYPHOON_SYSTEM_HDF5_HL_LIB="/opt/hdf5/lib/libhdf5_hl.so"

RUN mkdir -p /depot /workspace && chmod 777 /depot

WORKDIR /workspace

ENTRYPOINT []
CMD ["/bin/bash"]
