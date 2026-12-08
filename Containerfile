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

ENV PATH="/opt/julia/bin:/opt/hdf5/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/hdf5/lib:${LD_LIBRARY_PATH}" \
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
