"""
    Typhoon

Core module for the `typhoon` all-speed quasi-Lagrangian clipped Voronoi
finite-volume CFD solver. All spatial discretizations are strictly 3D and
designed for backend-portable on-device execution via `KernelAbstractions`.
"""
module Typhoon

using Adapt
using CUDA
using KernelAbstractions
using LinearAlgebra
using StaticArrays

export CPU, CUDABackend
export default_backend, allocate_device, zeros_device, to_device, to_host, synchronize_backend

include("backend.jl")

end
