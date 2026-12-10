"""
    default_backend()

Select the active `KernelAbstractions` execution backend based on the
`TYPHOON_BACKEND` environment variable (`"auto"`, `"cuda"`, or `"cpu"`).

When set to `"auto"` (the default), returns `CUDABackend()` if a functional
CUDA device is available and falls back to `CPU()` otherwise.
"""
function default_backend()
    requested = lowercase(get(ENV, "TYPHOON_BACKEND", "auto"))
    if requested == "cpu"
        return CPU()
    elseif requested == "cuda"
        CUDA.functional() || error("TYPHOON_BACKEND=cuda requested, but no functional CUDA device is available.")
        return CUDABackend()
    elseif requested == "auto"
        return CUDA.functional() ? CUDABackend() : CPU()
    else
        error("Unsupported TYPHOON_BACKEND=$(repr(requested)). Expected \"auto\", \"cuda\", or \"cpu\".")
    end
end

"""
    allocate_device(backend, ::Type{T}, dims...)

Allocate an uninitialized array of element type `T` and shape `dims` on the
target `KernelAbstractions` backend.
"""
allocate_device(backend, ::Type{T}, dims...) where {T} = KernelAbstractions.allocate(backend, T, dims...)

"""
    zeros_device(backend, ::Type{T}, dims...)

Allocate a zero-initialized array of element type `T` and shape `dims` on the
target `KernelAbstractions` backend.
"""
zeros_device(backend, ::Type{T}, dims...) where {T} = KernelAbstractions.zeros(backend, T, dims...)

"""
    to_device(backend, host_array)

Copy `host_array` into a freshly allocated array resident on `backend`.
"""
function to_device(backend, host_array::AbstractArray{T}) where {T}
    device_array = allocate_device(backend, T, size(host_array)...)
    copyto!(device_array, host_array)
    return device_array
end

"""
    to_host(device_array)

Copy `device_array` back to a standard CPU `Array`.
"""
to_host(device_array::AbstractArray) = Array(device_array)

"""
    synchronize_backend(backend)

Block until all enqueued kernels on `backend` have completed.
"""
synchronize_backend(backend) = KernelAbstractions.synchronize(backend)

"""
    free_device_array!(arr)

Eagerly release device memory for GPU arrays (`CuArray`) back to the CUDA memory
pool, acting as a no-op for host `Array` instances.
"""
free_device_array!(arr::CUDA.CuArray) = (CUDA.unsafe_free!(arr); nothing)
free_device_array!(arr::AbstractArray) = nothing
