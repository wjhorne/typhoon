using Pkg

local_prefs = joinpath(dirname(@__DIR__), "LocalPreferences.toml")
isfile(local_prefs) && rm(local_prefs)

Pkg.instantiate()

using MPIPreferences
using HDF5

function find_first_existing(candidates::Vector{String})
    for path in candidates
        isfile(path) && return path
    end
    return nothing
end

mpi_lib = find_first_existing(String[
    get(ENV, "TYPHOON_SYSTEM_MPI_LIB", "/usr/lib/x86_64-linux-gnu/libmpi.so"),
    "/usr/lib/x86_64-linux-gnu/openmpi/lib/libmpi.so",
])
hdf5_lib = find_first_existing(String[
    get(ENV, "TYPHOON_SYSTEM_HDF5_LIB", "/opt/hdf5/lib/libhdf5.so"),
    "/opt/hdf5/lib/libhdf5.so",
    "/usr/lib/x86_64-linux-gnu/libhdf5_openmpi.so",
    "/usr/lib/x86_64-linux-gnu/hdf5/openmpi/libhdf5.so",
])
hdf5_hl_lib = find_first_existing(String[
    get(ENV, "TYPHOON_SYSTEM_HDF5_HL_LIB", "/opt/hdf5/lib/libhdf5_hl.so"),
    "/opt/hdf5/lib/libhdf5_hl.so",
    "/usr/lib/x86_64-linux-gnu/libhdf5_openmpi_hl.so",
    "/usr/lib/x86_64-linux-gnu/hdf5/openmpi/libhdf5_hl.so",
])

if mpi_lib !== nothing
    MPIPreferences.use_system_binary(; library_names = [mpi_lib], mpiexec = "mpiexec", force = true)
    println("Configured MPIPreferences to use system MPI: ", mpi_lib)
else
    println("Warning: system MPI library not found; keeping default MPIPreferences.")
end

if hdf5_lib !== nothing && hdf5_hl_lib !== nothing
    HDF5.API.set_libraries!(hdf5_lib, hdf5_hl_lib)
    println("Configured HDF5.jl to use system parallel HDF5: ", hdf5_lib)
else
    println("Warning: system parallel HDF5 library not found; keeping default HDF5_jll.")
end

Pkg.precompile()
println("typhoon environment bootstrap complete.")
