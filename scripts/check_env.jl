using Typhoon
using CUDA
using HDF5
using MPI

MPI.Init()
rank = MPI.Comm_rank(MPI.COMM_WORLD)
nranks = MPI.Comm_size(MPI.COMM_WORLD)

backend = default_backend()
cuda_ready = CUDA.functional()
device_desc = cuda_ready ? CUDA.name(CUDA.device()) : "CPU only"

if rank == 0
    println("Julia:          ", VERSION)
    println("Backend:        ", typeof(backend))
    println("CUDA ready:     ", cuda_ready, " (", device_desc, ")")
    println("MPI library:    ", MPI.MPI_LIBRARY, " (", MPI.Get_library_version() |> x -> first(split(x, '\n')), ")")
    println("MPI ranks:      ", nranks)
    println("HDF5 parallel:  ", HDF5.has_parallel())
end

MPI.Finalize()
