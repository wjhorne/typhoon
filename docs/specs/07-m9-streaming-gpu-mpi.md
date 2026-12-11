# M9 Specification — Memory Streaming, Multi-GPU Binding & Packed GPUDirect MPI

## Objective
Remove the two immediate barriers preventing `typhoon` from scaling to 50M moving Voronoi generators across 16× H100 GPUs (`3.125M` owned cells/GPU):
1. **VRAM OOM (`40.7 GB` per full `PolyhedronWorkspace` + `PolyhedronMetrics`; `122 GB` for 3 simultaneous meshes in a moving step):** Stream Voronoi clipping in configurable cell chunks through a single reusable scratch workspace directly into compact `FaceGraph` + cell metrics (`CompactVoronoiMesh`), and reuse the previous step's `mesh_end` as the next step's `mesh_start`.
2. **Multi-GPU & MPI communication bottlenecks:** Bind one GPU per local MPI rank, pack multi-field halo exchanges into persistent preallocated device buffers with CUDA-aware MPI support (and automatic host-staged fallback), eliminate replicated global CPU initialization, and replace the serial CPU AABB halo scan with an on-device multi-sub-box filter.

## Key Contracts & Data Structures

### 1. `CompactVoronoiMesh` & Chunked Voronoi-to-CSR Streaming
- `CompactVoronoiMesh{FG, VF}` stores only solver-essential geometry (`n_cells`, `graph::FaceGraph`, `face_plane_d::VF`, `volume::VF`, `centroid_x/y/z::VF`, `cell_scale::VF`, `max_radius_sq::VF`) — ~`2.1 GB` at `3.125M` cells vs `40.7 GB` for `PolyhedronWorkspace + PolyhedronMetrics`.
- `build_voronoi_compact(backend, gen_x, gen_y, gen_z, domain; n_build, sdf, mirror_band, target_per_cell, ambient_x/y/z, init_radius, max_planes, max_vertices, chunk_size)` builds the global `SpatialGrid` once, allocates one scratch `(PolyhedronWorkspace, PolyhedronMetrics)` of size `min(n_build, chunk_size)`, clips and extracts canonical faces per chunk with exact `global_cell_idx = local_idx + cell_offset`, releases scratch memory, and constructs the unified CSR `FaceGraph`.
- Exact `< 1e-13` parity with unchunked `build_voronoi_cells!` + `extract_face_graph` on both `CPU()` and `CUDABackend()` (`CUDA.allowscalar(false)`).
- `reconcile_moving_voronoi_step` and `build_moving_voronoi_step` support `CompactVoronoiMesh`, chunked builds (`chunk_size`), and optional `start_mesh::Union{Nothing, CompactVoronoiMesh}` reuse (cutting moving steps from 3 tessellations to 2).
- `DistributedVoronoiMesh` supports compact chunked mode (`ws === nothing`, `metrics === nothing` when `chunk_size > 0` and `keep_polyhedra = false`) while preserving full backward compatibility when `keep_polyhedra = true` (or `chunk_size == 0`) and on-demand chunked topology export in `write_vtkhdf_polyhedra_parallel`.

### 2. Multi-GPU Device Binding (`bind_mpi_gpu_device!`)
- Uses `MPI.Comm_split_type(comm, MPI.COMM_TYPE_SHARED, MPI.Comm_rank(comm))` to obtain `local_rank`, and binds `CUDA.device!(local_rank % CUDA.ndevices())` when `CUDA.functional()` and `CUDA.ndevices() > 0`.
- Invoked automatically in `scripts/run_case.jl` and `run_simulation_distributed!`.

### 3. Persistent Packed CUDA-Aware MPI Halo Exchange
- `HaloCommBuffers` attached to `DistributedHaloMap` holds persistent device (`send_dev`, `recv_dev`) and fallback host (`send_host`, `recv_host`) buffers plus `cuda_aware::Bool` (`detect_cuda_aware_mpi()`, overridable via `TYPHOON_CUDA_AWARE_MPI=0|1`).
- `exchange_packed_halos!(arrs::NTuple{K, AbstractVector{Float64}}, halo::DistributedHaloMap)` packs all `K` fields per peer into one contiguous slice `(K * off + 1):(K * (off + cnt))` via a single GPU kernel, issues one `MPI.Isend`/`MPI.Irecv!` per peer (passing `CuArray` views directly when `cuda_aware == true`), and unpacks in one GPU kernel.
- `exchange_state_halo!` (5 fields), `exchange_primitive_halo!` (7 fields), `exchange_gradient_halo!` (18 fields), and `exchange_limiter_halo!` (5 fields) all use `exchange_packed_halos!`, collapsing 35+ serial MPI exchanges per FV step to 4.

### 4. Distributed Startup & GPU Sub-Box Halo Discovery
- `generate_bounded_lattice_points_distributed(domain, sdf, mesh_spec, comm)` decomposes `(nx, ny, nz)` into balanced 3D rank blocks so each rank generates only its owned slice (`O(N_global / P)` memory).
- `build_distributed_voronoi_halo_exchange` computes up to `8` tight sub-boxes per rank (2×2×2 spatial octants of each rank's cloud) and runs an on-device GPU kernel to count and scatter peer halo sends, tightening halos on non-convex Morton partitions and eliminating the serial CPU scan.

## Verification Gates
1. **Unit suite (`test/unit/test_m9_streaming_mpi.jl`, CPU + RTX 4080):**
   - Chunked vs unchunked `CompactVoronoiMesh` `< 1e-13` volume/centroid/area/face-graph parity (periodic, curved SDF, unbounded ambient).
   - `start_mesh` reuse `< 1e-13` parity on chained moving GCL steps.
   - `exchange_packed_halos!` (1, 5, 7, 18 fields) exact bit-for-bit parity vs scalar exchange and zero steady-state reallocations.
   - Multi-sub-box halo discovery exact Voronoi parity & tighter halo count on L-shaped Morton partitions.
   - Distributed lattice initialization exact total count, disjoint global IDs, and SDF exclusion parity.
2. **Credibility & 1M-cell GPU VRAM Gate (`test/credibility/test_m9_scaling.jl`, RTX 4080 + 4-Rank MPI):**
   - **1,000,000 moving 3D Voronoi cells** (`100^3`) on single 16 GB RTX 4080 with `chunk_size = 65536`: peak GPU memory `< 8 GB` above the pre-build device baseline (measured after `GC.gc(true); CUDA.reclaim()`, so earlier tests and other users' allocations on a shared GPU do not count), exact discrete GCL residual `< 1e-12`, and `mesh_end` reuse verified across 2 chained steps.
   - **4-rank MPI parity & speedup:** `< 1e-12` parity on distributed TGV IMEX + moving sphere GCL with chunked geometry + packed halos, verifying parallel VTKHDF output even when `keep_polyhedra = false`.
