# Spec 09: M11 Targeted C++/Kokkos 3D Polyhedron Clipper Shim

## Objective

Accelerate `typhoon`'s primary remaining runtime bottleneck (`97.7%` of 1M-cell Voronoi tessellation time: `1,183 ms` clip+metrics vs `1.7 ms` LBVH and `26.4 ms` CSR graph assembly on RTX 4080) by introducing a lean, single-purpose C++/Kokkos 3D Voronoi polyhedron clipper shim (`ext/kokkos_clipper/`).

- **Target throughput (RTX 4080):** `>= 2.5–4.0 Mcells/s` end-to-end on `1,000,000` 3D Voronoi cells (`~250–400 ms` total `build_voronoi_compact`), projecting to `~15–25 Mcells/s` per H100 SXM5 (`~125–200 ms` per `3.125M`-cell rank).
- **Target accuracy:** `< 1e-13` volume, centroid, and face-graph parity against the pure-Julia clipper across all M1–M10 geometries (degenerate octahedra, curved mirror-ghost SDFs, composite & rigid-body SDFs, unbounded active-set clouds, periodic slabs, 50:1–100:1 graded clouds, and moving-Voronoi GCL).

## Architectural Boundary (`AGENTS.md`)

1. **Julia remains the core language** for physics, IMEX, PCG, active-set, load balancing, I/O, and ML tooling.
2. **Strictly zero MPI across FFI.** All MPI remains 100% Julia-side (`MPI.jl`). Julia passes only rank-local `[owned; halo]` pointers (`CuPtr` on `CUDABackend()`, `Ptr` on `CPU()`).
3. **Single targeted C++/Kokkos library (`libtyphoon_kokkos.so`, ~700–1,000 LOC):**
   - Compiles from one portable Kokkos 4.x source (`Kokkos::Cuda` + `Kokkos::OpenMP`).
   - Executes GPU kernels directly on Julia's active `cudaStream_t` (`Kokkos::Cuda(stream)`) so `CUDA.jl` and Kokkos synchronize seamlessly without global stalls.
   - Pure-Julia `clip_voronoi_cells_lbvh_kernel!` / `clip_voronoi_cells_kernel!` remains fully maintained as fallback and `< 1e-13` reference oracle.

## Container & Build System

- **`Containerfile`:** Install Kokkos `4.5.01` to `/opt/kokkos` with:
  - `Kokkos_ENABLE_CUDA=ON`
  - `Kokkos_ENABLE_OPENMP=ON`
  - `Kokkos_ENABLE_SERIAL=ON`
  - `Kokkos_ENABLE_CUDA_LAMBDA=ON`
  - `CMAKE_POSITION_INDEPENDENT_CODE=ON`
  - `ARG KOKKOS_ARCH=ADA89` (configurable via `--build-arg KOKKOS_ARCH=HOPPER90` for H100 clusters, `AMPERE80` for A100, etc.)
- **`ext/kokkos_clipper/CMakeLists.txt`:** Builds `ext/kokkos_clipper/build/libtyphoon_kokkos.so` linking against `/opt/kokkos` (`nvcc_wrapper`).
- **`Makefile` & `scripts/typhoon`:** Add `build-kokkos` target/subcommand (`./scripts/typhoon build-kokkos`).

## C ABI Contract (`ext/kokkos_clipper/include/typhoon_kokkos_clipper.h`)

All pointers are either host pointers (`use_cuda = 0`, `Kokkos::OpenMP`) or CUDA device pointers (`use_cuda = 1`, `Kokkos::Cuda(cuda_stream)`). All cell and neighbor indices are **1-based `int32_t`** matching Julia directly (zero index-translation overhead).

1. **Lifecycle & capabilities:**
   - `int32_t typhoon_kokkos_init(int32_t device_id);` (idempotent, lazy-called after Julia binds GPU)
   - `void typhoon_kokkos_finalize(void);` (registered via `atexit`)
   - `int32_t typhoon_kokkos_has_cuda(void);`
2. **POD Geometry Descriptors (`isbits` in Julia):**
   - `TyphoonSDFPrimitive`: flat tagged primitive (`0=Empty, 1=Plane, 2=Sphere, 3=CylDuct, 4=CylObs, 5=Capsule, 6=Stadium, 7=RoundedPlate`) with optional composed rigid-body quaternion transform `(tx, ty, tz, qw, qx, qy, qz)`. Arbitrary nested `CompositeSDF` and `RigidBodySDF` flatten in Julia into `n_sdf_prims` entries.
   - `TyphoonPortalPlane`: `(nx, ny, nz, d, tag)`.
   - `TyphoonDomainDesc`: axis bounds, unbounded/periodic flags, 6 face tags, `init_radius`, `mirror_band`, and pointers/counts for `extra_portals` and `sdf_prims`.
   - `TyphoonLBVHView`: raw flat SoA pointers directly from M10 `MortonLBVH` (`sorted_indices`, `inv_leaf`, `sorted_x/y/z`, `left_child`, `right_child`, `bbox_xmin..zmax`, `node_mask`, `n_points`).
3. **Batch Clipping Entry Points:**
   - **`typhoon_kokkos_clip_voronoi_compact(...)`** (Hot path for `build_voronoi_compact`):
     - Clips cells `(cell_offset + 1):(cell_offset + n_cells)` in thread-local L1/register-resident compact polyhedron buffers (`uint8_t` packed plane triples, `double` planes & vertices, `max_planes <= 64`, `max_vertices <= 192`).
     - Replicates M10's exact `inv_leaf ± 8` scale-seeded adaptive expanding-sphere LBVH traversal, exact `|shift| <= 1` periodic images, 2-pass fluid-before-wall-ghost ordering, and FMA-compensated 3-plane intersections (`intersect_three_planes`).
     - Computes exact cell metrics (`volume`, `centroid_x/y/z`, `cell_scale`, `max_radius_sq`) via $O(V)$ plane-bucketed polygon walks (zero $O(V^2)$ scan) while the polyhedron stays hot in L1.
     - Directly emits canonical owned faces (`is_canonical_owned_face`) via single-pass atomic cursor reservation (`Kokkos::atomic_fetch_add`) into Julia-owned compact face arrays (`face_owner`, `face_neighbor`, `face_owner_plane`, `face_tag`, `face_area`, `face_nx/y/z`, `face_cx/y/z`, `face_plane_d`, `face_inc_counts`), returning total face count (if capacity is exceeded, Julia reallocates exact capacity and retries once cleanly).
   - **`typhoon_kokkos_clip_voronoi_workspace(...)`** (Parity & full-workspace path for `build_voronoi_cells!`):
     - Calls the exact same device clipping and metrics core and writes out `(PolyhedronWorkspace, PolyhedronMetrics)` in column-major layout `(n_cells, capacity)` for `check_face_reciprocity` and `write_vtkhdf_polyhedra`.

## Julia Integration (`src/geometry/kokkos_clipper.jl`)

- Auto-loads `libtyphoon_kokkos.so` via `Libdl.dlopen` (`kokkos_clipper_available()`).
- Exposes `clipper_backend::Symbol = :auto` (`:auto | :kokkos | :julia`, or env override `TYPHOON_CLIPPER_BACKEND`) on `build_voronoi_compact`, `build_voronoi_cells!`, `build_static_voronoi_step`, `build_moving_voronoi_step`, `build_distributed_voronoi`, and `build_distributed_moving_voronoi_step`.
- `:auto` uses `:kokkos` when `libtyphoon_kokkos.so` is loaded and `spatial_index` resolves to `:lbvh` (with automatic fallback to `:julia` for `:grid` or missing `.so`).

## Verification Gates

1. **Unit parity (`test/unit/test_m11_kokkos_clipper.jl`, CPU + RTX 4080, `CUDA.allowscalar(false)`):**
   - Exact `< 1e-13` parity vs pure-Julia clipper on periodic boxes, closed boxes, extruded slabs, oblique portals, `PlaneSDF`, `SphereObstacleSDF`, `CylinderDuctSDF`, `CylinderObstacleSDF`, `CapsuleObstacleSDF`, `StadiumObstacleSDF`, rotated `RoundedPlateObstacleSDF`, rotated `RigidBodySDF`, nested `CompositeSDF`, unbounded active-set clouds, degenerate octahedron / regular lattices, and 50:1 graded clouds.
   - Both `build_voronoi_cells!` (`check_face_reciprocity`: 0 unmatched, `< 1e-13`) and `build_voronoi_compact` (CSR closure `< 1e-12`, atomic-overflow retry test with intentionally tiny `face_capacity`).
2. **Throughput & credibility (`test/credibility/test_m11_kokkos_scaling.jl`, CPU + RTX 4080):**
   - **1,000,000-cell 3D Voronoi GPU throughput gate:** `>= 2.5 Mcells/s` end-to-end `build_voronoi_compact` on RTX 4080 (`<= 400 ms` per build), plus 1M-cell moving-Voronoi GCL `< 1e-12` and 5-component free-stream `< 1e-11`.
   - **50:1 graded 3D sphere active-set GPU parity & speedup** vs pure-Julia LBVH and `SpatialGrid`.
3. **Full Regression:** All M0–M11 unit tests, credibility tests, and 4-rank MPI tests passing on CPU + RTX 4080.
