# typhoon Status

## Active Milestone
- **M4 (Moving-Frame Explicit All-Speed FV & Parallel VTKHDF I/O):** Ready to start.

## Locked Architectural Decisions
- Pure Julia first, **on-device GPU-native from Day 1** via `KernelAbstractions.jl` + `CUDA.jl` (every kernel runs identically on `CPU()` and `CUDABackend()`). C++/Kokkos shims deferred until profiling warrants them.
- **Strictly 3D** everywhere; 1D/2D benchmarks are thin extruded 3D slabs with periodic/slip portal planes.
- Containerized with OCI `Containerfile` (CUDA 12.6.3 + Julia 1.11.9 + OpenMPI 4.1.6 + Parallel HDF5 1.14.5), portable across Docker Desktop (WSL2) and Podman; driven via `make` / `./scripts/typhoon`.
- Precision & indexing: `Float64` coordinates/metrics/state, `Int32` local cell/face CSR indices, `UInt64` global generator IDs & Morton keys.
- Curved SDF wall clipping uses mirror-ghost Voronoi generators (`g_i = x_i - 2*phi_k*grad(phi_k)` inside solid) while planar SDFs and portals clip directly as shared global half-spaces, guaranteeing exact conformal interior face reciprocity (`A_ij == A_ji`, `n_ij == -n_ji`, `c_ij == c_ji`) on both planar and curved walls.
- Moving-Voronoi discrete GCL reconciles exact midpoint Reynolds-transport swept volumes via a prioritized boundary compatibility projection + on-device Jacobi-PCG on the geometric Voronoi graph Laplacian (`W_f = A_f / d_f`), eliminating sliver-face `1/A_f` velocity blowup and laying reusable PCG infrastructure for M5.

## Completed Milestones
- [x] **M0** — Container, `Project.toml`, `Makefile`, `./scripts/typhoon`, distilled `docs/specs/`, CPU + CUDA smoke tests passing
- [x] **M1** — 3D on-device convex polyhedron half-space clipper & exact cell/face metrics
- [x] **M2** — 3D spatial neighbor query, Voronoi + SDF + portal clipping, CSR face graph, Lloyd regularization
- [x] **M3** — Moving 3D Voronoi & exact 3D swept-volume GCL (incl. face-flip reconciliation)
- [ ] **M4** — Moving-frame explicit FV (HLLC-LM/AUSM+-up), polyhedral gradients/limiters, viscous flux, 3-primitive BCs, VTKHDF I/O
- [ ] **M5** — Face-blended IMEX Helmholtz (`θ_f`), enthalpy-weighted SPD operator, Robin open BC, PCG
- [ ] **M6** — Self-growing active-set (bootstrap collar, virtual-ambient frontier, guard-band spawning, Morton dedup, hysteresis pruning)
- [ ] **M7** — `MPI.jl` distribution, WALE + local algebraic WMLES, 6-DOF coupling, profiling gate

## Verified Invariants
- **M0 Environment (`make check-env`, `make test-unit`):** Julia 1.11.9, `CUDABackend` (`NVIDIA GeForce RTX 4080`), OpenMPI 4.1.6, `HDF5.has_parallel() == true`; `KernelAbstractions` smoke test passes on both `CPU()` and `CUDABackend()`.
- **M1 3D Polyhedron Clipper & Metrics (`test/unit/test_polyhedron.jl`, passing on CPU + RTX 4080 with `CUDA.allowscalar(false)`):**
  - Exact analytical volume/area/centroid to `< 1e-14` on off-center box, regular tetrahedron, regular octahedron (degree-4 vertices), truncated octahedron (BCC Voronoi cell, 14 faces / 24 vertices), shifted large origin (`1e6`), >64-cut plane compaction, and empty cell; FMA-compensated iterative refinement on 3-plane intersections.
  - 16-way oblique partition of unity (`sum(V) == 8.0` to `< 1e-13`) & zero global centroid error; watertightness `||sum(n_f A_f)|| <= 1e-13 * area`; CPU vs GPU agreement `< 1e-14`.
- **M2 3D Voronoi Engine, Composite SDFs, Portals, CSR Face Graph & Lloyd (`test/unit/test_m2_geometry.jl`, `test/credibility/test_voronoi_geometry.jl`):**
  - Exact 64-bit 3D Morton keys & atomic-free on-device uniform `SpatialGrid` with exact security-radius (`d > 2*R_max`) and periodic-image (`|wrap| <= 1`) termination.
  - Volume partition of unity `< 1e-13`, watertight polyhedron & CSR closure `< 1e-13`, zero unmatched faces, and `< 1e-13` area/normal/centroid reciprocity across tri-periodic jittered 3D box, thin extruded 3D periodic slab (`Lz = 0.02`), open rectangular duct + oblique planar SDF, sphere obstacle in box (`SphereObstacleSDF`), and circular duct (`CylinderDuctSDF`), plus second-order curved volume convergence and CPU vs CUDA parity `< 1e-13`.
  - Shear-damped bounded Lloyd velocity and centroidal relaxation energy decay (`< 0.25 * E_0` in 6 steps) preserving `< 1e-13` volume conservation.
- **M3 Moving 3D Voronoi, On-Device PCG & Exact 3D Discrete GCL (`make test-unit` `375/375` + `make test-cred` `246/246` on CPU + RTX 4080 with `CUDA.allowscalar(false)`):**
  - Reusable on-device Jacobi-PCG (`src/solvers/pcg.jl`) supporting both strictly SPD systems and singular zero-mean graph Laplacians (`P M^{-1} P` projection) to `< 1e-13`.
  - Exact midpoint Reynolds-transport swept volumes, on-device periodic/interior persistent-vs-flipped face telemetry (`classify_face_topology`), moving-SDF wall motion (`PlaneSDF`, `SphereObstacleSDF`, `Cylinder*`, `CompositeSDF`), and exact skew-symmetric discrete GCL reconciliation (`< 1e-13` on every cell).
  - Multi-step chained 5-component Euler free-stream preservation `< 1e-13` across arbitrary 3D chaotic vortex-shear motion with topological flips, thin extruded 3D periodic slab (`Lz = 0.02`), moving planar piston wall, and moving/deforming 3D `SphereObstacleSDF` (with stationary outer box walls held at strictly `0.0` normal velocity) plus exact CPU vs CUDA parity.

## Exact Next Task
1. Start a fresh chat (or `/compact`) for **M4**: read `STATUS.md`, `docs/specs/00-conventions.md`, and `docs/specs/02-explicit-fv.md`.
2. Implement moving-frame explicit all-speed FV (`src/physics/` & `src/io/`): ideal-gas EOS, moving-frame HLLC-LM / AUSM⁺-up low-Mach-consistent Riemann solver, weighted least-squares polyhedral gradients + Barth-Jespersen/Venkatakrishnan limiters, viscous fluxes, unified 3-primitive BCs (`FACE_SOLID_WALL`, `FACE_PERIODIC`, `FACE_OPEN`), explicit predictor time stepping on `MovingVoronoiStep`, and VTKHDF (`VTK_POLYHEDRON`) export via `HDF5.jl`, locked in with CPU + CUDA unit and credibility tests (free-stream on moving sphere, closed-domain conservation, extruded-3D Sod shock tube, 3D Sedov-Taylor point blast).
