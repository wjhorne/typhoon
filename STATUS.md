# typhoon Status

## Active Milestone
- **M3 (Moving 3D Voronoi & Exact 3D Discrete GCL):** Ready to start.

## Locked Architectural Decisions
- Pure Julia first, **on-device GPU-native from Day 1** via `KernelAbstractions.jl` + `CUDA.jl` (every kernel runs identically on `CPU()` and `CUDABackend()`). C++/Kokkos shims deferred until profiling warrants them.
- **Strictly 3D** everywhere; 1D/2D benchmarks are thin extruded 3D slabs with periodic/slip portal planes.
- Containerized with OCI `Containerfile` (CUDA 12.6.3 + Julia 1.11.9 + OpenMPI 4.1.6 + Parallel HDF5 1.14.5), portable across Docker Desktop (WSL2) and Podman; driven via `make` / `./scripts/typhoon`.
- Precision & indexing: `Float64` coordinates/metrics/state, `Int32` local cell/face CSR indices, `UInt64` global generator IDs & Morton keys.
- Curved SDF wall clipping uses mirror-ghost Voronoi generators (`g_i = x_i - 2*phi_k*grad(phi_k)` inside solid) while planar SDFs and portals clip directly as shared global half-spaces, guaranteeing exact conformal interior face reciprocity (`A_ij == A_ji`, `n_ij == -n_ji`, `c_ij == c_ji`) on both planar and curved walls.

## Completed Milestones
- [x] **M0** — Container, `Project.toml`, `Makefile`, `./scripts/typhoon`, distilled `docs/specs/`, CPU + CUDA smoke tests passing
- [x] **M1** — 3D on-device convex polyhedron half-space clipper & exact cell/face metrics
- [x] **M2** — 3D spatial neighbor query, Voronoi + SDF + portal clipping, CSR face graph, Lloyd regularization
- [ ] **M3** — Moving 3D Voronoi & exact 3D swept-volume GCL (incl. face-flip reconciliation)
- [ ] **M4** — Moving-frame explicit FV (HLLC-LM/AUSM+-up), polyhedral gradients/limiters, viscous flux, 3-primitive BCs, VTKHDF I/O
- [ ] **M5** — Face-blended IMEX Helmholtz (`θ_f`), enthalpy-weighted SPD operator, Robin open BC, PCG
- [ ] **M6** — Self-growing active-set (bootstrap collar, virtual-ambient frontier, guard-band spawning, Morton dedup, hysteresis pruning)
- [ ] **M7** — `MPI.jl` distribution, WALE + local algebraic WMLES, 6-DOF coupling, profiling gate

## Verified Invariants
- **M0 Environment (`make check-env`, `make test-unit`):** Julia 1.11.9, `CUDABackend` (`NVIDIA GeForce RTX 4080`), OpenMPI 4.1.6, `HDF5.has_parallel() == true`; `KernelAbstractions` smoke test passes on both `CPU()` and `CUDABackend()`.
- **M1 3D Polyhedron Clipper & Metrics (`test/unit/test_polyhedron.jl`, passing on CPU + RTX 4080 with `CUDA.allowscalar(false)`):**
  - Exact analytical volume/area/centroid to `< 1e-14` on off-center box, regular tetrahedron, regular octahedron (degree-4 vertices), truncated octahedron (BCC Voronoi cell, 14 faces / 24 vertices), shifted large origin (`1e6`), >64-cut plane compaction, and empty cell; FMA-compensated iterative refinement on 3-plane intersections.
  - 16-way oblique partition of unity (`sum(V) == 8.0` to `< 1e-13`) & zero global centroid error; watertightness `||sum(n_f A_f)|| <= 1e-13 * area`; CPU vs GPU agreement `< 1e-14`.
- **M2 3D Voronoi Engine, Composite SDFs, Portals, CSR Face Graph & Lloyd (`make test-unit` `273/273` + `make test-cred` `152/152` on CPU + RTX 4080 with `CUDA.allowscalar(false)`):**
  - Exact 64-bit 3D Morton keys & atomic-free on-device uniform `SpatialGrid` with exact security-radius (`d > 2*R_max`) and periodic-image (`|wrap| <= 1`) termination.
  - Volume partition of unity `< 1e-13`, watertight polyhedron & CSR closure `< 1e-13`, zero unmatched faces, and `< 1e-13` area/normal/centroid reciprocity across tri-periodic jittered 3D box, thin extruded 3D periodic slab (`Lz = 0.02`), open rectangular duct + oblique planar SDF, sphere obstacle in box (`SphereObstacleSDF`), and circular duct (`CylinderDuctSDF`), plus second-order curved volume convergence and CPU vs CUDA parity `< 1e-13`.
  - Shear-damped bounded Lloyd velocity and centroidal relaxation energy decay (`< 0.25 * E_0` in 6 steps) preserving `< 1e-13` volume conservation.

## Exact Next Task
1. Start a fresh chat (or `/compact`) for **M3**: read `STATUS.md`, `docs/specs/00-conventions.md`, and `docs/specs/01-geometry.md`.
2. Implement moving 3D Voronoi time-step geometry (`src/geometry/`): generator advection, persistent vs flipped face matching between $t^n$ and $t^{n+1}$, exact 3D swept volumes $\delta V_{i,f}$ with skew-symmetric conservative volume-rate reconciliation across topological flips so $V_i^{n+1} - V_i^n = \sum_{f\in\partial V_i}\delta V_{i,f}$ holds to $< 10^{-13}$, plus CPU + CUDA credibility tests (`test/credibility/`) verifying $< 10^{-13}$ GCL residual and uniform free-stream preservation under arbitrary 3D generator motion and a moving sphere SDF.
