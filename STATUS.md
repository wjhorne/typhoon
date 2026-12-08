# typhoon Status

## Active Milestone
- **M1 (3D On-Device Convex Polyhedron Half-Space Clipper & Exact Metrics):** Ready to start.

## Locked Architectural Decisions
- Pure Julia first, **on-device GPU-native from Day 1** via `KernelAbstractions.jl` + `CUDA.jl` (every kernel runs identically on `CPU()` and `CUDABackend()`). C++/Kokkos shims deferred until profiling warrants them.
- **Strictly 3D** everywhere; 1D/2D benchmarks are thin extruded 3D slabs with periodic/slip portal planes.
- Containerized with OCI `Containerfile` (CUDA 12.6.3 + Julia 1.11.9 + OpenMPI 4.1.6 + Parallel HDF5 1.14.5), portable across Docker Desktop (WSL2) and Podman; driven via `make` / `./scripts/typhoon`.
- Precision & indexing: `Float64` coordinates/metrics/state, `Int32` local cell/face CSR indices, `UInt64` global generator IDs & Morton keys.

## Completed Milestones
- [x] **M0** — Container, `Project.toml`, `Makefile`, `./scripts/typhoon`, distilled `docs/specs/`, CPU + CUDA smoke tests passing
- [ ] **M1** — 3D on-device convex polyhedron half-space clipper & exact cell/face metrics
- [ ] **M2** — 3D spatial neighbor query, Voronoi + SDF + portal clipping, CSR face graph, Lloyd regularization
- [ ] **M3** — Moving 3D Voronoi & exact 3D swept-volume GCL (incl. face-flip reconciliation)
- [ ] **M4** — Moving-frame explicit FV (HLLC-LM/AUSM+-up), polyhedral gradients/limiters, viscous flux, 3-primitive BCs, VTKHDF I/O
- [ ] **M5** — Face-blended IMEX Helmholtz (`θ_f`), enthalpy-weighted SPD operator, Robin open BC, PCG
- [ ] **M6** — Self-growing active-set (bootstrap collar, virtual-ambient frontier, guard-band spawning, Morton dedup, hysteresis pruning)
- [ ] **M7** — `MPI.jl` distribution, WALE + local algebraic WMLES, 6-DOF coupling, profiling gate

## Verified Invariants
- **M0 Environment (`make check-env`, `make test-unit`):** Julia 1.11.9, `CUDABackend` (`NVIDIA GeForce RTX 4080`), OpenMPI 4.1.6, `HDF5.has_parallel() == true`; `KernelAbstractions` smoke test passes on both `CPU()` and `CUDABackend()` (`2/2` in 12.9s).

## Exact Next Task
1. Start a fresh chat for **M1**: read `STATUS.md` and `docs/specs/01-geometry.md`.
2. Implement the GPU-safe, zero-allocation 3D convex polyhedron half-space clipper and exact cell/face metrics in `src/geometry/`, with unit tests verifying $< 10^{-14}$ analytical volume/area on cube, tetrahedron, truncated octahedron, and random half-space cuts on both `CPU()` and `CUDABackend()`.
