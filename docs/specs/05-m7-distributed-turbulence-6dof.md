# 05 — M7 Specification: Distributed `MPI.jl`, WALE SGS, Local Algebraic WMLES, 6-DOF Coupling & GPU Profiling Gate

Source of truth distilled from the `typhoon` Architecture Specification (Sections 3, 4, 5, 6, 7) and adapted for pure-Julia on-device execution (`KernelAbstractions.jl` + `CUDA.jl` + `MPI.jl` + parallel `HDF5.jl`).

## 1. Bulk Turbulence: WALE Subfilter-Scale Model
- **Location:** `src/physics/turbulence.jl`
- **Formulation (Nicoud & Ducros 1999):**
  Uses only the local cell velocity-gradient tensor $g_{ij} = \partial u_i / \partial x_j$ already computed by `compute_wlsq_gradients!` and the isotropic Voronoi cell filter width $\Delta_i = V_i^{1/3}$:
  - Strain rate tensor: $S_{ij} = \frac{1}{2}(g_{ij} + g_{ji})$, $S^2 = \sum_{i,j} S_{ij} S_{ij}$.
  - Squared velocity-gradient tensor: $g_{ij}^2 = \sum_k g_{ik} g_{kj}$.
  - Traceless symmetric part of $g^2$: $S_{ij}^d = \frac{1}{2}(g_{ij}^2 + g_{ji}^2) - \frac{1}{3}\delta_{ij} \sum_k g_{kk}^2$, $(S^d)^2 = \sum_{i,j} S_{ij}^d S_{ij}^d$.
  - Eddy viscosity & turbulent thermal conductivity:
    $$\nu_{t,i} = (C_w \Delta_i)^2 \frac{((S^d)^2)^{3/2}}{(S^2)^{5/2} + ((S^d)^2)^{5/4} + \varepsilon_{\text{wale}}}, \qquad \mu_{t,i} = \rho_i \nu_{t,i}, \qquad \kappa_{t,i} = \frac{\mu_{t,i} c_p}{\mathrm{Pr}_t}$$
  - Defaults: $C_w = 0.325$, $\mathrm{Pr}_t = 0.85$, $\varepsilon_{\text{wale}} = 10^{-30}$.
- **Invariants:**
  - Strictly non-negative ($\mu_t \ge 0$) without clipping.
  - Identically zero ($\mu_t = 0$) in pure laminar shear ($g_{12} \ne 0$ only) and solid-body rotation.
  - Proper $O(y^3)$ asymptotic decay approaching a solid wall.
  - Zero extra halo exchanges (computed purely from local `PrimitiveGradients` + `volume`).
- **Flux & CFL Integration:**
  - Interior/periodic faces use $\mu_f = \mu + \frac{1}{2}(\mu_{t,o} + \mu_{t,nb})$ and $\kappa_f = \kappa + \frac{1}{2}(\kappa_{t,o} + \kappa_{t,nb})$ inside `newtonian_viscous_flux`.
  - Both `compute_explicit_dt` and `compute_imex_dt` add per-cell $\mu_{\text{eff},i} = \mu \max(4/3, \gamma/\mathrm{Pr}) + \mu_{t,i} \max(4/3, \gamma/\mathrm{Pr}_t)$.

## 2. Strictly Local First-Cell Algebraic Wall Model (WMLES)
- **Location:** `src/physics/turbulence.jl`, integrated into `src/physics/boundary.jl` and `src/physics/fluxes.jl`.
- **Wall-Normal Geometry & Moving-Wall Frame:**
  - Every `FACE_SOLID_WALL` face has fluid-outward unit normal $\mathbf{n}_f$ (pointing fluid $\to$ solid), face centroid $\mathbf{x}_f$, owning cell centroid $\mathbf{x}_{c,o}$, wall distance $y_w = \max((\mathbf{x}_f - \mathbf{x}_{c,o})\cdot \mathbf{n}_f, 10^{-12} d_f)$, and moving-wall velocity $\mathbf{u}_{\text{wall}}(\mathbf{x}_f)$ (exact GCL normal velocity $w_n$ plus rigid-body/prescribed tangential velocity).
  - Tangential relative velocity: $\mathbf{u}_{\text{rel}} = \tilde{\mathbf{u}}_o - \mathbf{u}_{\text{wall}}$, $\mathbf{u}_\parallel = \mathbf{u}_{\text{rel}} - (\mathbf{u}_{\text{rel}} \cdot \mathbf{n}_f)\mathbf{n}_f$, $U_\parallel = \|\mathbf{u}_\parallel\|$, unit tangent $\hat{\mathbf{t}} = \mathbf{u}_\parallel / U_\parallel$.
- **Yang-Style Exponential Temporal Filter (`WMLESFilterState`):**
  - Strictly cell-local device arrays $(\bar{\rho}, \bar{u}, \bar{v}, \bar{w}, \bar{T})$ updated each time step with:
    $$\bar{\psi}^{n+1} = (1 - \epsilon_f)\bar{\psi}^n + \epsilon_f \psi^{n+1}, \qquad \epsilon_f = \frac{\Delta t / T_f}{1 + \Delta t / T_f}$$
  - Setting `T_filter == 0.0` uses instantaneous cell state (useful for unit tests and steady laminar checks); positive `T_filter` suppresses log-layer mismatch on coarse turbulent wall cells without multi-ring stencil lookups.
- **Compressible Spalding / van Driest Algebraic Law (`solve_spalding_utau`):**
  - Spalding's unified law of the wall ($\kappa = 0.41$, $B = 5.2$):
    $$f(u^+) = u^+ + e^{-\kappa B}\left(e^{\kappa u^+} - 1 - \kappa u^+ - \frac{1}{2}(\kappa u^+)^2 - \frac{1}{6}(\kappa u^+)^3\right) - \frac{\mathrm{Re}_y}{u^+} = 0$$
    where $\mathrm{Re}_y = \rho_w U_{\text{vd}} y_w / \mu_w$ and $u^+ = U_{\text{vd}} / u_\tau$.
  - Solved on-device via safeguarded Newton-Raphson to relative tolerance $10^{-10}$ (max 40 iterations, exact viscous sublayer asymptote $u^+ \to \sqrt{\mathrm{Re}_y}$ as $\mathrm{Re}_y \to 0$).
  - Compressible Crocco-Busemann / van Driest transformation:
    - Recovery temperature $T_r = \bar{T}_o + r \frac{U_\parallel^2}{2 c_p}$ with $r = \mathrm{Pr}^{1/3}$.
    - Adiabatic wall: $T_w = T_r$, $q_w = 0$.
    - Isothermal wall: $T_w = T_{\text{wall}}$, wall density $\rho_w = \bar{p}_o / (R_{\text{gas}} T_w)$, modified Reynolds analogy wall heat flux $q_w = -\frac{\tau_w}{\max(U_\parallel, 10^{-12})} \frac{c_p}{\mathrm{Pr}_t} (T_w - T_r)$ (blending smoothly to laminar $-\kappa (T_w - \bar{T}_o) / y_w$ when $y^+ < 11$).
    - Van Driest effective velocity $U_{\text{vd}}$ accounts for wall-to-cell density variation $\rho(T)$ and smoothly recovers $U_{\text{vd}} = U_\parallel$ in the constant-density limit.
- **Conservative Wall Flux Injection:**
  - Outward momentum flux leaving the fluid cell across `FACE_SOLID_WALL` is $+\tau_w \hat{\mathbf{t}}$ (matching Newton's 3rd law and `fluxes.jl` sign convention).
  - Outward total-energy flux is $\tau_w (\hat{\mathbf{t}} \cdot \mathbf{u}_{\text{wall}}) + q_w$ (viscous work by moving wall plus heat flux out of fluid into solid).

## 3. 6-DOF Quaternion Rigid-Body Coupling & Rotating SDFs
- **Location:** `src/physics/rigid_body.jl` + rotating SDF extensions in `src/geometry/sdf.jl` and `src/geometry/moving_voronoi.jl`.
- **GPU-Compatible (`isbits`) Rigid-Body SDF Primitives:**
  - `Quaternion64(w, x, y, z)`: unit quaternion algebra (composition, conjugation, vector rotation, SLERP, exponential map).
  - `CapsuleObstacleSDF(half_length, radius)`: smooth axisymmetric body centered at the origin along local $x$-axis with exact analytical $\phi(\mathbf{x})$ and unit gradient everywhere, producing non-zero pitching torque at angle of attack.
  - `RoundedPlateObstacleSDF(half_length, half_width, radius)`: thin flat plate (zero-thickness rectangle in the local $z=0$ plane inflated by `radius`) with exact $\phi$ and unit gradient, used for lifting surfaces such as rotor blades (local $x$ = span, $y$ = chord).
  - `RigidBodySDF{S <: AbstractFluidSDF}(inner, cx, cy, cz, quat)`: rigid-body pose wrapper transforming world coordinates into body-fixed coordinates for `eval_sdf`, `try_mirror_ghost`, and `interpolate_sdf` (linear translation + quaternion SLERP).
- **Aerodynamic Traction Integration (`integrate_wall_forces_and_torques`):**
  - Exact on-device reduction over `FACE_SOLID_WALL` faces:
    $$\mathbf{F} = \sum_{f \in \partial\Omega_{\text{wall}}} \mathbf{F}_{\text{mom},f}, \qquad \mathbf{M} = \sum_{f \in \partial\Omega_{\text{wall}}} (\mathbf{x}_f - \mathbf{x}_{\text{cg}}) \times \mathbf{F}_{\text{mom},f}$$
    where $\mathbf{F}_{\text{mom},f} = (F_{\rho u, f}, F_{\rho v, f}, F_{\rho w, f})$ is the exact area-integrated wall momentum flux (pressure $p_f \mathbf{n}_f A_f$ plus viscous/WMLES shear traction $\boldsymbol{\tau}_{w,f} A_f$), guaranteeing exact fluid+body momentum conservation. Supports optional per-body SDF attribution for multi-body close-contact separation and optional `MPI.Comm` reduction.
- **6-DOF Quaternion Integrator (`RigidBody6DOF`, `advance_rigid_body_6dof!`):**
  - Tracks `(mass, inertia_body, pos, vel, quat, omega_body, gravity)` and advances linear velocity/position + Euler's rigid-body rotational equations $I \dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (I \boldsymbol{\omega}) = \boldsymbol{\tau}_{\text{body}}$ using RK4/midpoint with exact quaternion exponential-map rotation updates (preserving $\|\mathbf{q}\| = 1$ to $< 10^{-15}$).
  - Provides `RigidBodyWallBC` (both slip, no-slip, and WMLES variants) supplying exact spatially varying wall velocity $\mathbf{u}_{\text{wall}}(\mathbf{x}_f) = \mathbf{v}_{\text{cg}} + \boldsymbol{\omega}_{\text{world}} \times (\mathbf{x}_f - \mathbf{x}_{\text{cg}})$.

## 4. Strictly Julia-Side `MPI.jl` Distribution & Parallel VTKHDF
- **Location:** `src/distributed/mpi_domain.jl` + `write_vtkhdf_polyhedra_parallel` in `src/io/vtkhdf.jl`.
- **Constraint:** 100% Julia-side (`MPI.jl`). Zero MPI calls across any FFI boundary.
- **Morton SFC Partitioning (`partition_generators_morton`):**
  - Assigns `UInt64` global IDs and 3D Morton keys, sorts globally, and assigns balanced contiguous owned ranges `1:n_owned` per MPI rank.
- **Exact Distributed Voronoi Construction (`build_distributed_voronoi`):**
  - Computes per-rank bounding boxes and exchanges halo generators within `halo_width` across periodic/non-periodic boundaries via `MPI.Alltoallv` / `MPI.Isend`/`MPI.Irecv`.
  - Automatically expands `halo_width` if any owned cell's Voronoi security radius $2 R_{\max}$ exceeds the fetched halo margin, guaranteeing exact geometric equivalence with 1-rank tessellation (`< 1e-13` volume/area parity).
  - Builds Voronoi cells only for owned cells `1:n_owned` against the combined `[owned; ghosts]` site cloud on `CPU()` or `CUDABackend()` using `build_voronoi_cells!(...; n_build = n_owned)`.
  - Deduplicates intra-rank interior faces (`o < nb`) and tags cross-rank interface faces (`o <= n_owned && nb > n_owned`) so every rank evaluates fluxes across its own cross-rank faces identically (exact skew-symmetry via deterministic tie-breaking on global IDs).
- **Halo Exchange & Distributed Solvers:**
  - `exchange_halo!` exchanges 1D scalar device/host arrays across ranks using precomputed `send_indices`/`recv_indices` maps.
  - `solve_distributed_pcg!` wraps `solve_pcg!` semantics with `MPI.Allreduce` dot products and `exchange_halo!` before SpMV.
  - `reconcile_distributed_voronoi_step`, `advance_distributed_explicit_fv_step!`, and `advance_distributed_imex_step!` verify exact multi-rank equivalence against single-rank runs on 2 and 4 MPI ranks.
- **Parallel VTKHDF (`write_vtkhdf_polyhedra_parallel`):**
  - Uses `HDF5.h5open(filepath, "w", comm, MPI.Info())` linked against system parallel `libhdf5` to write a valid multi-partition VTK 9.3+/9.4+ `VTKHDF` `UnstructuredGrid` file with per-rank `NumberOfPoints`, `NumberOfCells`, `NumberOfFaces`, and hyperslab-written topology & `CellData`.

## 5. GPU Profiling Gate & Verification Exit Criteria
- **Profiling Script:** `scripts/profile_m7_gpu.jl` benchmarking 3D Voronoi build, face graph, GCL, WLSQ gradients, WALE + WMLES fluxes, IMEX PCG, and active-set adaptation on RTX 4080.
- **Decision Gates:**
  1. **PCG Escalation Gate:** Check whether PCG exceeds 150–200 iterations or > 30% of step wall time on low-Mach benchmarks.
  2. **C++/Kokkos Geometry Shim Gate:** Measure pure-Julia `KernelAbstractions` Voronoi/clipping throughput (cells/sec and % of step wall time) to decide empirically whether a targeted C++/Kokkos geometry shim is justified.
- **Exit Verification:**
  - WALE zero in laminar shear/rotation, $O(y^3)$ near-wall scaling, positive SGS dissipation.
  - Turbulent channel flow ($Re_\tau = 1000, 5200$) matching log-law $u^+$ and Dean/DNS $C_f$ within 5% on coarse wall cells.
  - 6-DOF quaternion/angular-momentum conservation, smooth hydrodynamic force histories, and close-contact dual-body separation.
  - 1-rank vs 2/4-rank MPI exact Voronoi volume/topology parity, GCL/FV/IMEX solver parity, and parallel VTKHDF readback.
  - All compute kernels verified on both `CPU()` and `CUDABackend()` with `CUDA.allowscalar(false)`.
