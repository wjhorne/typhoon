# M12 Specification: Pure-Julia Distributed GPU Aggregation AMG Preconditioner & Fused Flexible PCG

## 1. Objective

Eliminate the $O(N^{2/3})$ Jacobi-PCG iteration growth on moving-mesh 3D GCL Poisson solves (`325–383` iterations at 1M cells; projected `1,000–3,000+` at 50M cells) and stiff low-Mach / high-grading IMEX Helmholtz solves while keeping `typhoon` **100% pure Julia + `MPI.jl`** (zero C++ for solvers, zero MPI across FFI, identical on-device kernels on `CPU()` and `CUDABackend()` with `CUDA.allowscalar(false)`).

Target convergence: **`~8–18` AMG-PCG iterations** (mesh-size independent) for both singular zero-mean 3D GCL graph Laplacians and strictly SPD IMEX Helmholtz systems across single-GPU and multi-rank MPI runs, preserving `< 1e-12` GCL residuals, `< 1e-11` multi-rank parity, and `< 1e-13` global conservation.

---

## 2. Linear Operators Covered

Both linear solves in `typhoon` share the symmetric M-matrix graph-Laplacian structure:
$$(A x)_i = d_i x_i - \sum_{j \in \mathcal{N}(i)} w_{ij} x_j, \qquad w_{ij} = w_{ji} \ge 0, \qquad m_i = d_i - \sum_{j \in \mathcal{N}(i)} w_{ij} \ge 0.$$

1. **Moving-Voronoi GCL Poisson (`src/geometry/moving_voronoi.jl`, `src/distributed/mpi_domain.jl`):**
   - Edge weights $w_f = A_f / d_f$ on interior/periodic faces.
   - Enclosed domains (`zero_mean = true`): $m_i = 0$ everywhere; constant nullspace $\mathbf{1}$ on active rows (`diag[i] > 0`).
   - Unbounded active-set domains (`has_ambient_frontier && n_open_faces > 0`, `zero_mean = false`): $m_i > 0$ on open-frontier cells; strictly SPD even across disconnected components.
2. **Unified Face-Blended IMEX Helmholtz (`src/physics/imex.jl`, `src/distributed/mpi_domain.jl`):**
   - Strictly SPD everywhere with $m_i \ge V_i / ((\gamma - 1)\Delta t^2) > 0$, plus Robin open-BC diagonal terms on `FACE_OPEN` and characteristic wall faces.
   - Shock regions ($\theta_f = 0$) have $w_{ij} = 0$, making rows strictly diagonal and automatically decoupled from coarse levels.

---

## 3. Architecture (`src/solvers/amg.jl`, `src/solvers/pcg.jl`)

### 3.1 Fused Flexible PCG (`src/solvers/pcg.jl`)
- Extend `solve_pcg!` and `solve_distributed_pcg!` with optional `preconditioner = nothing` and `flexible::Bool = false` while maintaining 100% backward compatibility.
- **Notay `FCG(1)` direction orthogonalization** (`flexible = true`):
  $$p_k = z_k - \frac{\langle z_k, A p_{k-1} \rangle}{\langle p_{k-1}, A p_{k-1} \rangle} p_{k-1},$$
  which reduces algebraically to standard PCG for linear SPD preconditioners and remains exact without breakdown for nonlinear K-cycle AMG.
- **Fused reductions:** Combine `(r·r, r·z, z·ap_prev, sum(z), sum(r))` into a single GPU reduction + single `MPI.Allreduce` per iteration (cutting global synchronizations from 3–4 down to 2 per iteration, including exact zero-mean projection on singular Laplacians without an extra `Allreduce`).

### 3.2 Pure-Julia GPU Unsmoothed Aggregation AMG (`src/solvers/amg.jl`)
- **Level matrix (`AMGLevelMatrix`):** Compact off-diagonal CSR `(row_ptr, col_idx, edge_weight)` + `(diag, diag_excess)` where `row_ptr` spans owned rows `1:n_owned` and `col_idx` indexes `1:n_total` (`n_owned + n_halo`).
- **GPU-parallel heavy-edge pairwise matching:**
  - Strictly rank-local aggregation on owned vertices `1:n_owned` (zero cross-rank matching conflicts, zero 2-hop halos).
  - Rows with $m_i \ge 10 \sum_j w_{ij}$ (strongly diagonally dominant shock cells) are dropped from coarse levels (`agg_id[i] = 0`); their incident off-diagonal weights fold into coarse `diag_excess` so $A_c = P^T A P$ remains algebraically exact.
  - Symmetric strength-of-connection filter ($w_{ij} \ge \theta_{\text{str}} w_{\max}(i)$) with deterministic symmetric edge-hash tie-breaking (`edge_hash(min(i,j), max(i,j))`) for high-efficiency handshakes even on uniform lattices.
  - Configurable multi-pass pairwise matching (`aggr_passes = 2` double-pairwise $\to \sim 4\times$ coarsening, or `aggr_passes = 3` triple-pairwise $\to \sim 6\text{–}8\times$ coarsening) plus singleton absorption into strongly coupled neighbors.
- **Exact atomic-free Galerkin assembly $A_c = P^T A P$:**
  - Piecewise-constant boolean prolongation $P$ represented by `agg_id[1:n_total]` and sorted inverse CSR `(agg_ptr, agg_members)`.
  - Inter-aggregate fine edges are mapped to `(UInt64(I) << 32) | UInt64(J)`, sorted on-device (`sortperm`), and segmented-reduced with zero atomics and zero floating-point cancellation.
  - Preserves exact symmetry, M-matrix structure, SPD property, and exact constant nullspace ($m_i = 0 \implies m_I = 0$).
- **Smoothers:**
  - Atomic-free degree-2 Chebyshev polynomial smoother (pre-smooth $(\omega_1, \omega_2)$ costing only 1 SpMV from $x=0$; symmetric post-smooth $(\omega_2, \omega_1)$) exploiting the exact Gershgorin bound $\lambda_{\max}(D^{-1} A) \le 2.0$ for symmetric M-matrices, with optional l1/damped-Jacobi mode.
- **Cycle (`:kcycle` and `:vcycle`):**
  - Default `:kcycle` (Notay AGMG 2-step Krylov coarse acceleration with fused 2- and 3-scalar reductions), yielding $N$-independent `~8–16` outer `FCG(1)` iterations; `:vcycle` also available for linear-preconditioner testing.
- **Distributed Coarse Hierarchy & Agglomeration (`MPI.jl`):**
  - Exchange global coarse aggregate IDs across the fine `DistributedHaloMap` via a lightweight `Int64` halo exchange to build the exact coarse `DistributedHaloMap` with persistent `HaloCommBuffers`.
  - Once `global_n_coarse <= agglomerate_threshold` (default `2048`), gather the tiny coarse CSR matrix via `MPI.Allgatherv` and run all remaining coarse levels locally on every rank (zero inter-rank MPI inside tiny coarse levels).
  - At the coarsest level (`n <= coarse_direct_threshold`, default `256`), solve via dense Cholesky (adding $\frac{\bar{d}}{n_c} \mathbf{1}\mathbf{1}^T$ when `zero_mean = true` to invert the exact orthogonal complement, with regularized fallback for disconnected components).

---

## 4. Solver Dispatch & TOML Configuration

- Add `preconditioner::Symbol = :auto` (`:auto | :amg | :jacobi`) to:
  - `reconcile_moving_voronoi_step`, `build_moving_voronoi_step`, `build_distributed_moving_voronoi_step`
  - `IMEXConfig` (reusing the assembled AMG hierarchy across Picard sub-iterations)
  - `SolverSpec` and `[solver]` TOML schema (`preconditioner = "auto" | "jacobi" | "amg"`)
- `:auto` policy:
  - GCL Poisson: `:amg` when global $N \ge 2048$, `:jacobi` below.
  - IMEX Helmholtz: `:amg` when `max_theta > 0` and global $N \ge 2048$ and (`max_cfl_a > 4.0` or $N \ge 16384$); `:jacobi` otherwise.

---

## 5. Verification Gates

1. **Unit tests (`test/unit/test_m12_amg.jl`, CPU + RTX 4080 with `CUDA.allowscalar(false)`):**
   - Fused PCG & `FCG(1)` exact parity against Jacobi-PCG on SPD and singular zero-mean systems.
   - Heavy-edge pairwise aggregation determinism (CPU == GPU), exact Galerkin $A_c = P^T A P$ algebraic identity (`< 1e-13`), M-matrix/nullspace preservation, and diagonal-row dropping on shock-masked IMEX operators.
   - AMG V-cycle & K-cycle SPD/convergence on periodic boxes, closed boxes, unbounded `FACE_OPEN` active-set domains, disconnected components, and 50:1 graded meshes.
   - TOML `solver.preconditioner` validation (`"auto"`, `"amg"`, `"jacobi"`, and invalid rejection).
2. **Credibility scaling gates (`test/credibility/test_m12_amg_scaling.jl`, CPU + RTX 4080 + 4-Rank MPI):**
   - **Mesh-independent GCL gate:** $16^3 \to 32^3 \to 64^3 \to 100^3$ (`1,000,000` cells) singular 3D moving-Voronoi GCL solves stay within `≤ 18` AMG-PCG iterations (`rtol = 1e-12`, `GCL < 1e-12`, free-stream `< 1e-11`, peak VRAM `< 8 GB` above the pre-build device baseline), dramatically cutting the 1M-cell moving-step solve time vs Jacobi (`383` iters).
   - **Stiff low-Mach & 50:1 graded IMEX gate:** `Ma = 0.01` (`CFL_a > 100`) 3D TGV and 50:1 graded 3D sphere active-set IMEX solves converge in `≤ 18` AMG-PCG iterations with `< 1e-11` parity vs Jacobi-PCG and `< 1e-13` conservation.
   - **4-rank MPI parity gate:** Distributed AMG-PCG on moving GCL and high-`CFL_a` IMEX matches 1-rank solution to `< 1e-11` and preserves `< 1e-12` GCL & `< 1e-13` global conservation on both CPU and GPU.
