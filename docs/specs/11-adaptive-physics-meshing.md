# 11 — Physics-Driven Adaptive Voronoi Meshing & Anisotropic Wall Layers

## 1. Objective

Replace geometry-only wall-distance spacing (`target_spacing_for_phi`) in `typhoon` with a **coherent, `L_ref`-free, physics- and discretization-driven adaptive Voronoi mesh engine** running identically on `CPU()` and `CUDABackend()` (`CUDA.allowscalar(false)`):

- **Existence vs. resolution:** Mesh exists only where flow deviates from a known base flow $\mathbf{U}_{\text{base}}(\mathbf{x}, t)$ (plus solid-body collars), allowing genuinely detached physical regions (e.g. developing dual-wall channel BLs, separated bodies, detached vortices) while eliminating floating dust cells, dangling whiskers, and internal pinholes.
- **Zero-tuning = DNS, default preset = WMLES:** Every physical requirement is expressed as a **strict upper bound** on local spacing so parameters can never conflict. Turning off modeling recovers DNS; default settings enable wall-modeled LES (WMLES) with shock capturing, coherent wake-vortex resolution, and smooth downstream wake truncation.
- **Anisotropic wall layers:** Column-aligned iso-SDF extrusion along $\nabla \phi$ produces orthogonal high-aspect-ratio prismatic Voronoi cells using the existing unmodified Euclidean Voronoi clipper (Julia & Kokkos), $O(1)$-conditioned $1/d^2$ WLSQ gradients, and automatic heavy-edge AMG semi-coarsening.
- **Bounded memory without crashes:** Default `max_cells = 3_000_000` per rank (H100 / multi-GPU target) is enforced smoothly via continuous metric rescaling paired with **priority-ranked conservative generator recycling** — never erroring out on budget saturation.

---

## 2. User Parameter Surface (`ResolutionConfig`)

Internal numerical invariants stay out of the primary user API (`gradation_rate = 0.12`, `guard_hops = 2`, split/coarsen deadband `[0.6, 1.35]`, `recycle_gain_margin = 2.2`, `N_min = 8` in 3D / `4` in 2D slab, `AR_max = 16`).

| Field | Role | `ResolutionConfig(:dns)` | `ResolutionConfig()` (WMLES Default) |
|---|---|---|---|
| `base_flow_tol` | Dimensionless base-flow deviation for mesh existence & smooth-wave accuracy | `1e-4` | `1e-3` |
| `wall_model` | `false`: resolve $\ell_\nu$ ($y_1^+ \le 1$, no-slip). `true`: `AlgebraicWMLESWallBC`, lift $\ell_\nu$ | `false` | `true` |
| `bl_cells` | Minimum cells across local BL thickness $\delta$ (and wall curvature floor $R_w$) | `32` | `12` |
| `shock_capturing` | `false`: resolve viscous shock thickness $\delta_{\text{shock}}$. `true`: lift $\delta_{\text{shock}}$, rely on HLLC-LM | `false` | `true` |
| `feature_cells` | Cells across vortex cores ($r_c$), shear layers, curved shocks ($R_{\text{shock}}$), and entropy layers ($\ell_s$) | `16` | `8` |
| `wake_decay` | Dimensionless $\phi / r_c$ downstream wake relaxation (`0.0` = untruncated) | `0.0` | `0.015` |
| `sgs_model` | `false`: `NoTurbulenceModel`, enforce $h \le 2\eta$. `true`: `WALESGSModel`, lift $\eta$ | `false` | `true` |
| `max_cells` | Per-rank cell cap enforced via metric scaling + conservative generator recycling | `3_000_000` | `3_000_000` |

### Strict Precedence (Zero Conflicts)
1. **Physics upper bounds:** $h_{\text{raw}, i} = \min_k h_{\text{rule}, k}(i)$ (strictest active requirement wins; modeling toggles simply lift microscopic DNS bounds).
2. **Hard clamp:** $h_{\text{clamped}, i} = \operatorname{clamp}(h_{\text{raw}, i},\; h_{\min},\; h_{\max})$.
3. **Continuous `max_cells` budget scaling:** Compute $N_{\text{pred}} = \sum_i V_i / V_i^*$. If $N_{\text{pred}} > \text{max\_cells}$, rescale all targets by $s_{\text{budget}} = (N_{\text{pred}} / \text{max\_cells})^{1/d}$ ($d \in \{2, 3\}$).
4. **CSR Lipschitz gradation:** Parallel Bellman–Ford sweeps $h_i^* \leftarrow \min(h_i^*, \min_{j \in \mathcal{N}(i)} (h_j^* + \gamma d_{ij}))$ (preserves $h_{\min}$ and never relaxes any physics bound) plus asymmetric temporal smoothing (refine immediately, coarsen slowly).

---

## 3. Local `L_ref`-Free Observables

- **Existence sensor $S_i$:**
  $$S_i = \max\!\left(\frac{|p_i - p_b|}{p_b},\; \frac{|p_i - p_b|}{\rho_b U_{\text{scale}}^2},\; \frac{\|\mathbf{u}_i - \mathbf{u}_b\|}{U_{\text{scale}}},\; \frac{\|\boldsymbol{\omega}_i - \boldsymbol{\omega}_b\|\,h_i}{U_{\text{scale}}},\; \frac{|s_i - s_b|}{c_p},\; \frac{|\rho_i - \rho_b|}{\rho_b}\right)$$
  with $U_{\text{scale}} = \max(\|\mathbf{u}_b\|, \max \|\mathbf{v}_{\text{body}}\|, \max_i \|\mathbf{u}_i - \mathbf{u}_b\|)$ (falling back to $c_b$ for pure acoustics).
- **Walls & BLs:** SDF $\phi$, wall curvature radius $R_w = 1/\kappa_w$, viscous length $\ell_\nu = \nu_w / u_\tau$, and local BL thickness $\delta$ via inward CSR propagation along $\nabla \phi$ of $\max \phi$ over wall-connected rotational cells. Anisotropic wall targets $(\Delta n^*, \Delta t^*)$ obey the curvature sagitta guard $\Delta t \le \sqrt{4 R_w \Delta n}$ and $AR \le AR_{\max}$.
- **Shocks & entropy layers:** Compressive Ducros $\psi_{\text{shock}}$, viscous shock thickness $\delta_{\text{shock}} = \mu / (\rho \Delta u_n)$, shock curvature $R_{\text{shock}} = 1 / \|\nabla \cdot \hat{\mathbf{n}}_p\|$, and entropy/contact gradient scale $\ell_s = c_p / \|\nabla s\|$.
- **Wake vortices & shear layers:** Galilean-invariant $Q = \frac{1}{2}(\|\boldsymbol{\Omega}\|^2 - \|\mathbf{S}\|^2) > 0$ and 1-ring WLSQ gradient-jump Hessian length $r_c \sim \|\nabla \mathbf{u}\| / \|\nabla^2 \mathbf{u}\|$, relaxed downstream via $h_{\text{wake}} = (r_c / N_f)(1 + \alpha_{\text{wake}} \phi / r_c)$ when `isfinite(phi)` (disabled for `EmptySDF()`).
- **Bulk turbulence:** Scale-consistent dissipation $\varepsilon = 2(\nu + \nu_t) S_{ij} S_{ij} \implies \eta = (\nu^3 / \varepsilon)^{1/4}$.
- **Smooth-wave catch-all:** 2nd-order Hessian truncation error $e_i = h_i^2 \|\nabla^2 q_i\| / q_{\text{scale}}$.

---

## 4. Multi-Phase Execution Plan (One Phase per Session, `/compact` Between Phases)

> **Session protocol:** At the start of each phase, read only `STATUS.md`, this spec (`docs/specs/11-adaptive-physics-meshing.md`), and the phase's target files. Close each phase with passing CPU + GPU unit/credibility gates, update `STATUS.md`, commit, and `/compact` (or start fresh) before the next phase.

### Phase 0 — Local Kokkos Rebuild & Baseline Sync *(Pre-flight, ~5 min)*
- **Actions:**
  - Rebuild stale `ext/kokkos_clipper/build/libtyphoon_kokkos.so` (`./scripts/typhoon build-kokkos`) so local binaries include `a9b1a94` (`SDF_KIND_ROUNDED_PLATE`, `face_wall_source`, unified LBVH clipping).
  - Run targeted sanity tests: `test_m10_lbvh.jl`, `test_m11_kokkos_clipper.jl`, `test_rotating_wall_kinematics.jl`, `test_gresho_low_mach_imex.jl`.
- **Exit gate:** All 4 suites pass on CPU + GPU with `libtyphoon_kokkos.so` active.

### Phase 1 — `ResolutionConfig`, `L_ref`-Free Sensors & Gradated Metric Field
- **Target files:** `src/geometry/resolution.jl` (new), `src/Typhoon.jl`, `test/unit/test_m13_resolution_metric.jl` (new).
- **Deliverables:**
  - `ResolutionConfig` (`:dns` / `:wmles` presets, `max_cells = 3_000_000`) and device SoA `ResolutionField` (`sensor_S`, `delta_bl`, `h_target`, `dn_target`, `dt_target`, `h_prev`, `budget_scale`).
  - On-device `L_ref`-free existence sensor `compute_existence_sensor!`.
  - On-device local length-scale kernels: wall curvature $R_w$, CSR wall-normal BL height $\delta$, $\ell_\nu$, $\delta_{\text{shock}}$, $R_{\text{shock}}$, $\ell_s$, 1-ring WLSQ gradient-jump Hessian $r_c$, Kolmogorov $\eta$, and smooth-wave error scale.
  - Upper-bound combination, `[h_min, h_max]` clamp, continuous `max_cells` scaling (`s_budget`), CSR Bellman–Ford Lipschitz gradation, and asymmetric temporal hysteresis.
- **Exit gate (`test/unit/test_m13_resolution_metric.jl`, CPU + GPU, `CUDA.allowscalar(false)`):**
  - Exact analytical scale recovery: Lamb–Oseen vortex $r_c$, log-law/Blasius $\delta$ & $\ell_\nu$, curved shock $R_{\text{shock}}$ & $\ell_s$, Kolmogorov $\eta$.
  - Strict scale-invariance under $100\times$ geometric rescaling (proving zero `L_ref` dependence).
  - Exact monotonicity from `:dns` $\to$ `:wmles`, Lipschitz bound $|h_i^* - h_j^*| \le \gamma d_{ij} + 10^{-12}$, and exact `max_cells` rescaling ($N_{\text{pred}}(s_{\text{budget}} h^*) \le \text{max\_cells}$).

### Phase 2 — Coherent Multi-Component Topology & Conservative Generator Recycling
- **Target files:** `src/geometry/active_set.jl`, `test/unit/test_m13_topology_recycle.jl` (new).
- **Deliverables:**
  - CSR morphological closing (eliminates internal pinholes without bridging wide physical gaps like developing channel cores).
  - Dangling-cell cleanup ($\le 1$ interior neighbor outside wall collars) and wall-detached debris culling (removes components with zero core-perturbed cells or $< N_{\min}$ cells while preserving developing dual-wall BLs, multi-body collars, and coherent detached vortices/pulses).
  - **Priority-ranked conservative generator recycling** when `N_cur + N_want > max_cells`:
    1. Harvest up to $K$ 2-hop independent non-collar, non-bridge donors ranked by lowest $\rho_{\text{need}, j} = h_j / h_j^*$ (quiescent/far-wake frontier first, then most over-resolved interior).
    2. Conservatively merge donors into local Voronoi neighbors (`< 1e-13`).
    3. Fund Tier-1 mandatory frontier spawns first, then Tier-2 highest-$\rho_{\text{need}}$ splits, enforcing gain margin ($\rho_i / \rho_j > 2.2$) and split cooldown to prevent thrashing; never error on cap (`n_recycled`, `budget_scale` reported in `ActiveSetAdaptStats`).
- **Exit gate (`test/unit/test_m13_topology_recycle.jl`, CPU + GPU):**
  - Developing dual-wall channel maintains physical core gap then welds cleanly with zero slivers.
  - Detached vortex ring survives intact; 1–3 cell floating debris and 1-cell whiskers are eliminated.
  - Hard-cap recycling stress test (`max_cells` tightly saturated): `N <= max_cells` always, `< 1e-13` mass/momentum/energy conservation, zero thrashing cycles, advancing frontier never stalls.

### Phase 3 — Conservative Interior Cell Splitting, $h^*$-Driven Coarsening & Metric-Weighted Motion
- **Target files:** `src/geometry/active_set.jl`, `src/geometry/voronoi.jl`, `test/unit/test_m13_interior_adapt.jl` (new), `test/credibility/test_adaptive_physics_meshing.jl` (new).
- **Deliverables:**
  - **2-hop independent conservative interior cell splitting** when $h_i > 1.5\, h_i^*$: replace generator $i$ with symmetric child pair $\mathbf{x}_{c,i} \pm \delta \hat{\mathbf{e}}$ aligned with principal refinement direction (longest cell axis / $\nabla p$ / Hessian eigenvector), remapping state via limited WLSQ linear reconstruction + exact local 1-ring conservative volume correction (`< 1e-13` conservation, strict density/pressure positivity, zero ambient mixing).
  - Upgrade 2-hop `cull_sliver_cells!` to $h^*$-driven interior coarsening ($h_i < 0.6\, h_i^*$ with cooldown hysteresis).
  - Metric-weighted Lloyd drift biasing generators smoothly toward finer $h^*$.
- **Exit gate (CPU + GPU, `CUDA.allowscalar(false)`):**
  - Unit (`test_m13_interior_adapt.jl`): `< 1e-13` split/merge conservation, `< 1e-13` free-stream preservation during interior splitting, positivity preservation across strong density/pressure jumps, zero split/merge oscillation.
  - Credibility (`test_adaptive_physics_meshing.jl`):
    1. *Coherent wake vortex gate:* vortex core auto-refines to `feature_cells`, holds circulation/peak vorticity significantly longer than unadapted/far-coarsened mesh, and responds monotonically to `wake_decay`.
    2. *Curved bow-shock & entropy-layer gate:* Mach 2.5 blunt body automatically refines bow shock and post-shock entropy layer without hardcoded refinement boxes.
    3. *Developing channel dual-BL gate:* two detached wall collars grow smoothly and weld downstream.

### Phase 4 — Anisotropic Wall Layers & Geometry-Agnostic Bootstrap
- **Target files:** `src/geometry/wall_layers.jl` (new), `src/geometry/active_set.jl`, `src/geometry/moving_voronoi.jl`, `test/unit/test_m13_anisotropic_walls.jl` (new), `test/credibility/test_anisotropic_wall_bl.jl` (new).
- **Deliverables:**
  - General SDF iso-surface Poisson-disk seeder (works for all `AbstractFluidSDF`, including `RoundedPlateObstacleSDF`, `CapsuleObstacleSDF`, `CompositeSDF`) + column-aligned extrusion along $\nabla \phi$ with geometric normal growth until $\Delta n_m \approx \Delta t$.
  - Curvature sagitta guard $\Delta t \le \sqrt{4 R_w \Delta n}$ and $AR \le AR_{\max}$ (`16`).
  - Tangential-only Lloyd relaxation $(\mathbf{I} - \hat{\mathbf{n}}_w \hat{\mathbf{n}}_w^T)$ and body-rigid wall-layer advection blending smoothly into quasi-Lagrangian outer motion.
  - Directional wall refinement/coarsening: normal sheet insertion/merging along $\hat{\mathbf{n}}_w$ and tangential column splitting.
- **Exit gate (CPU + GPU, `CUDA.allowscalar(false)`):**
  - Unit (`test_m13_anisotropic_walls.jl`): $AR = 8\text{–}16$ prismatic Voronoi watertightness (`< 1e-12`), `< 1e-13` moving-wall GCL, `< 1e-12` WLSQ linear recovery, and AMG iteration count stability on stretched wall layers (both Julia and Kokkos clippers).
  - Credibility (`test_anisotropic_wall_bl.jl`): turbulent channel / curved-body comparison showing `ResolutionConfig(:dns)` automatically resolving $y_1^+ \le 1$ with anisotropic wall cells and `ResolutionConfig()` (WMLES) resolving $\delta / 12$ with `AlgebraicWMLESWallBC`, matching skin friction $C_f$ within target tolerances.

### Phase 5 — Case Deck Integration, Full Regression & Distributed Readiness
- **Target files:** `src/io/case_deck.jl`, `test/unit/test_m8_case_deck.jl`, `STATUS.md`.
- **Deliverables:**
  - Expose `[resolution]` TOML block (`preset = "wmles" | "dns"`, plus the 8 orthogonal knobs; backward-compatible with legacy `[active_set]`).
  - Wire clean MPI reduction hook for global $N_{\text{pred}}$ / $s_{\text{budget}}$ and per-rank recycling readiness for the subsequent distributed active-set / SFC load-balancing milestone.
  - Full `make test-unit` and `make test-cred` pass on CPU + GPU; update `STATUS.md`.
