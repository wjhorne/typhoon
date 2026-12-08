# 00 — Core Conventions & Design Decisions

Source of truth distilled from the `typhoon` Architecture Specification (Sections 1, 4, 7) and adapted for pure-Julia on-device execution.

## Non-Negotiable Invariants
1. **Strict Discrete Conservation:** Mass, linear momentum, and total energy conserved to machine precision across interior faces, topological flips, and generator merge/cull events.
2. **Discrete GCL:** $\Delta V_i^{n\to n+1} = \sum_{f \in \partial V_i} \delta V_{i,f}$ to $< 10^{-13}$, preserving uniform free-stream states under arbitrary 3D generator motion and boundary deformation.
3. **All-Speed Asymptotic Preserving:** Monotonic high-Mach shock capturing + $O(\mathrm{Ma}^2)$ pressure-consistent low-Mach limit without acoustic-CFL $\Delta t$ throttling.
4. **3D-Only Geometry:** No separate 2D solver code path. 1D/2D tests (Sod, channel, cylinder) are thin extruded 3D slabs using periodic or slip portal planes.

## Data Types & Memory Layout
- **SoA Device Arrays:** Store coordinates (`x, y, z`), conserved states (`rho, rhou, rhov, rhow, rhoE, rhoY...`), and face metrics (`nx, ny, nz, area, cx, cy, cz, swept_vol`) as flat 1D device arrays (`AbstractVector{Float64}`).
- **Precision & Index Widths:**
  - `Float64`: all coordinates, geometric metrics, swept volumes, fluid states, linear solver vectors.
  - `Int32`: per-rank local cell, face, and CSR offset indices.
  - `UInt64`: global generator IDs and 3D Morton space-filling curve keys.
- **CSR Face Graph:**
  - `cell_face_offsets::Vector{Int32}` (length `N_cells + 1`, 1-based CSR pointers)
  - `cell_face_ids::Vector{Int32}` (signed or paired with `face_owner`/`face_neighbor` and outward normal orientation)
  - Unique interior faces stored once (`owner < neighbor`) so flux evaluation is strictly skew-symmetric ($F_{ij} = -F_{ji}$).
  - Helmholtz matrix `A` maps directly from the unique CSR neighbor graph: diagonal entry per cell + off-diagonal entry per unique interior face (solid walls contribute zero; open faces add positive diagonal term only).

## Boundary Tag Enum (`UInt8`)
Every face carries one of three physical boundary primitives (plus interior):
- `FACE_INTERIOR = 0x00`
- `FACE_SOLID_WALL = 0x01` ($\partial\Omega_{\text{wall}}$: moving impermeable wall, $\partial_n \delta p = 0$)
- `FACE_PERIODIC = 0x02` ($\partial\Omega_{\text{periodic}}$: topological identification, treated identically to interior)
- `FACE_OPEN = 0x03` ($\partial\Omega_{\text{open}} = \partial\Omega_{\text{frontier}} \cup \partial\Omega_{\text{portal}}$: moving-frame Riemann + Robin acoustic impedance)

## Section 7 Baseline Parameter Defaults (Subject to V&V Calibration)
- **Minimum cell-size floor:** Merge/cull sliver generators when local effective spacing drops below $0.35\,h_{\text{target}}$ (or aspect/sliver threshold); redistribute $V_{\text{del}}\mathbf{U}_{\text{del}}$ strictly among Voronoi neighbors weighted by each neighbor's exact post-deletion volume gain $\Delta V_k$ ($\sum_k \Delta V_k = V_{\text{del}}$).
- **Virtual ambient frontier clip radius:** $\alpha_c = 1.5$ (bounding radius $\alpha_c h_i$ or 1-ring virtual ambient sites at $h_i$).
- **Radial geometric growth rate:** $\alpha \in [0.20, 0.25]$.
- **Active-set guard band:** 2–3 face-graph hops ahead of $\partial\Omega_{\text{frontier}}$; hysteresis cutoffs $\varepsilon_{\text{prune}} < \varepsilon_{\text{grow}}$ (e.g., $\varepsilon_{\text{grow}} = 10^{-3}$, $\varepsilon_{\text{prune}} = 2\times 10^{-4}$).
- **WMLES temporal filter (M7):** Exponential filter timescale $T_f$ calibrated on $Re_\tau = 1000$ channel; Newton-Raphson wall-law tolerance $10^{-10}$.

## Zero-Mesh User Input Contract
Only five inputs define a simulation:
1. Composite fluid SDF(s) $\phi_{\text{fluid}}(\mathbf{x}, t) = \min_k \phi_k(\mathbf{x}, t) > 0$ (external hulls, internal walls, moving bodies).
2. Optional domain portal planes $\partial\Omega_{\text{portal}}$ (inlets, outlets, periodic pairs; omitted for unbounded external flows).
3. Near-wall surface spacing $h_0$.
4. Geometric growth rate $\alpha$ (and optional $h_{\max}$).
5. Perturbation sensor cutoffs $(\varepsilon_{\text{grow}}, \varepsilon_{\text{prune}})$.
