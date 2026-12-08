# 02 — Explicit Moving-Frame All-Speed Finite Volume (M4)

## Governing Equations (Moving Clipped Voronoi Control Volume)
Conserved state vector: $\mathbf{U} = [\rho, \rho u, \rho v, \rho w, \rho E]^T$ (extensible to $\rho Y_k$).
Ideal gas baseline: $p = (\gamma - 1)\left(\rho E - \frac{1}{2}\rho \|\mathbf{u}\|^2\right)$, $c = \sqrt{\gamma p / \rho}$, $H = E + p/\rho = h + \frac{1}{2}\|\mathbf{u}\|^2$.

Integral conservation law over moving cell $V_i(t)$:
$$\frac{d}{dt}\int_{V_i(t)} \mathbf{U}\,dV + \sum_{f\in\partial V_i} \left[(\mathbf{u} - \mathbf{w}_f)\cdot\mathbf{n}_f\right]\mathbf{U}\,A_f = -\sum_{f\in\partial V_i} (\mathbf{F}_p + \mathbf{F}_v)\cdot\mathbf{n}_f\,A_f + \int_{V_i(t)} \mathbf{S}\,dV$$
where $\mathbf{F}_p \cdot \mathbf{n}_f = [0,\, p\mathbf{n}_f,\, p(\mathbf{u}\cdot\mathbf{n}_f)]^T$ and $w_{n,f} \equiv \mathbf{w}_f \cdot \mathbf{n}_f = \delta V_{i,f} / (\Delta t\, A_f)$ comes directly from the exact GCL swept volume.

## Moving-Frame All-Speed Riemann Solver (Low-Mach Requirement)
**Critical rule (Appendix A.6):** Unmodified HLLC or Rusanov is **prohibited** because its $O(\mathrm{Ma})$ pressure diffusion corrupts $p^{(1)}$ and breaks $O(\mathrm{Ma}^2)$ IMEX consistency.
- Implement **HLLC-LM** (or **AUSM⁺-up**) in the moving face frame with relative normal velocity $u'_n = (\mathbf{u} - \mathbf{w}_f)\cdot\mathbf{n}_f$.
- Numerical pressure diffusion must scale as $O(\mathrm{Ma}\,\Delta u_n)$ (i.e. $O(\mathrm{Ma}^2)$ in $p$).
- Evaluate once per unique interior face $f=(i,j)$ so $\mathbf{F}^*_{\mathbf{U},ij} = -\mathbf{F}^*_{\mathbf{U},ji}$ identically (machine-precision telescoping conservation).

## Spatial Reconstruction & Viscous Fluxes
- **Gradients:** Weighted least-squares (or Gauss-Green) primitive variable gradients $(\nabla \rho, \nabla \mathbf{u}, \nabla p)$ on the Voronoi neighbor stencil.
- **Limiters:** Multi-dimensional Barth-Jespersen or Venkatakrishnan limiter on arbitrary polyhedral stencils for monotonicity at shocks.
- **Viscous fluxes $\mathbf{F}_v$:** Centered velocity gradients and temperature gradients on face-neighbor centroids; Newtonian stress tensor $\boldsymbol{\tau} = \mu(\nabla\mathbf{u} + \nabla\mathbf{u}^T - \frac{2}{3}(\nabla\cdot\mathbf{u})\mathbf{I})$, Fourier heat flux $\mathbf{q} = -\kappa \nabla T$.

## Unified Three-Primitive Boundary Conditions (Explicit Sub-Step)
- **Solid Wall (`FACE_SOLID_WALL`):** Impermeable moving wall ($u'_n = (\mathbf{u}_{\text{wall}} - \mathbf{w}_f)\cdot\mathbf{n}_f = 0$), pressure flux $p_w\mathbf{n}_f$, energy work $p_w(\mathbf{u}_{\text{wall}}\cdot\mathbf{n}_f)$, plus no-slip viscous stress / adiabatic or isothermal heat flux (upgraded to WMLES in M7).
- **Periodic (`FACE_PERIODIC`):** Identical to an interior face using periodic neighbor state.
- **Open Characteristic (`FACE_OPEN`):** Same moving-frame HLLC-LM / AUSM⁺-up Riemann solver between interior reconstructed state $\mathbf{U}_L$ and exterior reference state $\mathbf{U}_{\text{ref}}(\mathbf{x}_f, t)$ (ambient $\mathbf{U}_\infty$ or base profile $\mathbf{U}_{\text{base}}$). Automatically handles supersonic inflow/outflow and subsonic characteristics with zero LODI branching.

## Stage A Explicit Predictor Update
$$V_i^{n+1} \mathbf{U}_i^* = V_i^n \mathbf{U}_i^n - \Delta t \sum_{f \in \partial V_i} \mathbf{F}^*_{\mathbf{U},f}\, A_f$$
Followed by provisional EOS evaluation $p_i^* = p(\mathbf{U}_i^*)$.

## Parallel I/O (VTKHDF)
- Export cell-centered fields and 3D polyhedral topology (`VTK_POLYHEDRON` type 42, VTK 9.3+/9.4+ `PolyhedronToFaces`/`FaceConnectivity`/`FaceOffsets` schema) via `HDF5.jl` for direct ParaView/PyVista inspection.

## M4 Exit Gates
- Machine-precision free-stream preservation ($< 10^{-13}$) on moving/deforming sphere SDF.
- Exact global mass/momentum/energy conservation on closed/periodic moving domains.
- Extruded-3D Sod shock tube matches exact 1D analytical shock/contact/rarefaction speeds monotonically.
- 3D Sedov-Taylor point blast preserves spherical symmetry and shock radius.
