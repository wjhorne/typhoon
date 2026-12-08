# 04 — Self-Growing Active-Set, Front Welding & Wake Pruning (M6)

Zero persistent background mesh and zero user-prescribed outer domain box.

## Lifecycle Components
1. **Minimal Bootstrap Collar ($t = 0$):**
   - Seed 3–5 layers of generators on $\phi_{\text{fluid}}(\mathbf{x}) = 0$ (covering external bodies and internal channel walls) via Poisson-disk sampling on SDF iso-shells at spacing $h_0$.
   - Apply 2–3 Lloyd regularization sweeps before starting time integration.
2. **Implicit Virtual-Ambient Frontier Clipping ($\partial\Omega_{\text{frontier}}$):**
   - Any open direction not clipped by $\partial\Omega_{\text{wall}}$ or $\partial\Omega_{\text{portal}}$ is clipped locally against a 1-ring of virtual ambient sites at local spacing $h_i$ (or local bounding polyhedron of radius $\alpha_c h_i$).
   - Every clipped frontier face gets tag `FACE_OPEN` referencing ambient $\mathbf{U}_\infty$ or analytical base flow $\mathbf{U}_{\text{base}}(\mathbf{x})$.
3. **Dimensionless Perturbation Sensor:**
   $$S_i = \max\!\left(\frac{|p_i - p_{\text{base}}|}{p_{\text{ref}}},\; \frac{\|\mathbf{u}_i - \mathbf{u}_{\text{base}}\|}{c_{\text{ref}}},\; \frac{\|\boldsymbol{\omega}_i - \boldsymbol{\omega}_{\text{base}}\|\,L}{U_{\text{ref}}},\; \frac{|s_i - s_{\text{base}}|}{c_p}\right)$$
4. **2–3 Hop Guard-Band Spawning & Morton Poisson-Disk Deduplication:**
   - If any cell within 2–3 face-graph hops of $\partial\Omega_{\text{frontier}}$ has $S_i > \varepsilon_{\text{grow}}$, propose new ambient/base-flow generators outside those frontier faces at graded spacing $h_{\text{new}} = \min((1 + \alpha) h_i, h_{\max})$ initialized to $\mathbf{U}_{\text{base}}$.
   - Pass all candidates through a single on-device **Morton-hashed Poisson-disk filter** rejecting any candidate with $\phi_{\text{fluid}} \le 0$ or within $0.5\,h_{\text{new}}$ of an existing generator or higher-priority candidate.
   - Automatic wall-to-wall front welding: when opposing fronts enter neighbor search range, real Voronoi bisectors naturally supersede virtual-ambient planes with zero special stitching logic.
5. **Hysteresis Wake Pruning:**
   - Delete any frontier cell outside the minimum starter collar with $S_i < \varepsilon_{\text{prune}} < \varepsilon_{\text{grow}}$, promoting its inward neighbor back to $\partial\Omega_{\text{frontier}}$.
6. **Conservative Sliver Merging/Culling:**
   - When a moving wall or closing body gap creates a sliver cell below minimum spacing floor, delete/merge the generator and redistribute $V_{\text{del}}\mathbf{U}_{\text{del}}$ to immediate Voronoi neighbors weighted by each neighbor's exact post-deletion volume gain $\Delta V_k$ ($\sum_k \Delta V_k = V_{\text{del}}$).

## Logarithmic 3D Far-Field Halo Scaling
With linear radial grading $h(r) = \alpha r$ ($\alpha = 0.25$), a 3D elliptic far-field halo out to $R_{\text{far}} = 100 L$ requires only $N_{\text{halo}} \approx \frac{4\pi}{\alpha^3}\ln(R_{\text{far}}/L) \approx 3{,}700$ cells.

## M6 Exit Gates
- Multi-hundred-$L$ translating body (supersonic and $\mathrm{Ma}=0.1$ subsonic): constant $O(N_{\text{active}})$ DOF count, $< 10^{-13}$ free-stream perturbation during guard-band spawning, $< 0.1\%$ frontier reflection/blockage error.
- Confined channel/duct transit: zero sliver cells ($\min$ face spacing $\ge 0.5\,h_{\text{new}}$) during opposing front welding, $< 10^{-13}$ base-flow preservation, non-singular Helmholtz solve.
