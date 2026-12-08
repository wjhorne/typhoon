# 01 — 3D Moving Clipped Voronoi Geometry Engine

## M1: On-Device 3D Convex Polyhedron Clipper
Each cell begins as a local bounding cube (or bounding polyhedron of radius $\alpha_c h_i$) around generator $\mathbf{x}_i$, represented in a fixed-capacity, zero-allocation GPU-compatible convex polyhedron structure (e.g., vertex list + half-edge or vertex-plane incidence representation like Voro++/Ray et al. GPU Voronoi clipping).

### Half-Space Clipping Operation
Clip polyhedron against half-space $(\mathbf{x} - \mathbf{p}) \cdot \mathbf{n} \le 0$ (outward unit normal $\mathbf{n}$):
- Classify all vertices by signed distance $s_v = (\mathbf{x}_v - \mathbf{p}) \cdot \mathbf{n}$ with tolerance $\epsilon_{\text{clip}} \sim 10^{-12} h_i$.
- If all $s_v \le \epsilon_{\text{clip}}$: plane is redundant (skip).
- If all $s_v \ge -\epsilon_{\text{clip}}$: cell becomes empty (degenerate/inside solid).
- Otherwise: clip edges crossing $s = 0$ via linear interpolation, discard $s_v > 0$ vertices, construct the new planar face loop with tag (`neighbor_id` or boundary tag), and maintain manifold topology.

### Exact Polyhedral Metrics (Double Precision)
For every remaining polygonal face $f$ with CCW-ordered vertices $\mathbf{v}_0, \dots, \mathbf{v}_{m-1}$ (viewed from outside):
- Triangulate about anchor $\mathbf{v}_0$: $\mathbf{t}_k = \frac{1}{2} (\mathbf{v}_k - \mathbf{v}_0) \times (\mathbf{v}_{k+1} - \mathbf{v}_0)$.
- Vector area $\mathbf{A}_f = \sum_{k=1}^{m-2} \mathbf{t}_k$, scalar area $A_f = \|\mathbf{A}_f\|$, outward unit normal $\mathbf{n}_f = \mathbf{A}_f / A_f$.
- Face centroid: $\mathbf{c}_f = \frac{1}{A_f} \sum_{k=1}^{m-2} \|\mathbf{t}_k\| \frac{\mathbf{v}_0 + \mathbf{v}_k + \mathbf{v}_{k+1}}{3}$ (using signed triangle areas $(\mathbf{t}_k \cdot \mathbf{n}_f)$ for robustness).
- Cell volume (shifted to generator $\mathbf{x}_i$ for roundoff minimization):
  $$V_i = \frac{1}{3} \sum_{f \in \partial V_i} (\mathbf{c}_f - \mathbf{x}_i) \cdot \mathbf{A}_f$$
- Cell centroid (exact tetrahedral decomposition about $\mathbf{x}_i$):
  $$\mathbf{x}_{\text{cent},i} = \mathbf{x}_i + \frac{1}{4 V_i} \sum_{f \in \partial V_i} \sum_{k=1}^{m-2} \left[ \frac{1}{3} (\mathbf{v}_0 - \mathbf{x}_i) \cdot \mathbf{t}_k \right] \left( (\mathbf{v}_0 - \mathbf{x}_i) + (\mathbf{v}_k - \mathbf{x}_i) + (\mathbf{v}_{k+1} - \mathbf{x}_i) \right)$$

### Exact Voronoi Properties
For every interior bisector face $f = (i, j)$ between generators $\mathbf{x}_i, \mathbf{x}_j$:
- $\mathbf{d}_f = \mathbf{x}_j - \mathbf{x}_i$, $d_f = \|\mathbf{d}_f\|$, $\mathbf{n}_f = \mathbf{d}_f / d_f$ (strictly orthogonal).
- Bisector plane passes through midpoint $\mathbf{m}_f = \frac{1}{2}(\mathbf{x}_i + \mathbf{x}_j)$.

## M2: Spatial Search, Composite SDF Clipping & CSR Graph
1. **Spatial Hashing / Morton Neighbor Query:** Sort generators by 64-bit 3D Morton code (or uniform/hashed cell grid on device) and query $k$-nearest neighbors sorted by ascending distance; terminate clipping once $d_{\text{neighbor}} > 2 R_{\max}(\text{current polyhedron})$ (exact security-radius stop criterion!).
2. **Composite Fluid SDF Wall Clipping ($\partial\Omega_{\text{wall}}$):**
   - Domain is $\phi_{\text{fluid}}(\mathbf{x}) = \min_k \phi_k(\mathbf{x}) > 0$.
   - For any cell whose bounding sphere intersects $\phi_{\text{fluid}} = 0$, clip against local tangent plane(s) at closest wall point(s) $\mathbf{x}_w = \mathbf{x}_i - \phi_{\text{fluid}}(\mathbf{x}_i)\nabla\phi_{\text{fluid}}$ with outward normal $\mathbf{n}_w = -\nabla\phi_{\text{fluid}} / \|\nabla\phi_{\text{fluid}}\|$ (handling sharp corners/edges by clipping against each active component $\phi_k$).
3. **Domain Portals ($\partial\Omega_{\text{portal}}$):** Analytical planes for periodic pairs (mirror/shift neighbor queries across periodic shift vector $\mathbf{L}$) or open inlet/outlet portals. Thin extruded 3D slabs for 1D/2D tests use periodic or slip portals in $y, z$.
4. **CSR Face Graph Extraction:** Deduplicate interior faces ($i < j$) into a canonical unique-face list with exact reciprocal area/normal consistency ($A_{ij} = A_{ji}$, $\mathbf{n}_{ij} = -\mathbf{n}_{ji}$).
5. **Quasi-Lagrangian Motion & Lloyd Regularization:**
   $$\mathbf{u}_{\text{gen},i} = \mathbf{u}_{\text{fluid},i} + \mathbf{u}_{\text{reg},i}, \qquad \mathbf{u}_{\text{reg},i} = \beta_i \frac{\mathbf{x}_{\text{cent},i} - \mathbf{x}_i}{\Delta t}$$
   where $\beta_i \in [0, \beta_{\max}]$ is bounded and shear-damped so flow features are not blurred.

## M3: Exact 3D Discrete GCL & Swept Volumes
- Target identity for every cell $i$:
  $$V_i^{n+1} - V_i^n = \sum_{f \in \partial V_i} \delta V_{i,f} = \Delta t \sum_{f \in \partial V_i} w_{n,f} A_f, \qquad \delta V_{i,f} = -\delta V_{j,f}$$
- **Persistent interior faces:** evaluate midpoint / prismatoid swept volume from face motion between $t^n$ and $t^{n+1}$, then apply skew-symmetric conservative volume-rate reconciliation across topological face flips (where faces appear/vanish mid-step) so $\sum_{f \in \partial V_i} \delta V_{i,f} = V_i^{n+1} - V_i^n$ holds to $< 10^{-13}$ for every cell simultaneously.
- **Exit Gates:**
  - M1: Exact analytical volume/area on cube, tet, truncated octahedron, random half-space cuts ($< 10^{-14}$).
  - M2: Partition of unity $|\sum V_i - V_{\text{total}}| / V_{\text{total}} < 10^{-13}$ and watertightness $\max_i \|\sum_{f\in\partial V_i} \mathbf{n}_f A_f\| < 10^{-13}$ on box, sphere, and duct SDFs (both CPU and CUDA).
  - M3: $< 10^{-13}$ GCL residual and uniform free-stream preservation under arbitrary 3D generator displacement & moving sphere SDF.
