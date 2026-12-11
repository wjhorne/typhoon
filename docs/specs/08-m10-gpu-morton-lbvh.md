# M10 Specification — GPU Morton LBVH Spatial Index

## Objective
Replace uniform `SpatialGrid` bucket search as the default Voronoi neighbor index with a GPU-native, pure-Julia **3D Morton Linear Bounding Volume Hierarchy (`MortonLBVH`)** so `typhoon` achieves exact $O(N \log N)$ multi-scale Voronoi queries under 50:1–100:1 wall-to-wake grading without bucket overflow, while exposing a flat SoA device layout consumable directly by both Julia kernels (M10) and the upcoming C++/Kokkos clipper shim (M11).

## Key Contracts & Data Structures

### 1. Flat SoA `MortonLBVH` (`src/geometry/lbvh.jl`)
- `MortonLBVH{VI, VF, VU}` stores flat 1D device arrays (`Int32`, `Float64`, `UInt8`) with zero nested host structures:
  - `n_points::Int32`, `n_internal::Int32` (`max(0, n_points - 1)`), global cloud bounds `xmin..zmax`, periodic flags `periodic_x/y/z`.
  - Leaf arrays (length `n_points`, ascending 63-bit Morton order): `sorted_indices::VI`, `sorted_x::VF`, `sorted_y::VF`, `sorted_z::VF`, `leaf_parent::VI`.
  - Internal node arrays (length `n_internal`, root at index `1`): `left_child::VI`, `right_child::VI`, `parent::VI`, tight bounds `bbox_xmin/xmax/ymin/ymax/zmin/zmax::VF`, and 2-bit category mask `node_mask::VU` (`0x01` fluid/ambient, `0x02` curved-wall mirror ghost).
- Child encoding: positive `c > 0` denotes internal node `c`; negative `c < 0` denotes leaf `-c`.
- `free_lbvh!(lbvh)` eagerly releases all GPU buffers via `free_device_array!`.

### 2. On-Device Karras (2012) Construction & Bottom-Up AABB Propagation
- `build_morton_lbvh(backend, px, py, pz, domain; n_fluid=length(px), n_fluid_and_wall=length(px))`:
  1. Computes exact cloud bounds on-device and 63-bit Morton keys via `compute_morton_keys_bounds!`.
  2. Sorts on-device via `sortperm(morton_keys)` and gathers Morton-ordered `sorted_indices`, `sorted_keys`, `sorted_x/y/z` in one fused kernel.
  3. Builds the exact binary radix tree in parallel (`build_lbvh_radix_tree_kernel!`, `ndrange = n_internal`) using 96-bit `(sorted_keys[i], UInt32(i))` longest-common-prefix `delta` tie-breaking so duplicate Morton keys under extreme 100:1 grading remain strictly well-ordered with mathematically bounded tree depth `<= 94`.
  4. Propagates tight internal AABBs and `node_mask` bottom-up from all `n_points` leaves (`propagate_lbvh_aabbs!`): atomic `visit_count` + `CUDA.threadfence()` on `CUDABackend()`, deterministic atomic-free bottom-up loop on `CPU()`.

### 3. Exact Security-Radius GPU Traversal & Voronoi Integration
- Stack-based iterative traversal (`MVector{96, Int32}` + `MVector{96, Float64}` local stack) descending nearest child first, pruning any internal node or deferred stack entry whose `min_dist_sq_to_aabb > 4 * rmax_sq * (1 + 1e-12)` or whose `node_mask` lacks the active pass category.
- Exact minimum-image periodic support: evaluates `(0, 0, 0)` first to collapse `rmax_sq`, then remaining shifts `sx/sy/sz ∈ {-1, 0, +1}` along periodic axes via shifted query `(xi - sx*lx, yi - sy*ly, zi - sz*lz)` with $O(1)$ root-AABB rejection on interior cells.
- Curved SDF wall-ghost safety: preserves `clip_self_curved_sdf_cell!` pre-clipping, then clips fluid, ambient, and curved-wall mirror-ghost sites together (`site_filter = 0`) in one nearest-child-first traversal per growing security-radius shell, after a seed pre-clip against the ±6 Morton-order leaves. Ghosts lie strictly inside the solid and fluid sites strictly outside, so they never coincide and the clipping order never changes the final cell. A fixed class order is not robust: a full fluid pass before any ghost lets a cell next to a body thinner than ~2h balloon through it, and ghosts-first lets distant ghosts slice an unbounded seed box, either way overflowing the 64-plane cap even when the final cell has ~20 faces. `node_mask` stays available for class-filtered queries.
- Seamless `spatial_index::Symbol = :auto | :lbvh | :grid` keyword parameter on `build_voronoi_cells!`, `build_voronoi_compact`, `build_static_voronoi_step`, `build_moving_voronoi_step`, `build_distributed_voronoi`, and `build_distributed_moving_voronoi_step`, with `:auto` selecting `:lbvh`.

## Verification Gates
1. **Unit suite (`test/unit/test_m10_lbvh.jl`, CPU + RTX 4080, `CUDA.allowscalar(false)`):**
   - Structural invariants on random, degenerate (duplicate Morton keys), single-point, and large clouds: valid binary tree topology, `parent`/`child` consistency, exact root AABB, exact `0.0`-error internal-node AABB & `node_mask` union verification across all nodes (including 262k-point GPU concurrency stress test).
   - Exact `< 1e-13` Voronoi cell volume, centroid, surface area, and canonical `FaceGraph` parity between `:lbvh` and `:grid` across: tri-periodic jittered box, 1-layer extruded periodic slab, curved `SphereObstacleSDF`, composite curved+planar SDF, unbounded active-set cloud with virtual ambient sites, and 100:1 wall-to-wake graded cloud.
   - Exact `< 1e-13` CPU vs CUDA parity for `:lbvh` builds.
2. **Credibility & Multi-Scale Speedup Gate (`test/credibility/test_m10_lbvh_grading.jl`, CPU + RTX 4080):**
   - 50:1 graded 3D sphere active-set cloud (`unbounded_domain()` + `SphereObstacleSDF` + virtual ambient sites): exact `< 1e-13` volume/centroid/CSR parity vs `:grid`, `< 1e-12` reciprocity & CSR watertightness, and **`>= 3x` Voronoi build speedup** on RTX 4080 compared to uniform `SpatialGrid`.
   - 100:1 extreme graded 3D cloud & moving-Voronoi GCL step (`< 1e-13` discrete GCL residual and free-stream preservation) with `:lbvh`.
