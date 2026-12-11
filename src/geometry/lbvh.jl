const LBVH_MASK_FLUID_OR_AMBIENT = UInt8(0x01)
const LBVH_MASK_WALL_GHOST = UInt8(0x02)
const LBVH_TRAVERSAL_STACK_CAPACITY = 96

"""
    MortonLBVH{VI, VF, VU}

Device-resident 3D Linear Bounding Volume Hierarchy (Karras 2012 binary radix
tree) over 63-bit Morton-sorted Voronoi sites with flat Structure-of-Arrays
storage directly consumable by both pure-Julia kernels and C++/Kokkos shims.

For `n_points >= 2`, internal nodes are indexed `1:(n_points - 1)` with root at
index `1`, and leaves are indexed `1:n_points` in ascending Morton order mapping
to original site indices via `sorted_indices`. Child entries in `left_child` and
`right_child` encode internal node `c` as `+c` and leaf `l` as `-l`. Each
internal node stores tight world-space bounds `bbox_xmin..bbox_zmax` and a
2-bit `node_mask` (`0x01` fluid/ambient, `0x02` curved-wall mirror ghost).
"""
struct MortonLBVH{
    VI <: AbstractVector{Int32},
    VF <: AbstractVector{Float64},
    VU <: AbstractVector{UInt8},
}
    n_points::Int32
    n_internal::Int32
    xmin::Float64
    ymin::Float64
    zmin::Float64
    xmax::Float64
    ymax::Float64
    zmax::Float64
    periodic_x::Bool
    periodic_y::Bool
    periodic_z::Bool
    sorted_indices::VI
    inv_leaf::VI
    sorted_x::VF
    sorted_y::VF
    sorted_z::VF
    left_child::VI
    right_child::VI
    parent::VI
    leaf_parent::VI
    bbox_xmin::VF
    bbox_xmax::VF
    bbox_ymin::VF
    bbox_ymax::VF
    bbox_zmin::VF
    bbox_zmax::VF
    node_mask::VU
end

"""
    free_lbvh!(lbvh::MortonLBVH)

Eagerly release all GPU device arrays owned by `lbvh` back to the allocator
pool, acting as a no-op on CPU host arrays.
"""
function free_lbvh!(lbvh::MortonLBVH)
    free_device_array!(lbvh.sorted_indices)
    free_device_array!(lbvh.inv_leaf)
    free_device_array!(lbvh.sorted_x)
    free_device_array!(lbvh.sorted_y)
    free_device_array!(lbvh.sorted_z)
    free_device_array!(lbvh.left_child)
    free_device_array!(lbvh.right_child)
    free_device_array!(lbvh.parent)
    free_device_array!(lbvh.leaf_parent)
    free_device_array!(lbvh.bbox_xmin)
    free_device_array!(lbvh.bbox_xmax)
    free_device_array!(lbvh.bbox_ymin)
    free_device_array!(lbvh.bbox_ymax)
    free_device_array!(lbvh.bbox_zmin)
    free_device_array!(lbvh.bbox_zmax)
    free_device_array!(lbvh.node_mask)
    return nothing
end

@inline function aabb_min_dist_sq(
    qx::Float64,
    qy::Float64,
    qz::Float64,
    xmin::Float64,
    xmax::Float64,
    ymin::Float64,
    ymax::Float64,
    zmin::Float64,
    zmax::Float64,
)
    dx = qx < xmin ? (xmin - qx) : (qx > xmax ? (qx - xmax) : 0.0)
    dy = qy < ymin ? (ymin - qy) : (qy > ymax ? (qy - ymax) : 0.0)
    dz = qz < zmin ? (zmin - qz) : (qz > zmax ? (qz - zmax) : 0.0)
    return dx * dx + dy * dy + dz * dz
end

@inline function lbvh_leaf_category_mask(site_idx::Int32, n_fluid::Int32, n_fluid_and_wall::Int32)
    return (site_idx > n_fluid && site_idx <= n_fluid_and_wall) ? LBVH_MASK_WALL_GHOST : LBVH_MASK_FLUID_OR_AMBIENT
end

@inline function lbvh_common_prefix_bits(
    sorted_keys,
    n_points::Int32,
    i::Int32,
    j::Int32,
)
    if j < Int32(0) || j >= n_points
        return Int32(-1)
    end
    @inbounds begin
        ki = sorted_keys[i + Int32(1)]
        kj = sorted_keys[j + Int32(1)]
    end
    if ki != kj
        return Int32(leading_zeros(ki ⊻ kj))
    end
    return Int32(64) + Int32(leading_zeros(UInt32(i) ⊻ UInt32(j)))
end

@kernel function gather_lbvh_sorted_sites_kernel!(
    sorted_indices,
    inv_leaf,
    sorted_keys,
    sorted_x,
    sorted_y,
    sorted_z,
    @Const(morton_keys),
    @Const(px),
    @Const(py),
    @Const(pz),
    @Const(perm),
)
    idx = Int32(@index(Global))
    @inbounds begin
        orig = Int32(perm[idx])
        sorted_indices[idx] = orig
        inv_leaf[orig] = idx
        sorted_keys[idx] = morton_keys[orig]
        sorted_x[idx] = px[orig]
        sorted_y[idx] = py[orig]
        sorted_z[idx] = pz[orig]
    end
end

@kernel function build_lbvh_radix_tree_kernel!(
    left_child,
    right_child,
    parent,
    leaf_parent,
    @Const(sorted_keys),
    n_points::Int32,
)
    node_idx = Int32(@index(Global))
    @inbounds begin
        if node_idx == Int32(1)
            parent[Int32(1)] = Int32(0)
        end

        i = node_idx - Int32(1)
        delta_pos = lbvh_common_prefix_bits(sorted_keys, n_points, i, i + Int32(1))
        delta_neg = lbvh_common_prefix_bits(sorted_keys, n_points, i, i - Int32(1))
        d = delta_pos > delta_neg ? Int32(1) : Int32(-1)

        delta_min = lbvh_common_prefix_bits(sorted_keys, n_points, i, i - d)
        l_max = Int32(2)
        while lbvh_common_prefix_bits(sorted_keys, n_points, i, i + l_max * d) > delta_min
            l_max <<= 1
        end

        l = Int32(0)
        t = l_max >> 1
        while t >= Int32(1)
            if lbvh_common_prefix_bits(sorted_keys, n_points, i, i + (l + t) * d) > delta_min
                l += t
            end
            t >>= 1
        end
        j = i + l * d

        delta_node = lbvh_common_prefix_bits(sorted_keys, n_points, i, j)
        s = Int32(0)
        t = l_max >> 1
        while t >= Int32(1)
            if (s + t) < l && lbvh_common_prefix_bits(sorted_keys, n_points, i, i + (s + t) * d) > delta_node
                s += t
            end
            t >>= 1
        end
        gamma = i + s * d + min(d, Int32(0))

        range_lo = min(i, j)
        range_hi = max(i, j)

        left_slot = gamma + Int32(1)
        if range_lo == gamma
            left_child[node_idx] = -left_slot
            leaf_parent[left_slot] = node_idx
        else
            left_child[node_idx] = left_slot
            parent[left_slot] = node_idx
        end

        right_slot = gamma + Int32(2)
        if range_hi == gamma + Int32(1)
            right_child[node_idx] = -right_slot
            leaf_parent[right_slot] = node_idx
        else
            right_child[node_idx] = right_slot
            parent[right_slot] = node_idx
        end
    end
end

function propagate_lbvh_aabbs!(
    ::CPU,
    bbox_xmin,
    bbox_xmax,
    bbox_ymin,
    bbox_ymax,
    bbox_zmin,
    bbox_zmax,
    node_mask,
    left_child,
    right_child,
    parent,
    leaf_parent,
    sorted_indices,
    sorted_x,
    sorted_y,
    sorted_z,
    n_points::Int32,
    n_internal::Int32,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
)
    visit_count = zeros(Int32, Int(n_internal))
    @inbounds for leaf_idx in Int32(1):n_points
        curr = leaf_parent[leaf_idx]
        while curr > Int32(0)
            prev_visits = visit_count[curr]
            visit_count[curr] = prev_visits + Int32(1)
            if prev_visits == Int32(0)
                break
            end

            lc = left_child[curr]
            rc = right_child[curr]
            if lc < Int32(0)
                ll = -lc
                lx0 = sorted_x[ll]; lx1 = lx0
                ly0 = sorted_y[ll]; ly1 = ly0
                lz0 = sorted_z[ll]; lz1 = lz0
                ml = lbvh_leaf_category_mask(sorted_indices[ll], n_fluid, n_fluid_and_wall)
            else
                lx0 = bbox_xmin[lc]; lx1 = bbox_xmax[lc]
                ly0 = bbox_ymin[lc]; ly1 = bbox_ymax[lc]
                lz0 = bbox_zmin[lc]; lz1 = bbox_zmax[lc]
                ml = node_mask[lc]
            end
            if rc < Int32(0)
                rl = -rc
                rx0 = sorted_x[rl]; rx1 = rx0
                ry0 = sorted_y[rl]; ry1 = ry0
                rz0 = sorted_z[rl]; rz1 = rz0
                mr = lbvh_leaf_category_mask(sorted_indices[rl], n_fluid, n_fluid_and_wall)
            else
                rx0 = bbox_xmin[rc]; rx1 = bbox_xmax[rc]
                ry0 = bbox_ymin[rc]; ry1 = bbox_ymax[rc]
                rz0 = bbox_zmin[rc]; rz1 = bbox_zmax[rc]
                mr = node_mask[rc]
            end

            bbox_xmin[curr] = min(lx0, rx0)
            bbox_xmax[curr] = max(lx1, rx1)
            bbox_ymin[curr] = min(ly0, ry0)
            bbox_ymax[curr] = max(ly1, ry1)
            bbox_zmin[curr] = min(lz0, rz0)
            bbox_zmax[curr] = max(lz1, rz1)
            node_mask[curr] = ml | mr
            curr = parent[curr]
        end
    end
    return nothing
end

function propagate_lbvh_aabbs_cuda_kernel!(
    bbox_xmin,
    bbox_xmax,
    bbox_ymin,
    bbox_ymax,
    bbox_zmin,
    bbox_zmax,
    node_mask,
    visit_count,
    left_child,
    right_child,
    parent,
    leaf_parent,
    sorted_indices,
    sorted_x,
    sorted_y,
    sorted_z,
    n_points::Int32,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
)
    leaf_idx = Int32((blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x)
    if leaf_idx > n_points
        return nothing
    end
    @inbounds begin
        curr = leaf_parent[leaf_idx]
        while curr > Int32(0)
            old = CUDA.atomic_add!(pointer(visit_count, Int(curr)), Int32(1))
            if old == Int32(0)
                return nothing
            end
            CUDA.threadfence()

            lc = left_child[curr]
            rc = right_child[curr]
            if lc < Int32(0)
                ll = -lc
                lx0 = sorted_x[ll]; lx1 = lx0
                ly0 = sorted_y[ll]; ly1 = ly0
                lz0 = sorted_z[ll]; lz1 = lz0
                ml = lbvh_leaf_category_mask(sorted_indices[ll], n_fluid, n_fluid_and_wall)
            else
                lx0 = bbox_xmin[lc]; lx1 = bbox_xmax[lc]
                ly0 = bbox_ymin[lc]; ly1 = bbox_ymax[lc]
                lz0 = bbox_zmin[lc]; lz1 = bbox_zmax[lc]
                ml = node_mask[lc]
            end
            if rc < Int32(0)
                rl = -rc
                rx0 = sorted_x[rl]; rx1 = rx0
                ry0 = sorted_y[rl]; ry1 = ry0
                rz0 = sorted_z[rl]; rz1 = rz0
                mr = lbvh_leaf_category_mask(sorted_indices[rl], n_fluid, n_fluid_and_wall)
            else
                rx0 = bbox_xmin[rc]; rx1 = bbox_xmax[rc]
                ry0 = bbox_ymin[rc]; ry1 = bbox_ymax[rc]
                rz0 = bbox_zmin[rc]; rz1 = bbox_zmax[rc]
                mr = node_mask[rc]
            end

            bbox_xmin[curr] = min(lx0, rx0)
            bbox_xmax[curr] = max(lx1, rx1)
            bbox_ymin[curr] = min(ly0, ry0)
            bbox_ymax[curr] = max(ly1, ry1)
            bbox_zmin[curr] = min(lz0, rz0)
            bbox_zmax[curr] = max(lz1, rz1)
            node_mask[curr] = ml | mr
            CUDA.threadfence()
            curr = parent[curr]
        end
    end
    return nothing
end

function propagate_lbvh_aabbs!(
    backend::CUDABackend,
    bbox_xmin,
    bbox_xmax,
    bbox_ymin,
    bbox_ymax,
    bbox_zmin,
    bbox_zmax,
    node_mask,
    left_child,
    right_child,
    parent,
    leaf_parent,
    sorted_indices,
    sorted_x,
    sorted_y,
    sorted_z,
    n_points::Int32,
    n_internal::Int32,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
)
    visit_count = zeros_device(backend, Int32, Int(n_internal))
    threads = 256
    blocks = cld(Int(n_points), threads)
    @cuda threads = threads blocks = blocks propagate_lbvh_aabbs_cuda_kernel!(
        bbox_xmin,
        bbox_xmax,
        bbox_ymin,
        bbox_ymax,
        bbox_zmin,
        bbox_zmax,
        node_mask,
        visit_count,
        left_child,
        right_child,
        parent,
        leaf_parent,
        sorted_indices,
        sorted_x,
        sorted_y,
        sorted_z,
        n_points,
        n_fluid,
        n_fluid_and_wall,
    )
    free_device_array!(visit_count)
    return nothing
end

"""
    build_morton_lbvh(backend, px, py, pz, domain; n_fluid=length(px), n_fluid_and_wall=length(px)) -> MortonLBVH

Construct a device-resident 3D Morton Linear Bounding Volume Hierarchy
(`MortonLBVH`) over site coordinates `(px, py, pz)` using Karras (2012)
parallel binary radix-tree construction with 96-bit `(morton_key, leaf_index)`
tie-breaking and bottom-up tight AABB + category-mask propagation.

Sites `1:n_fluid` and `(n_fluid_and_wall + 1):n_points` carry category mask
`0x01` (fluid/ambient) while curved-wall mirror ghosts
`(n_fluid + 1):n_fluid_and_wall` carry `0x02`, enabling pass-selective pruning
during Voronoi clipping around curved SDF obstacles.
"""
function build_morton_lbvh(
    backend,
    px::AbstractVector{Float64},
    py::AbstractVector{Float64},
    pz::AbstractVector{Float64},
    domain::AbstractDomain;
    n_fluid::Integer = length(px),
    n_fluid_and_wall::Integer = length(px),
)
    n_points = length(px)
    length(py) == n_points || error("py length must match px length.")
    length(pz) == n_points || error("pz length must match px length.")

    if n_points == 0
        z_i = zeros_device(backend, Int32, 0)
        z_f = zeros_device(backend, Float64, 0)
        z_u = zeros_device(backend, UInt8, 0)
        return MortonLBVH(
            Int32(0), Int32(0),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
            z_i, z_i, z_f, z_f, z_f,
            z_i, z_i, z_i, z_i,
            z_f, z_f, z_f, z_f, z_f, z_f,
            z_u,
        )
    end

    xmin = Float64(minimum(px))
    xmax = Float64(maximum(px))
    ymin = Float64(minimum(py))
    ymax = Float64(maximum(py))
    zmin = Float64(minimum(pz))
    zmax = Float64(maximum(pz))

    if n_points == 1
        sorted_indices = allocate_device(backend, Int32, 1)
        fill!(sorted_indices, Int32(1))
        inv_leaf = allocate_device(backend, Int32, 1)
        fill!(inv_leaf, Int32(1))
        sorted_x = copy(px)
        sorted_y = copy(py)
        sorted_z = copy(pz)
        leaf_parent = zeros_device(backend, Int32, 1)
        z_i = zeros_device(backend, Int32, 0)
        z_f = zeros_device(backend, Float64, 0)
        z_u = zeros_device(backend, UInt8, 0)
        return MortonLBVH(
            Int32(1), Int32(0),
            xmin, ymin, zmin, xmax, ymax, zmax,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
            sorted_indices, inv_leaf, sorted_x, sorted_y, sorted_z,
            z_i, z_i, z_i, leaf_parent,
            z_f, z_f, z_f, z_f, z_f, z_f,
            z_u,
        )
    end

    lx = max(xmax - xmin, 1.0e-12)
    ly = max(ymax - ymin, 1.0e-12)
    lz = max(zmax - zmin, 1.0e-12)

    morton_keys = allocate_device(backend, UInt64, n_points)
    compute_morton_keys_bounds!(morton_keys, px, py, pz, xmin, ymin, zmin, lx, ly, lz)

    perm_raw = sortperm(morton_keys)

    sorted_indices = allocate_device(backend, Int32, n_points)
    inv_leaf = allocate_device(backend, Int32, n_points)
    sorted_keys = allocate_device(backend, UInt64, n_points)
    sorted_x = allocate_device(backend, Float64, n_points)
    sorted_y = allocate_device(backend, Float64, n_points)
    sorted_z = allocate_device(backend, Float64, n_points)

    gather_lbvh_sorted_sites_kernel!(backend)(
        sorted_indices,
        inv_leaf,
        sorted_keys,
        sorted_x,
        sorted_y,
        sorted_z,
        morton_keys,
        px,
        py,
        pz,
        perm_raw;
        ndrange = n_points,
    )
    free_device_array!(morton_keys)
    free_device_array!(perm_raw)

    n_internal = n_points - 1
    left_child = allocate_device(backend, Int32, n_internal)
    right_child = allocate_device(backend, Int32, n_internal)
    parent = allocate_device(backend, Int32, n_internal)
    leaf_parent = allocate_device(backend, Int32, n_points)

    build_lbvh_radix_tree_kernel!(backend)(
        left_child,
        right_child,
        parent,
        leaf_parent,
        sorted_keys,
        Int32(n_points);
        ndrange = n_internal,
    )
    free_device_array!(sorted_keys)

    bbox_xmin = allocate_device(backend, Float64, n_internal)
    bbox_xmax = allocate_device(backend, Float64, n_internal)
    bbox_ymin = allocate_device(backend, Float64, n_internal)
    bbox_ymax = allocate_device(backend, Float64, n_internal)
    bbox_zmin = allocate_device(backend, Float64, n_internal)
    bbox_zmax = allocate_device(backend, Float64, n_internal)
    node_mask = allocate_device(backend, UInt8, n_internal)

    propagate_lbvh_aabbs!(
        backend,
        bbox_xmin,
        bbox_xmax,
        bbox_ymin,
        bbox_ymax,
        bbox_zmin,
        bbox_zmax,
        node_mask,
        left_child,
        right_child,
        parent,
        leaf_parent,
        sorted_indices,
        sorted_x,
        sorted_y,
        sorted_z,
        Int32(n_points),
        Int32(n_internal),
        Int32(n_fluid),
        Int32(n_fluid_and_wall),
    )

    return MortonLBVH(
        Int32(n_points),
        Int32(n_internal),
        xmin,
        ymin,
        zmin,
        xmax,
        ymax,
        zmax,
        domain.periodic_x,
        domain.periodic_y,
        domain.periodic_z,
        sorted_indices,
        inv_leaf,
        sorted_x,
        sorted_y,
        sorted_z,
        left_child,
        right_child,
        parent,
        leaf_parent,
        bbox_xmin,
        bbox_xmax,
        bbox_ymin,
        bbox_ymax,
        bbox_zmin,
        bbox_zmax,
        node_mask,
    )
end

@inline function lbvh_seed_radius_sq(
    sorted_indices,
    sorted_x,
    sorted_y,
    sorted_z,
    my_leaf::Int32,
    n_points::Int32,
    xi::Float64,
    yi::Float64,
    zi::Float64,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
    site_filter::Int32,
)
    @inbounds begin
        best_filtered_d2 = Inf
        best_any_d2 = Inf
        lo = max(Int32(1), my_leaf - Int32(8))
        hi = min(n_points, my_leaf + Int32(8))
        for l in lo:hi
            if l == my_leaf
                continue
            end
            dx = sorted_x[l] - xi
            dy = sorted_y[l] - yi
            dz = sorted_z[l] - zi
            d2 = dx * dx + dy * dy + dz * dz
            if d2 <= 1.0e-28
                continue
            end
            if d2 < best_any_d2
                best_any_d2 = d2
            end
            if site_filter != Int32(0)
                k = sorted_indices[l]
                is_wall_ghost = (k > n_fluid) && (k <= n_fluid_and_wall)
                if (site_filter == Int32(1) && is_wall_ghost) || (site_filter == Int32(2) && !is_wall_ghost)
                    continue
                end
            end
            if d2 < best_filtered_d2
                best_filtered_d2 = d2
            end
        end
        return isfinite(best_filtered_d2) ? best_filtered_d2 : best_any_d2
    end
end

@inline function clip_lbvh_leaf!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    sorted_indices, sorted_x, sorted_y, sorted_z,
    local_idx::Int32,
    global_cell_idx::Int32,
    qx::Float64, qy::Float64, qz::Float64,
    is_zero_shift::Bool,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
    site_filter::Int32,
    leaf_idx::Int32,
    rmax_sq::Float64,
    r_cap_sq::Float64,
    skip_below_sq::Float64,
    max_planes::Int32,
    max_vertices::Int32,
)
    @inbounds begin
        k = sorted_indices[leaf_idx]
        if is_zero_shift && k == global_cell_idx
            return (Int32(0), rmax_sq)
        end
        if site_filter != Int32(0)
            is_wall_ghost = (k > n_fluid) && (k <= n_fluid_and_wall)
            if (site_filter == Int32(1) && is_wall_ghost) || (site_filter == Int32(2) && !is_wall_ghost)
                return (Int32(0), rmax_sq)
            end
        end

        rx = sorted_x[leaf_idx] - qx
        ry = sorted_y[leaf_idx] - qy
        rz = sorted_z[leaf_idx] - qz
        dist_sq = rx * rx + ry * ry + rz * rz

        thresh = min(4.0 * rmax_sq * (1.0 + 1.0e-12), r_cap_sq)
        if dist_sq <= 1.0e-28 || dist_sq < skip_below_sq || dist_sq > thresh
            return (Int32(0), rmax_sq)
        end

        dist = sqrt(dist_sq)
        inv_dist = 1.0 / dist
        cnx = rx * inv_dist
        cny = ry * inv_dist
        cnz = rz * inv_dist
        cd = -0.5 * dist

        if k > n_fluid_and_wall
            nbr_id = Int32(0)
            ftag = FACE_OPEN
        elseif k > n_fluid
            nbr_id = -k
            ftag = FACE_SOLID_WALL
        elseif !is_zero_shift
            nbr_id = k
            ftag = FACE_PERIODIC
        else
            nbr_id = k
            ftag = FACE_INTERIOR
        end

        code = clip_cell_halfspace!(
            plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
            vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
            local_idx, cnx, cny, cnz, cd, nbr_id, ftag, max_planes, max_vertices,
        )
        if code != Int32(0) || is_empty[local_idx]
            return (code, rmax_sq)
        end
        rmax_sq_new = cell_max_radius_sq(vert_x, vert_y, vert_z, n_vertices, is_empty, local_idx)
        return (Int32(0), rmax_sq_new)
    end
end

@inline function clip_voronoi_lbvh_shift!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    sorted_indices, sorted_x, sorted_y, sorted_z,
    left_child, right_child,
    bbox_xmin, bbox_xmax, bbox_ymin, bbox_ymax, bbox_zmin, bbox_zmax,
    node_mask,
    stack_node, stack_dist,
    n_points::Int32,
    local_idx::Int32,
    global_cell_idx::Int32,
    qx::Float64, qy::Float64, qz::Float64,
    is_zero_shift::Bool,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
    site_filter::Int32,
    rmax_sq_in::Float64,
    r_cap_sq::Float64,
    skip_below_sq::Float64,
    max_planes::Int32,
    max_vertices::Int32,
)
    @inbounds begin
        rmax_sq = rmax_sq_in
        if n_points <= Int32(0)
            return (Int32(0), rmax_sq)
        end

        req_mask = site_filter == Int32(1) ? LBVH_MASK_FLUID_OR_AMBIENT :
                   (site_filter == Int32(2) ? LBVH_MASK_WALL_GHOST : UInt8(0x00))

        if n_points >= Int32(2)
            if req_mask != UInt8(0x00) && (node_mask[Int32(1)] & req_mask) == UInt8(0x00)
                return (Int32(0), rmax_sq)
            end
            d_root = aabb_min_dist_sq(
                qx, qy, qz,
                bbox_xmin[Int32(1)], bbox_xmax[Int32(1)],
                bbox_ymin[Int32(1)], bbox_ymax[Int32(1)],
                bbox_zmin[Int32(1)], bbox_zmax[Int32(1)],
            )
            if d_root > min(4.0 * rmax_sq * (1.0 + 1.0e-12), r_cap_sq)
                return (Int32(0), rmax_sq)
            end
            curr = Int32(1)
        else
            curr = Int32(-1)
        end

        sp = Int32(0)
        while true
            if curr < Int32(0)
                code, rmax_sq = clip_lbvh_leaf!(
                    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                    sorted_indices, sorted_x, sorted_y, sorted_z,
                    local_idx, global_cell_idx, qx, qy, qz, is_zero_shift,
                    n_fluid, n_fluid_and_wall, site_filter, -curr, rmax_sq, r_cap_sq, skip_below_sq,
                    max_planes, max_vertices,
                )
                if code != Int32(0) || is_empty[local_idx]
                    return (code, rmax_sq)
                end
            else
                thresh = min(4.0 * rmax_sq * (1.0 + 1.0e-12), r_cap_sq)
                lc = left_child[curr]
                rc = right_child[curr]

                if lc < Int32(0)
                    ll = -lc
                    dx_l = sorted_x[ll] - qx
                    dy_l = sorted_y[ll] - qy
                    dz_l = sorted_z[ll] - qz
                    dl = dx_l * dx_l + dy_l * dy_l + dz_l * dz_l
                    visit_l = (dl <= thresh) && (dl >= skip_below_sq)
                elseif req_mask != UInt8(0x00) && (node_mask[lc] & req_mask) == UInt8(0x00)
                    dl = Inf
                    visit_l = false
                else
                    dl = aabb_min_dist_sq(
                        qx, qy, qz,
                        bbox_xmin[lc], bbox_xmax[lc],
                        bbox_ymin[lc], bbox_ymax[lc],
                        bbox_zmin[lc], bbox_zmax[lc],
                    )
                    visit_l = dl <= thresh
                end

                if rc < Int32(0)
                    rl = -rc
                    dx_r = sorted_x[rl] - qx
                    dy_r = sorted_y[rl] - qy
                    dz_r = sorted_z[rl] - qz
                    dr = dx_r * dx_r + dy_r * dy_r + dz_r * dz_r
                    visit_r = (dr <= thresh) && (dr >= skip_below_sq)
                elseif req_mask != UInt8(0x00) && (node_mask[rc] & req_mask) == UInt8(0x00)
                    dr = Inf
                    visit_r = false
                else
                    dr = aabb_min_dist_sq(
                        qx, qy, qz,
                        bbox_xmin[rc], bbox_xmax[rc],
                        bbox_ymin[rc], bbox_ymax[rc],
                        bbox_zmin[rc], bbox_zmax[rc],
                    )
                    visit_r = dr <= thresh
                end

                if visit_l && visit_r
                    if dl <= dr
                        near_c = lc
                        far_c = rc
                        far_d = dr
                    else
                        near_c = rc
                        far_c = lc
                        far_d = dl
                    end
                    if sp >= Int32(LBVH_TRAVERSAL_STACK_CAPACITY)
                        return (Int32(-9), rmax_sq)
                    end
                    sp += Int32(1)
                    stack_node[sp] = far_c
                    stack_dist[sp] = far_d
                    curr = near_c
                    continue
                elseif visit_l
                    curr = lc
                    continue
                elseif visit_r
                    curr = rc
                    continue
                end
            end

            found_next = false
            thresh_pop = min(4.0 * rmax_sq * (1.0 + 1.0e-12), r_cap_sq)
            while sp > Int32(0)
                cand = stack_node[sp]
                cdist = stack_dist[sp]
                sp -= Int32(1)
                if cdist <= thresh_pop
                    curr = cand
                    found_next = true
                    break
                end
            end
            if !found_next
                break
            end
        end

        return (Int32(0), rmax_sq)
    end
end

@inline function clip_voronoi_lbvh_all_shifts!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    sorted_indices, sorted_x, sorted_y, sorted_z,
    left_child, right_child,
    bbox_xmin, bbox_xmax, bbox_ymin, bbox_ymax, bbox_zmin, bbox_zmax,
    node_mask,
    stack_node, stack_dist,
    n_points::Int32,
    local_idx::Int32,
    global_cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    lx::Float64, ly::Float64, lz::Float64,
    domain::AbstractDomain,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
    site_filter::Int32,
    rmax_sq_in::Float64,
    r_cap_sq::Float64,
    skip_below_sq::Float64,
    max_planes::Int32,
    max_vertices::Int32,
)
    rmax_sq = rmax_sq_in
    n_sx = domain.periodic_x ? Int32(3) : Int32(1)
    n_sy = domain.periodic_y ? Int32(3) : Int32(1)
    n_sz = domain.periodic_z ? Int32(3) : Int32(1)

    for iz in Int32(0):(n_sz - Int32(1))
        sz = iz == Int32(0) ? Int32(0) : (iz == Int32(1) ? Int32(-1) : Int32(1))
        qz = zi - Float64(sz) * lz
        for iy in Int32(0):(n_sy - Int32(1))
            sy = iy == Int32(0) ? Int32(0) : (iy == Int32(1) ? Int32(-1) : Int32(1))
            qy = yi - Float64(sy) * ly
            for ix in Int32(0):(n_sx - Int32(1))
                sx = ix == Int32(0) ? Int32(0) : (ix == Int32(1) ? Int32(-1) : Int32(1))
                qx = xi - Float64(sx) * lx
                is_zero = (sx == Int32(0)) && (sy == Int32(0)) && (sz == Int32(0))
                code, rmax_sq = clip_voronoi_lbvh_shift!(
                    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                    sorted_indices, sorted_x, sorted_y, sorted_z,
                    left_child, right_child,
                    bbox_xmin, bbox_xmax, bbox_ymin, bbox_ymax, bbox_zmin, bbox_zmax,
                    node_mask,
                    stack_node, stack_dist,
                    n_points, local_idx, global_cell_idx, qx, qy, qz, is_zero,
                    n_fluid, n_fluid_and_wall, site_filter, rmax_sq, r_cap_sq, skip_below_sq,
                    max_planes, max_vertices,
                )
                if code != Int32(0) || is_empty[local_idx]
                    return (code, rmax_sq)
                end
            end
        end
    end

    return (Int32(0), rmax_sq)
end

@kernel function clip_voronoi_cells_lbvh_kernel!(
    plane_nx,
    plane_ny,
    plane_nz,
    plane_d,
    plane_neighbor,
    plane_tag,
    n_planes,
    vert_x,
    vert_y,
    vert_z,
    vert_p1,
    vert_p2,
    vert_p3,
    n_vertices,
    cell_scale,
    is_empty,
    status_codes,
    @Const(all_x),
    @Const(all_y),
    @Const(all_z),
    @Const(sorted_indices),
    @Const(inv_leaf),
    @Const(sorted_x),
    @Const(sorted_y),
    @Const(sorted_z),
    @Const(left_child),
    @Const(right_child),
    @Const(bbox_xmin),
    @Const(bbox_xmax),
    @Const(bbox_ymin),
    @Const(bbox_ymax),
    @Const(bbox_zmin),
    @Const(bbox_zmax),
    @Const(node_mask),
    n_points::Int32,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
    init_radius::Float64,
    mirror_band::Float64,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    max_planes::Int32,
    max_vertices::Int32,
    cell_offset::Int32,
)
    local_idx = Int32(@index(Global))
    @inbounds begin
        global_cell_idx = local_idx + cell_offset
        xi = all_x[global_cell_idx]
        yi = all_y[global_cell_idx]
        zi = all_z[global_cell_idx]

        if !point_inside_domain_and_sdf(domain, sdf, xi, yi, zi)
            is_empty[local_idx] = true
            n_planes[local_idx] = Int32(0)
            n_vertices[local_idx] = Int32(0)
            cell_scale[local_idx] = 1.0
            status_codes[local_idx] = Int32(0)
            return
        end

        ub_x = is_unbounded_x(domain)
        ub_y = is_unbounded_y(domain)
        ub_z = is_unbounded_z(domain)

        lx = ub_x ? 2.0 * init_radius : (domain.xmax - domain.xmin)
        ly = ub_y ? 2.0 * init_radius : (domain.ymax - domain.ymin)
        lz = ub_z ? 2.0 * init_radius : (domain.zmax - domain.zmin)
        domain_scale = max(lx, max(ly, lz))

        lo_x = ub_x ? -init_radius : (domain.periodic_x ? -0.5 * lx : (domain.xmin - xi))
        hi_x = ub_x ?  init_radius : (domain.periodic_x ?  0.5 * lx : (domain.xmax - xi))
        lo_y = ub_y ? -init_radius : (domain.periodic_y ? -0.5 * ly : (domain.ymin - yi))
        hi_y = ub_y ?  init_radius : (domain.periodic_y ?  0.5 * ly : (domain.ymax - yi))
        lo_z = ub_z ? -init_radius : (domain.periodic_z ? -0.5 * lz : (domain.zmin - zi))
        hi_z = ub_z ?  init_radius : (domain.periodic_z ?  0.5 * lz : (domain.zmax - zi))

        nbr_x = domain.periodic_x ? global_cell_idx : Int32(0)
        nbr_y = domain.periodic_y ? global_cell_idx : Int32(0)
        nbr_z = domain.periodic_z ? global_cell_idx : Int32(0)

        init_box_bounds_cell!(
            plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
            vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
            local_idx,
            lo_x, hi_x, lo_y, hi_y, lo_z, hi_z,
            domain.tag_xmin, domain.tag_xmax,
            domain.tag_ymin, domain.tag_ymax,
            domain.tag_zmin, domain.tag_zmax,
            nbr_x, nbr_x, nbr_y, nbr_y, nbr_z, nbr_z,
        )

        code = clip_extra_portals_cell!(
            plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
            vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
            local_idx, xi, yi, zi, domain.extra_portals, max_planes, max_vertices,
        )
        if code == Int32(0)
            code = clip_planar_sdf_cell!(
                plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                local_idx, xi, yi, zi, sdf, max_planes, max_vertices,
            )
        end

        if code == Int32(0) && !is_empty[local_idx] && mirror_band > 0.0
            code = clip_self_curved_sdf_cell!(
                plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                local_idx, xi, yi, zi, sdf, sdf, mirror_band, max_planes, max_vertices,
                -global_cell_idx,
            )
        end

        if code != Int32(0) || is_empty[local_idx]
            status_codes[local_idx] = code
            return
        end

        rmax_sq = cell_max_radius_sq(vert_x, vert_y, vert_z, n_vertices, is_empty, local_idx)
        stack_node = MVector{LBVH_TRAVERSAL_STACK_CAPACITY, Int32}(undef)
        stack_dist = MVector{LBVH_TRAVERSAL_STACK_CAPACITY, Float64}(undef)
        my_leaf = inv_leaf[global_cell_idx]

        all_sites_filter = Int32(0)
        needed_sq = 4.0 * rmax_sq * (1.0 + 1.0e-12)
        d_seed_sq = lbvh_seed_radius_sq(
            sorted_indices, sorted_x, sorted_y, sorted_z,
            my_leaf, n_points, xi, yi, zi, n_fluid, n_fluid_and_wall, all_sites_filter,
        )
        r_cap_sq = isfinite(d_seed_sq) ? min(needed_sq, 6.25 * d_seed_sq) : needed_sq
        if isfinite(d_seed_sq)
            seed_lo = max(Int32(1), my_leaf - Int32(6))
            seed_hi = min(n_points, my_leaf + Int32(6))
            for seed_leaf in seed_lo:seed_hi
                if seed_leaf == my_leaf
                    continue
                end
                code, rmax_sq = clip_lbvh_leaf!(
                    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                    sorted_indices, sorted_x, sorted_y, sorted_z,
                    local_idx, global_cell_idx, xi, yi, zi, true,
                    n_fluid, n_fluid_and_wall, all_sites_filter, seed_leaf,
                    rmax_sq, r_cap_sq, 0.0, max_planes, max_vertices,
                )
                if code != Int32(0) || is_empty[local_idx]
                    status_codes[local_idx] = code
                    return
                end
            end
            r_cap_sq = min(r_cap_sq, 4.0 * rmax_sq * (1.0 + 1.0e-12))
        end
        prev_cap_sq = 0.0
        while true
            skip_below = prev_cap_sq * (1.0 - 1.0e-12)
            code, rmax_sq = clip_voronoi_lbvh_all_shifts!(
                plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                sorted_indices, sorted_x, sorted_y, sorted_z,
                left_child, right_child,
                bbox_xmin, bbox_xmax, bbox_ymin, bbox_ymax, bbox_zmin, bbox_zmax,
                node_mask,
                stack_node, stack_dist,
                n_points, local_idx, global_cell_idx, xi, yi, zi, lx, ly, lz, domain,
                n_fluid, n_fluid_and_wall, all_sites_filter, rmax_sq, r_cap_sq, skip_below,
                max_planes, max_vertices,
            )
            if code != Int32(0) || is_empty[local_idx]
                status_codes[local_idx] = code
                return
            end
            needed_sq = 4.0 * rmax_sq * (1.0 + 1.0e-12)
            if r_cap_sq >= needed_sq
                break
            end
            prev_cap_sq = r_cap_sq
            r_cap_sq = min(needed_sq, max(4.0 * r_cap_sq, needed_sq * 1.0e-12))
        end

        if !is_empty[local_idx]
            cell_scale[local_idx] = max(sqrt(rmax_sq), 1.0e-12 * domain_scale)
        end
        status_codes[local_idx] = Int32(0)
    end
end
