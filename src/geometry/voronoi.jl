"""
    init_box_bounds_cell!(..., cell_idx, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, ...)

Initialize cell `cell_idx` in `PolyhedronWorkspace` as an axis-aligned box
`[lo_x, hi_x] x [lo_y, hi_y] x [lo_z, hi_z]` in local generator-centered
coordinates with per-face tags and neighbor IDs.
"""
@inline function init_box_bounds_cell!(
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
    cell_idx::Int32,
    lo_x::Float64,
    hi_x::Float64,
    lo_y::Float64,
    hi_y::Float64,
    lo_z::Float64,
    hi_z::Float64,
    tag_xmin::UInt8,
    tag_xmax::UInt8,
    tag_ymin::UInt8,
    tag_ymax::UInt8,
    tag_zmin::UInt8,
    tag_zmax::UInt8,
    nbr_xmin::Int32,
    nbr_xmax::Int32,
    nbr_ymin::Int32,
    nbr_ymax::Int32,
    nbr_zmin::Int32,
    nbr_zmax::Int32,
)
    @inbounds begin
        plane_nx[cell_idx, 1] = -1.0; plane_ny[cell_idx, 1] =  0.0; plane_nz[cell_idx, 1] =  0.0; plane_d[cell_idx, 1] =  lo_x
        plane_nx[cell_idx, 2] =  1.0; plane_ny[cell_idx, 2] =  0.0; plane_nz[cell_idx, 2] =  0.0; plane_d[cell_idx, 2] = -hi_x
        plane_nx[cell_idx, 3] =  0.0; plane_ny[cell_idx, 3] = -1.0; plane_nz[cell_idx, 3] =  0.0; plane_d[cell_idx, 3] =  lo_y
        plane_nx[cell_idx, 4] =  0.0; plane_ny[cell_idx, 4] =  1.0; plane_nz[cell_idx, 4] =  0.0; plane_d[cell_idx, 4] = -hi_y
        plane_nx[cell_idx, 5] =  0.0; plane_ny[cell_idx, 5] =  0.0; plane_nz[cell_idx, 5] = -1.0; plane_d[cell_idx, 5] =  lo_z
        plane_nx[cell_idx, 6] =  0.0; plane_ny[cell_idx, 6] =  0.0; plane_nz[cell_idx, 6] =  1.0; plane_d[cell_idx, 6] = -hi_z

        plane_neighbor[cell_idx, 1] = nbr_xmin; plane_tag[cell_idx, 1] = tag_xmin
        plane_neighbor[cell_idx, 2] = nbr_xmax; plane_tag[cell_idx, 2] = tag_xmax
        plane_neighbor[cell_idx, 3] = nbr_ymin; plane_tag[cell_idx, 3] = tag_ymin
        plane_neighbor[cell_idx, 4] = nbr_ymax; plane_tag[cell_idx, 4] = tag_ymax
        plane_neighbor[cell_idx, 5] = nbr_zmin; plane_tag[cell_idx, 5] = tag_zmin
        plane_neighbor[cell_idx, 6] = nbr_zmax; plane_tag[cell_idx, 6] = tag_zmax
        n_planes[cell_idx] = Int32(6)

        vert_x[cell_idx, 1] = lo_x; vert_y[cell_idx, 1] = lo_y; vert_z[cell_idx, 1] = lo_z; vert_p1[cell_idx, 1] = Int32(1); vert_p2[cell_idx, 1] = Int32(5); vert_p3[cell_idx, 1] = Int32(3)
        vert_x[cell_idx, 2] = hi_x; vert_y[cell_idx, 2] = lo_y; vert_z[cell_idx, 2] = lo_z; vert_p1[cell_idx, 2] = Int32(2); vert_p2[cell_idx, 2] = Int32(3); vert_p3[cell_idx, 2] = Int32(5)
        vert_x[cell_idx, 3] = hi_x; vert_y[cell_idx, 3] = hi_y; vert_z[cell_idx, 3] = lo_z; vert_p1[cell_idx, 3] = Int32(2); vert_p2[cell_idx, 3] = Int32(5); vert_p3[cell_idx, 3] = Int32(4)
        vert_x[cell_idx, 4] = lo_x; vert_y[cell_idx, 4] = hi_y; vert_z[cell_idx, 4] = lo_z; vert_p1[cell_idx, 4] = Int32(1); vert_p2[cell_idx, 4] = Int32(4); vert_p3[cell_idx, 4] = Int32(5)
        vert_x[cell_idx, 5] = lo_x; vert_y[cell_idx, 5] = lo_y; vert_z[cell_idx, 5] = hi_z; vert_p1[cell_idx, 5] = Int32(6); vert_p2[cell_idx, 5] = Int32(1); vert_p3[cell_idx, 5] = Int32(3)
        vert_x[cell_idx, 6] = hi_x; vert_y[cell_idx, 6] = lo_y; vert_z[cell_idx, 6] = hi_z; vert_p1[cell_idx, 6] = Int32(6); vert_p2[cell_idx, 6] = Int32(3); vert_p3[cell_idx, 6] = Int32(2)
        vert_x[cell_idx, 7] = hi_x; vert_y[cell_idx, 7] = hi_y; vert_z[cell_idx, 7] = hi_z; vert_p1[cell_idx, 7] = Int32(6); vert_p2[cell_idx, 7] = Int32(2); vert_p3[cell_idx, 7] = Int32(4)
        vert_x[cell_idx, 8] = lo_x; vert_y[cell_idx, 8] = hi_y; vert_z[cell_idx, 8] = hi_z; vert_p1[cell_idx, 8] = Int32(6); vert_p2[cell_idx, 8] = Int32(4); vert_p3[cell_idx, 8] = Int32(1)

        n_vertices[cell_idx] = Int32(8)
        cell_scale[cell_idx] = max(hi_x - lo_x, max(hi_y - lo_y, hi_z - lo_z))
        is_empty[cell_idx] = false
    end
    return nothing
end

@inline function cell_max_radius_sq(vert_x, vert_y, vert_z, n_vertices, is_empty, cell_idx::Int32)
    @inbounds begin
        if is_empty[cell_idx]
            return 0.0
        end
        nv = n_vertices[cell_idx]
        rmax_sq = 0.0
        for v in Int32(1):nv
            vx = vert_x[cell_idx, v]
            vy = vert_y[cell_idx, v]
            vz = vert_z[cell_idx, v]
            r2 = vx * vx + vy * vy + vz * vz
            if r2 > rmax_sq
                rmax_sq = r2
            end
        end
        return rmax_sq
    end
end

@inline function count_ghosts_for_sdf(
    sdf::AbstractFluidSDF,
    full_sdf::AbstractFluidSDF,
    x::Float64,
    y::Float64,
    z::Float64,
    band::Float64,
)
    ok, _, _, _ = try_mirror_ghost(sdf, full_sdf, x, y, z, band)
    return ok ? Int32(1) : Int32(0)
end

@inline count_ghosts_for_sdf(
    sdf::CompositeSDF,
    full_sdf::AbstractFluidSDF,
    x::Float64,
    y::Float64,
    z::Float64,
    band::Float64,
) = _count_ghosts_tuple(sdf.components, full_sdf, x, y, z, band)

@inline _count_ghosts_tuple(::Tuple{}, full_sdf, x, y, z, band) = Int32(0)
@inline function _count_ghosts_tuple(t::Tuple, full_sdf, x, y, z, band)
    return count_ghosts_for_sdf(first(t), full_sdf, x, y, z, band) +
           _count_ghosts_tuple(Base.tail(t), full_sdf, x, y, z, band)
end

@inline function write_ghosts_for_sdf!(
    all_x,
    all_y,
    all_z,
    write_pos::Int32,
    sdf::AbstractFluidSDF,
    full_sdf::AbstractFluidSDF,
    domain::AbstractDomain,
    x::Float64,
    y::Float64,
    z::Float64,
    band::Float64,
)
    ok, mx, my, mz = try_mirror_ghost(sdf, full_sdf, x, y, z, band)
    if ok
        @inbounds begin
            all_x[write_pos] = wrap_periodic_coord(mx, domain.xmin, domain.xmax, domain.periodic_x)
            all_y[write_pos] = wrap_periodic_coord(my, domain.ymin, domain.ymax, domain.periodic_y)
            all_z[write_pos] = wrap_periodic_coord(mz, domain.zmin, domain.zmax, domain.periodic_z)
        end
        return write_pos + Int32(1)
    end
    return write_pos
end

@inline write_ghosts_for_sdf!(
    all_x,
    all_y,
    all_z,
    write_pos::Int32,
    sdf::CompositeSDF,
    full_sdf::AbstractFluidSDF,
    domain::AbstractDomain,
    x::Float64,
    y::Float64,
    z::Float64,
    band::Float64,
) = _write_ghosts_tuple!(all_x, all_y, all_z, write_pos, sdf.components, full_sdf, domain, x, y, z, band)

@inline _write_ghosts_tuple!(all_x, all_y, all_z, write_pos::Int32, ::Tuple{}, full_sdf, domain, x, y, z, band) = write_pos
@inline function _write_ghosts_tuple!(all_x, all_y, all_z, write_pos::Int32, t::Tuple, full_sdf, domain, x, y, z, band)
    next_pos = write_ghosts_for_sdf!(all_x, all_y, all_z, write_pos, first(t), full_sdf, domain, x, y, z, band)
    return _write_ghosts_tuple!(all_x, all_y, all_z, next_pos, Base.tail(t), full_sdf, domain, x, y, z, band)
end

@kernel function count_curved_ghosts_kernel!(
    ghost_counts,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    band::Float64,
)
    idx = Int32(@index(Global))
    @inbounds begin
        x = gen_x[idx]
        y = gen_y[idx]
        z = gen_z[idx]
        if point_inside_domain_and_sdf(domain, sdf, x, y, z)
            ghost_counts[idx] = count_ghosts_for_sdf(sdf, sdf, x, y, z, band)
        else
            ghost_counts[idx] = Int32(0)
        end
    end
end

@kernel function scatter_fluid_and_ghosts_kernel!(
    all_x,
    all_y,
    all_z,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(ghost_counts),
    @Const(ghost_ends),
    ghost_source,
    n_fluid::Int32,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    band::Float64,
)
    idx = Int32(@index(Global))
    @inbounds begin
        x = gen_x[idx]
        y = gen_y[idx]
        z = gen_z[idx]
        all_x[idx] = x
        all_y[idx] = y
        all_z[idx] = z
        gc = ghost_counts[idx]
        if gc > Int32(0)
            first_ghost = Int32(ghost_ends[idx]) - gc + Int32(1)
            start_pos = Int32(n_fluid) + first_ghost
            write_ghosts_for_sdf!(all_x, all_y, all_z, start_pos, sdf, sdf, domain, x, y, z, band)
            for g in first_ghost:(first_ghost + gc - Int32(1))
                ghost_source[g] = idx
            end
        end
    end
end

@inline function clip_extra_portals_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    ::Tuple{},
    max_planes::Int32, max_vertices::Int32,
)
    return Int32(0)
end

@inline function clip_extra_portals_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    portals::Tuple,
    max_planes::Int32, max_vertices::Int32,
)
    p = first(portals)
    d_loc = p.nx * xi + p.ny * yi + p.nz * zi + p.d
    code = clip_cell_halfspace!(
        plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
        vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
        cell_idx, p.nx, p.ny, p.nz, d_loc, Int32(0), p.tag, max_planes, max_vertices,
    )
    if code != Int32(0)
        return code
    end
    return clip_extra_portals_cell!(
        plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
        vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
        cell_idx, xi, yi, zi, Base.tail(portals), max_planes, max_vertices,
    )
end

@inline function clip_planar_sdf_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    s::PlaneSDF,
    max_planes::Int32, max_vertices::Int32,
)
    d_loc = s.nx * xi + s.ny * yi + s.nz * zi + s.d
    return clip_cell_halfspace!(
        plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
        vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
        cell_idx, s.nx, s.ny, s.nz, d_loc, Int32(0), FACE_SOLID_WALL, max_planes, max_vertices,
    )
end

@inline function clip_planar_sdf_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    ::AbstractFluidSDF,
    max_planes::Int32, max_vertices::Int32,
)
    return Int32(0)
end

@inline function clip_planar_sdf_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    c::CompositeSDF,
    max_planes::Int32, max_vertices::Int32,
)
    return _clip_planar_tuple_cell!(
        plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
        vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
        cell_idx, xi, yi, zi, c.components, max_planes, max_vertices,
    )
end

@inline function _clip_planar_tuple_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    ::Tuple{},
    max_planes::Int32, max_vertices::Int32,
)
    return Int32(0)
end

@inline function _clip_planar_tuple_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    t::Tuple,
    max_planes::Int32, max_vertices::Int32,
)
    code = clip_planar_sdf_cell!(
        plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
        vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
        cell_idx, xi, yi, zi, first(t), max_planes, max_vertices,
    )
    if code != Int32(0)
        return code
    end
    return _clip_planar_tuple_cell!(
        plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
        vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
        cell_idx, xi, yi, zi, Base.tail(t), max_planes, max_vertices,
    )
end

@inline function clip_self_curved_sdf_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    comp::AbstractFluidSDF,
    full_sdf::AbstractFluidSDF,
    band::Float64,
    max_planes::Int32, max_vertices::Int32,
    wall_source_code::Int32 = Int32(0),
)
    ok, mx, my, mz = try_mirror_ghost(comp, full_sdf, xi, yi, zi, band)
    if !ok
        return Int32(0)
    end
    rx = mx - xi
    ry = my - yi
    rz = mz - zi
    dist_sq = rx * rx + ry * ry + rz * rz
    if dist_sq <= 1.0e-28
        return Int32(0)
    end
    dist = sqrt(dist_sq)
    inv_dist = 1.0 / dist
    return clip_cell_halfspace!(
        plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
        vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
        cell_idx, rx * inv_dist, ry * inv_dist, rz * inv_dist, -0.5 * dist,
        wall_source_code, FACE_SOLID_WALL, max_planes, max_vertices,
    )
end

@inline function clip_self_curved_sdf_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    c::CompositeSDF,
    full_sdf::AbstractFluidSDF,
    band::Float64,
    max_planes::Int32, max_vertices::Int32,
    wall_source_code::Int32 = Int32(0),
)
    return _clip_self_curved_tuple_cell!(
        plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
        vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
        cell_idx, xi, yi, zi, c.components, full_sdf, band, max_planes, max_vertices, wall_source_code,
    )
end

@inline function _clip_self_curved_tuple_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    ::Tuple{},
    full_sdf::AbstractFluidSDF,
    band::Float64,
    max_planes::Int32, max_vertices::Int32,
    wall_source_code::Int32 = Int32(0),
)
    return Int32(0)
end

@inline function _clip_self_curved_tuple_cell!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    t::Tuple,
    full_sdf::AbstractFluidSDF,
    band::Float64,
    max_planes::Int32, max_vertices::Int32,
    wall_source_code::Int32 = Int32(0),
)
    code = clip_self_curved_sdf_cell!(
        plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
        vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
        cell_idx, xi, yi, zi, first(t), full_sdf, band, max_planes, max_vertices, wall_source_code,
    )
    if code != Int32(0) || is_empty[cell_idx]
        return code
    end
    return _clip_self_curved_tuple_cell!(
        plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
        vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
        cell_idx, xi, yi, zi, Base.tail(t), full_sdf, band, max_planes, max_vertices, wall_source_code,
    )
end

@inline function axis_interval_dist_sq(coord::Float64, box_lo::Float64, box_hi::Float64)
    if coord < box_lo
        d = box_lo - coord
        return d * d
    elseif coord > box_hi
        d = coord - box_hi
        return d * d
    else
        return 0.0
    end
end

@inline function ring_axis_min_dist(
    ring::Int32,
    frac::Float64,
    step::Float64,
    da_min::Int32,
    da_max::Int32,
)
    d_pos = ring <= da_max ? max(0.0, (Float64(ring) - frac) * step) : Inf
    d_neg = (-ring) >= da_min ? max(0.0, (Float64(ring) - 1.0 + frac) * step) : Inf
    return min(d_pos, d_neg)
end

@kernel function copy_sites_offset_kernel!(
    dst_x,
    dst_y,
    dst_z,
    @Const(src_x),
    @Const(src_y),
    @Const(src_z),
    offset::Int32,
)
    idx = Int32(@index(Global))
    @inbounds begin
        dst_x[offset + idx] = src_x[idx]
        dst_y[offset + idx] = src_y[idx]
        dst_z[offset + idx] = src_z[idx]
    end
end

const DEFAULT_VORONOI_CHUNK_SIZE = Int32(131072)

"""
    VoronoiCellCapacityError(status, cell)

Thrown when at least one Voronoi cell needs more clipping planes (`status == 1`)
or polyhedron vertices (`status == 2`) than the configured `max_planes` /
`max_vertices` of the clipper. `cell` is the 1-based index of the first
offending cell (0 when unknown). `build_voronoi_compact` catches it and retries
the build with the Julia clipper at larger capacities while they remain below
the hard bitmask limits `MAX_CLIPPER_PLANES` / `MAX_CLIPPER_VERTICES`.
"""
struct VoronoiCellCapacityError <: Exception
    status::Int
    cell::Int
end

VoronoiCellCapacityError(status::Integer) = VoronoiCellCapacityError(Int(status), 0)

function Base.showerror(io::IO, e::VoronoiCellCapacityError)
    limit = e.status == 1 ? "max_planes" : "max_vertices"
    location = e.cell > 0 ? "Voronoi cell $(e.cell)" : "a Voronoi cell"
    print(io, "VoronoiCellCapacityError: $location exceeded the clipper's $limit (status $(e.status)).")
end

"""
    throw_voronoi_status_error(max_status, context; cell=0)

Raise `VoronoiCellCapacityError` for capacity overflows (`1`, `2`) and a plain
error for any other non-zero clipper status code.
"""
function throw_voronoi_status_error(max_status::Integer, context::AbstractString; cell::Integer = 0)
    (max_status == 1 || max_status == 2) && throw(VoronoiCellCapacityError(Int(max_status), Int(cell)))
    error("$context reported non-zero status code ($max_status)$(cell > 0 ? " at cell $cell" : "").")
end

"""
    check_voronoi_status_codes(status_codes, context; cell_offset=0)

Scan per-cell clipper status codes and raise through
`throw_voronoi_status_error` when any is non-zero, reporting the first cell
(shifted by `cell_offset`) that carries the largest code.
"""
function check_voronoi_status_codes(status_codes::AbstractVector{Int32}, context::AbstractString; cell_offset::Integer = 0)
    max_status = Int(maximum(abs, status_codes; init = Int32(0)))
    max_status == 0 && return nothing
    host_codes = Array(status_codes)
    first_cell = findfirst(code -> abs(code) == max_status, host_codes)
    throw_voronoi_status_error(max_status, context; cell = Int(cell_offset) + something(first_cell, 0))
end

@inline function clip_voronoi_ring_pass!(
    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
    all_x, all_y, all_z,
    sorted_indices, bucket_start, bucket_end,
    local_idx::Int32,
    global_cell_idx::Int32,
    xi::Float64, yi::Float64, zi::Float64,
    gx::Int32, gy::Int32, gz::Int32,
    gxmin::Float64, gymin::Float64, gzmin::Float64,
    gdx::Float64, gdy::Float64, gdz::Float64,
    gnx::Int32, gny::Int32, gnz::Int32,
    lx::Float64, ly::Float64, lz::Float64,
    domain::AbstractDomain,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
    ring::Int32,
    da_min_x::Int32, da_max_x::Int32,
    da_min_y::Int32, da_max_y::Int32,
    da_min_z::Int32, da_max_z::Int32,
    rmax_sq_in::Float64,
    site_filter::Int32,
    max_planes::Int32,
    max_vertices::Int32,
)
    @inbounds begin
        rmax_sq = rmax_sq_in
        dx_lo = max(-ring, da_min_x)
        dx_hi = min(ring, da_max_x)
        dy_lo = max(-ring, da_min_y)
        dy_hi = min(ring, da_max_y)
        dz_lo = max(-ring, da_min_z)
        dz_hi = min(ring, da_max_z)

        for dz in dz_lo:dz_hi
            vz = gz + dz
            wrap_z = domain.periodic_z ? fld(vz, gnz) : Int32(0)
            wz = vz - wrap_z * gnz
            shift_z = Float64(wrap_z) * lz
            bz_lo = gzmin + Float64(vz) * gdz
            bz_hi = bz_lo + gdz
            dist_z_sq = axis_interval_dist_sq(zi, bz_lo, bz_hi)
            if dist_z_sq > 4.0 * rmax_sq * (1.0 + 1.0e-12)
                continue
            end
            on_shell_z = (dz == ring) || (dz == -ring)

            for dy in dy_lo:dy_hi
                vy = gy + dy
                wrap_y = domain.periodic_y ? fld(vy, gny) : Int32(0)
                wy = vy - wrap_y * gny
                shift_y = Float64(wrap_y) * ly
                by_lo = gymin + Float64(vy) * gdy
                by_hi = by_lo + gdy
                dist_yz_sq = dist_z_sq + axis_interval_dist_sq(yi, by_lo, by_hi)
                if dist_yz_sq > 4.0 * rmax_sq * (1.0 + 1.0e-12)
                    continue
                end
                on_shell_yz = on_shell_z || (dy == ring) || (dy == -ring)

                for dx in dx_lo:dx_hi
                    if ring > Int32(0) && !on_shell_yz && (dx != ring) && (dx != -ring)
                        continue
                    end
                    vx = gx + dx
                    wrap_x = domain.periodic_x ? fld(vx, gnx) : Int32(0)
                    wx = vx - wrap_x * gnx
                    shift_x = Float64(wrap_x) * lx
                    bx_lo = gxmin + Float64(vx) * gdx
                    bx_hi = bx_lo + gdx
                    bdist_sq = dist_yz_sq + axis_interval_dist_sq(xi, bx_lo, bx_hi)
                    if bdist_sq > 4.0 * rmax_sq * (1.0 + 1.0e-12)
                        continue
                    end

                    b = flat_bucket_index(wx, wy, wz, gnx, gny)
                    b_start = bucket_start[b]
                    b_end = bucket_end[b]
                    if b_start <= Int32(0)
                        continue
                    end

                    is_zero_shift = (wrap_x == Int32(0)) && (wrap_y == Int32(0)) && (wrap_z == Int32(0))

                    for s in b_start:b_end
                        k = sorted_indices[s]
                        if is_zero_shift && k == global_cell_idx
                            continue
                        end
                        if site_filter != Int32(0)
                            is_wall_ghost = (k > n_fluid) && (k <= n_fluid_and_wall)
                            if (site_filter == Int32(1) && is_wall_ghost) || (site_filter == Int32(2) && !is_wall_ghost)
                                continue
                            end
                        end

                        rx = (all_x[k] + shift_x) - xi
                        ry = (all_y[k] + shift_y) - yi
                        rz = (all_z[k] + shift_z) - zi
                        dist_sq = rx * rx + ry * ry + rz * rz

                        if dist_sq <= 1.0e-28 || dist_sq > 4.0 * rmax_sq * (1.0 + 1.0e-12)
                            continue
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
                        rmax_sq = cell_max_radius_sq(vert_x, vert_y, vert_z, n_vertices, is_empty, local_idx)
                    end
                end
            end
        end
        return (Int32(0), rmax_sq)
    end
end

@kernel function clip_voronoi_cells_kernel!(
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
    @Const(bucket_start),
    @Const(bucket_end),
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    gdx::Float64,
    gdy::Float64,
    gdz::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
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

        gx = grid_bucket_coord(xi, gxmin, ginv_dx, gnx, domain.periodic_x)
        gy = grid_bucket_coord(yi, gymin, ginv_dy, gny, domain.periodic_y)
        gz = grid_bucket_coord(zi, gzmin, ginv_dz, gnz, domain.periodic_z)

        frac_x = clamp((xi - (gxmin + Float64(gx) * gdx)) * ginv_dx, 0.0, 1.0)
        frac_y = clamp((yi - (gymin + Float64(gy) * gdy)) * ginv_dy, 0.0, 1.0)
        frac_z = clamp((zi - (gzmin + Float64(gz) * gdz)) * ginv_dz, 0.0, 1.0)

        da_min_x = domain.periodic_x ? -gnx : -gx
        da_max_x = domain.periodic_x ?  gnx : (gnx - Int32(1) - gx)
        da_min_y = domain.periodic_y ? -gny : -gy
        da_max_y = domain.periodic_y ?  gny : (gny - Int32(1) - gy)
        da_min_z = domain.periodic_z ? -gnz : -gz
        da_max_z = domain.periodic_z ?  gnz : (gnz - Int32(1) - gz)

        max_ring_x = max(-da_min_x, da_max_x)
        max_ring_y = max(-da_min_y, da_max_y)
        max_ring_z = max(-da_min_z, da_max_z)
        max_ring = max(max_ring_x, max(max_ring_y, max_ring_z))

        has_wall_ghosts = n_fluid_and_wall > n_fluid
        if has_wall_ghosts
            init_ring_hi = min(Int32(1), max_ring)
            for ring in Int32(0):init_ring_hi
                if ring > Int32(0)
                    min_rx = ring_axis_min_dist(ring, frac_x, gdx, da_min_x, da_max_x)
                    min_ry = ring_axis_min_dist(ring, frac_y, gdy, da_min_y, da_max_y)
                    min_rz = ring_axis_min_dist(ring, frac_z, gdz, da_min_z, da_max_z)
                    ring_min_d = min(min_rx, min(min_ry, min_rz))
                    if isinf(ring_min_d) || (ring_min_d * ring_min_d > 4.0 * rmax_sq * (1.0 + 1.0e-12))
                        break
                    end
                end
                code, rmax_sq = clip_voronoi_ring_pass!(
                    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                    all_x, all_y, all_z, sorted_indices, bucket_start, bucket_end,
                    local_idx, global_cell_idx, xi, yi, zi, gx, gy, gz, gxmin, gymin, gzmin, gdx, gdy, gdz,
                    gnx, gny, gnz, lx, ly, lz, domain, n_fluid, n_fluid_and_wall,
                    ring, da_min_x, da_max_x, da_min_y, da_max_y, da_min_z, da_max_z,
                    rmax_sq, Int32(1), max_planes, max_vertices,
                )
                if code != Int32(0) || is_empty[local_idx]
                    status_codes[local_idx] = code
                    return
                end
            end

            for ring in Int32(0):init_ring_hi
                if ring > Int32(0)
                    min_rx = ring_axis_min_dist(ring, frac_x, gdx, da_min_x, da_max_x)
                    min_ry = ring_axis_min_dist(ring, frac_y, gdy, da_min_y, da_max_y)
                    min_rz = ring_axis_min_dist(ring, frac_z, gdz, da_min_z, da_max_z)
                    ring_min_d = min(min_rx, min(min_ry, min_rz))
                    if isinf(ring_min_d) || (ring_min_d * ring_min_d > 4.0 * rmax_sq * (1.0 + 1.0e-12))
                        break
                    end
                end
                code, rmax_sq = clip_voronoi_ring_pass!(
                    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                    all_x, all_y, all_z, sorted_indices, bucket_start, bucket_end,
                    local_idx, global_cell_idx, xi, yi, zi, gx, gy, gz, gxmin, gymin, gzmin, gdx, gdy, gdz,
                    gnx, gny, gnz, lx, ly, lz, domain, n_fluid, n_fluid_and_wall,
                    ring, da_min_x, da_max_x, da_min_y, da_max_y, da_min_z, da_max_z,
                    rmax_sq, Int32(2), max_planes, max_vertices,
                )
                if code != Int32(0) || is_empty[local_idx]
                    status_codes[local_idx] = code
                    return
                end
            end

            for ring in Int32(2):max_ring
                min_rx = ring_axis_min_dist(ring, frac_x, gdx, da_min_x, da_max_x)
                min_ry = ring_axis_min_dist(ring, frac_y, gdy, da_min_y, da_max_y)
                min_rz = ring_axis_min_dist(ring, frac_z, gdz, da_min_z, da_max_z)
                ring_min_d = min(min_rx, min(min_ry, min_rz))
                if isinf(ring_min_d) || (ring_min_d * ring_min_d > 4.0 * rmax_sq * (1.0 + 1.0e-12))
                    break
                end
                code, rmax_sq = clip_voronoi_ring_pass!(
                    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                    all_x, all_y, all_z, sorted_indices, bucket_start, bucket_end,
                    local_idx, global_cell_idx, xi, yi, zi, gx, gy, gz, gxmin, gymin, gzmin, gdx, gdy, gdz,
                    gnx, gny, gnz, lx, ly, lz, domain, n_fluid, n_fluid_and_wall,
                    ring, da_min_x, da_max_x, da_min_y, da_max_y, da_min_z, da_max_z,
                    rmax_sq, Int32(1), max_planes, max_vertices,
                )
                if code != Int32(0) || is_empty[local_idx]
                    status_codes[local_idx] = code
                    return
                end
                if ring_min_d * ring_min_d > 4.0 * rmax_sq * (1.0 + 1.0e-12)
                    break
                end
                code, rmax_sq = clip_voronoi_ring_pass!(
                    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                    all_x, all_y, all_z, sorted_indices, bucket_start, bucket_end,
                    local_idx, global_cell_idx, xi, yi, zi, gx, gy, gz, gxmin, gymin, gzmin, gdx, gdy, gdz,
                    gnx, gny, gnz, lx, ly, lz, domain, n_fluid, n_fluid_and_wall,
                    ring, da_min_x, da_max_x, da_min_y, da_max_y, da_min_z, da_max_z,
                    rmax_sq, Int32(2), max_planes, max_vertices,
                )
                if code != Int32(0) || is_empty[local_idx]
                    status_codes[local_idx] = code
                    return
                end
            end
        else
            for ring in Int32(0):max_ring
                if ring > Int32(0)
                    min_rx = ring_axis_min_dist(ring, frac_x, gdx, da_min_x, da_max_x)
                    min_ry = ring_axis_min_dist(ring, frac_y, gdy, da_min_y, da_max_y)
                    min_rz = ring_axis_min_dist(ring, frac_z, gdz, da_min_z, da_max_z)
                    ring_min_d = min(min_rx, min(min_ry, min_rz))
                    if isinf(ring_min_d) || (ring_min_d * ring_min_d > 4.0 * rmax_sq * (1.0 + 1.0e-12))
                        break
                    end
                end
                code, rmax_sq = clip_voronoi_ring_pass!(
                    plane_nx, plane_ny, plane_nz, plane_d, plane_neighbor, plane_tag, n_planes,
                    vert_x, vert_y, vert_z, vert_p1, vert_p2, vert_p3, n_vertices, cell_scale, is_empty,
                    all_x, all_y, all_z, sorted_indices, bucket_start, bucket_end,
                    local_idx, global_cell_idx, xi, yi, zi, gx, gy, gz, gxmin, gymin, gzmin, gdx, gdy, gdz,
                    gnx, gny, gnz, lx, ly, lz, domain, n_fluid, n_fluid_and_wall,
                    ring, da_min_x, da_max_x, da_min_y, da_max_y, da_min_z, da_max_z,
                    rmax_sq, Int32(0), max_planes, max_vertices,
                )
                if code != Int32(0) || is_empty[local_idx]
                    status_codes[local_idx] = code
                    return
                end
            end
        end

        if !is_empty[local_idx]
            cell_scale[local_idx] = max(sqrt(rmax_sq), 1.0e-12 * domain_scale)
        end
        status_codes[local_idx] = Int32(0)
    end
end

@inline function resolve_voronoi_spatial_index(spatial_index::Symbol)
    if spatial_index === :auto || spatial_index === :lbvh
        return :lbvh
    elseif spatial_index === :grid
        return :grid
    else
        error("Unsupported spatial_index=$(repr(spatial_index)). Expected :auto, :lbvh, or :grid.")
    end
end

"""
    prepare_voronoi_sites_and_index(backend, gen_x, gen_y, gen_z, domain; sdf=EmptySDF(), mirror_band=0.0, target_per_cell=4.0, ambient_x=nothing, ambient_y=nothing, ambient_z=nothing, init_radius=0.0, spatial_index=:auto) -> NamedTuple

Assemble the combined fluid + curved-wall mirror-ghost + virtual-ambient site
arrays and build the selected on-device spatial search index (`MortonLBVH` for
`:auto`/`:lbvh`, or uniform `SpatialGrid` for `:grid`) so both single-pass and
chunked Voronoi construction share identical site ordering and indexing.
"""
function prepare_voronoi_sites_and_index(
    backend,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    domain::AbstractDomain;
    sdf::AbstractFluidSDF = EmptySDF(),
    mirror_band::Float64 = 0.0,
    target_per_cell::Float64 = 4.0,
    ambient_x::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_y::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_z::Union{Nothing, AbstractVector{Float64}} = nothing,
    init_radius::Float64 = 0.0,
    spatial_index::Symbol = :auto,
)
    n_fluid = length(gen_x)
    length(gen_y) == n_fluid || error("gen_y length must match gen_x length.")
    length(gen_z) == n_fluid || error("gen_z length must match gen_x length.")

    n_amb = ambient_x === nothing ? 0 : length(ambient_x)
    if n_amb > 0
        ambient_y !== nothing && ambient_z !== nothing || error("ambient_x, ambient_y, and ambient_z must all be provided together.")
        length(ambient_y) == n_amb && length(ambient_z) == n_amb || error("ambient coordinate arrays must have identical lengths.")
    end

    h_est = estimate_cloud_spacing(gen_x, gen_y, gen_z, domain)
    n_ghosts = 0
    ghost_counts = nothing
    ghost_ends = nothing
    band = 0.0
    if count_curved_components(sdf) > Int32(0)
        band = mirror_band > 0.0 ? mirror_band : 3.0 * h_est

        ghost_counts = allocate_device(backend, Int32, n_fluid)
        count_curved_ghosts_kernel!(backend)(
            ghost_counts,
            gen_x,
            gen_y,
            gen_z,
            domain,
            sdf,
            band;
            ndrange = n_fluid,
        )
        ghost_ends = cumsum(ghost_counts)
        n_ghosts = Int(sum(ghost_counts))
    end

    n_fluid_and_wall = n_fluid + n_ghosts
    n_total = n_fluid_and_wall + n_amb
    ghost_source = allocate_device(backend, Int32, max(n_ghosts, 1))

    owned_all_sites = (n_ghosts > 0 || n_amb > 0)
    if owned_all_sites
        all_x = allocate_device(backend, Float64, n_total)
        all_y = allocate_device(backend, Float64, n_total)
        all_z = allocate_device(backend, Float64, n_total)
        if n_ghosts > 0
            scatter_fluid_and_ghosts_kernel!(backend)(
                all_x,
                all_y,
                all_z,
                gen_x,
                gen_y,
                gen_z,
                ghost_counts,
                ghost_ends,
                ghost_source,
                Int32(n_fluid),
                domain,
                sdf,
                band;
                ndrange = n_fluid,
            )
            free_device_array!(ghost_counts)
            free_device_array!(ghost_ends)
        else
            copy_sites_offset_kernel!(backend)(
                all_x,
                all_y,
                all_z,
                gen_x,
                gen_y,
                gen_z,
                Int32(0);
                ndrange = n_fluid,
            )
        end
        if n_amb > 0
            copy_sites_offset_kernel!(backend)(
                all_x,
                all_y,
                all_z,
                ambient_x,
                ambient_y,
                ambient_z,
                Int32(n_fluid_and_wall);
                ndrange = n_amb,
            )
        end
    else
        all_x = gen_x
        all_y = gen_y
        all_z = gen_z
    end

    idx_mode = resolve_voronoi_spatial_index(spatial_index)
    search_index = if idx_mode === :lbvh
        build_morton_lbvh(
            backend, all_x, all_y, all_z, domain;
            n_fluid = n_fluid,
            n_fluid_and_wall = n_fluid_and_wall,
        )
    else
        build_spatial_grid(backend, all_x, all_y, all_z, domain; target_per_cell = target_per_cell)
    end

    r_init = if init_radius > 0.0
        init_radius
    elseif has_unbounded_axis(domain)
        max(12.0 * h_est, 1.0)
    else
        1.0
    end

    return (
        all_x = all_x,
        all_y = all_y,
        all_z = all_z,
        owned_all_sites = owned_all_sites,
        index = search_index,
        n_fluid = Int32(n_fluid),
        n_fluid_and_wall = Int32(n_fluid_and_wall),
        r_init = r_init,
        band = band,
        ghost_source = ghost_source,
    )
end

"""
    prepare_voronoi_sites_and_grid(backend, gen_x, gen_y, gen_z, domain; sdf=EmptySDF(), mirror_band=0.0, target_per_cell=4.0, ambient_x=nothing, ambient_y=nothing, ambient_z=nothing, init_radius=0.0) -> NamedTuple

Assemble the combined site arrays and build the uniform on-device `SpatialGrid`.
"""
function prepare_voronoi_sites_and_grid(
    backend,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    domain::AbstractDomain;
    sdf::AbstractFluidSDF = EmptySDF(),
    mirror_band::Float64 = 0.0,
    target_per_cell::Float64 = 4.0,
    ambient_x::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_y::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_z::Union{Nothing, AbstractVector{Float64}} = nothing,
    init_radius::Float64 = 0.0,
)
    prep = prepare_voronoi_sites_and_index(
        backend, gen_x, gen_y, gen_z, domain;
        sdf = sdf,
        mirror_band = mirror_band,
        target_per_cell = target_per_cell,
        ambient_x = ambient_x,
        ambient_y = ambient_y,
        ambient_z = ambient_z,
        init_radius = init_radius,
        spatial_index = :grid,
    )
    return (
        all_x = prep.all_x,
        all_y = prep.all_y,
        all_z = prep.all_z,
        owned_all_sites = prep.owned_all_sites,
        grid = prep.index,
        n_fluid = prep.n_fluid,
        n_fluid_and_wall = prep.n_fluid_and_wall,
        r_init = prep.r_init,
        band = prep.band,
    )
end

function free_voronoi_search_index!(grid::SpatialGrid)
    free_device_array!(grid.sorted_indices)
    free_device_array!(grid.bucket_start)
    free_device_array!(grid.bucket_end)
    return nothing
end

free_voronoi_search_index!(lbvh::MortonLBVH) = free_lbvh!(lbvh)

function launch_clip_voronoi_cells!(
    backend,
    ws::PolyhedronWorkspace,
    status_codes::AbstractVector{Int32},
    all_x::AbstractVector{Float64},
    all_y::AbstractVector{Float64},
    all_z::AbstractVector{Float64},
    grid::SpatialGrid,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
    r_init::Float64,
    band::Float64,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    max_planes::Int32,
    max_vertices::Int32,
    cell_offset::Int32,
    n_launch::Int,
)
    clip_voronoi_cells_kernel!(backend)(
        ws.plane_nx,
        ws.plane_ny,
        ws.plane_nz,
        ws.plane_d,
        ws.plane_neighbor,
        ws.plane_tag,
        ws.n_planes,
        ws.vert_x,
        ws.vert_y,
        ws.vert_z,
        ws.vert_p1,
        ws.vert_p2,
        ws.vert_p3,
        ws.n_vertices,
        ws.cell_scale,
        ws.is_empty,
        status_codes,
        all_x,
        all_y,
        all_z,
        grid.sorted_indices,
        grid.bucket_start,
        grid.bucket_end,
        grid.xmin,
        grid.ymin,
        grid.zmin,
        grid.dx,
        grid.dy,
        grid.dz,
        grid.inv_dx,
        grid.inv_dy,
        grid.inv_dz,
        grid.nx,
        grid.ny,
        grid.nz,
        n_fluid,
        n_fluid_and_wall,
        r_init,
        band,
        domain,
        sdf,
        max_planes,
        max_vertices,
        cell_offset;
        ndrange = n_launch,
    )
    return nothing
end

function launch_clip_voronoi_cells!(
    backend,
    ws::PolyhedronWorkspace,
    status_codes::AbstractVector{Int32},
    all_x::AbstractVector{Float64},
    all_y::AbstractVector{Float64},
    all_z::AbstractVector{Float64},
    lbvh::MortonLBVH,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
    r_init::Float64,
    band::Float64,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    max_planes::Int32,
    max_vertices::Int32,
    cell_offset::Int32,
    n_launch::Int,
)
    clip_voronoi_cells_lbvh_kernel!(backend)(
        ws.plane_nx,
        ws.plane_ny,
        ws.plane_nz,
        ws.plane_d,
        ws.plane_neighbor,
        ws.plane_tag,
        ws.n_planes,
        ws.vert_x,
        ws.vert_y,
        ws.vert_z,
        ws.vert_p1,
        ws.vert_p2,
        ws.vert_p3,
        ws.n_vertices,
        ws.cell_scale,
        ws.is_empty,
        status_codes,
        all_x,
        all_y,
        all_z,
        lbvh.sorted_indices,
        lbvh.inv_leaf,
        lbvh.sorted_x,
        lbvh.sorted_y,
        lbvh.sorted_z,
        lbvh.left_child,
        lbvh.right_child,
        lbvh.bbox_xmin,
        lbvh.bbox_xmax,
        lbvh.bbox_ymin,
        lbvh.bbox_ymax,
        lbvh.bbox_zmin,
        lbvh.bbox_zmax,
        lbvh.node_mask,
        lbvh.n_points,
        n_fluid,
        n_fluid_and_wall,
        r_init,
        band,
        domain,
        sdf,
        max_planes,
        max_vertices,
        cell_offset;
        ndrange = n_launch,
    )
    return nothing
end

"""
    build_voronoi_cells!(ws, metrics, status_codes, gen_x, gen_y, gen_z, domain; sdf=EmptySDF(), mirror_band=0.0, target_per_cell=4.0, ambient_x=nothing, ambient_y=nothing, ambient_z=nothing, init_radius=0.0, spatial_index=:auto, clipper_backend=:auto)

Construct the exact 3D clipped Voronoi tessellation for fluid generators
`(gen_x, gen_y, gen_z)` inside `domain` (`DomainBounds` or `UnboundedDomain`)
and composite fluid `sdf` on-device, populating `ws` and computing exact
cell/face metrics into `metrics`.

Planar SDF components and non-periodic domain portals are clipped analytically
as shared global half-spaces. Curved SDF components generate mirror-ghost
generators across the local tangent plane (`FACE_SOLID_WALL`), and optional
virtual ambient sites `(ambient_x, ambient_y, ambient_z)` clip open frontier
directions (`FACE_OPEN`) as part of the same global site set so exact interior
face reciprocity (`A_ij == A_ji`, `n_ij == -n_ji`, `c_ij == c_ji`) and
watertightness hold to machine precision with zero outer bounding box.

The `spatial_index` keyword selects between the GPU Morton LBVH (`:auto` or
`:lbvh`, default) and the uniform bucket grid (`:grid`). The `clipper_backend`
keyword selects between the compiled C++/Kokkos 3D clipper shim (`:auto` or
`:kokkos`) and the pure-Julia reference clipper (`:julia`).
"""
function build_voronoi_cells!(
    ws::PolyhedronWorkspace{MaxP, MaxV},
    metrics::PolyhedronMetrics,
    status_codes::AbstractVector{Int32},
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    domain::AbstractDomain;
    sdf::AbstractFluidSDF = EmptySDF(),
    mirror_band::Float64 = 0.0,
    target_per_cell::Float64 = 4.0,
    ambient_x::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_y::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_z::Union{Nothing, AbstractVector{Float64}} = nothing,
    init_radius::Float64 = 0.0,
    spatial_index::Symbol = :auto,
    clipper_backend::Symbol = :auto,
) where {MaxP, MaxV}
    backend = KernelAbstractions.get_backend(ws.plane_nx)
    n_build = Int(ws.n_cells)
    n_fluid = length(gen_x)
    n_build <= n_fluid || error("workspace n_cells ($n_build) cannot exceed length(gen_x) ($n_fluid).")
    length(gen_y) == n_fluid || error("gen_y length must match gen_x length.")
    length(gen_z) == n_fluid || error("gen_z length must match gen_x length.")

    if n_build == 0 || n_fluid == 0
        return nothing
    end

    idx_mode = resolve_voronoi_spatial_index(spatial_index)
    clip_mode = resolve_voronoi_clipper_backend(clipper_backend, idx_mode, MaxP, MaxV, backend, sdf)

    prep = prepare_voronoi_sites_and_index(
        backend, gen_x, gen_y, gen_z, domain;
        sdf = sdf,
        mirror_band = mirror_band,
        target_per_cell = target_per_cell,
        ambient_x = ambient_x,
        ambient_y = ambient_y,
        ambient_z = ambient_z,
        init_radius = init_radius,
        spatial_index = idx_mode,
    )

    if clip_mode === :kokkos
        kokkos_clip_voronoi_workspace!(
            backend,
            ws,
            metrics,
            status_codes,
            prep.all_x,
            prep.all_y,
            prep.all_z,
            prep.index,
            prep.n_fluid,
            prep.n_fluid_and_wall,
            prep.r_init,
            prep.band,
            domain,
            sdf,
            Int32(MaxP),
            Int32(MaxV),
            Int32(0),
            n_build,
        )
    else
        launch_clip_voronoi_cells!(
            backend,
            ws,
            status_codes,
            prep.all_x,
            prep.all_y,
            prep.all_z,
            prep.index,
            prep.n_fluid,
            prep.n_fluid_and_wall,
            prep.r_init,
            prep.band,
            domain,
            sdf,
            Int32(MaxP),
            Int32(MaxV),
            Int32(0),
            n_build,
        )
        compute_polyhedron_metrics!(metrics, ws, gen_x, gen_y, gen_z)
    end

    if prep.owned_all_sites
        free_device_array!(prep.all_x)
        free_device_array!(prep.all_y)
        free_device_array!(prep.all_z)
    end
    return prep.index
end
