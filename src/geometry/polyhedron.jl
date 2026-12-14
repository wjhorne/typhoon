const FACE_INTERIOR = UInt8(0)
const FACE_SOLID_WALL = UInt8(1)
const FACE_PERIODIC = UInt8(2)
const FACE_OPEN = UInt8(3)

const DEFAULT_MAX_PLANES = Int32(64)
const DEFAULT_MAX_VERTICES = Int32(192)
const MAX_CLIPPER_PLANES = Int32(64)
const MAX_CLIPPER_VERTICES = Int32(256)

"""
    PolyhedronWorkspace{MaxP, MaxV, AF, AI, AU}

Structure-of-Arrays device workspace storing a batch of 3D convex polyhedra in
local cell-centered coordinates using the dual-triangle representation.

Each polyhedron `i in 1:n_cells` is bounded by up to `MaxP` half-spaces
`nx*x + ny*y + nz*z + d <= 0` and up to `MaxV` primal vertices (each represented
as an oriented triple of plane indices `(p1, p2, p3)` with
`det(n_p1, n_p2, n_p3) > 0`). All arrays are laid out as `(n_cells, capacity)`
for stride-1 coalesced access across GPU threads in column-major order.
"""
struct PolyhedronWorkspace{
    MaxP,
    MaxV,
    AF <: AbstractMatrix{Float64},
    AI <: AbstractMatrix{Int32},
    AU <: AbstractMatrix{UInt8},
    VI <: AbstractVector{Int32},
    VF <: AbstractVector{Float64},
    VB <: AbstractVector{Bool},
}
    n_cells::Int32
    plane_nx::AF
    plane_ny::AF
    plane_nz::AF
    plane_d::AF
    plane_neighbor::AI
    plane_tag::AU
    n_planes::VI
    vert_x::AF
    vert_y::AF
    vert_z::AF
    vert_p1::AI
    vert_p2::AI
    vert_p3::AI
    n_vertices::VI
    cell_scale::VF
    is_empty::VB
end

"""
    PolyhedronWorkspace(backend, n_cells; max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES)

Allocate a device-resident `PolyhedronWorkspace` for `n_cells` 3D convex
polyhedra on the target `KernelAbstractions` backend.
"""
function PolyhedronWorkspace(
    backend,
    n_cells::Integer;
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    nc = Int32(n_cells)
    mp = Int32(max_planes)
    mv = Int32(max_vertices)
    mp <= MAX_CLIPPER_PLANES || error("max_planes must be <= $MAX_CLIPPER_PLANES for single-register plane bitmasks.")
    mv <= MAX_CLIPPER_VERTICES || error("max_vertices must be <= $MAX_CLIPPER_VERTICES for four-register vertex bitmasks.")

    return PolyhedronWorkspace{Int(mp), Int(mv), typeof(zeros_device(backend, Float64, nc, mp)), typeof(zeros_device(backend, Int32, nc, mp)), typeof(zeros_device(backend, UInt8, nc, mp)), typeof(zeros_device(backend, Int32, nc)), typeof(zeros_device(backend, Float64, nc)), typeof(zeros_device(backend, Bool, nc))}(
        nc,
        zeros_device(backend, Float64, nc, mp),
        zeros_device(backend, Float64, nc, mp),
        zeros_device(backend, Float64, nc, mp),
        zeros_device(backend, Float64, nc, mp),
        zeros_device(backend, Int32, nc, mp),
        zeros_device(backend, UInt8, nc, mp),
        zeros_device(backend, Int32, nc),
        zeros_device(backend, Float64, nc, mv),
        zeros_device(backend, Float64, nc, mv),
        zeros_device(backend, Float64, nc, mv),
        zeros_device(backend, Int32, nc, mv),
        zeros_device(backend, Int32, nc, mv),
        zeros_device(backend, Int32, nc, mv),
        zeros_device(backend, Int32, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Bool, nc),
    )
end

@inline function bit_is_set(
    m0::UInt64,
    m1::UInt64,
    m2::UInt64,
    m3::UInt64,
    idx::Int32,
)
    if idx <= Int32(64)
        return ((m0 >> (idx - Int32(1))) & UInt64(1)) != UInt64(0)
    elseif idx <= Int32(128)
        return ((m1 >> (idx - Int32(65))) & UInt64(1)) != UInt64(0)
    elseif idx <= Int32(192)
        return ((m2 >> (idx - Int32(129))) & UInt64(1)) != UInt64(0)
    else
        return ((m3 >> (idx - Int32(193))) & UInt64(1)) != UInt64(0)
    end
end

@inline function set_bit(
    m0::UInt64,
    m1::UInt64,
    m2::UInt64,
    m3::UInt64,
    idx::Int32,
)
    if idx <= Int32(64)
        return (m0 | (UInt64(1) << (idx - Int32(1))), m1, m2, m3)
    elseif idx <= Int32(128)
        return (m0, m1 | (UInt64(1) << (idx - Int32(65))), m2, m3)
    elseif idx <= Int32(192)
        return (m0, m1, m2 | (UInt64(1) << (idx - Int32(129))), m3)
    else
        return (m0, m1, m2, m3 | (UInt64(1) << (idx - Int32(193))))
    end
end

@inline function plane_bit_is_set(mask::UInt64, idx::Int32)
    return ((mask >> (idx - Int32(1))) & UInt64(1)) != UInt64(0)
end

@inline function set_plane_bit(mask::UInt64, idx::Int32)
    return mask | (UInt64(1) << (idx - Int32(1)))
end

@inline function triangle_has_directed_edge(
    p1::Int32,
    p2::Int32,
    p3::Int32,
    a::Int32,
    b::Int32,
)
    return (p1 == a && p2 == b) || (p2 == a && p3 == b) || (p3 == a && p1 == b)
end

@inline function intersect_three_planes(
    n1x::Float64,
    n1y::Float64,
    n1z::Float64,
    d1::Float64,
    n2x::Float64,
    n2y::Float64,
    n2z::Float64,
    d2::Float64,
    n3x::Float64,
    n3y::Float64,
    n3z::Float64,
    d3::Float64,
)
    c23x = n2y * n3z - n2z * n3y
    c23y = n2z * n3x - n2x * n3z
    c23z = n2x * n3y - n2y * n3x

    det = n1x * c23x + n1y * c23y + n1z * c23z
    if abs(det) <= 1.0e-11
        return (false, 0.0, 0.0, 0.0)
    end

    c31x = n3y * n1z - n3z * n1y
    c31y = n3z * n1x - n3x * n1z
    c31z = n3x * n1y - n3y * n1x

    c12x = n1y * n2z - n1z * n2y
    c12y = n1z * n2x - n1x * n2z
    c12z = n1x * n2y - n1y * n2x

    inv_det = -1.0 / det
    vx = (d1 * c23x + d2 * c31x + d3 * c12x) * inv_det
    vy = (d1 * c23y + d2 * c31y + d3 * c12y) * inv_det
    vz = (d1 * c23z + d2 * c31z + d3 * c12z) * inv_det

    r1 = fma(n1x, vx, fma(n1y, vy, fma(n1z, vz, d1)))
    r2 = fma(n2x, vx, fma(n2y, vy, fma(n2z, vz, d2)))
    r3 = fma(n3x, vx, fma(n3y, vy, fma(n3z, vz, d3)))
    vx += (r1 * c23x + r2 * c31x + r3 * c12x) * inv_det
    vy += (r1 * c23y + r2 * c31y + r3 * c12y) * inv_det
    vz += (r1 * c23z + r2 * c31z + r3 * c12z) * inv_det
    return (true, vx, vy, vz)
end

"""
    init_bounding_box_cell!(ws, cell_idx, half_x, half_y, half_z; tag=FACE_OPEN)

Initialize cell `cell_idx` in `ws` as an axis-aligned box
`[-half_x, half_x] x [-half_y, half_y] x [-half_z, half_z]` in local
generator-centered coordinates with 6 planes and 8 oriented dual-triangle
vertices.
"""
@inline function init_bounding_box_cell!(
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
    half_x::Float64,
    half_y::Float64,
    half_z::Float64,
    default_tag::UInt8 = FACE_OPEN,
)
    @inbounds begin
        plane_nx[cell_idx, 1] = -1.0; plane_ny[cell_idx, 1] =  0.0; plane_nz[cell_idx, 1] =  0.0; plane_d[cell_idx, 1] = -half_x
        plane_nx[cell_idx, 2] =  1.0; plane_ny[cell_idx, 2] =  0.0; plane_nz[cell_idx, 2] =  0.0; plane_d[cell_idx, 2] = -half_x
        plane_nx[cell_idx, 3] =  0.0; plane_ny[cell_idx, 3] = -1.0; plane_nz[cell_idx, 3] =  0.0; plane_d[cell_idx, 3] = -half_y
        plane_nx[cell_idx, 4] =  0.0; plane_ny[cell_idx, 4] =  1.0; plane_nz[cell_idx, 4] =  0.0; plane_d[cell_idx, 4] = -half_y
        plane_nx[cell_idx, 5] =  0.0; plane_ny[cell_idx, 5] =  0.0; plane_nz[cell_idx, 5] = -1.0; plane_d[cell_idx, 5] = -half_z
        plane_nx[cell_idx, 6] =  0.0; plane_ny[cell_idx, 6] =  0.0; plane_nz[cell_idx, 6] =  1.0; plane_d[cell_idx, 6] = -half_z

        for p in Int32(1):Int32(6)
            plane_neighbor[cell_idx, p] = Int32(0)
            plane_tag[cell_idx, p] = default_tag
        end
        n_planes[cell_idx] = Int32(6)

        vert_x[cell_idx, 1] = -half_x; vert_y[cell_idx, 1] = -half_y; vert_z[cell_idx, 1] = -half_z; vert_p1[cell_idx, 1] = Int32(1); vert_p2[cell_idx, 1] = Int32(5); vert_p3[cell_idx, 1] = Int32(3)
        vert_x[cell_idx, 2] =  half_x; vert_y[cell_idx, 2] = -half_y; vert_z[cell_idx, 2] = -half_z; vert_p1[cell_idx, 2] = Int32(2); vert_p2[cell_idx, 2] = Int32(3); vert_p3[cell_idx, 2] = Int32(5)
        vert_x[cell_idx, 3] =  half_x; vert_y[cell_idx, 3] =  half_y; vert_z[cell_idx, 3] = -half_z; vert_p1[cell_idx, 3] = Int32(2); vert_p2[cell_idx, 3] = Int32(5); vert_p3[cell_idx, 3] = Int32(4)
        vert_x[cell_idx, 4] = -half_x; vert_y[cell_idx, 4] =  half_y; vert_z[cell_idx, 4] = -half_z; vert_p1[cell_idx, 4] = Int32(1); vert_p2[cell_idx, 4] = Int32(4); vert_p3[cell_idx, 4] = Int32(5)
        vert_x[cell_idx, 5] = -half_x; vert_y[cell_idx, 5] = -half_y; vert_z[cell_idx, 5] =  half_z; vert_p1[cell_idx, 5] = Int32(6); vert_p2[cell_idx, 5] = Int32(1); vert_p3[cell_idx, 5] = Int32(3)
        vert_x[cell_idx, 6] =  half_x; vert_y[cell_idx, 6] = -half_y; vert_z[cell_idx, 6] =  half_z; vert_p1[cell_idx, 6] = Int32(6); vert_p2[cell_idx, 6] = Int32(3); vert_p3[cell_idx, 6] = Int32(2)
        vert_x[cell_idx, 7] =  half_x; vert_y[cell_idx, 7] =  half_y; vert_z[cell_idx, 7] =  half_z; vert_p1[cell_idx, 7] = Int32(6); vert_p2[cell_idx, 7] = Int32(2); vert_p3[cell_idx, 7] = Int32(4)
        vert_x[cell_idx, 8] = -half_x; vert_y[cell_idx, 8] =  half_y; vert_z[cell_idx, 8] =  half_z; vert_p1[cell_idx, 8] = Int32(6); vert_p2[cell_idx, 8] = Int32(4); vert_p3[cell_idx, 8] = Int32(1)

        n_vertices[cell_idx] = Int32(8)
        cell_scale[cell_idx] = max(half_x, max(half_y, half_z))
        is_empty[cell_idx] = false
    end
    return nothing
end

@inline function compact_unused_planes_cell!(
    plane_nx,
    plane_ny,
    plane_nz,
    plane_d,
    plane_neighbor,
    plane_tag,
    n_planes,
    vert_p1,
    vert_p2,
    vert_p3,
    n_vertices,
    cell_idx::Int32,
)
    @inbounds begin
        np = n_planes[cell_idx]
        nv = n_vertices[cell_idx]
        used_mask = UInt64(0)
        for v in Int32(1):nv
            used_mask = set_plane_bit(used_mask, vert_p1[cell_idx, v])
            used_mask = set_plane_bit(used_mask, vert_p2[cell_idx, v])
            used_mask = set_plane_bit(used_mask, vert_p3[cell_idx, v])
        end

        new_count = Int32(0)
        for p in Int32(1):np
            if plane_bit_is_set(used_mask, p)
                new_count += Int32(1)
                if new_count != p
                    plane_nx[cell_idx, new_count] = plane_nx[cell_idx, p]
                    plane_ny[cell_idx, new_count] = plane_ny[cell_idx, p]
                    plane_nz[cell_idx, new_count] = plane_nz[cell_idx, p]
                    plane_d[cell_idx, new_count] = plane_d[cell_idx, p]
                    plane_neighbor[cell_idx, new_count] = plane_neighbor[cell_idx, p]
                    plane_tag[cell_idx, new_count] = plane_tag[cell_idx, p]
                end
            end
        end

        if new_count < np
            for v in Int32(1):nv
                p1 = vert_p1[cell_idx, v]
                p2 = vert_p2[cell_idx, v]
                p3 = vert_p3[cell_idx, v]
                vert_p1[cell_idx, v] = Int32(count_ones(used_mask & (~UInt64(0) >> (Int32(64) - p1))))
                vert_p2[cell_idx, v] = Int32(count_ones(used_mask & (~UInt64(0) >> (Int32(64) - p2))))
                vert_p3[cell_idx, v] = Int32(count_ones(used_mask & (~UInt64(0) >> (Int32(64) - p3))))
            end
            n_planes[cell_idx] = new_count
        end
    end
    return nothing
end

"""
    clip_cell_halfspace!(..., cell_idx, nx, ny, nz, d, neighbor_id, tag, max_planes, max_vertices)

Clip polyhedron `cell_idx` in-place against the normalized half-space
`nx*x + ny*y + nz*z + d <= 0` in local generator-centered coordinates.

Returns `Int32(0)` on success (including no-op or empty clip), `Int32(1)` if
plane capacity was exceeded, or `Int32(2)` if vertex capacity was exceeded.
"""
@inline function clip_cell_halfspace!(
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
    nx_in::Float64,
    ny_in::Float64,
    nz_in::Float64,
    d_in::Float64,
    neighbor_id::Int32,
    tag::UInt8,
    max_planes::Int32,
    max_vertices::Int32,
)
    @inbounds begin
        if is_empty[cell_idx]
            return Int32(0)
        end

        inv_norm = 1.0 / sqrt(nx_in * nx_in + ny_in * ny_in + nz_in * nz_in)
        nx = nx_in * inv_norm
        ny = ny_in * inv_norm
        nz = nz_in * inv_norm
        d = d_in * inv_norm

        nv = n_vertices[cell_idx]
        tol = 1.0e-12 * cell_scale[cell_idx]

        clipped_0 = UInt64(0)
        clipped_1 = UInt64(0)
        clipped_2 = UInt64(0)
        clipped_3 = UInt64(0)
        n_clipped = Int32(0)

        for v in Int32(1):nv
            s = nx * vert_x[cell_idx, v] + ny * vert_y[cell_idx, v] + nz * vert_z[cell_idx, v] + d
            if s > tol
                clipped_0, clipped_1, clipped_2, clipped_3 = set_bit(clipped_0, clipped_1, clipped_2, clipped_3, v)
                n_clipped += Int32(1)
            end
        end

        if n_clipped == Int32(0)
            return Int32(0)
        end

        if n_clipped == nv
            is_empty[cell_idx] = true
            n_vertices[cell_idx] = Int32(0)
            return Int32(0)
        end

        if n_planes[cell_idx] >= max_planes
            compact_unused_planes_cell!(
                plane_nx,
                plane_ny,
                plane_nz,
                plane_d,
                plane_neighbor,
                plane_tag,
                n_planes,
                vert_p1,
                vert_p2,
                vert_p3,
                n_vertices,
                cell_idx,
            )
            if n_planes[cell_idx] >= max_planes
                return Int32(1)
            end
        end

        new_plane = n_planes[cell_idx] + Int32(1)
        plane_nx[cell_idx, new_plane] = nx
        plane_ny[cell_idx, new_plane] = ny
        plane_nz[cell_idx, new_plane] = nz
        plane_d[cell_idx, new_plane] = d
        plane_neighbor[cell_idx, new_plane] = neighbor_id
        plane_tag[cell_idx, new_plane] = tag
        n_planes[cell_idx] = new_plane

        append_count = Int32(0)
        for v in Int32(1):nv
            if !bit_is_set(clipped_0, clipped_1, clipped_2, clipped_3, v)
                continue
            end

            p1 = vert_p1[cell_idx, v]
            p2 = vert_p2[cell_idx, v]
            p3 = vert_p3[cell_idx, v]
            vcx = vert_x[cell_idx, v]
            vcy = vert_y[cell_idx, v]
            vcz = vert_z[cell_idx, v]
            sc = nx * vcx + ny * vcy + nz * vcz + d

            for edge_slot in Int32(1):Int32(3)
                ea = edge_slot == Int32(1) ? p1 : (edge_slot == Int32(2) ? p2 : p3)
                eb = edge_slot == Int32(1) ? p2 : (edge_slot == Int32(2) ? p3 : p1)

                kept_twin = Int32(0)
                for k in Int32(1):nv
                    if bit_is_set(clipped_0, clipped_1, clipped_2, clipped_3, k)
                        continue
                    end
                    if triangle_has_directed_edge(
                        vert_p1[cell_idx, k],
                        vert_p2[cell_idx, k],
                        vert_p3[cell_idx, k],
                        eb,
                        ea,
                    )
                        kept_twin = k
                        break
                    end
                end

                if kept_twin == Int32(0)
                    continue
                end

                append_count += Int32(1)
                slot = nv + append_count
                if slot > max_vertices
                    return Int32(2)
                end

                ok, ix, iy, iz = intersect_three_planes(
                    plane_nx[cell_idx, ea],
                    plane_ny[cell_idx, ea],
                    plane_nz[cell_idx, ea],
                    plane_d[cell_idx, ea],
                    plane_nx[cell_idx, eb],
                    plane_ny[cell_idx, eb],
                    plane_nz[cell_idx, eb],
                    plane_d[cell_idx, eb],
                    nx,
                    ny,
                    nz,
                    d,
                )

                if !ok
                    vkx = vert_x[cell_idx, kept_twin]
                    vky = vert_y[cell_idx, kept_twin]
                    vkz = vert_z[cell_idx, kept_twin]
                    sk = nx * vkx + ny * vky + nz * vkz + d
                    denom = sc - sk
                    alpha = denom > 0.0 ? clamp(-sk / denom, 0.0, 1.0) : 0.0
                    ix = vkx + alpha * (vcx - vkx)
                    iy = vky + alpha * (vcy - vky)
                    iz = vkz + alpha * (vcz - vkz)
                end

                vert_x[cell_idx, slot] = ix
                vert_y[cell_idx, slot] = iy
                vert_z[cell_idx, slot] = iz
                vert_p1[cell_idx, slot] = ea
                vert_p2[cell_idx, slot] = eb
                vert_p3[cell_idx, slot] = new_plane
            end
        end

        write_idx = Int32(0)
        new_rmax_sq = 0.0
        for v in Int32(1):nv
            if !bit_is_set(clipped_0, clipped_1, clipped_2, clipped_3, v)
                write_idx += Int32(1)
                xk = vert_x[cell_idx, v]
                yk = vert_y[cell_idx, v]
                zk = vert_z[cell_idx, v]
                if write_idx != v
                    vert_x[cell_idx, write_idx] = xk
                    vert_y[cell_idx, write_idx] = yk
                    vert_z[cell_idx, write_idx] = zk
                    vert_p1[cell_idx, write_idx] = vert_p1[cell_idx, v]
                    vert_p2[cell_idx, write_idx] = vert_p2[cell_idx, v]
                    vert_p3[cell_idx, write_idx] = vert_p3[cell_idx, v]
                end
                r2 = xk * xk + yk * yk + zk * zk
                if r2 > new_rmax_sq
                    new_rmax_sq = r2
                end
            end
        end

        for idx in Int32(1):append_count
            src = nv + idx
            write_idx += Int32(1)
            xa = vert_x[cell_idx, src]
            ya = vert_y[cell_idx, src]
            za = vert_z[cell_idx, src]
            vert_x[cell_idx, write_idx] = xa
            vert_y[cell_idx, write_idx] = ya
            vert_z[cell_idx, write_idx] = za
            vert_p1[cell_idx, write_idx] = vert_p1[cell_idx, src]
            vert_p2[cell_idx, write_idx] = vert_p2[cell_idx, src]
            vert_p3[cell_idx, write_idx] = vert_p3[cell_idx, src]
            r2 = xa * xa + ya * ya + za * za
            if r2 > new_rmax_sq
                new_rmax_sq = r2
            end
        end

        n_vertices[cell_idx] = write_idx
        if write_idx < Int32(4)
            is_empty[cell_idx] = true
            n_vertices[cell_idx] = Int32(0)
        else
            cur_r = sqrt(new_rmax_sq)
            floor_s = 1.0e-12 * cell_scale[cell_idx]
            cell_scale[cell_idx] = cur_r > floor_s ? cur_r : floor_s
        end
    end
    return Int32(0)
end

@kernel function init_bounding_boxes_kernel!(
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
    @Const(half_x),
    @Const(half_y),
    @Const(half_z),
    default_tag::UInt8,
)
    idx = Int32(@index(Global))
    init_bounding_box_cell!(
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
        idx,
        half_x[idx],
        half_y[idx],
        half_z[idx],
        default_tag,
    )
end

"""
    init_bounding_boxes!(ws, half_x, half_y, half_z; tag=FACE_OPEN)

Initialize all cells in `ws` on-device as local axis-aligned bounding boxes
with per-cell half-extents `(half_x, half_y, half_z)`.
"""
function init_bounding_boxes!(
    ws::PolyhedronWorkspace,
    half_x::AbstractVector{Float64},
    half_y::AbstractVector{Float64},
    half_z::AbstractVector{Float64};
    tag::UInt8 = FACE_OPEN,
)
    backend = KernelAbstractions.get_backend(ws.plane_nx)
    kernel = init_bounding_boxes_kernel!(backend)
    kernel(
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
        half_x,
        half_y,
        half_z,
        tag;
        ndrange = Int(ws.n_cells),
    )
    return nothing
end

@kernel function clip_batch_planes_kernel!(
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
    @Const(cut_offsets),
    @Const(cut_nx),
    @Const(cut_ny),
    @Const(cut_nz),
    @Const(cut_d),
    @Const(cut_neighbor),
    @Const(cut_tag),
    max_planes::Int32,
    max_vertices::Int32,
)
    cell_idx = Int32(@index(Global))
    @inbounds begin
        start_cut = cut_offsets[cell_idx]
        end_cut = cut_offsets[cell_idx + Int32(1)] - Int32(1)
        code = Int32(0)
        for c in start_cut:end_cut
            code = clip_cell_halfspace!(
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
                cell_idx,
                cut_nx[c],
                cut_ny[c],
                cut_nz[c],
                cut_d[c],
                cut_neighbor[c],
                cut_tag[c],
                max_planes,
                max_vertices,
            )
            if code != Int32(0)
                break
            end
        end
        status_codes[cell_idx] = code
    end
end

"""
    clip_batch_planes!(ws, status_codes, cut_offsets, cut_nx, cut_ny, cut_nz, cut_d, cut_neighbor, cut_tag)

Apply CSR-indexed sequences of half-space cuts to every polyhedron in `ws` on
the active compute backend. For each cell `i`, planes
`cut_offsets[i]:(cut_offsets[i+1]-1)` are clipped sequentially in local
coordinates. Non-zero entries in `status_codes` flag capacity overflows.
"""
function clip_batch_planes!(
    ws::PolyhedronWorkspace{MaxP, MaxV},
    status_codes::AbstractVector{Int32},
    cut_offsets::AbstractVector{Int32},
    cut_nx::AbstractVector{Float64},
    cut_ny::AbstractVector{Float64},
    cut_nz::AbstractVector{Float64},
    cut_d::AbstractVector{Float64},
    cut_neighbor::AbstractVector{Int32},
    cut_tag::AbstractVector{UInt8},
) where {MaxP, MaxV}
    backend = KernelAbstractions.get_backend(ws.plane_nx)
    kernel = clip_batch_planes_kernel!(backend)
    kernel(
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
        cut_offsets,
        cut_nx,
        cut_ny,
        cut_nz,
        cut_d,
        cut_neighbor,
        cut_tag,
        Int32(MaxP),
        Int32(MaxV);
        ndrange = Int(ws.n_cells),
    )
    return nothing
end
