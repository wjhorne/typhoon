"""
    FaceGraph{VI, VS, VF, VU}

Canonical deduplicated 3D finite-volume face graph and cell-to-face CSR
incidence structure resident on the active compute backend.

Every interior (`FACE_INTERIOR`) and periodic (`FACE_PERIODIC`) face is stored
exactly once with `face_owner[f] <= face_neighbor[f]` and outward unit normal
pointing from `owner` toward `neighbor`. Every boundary face (`FACE_SOLID_WALL`,
`FACE_OPEN`) has `face_neighbor[f] == 0`. For each cell `c`, its incident faces
occupy `cell_face_offsets[c]:(cell_face_offsets[c+1]-1)` in `cell_face_ids`,
with orientation `cell_face_sign` (`+1` for outward owner, `-1` for neighbor).
"""
struct FaceGraph{
    VI <: AbstractVector{Int32},
    VS <: AbstractVector{Int8},
    VF <: AbstractVector{Float64},
    VU <: AbstractVector{UInt8},
}
    n_cells::Int32
    n_faces::Int32
    n_interior_faces::Int32
    n_periodic_faces::Int32
    n_solid_wall_faces::Int32
    n_open_faces::Int32
    face_owner::VI
    face_neighbor::VI
    face_owner_plane::VI
    face_tag::VU
    face_area::VF
    face_nx::VF
    face_ny::VF
    face_nz::VF
    face_cx::VF
    face_cy::VF
    face_cz::VF
    cell_face_offsets::VI
    cell_face_ids::VI
    cell_face_sign::VS
end

@inline function is_lexicographically_positive_normal(nx::Float64, ny::Float64, nz::Float64)
    if nx > 1.0e-12
        return true
    elseif nx < -1.0e-12
        return false
    elseif ny > 1.0e-12
        return true
    elseif ny < -1.0e-12
        return false
    else
        return nz > 0.0
    end
end

@inline function is_canonical_owned_face(
    cell_idx::Int32,
    nbr::Int32,
    tag::UInt8,
    nx::Float64,
    ny::Float64,
    nz::Float64,
)
    if tag == FACE_SOLID_WALL || tag == FACE_OPEN
        return true
    elseif tag == FACE_INTERIOR
        return cell_idx < nbr
    elseif tag == FACE_PERIODIC
        if cell_idx < nbr
            return true
        elseif cell_idx > nbr
            return false
        else
            return is_lexicographically_positive_normal(nx, ny, nz)
        end
    else
        return false
    end
end

@kernel function count_owned_faces_kernel!(
    owned_counts,
    @Const(n_planes),
    @Const(plane_neighbor),
    @Const(plane_tag),
    @Const(face_active),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
)
    cell_idx = Int32(@index(Global))
    @inbounds begin
        np = n_planes[cell_idx]
        cnt = Int32(0)
        for p in Int32(1):np
            if face_active[cell_idx, p]
                if is_canonical_owned_face(
                    cell_idx,
                    plane_neighbor[cell_idx, p],
                    plane_tag[cell_idx, p],
                    face_nx[cell_idx, p],
                    face_ny[cell_idx, p],
                    face_nz[cell_idx, p],
                )
                    cnt += Int32(1)
                end
            end
        end
        owned_counts[cell_idx] = cnt
    end
end

@kernel function scatter_owned_faces_kernel!(
    face_owner,
    face_neighbor,
    face_owner_plane,
    face_tag,
    face_area,
    face_nx,
    face_ny,
    face_nz,
    face_cx,
    face_cy,
    face_cz,
    face_inc_counts,
    @Const(owned_counts),
    @Const(owned_ends),
    @Const(n_planes),
    @Const(plane_neighbor),
    @Const(plane_tag),
    @Const(m_face_active),
    @Const(m_face_area),
    @Const(m_face_nx),
    @Const(m_face_ny),
    @Const(m_face_nz),
    @Const(m_face_cx),
    @Const(m_face_cy),
    @Const(m_face_cz),
    n_owned::Int32,
)
    cell_idx = Int32(@index(Global))
    @inbounds begin
        cnt = owned_counts[cell_idx]
        if cnt == Int32(0)
            return
        end
        out = owned_ends[cell_idx] - cnt
        np = n_planes[cell_idx]
        for p in Int32(1):np
            if m_face_active[cell_idx, p]
                nbr = plane_neighbor[cell_idx, p]
                tag = plane_tag[cell_idx, p]
                fnx = m_face_nx[cell_idx, p]
                fny = m_face_ny[cell_idx, p]
                fnz = m_face_nz[cell_idx, p]
                if is_canonical_owned_face(cell_idx, nbr, tag, fnx, fny, fnz)
                    out += Int32(1)
                    face_owner[out] = cell_idx
                    face_neighbor[out] = max(nbr, Int32(0))
                    face_owner_plane[out] = p
                    face_tag[out] = tag
                    face_area[out] = m_face_area[cell_idx, p]
                    face_nx[out] = fnx
                    face_ny[out] = fny
                    face_nz[out] = fnz
                    face_cx[out] = m_face_cx[cell_idx, p]
                    face_cy[out] = m_face_cy[cell_idx, p]
                    face_cz[out] = m_face_cz[cell_idx, p]
                    face_inc_counts[out] = (nbr > Int32(0) && nbr <= n_owned) ? Int32(2) : Int32(1)
                end
            end
        end
    end
end

@kernel function scatter_incidences_kernel!(
    inc_cell,
    inc_face_id,
    inc_sign,
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_inc_counts),
    @Const(face_inc_ends),
)
    f = Int32(@index(Global))
    @inbounds begin
        cnt = face_inc_counts[f]
        pos = face_inc_ends[f] - cnt + Int32(1)
        inc_cell[pos] = face_owner[f]
        inc_face_id[pos] = f
        inc_sign[pos] = Int8(1)
        if cnt == Int32(2)
            inc_cell[pos + Int32(1)] = face_neighbor[f]
            inc_face_id[pos + Int32(1)] = f
            inc_sign[pos + Int32(1)] = Int8(-1)
        end
    end
end

@kernel function gather_incidences_kernel!(
    cell_face_ids,
    cell_face_sign,
    sorted_cells,
    @Const(inc_cell),
    @Const(inc_face_id),
    @Const(inc_sign),
    @Const(perm),
)
    idx = Int32(@index(Global))
    @inbounds begin
        p = Int32(perm[idx])
        sorted_cells[idx] = inc_cell[p]
        cell_face_ids[idx] = inc_face_id[p]
        cell_face_sign[idx] = inc_sign[p]
    end
end

@kernel function range_lengths_kernel!(counts, @Const(range_start), @Const(range_end))
    c = Int32(@index(Global))
    @inbounds begin
        s = range_start[c]
        e = range_end[c]
        counts[c] = s > Int32(0) && e >= s ? (e - s + Int32(1)) : Int32(0)
    end
end

@kernel function ends_to_csr_offsets_kernel!(offsets, @Const(ends))
    idx = Int32(@index(Global))
    @inbounds begin
        if idx == Int32(1)
            offsets[Int32(1)] = Int32(1)
        else
            offsets[idx] = ends[idx - Int32(1)] + Int32(1)
        end
    end
end

"""
    extract_face_graph(ws, metrics) -> FaceGraph

Extract a canonical, deduplicated `FaceGraph` and cell-to-face CSR incidence
table entirely on-device from a populated `PolyhedronWorkspace` and
`PolyhedronMetrics`.
"""
function extract_face_graph(ws::PolyhedronWorkspace, metrics::PolyhedronMetrics)
    backend = KernelAbstractions.get_backend(ws.plane_nx)
    n_cells = Int(ws.n_cells)

    if n_cells == 0
        offsets = allocate_device(backend, Int32, 1)
        fill!(offsets, Int32(1))
        return FaceGraph(
            Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
            zeros_device(backend, Int32, 0),
            zeros_device(backend, Int32, 0),
            zeros_device(backend, Int32, 0),
            zeros_device(backend, UInt8, 0),
            zeros_device(backend, Float64, 0),
            zeros_device(backend, Float64, 0),
            zeros_device(backend, Float64, 0),
            zeros_device(backend, Float64, 0),
            zeros_device(backend, Float64, 0),
            zeros_device(backend, Float64, 0),
            zeros_device(backend, Float64, 0),
            offsets,
            zeros_device(backend, Int32, 0),
            zeros_device(backend, Int8, 0),
        )
    end

    owned_counts = allocate_device(backend, Int32, n_cells)
    count_owned_faces_kernel!(backend)(
        owned_counts,
        ws.n_planes,
        ws.plane_neighbor,
        ws.plane_tag,
        metrics.face_active,
        metrics.face_nx,
        metrics.face_ny,
        metrics.face_nz;
        ndrange = n_cells,
    )

    owned_ends = cumsum(owned_counts)
    n_faces = Int(sum(owned_counts))

    face_owner = allocate_device(backend, Int32, n_faces)
    face_neighbor = allocate_device(backend, Int32, n_faces)
    face_owner_plane = allocate_device(backend, Int32, n_faces)
    face_tag = allocate_device(backend, UInt8, n_faces)
    face_area = allocate_device(backend, Float64, n_faces)
    face_nx = allocate_device(backend, Float64, n_faces)
    face_ny = allocate_device(backend, Float64, n_faces)
    face_nz = allocate_device(backend, Float64, n_faces)
    face_cx = allocate_device(backend, Float64, n_faces)
    face_cy = allocate_device(backend, Float64, n_faces)
    face_cz = allocate_device(backend, Float64, n_faces)
    face_inc_counts = allocate_device(backend, Int32, n_faces)

    if n_faces == 0
        offsets = allocate_device(backend, Int32, n_cells + 1)
        fill!(offsets, Int32(1))
        return FaceGraph(
            Int32(n_cells), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
            face_owner, face_neighbor, face_owner_plane, face_tag,
            face_area, face_nx, face_ny, face_nz, face_cx, face_cy, face_cz,
            offsets,
            zeros_device(backend, Int32, 0),
            zeros_device(backend, Int8, 0),
        )
    end

    scatter_owned_faces_kernel!(backend)(
        face_owner,
        face_neighbor,
        face_owner_plane,
        face_tag,
        face_area,
        face_nx,
        face_ny,
        face_nz,
        face_cx,
        face_cy,
        face_cz,
        face_inc_counts,
        owned_counts,
        owned_ends,
        ws.n_planes,
        ws.plane_neighbor,
        ws.plane_tag,
        metrics.face_active,
        metrics.face_area,
        metrics.face_nx,
        metrics.face_ny,
        metrics.face_nz,
        metrics.face_cx,
        metrics.face_cy,
        metrics.face_cz,
        Int32(n_cells);
        ndrange = n_cells,
    )

    face_inc_ends = cumsum(face_inc_counts)
    n_inc = Int(sum(face_inc_counts))
    free_device_array!(owned_counts)
    free_device_array!(owned_ends)

    graph = assemble_face_graph_from_faces(
        backend,
        n_cells,
        n_faces,
        face_owner,
        face_neighbor,
        face_owner_plane,
        face_tag,
        face_area,
        face_nx,
        face_ny,
        face_nz,
        face_cx,
        face_cy,
        face_cz,
        face_inc_counts,
        face_inc_ends,
        n_inc,
    )
    free_device_array!(face_inc_counts)
    free_device_array!(face_inc_ends)
    return graph
end

function assemble_face_graph_from_faces(
    backend,
    n_cells::Int,
    n_faces::Int,
    face_owner,
    face_neighbor,
    face_owner_plane,
    face_tag,
    face_area,
    face_nx,
    face_ny,
    face_nz,
    face_cx,
    face_cy,
    face_cz,
    face_inc_counts,
    face_inc_ends,
    n_inc::Int,
)
    inc_cell = allocate_device(backend, Int32, n_inc)
    inc_face_id = allocate_device(backend, Int32, n_inc)
    inc_sign = allocate_device(backend, Int8, n_inc)

    scatter_incidences_kernel!(backend)(
        inc_cell,
        inc_face_id,
        inc_sign,
        face_owner,
        face_neighbor,
        face_inc_counts,
        face_inc_ends;
        ndrange = n_faces,
    )

    perm = sortperm(inc_cell)
    sorted_cells = allocate_device(backend, Int32, n_inc)
    cell_face_ids = allocate_device(backend, Int32, n_inc)
    cell_face_sign = allocate_device(backend, Int8, n_inc)

    gather_incidences_kernel!(backend)(
        cell_face_ids,
        cell_face_sign,
        sorted_cells,
        inc_cell,
        inc_face_id,
        inc_sign,
        perm;
        ndrange = n_inc,
    )
    free_device_array!(inc_cell)
    free_device_array!(inc_face_id)
    free_device_array!(inc_sign)
    free_device_array!(perm)

    cell_start = allocate_device(backend, Int32, n_cells)
    cell_end = allocate_device(backend, Int32, n_cells)
    init_empty_ranges_kernel!(backend)(cell_start, cell_end; ndrange = n_cells)
    fill_bucket_ranges_kernel!(backend)(cell_start, cell_end, sorted_cells, Int32(n_inc); ndrange = n_inc)
    free_device_array!(sorted_cells)

    cell_counts = allocate_device(backend, Int32, n_cells)
    range_lengths_kernel!(backend)(cell_counts, cell_start, cell_end; ndrange = n_cells)
    free_device_array!(cell_start)
    free_device_array!(cell_end)

    cell_ends = cumsum(cell_counts)
    free_device_array!(cell_counts)
    cell_face_offsets = allocate_device(backend, Int32, n_cells + 1)
    ends_to_csr_offsets_kernel!(backend)(cell_face_offsets, cell_ends; ndrange = n_cells + 1)
    free_device_array!(cell_ends)

    n_int = Int32(count(==(FACE_INTERIOR), face_tag))
    n_per = Int32(count(==(FACE_PERIODIC), face_tag))
    n_wall = Int32(count(==(FACE_SOLID_WALL), face_tag))
    n_open = Int32(count(==(FACE_OPEN), face_tag))

    return FaceGraph(
        Int32(n_cells),
        Int32(n_faces),
        n_int,
        n_per,
        n_wall,
        n_open,
        face_owner,
        face_neighbor,
        face_owner_plane,
        face_tag,
        face_area,
        face_nx,
        face_ny,
        face_nz,
        face_cx,
        face_cy,
        face_cz,
        cell_face_offsets,
        cell_face_ids,
        cell_face_sign,
    )
end

@kernel function verify_face_reciprocity_kernel!(
    max_area_err,
    max_normal_err,
    max_centroid_err,
    unmatched_count,
    @Const(n_planes),
    @Const(plane_neighbor),
    @Const(plane_tag),
    @Const(surface_area),
    @Const(face_active),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_cx),
    @Const(face_cy),
    @Const(face_cz),
)
    cell_idx = Int32(@index(Global))
    @inbounds begin
        np = n_planes[cell_idx]
        cell_surf = max(surface_area[cell_idx], 1.0e-30)
        area_e = 0.0
        norm_e = 0.0
        cent_e = 0.0
        unmatched = Int32(0)

        for p in Int32(1):np
            if !face_active[cell_idx, p]
                continue
            end
            tag = plane_tag[cell_idx, p]
            if tag != FACE_INTERIOR && tag != FACE_PERIODIC
                continue
            end
            nbr = plane_neighbor[cell_idx, p]
            a1 = face_area[cell_idx, p]
            nx1 = face_nx[cell_idx, p]
            ny1 = face_ny[cell_idx, p]
            nz1 = face_nz[cell_idx, p]
            cx1 = face_cx[cell_idx, p]
            cy1 = face_cy[cell_idx, p]
            cz1 = face_cz[cell_idx, p]

            best_q = Int32(0)
            best_dot = 2.0
            np_nbr = n_planes[nbr]
            for q in Int32(1):np_nbr
                if !face_active[nbr, q]
                    continue
                end
                if plane_tag[nbr, q] == tag && plane_neighbor[nbr, q] == cell_idx
                    d = nx1 * face_nx[nbr, q] + ny1 * face_ny[nbr, q] + nz1 * face_nz[nbr, q]
                    if d < best_dot
                        best_dot = d
                        best_q = q
                    end
                end
            end

            if best_q == Int32(0)
                unmatched += Int32(1)
            else
                a2 = face_area[nbr, best_q]
                nx2 = face_nx[nbr, best_q]
                ny2 = face_ny[nbr, best_q]
                nz2 = face_nz[nbr, best_q]
                ae = abs(a1 - a2) / cell_surf
                ne = sqrt((nx1 + nx2)^2 + (ny1 + ny2)^2 + (nz1 + nz2)^2)
                if ae > area_e
                    area_e = ae
                end
                if ne > norm_e
                    norm_e = ne
                end
                if tag == FACE_INTERIOR
                    ce = sqrt(
                        (cx1 - face_cx[nbr, best_q])^2 +
                        (cy1 - face_cy[nbr, best_q])^2 +
                        (cz1 - face_cz[nbr, best_q])^2,
                    )
                    if ce > cent_e
                        cent_e = ce
                    end
                end
            end
        end

        max_area_err[cell_idx] = area_e
        max_normal_err[cell_idx] = norm_e
        max_centroid_err[cell_idx] = cent_e
        unmatched_count[cell_idx] = unmatched
    end
end

"""
    check_face_reciprocity(ws, metrics) -> NamedTuple

Verify on-device that every active `FACE_INTERIOR` and `FACE_PERIODIC` face on
every cell has a matching reciprocal face on its neighbor with consistent area
(normalized by cell surface area), opposite outward normal, and (for interior
faces) identical centroid.
"""
function check_face_reciprocity(ws::PolyhedronWorkspace, metrics::PolyhedronMetrics)
    backend = KernelAbstractions.get_backend(ws.plane_nx)
    n_cells = Int(ws.n_cells)
    if n_cells == 0
        return (unmatched = 0, max_rel_area_err = 0.0, max_normal_err = 0.0, max_centroid_err = 0.0)
    end
    max_area_err = allocate_device(backend, Float64, n_cells)
    max_normal_err = allocate_device(backend, Float64, n_cells)
    max_centroid_err = allocate_device(backend, Float64, n_cells)
    unmatched_count = allocate_device(backend, Int32, n_cells)

    verify_face_reciprocity_kernel!(backend)(
        max_area_err,
        max_normal_err,
        max_centroid_err,
        unmatched_count,
        ws.n_planes,
        ws.plane_neighbor,
        ws.plane_tag,
        metrics.surface_area,
        metrics.face_active,
        metrics.face_area,
        metrics.face_nx,
        metrics.face_ny,
        metrics.face_nz,
        metrics.face_cx,
        metrics.face_cy,
        metrics.face_cz;
        ndrange = n_cells,
    )
    synchronize_backend(backend)
    return (
        unmatched = Int(sum(unmatched_count)),
        max_rel_area_err = Float64(maximum(max_area_err)),
        max_normal_err = Float64(maximum(max_normal_err)),
        max_centroid_err = Float64(maximum(max_centroid_err)),
    )
end

@kernel function compute_csr_closure_kernel!(
    closure_err,
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        sx = 0.0
        sy = 0.0
        sz = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            sgn = Float64(cell_face_sign[idx])
            a = face_area[f]
            sx += sgn * a * face_nx[f]
            sy += sgn * a * face_ny[f]
            sz += sgn * a * face_nz[f]
        end
        closure_err[c] = sqrt(sx * sx + sy * sy + sz * sz)
    end
end

"""
    compute_csr_closure_residuals(graph) -> AbstractVector{Float64}

Compute per-cell surface-area closure residual `||sum_{f in dV_i} s_f n_f A_f||`
directly from the canonical deduplicated `FaceGraph` CSR structure on-device.
"""
function compute_csr_closure_residuals(graph::FaceGraph)
    backend = KernelAbstractions.get_backend(graph.face_area)
    n_cells = Int(graph.n_cells)
    residuals = zeros_device(backend, Float64, n_cells)
    n_cells == 0 && return residuals
    compute_csr_closure_kernel!(backend)(
        residuals,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.cell_face_sign,
        graph.face_area,
        graph.face_nx,
        graph.face_ny,
        graph.face_nz;
        ndrange = n_cells,
    )
    return residuals
end

"""
    CompactVoronoiMesh{FG, VF}

Memory-compact on-device representation of a 3D clipped Voronoi tessellation
produced by chunked streaming (`build_voronoi_compact`). Stores only the
deduplicated CSR `FaceGraph`, per-face plane offsets `face_plane_d`, and
cell-level geometric scalars (`volume`, `centroid_x/y/z`, `cell_scale`,
`max_radius_sq`), dropping the `~13 KB/cell` polyhedron clipping scratchpad
immediately after extraction.
"""
struct CompactVoronoiMesh{FG <: FaceGraph, VF <: AbstractVector{Float64}, VI <: AbstractVector{Int32}}
    n_cells::Int32
    graph::FG
    face_plane_d::VF
    volume::VF
    centroid_x::VF
    centroid_y::VF
    centroid_z::VF
    cell_scale::VF
    max_radius_sq::VF
    face_wall_source::VI
end

function CompactVoronoiMesh(
    n_cells::Int32,
    graph::FaceGraph,
    face_plane_d::AbstractVector{Float64},
    volume::AbstractVector{Float64},
    centroid_x::AbstractVector{Float64},
    centroid_y::AbstractVector{Float64},
    centroid_z::AbstractVector{Float64},
    cell_scale::AbstractVector{Float64},
    max_radius_sq::AbstractVector{Float64},
)
    backend = KernelAbstractions.get_backend(volume)
    face_wall_source = zeros_device(backend, Int32, Int(graph.n_faces))
    return CompactVoronoiMesh(
        n_cells, graph, face_plane_d, volume, centroid_x, centroid_y, centroid_z,
        cell_scale, max_radius_sq, face_wall_source,
    )
end

@kernel function split_wall_ghost_sources_kernel!(
    face_wall_source,
    face_neighbor,
    @Const(face_tag),
    @Const(ghost_source),
    n_fluid::Int32,
)
    f = Int32(@index(Global))
    @inbounds begin
        nbr = face_neighbor[f]
        if nbr < Int32(0)
            site = -nbr
            if face_tag[f] == FACE_SOLID_WALL
                face_wall_source[f] = site <= n_fluid ? site : ghost_source[site - n_fluid]
            else
                face_wall_source[f] = Int32(0)
            end
            face_neighbor[f] = Int32(0)
        else
            face_wall_source[f] = Int32(0)
        end
    end
end

"""
    attach_wall_ghost_sources(mesh, prep) -> CompactVoronoiMesh

Resolve the clip-time wall-ghost codes carried in `face_neighbor` of solid-wall
faces (`-k` for a ghost site `k` in the combined site array, or `-i` for the cell's
own mirror self-clip) into the fluid generator whose mirror ghost bounds each face,
stored as `face_wall_source` (`0` for planar SDF and domain walls), and restore
`face_neighbor == 0` on every boundary face.
"""
function attach_wall_ghost_sources(mesh::CompactVoronoiMesh, prep)
    n_faces = Int(mesh.graph.n_faces)
    n_faces == 0 && return mesh
    backend = KernelAbstractions.get_backend(mesh.volume)
    face_wall_source = allocate_device(backend, Int32, n_faces)
    split_wall_ghost_sources_kernel!(backend)(
        face_wall_source,
        mesh.graph.face_neighbor,
        mesh.graph.face_tag,
        prep.ghost_source,
        prep.n_fluid;
        ndrange = n_faces,
    )
    return CompactVoronoiMesh(
        mesh.n_cells, mesh.graph, mesh.face_plane_d, mesh.volume,
        mesh.centroid_x, mesh.centroid_y, mesh.centroid_z,
        mesh.cell_scale, mesh.max_radius_sq, face_wall_source,
    )
end

@kernel function count_owned_faces_chunk_kernel!(
    owned_counts,
    @Const(n_planes),
    @Const(plane_neighbor),
    @Const(plane_tag),
    @Const(face_active),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    cell_offset::Int32,
)
    local_idx = Int32(@index(Global))
    @inbounds begin
        g_idx = local_idx + cell_offset
        np = n_planes[local_idx]
        cnt = Int32(0)
        for p in Int32(1):np
            if face_active[local_idx, p]
                if is_canonical_owned_face(
                    g_idx,
                    plane_neighbor[local_idx, p],
                    plane_tag[local_idx, p],
                    face_nx[local_idx, p],
                    face_ny[local_idx, p],
                    face_nz[local_idx, p],
                )
                    cnt += Int32(1)
                end
            end
        end
        owned_counts[local_idx] = cnt
    end
end

@kernel function scatter_owned_faces_chunk_kernel!(
    face_owner,
    face_neighbor,
    face_owner_plane,
    face_tag,
    face_area,
    face_nx,
    face_ny,
    face_nz,
    face_cx,
    face_cy,
    face_cz,
    face_plane_d,
    face_inc_counts,
    @Const(owned_counts),
    @Const(owned_ends),
    @Const(n_planes),
    @Const(plane_d),
    @Const(plane_neighbor),
    @Const(plane_tag),
    @Const(m_face_active),
    @Const(m_face_area),
    @Const(m_face_nx),
    @Const(m_face_ny),
    @Const(m_face_nz),
    @Const(m_face_cx),
    @Const(m_face_cy),
    @Const(m_face_cz),
    cell_offset::Int32,
    n_owned_global::Int32,
)
    local_idx = Int32(@index(Global))
    @inbounds begin
        cnt = owned_counts[local_idx]
        if cnt == Int32(0)
            return
        end
        g_idx = local_idx + cell_offset
        out = owned_ends[local_idx] - cnt
        np = n_planes[local_idx]
        for p in Int32(1):np
            if m_face_active[local_idx, p]
                nbr = plane_neighbor[local_idx, p]
                tag = plane_tag[local_idx, p]
                fnx = m_face_nx[local_idx, p]
                fny = m_face_ny[local_idx, p]
                fnz = m_face_nz[local_idx, p]
                if is_canonical_owned_face(g_idx, nbr, tag, fnx, fny, fnz)
                    out += Int32(1)
                    face_owner[out] = g_idx
                    face_neighbor[out] = nbr
                    face_owner_plane[out] = p
                    face_tag[out] = tag
                    face_area[out] = m_face_area[local_idx, p]
                    face_nx[out] = fnx
                    face_ny[out] = fny
                    face_nz[out] = fnz
                    face_cx[out] = m_face_cx[local_idx, p]
                    face_cy[out] = m_face_cy[local_idx, p]
                    face_cz[out] = m_face_cz[local_idx, p]
                    face_plane_d[out] = plane_d[local_idx, p]
                    face_inc_counts[out] = (nbr > Int32(0) && nbr <= n_owned_global) ? Int32(2) : Int32(1)
                end
            end
        end
    end
end

@kernel function copy_chunk_cell_metrics_kernel!(
    dst_vol,
    dst_cx,
    dst_cy,
    dst_cz,
    dst_scale,
    dst_rmax2,
    @Const(src_vol),
    @Const(src_cx),
    @Const(src_cy),
    @Const(src_cz),
    @Const(src_scale),
    @Const(src_rmax2),
    cell_offset::Int32,
)
    i = Int32(@index(Global))
    @inbounds begin
        g = i + cell_offset
        dst_vol[g] = src_vol[i]
        dst_cx[g] = src_cx[i]
        dst_cy[g] = src_cy[i]
        dst_cz[g] = src_cz[i]
        dst_scale[g] = src_scale[i]
        dst_rmax2[g] = src_rmax2[i]
    end
end

function empty_face_graph(backend, n_cells::Int)
    offsets = allocate_device(backend, Int32, n_cells + 1)
    fill!(offsets, Int32(1))
    return FaceGraph(
        Int32(n_cells), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
        zeros_device(backend, Int32, 0),
        zeros_device(backend, Int32, 0),
        zeros_device(backend, Int32, 0),
        zeros_device(backend, UInt8, 0),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
        offsets,
        zeros_device(backend, Int32, 0),
        zeros_device(backend, Int8, 0),
    )
end

"""
    build_voronoi_compact(backend, gen_x, gen_y, gen_z, domain; n_build=length(gen_x), sdf=EmptySDF(), mirror_band=0.0, target_per_cell=4.0, ambient_x=nothing, ambient_y=nothing, ambient_z=nothing, init_radius=0.0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES, chunk_size=DEFAULT_VORONOI_CHUNK_SIZE, extract_graph=true, spatial_index=:auto, clipper_backend=:auto, face_capacity_override=0) -> CompactVoronoiMesh

Construct an exact 3D clipped Voronoi tessellation for cells `1:n_build`
against all sites in `(gen_x, gen_y, gen_z)` and return a memory-compact
`CompactVoronoiMesh`.

When `clipper_backend` resolves to `:kokkos` (default `:auto` when
`libtyphoon_kokkos.so` is compiled and `spatial_index` resolves to `:lbvh`),
clipping, metrics, and canonical face emission run in a single fused C++/Kokkos
pass with zero HBM `PolyhedronWorkspace` allocation. Otherwise, cells stream in
chunks of at most `chunk_size` through the pure-Julia clipper scratchpad.
"""
function build_voronoi_compact(
    backend,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    domain::AbstractDomain;
    n_build::Integer = length(gen_x),
    sdf::AbstractFluidSDF = EmptySDF(),
    mirror_band::Float64 = 0.0,
    target_per_cell::Float64 = 4.0,
    ambient_x::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_y::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_z::Union{Nothing, AbstractVector{Float64}} = nothing,
    init_radius::Float64 = 0.0,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
    chunk_size::Integer = DEFAULT_VORONOI_CHUNK_SIZE,
    extract_graph::Bool = true,
    spatial_index::Symbol = :auto,
    clipper_backend::Symbol = :auto,
    face_capacity_override::Integer = 0,
)
    nb = Int(n_build)
    n_fluid = length(gen_x)
    nb <= n_fluid || error("n_build ($nb) cannot exceed length(gen_x) ($n_fluid).")

    if nb == 0 || n_fluid == 0
        g_empty = empty_face_graph(backend, 0)
        z = zeros_device(backend, Float64, 0)
        return CompactVoronoiMesh(Int32(0), g_empty, z, z, z, z, z, z, z)
    end

    idx_mode = resolve_voronoi_spatial_index(spatial_index)
    clip_mode = resolve_voronoi_clipper_backend(clipper_backend, idx_mode, max_planes, max_vertices, backend, sdf)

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
        fallback_spatial = spatial_index
        mesh = try
            build_voronoi_compact_kokkos(
                backend,
                prep,
                nb,
                domain,
                sdf;
                max_planes = max_planes,
                max_vertices = max_vertices,
                extract_graph = extract_graph,
                face_capacity_override = face_capacity_override,
            )
        catch err
            err isa VoronoiCellCapacityError || rethrow()
            can_raise_capacity = (err.status == 1 && Int(max_planes) < Int(MAX_CLIPPER_PLANES)) ||
                (err.status == 2 && Int(max_vertices) < Int(MAX_CLIPPER_VERTICES))
            can_grid_fallback = (idx_mode === :lbvh) && (spatial_index === :auto) && (clipper_backend === :auto)
            (can_raise_capacity || can_grid_fallback) || rethrow()
            if !can_raise_capacity && can_grid_fallback
                fallback_spatial = :grid
            end
            nothing
        end
        if mesh === nothing
            free_voronoi_search_index!(prep.index)
            if prep.owned_all_sites
                free_device_array!(prep.all_x)
                free_device_array!(prep.all_y)
                free_device_array!(prep.all_z)
            end
            larger_planes = min(2 * Int(max_planes), Int(MAX_CLIPPER_PLANES))
            larger_vertices = min(2 * Int(max_vertices), Int(MAX_CLIPPER_VERTICES))
            @info "Voronoi cell overflowed the Kokkos clipper capacity (max_planes=$max_planes, max_vertices=$max_vertices); rebuilding with the Julia clipper (spatial_index=$fallback_spatial, max_planes=$larger_planes, max_vertices=$larger_vertices)." maxlog = 20
            return build_voronoi_compact(
                backend, gen_x, gen_y, gen_z, domain;
                n_build = n_build,
                sdf = sdf,
                mirror_band = mirror_band,
                target_per_cell = target_per_cell,
                ambient_x = ambient_x,
                ambient_y = ambient_y,
                ambient_z = ambient_z,
                init_radius = init_radius,
                max_planes = larger_planes,
                max_vertices = larger_vertices,
                chunk_size = chunk_size,
                extract_graph = extract_graph,
                spatial_index = fallback_spatial,
                clipper_backend = :julia,
                face_capacity_override = face_capacity_override,
            )
        end
        mesh = attach_wall_ghost_sources(mesh, prep)
        free_voronoi_search_index!(prep.index)
        if prep.owned_all_sites
            free_device_array!(prep.all_x)
            free_device_array!(prep.all_y)
            free_device_array!(prep.all_z)
        end
        return mesh
    end

    eff_chunk = chunk_size > 0 ? min(nb, Int(chunk_size)) : nb
    ws_c = PolyhedronWorkspace(backend, eff_chunk; max_planes = max_planes, max_vertices = max_vertices)
    metrics_c = PolyhedronMetrics(backend, eff_chunk; max_planes = max_planes)
    status_c = zeros_device(backend, Int32, eff_chunk)
    owned_counts_c = extract_graph ? allocate_device(backend, Int32, eff_chunk) : nothing

    vol = zeros_device(backend, Float64, nb)
    cx = zeros_device(backend, Float64, nb)
    cy = zeros_device(backend, Float64, nb)
    cz = zeros_device(backend, Float64, nb)
    cscale = zeros_device(backend, Float64, nb)
    rmax2 = zeros_device(backend, Float64, nb)

    chunk_faces = Any[]
    total_faces = 0

    c0 = 1
    while c0 <= nb
        c1 = min(c0 + eff_chunk - 1, nb)
        m = c1 - c0 + 1
        cell_off = Int32(c0 - 1)

        launch_clip_voronoi_cells!(
            backend,
            ws_c,
            status_c,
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
            Int32(max_planes),
            Int32(max_vertices),
            cell_off,
            m,
        )

        check_voronoi_status_codes(view(status_c, 1:m), "Chunked Voronoi construction in chunk [$c0:$c1]"; cell_offset = cell_off)

        compute_polyhedron_metrics!(metrics_c, ws_c, gen_x, gen_y, gen_z; cell_offset = cell_off, n_cells = m)

        copy_chunk_cell_metrics_kernel!(backend)(
            vol, cx, cy, cz, cscale, rmax2,
            metrics_c.volume,
            metrics_c.centroid_x,
            metrics_c.centroid_y,
            metrics_c.centroid_z,
            ws_c.cell_scale,
            metrics_c.max_radius_sq,
            cell_off;
            ndrange = m,
        )

        if extract_graph
            count_owned_faces_chunk_kernel!(backend)(
                owned_counts_c,
                ws_c.n_planes,
                ws_c.plane_neighbor,
                ws_c.plane_tag,
                metrics_c.face_active,
                metrics_c.face_nx,
                metrics_c.face_ny,
                metrics_c.face_nz,
                cell_off;
                ndrange = m,
            )
            cnt_view = view(owned_counts_c, 1:m)
            owned_ends_c = cumsum(cnt_view)
            nf_c = Int(sum(cnt_view))
            if nf_c > 0
                fo = allocate_device(backend, Int32, nf_c)
                fn = allocate_device(backend, Int32, nf_c)
                fp = allocate_device(backend, Int32, nf_c)
                ft = allocate_device(backend, UInt8, nf_c)
                fa = allocate_device(backend, Float64, nf_c)
                fnx = allocate_device(backend, Float64, nf_c)
                fny = allocate_device(backend, Float64, nf_c)
                fnz = allocate_device(backend, Float64, nf_c)
                fcx = allocate_device(backend, Float64, nf_c)
                fcy = allocate_device(backend, Float64, nf_c)
                fcz = allocate_device(backend, Float64, nf_c)
                fpd = allocate_device(backend, Float64, nf_c)
                fic = allocate_device(backend, Int32, nf_c)

                scatter_owned_faces_chunk_kernel!(backend)(
                    fo, fn, fp, ft, fa, fnx, fny, fnz, fcx, fcy, fcz, fpd, fic,
                    cnt_view, owned_ends_c,
                    ws_c.n_planes, ws_c.plane_d, ws_c.plane_neighbor, ws_c.plane_tag,
                    metrics_c.face_active, metrics_c.face_area,
                    metrics_c.face_nx, metrics_c.face_ny, metrics_c.face_nz,
                    metrics_c.face_cx, metrics_c.face_cy, metrics_c.face_cz,
                    cell_off, Int32(nb);
                    ndrange = m,
                )
                push!(chunk_faces, (nf_c, fo, fn, fp, ft, fa, fnx, fny, fnz, fcx, fcy, fcz, fpd, fic))
                total_faces += nf_c
            end
            free_device_array!(owned_ends_c)
        end

        c0 = c1 + 1
    end

    free_polyhedron_scratch!(ws_c, metrics_c)
    free_device_array!(status_c)
    if owned_counts_c !== nothing
        free_device_array!(owned_counts_c)
    end
    free_voronoi_search_index!(prep.index)
    if prep.owned_all_sites
        free_device_array!(prep.all_x)
        free_device_array!(prep.all_y)
        free_device_array!(prep.all_z)
    end

    if !extract_graph || total_faces == 0
        g_empty = empty_face_graph(backend, nb)
        return CompactVoronoiMesh(
            Int32(nb), g_empty, zeros_device(backend, Float64, 0),
            vol, cx, cy, cz, cscale, rmax2,
        )
    end

    if length(chunk_faces) == 1
        _, face_owner, face_neighbor, face_owner_plane, face_tag,
        face_area, face_nx, face_ny, face_nz, face_cx, face_cy, face_cz,
        face_plane_d, face_inc_counts = chunk_faces[1]
    else
        face_owner = allocate_device(backend, Int32, total_faces)
        face_neighbor = allocate_device(backend, Int32, total_faces)
        face_owner_plane = allocate_device(backend, Int32, total_faces)
        face_tag = allocate_device(backend, UInt8, total_faces)
        face_area = allocate_device(backend, Float64, total_faces)
        face_nx = allocate_device(backend, Float64, total_faces)
        face_ny = allocate_device(backend, Float64, total_faces)
        face_nz = allocate_device(backend, Float64, total_faces)
        face_cx = allocate_device(backend, Float64, total_faces)
        face_cy = allocate_device(backend, Float64, total_faces)
        face_cz = allocate_device(backend, Float64, total_faces)
        face_plane_d = allocate_device(backend, Float64, total_faces)
        face_inc_counts = allocate_device(backend, Int32, total_faces)

        off = 0
        for cf in chunk_faces
            nf_c, fo, fn, fp, ft, fa, fnx, fny, fnz, fcx, fcy, fcz, fpd, fic = cf
            rng = (off + 1):(off + nf_c)
            copyto!(view(face_owner, rng), fo); free_device_array!(fo)
            copyto!(view(face_neighbor, rng), fn); free_device_array!(fn)
            copyto!(view(face_owner_plane, rng), fp); free_device_array!(fp)
            copyto!(view(face_tag, rng), ft); free_device_array!(ft)
            copyto!(view(face_area, rng), fa); free_device_array!(fa)
            copyto!(view(face_nx, rng), fnx); free_device_array!(fnx)
            copyto!(view(face_ny, rng), fny); free_device_array!(fny)
            copyto!(view(face_nz, rng), fnz); free_device_array!(fnz)
            copyto!(view(face_cx, rng), fcx); free_device_array!(fcx)
            copyto!(view(face_cy, rng), fcy); free_device_array!(fcy)
            copyto!(view(face_cz, rng), fcz); free_device_array!(fcz)
            copyto!(view(face_plane_d, rng), fpd); free_device_array!(fpd)
            copyto!(view(face_inc_counts, rng), fic); free_device_array!(fic)
            off += nf_c
        end
    end

    face_inc_ends = cumsum(face_inc_counts)
    n_inc = Int(sum(face_inc_counts))

    graph = assemble_face_graph_from_faces(
        backend,
        nb,
        total_faces,
        face_owner,
        face_neighbor,
        face_owner_plane,
        face_tag,
        face_area,
        face_nx,
        face_ny,
        face_nz,
        face_cx,
        face_cy,
        face_cz,
        face_inc_counts,
        face_inc_ends,
        n_inc,
    )
    free_device_array!(face_inc_counts)
    free_device_array!(face_inc_ends)

    mesh = CompactVoronoiMesh(
        Int32(nb),
        graph,
        face_plane_d,
        vol,
        cx,
        cy,
        cz,
        cscale,
        rmax2,
    )
    return attach_wall_ghost_sources(mesh, prep)
end
