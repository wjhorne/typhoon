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
                    face_neighbor[out] = nbr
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

    cell_start = allocate_device(backend, Int32, n_cells)
    cell_end = allocate_device(backend, Int32, n_cells)
    init_empty_ranges_kernel!(backend)(cell_start, cell_end; ndrange = n_cells)
    fill_bucket_ranges_kernel!(backend)(cell_start, cell_end, sorted_cells, Int32(n_inc); ndrange = n_inc)

    cell_counts = allocate_device(backend, Int32, n_cells)
    range_lengths_kernel!(backend)(cell_counts, cell_start, cell_end; ndrange = n_cells)
    cell_ends = cumsum(cell_counts)
    cell_face_offsets = allocate_device(backend, Int32, n_cells + 1)
    ends_to_csr_offsets_kernel!(backend)(cell_face_offsets, cell_ends; ndrange = n_cells + 1)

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
