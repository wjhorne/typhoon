"""
    PolyhedronMetrics{VF, VI, MF, MB}

Structure-of-Arrays device container holding exact cell-level and face-level
geometric metrics computed from a `PolyhedronWorkspace`.

Cell centroids and face centroids are stored in global 3D coordinates (adding
the generator origin `(gen_x[i], gen_y[i], gen_z[i])` back to local
cell-centered polygon coordinates).
"""
struct PolyhedronMetrics{
    VF <: AbstractVector{Float64},
    VI <: AbstractVector{Int32},
    MF <: AbstractMatrix{Float64},
    MB <: AbstractMatrix{Bool},
}
    n_cells::Int32
    volume::VF
    centroid_x::VF
    centroid_y::VF
    centroid_z::VF
    surface_area::VF
    closure_err_x::VF
    closure_err_y::VF
    closure_err_z::VF
    max_radius_sq::VF
    n_active_faces::VI
    face_area::MF
    face_nx::MF
    face_ny::MF
    face_nz::MF
    face_cx::MF
    face_cy::MF
    face_cz::MF
    face_active::MB
end

"""
    PolyhedronMetrics(backend, n_cells; max_planes=DEFAULT_MAX_PLANES)

Allocate a device-resident `PolyhedronMetrics` container matching a
`PolyhedronWorkspace` with `n_cells` cells and `max_planes` plane slots.
"""
function PolyhedronMetrics(
    backend,
    n_cells::Integer;
    max_planes::Integer = DEFAULT_MAX_PLANES,
)
    nc = Int32(n_cells)
    mp = Int32(max_planes)
    vf = zeros_device(backend, Float64, nc)
    vi = zeros_device(backend, Int32, nc)
    mf = zeros_device(backend, Float64, nc, mp)
    mb = zeros_device(backend, Bool, nc, mp)

    return PolyhedronMetrics{typeof(vf), typeof(vi), typeof(mf), typeof(mb)}(
        nc,
        vf,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        vi,
        mf,
        zeros_device(backend, Float64, nc, mp),
        zeros_device(backend, Float64, nc, mp),
        zeros_device(backend, Float64, nc, mp),
        zeros_device(backend, Float64, nc, mp),
        zeros_device(backend, Float64, nc, mp),
        zeros_device(backend, Float64, nc, mp),
        mb,
    )
end

@inline function next_plane_on_face(
    p1::Int32,
    p2::Int32,
    p3::Int32,
    target_plane::Int32,
)
    if p1 == target_plane
        return (true, p2, p3)
    elseif p2 == target_plane
        return (true, p3, p1)
    elseif p3 == target_plane
        return (true, p1, p2)
    else
        return (false, Int32(0), Int32(0))
    end
end

@kernel function compute_polyhedron_metrics_kernel!(
    volume,
    centroid_x,
    centroid_y,
    centroid_z,
    surface_area,
    closure_err_x,
    closure_err_y,
    closure_err_z,
    max_radius_sq,
    n_active_faces,
    face_area,
    face_nx,
    face_ny,
    face_nz,
    face_cx,
    face_cy,
    face_cz,
    face_active,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(plane_nx),
    @Const(plane_ny),
    @Const(plane_nz),
    @Const(n_planes),
    @Const(vert_x),
    @Const(vert_y),
    @Const(vert_z),
    @Const(vert_p1),
    @Const(vert_p2),
    @Const(vert_p3),
    @Const(n_vertices),
    @Const(cell_scale),
    @Const(is_empty),
    max_planes::Int32,
    cell_offset::Int32,
)
    cell_idx = Int32(@index(Global))
    @inbounds begin
        g_idx = cell_idx + cell_offset
        gx = gen_x[g_idx]
        gy = gen_y[g_idx]
        gz = gen_z[g_idx]
        np = n_planes[cell_idx]
        nv = n_vertices[cell_idx]

        for p in Int32(1):max_planes
            face_area[cell_idx, p] = 0.0
            face_nx[cell_idx, p] = 0.0
            face_ny[cell_idx, p] = 0.0
            face_nz[cell_idx, p] = 0.0
            face_cx[cell_idx, p] = 0.0
            face_cy[cell_idx, p] = 0.0
            face_cz[cell_idx, p] = 0.0
            face_active[cell_idx, p] = false
        end

        if is_empty[cell_idx] || nv < Int32(4)
            volume[cell_idx] = 0.0
            centroid_x[cell_idx] = gx
            centroid_y[cell_idx] = gy
            centroid_z[cell_idx] = gz
            surface_area[cell_idx] = 0.0
            closure_err_x[cell_idx] = 0.0
            closure_err_y[cell_idx] = 0.0
            closure_err_z[cell_idx] = 0.0
            max_radius_sq[cell_idx] = 0.0
            n_active_faces[cell_idx] = Int32(0)
            return
        end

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
        max_radius_sq[cell_idx] = rmax_sq

        area_tol = 1.0e-14 * cell_scale[cell_idx] * cell_scale[cell_idx]
        cell_vol = 0.0
        cell_mx = 0.0
        cell_my = 0.0
        cell_mz = 0.0
        total_area = 0.0
        cerr_x = 0.0
        cerr_y = 0.0
        cerr_z = 0.0
        active_count = Int32(0)

        for p in Int32(1):np
            v_start = Int32(0)
            curr_r = Int32(0)
            for v in Int32(1):nv
                found, _, r_plane = next_plane_on_face(
                    vert_p1[cell_idx, v],
                    vert_p2[cell_idx, v],
                    vert_p3[cell_idx, v],
                    p,
                )
                if found
                    v_start = v
                    curr_r = r_plane
                    break
                end
            end

            if v_start == Int32(0)
                continue
            end

            v0x = vert_x[cell_idx, v_start]
            v0y = vert_y[cell_idx, v_start]
            v0z = vert_z[cell_idx, v_start]

            pnx = plane_nx[cell_idx, p]
            pny = plane_ny[cell_idx, p]
            pnz = plane_nz[cell_idx, p]

            af_x = 0.0
            af_y = 0.0
            af_z = 0.0
            af_signed = 0.0
            fm_x = 0.0
            fm_y = 0.0
            fm_z = 0.0

            v_prev = v_start
            for _ in Int32(1):nv
                v_next = Int32(0)
                next_r = Int32(0)
                for v in Int32(1):nv
                    found, q_plane, r_plane = next_plane_on_face(
                        vert_p1[cell_idx, v],
                        vert_p2[cell_idx, v],
                        vert_p3[cell_idx, v],
                        p,
                    )
                    if found && q_plane == curr_r
                        v_next = v
                        next_r = r_plane
                        break
                    end
                end

                if v_next == Int32(0) || v_next == v_start
                    break
                end

                if v_prev != v_start
                    v1x = vert_x[cell_idx, v_prev]
                    v1y = vert_y[cell_idx, v_prev]
                    v1z = vert_z[cell_idx, v_prev]

                    v2x = vert_x[cell_idx, v_next]
                    v2y = vert_y[cell_idx, v_next]
                    v2z = vert_z[cell_idx, v_next]

                    e1x = v1x - v0x
                    e1y = v1y - v0y
                    e1z = v1z - v0z

                    e2x = v2x - v0x
                    e2y = v2y - v0y
                    e2z = v2z - v0z

                    tx = 0.5 * (e1y * e2z - e1z * e2y)
                    ty = 0.5 * (e1z * e2x - e1x * e2z)
                    tz = 0.5 * (e1x * e2y - e1y * e2x)

                    af_x += tx
                    af_y += ty
                    af_z += tz

                    tri_area = tx * pnx + ty * pny + tz * pnz
                    af_signed += tri_area

                    sum_x = v0x + v1x + v2x
                    sum_y = v0y + v1y + v2y
                    sum_z = v0z + v1z + v2z

                    fm_x += tri_area * (sum_x / 3.0)
                    fm_y += tri_area * (sum_y / 3.0)
                    fm_z += tri_area * (sum_z / 3.0)

                    tet_vol = (v0x * tx + v0y * ty + v0z * tz) / 3.0
                    cell_vol += tet_vol
                    cell_mx += 0.25 * tet_vol * sum_x
                    cell_my += 0.25 * tet_vol * sum_y
                    cell_mz += 0.25 * tet_vol * sum_z
                end

                v_prev = v_next
                curr_r = next_r
            end

            area_mag = sqrt(af_x * af_x + af_y * af_y + af_z * af_z)
            if area_mag > area_tol && af_signed > area_tol
                inv_signed = 1.0 / af_signed

                face_active[cell_idx, p] = true
                face_area[cell_idx, p] = af_signed
                face_nx[cell_idx, p] = pnx
                face_ny[cell_idx, p] = pny
                face_nz[cell_idx, p] = pnz
                face_cx[cell_idx, p] = gx + fm_x * inv_signed
                face_cy[cell_idx, p] = gy + fm_y * inv_signed
                face_cz[cell_idx, p] = gz + fm_z * inv_signed

                total_area += af_signed
                cerr_x += af_signed * pnx
                cerr_y += af_signed * pny
                cerr_z += af_signed * pnz
                active_count += Int32(1)
            end
        end

        volume[cell_idx] = cell_vol
        if cell_vol > 0.0
            inv_vol = 1.0 / cell_vol
            centroid_x[cell_idx] = gx + cell_mx * inv_vol
            centroid_y[cell_idx] = gy + cell_my * inv_vol
            centroid_z[cell_idx] = gz + cell_mz * inv_vol
        else
            centroid_x[cell_idx] = gx
            centroid_y[cell_idx] = gy
            centroid_z[cell_idx] = gz
        end

        surface_area[cell_idx] = total_area
        closure_err_x[cell_idx] = cerr_x
        closure_err_y[cell_idx] = cerr_y
        closure_err_z[cell_idx] = cerr_z
        n_active_faces[cell_idx] = active_count
    end
end

"""
    compute_polyhedron_metrics!(metrics, ws, gen_x, gen_y, gen_z; cell_offset=0, n_cells=Int(ws.n_cells))

Compute exact 3D face areas, outward unit normals, face centroids, cell
volumes, cell centroids, watertightness closure residuals, and bounding
security radii squared for `n_cells` polyhedra in `ws` on the active compute
backend. When `cell_offset > 0`, generator origins are read from
`(cell_offset + 1):(cell_offset + n_cells)` to support chunked streaming.
"""
function compute_polyhedron_metrics!(
    metrics::PolyhedronMetrics,
    ws::PolyhedronWorkspace{MaxP, MaxV},
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64};
    cell_offset::Integer = 0,
    n_cells::Integer = Int(ws.n_cells),
) where {MaxP, MaxV}
    nc = Int(n_cells)
    nc <= 0 && return nothing
    backend = KernelAbstractions.get_backend(ws.plane_nx)
    kernel = compute_polyhedron_metrics_kernel!(backend)
    kernel(
        metrics.volume,
        metrics.centroid_x,
        metrics.centroid_y,
        metrics.centroid_z,
        metrics.surface_area,
        metrics.closure_err_x,
        metrics.closure_err_y,
        metrics.closure_err_z,
        metrics.max_radius_sq,
        metrics.n_active_faces,
        metrics.face_area,
        metrics.face_nx,
        metrics.face_ny,
        metrics.face_nz,
        metrics.face_cx,
        metrics.face_cy,
        metrics.face_cz,
        metrics.face_active,
        gen_x,
        gen_y,
        gen_z,
        ws.plane_nx,
        ws.plane_ny,
        ws.plane_nz,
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
        Int32(MaxP),
        Int32(cell_offset);
        ndrange = nc,
    )
    return nothing
end

"""
    free_polyhedron_scratch!(ws::PolyhedronWorkspace, metrics::PolyhedronMetrics)

Eagerly release device memory owned by temporary clipping scratch containers
`ws` and `metrics` back to the CUDA pool (no-op on CPU).
"""
function free_polyhedron_scratch!(ws::PolyhedronWorkspace, metrics::PolyhedronMetrics)
    free_device_array!(ws.plane_nx)
    free_device_array!(ws.plane_ny)
    free_device_array!(ws.plane_nz)
    free_device_array!(ws.plane_d)
    free_device_array!(ws.plane_neighbor)
    free_device_array!(ws.plane_tag)
    free_device_array!(ws.n_planes)
    free_device_array!(ws.vert_x)
    free_device_array!(ws.vert_y)
    free_device_array!(ws.vert_z)
    free_device_array!(ws.vert_p1)
    free_device_array!(ws.vert_p2)
    free_device_array!(ws.vert_p3)
    free_device_array!(ws.n_vertices)
    free_device_array!(ws.cell_scale)
    free_device_array!(ws.is_empty)

    free_device_array!(metrics.volume)
    free_device_array!(metrics.centroid_x)
    free_device_array!(metrics.centroid_y)
    free_device_array!(metrics.centroid_z)
    free_device_array!(metrics.surface_area)
    free_device_array!(metrics.closure_err_x)
    free_device_array!(metrics.closure_err_y)
    free_device_array!(metrics.closure_err_z)
    free_device_array!(metrics.max_radius_sq)
    free_device_array!(metrics.n_active_faces)
    free_device_array!(metrics.face_area)
    free_device_array!(metrics.face_nx)
    free_device_array!(metrics.face_ny)
    free_device_array!(metrics.face_nz)
    free_device_array!(metrics.face_cx)
    free_device_array!(metrics.face_cy)
    free_device_array!(metrics.face_cz)
    free_device_array!(metrics.face_active)
    return nothing
end
