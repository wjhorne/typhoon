"""
    FaceTopologyStats

Summary of topological face persistence and face-flip counts across a moving
3D Voronoi step from `t^n` to `t^{n+1}`.
"""
struct FaceTopologyStats
    n_start_faces::Int32
    n_mid_faces::Int32
    n_end_faces::Int32
    n_persistent_faces::Int32
    n_appeared_faces::Int32
    n_vanished_faces::Int32
    n_flipped_faces::Int32
    n_mid_transient_faces::Int32
end

"""
    MovingVoronoiStep{FG, VF}

Result of a single moving 3D Voronoi time step `t^n -> t^{n+1}` resident on the
active compute backend.

Holds the start and end generator positions, effective unwrapped displacements,
start and end cell volumes, midpoint canonical `FaceGraph`, reconciled
skew-symmetric face swept volumes `face_swept_vol`, face normal velocities
`face_wn = face_swept_vol / (dt * face_area)`, geometric face distances
`face_dist`, PCG reconciliation stats, and topological face-flip telemetry.
"""
struct MovingVoronoiStep{FG <: FaceGraph, VF <: AbstractVector{Float64}}
    dt::Float64
    gen_x_start::VF
    gen_y_start::VF
    gen_z_start::VF
    gen_x_mid::VF
    gen_y_mid::VF
    gen_z_mid::VF
    gen_x_end::VF
    gen_y_end::VF
    gen_z_end::VF
    disp_x::VF
    disp_y::VF
    disp_z::VF
    vol_start::VF
    vol_mid::VF
    vol_end::VF
    centroid_x_mid::VF
    centroid_y_mid::VF
    centroid_z_mid::VF
    graph_mid::FG
    face_swept_vol::VF
    face_wn::VF
    face_dist::VF
    boundary_vol_correction::Float64
    pcg_result::PCGResult
    topology_stats::FaceTopologyStats
end

"""
    interpolate_sdf(sdf_start, sdf_end, theta)

Linearly interpolate between two structurally matching `AbstractFluidSDF`
definitions at normalized time fraction `theta in [0, 1]`.
"""
@inline interpolate_sdf(::EmptySDF, ::EmptySDF, theta::Float64) = EmptySDF()

function interpolate_sdf(s0::PlaneSDF, s1::PlaneSDF, theta::Float64)
    w0 = 1.0 - theta
    w1 = theta
    p0x = -s0.d * s0.nx
    p0y = -s0.d * s0.ny
    p0z = -s0.d * s0.nz
    p1x = -s1.d * s1.nx
    p1y = -s1.d * s1.ny
    p1z = -s1.d * s1.nz
    px = w0 * p0x + w1 * p1x
    py = w0 * p0y + w1 * p1y
    pz = w0 * p0z + w1 * p1z
    nx = w0 * s0.nx + w1 * s1.nx
    ny = w0 * s0.ny + w1 * s1.ny
    nz = w0 * s0.nz + w1 * s1.nz
    return plane_sdf_from_point_normal(px, py, pz, nx, ny, nz)
end

function interpolate_sdf(s0::SphereObstacleSDF, s1::SphereObstacleSDF, theta::Float64)
    w0 = 1.0 - theta
    w1 = theta
    return SphereObstacleSDF(
        w0 * s0.cx + w1 * s1.cx,
        w0 * s0.cy + w1 * s1.cy,
        w0 * s0.cz + w1 * s1.cz,
        w0 * s0.radius + w1 * s1.radius,
    )
end

function interpolate_sdf(s0::CylinderDuctSDF, s1::CylinderDuctSDF, theta::Float64)
    w0 = 1.0 - theta
    w1 = theta
    return CylinderDuctSDF(
        w0 * s0.cx + w1 * s1.cx,
        w0 * s0.cy + w1 * s1.cy,
        w0 * s0.cz + w1 * s1.cz,
        w0 * s0.ax + w1 * s1.ax,
        w0 * s0.ay + w1 * s1.ay,
        w0 * s0.az + w1 * s1.az,
        w0 * s0.radius + w1 * s1.radius,
    )
end

function interpolate_sdf(s0::CylinderObstacleSDF, s1::CylinderObstacleSDF, theta::Float64)
    w0 = 1.0 - theta
    w1 = theta
    return CylinderObstacleSDF(
        w0 * s0.cx + w1 * s1.cx,
        w0 * s0.cy + w1 * s1.cy,
        w0 * s0.cz + w1 * s1.cz,
        w0 * s0.ax + w1 * s1.ax,
        w0 * s0.ay + w1 * s1.ay,
        w0 * s0.az + w1 * s1.az,
        w0 * s0.radius + w1 * s1.radius,
    )
end

function interpolate_sdf(s0::CapsuleObstacleSDF, s1::CapsuleObstacleSDF, theta::Float64)
    w0 = 1.0 - theta
    w1 = theta
    return CapsuleObstacleSDF(
        w0 * s0.half_length + w1 * s1.half_length,
        w0 * s0.radius + w1 * s1.radius,
    )
end

function interpolate_sdf(s0::RoundedPlateObstacleSDF, s1::RoundedPlateObstacleSDF, theta::Float64)
    w0 = 1.0 - theta
    w1 = theta
    return RoundedPlateObstacleSDF(
        w0 * s0.half_length + w1 * s1.half_length,
        w0 * s0.half_width + w1 * s1.half_width,
        w0 * s0.radius + w1 * s1.radius,
    )
end

function interpolate_sdf(s0::StadiumObstacleSDF, s1::StadiumObstacleSDF, theta::Float64)
    w0 = 1.0 - theta
    w1 = theta
    return StadiumObstacleSDF(
        w0 * s0.half_length + w1 * s1.half_length,
        w0 * s0.radius + w1 * s1.radius,
    )
end

function interpolate_sdf(s0::RigidBodySDF, s1::RigidBodySDF, theta::Float64)
    w0 = 1.0 - theta
    w1 = theta
    return RigidBodySDF(
        interpolate_sdf(s0.inner, s1.inner, theta),
        w0 * s0.cx + w1 * s1.cx,
        w0 * s0.cy + w1 * s1.cy,
        w0 * s0.cz + w1 * s1.cz,
        quat_slerp(s0.quat, s1.quat, theta),
    )
end

function interpolate_sdf(c0::CompositeSDF, c1::CompositeSDF, theta::Float64)
    length(c0.components) == length(c1.components) ||
        error("CompositeSDF interpolation requires matching component counts.")
    comps = map((a, b) -> interpolate_sdf(a, b, theta), c0.components, c1.components)
    return CompositeSDF(comps)
end

@inline function minimum_image_delta(delta::Float64, len::Float64, is_periodic::Bool)
    if !is_periodic
        return delta
    end
    return delta - round(delta / len) * len
end

@inline function project_extra_portals_point(::Tuple{}, x::Float64, y::Float64, z::Float64, margin::Float64)
    return (x, y, z)
end

@inline function project_extra_portals_point(portals::Tuple, x::Float64, y::Float64, z::Float64, margin::Float64)
    p = first(portals)
    s = p.nx * x + p.ny * y + p.nz * z + p.d
    if s > -margin
        push = s + margin
        x -= push * p.nx
        y -= push * p.ny
        z -= push * p.nz
    end
    return project_extra_portals_point(Base.tail(portals), x, y, z, margin)
end

@inline function clamp_or_wrap_axis(
    val::Float64,
    lo::Float64,
    hi::Float64,
    is_periodic::Bool,
    is_unbounded::Bool,
    margin::Float64,
)
    if is_unbounded
        return val
    elseif is_periodic
        return wrap_periodic_coord(val, lo, hi, true)
    else
        m = min(margin, 0.25 * (hi - lo))
        return clamp(val, lo + m, hi - m)
    end
end

@inline function project_point_into_fluid(
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    x::Float64,
    y::Float64,
    z::Float64,
    margin::Float64,
)
    ub_x = is_unbounded_x(domain)
    ub_y = is_unbounded_y(domain)
    ub_z = is_unbounded_z(domain)
    px = clamp_or_wrap_axis(x, domain.xmin, domain.xmax, domain.periodic_x, ub_x, margin)
    py = clamp_or_wrap_axis(y, domain.ymin, domain.ymax, domain.periodic_y, ub_y, margin)
    pz = clamp_or_wrap_axis(z, domain.zmin, domain.zmax, domain.periodic_z, ub_z, margin)

    for _ in Int32(1):Int32(6)
        px, py, pz = project_extra_portals_point(domain.extra_portals, px, py, pz, margin)
        phi, gx, gy, gz = eval_sdf(sdf, px, py, pz)
        if phi < margin
            push = margin - phi
            px += push * gx
            py += push * gy
            pz += push * gz
        end
        px = clamp_or_wrap_axis(px, domain.xmin, domain.xmax, domain.periodic_x, ub_x, margin)
        py = clamp_or_wrap_axis(py, domain.ymin, domain.ymax, domain.periodic_y, ub_y, margin)
        pz = clamp_or_wrap_axis(pz, domain.zmin, domain.zmax, domain.periodic_z, ub_z, margin)
        if point_inside_domain_and_sdf(domain, sdf, px, py, pz)
            phi_check, _, _, _ = eval_sdf(sdf, px, py, pz)
            if phi_check >= 0.99 * margin
                break
            end
        end
    end

    return (px, py, pz)
end

@kernel function advance_generators_velocity_kernel!(
    gen_x_end,
    gen_y_end,
    gen_z_end,
    gen_x_mid,
    gen_y_mid,
    gen_z_mid,
    disp_x,
    disp_y,
    disp_z,
    @Const(gen_x_start),
    @Const(gen_y_start),
    @Const(gen_z_start),
    @Const(vel_x),
    @Const(vel_y),
    @Const(vel_z),
    dt::Float64,
    domain::AbstractDomain,
    sdf_mid::AbstractFluidSDF,
    sdf_end::AbstractFluidSDF,
    margin::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        x0 = gen_x_start[i]
        y0 = gen_y_start[i]
        z0 = gen_z_start[i]

        lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
        ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
        lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

        raw_dx = vel_x[i] * dt
        raw_dy = vel_y[i] * dt
        raw_dz = vel_z[i] * dt

        cand_x = wrap_periodic_coord(x0 + raw_dx, domain.xmin, domain.xmax, domain.periodic_x)
        cand_y = wrap_periodic_coord(y0 + raw_dy, domain.ymin, domain.ymax, domain.periodic_y)
        cand_z = wrap_periodic_coord(z0 + raw_dz, domain.zmin, domain.zmax, domain.periodic_z)

        x1, y1, z1 = project_point_into_fluid(domain, sdf_end, cand_x, cand_y, cand_z, margin)

        proj_dx = minimum_image_delta(x1 - cand_x, lx, domain.periodic_x)
        proj_dy = minimum_image_delta(y1 - cand_y, ly, domain.periodic_y)
        proj_dz = minimum_image_delta(z1 - cand_z, lz, domain.periodic_z)

        eff_dx = raw_dx + proj_dx
        eff_dy = raw_dy + proj_dy
        eff_dz = raw_dz + proj_dz

        mc_x = wrap_periodic_coord(x0 + 0.5 * eff_dx, domain.xmin, domain.xmax, domain.periodic_x)
        mc_y = wrap_periodic_coord(y0 + 0.5 * eff_dy, domain.ymin, domain.ymax, domain.periodic_y)
        mc_z = wrap_periodic_coord(z0 + 0.5 * eff_dz, domain.zmin, domain.zmax, domain.periodic_z)

        xm, ym, zm = project_point_into_fluid(domain, sdf_mid, mc_x, mc_y, mc_z, 0.5 * margin)

        gen_x_end[i] = x1
        gen_y_end[i] = y1
        gen_z_end[i] = z1
        gen_x_mid[i] = xm
        gen_y_mid[i] = ym
        gen_z_mid[i] = zm
        disp_x[i] = eff_dx
        disp_y[i] = eff_dy
        disp_z[i] = eff_dz
    end
end

@kernel function compute_start_wall_clearance_kernel!(
    phi_out,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
)
    i = Int32(@index(Global))
    @inbounds begin
        x = gen_x[i]; y = gen_y[i]; z = gen_z[i]
        phi, _, _, _ = eval_sdf(sdf, x, y, z)
        if !is_unbounded_x(domain) && !domain.periodic_x
            phi = min(phi, min(x - domain.xmin, domain.xmax - x))
        end
        if !is_unbounded_y(domain) && !domain.periodic_y
            phi = min(phi, min(y - domain.ymin, domain.ymax - y))
        end
        if !is_unbounded_z(domain) && !domain.periodic_z
            phi = min(phi, min(z - domain.zmin, domain.zmax - z))
        end
        phi_out[i] = (isfinite(phi) && phi > 0.0) ? phi : Inf
    end
end

"""
    advance_generators!(gen_x_end, gen_y_end, gen_z_end, gen_x_mid, gen_y_mid, gen_z_mid, disp_x, disp_y, disp_z, gen_x_start, gen_y_start, gen_z_start, vel_x, vel_y, vel_z, dt, domain; sdf_start=EmptySDF(), sdf_mid=EmptySDF(), sdf_end=EmptySDF(), wall_margin=0.0)

Advance Voronoi generator positions over `dt` on-device using velocities
`(vel_x, vel_y, vel_z)`, wrapping periodic axes and projecting any encroached
generators strictly back into the valid fluid domain `(domain, sdf_end)` while
recording exact unwrapped displacements `(disp_x, disp_y, disp_z)` and midpoint
positions `(gen_x_mid, gen_y_mid, gen_z_mid)`.
"""
function advance_generators!(
    gen_x_end::AbstractVector{Float64},
    gen_y_end::AbstractVector{Float64},
    gen_z_end::AbstractVector{Float64},
    gen_x_mid::AbstractVector{Float64},
    gen_y_mid::AbstractVector{Float64},
    gen_z_mid::AbstractVector{Float64},
    disp_x::AbstractVector{Float64},
    disp_y::AbstractVector{Float64},
    disp_z::AbstractVector{Float64},
    gen_x_start::AbstractVector{Float64},
    gen_y_start::AbstractVector{Float64},
    gen_z_start::AbstractVector{Float64},
    vel_x::AbstractVector{Float64},
    vel_y::AbstractVector{Float64},
    vel_z::AbstractVector{Float64},
    dt::Float64,
    domain::AbstractDomain;
    sdf_start::AbstractFluidSDF = EmptySDF(),
    sdf_mid::AbstractFluidSDF = EmptySDF(),
    sdf_end::AbstractFluidSDF = EmptySDF(),
    wall_margin::Float64 = 0.0,
)
    dt > 0.0 || error("dt must be strictly positive.")
    n_cells = length(gen_x_start)
    n_cells == 0 && return nothing
    backend = KernelAbstractions.get_backend(gen_x_start)
    margin = if wall_margin > 0.0
        wall_margin
    else
        h_est = estimate_cloud_spacing(gen_x_start, gen_y_start, gen_z_start, domain)
        m_default = 1.0e-3 * h_est
        phi_buf = allocate_device(backend, Float64, n_cells)
        compute_start_wall_clearance_kernel!(backend, 256)(
            phi_buf, gen_x_start, gen_y_start, gen_z_start, domain, sdf_start;
            ndrange = n_cells,
        )
        min_phi = Float64(minimum(phi_buf))
        (isfinite(min_phi) && min_phi > 0.0) ? min(m_default, 0.25 * min_phi) : m_default
    end

    advance_generators_velocity_kernel!(backend, 256)(
        gen_x_end,
        gen_y_end,
        gen_z_end,
        gen_x_mid,
        gen_y_mid,
        gen_z_mid,
        disp_x,
        disp_y,
        disp_z,
        gen_x_start,
        gen_y_start,
        gen_z_start,
        vel_x,
        vel_y,
        vel_z,
        dt,
        domain,
        sdf_mid,
        sdf_end,
        margin;
        ndrange = n_cells,
    )
    return nothing
end

@inline function face_exists_in_graph(
    owner::Int32,
    nbr::Int32,
    tag::UInt8,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    other_offsets,
    other_ids,
    other_sign,
    other_owner,
    other_neighbor,
    other_tag,
    other_nx,
    other_ny,
    other_nz,
)
    @inbounds begin
        is_connected = (tag == FACE_INTERIOR || tag == FACE_PERIODIC)
        s = other_offsets[owner]
        e = other_offsets[owner + Int32(1)] - Int32(1)
        for idx in s:e
            g = other_ids[idx]
            otag = other_tag[g]
            if is_connected
                if otag != FACE_INTERIOR && otag != FACE_PERIODIC
                    continue
                end
                sgn = other_sign[idx]
                other_nbr = sgn > Int8(0) ? other_neighbor[g] : other_owner[g]
                if other_nbr == nbr
                    fsgn = Float64(sgn)
                    dot_n = fsgn * (nx * other_nx[g] + ny * other_ny[g] + nz * other_nz[g])
                    if dot_n > 0.5
                        return true
                    end
                end
            else
                if otag != tag
                    continue
                end
                dot_n = nx * other_nx[g] + ny * other_ny[g] + nz * other_nz[g]
                if dot_n > 0.5
                    return true
                end
            end
        end
        return false
    end
end

@kernel function match_faces_against_graph_kernel!(
    matched_flags,
    @Const(src_owner),
    @Const(src_neighbor),
    @Const(src_tag),
    @Const(src_nx),
    @Const(src_ny),
    @Const(src_nz),
    @Const(dst_offsets),
    @Const(dst_ids),
    @Const(dst_sign),
    @Const(dst_owner),
    @Const(dst_neighbor),
    @Const(dst_tag),
    @Const(dst_nx),
    @Const(dst_ny),
    @Const(dst_nz),
)
    f = Int32(@index(Global))
    @inbounds begin
        tag = src_tag[f]
        if tag != FACE_INTERIOR && tag != FACE_PERIODIC
            matched_flags[f] = Int32(-1)
            return
        end
        found = face_exists_in_graph(
            src_owner[f],
            src_neighbor[f],
            tag,
            src_nx[f],
            src_ny[f],
            src_nz[f],
            dst_offsets,
            dst_ids,
            dst_sign,
            dst_owner,
            dst_neighbor,
            dst_tag,
            dst_nx,
            dst_ny,
            dst_nz,
        )
        matched_flags[f] = found ? Int32(1) : Int32(0)
    end
end

@kernel function classify_mid_transient_kernel!(
    transient_flags,
    @Const(mid_owner),
    @Const(mid_neighbor),
    @Const(mid_tag),
    @Const(mid_nx),
    @Const(mid_ny),
    @Const(mid_nz),
    @Const(s_offsets),
    @Const(s_ids),
    @Const(s_sign),
    @Const(s_owner),
    @Const(s_neighbor),
    @Const(s_tag),
    @Const(s_nx),
    @Const(s_ny),
    @Const(s_nz),
    @Const(e_offsets),
    @Const(e_ids),
    @Const(e_sign),
    @Const(e_owner),
    @Const(e_neighbor),
    @Const(e_tag),
    @Const(e_nx),
    @Const(e_ny),
    @Const(e_nz),
)
    f = Int32(@index(Global))
    @inbounds begin
        tag = mid_tag[f]
        if tag != FACE_INTERIOR && tag != FACE_PERIODIC
            transient_flags[f] = Int32(0)
            return
        end
        in_start = face_exists_in_graph(
            mid_owner[f],
            mid_neighbor[f],
            tag,
            mid_nx[f],
            mid_ny[f],
            mid_nz[f],
            s_offsets,
            s_ids,
            s_sign,
            s_owner,
            s_neighbor,
            s_tag,
            s_nx,
            s_ny,
            s_nz,
        )
        in_end = face_exists_in_graph(
            mid_owner[f],
            mid_neighbor[f],
            tag,
            mid_nx[f],
            mid_ny[f],
            mid_nz[f],
            e_offsets,
            e_ids,
            e_sign,
            e_owner,
            e_neighbor,
            e_tag,
            e_nx,
            e_ny,
            e_nz,
        )
        transient_flags[f] = (in_start && in_end) ? Int32(0) : Int32(1)
    end
end

"""
    classify_face_topology(graph_start, graph_mid, graph_end) -> FaceTopologyStats

Compare canonical interior and periodic faces across start, midpoint, and end
`FaceGraph`s entirely on-device to count persistent, appeared, vanished, and
midpoint-transient (topologically flipped) faces.
"""
function classify_face_topology(
    graph_start::FaceGraph,
    graph_mid::FaceGraph,
    graph_end::FaceGraph,
)
    backend = KernelAbstractions.get_backend(graph_mid.face_area)

    n_s = Int(graph_start.n_faces)
    n_m = Int(graph_mid.n_faces)
    n_e = Int(graph_end.n_faces)

    n_persistent = Int32(0)
    n_vanished = Int32(0)
    if n_s > 0
        s_flags = allocate_device(backend, Int32, n_s)
        match_faces_against_graph_kernel!(backend, 256)(
            s_flags,
            graph_start.face_owner,
            graph_start.face_neighbor,
            graph_start.face_tag,
            graph_start.face_nx,
            graph_start.face_ny,
            graph_start.face_nz,
            graph_end.cell_face_offsets,
            graph_end.cell_face_ids,
            graph_end.cell_face_sign,
            graph_end.face_owner,
            graph_end.face_neighbor,
            graph_end.face_tag,
            graph_end.face_nx,
            graph_end.face_ny,
            graph_end.face_nz;
            ndrange = n_s,
        )
        n_persistent = Int32(count(==(Int32(1)), s_flags))
        n_vanished = Int32(count(==(Int32(0)), s_flags))
    end

    n_appeared = Int32(0)
    if n_e > 0
        e_flags = allocate_device(backend, Int32, n_e)
        match_faces_against_graph_kernel!(backend, 256)(
            e_flags,
            graph_end.face_owner,
            graph_end.face_neighbor,
            graph_end.face_tag,
            graph_end.face_nx,
            graph_end.face_ny,
            graph_end.face_nz,
            graph_start.cell_face_offsets,
            graph_start.cell_face_ids,
            graph_start.cell_face_sign,
            graph_start.face_owner,
            graph_start.face_neighbor,
            graph_start.face_tag,
            graph_start.face_nx,
            graph_start.face_ny,
            graph_start.face_nz;
            ndrange = n_e,
        )
        n_appeared = Int32(count(==(Int32(0)), e_flags))
    end

    n_mid_transient = Int32(0)
    if n_m > 0
        m_flags = allocate_device(backend, Int32, n_m)
        classify_mid_transient_kernel!(backend, 256)(
            m_flags,
            graph_mid.face_owner,
            graph_mid.face_neighbor,
            graph_mid.face_tag,
            graph_mid.face_nx,
            graph_mid.face_ny,
            graph_mid.face_nz,
            graph_start.cell_face_offsets,
            graph_start.cell_face_ids,
            graph_start.cell_face_sign,
            graph_start.face_owner,
            graph_start.face_neighbor,
            graph_start.face_tag,
            graph_start.face_nx,
            graph_start.face_ny,
            graph_start.face_nz,
            graph_end.cell_face_offsets,
            graph_end.cell_face_ids,
            graph_end.cell_face_sign,
            graph_end.face_owner,
            graph_end.face_neighbor,
            graph_end.face_tag,
            graph_end.face_nx,
            graph_end.face_ny,
            graph_end.face_nz;
            ndrange = n_m,
        )
        n_mid_transient = Int32(sum(m_flags))
    end

    return FaceTopologyStats(
        Int32(n_s),
        Int32(n_m),
        Int32(n_e),
        n_persistent,
        n_appeared,
        n_vanished,
        n_appeared + n_vanished,
        n_mid_transient,
    )
end

@inline function point_on_curved_sdf(
    sdf::AbstractFluidSDF,
    cx::Float64,
    cy::Float64,
    cz::Float64,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    r_cell::Float64,
)
    if is_planar_sdf(sdf)
        return false
    end
    phi, gx, gy, gz = eval_sdf(sdf, cx, cy, cz)
    align = -(nx * gx + ny * gy + nz * gz)
    return isfinite(phi) && (abs(phi) <= 0.75 * r_cell) && (align > 0.5)
end

@inline point_on_curved_sdf(
    c::CompositeSDF,
    cx::Float64,
    cy::Float64,
    cz::Float64,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    r_cell::Float64,
) = _point_on_curved_tuple(c.components, cx, cy, cz, nx, ny, nz, r_cell)

@inline _point_on_curved_tuple(::Tuple{}, cx, cy, cz, nx, ny, nz, r_cell) = false
@inline function _point_on_curved_tuple(t::Tuple, cx, cy, cz, nx, ny, nz, r_cell)
    if point_on_curved_sdf(first(t), cx, cy, cz, nx, ny, nz, r_cell)
        return true
    end
    return _point_on_curved_tuple(Base.tail(t), cx, cy, cz, nx, ny, nz, r_cell)
end


@inline function reflect_point_across_leaf_sdf(sdf::AbstractFluidSDF, x::Float64, y::Float64, z::Float64)
    phi, gx, gy, gz = eval_sdf(sdf, x, y, z)
    if !isfinite(phi)
        return (false, 0.0, 0.0, 0.0)
    end
    return (true, x - 2.0 * phi * gx, y - 2.0 * phi * gy, z - 2.0 * phi * gz)
end

@inline function periodic_separation_sq(
    dx::Float64, dy::Float64, dz::Float64,
    period_x::Float64, period_y::Float64, period_z::Float64,
    is_periodic_x::Bool, is_periodic_y::Bool, is_periodic_z::Bool,
)
    ex = minimum_image_delta(dx, period_x, is_periodic_x)
    ey = minimum_image_delta(dy, period_y, is_periodic_y)
    ez = minimum_image_delta(dz, period_z, is_periodic_z)
    return ex * ex + ey * ey + ez * ez
end

"""
    match_mirror_ghost_motion(sdf_start, sdf_mid, sdf_end, xm, ym, zm, xs, ys, zs, xe, ye, ze, ghost_x, ghost_y, ghost_z, tol_sq, periods...)

Test whether the midpoint mirror ghost of a fluid generator (midpoint position
`(xm, ym, zm)`) across any curved leaf of `sdf_mid` coincides, to within `sqrt(tol_sq)`
under periodic minimum imaging, with the wall-ghost site `(ghost_x, ghost_y, ghost_z)`
that produced a solid-wall bisector face. On a match, the same leaf of `sdf_start` and
`sdf_end` mirrors the generator's start and end positions, and the minimum-image ghost
displacement over the step is returned as `(true, dgx, dgy, dgz)`.

Composite SDFs are walked leaf by leaf in the same flattened order used for ghost
generation; `sdf_start`, `sdf_mid`, and `sdf_end` must share one component structure.
"""
@inline function match_mirror_ghost_motion(
    s0::AbstractFluidSDF, sm::AbstractFluidSDF, s1::AbstractFluidSDF,
    xm::Float64, ym::Float64, zm::Float64,
    xs::Float64, ys::Float64, zs::Float64,
    xe::Float64, ye::Float64, ze::Float64,
    ghost_x::Float64, ghost_y::Float64, ghost_z::Float64,
    tol_sq::Float64,
    period_x::Float64, period_y::Float64, period_z::Float64,
    is_periodic_x::Bool, is_periodic_y::Bool, is_periodic_z::Bool,
)
    if is_planar_sdf(sm)
        return (false, 0.0, 0.0, 0.0)
    end
    ok_m, gmx, gmy, gmz = reflect_point_across_leaf_sdf(sm, xm, ym, zm)
    ok_m || return (false, 0.0, 0.0, 0.0)
    sep_sq = periodic_separation_sq(
        gmx - ghost_x, gmy - ghost_y, gmz - ghost_z,
        period_x, period_y, period_z, is_periodic_x, is_periodic_y, is_periodic_z,
    )
    sep_sq <= tol_sq || return (false, 0.0, 0.0, 0.0)
    ok_s, gsx, gsy, gsz = reflect_point_across_leaf_sdf(s0, xs, ys, zs)
    ok_e, gex, gey, gez = reflect_point_across_leaf_sdf(s1, xe, ye, ze)
    (ok_s && ok_e) || return (false, 0.0, 0.0, 0.0)
    return (
        true,
        minimum_image_delta(gex - gsx, period_x, is_periodic_x),
        minimum_image_delta(gey - gsy, period_y, is_periodic_y),
        minimum_image_delta(gez - gsz, period_z, is_periodic_z),
    )
end

@inline function match_mirror_ghost_motion(
    c0::CompositeSDF, cm::CompositeSDF, c1::CompositeSDF,
    xm::Float64, ym::Float64, zm::Float64,
    xs::Float64, ys::Float64, zs::Float64,
    xe::Float64, ye::Float64, ze::Float64,
    ghost_x::Float64, ghost_y::Float64, ghost_z::Float64,
    tol_sq::Float64,
    period_x::Float64, period_y::Float64, period_z::Float64,
    is_periodic_x::Bool, is_periodic_y::Bool, is_periodic_z::Bool,
)
    return _match_mirror_ghost_motion_tuple(
        c0.components, cm.components, c1.components,
        xm, ym, zm, xs, ys, zs, xe, ye, ze, ghost_x, ghost_y, ghost_z, tol_sq,
        period_x, period_y, period_z, is_periodic_x, is_periodic_y, is_periodic_z,
    )
end

@inline _match_mirror_ghost_motion_tuple(::Tuple{}, ::Tuple{}, ::Tuple{}, args...) = (false, 0.0, 0.0, 0.0)
@inline function _match_mirror_ghost_motion_tuple(t0::Tuple, tm::Tuple, t1::Tuple, args...)
    hit = match_mirror_ghost_motion(first(t0), first(tm), first(t1), args...)
    hit[1] && return hit
    return _match_mirror_ghost_motion_tuple(Base.tail(t0), Base.tail(tm), Base.tail(t1), args...)
end

"""
    find_wall_ghost_source_motion(owner, wall_source, ghost_x, ghost_y, ghost_z, tol_sq, gen_*_mid, gen_*_start, gen_*_end, cell_face_offsets, cell_face_ids, face_owner, face_neighbor, face_tag, sdf_start, sdf_mid, sdf_end, periods...)

Identify the fluid generator whose curved-SDF mirror ghost is the wall-ghost site
`(ghost_x, ghost_y, ghost_z)` bounding a solid-wall face of cell `owner`. The clip-time
source `wall_source` (from `CompactVoronoiMesh.face_wall_source`, `0` if unknown) is
tested first; otherwise the owner itself and its 1-ring and 2-ring face-graph neighbors
are searched, which misses ghosts reflected through thin bodies from the far side. Returns
`(true, dgx, dgy, dgz)` with the ghost's displacement across the step, or
`(false, 0.0, 0.0, 0.0)` when no source is found.
"""
@inline function find_wall_ghost_source_motion(
    owner::Int32,
    wall_source::Int32,
    ghost_x::Float64, ghost_y::Float64, ghost_z::Float64,
    tol_sq::Float64,
    gen_x_mid, gen_y_mid, gen_z_mid,
    gen_x_start, gen_y_start, gen_z_start,
    gen_x_end, gen_y_end, gen_z_end,
    cell_face_offsets, cell_face_ids, face_owner, face_neighbor, face_tag,
    sdf_start::AbstractFluidSDF, sdf_mid::AbstractFluidSDF, sdf_end::AbstractFluidSDF,
    period_x::Float64, period_y::Float64, period_z::Float64,
    is_periodic_x::Bool, is_periodic_y::Bool, is_periodic_z::Bool,
)
    @inbounds begin
        if wall_source > Int32(0)
            hit = match_mirror_ghost_motion(
                sdf_start, sdf_mid, sdf_end,
                gen_x_mid[wall_source], gen_y_mid[wall_source], gen_z_mid[wall_source],
                gen_x_start[wall_source], gen_y_start[wall_source], gen_z_start[wall_source],
                gen_x_end[wall_source], gen_y_end[wall_source], gen_z_end[wall_source],
                ghost_x, ghost_y, ghost_z, tol_sq,
                period_x, period_y, period_z, is_periodic_x, is_periodic_y, is_periodic_z,
            )
            hit[1] && return hit
        end
        hit = match_mirror_ghost_motion(
            sdf_start, sdf_mid, sdf_end,
            gen_x_mid[owner], gen_y_mid[owner], gen_z_mid[owner],
            gen_x_start[owner], gen_y_start[owner], gen_z_start[owner],
            gen_x_end[owner], gen_y_end[owner], gen_z_end[owner],
            ghost_x, ghost_y, ghost_z, tol_sq,
            period_x, period_y, period_z, is_periodic_x, is_periodic_y, is_periodic_z,
        )
        hit[1] && return hit
        for ring_idx in cell_face_offsets[owner]:(cell_face_offsets[owner + Int32(1)] - Int32(1))
            f1 = cell_face_ids[ring_idx]
            t1 = face_tag[f1]
            (t1 == FACE_INTERIOR || t1 == FACE_PERIODIC) || continue
            j1 = face_owner[f1] == owner ? face_neighbor[f1] : face_owner[f1]
            (j1 > Int32(0) && j1 != owner) || continue
            hit = match_mirror_ghost_motion(
                sdf_start, sdf_mid, sdf_end,
                gen_x_mid[j1], gen_y_mid[j1], gen_z_mid[j1],
                gen_x_start[j1], gen_y_start[j1], gen_z_start[j1],
                gen_x_end[j1], gen_y_end[j1], gen_z_end[j1],
                ghost_x, ghost_y, ghost_z, tol_sq,
                period_x, period_y, period_z, is_periodic_x, is_periodic_y, is_periodic_z,
            )
            hit[1] && return hit
        end
        for ring_idx in cell_face_offsets[owner]:(cell_face_offsets[owner + Int32(1)] - Int32(1))
            f1 = cell_face_ids[ring_idx]
            t1 = face_tag[f1]
            (t1 == FACE_INTERIOR || t1 == FACE_PERIODIC) || continue
            j1 = face_owner[f1] == owner ? face_neighbor[f1] : face_owner[f1]
            (j1 > Int32(0) && j1 != owner) || continue
            for ring2_idx in cell_face_offsets[j1]:(cell_face_offsets[j1 + Int32(1)] - Int32(1))
                f2 = cell_face_ids[ring2_idx]
                t2 = face_tag[f2]
                (t2 == FACE_INTERIOR || t2 == FACE_PERIODIC) || continue
                j2 = face_owner[f2] == j1 ? face_neighbor[f2] : face_owner[f2]
                (j2 > Int32(0) && j2 != owner && j2 != j1) || continue
                hit = match_mirror_ghost_motion(
                    sdf_start, sdf_mid, sdf_end,
                    gen_x_mid[j2], gen_y_mid[j2], gen_z_mid[j2],
                    gen_x_start[j2], gen_y_start[j2], gen_z_start[j2],
                    gen_x_end[j2], gen_y_end[j2], gen_z_end[j2],
                    ghost_x, ghost_y, ghost_z, tol_sq,
                    period_x, period_y, period_z, is_periodic_x, is_periodic_y, is_periodic_z,
                )
                hit[1] && return hit
            end
        end
    end
    return (false, 0.0, 0.0, 0.0)
end


@inline wall_ghost_periodicity(::Nothing) = (1.0, 1.0, 1.0, false, false, false)
@inline function wall_ghost_periodicity(domain::AbstractDomain)
    return (
        domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0,
        domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0,
        domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0,
        domain.periodic_x,
        domain.periodic_y,
        domain.periodic_z,
    )
end

const WALL_GHOST_MATCH_RELATIVE_TOL = 1.0e-8

"""
    solid_wall_face_swept_volume(owner, wall_source, resolve_wall_ghost_motion, ...) -> (swept_volume, bnd_priority)

Baseline swept volume of a solid-wall face over one moving step.

Curved-SDF wall faces are Voronoi bisectors between the owner generator and a mirror
ghost site `g = x_owner + 2 * dist_wall * n`. When the ghost's source generator is
identified, the face moves with the same exact bisector kinematics used for interior
faces, `w_n = 0.5 (w_i + w_g) . n + (w_i - w_g) . (c - m) / d`, with `w_g` the ghost's
start-to-end displacement over `dt`; this is exact for rigid motion of generators and
bodies regardless of how far the clipped face departs from the SDF tangent plane.
Faces without an identifiable ghost (planar SDF and domain walls), or all faces when
`resolve_wall_ghost_motion` is `false` (start/end positions unavailable, e.g. halo
generators in the distributed step), fall back to the SDF level-set displacement
`(phi_end - phi_start) * area` at the face centroid.
"""
@inline function solid_wall_face_swept_volume(
    owner::Int32,
    wall_source::Int32,
    resolve_wall_ghost_motion::Bool,
    area::Float64,
    nx::Float64, ny::Float64, nz::Float64,
    cx::Float64, cy::Float64, cz::Float64,
    dist_wall::Float64,
    r_cell::Float64,
    dt::Float64,
    gen_x_mid, gen_y_mid, gen_z_mid,
    gen_x_start, gen_y_start, gen_z_start,
    gen_x_end, gen_y_end, gen_z_end,
    disp_x, disp_y, disp_z,
    cell_face_offsets, cell_face_ids, face_owner, face_neighbor, face_tag,
    sdf_start::AbstractFluidSDF, sdf_mid::AbstractFluidSDF, sdf_end::AbstractFluidSDF,
    period_x::Float64, period_y::Float64, period_z::Float64,
    is_periodic_x::Bool, is_periodic_y::Bool, is_periodic_z::Bool,
)
    @inbounds begin
        xi = gen_x_mid[owner]
        yi = gen_y_mid[owner]
        zi = gen_z_mid[owner]
        ghost_x = xi + 2.0 * dist_wall * nx
        ghost_y = yi + 2.0 * dist_wall * ny
        ghost_z = zi + 2.0 * dist_wall * nz
        tol = WALL_GHOST_MATCH_RELATIVE_TOL * max(r_cell, dist_wall)
        found, dgx, dgy, dgz = resolve_wall_ghost_motion ? find_wall_ghost_source_motion(
            owner, wall_source, ghost_x, ghost_y, ghost_z, tol * tol,
            gen_x_mid, gen_y_mid, gen_z_mid,
            gen_x_start, gen_y_start, gen_z_start,
            gen_x_end, gen_y_end, gen_z_end,
            cell_face_offsets, cell_face_ids, face_owner, face_neighbor, face_tag,
            sdf_start, sdf_mid, sdf_end,
            period_x, period_y, period_z, is_periodic_x, is_periodic_y, is_periodic_z,
        ) : (false, 0.0, 0.0, 0.0)
        if found && dist_wall > 0.0
            inv_dt = 1.0 / dt
            wxi = disp_x[owner] * inv_dt
            wyi = disp_y[owner] * inv_dt
            wzi = disp_z[owner] * inv_dt
            wxg = dgx * inv_dt
            wyg = dgy * inv_dt
            wzg = dgz * inv_dt
            d_pair = 2.0 * dist_wall
            mx = xi + dist_wall * nx
            my = yi + dist_wall * ny
            mz = zi + dist_wall * nz
            wn_trans = 0.5 * ((wxi + wxg) * nx + (wyi + wyg) * ny + (wzi + wzg) * nz)
            wn_rot = ((wxi - wxg) * (cx - mx) + (wyi - wyg) * (cy - my) + (wzi - wzg) * (cz - mz)) / d_pair
            swept = dt * (wn_trans + wn_rot) * area
            prio = abs(swept) > 1.0e-15 * r_cell * area ? UInt8(4) : UInt8(3)
            return (swept, prio)
        end

        phi_m, gxm, gym, gzm = eval_sdf(sdf_mid, cx, cy, cz)
        align = -(nx * gxm + ny * gym + nz * gzm)
        on_sdf = isfinite(phi_m) && (abs(phi_m) <= 0.75 * r_cell) && (align > 0.5)
        if on_sdf
            phi_s, _, _, _ = eval_sdf(sdf_start, cx, cy, cz)
            phi_e, _, _, _ = eval_sdf(sdf_end, cx, cy, cz)
            dphi = phi_e - phi_s
            if abs(dphi) > 1.0e-15 * r_cell
                return (dphi * area, UInt8(4))
            elseif point_on_curved_sdf(sdf_mid, cx, cy, cz, nx, ny, nz, r_cell)
                return (dphi * area, UInt8(3))
            else
                return (dphi * area, UInt8(1))
            end
        end
        return (0.0, UInt8(1))
    end
end

@kernel function compute_baseline_swept_volumes_kernel!(
    face_swept_vol,
    face_dist,
    lap_weight,
    bnd_priority,
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_owner_plane),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_cx),
    @Const(face_cy),
    @Const(face_cz),
    @Const(plane_d),
    @Const(cell_scale),
    @Const(max_radius_sq),
    @Const(gen_x_mid),
    @Const(gen_y_mid),
    @Const(gen_z_mid),
    @Const(disp_x),
    @Const(disp_y),
    @Const(disp_z),
    @Const(gen_x_start),
    @Const(gen_y_start),
    @Const(gen_z_start),
    @Const(gen_x_end),
    @Const(gen_y_end),
    @Const(gen_z_end),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(face_wall_source),
    dt::Float64,
    sdf_start::AbstractFluidSDF,
    sdf_mid::AbstractFluidSDF,
    sdf_end::AbstractFluidSDF,
    has_ambient_frontier::Bool,
    amb_vx::Float64,
    amb_vy::Float64,
    amb_vz::Float64,
    period_x::Float64,
    period_y::Float64,
    period_z::Float64,
    is_periodic_x::Bool,
    is_periodic_y::Bool,
    is_periodic_z::Bool,
    resolve_wall_ghost_motion::Bool,
)
    f = Int32(@index(Global))
    @inbounds begin
        owner = face_owner[f]
        nbr = face_neighbor[f]
        p = face_owner_plane[f]
        tag = face_tag[f]
        area = face_area[f]
        nx = face_nx[f]
        ny = face_ny[f]
        nz = face_nz[f]
        cx = face_cx[f]
        cy = face_cy[f]
        cz = face_cz[f]
        d_loc = plane_d[owner, p]
        cscale = max(cell_scale[owner], 1.0e-15)

        if tag == FACE_INTERIOR || tag == FACE_PERIODIC
            d_f = max(-2.0 * d_loc, 1.0e-12 * cscale)
            face_dist[f] = d_f

            inv_dt = 1.0 / dt
            wxi = disp_x[owner] * inv_dt
            wyi = disp_y[owner] * inv_dt
            wzi = disp_z[owner] * inv_dt

            wxj = disp_x[nbr] * inv_dt
            wyj = disp_y[nbr] * inv_dt
            wzj = disp_z[nbr] * inv_dt

            mx = gen_x_mid[owner] + 0.5 * d_f * nx
            my = gen_y_mid[owner] + 0.5 * d_f * ny
            mz = gen_z_mid[owner] + 0.5 * d_f * nz

            wn_trans = 0.5 * ((wxi + wxj) * nx + (wyi + wyj) * ny + (wzi + wzj) * nz)
            wn_rot = ((wxi - wxj) * (cx - mx) + (wyi - wyj) * (cy - my) + (wzi - wzj) * (cz - mz)) / d_f
            face_swept_vol[f] = dt * (wn_trans + wn_rot) * area
            lap_weight[f] = (owner != nbr && area > 0.0) ? (area / d_f) : 0.0
            bnd_priority[f] = UInt8(0)
        elseif tag == FACE_SOLID_WALL
            dist_wall = max(-d_loc, 1.0e-12 * cscale)
            face_dist[f] = dist_wall
            lap_weight[f] = 0.0

            r_cell = sqrt(max(max_radius_sq[owner], 1.0e-30))
            swept_wall, prio_wall = solid_wall_face_swept_volume(
                owner, face_wall_source[f], resolve_wall_ghost_motion, area, nx, ny, nz, cx, cy, cz, dist_wall, r_cell, dt,
                gen_x_mid, gen_y_mid, gen_z_mid,
                gen_x_start, gen_y_start, gen_z_start,
                gen_x_end, gen_y_end, gen_z_end,
                disp_x, disp_y, disp_z,
                cell_face_offsets, cell_face_ids, face_owner, face_neighbor, face_tag,
                sdf_start, sdf_mid, sdf_end,
                period_x, period_y, period_z, is_periodic_x, is_periodic_y, is_periodic_z,
            )
            face_swept_vol[f] = swept_wall
            bnd_priority[f] = prio_wall
        else
            face_dist[f] = max(-d_loc, 1.0e-12 * cscale)
            if has_ambient_frontier
                d_bis = max(-2.0 * d_loc, 1.0e-12 * cscale)
                inv_dt = 1.0 / dt
                wxi = disp_x[owner] * inv_dt
                wyi = disp_y[owner] * inv_dt
                wzi = disp_z[owner] * inv_dt
                mx = gen_x_mid[owner] + 0.5 * d_bis * nx
                my = gen_y_mid[owner] + 0.5 * d_bis * ny
                mz = gen_z_mid[owner] + 0.5 * d_bis * nz
                wn_trans = 0.5 * ((wxi + amb_vx) * nx + (wyi + amb_vy) * ny + (wzi + amb_vz) * nz)
                wn_rot = ((wxi - amb_vx) * (cx - mx) + (wyi - amb_vy) * (cy - my) + (wzi - amb_vz) * (cz - mz)) / d_bis
                face_swept_vol[f] = dt * (wn_trans + wn_rot) * area
                lap_weight[f] = area > 0.0 ? (area / d_bis) : 0.0
                bnd_priority[f] = UInt8(5)
            else
                lap_weight[f] = 0.0
                face_swept_vol[f] = 0.0
                bnd_priority[f] = UInt8(2)
            end
        end
    end
end

@kernel function compute_baseline_swept_volumes_compact_kernel!(
    face_swept_vol,
    face_dist,
    lap_weight,
    bnd_priority,
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_cx),
    @Const(face_cy),
    @Const(face_cz),
    @Const(face_plane_d),
    @Const(cell_scale),
    @Const(max_radius_sq),
    @Const(gen_x_mid),
    @Const(gen_y_mid),
    @Const(gen_z_mid),
    @Const(disp_x),
    @Const(disp_y),
    @Const(disp_z),
    @Const(gen_x_start),
    @Const(gen_y_start),
    @Const(gen_z_start),
    @Const(gen_x_end),
    @Const(gen_y_end),
    @Const(gen_z_end),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(face_wall_source),
    dt::Float64,
    sdf_start::AbstractFluidSDF,
    sdf_mid::AbstractFluidSDF,
    sdf_end::AbstractFluidSDF,
    has_ambient_frontier::Bool,
    amb_vx::Float64,
    amb_vy::Float64,
    amb_vz::Float64,
    period_x::Float64,
    period_y::Float64,
    period_z::Float64,
    is_periodic_x::Bool,
    is_periodic_y::Bool,
    is_periodic_z::Bool,
    resolve_wall_ghost_motion::Bool,
)
    f = Int32(@index(Global))
    @inbounds begin
        owner = face_owner[f]
        nbr = face_neighbor[f]
        tag = face_tag[f]
        area = face_area[f]
        nx = face_nx[f]
        ny = face_ny[f]
        nz = face_nz[f]
        cx = face_cx[f]
        cy = face_cy[f]
        cz = face_cz[f]
        d_loc = face_plane_d[f]
        cscale = max(cell_scale[owner], 1.0e-15)

        if tag == FACE_INTERIOR || tag == FACE_PERIODIC
            d_f = max(-2.0 * d_loc, 1.0e-12 * cscale)
            face_dist[f] = d_f

            inv_dt = 1.0 / dt
            wxi = disp_x[owner] * inv_dt
            wyi = disp_y[owner] * inv_dt
            wzi = disp_z[owner] * inv_dt

            wxj = disp_x[nbr] * inv_dt
            wyj = disp_y[nbr] * inv_dt
            wzj = disp_z[nbr] * inv_dt

            mx = gen_x_mid[owner] + 0.5 * d_f * nx
            my = gen_y_mid[owner] + 0.5 * d_f * ny
            mz = gen_z_mid[owner] + 0.5 * d_f * nz

            wn_trans = 0.5 * ((wxi + wxj) * nx + (wyi + wyj) * ny + (wzi + wzj) * nz)
            wn_rot = ((wxi - wxj) * (cx - mx) + (wyi - wyj) * (cy - my) + (wzi - wzj) * (cz - mz)) / d_f
            face_swept_vol[f] = dt * (wn_trans + wn_rot) * area
            lap_weight[f] = (owner != nbr && area > 0.0) ? (area / d_f) : 0.0
            bnd_priority[f] = UInt8(0)
        elseif tag == FACE_SOLID_WALL
            dist_wall = max(-d_loc, 1.0e-12 * cscale)
            face_dist[f] = dist_wall
            lap_weight[f] = 0.0

            r_cell = sqrt(max(max_radius_sq[owner], 1.0e-30))
            swept_wall, prio_wall = solid_wall_face_swept_volume(
                owner, face_wall_source[f], resolve_wall_ghost_motion, area, nx, ny, nz, cx, cy, cz, dist_wall, r_cell, dt,
                gen_x_mid, gen_y_mid, gen_z_mid,
                gen_x_start, gen_y_start, gen_z_start,
                gen_x_end, gen_y_end, gen_z_end,
                disp_x, disp_y, disp_z,
                cell_face_offsets, cell_face_ids, face_owner, face_neighbor, face_tag,
                sdf_start, sdf_mid, sdf_end,
                period_x, period_y, period_z, is_periodic_x, is_periodic_y, is_periodic_z,
            )
            face_swept_vol[f] = swept_wall
            bnd_priority[f] = prio_wall
        else
            face_dist[f] = max(-d_loc, 1.0e-12 * cscale)
            if has_ambient_frontier
                d_bis = max(-2.0 * d_loc, 1.0e-12 * cscale)
                inv_dt = 1.0 / dt
                wxi = disp_x[owner] * inv_dt
                wyi = disp_y[owner] * inv_dt
                wzi = disp_z[owner] * inv_dt
                mx = gen_x_mid[owner] + 0.5 * d_bis * nx
                my = gen_y_mid[owner] + 0.5 * d_bis * ny
                mz = gen_z_mid[owner] + 0.5 * d_bis * nz
                wn_trans = 0.5 * ((wxi + amb_vx) * nx + (wyi + amb_vy) * ny + (wzi + amb_vz) * nz)
                wn_rot = ((wxi - amb_vx) * (cx - mx) + (wyi - amb_vy) * (cy - my) + (wzi - amb_vz) * (cz - mz)) / d_bis
                face_swept_vol[f] = dt * (wn_trans + wn_rot) * area
                lap_weight[f] = area > 0.0 ? (area / d_bis) : 0.0
                bnd_priority[f] = UInt8(5)
            else
                lap_weight[f] = 0.0
                face_swept_vol[f] = 0.0
                bnd_priority[f] = UInt8(2)
            end
        end
    end
end

@kernel function compute_cell_gcl_rhs_kernel!(
    rhs,
    @Const(vol_start),
    @Const(vol_end),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_swept_vol),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        div_v = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            div_v += Float64(cell_face_sign[idx]) * face_swept_vol[f]
        end
        rhs[c] = (vol_end[c] - vol_start[c]) - div_v
    end
end

@kernel function mask_priority_area_kernel!(
    masked_area,
    @Const(face_area),
    @Const(bnd_priority),
    target_prio::UInt8,
)
    f = Int32(@index(Global))
    @inbounds masked_area[f] = (bnd_priority[f] == target_prio) ? face_area[f] : 0.0
end

@kernel function adjust_boundary_swept_vol_kernel!(
    face_swept_vol,
    @Const(face_area),
    @Const(bnd_priority),
    target_prio::UInt8,
    shift_per_area::Float64,
)
    f = Int32(@index(Global))
    @inbounds begin
        if bnd_priority[f] == target_prio
            face_swept_vol[f] += shift_per_area * face_area[f]
        end
    end
end

@kernel function build_laplacian_diag_kernel!(
    diag,
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(lap_weight),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        d = 0.0
        for idx in s:e
            d += lap_weight[cell_face_ids[idx]]
        end
        diag[c] = d
    end
end

@kernel function apply_graph_laplacian_kernel!(
    y,
    @Const(x),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(lap_weight),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        xc = x[c]
        acc = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            w = lap_weight[f]
            if w > 0.0
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                acc += nbr > Int32(0) ? w * (xc - x[nbr]) : w * xc
            end
        end
        y[c] = acc
    end
end

@kernel function apply_potential_correction_kernel!(
    face_swept_vol,
    face_wn,
    @Const(psi),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_area),
    @Const(lap_weight),
    dt::Float64,
)
    f = Int32(@index(Global))
    @inbounds begin
        w = lap_weight[f]
        sv = face_swept_vol[f]
        if w > 0.0
            nbr = face_neighbor[f]
            sv += nbr > Int32(0) ? w * (psi[face_owner[f]] - psi[nbr]) : w * psi[face_owner[f]]
            face_swept_vol[f] = sv
        end
        a = face_area[f]
        face_wn[f] = a > 0.0 ? (sv / (dt * a)) : 0.0
    end
end

"""
    reconcile_moving_voronoi_step(ws_mid, metrics_mid, graph_mid, vol_start, vol_end, gen_x_start, gen_y_start, gen_z_start, gen_x_mid, gen_y_mid, gen_z_mid, gen_x_end, gen_y_end, gen_z_end, disp_x, disp_y, disp_z, dt; graph_start=nothing, graph_end=nothing, sdf_start=EmptySDF(), sdf_mid=sdf_start, sdf_end=sdf_start, pcg_rtol=1.0e-14, pcg_max_iters=0) -> MovingVoronoiStep

Compute exact skew-symmetric 3D swept volumes `face_swept_vol` and face normal
velocities `face_wn` on the midpoint canonical `FaceGraph` `graph_mid` such
that the discrete Geometric Conservation Law
`vol_end[i] - vol_start[i] == sum_{f in dV_i} s_{i,f} * face_swept_vol[f]`
holds to machine precision (`< 1e-13`) on every cell simultaneously, including
across arbitrary 3D topological face flips and moving curved SDF boundaries.
"""
function reconcile_moving_voronoi_step(
    ws_mid::PolyhedronWorkspace,
    metrics_mid::PolyhedronMetrics,
    graph_mid::FaceGraph,
    vol_start::AbstractVector{Float64},
    vol_end::AbstractVector{Float64},
    gen_x_start::AbstractVector{Float64},
    gen_y_start::AbstractVector{Float64},
    gen_z_start::AbstractVector{Float64},
    gen_x_mid::AbstractVector{Float64},
    gen_y_mid::AbstractVector{Float64},
    gen_z_mid::AbstractVector{Float64},
    gen_x_end::AbstractVector{Float64},
    gen_y_end::AbstractVector{Float64},
    gen_z_end::AbstractVector{Float64},
    disp_x::AbstractVector{Float64},
    disp_y::AbstractVector{Float64},
    disp_z::AbstractVector{Float64},
    dt::Float64;
    graph_start::Union{Nothing, FaceGraph} = nothing,
    graph_end::Union{Nothing, FaceGraph} = nothing,
    sdf_start::AbstractFluidSDF = EmptySDF(),
    sdf_mid::AbstractFluidSDF = sdf_start,
    sdf_end::AbstractFluidSDF = sdf_start,
    has_ambient_frontier::Bool = false,
    ambient_velocity::NTuple{3, Float64} = (0.0, 0.0, 0.0),
    pcg_rtol::Float64 = 1.0e-15,
    pcg_max_iters::Integer = 0,
    preconditioner::Symbol = :auto,
    amg_config::AMGConfig = AMGConfig(),
    domain::Union{Nothing, AbstractDomain} = nothing,
)
    dt > 0.0 || error("dt must be strictly positive.")
    wall_ghost_periods = wall_ghost_periodicity(domain)
    backend = KernelAbstractions.get_backend(graph_mid.face_area)
    n_cells = Int(graph_mid.n_cells)
    n_faces = Int(graph_mid.n_faces)

    face_swept_vol = zeros_device(backend, Float64, n_faces)
    face_wn = zeros_device(backend, Float64, n_faces)
    face_dist = zeros_device(backend, Float64, n_faces)
    lap_weight = zeros_device(backend, Float64, n_faces)
    bnd_priority = allocate_device(backend, UInt8, n_faces)

    if n_faces > 0
        compute_baseline_swept_volumes_kernel!(backend, 256)(
            face_swept_vol,
            face_dist,
            lap_weight,
            bnd_priority,
            graph_mid.face_owner,
            graph_mid.face_neighbor,
            graph_mid.face_owner_plane,
            graph_mid.face_tag,
            graph_mid.face_area,
            graph_mid.face_nx,
            graph_mid.face_ny,
            graph_mid.face_nz,
            graph_mid.face_cx,
            graph_mid.face_cy,
            graph_mid.face_cz,
            ws_mid.plane_d,
            ws_mid.cell_scale,
            metrics_mid.max_radius_sq,
            gen_x_mid,
            gen_y_mid,
            gen_z_mid,
            disp_x,
            disp_y,
            disp_z,
            gen_x_start,
            gen_y_start,
            gen_z_start,
            gen_x_end,
            gen_y_end,
            gen_z_end,
            graph_mid.cell_face_offsets,
            graph_mid.cell_face_ids,
            zeros_device(backend, Int32, n_faces),
            dt,
            sdf_start,
            sdf_mid,
            sdf_end,
            has_ambient_frontier,
            ambient_velocity[1],
            ambient_velocity[2],
            ambient_velocity[3],
            wall_ghost_periods...,
            true;
            ndrange = n_faces,
        )
    end

    rhs = zeros_device(backend, Float64, n_cells)
    if n_cells > 0
        compute_cell_gcl_rhs_kernel!(backend, 256)(
            rhs,
            vol_start,
            vol_end,
            graph_mid.cell_face_offsets,
            graph_mid.cell_face_ids,
            graph_mid.cell_face_sign,
            face_swept_vol;
            ndrange = n_cells,
        )
    end

    use_spd_open = has_ambient_frontier && (graph_mid.n_open_faces > Int32(0))

    boundary_vol_correction = 0.0
    if !use_spd_open && n_cells > 0 && n_faces > 0
        global_err = Float64(sum(rhs))
        max_prio = maximum(bnd_priority)
        if max_prio > UInt8(0) && abs(global_err) > 0.0
            masked_area = allocate_device(backend, Float64, n_faces)
            mask_priority_area_kernel!(backend, 256)(
                masked_area,
                graph_mid.face_area,
                bnd_priority,
                max_prio;
                ndrange = n_faces,
            )
            adj_area = Float64(sum(masked_area))
            if adj_area > 0.0
                shift_per_area = global_err / adj_area
                adjust_boundary_swept_vol_kernel!(backend, 256)(
                    face_swept_vol,
                    graph_mid.face_area,
                    bnd_priority,
                    max_prio,
                    shift_per_area;
                    ndrange = n_faces,
                )
                boundary_vol_correction = global_err
                compute_cell_gcl_rhs_kernel!(backend, 256)(
                    rhs,
                    vol_start,
                    vol_end,
                    graph_mid.cell_face_offsets,
                    graph_mid.cell_face_ids,
                    graph_mid.cell_face_sign,
                    face_swept_vol;
                    ndrange = n_cells,
                )
            end
        end
    end

    diag = zeros_device(backend, Float64, n_cells)
    psi = zeros_device(backend, Float64, n_cells)
    pcg_res = PCGResult(true, Int32(0), 0.0, 0.0, 0.0)

    if n_cells > 0
        build_laplacian_diag_kernel!(backend, 256)(
            diag,
            graph_mid.cell_face_offsets,
            graph_mid.cell_face_ids,
            lap_weight;
            ndrange = n_cells,
        )

        vol_scale = max(Float64(maximum(vol_start)), Float64(maximum(vol_end)), 1.0e-30)
        max_it = pcg_max_iters > 0 ? Int(pcg_max_iters) : max(500, 4 * n_cells)
        pcg_ws = PCGWorkspace(backend, n_cells)

        apply_lap! = (y, x) -> begin
            apply_graph_laplacian_kernel!(backend, 256)(
                y,
                x,
                graph_mid.cell_face_offsets,
                graph_mid.cell_face_ids,
                graph_mid.cell_face_sign,
                graph_mid.face_owner,
                graph_mid.face_neighbor,
                lap_weight;
                ndrange = n_cells,
            )
        end

        prec_choice = resolve_preconditioner_choice(preconditioner, n_cells; is_imex = false)
        amg_prec = if prec_choice == :amg
            build_amg_hierarchy(
                graph_mid,
                lap_weight,
                diag;
                n_owned = n_cells,
                n_total = n_cells,
                config = amg_config,
                zero_mean = !use_spd_open,
            )
        else
            nothing
        end

        apply_lap_eff! = amg_prec !== nothing ? ((y, x) -> apply_amg_matrix!(y, x, amg_prec.levels[1].mat)) : apply_lap!

        pcg_res = solve_pcg!(
            psi,
            apply_lap_eff!,
            rhs,
            diag,
            pcg_ws;
            rtol = pcg_rtol,
            atol = 1.0e-15 * vol_scale,
            max_iters = max_it,
            zero_mean = !use_spd_open,
            preconditioner = amg_prec,
            flexible = (amg_prec !== nothing && amg_config.cycle == :kcycle),
        )
        if amg_prec !== nothing
            free_amg_hierarchy!(amg_prec)
        end
        free_pcg_workspace!(pcg_ws)
    end

    if n_faces > 0
        apply_potential_correction_kernel!(backend, 256)(
            face_swept_vol,
            face_wn,
            psi,
            graph_mid.face_owner,
            graph_mid.face_neighbor,
            graph_mid.face_area,
            lap_weight,
            dt;
            ndrange = n_faces,
        )
    end

    topo_stats = if graph_start !== nothing && graph_end !== nothing
        classify_face_topology(graph_start, graph_mid, graph_end)
    else
        FaceTopologyStats(
            Int32(0),
            graph_mid.n_faces,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
        )
    end

    return MovingVoronoiStep{typeof(graph_mid), typeof(face_swept_vol)}(
        dt,
        gen_x_start,
        gen_y_start,
        gen_z_start,
        gen_x_mid,
        gen_y_mid,
        gen_z_mid,
        gen_x_end,
        gen_y_end,
        gen_z_end,
        disp_x,
        disp_y,
        disp_z,
        vol_start,
        copy(metrics_mid.volume),
        vol_end,
        copy(metrics_mid.centroid_x),
        copy(metrics_mid.centroid_y),
        copy(metrics_mid.centroid_z),
        graph_mid,
        face_swept_vol,
        face_wn,
        face_dist,
        boundary_vol_correction,
        pcg_res,
        topo_stats,
    )
end

@kernel function gcl_rhs_vol_stats_kernel!(
    red_out,
    @Const(rhs),
    @Const(vol_start),
    @Const(vol_end),
    n::Int32,
    n_groups::Int32,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    s_sum = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_max = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)

    l_sum = 0.0
    l_max = 1.0e-30
    stride = n_groups * Int32(PCG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(PCG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        l_sum += rhs[idx]
        vs = vol_start[idx]
        ve = vol_end[idx]
        mv = vs > ve ? vs : ve
        if mv > l_max
            l_max = mv
        end
        idx += stride
    end

    @inbounds begin
        s_sum[tid] = l_sum
        s_max[tid] = l_max
    end
    @synchronize()

    off = Int32(PCG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s_sum[tid] += s_sum[tid + off]
                other_max = s_max[tid + off]
                if other_max > s_max[tid]
                    s_max[tid] = other_max
                end
            end
        end
        @synchronize()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(2)
        @inbounds begin
            red_out[base + Int32(1)] = s_sum[1]
            red_out[base + Int32(2)] = s_max[1]
        end
    end
end

function compute_gcl_rhs_vol_stats(
    backend,
    ws::PCGWorkspace,
    rhs::AbstractVector{Float64},
    vol_start::AbstractVector{Float64},
    vol_end::AbstractVector{Float64},
    n::Int,
)
    if n <= 0
        return (0.0, 1.0e-30)
    end
    if backend isa CPU
        s_sum = 0.0
        s_max = 1.0e-30
        @inbounds for i in 1:n
            s_sum += rhs[i]
            vs = vol_start[i]
            ve = vol_end[i]
            mv = vs > ve ? vs : ve
            if mv > s_max
                s_max = mv
            end
        end
        return (s_sum, s_max)
    end
    n_groups = min(cld(n, PCG_REDUCE_BLOCK_SIZE), PCG_REDUCE_MAX_BLOCKS)
    gcl_rhs_vol_stats_kernel!(backend, PCG_REDUCE_BLOCK_SIZE)(
        ws.red_dev,
        rhs,
        vol_start,
        vol_end,
        Int32(n),
        Int32(n_groups);
        ndrange = n_groups * PCG_REDUCE_BLOCK_SIZE,
    )
    n_vals = 2 * n_groups
    copyto!(ws.red_host, 1, ws.red_dev, 1, n_vals)
    s_sum = 0.0
    s_max = 1.0e-30
    @inbounds for g in 0:(n_groups - 1)
        base = 2 * g
        s_sum += ws.red_host[base + 1]
        mv = ws.red_host[base + 2]
        if mv > s_max
            s_max = mv
        end
    end
    return (s_sum, s_max)
end

"""
    reconcile_moving_voronoi_step(mesh_mid::CompactVoronoiMesh, vol_start, vol_end, gen_x_start, gen_y_start, gen_z_start, gen_x_mid, gen_y_mid, gen_z_mid, gen_x_end, gen_y_end, gen_z_end, disp_x, disp_y, disp_z, dt; ...) -> MovingVoronoiStep

Compact-memory overload of `reconcile_moving_voronoi_step` operating directly
on a streamed `CompactVoronoiMesh` without keeping `PolyhedronWorkspace` or
`PolyhedronMetrics` resident in device memory.
"""
function reconcile_moving_voronoi_step(
    mesh_mid::CompactVoronoiMesh,
    vol_start::AbstractVector{Float64},
    vol_end::AbstractVector{Float64},
    gen_x_start::AbstractVector{Float64},
    gen_y_start::AbstractVector{Float64},
    gen_z_start::AbstractVector{Float64},
    gen_x_mid::AbstractVector{Float64},
    gen_y_mid::AbstractVector{Float64},
    gen_z_mid::AbstractVector{Float64},
    gen_x_end::AbstractVector{Float64},
    gen_y_end::AbstractVector{Float64},
    gen_z_end::AbstractVector{Float64},
    disp_x::AbstractVector{Float64},
    disp_y::AbstractVector{Float64},
    disp_z::AbstractVector{Float64},
    dt::Float64;
    graph_start::Union{Nothing, FaceGraph} = nothing,
    graph_end::Union{Nothing, FaceGraph} = nothing,
    sdf_start::AbstractFluidSDF = EmptySDF(),
    sdf_mid::AbstractFluidSDF = sdf_start,
    sdf_end::AbstractFluidSDF = sdf_start,
    has_ambient_frontier::Bool = false,
    ambient_velocity::NTuple{3, Float64} = (0.0, 0.0, 0.0),
    pcg_rtol::Float64 = 1.0e-15,
    pcg_max_iters::Integer = 0,
    preconditioner::Symbol = :auto,
    amg_config::AMGConfig = AMGConfig(),
    domain::Union{Nothing, AbstractDomain} = nothing,
)
    dt > 0.0 || error("dt must be strictly positive.")
    wall_ghost_periods = wall_ghost_periodicity(domain)
    graph_mid = mesh_mid.graph
    backend = KernelAbstractions.get_backend(graph_mid.face_area)
    n_cells = Int(graph_mid.n_cells)
    n_faces = Int(graph_mid.n_faces)

    face_swept_vol = allocate_device(backend, Float64, n_faces)
    face_wn = allocate_device(backend, Float64, n_faces)
    face_dist = allocate_device(backend, Float64, n_faces)
    lap_weight = allocate_device(backend, Float64, n_faces)
    bnd_priority = allocate_device(backend, UInt8, n_faces)

    if n_faces > 0
        compute_baseline_swept_volumes_compact_kernel!(backend, 256)(
            face_swept_vol,
            face_dist,
            lap_weight,
            bnd_priority,
            graph_mid.face_owner,
            graph_mid.face_neighbor,
            graph_mid.face_tag,
            graph_mid.face_area,
            graph_mid.face_nx,
            graph_mid.face_ny,
            graph_mid.face_nz,
            graph_mid.face_cx,
            graph_mid.face_cy,
            graph_mid.face_cz,
            mesh_mid.face_plane_d,
            mesh_mid.cell_scale,
            mesh_mid.max_radius_sq,
            gen_x_mid,
            gen_y_mid,
            gen_z_mid,
            disp_x,
            disp_y,
            disp_z,
            gen_x_start,
            gen_y_start,
            gen_z_start,
            gen_x_end,
            gen_y_end,
            gen_z_end,
            graph_mid.cell_face_offsets,
            graph_mid.cell_face_ids,
            mesh_mid.face_wall_source,
            dt,
            sdf_start,
            sdf_mid,
            sdf_end,
            has_ambient_frontier,
            ambient_velocity[1],
            ambient_velocity[2],
            ambient_velocity[3],
            wall_ghost_periods...,
            true;
            ndrange = n_faces,
        )
    end

    rhs = allocate_device(backend, Float64, n_cells)
    if n_cells > 0
        compute_cell_gcl_rhs_kernel!(backend, 256)(
            rhs,
            vol_start,
            vol_end,
            graph_mid.cell_face_offsets,
            graph_mid.cell_face_ids,
            graph_mid.cell_face_sign,
            face_swept_vol;
            ndrange = n_cells,
        )
    end

    use_spd_open = has_ambient_frontier && (graph_mid.n_open_faces > Int32(0))
    pcg_ws = n_cells > 0 ? PCGWorkspace(backend, n_cells) : nothing
    global_err, vol_scale = n_cells > 0 ? compute_gcl_rhs_vol_stats(backend, pcg_ws, rhs, vol_start, vol_end, n_cells) : (0.0, 1.0e-30)

    boundary_vol_correction = 0.0
    if !use_spd_open && n_cells > 0 && n_faces > 0 && abs(global_err) > 0.0
        max_prio = maximum(bnd_priority)
        if max_prio > UInt8(0)
            masked_area = allocate_device(backend, Float64, n_faces)
            mask_priority_area_kernel!(backend, 256)(
                masked_area,
                graph_mid.face_area,
                bnd_priority,
                max_prio;
                ndrange = n_faces,
            )
            adj_area = Float64(sum(masked_area))
            free_device_array!(masked_area)
            if adj_area > 0.0
                shift_per_area = global_err / adj_area
                adjust_boundary_swept_vol_kernel!(backend, 256)(
                    face_swept_vol,
                    graph_mid.face_area,
                    bnd_priority,
                    max_prio,
                    shift_per_area;
                    ndrange = n_faces,
                )
                boundary_vol_correction = global_err
                compute_cell_gcl_rhs_kernel!(backend, 256)(
                    rhs,
                    vol_start,
                    vol_end,
                    graph_mid.cell_face_offsets,
                    graph_mid.cell_face_ids,
                    graph_mid.cell_face_sign,
                    face_swept_vol;
                    ndrange = n_cells,
                )
            end
        end
    end
    free_device_array!(bnd_priority)

    diag = allocate_device(backend, Float64, n_cells)
    psi = allocate_device(backend, Float64, n_cells)
    pcg_res = PCGResult(true, Int32(0), 0.0, 0.0, 0.0)

    if n_cells > 0
        build_laplacian_diag_kernel!(backend, 256)(
            diag,
            graph_mid.cell_face_offsets,
            graph_mid.cell_face_ids,
            lap_weight;
            ndrange = n_cells,
        )

        max_it = pcg_max_iters > 0 ? Int(pcg_max_iters) : max(500, 4 * n_cells)

        apply_lap! = (y, x) -> begin
            apply_graph_laplacian_kernel!(backend, 256)(
                y,
                x,
                graph_mid.cell_face_offsets,
                graph_mid.cell_face_ids,
                graph_mid.cell_face_sign,
                graph_mid.face_owner,
                graph_mid.face_neighbor,
                lap_weight;
                ndrange = n_cells,
            )
        end

        prec_choice = resolve_preconditioner_choice(preconditioner, n_cells; is_imex = false)
        amg_prec = if prec_choice == :amg
            build_amg_hierarchy(
                graph_mid,
                lap_weight,
                diag;
                n_owned = n_cells,
                n_total = n_cells,
                config = amg_config,
                zero_mean = !use_spd_open,
            )
        else
            nothing
        end

        apply_lap_eff! = amg_prec !== nothing ? ((y, x) -> apply_amg_matrix!(y, x, amg_prec.levels[1].mat)) : apply_lap!

        pcg_res = solve_pcg!(
            psi,
            apply_lap_eff!,
            rhs,
            diag,
            pcg_ws;
            rtol = pcg_rtol,
            atol = 1.0e-15 * vol_scale,
            max_iters = max_it,
            zero_mean = !use_spd_open,
            preconditioner = amg_prec,
            flexible = (amg_prec !== nothing && amg_config.cycle == :kcycle),
        )
        if amg_prec !== nothing
            free_amg_hierarchy!(amg_prec)
        end
        free_pcg_workspace!(pcg_ws)
    end
    free_device_array!(rhs)
    free_device_array!(diag)

    if n_faces > 0
        apply_potential_correction_kernel!(backend, 256)(
            face_swept_vol,
            face_wn,
            psi,
            graph_mid.face_owner,
            graph_mid.face_neighbor,
            graph_mid.face_area,
            lap_weight,
            dt;
            ndrange = n_faces,
        )
    end
    free_device_array!(psi)
    free_device_array!(lap_weight)

    topo_stats = if graph_start !== nothing && graph_end !== nothing
        classify_face_topology(graph_start, graph_mid, graph_end)
    else
        FaceTopologyStats(
            Int32(0),
            graph_mid.n_faces,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
        )
    end

    return MovingVoronoiStep{typeof(graph_mid), typeof(face_swept_vol)}(
        dt,
        gen_x_start,
        gen_y_start,
        gen_z_start,
        gen_x_mid,
        gen_y_mid,
        gen_z_mid,
        gen_x_end,
        gen_y_end,
        gen_z_end,
        disp_x,
        disp_y,
        disp_z,
        vol_start,
        copy(mesh_mid.volume),
        vol_end,
        copy(mesh_mid.centroid_x),
        copy(mesh_mid.centroid_y),
        copy(mesh_mid.centroid_z),
        graph_mid,
        face_swept_vol,
        face_wn,
        face_dist,
        boundary_vol_correction,
        pcg_res,
        topo_stats,
    )
end

"""
    build_moving_voronoi_step(gen_x_start, gen_y_start, gen_z_start, vel_x, vel_y, vel_z, dt, domain; sdf_start=EmptySDF(), sdf_end=sdf_start, sdf_mid=interpolate_sdf(sdf_start, sdf_end, 0.5), wall_margin=0.0, mirror_band=0.0, target_per_cell=4.0, pcg_rtol=1.0e-15, pcg_max_iters=0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES, chunk_size=DEFAULT_VORONOI_CHUNK_SIZE, vol_start_cached=nothing, graph_start_cached=nothing, compute_topology_stats=true) -> MovingVoronoiStep

Execute a complete on-device moving 3D Voronoi time step `t^n -> t^{n+1}`:
advance generators with periodic/SDF safety, stream chunked start (unless
reused via `vol_start_cached`), midpoint, and end tessellations through a
compact scratchpad, optionally classify persistent vs flipped faces, and
reconcile exact skew-symmetric swept volumes satisfying the 3D discrete GCL to
`< 1e-13`.
"""
function build_moving_voronoi_step(
    gen_x_start::AbstractVector{Float64},
    gen_y_start::AbstractVector{Float64},
    gen_z_start::AbstractVector{Float64},
    vel_x::AbstractVector{Float64},
    vel_y::AbstractVector{Float64},
    vel_z::AbstractVector{Float64},
    dt::Float64,
    domain::AbstractDomain;
    sdf_start::AbstractFluidSDF = EmptySDF(),
    sdf_end::AbstractFluidSDF = sdf_start,
    sdf_mid::AbstractFluidSDF = interpolate_sdf(sdf_start, sdf_end, 0.5),
    wall_margin::Float64 = 0.0,
    mirror_band::Float64 = 0.0,
    target_per_cell::Float64 = 4.0,
    ambient_x::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_y::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_z::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_velocity::NTuple{3, Float64} = (0.0, 0.0, 0.0),
    init_radius::Float64 = 0.0,
    pcg_rtol::Float64 = 1.0e-15,
    pcg_max_iters::Integer = 0,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
    chunk_size::Integer = DEFAULT_VORONOI_CHUNK_SIZE,
    vol_start_cached::Union{Nothing, AbstractVector{Float64}} = nothing,
    graph_start_cached::Union{Nothing, FaceGraph} = nothing,
    compute_topology_stats::Bool = true,
    spatial_index::Symbol = :auto,
    clipper_backend::Symbol = :auto,
    preconditioner::Symbol = :auto,
    amg_config::AMGConfig = AMGConfig(),
)
    backend = KernelAbstractions.get_backend(gen_x_start)
    n_cells = length(gen_x_start)

    gen_x_mid = allocate_device(backend, Float64, n_cells)
    gen_y_mid = allocate_device(backend, Float64, n_cells)
    gen_z_mid = allocate_device(backend, Float64, n_cells)
    gen_x_end = allocate_device(backend, Float64, n_cells)
    gen_y_end = allocate_device(backend, Float64, n_cells)
    gen_z_end = allocate_device(backend, Float64, n_cells)
    disp_x = allocate_device(backend, Float64, n_cells)
    disp_y = allocate_device(backend, Float64, n_cells)
    disp_z = allocate_device(backend, Float64, n_cells)

    advance_generators!(
        gen_x_end,
        gen_y_end,
        gen_z_end,
        gen_x_mid,
        gen_y_mid,
        gen_z_mid,
        disp_x,
        disp_y,
        disp_z,
        gen_x_start,
        gen_y_start,
        gen_z_start,
        vel_x,
        vel_y,
        vel_z,
        dt,
        domain;
        sdf_start = sdf_start,
        sdf_mid = sdf_mid,
        sdf_end = sdf_end,
        wall_margin = wall_margin,
    )

    has_amb = ambient_x !== nothing && length(ambient_x) > 0
    if has_amb && (ambient_velocity[1] != 0.0 || ambient_velocity[2] != 0.0 || ambient_velocity[3] != 0.0)
        amb_x_mid = ambient_x .+ (0.5 * dt * ambient_velocity[1])
        amb_y_mid = ambient_y .+ (0.5 * dt * ambient_velocity[2])
        amb_z_mid = ambient_z .+ (0.5 * dt * ambient_velocity[3])
        amb_x_end = ambient_x .+ (dt * ambient_velocity[1])
        amb_y_end = ambient_y .+ (dt * ambient_velocity[2])
        amb_z_end = ambient_z .+ (dt * ambient_velocity[3])
    else
        amb_x_mid, amb_y_mid, amb_z_mid = ambient_x, ambient_y, ambient_z
        amb_x_end, amb_y_end, amb_z_end = ambient_x, ambient_y, ambient_z
    end

    reuse_start = (vol_start_cached !== nothing) && (!compute_topology_stats || graph_start_cached !== nothing)
    if reuse_start
        vol_start = copy(vol_start_cached)
        graph_start = compute_topology_stats ? graph_start_cached : nothing
    else
        mesh_start = build_voronoi_compact(
            backend,
            gen_x_start,
            gen_y_start,
            gen_z_start,
            domain;
            sdf = sdf_start,
            mirror_band = mirror_band,
            target_per_cell = target_per_cell,
            ambient_x = ambient_x,
            ambient_y = ambient_y,
            ambient_z = ambient_z,
            init_radius = init_radius,
            max_planes = max_planes,
            max_vertices = max_vertices,
            chunk_size = chunk_size,
            extract_graph = compute_topology_stats,
            spatial_index = spatial_index,
            clipper_backend = clipper_backend,
        )
        vol_start = mesh_start.volume
        graph_start = compute_topology_stats ? mesh_start.graph : nothing
    end

    mesh_end = build_voronoi_compact(
        backend,
        gen_x_end,
        gen_y_end,
        gen_z_end,
        domain;
        sdf = sdf_end,
        mirror_band = mirror_band,
        target_per_cell = target_per_cell,
        ambient_x = amb_x_end,
        ambient_y = amb_y_end,
        ambient_z = amb_z_end,
        init_radius = init_radius,
        max_planes = max_planes,
        max_vertices = max_vertices,
        chunk_size = chunk_size,
        extract_graph = compute_topology_stats,
        spatial_index = spatial_index,
        clipper_backend = clipper_backend,
    )
    vol_end = mesh_end.volume
    graph_end = compute_topology_stats ? mesh_end.graph : nothing

    mesh_mid = build_voronoi_compact(
        backend,
        gen_x_mid,
        gen_y_mid,
        gen_z_mid,
        domain;
        sdf = sdf_mid,
        mirror_band = mirror_band,
        target_per_cell = target_per_cell,
        ambient_x = amb_x_mid,
        ambient_y = amb_y_mid,
        ambient_z = amb_z_mid,
        init_radius = init_radius,
        max_planes = max_planes,
        max_vertices = max_vertices,
        chunk_size = chunk_size,
        extract_graph = true,
        spatial_index = spatial_index,
        clipper_backend = clipper_backend,
    )

    return reconcile_moving_voronoi_step(
        mesh_mid,
        vol_start,
        vol_end,
        copy(gen_x_start),
        copy(gen_y_start),
        copy(gen_z_start),
        gen_x_mid,
        gen_y_mid,
        gen_z_mid,
        gen_x_end,
        gen_y_end,
        gen_z_end,
        disp_x,
        disp_y,
        disp_z,
        dt;
        graph_start = graph_start,
        graph_end = graph_end,
        sdf_start = sdf_start,
        sdf_mid = sdf_mid,
        sdf_end = sdf_end,
        has_ambient_frontier = has_amb,
        ambient_velocity = ambient_velocity,
        pcg_rtol = pcg_rtol,
        pcg_max_iters = pcg_max_iters,
        preconditioner = preconditioner,
        amg_config = amg_config,
        domain = domain,
    )
end

@kernel function compute_gcl_residuals_kernel!(
    abs_res,
    rel_res,
    @Const(vol_start),
    @Const(vol_end),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_area),
    @Const(face_wn),
    dt::Float64,
    vol_floor::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        sum_sv = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            sum_sv += Float64(cell_face_sign[idx]) * (dt * face_wn[f] * face_area[f])
        end
        err = abs((vol_end[c] - vol_start[c]) - sum_sv)
        abs_res[c] = err
        vref = max(vol_start[c], max(vol_end[c], vol_floor))
        rel_res[c] = err / vref
    end
end

"""
    compute_gcl_residuals(step) -> NamedTuple

Evaluate the exact per-cell 3D discrete GCL residual
`|(V_i^{n+1} - V_i^n) - dt * sum_{f in dV_i} s_{i,f} * w_{n,f} * A_f|`
on-device and return `(abs_residuals, rel_residuals, max_abs, max_rel)`.
"""
function compute_gcl_residuals(step::MovingVoronoiStep)
    backend = KernelAbstractions.get_backend(step.vol_start)
    n_cells = Int(step.graph_mid.n_cells)
    abs_res = zeros_device(backend, Float64, n_cells)
    rel_res = zeros_device(backend, Float64, n_cells)
    if n_cells == 0
        return (abs_residuals = abs_res, rel_residuals = rel_res, max_abs = 0.0, max_rel = 0.0)
    end
    vol_mean = (Float64(sum(step.vol_start)) + Float64(sum(step.vol_end))) / (2.0 * Float64(n_cells))
    vol_floor = max(1.0e-12 * vol_mean, 1.0e-30)

    compute_gcl_residuals_kernel!(backend, 256)(
        abs_res,
        rel_res,
        step.vol_start,
        step.vol_end,
        step.graph_mid.cell_face_offsets,
        step.graph_mid.cell_face_ids,
        step.graph_mid.cell_face_sign,
        step.graph_mid.face_area,
        step.face_wn,
        step.dt,
        vol_floor;
        ndrange = n_cells,
    )
    synchronize_backend(backend)
    return (
        abs_residuals = abs_res,
        rel_residuals = rel_res,
        max_abs = Float64(maximum(abs_res)),
        max_rel = Float64(maximum(rel_res)),
    )
end

@kernel function compute_freestream_face_fluxes_kernel!(
    flux_rho,
    flux_rhou,
    flux_rhov,
    flux_rhow,
    flux_rhoE,
    @Const(rho),
    @Const(rhou),
    @Const(rhov),
    @Const(rhow),
    @Const(rhoE),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_wn),
    rho0::Float64,
    u0::Float64,
    v0::Float64,
    w0::Float64,
    p0::Float64,
    gamma::Float64,
)
    f = Int32(@index(Global))
    @inbounds begin
        owner = face_owner[f]
        nbr = face_neighbor[f]
        tag = face_tag[f]
        a = face_area[f]
        nx = face_nx[f]
        ny = face_ny[f]
        nz = face_nz[f]
        wn = face_wn[f]

        rhoL = rho[owner]
        rhouL = rhou[owner]
        rhovL = rhov[owner]
        rhowL = rhow[owner]
        rhoEL = rhoE[owner]
        uL = rhouL / rhoL
        vL = rhovL / rhoL
        wL = rhowL / rhoL
        pL = (gamma - 1.0) * (rhoEL - 0.5 * rhoL * (uL * uL + vL * vL + wL * wL))

        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nbr > Int32(0)
            rhoR = rho[nbr]
            rhouR = rhou[nbr]
            rhovR = rhov[nbr]
            rhowR = rhow[nbr]
            rhoER = rhoE[nbr]
            uR = rhouR / rhoR
            vR = rhovR / rhoR
            wR = rhowR / rhoR
            pR = (gamma - 1.0) * (rhoER - 0.5 * rhoR * (uR * uR + vR * vR + wR * wR))
        else
            rhoR = rho0
            uR = u0
            vR = v0
            wR = w0
            rhouR = rho0 * u0
            rhovR = rho0 * v0
            rhowR = rho0 * w0
            pR = p0
            rhoER = p0 / (gamma - 1.0) + 0.5 * rho0 * (u0 * u0 + v0 * v0 + w0 * w0)
        end

        rho_f = 0.5 * (rhoL + rhoR)
        rhou_f = 0.5 * (rhouL + rhouR)
        rhov_f = 0.5 * (rhovL + rhovR)
        rhow_f = 0.5 * (rhowL + rhowR)
        rhoE_f = 0.5 * (rhoEL + rhoER)
        u_f = 0.5 * (uL + uR)
        v_f = 0.5 * (vL + vR)
        w_f = 0.5 * (wL + wR)
        p_f = 0.5 * (pL + pR)

        un = u_f * nx + v_f * ny + w_f * nz
        un_rel = un - wn

        flux_rho[f] = (un_rel * rho_f) * a
        flux_rhou[f] = (un_rel * rhou_f + p_f * nx) * a
        flux_rhov[f] = (un_rel * rhov_f + p_f * ny) * a
        flux_rhow[f] = (un_rel * rhow_f + p_f * nz) * a
        flux_rhoE[f] = (un_rel * rhoE_f + p_f * un) * a
    end
end

@kernel function apply_fv_update_kernel!(
    rho_next,
    rhou_next,
    rhov_next,
    rhow_next,
    rhoE_next,
    @Const(rho),
    @Const(rhou),
    @Const(rhov),
    @Const(rhow),
    @Const(rhoE),
    @Const(vol_start),
    @Const(vol_end),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(flux_rho),
    @Const(flux_rhou),
    @Const(flux_rhov),
    @Const(flux_rhow),
    @Const(flux_rhoE),
    dt::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        fr = 0.0
        fu = 0.0
        fv = 0.0
        fw = 0.0
        fe = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            sgn = Float64(cell_face_sign[idx])
            fr += sgn * flux_rho[f]
            fu += sgn * flux_rhou[f]
            fv += sgn * flux_rhov[f]
            fw += sgn * flux_rhow[f]
            fe += sgn * flux_rhoE[f]
        end
        v0 = vol_start[c]
        inv_v1 = 1.0 / vol_end[c]
        rho_next[c] = (v0 * rho[c] - dt * fr) * inv_v1
        rhou_next[c] = (v0 * rhou[c] - dt * fu) * inv_v1
        rhov_next[c] = (v0 * rhov[c] - dt * fv) * inv_v1
        rhow_next[c] = (v0 * rhow[c] - dt * fw) * inv_v1
        rhoE_next[c] = (v0 * rhoE[c] - dt * fe) * inv_v1
    end
end

"""
    advance_freestream_euler_step!(rho_next, rhou_next, rhov_next, rhow_next, rhoE_next, rho, rhou, rhov, rhow, rhoE, step, rho0, u0, v0, w0, p0; gamma=1.4)

Advance a 5-component conserved Euler state across a `MovingVoronoiStep` using
the exact moving-frame flux `((u_f . n_f) - w_{n,f}) U_f + F_p . n_f` evaluated
once per canonical face on `step.graph_mid` (strictly skew-symmetric across
interior/periodic faces) to verify multi-step uniform free-stream preservation.
"""
function advance_freestream_euler_step!(
    rho_next::AbstractVector{Float64},
    rhou_next::AbstractVector{Float64},
    rhov_next::AbstractVector{Float64},
    rhow_next::AbstractVector{Float64},
    rhoE_next::AbstractVector{Float64},
    rho::AbstractVector{Float64},
    rhou::AbstractVector{Float64},
    rhov::AbstractVector{Float64},
    rhow::AbstractVector{Float64},
    rhoE::AbstractVector{Float64},
    step::MovingVoronoiStep,
    rho0::Float64,
    u0::Float64,
    v0::Float64,
    w0::Float64,
    p0::Float64;
    gamma::Float64 = 1.4,
)
    backend = KernelAbstractions.get_backend(rho)
    n_cells = Int(step.graph_mid.n_cells)
    n_faces = Int(step.graph_mid.n_faces)
    n_cells == 0 && return nothing

    flux_rho = allocate_device(backend, Float64, n_faces)
    flux_rhou = allocate_device(backend, Float64, n_faces)
    flux_rhov = allocate_device(backend, Float64, n_faces)
    flux_rhow = allocate_device(backend, Float64, n_faces)
    flux_rhoE = allocate_device(backend, Float64, n_faces)

    if n_faces > 0
        compute_freestream_face_fluxes_kernel!(backend, 256)(
            flux_rho,
            flux_rhou,
            flux_rhov,
            flux_rhow,
            flux_rhoE,
            rho,
            rhou,
            rhov,
            rhow,
            rhoE,
            step.graph_mid.face_owner,
            step.graph_mid.face_neighbor,
            step.graph_mid.face_tag,
            step.graph_mid.face_area,
            step.graph_mid.face_nx,
            step.graph_mid.face_ny,
            step.graph_mid.face_nz,
            step.face_wn,
            rho0,
            u0,
            v0,
            w0,
            p0,
            gamma;
            ndrange = n_faces,
        )
    end

    apply_fv_update_kernel!(backend, 256)(
        rho_next,
        rhou_next,
        rhov_next,
        rhow_next,
        rhoE_next,
        rho,
        rhou,
        rhov,
        rhow,
        rhoE,
        step.vol_start,
        step.vol_end,
        step.graph_mid.cell_face_offsets,
        step.graph_mid.cell_face_ids,
        step.graph_mid.cell_face_sign,
        flux_rho,
        flux_rhou,
        flux_rhov,
        flux_rhow,
        flux_rhoE,
        step.dt;
        ndrange = n_cells,
    )
    return nothing
end

"""
    verify_freestream_preservation(step, rho0, u0, v0, w0, p0; gamma=1.4) -> NamedTuple

Initialize a uniform 3D Euler state `(rho0, u0, v0, w0, p0)` on-device,
advance one moving-frame finite-volume step over `step`, and return per-field
and overall maximum relative free-stream errors.
"""
function verify_freestream_preservation(
    step::MovingVoronoiStep,
    rho0::Float64,
    u0::Float64,
    v0::Float64,
    w0::Float64,
    p0::Float64;
    gamma::Float64 = 1.4,
)
    backend = KernelAbstractions.get_backend(step.vol_start)
    n_cells = Int(step.graph_mid.n_cells)
    if n_cells == 0
        return (
            max_rel_rho = 0.0,
            max_rel_mom = 0.0,
            max_rel_rhoE = 0.0,
            max_rel_err = 0.0,
        )
    end

    rhou0 = rho0 * u0
    rhov0 = rho0 * v0
    rhow0 = rho0 * w0
    rhoE0 = p0 / (gamma - 1.0) + 0.5 * rho0 * (u0 * u0 + v0 * v0 + w0 * w0)

    rho = allocate_device(backend, Float64, n_cells); fill!(rho, rho0)
    rhou = allocate_device(backend, Float64, n_cells); fill!(rhou, rhou0)
    rhov = allocate_device(backend, Float64, n_cells); fill!(rhov, rhov0)
    rhow = allocate_device(backend, Float64, n_cells); fill!(rhow, rhow0)
    rhoE = allocate_device(backend, Float64, n_cells); fill!(rhoE, rhoE0)

    rho_n = allocate_device(backend, Float64, n_cells)
    rhou_n = allocate_device(backend, Float64, n_cells)
    rhov_n = allocate_device(backend, Float64, n_cells)
    rhow_n = allocate_device(backend, Float64, n_cells)
    rhoE_n = allocate_device(backend, Float64, n_cells)

    advance_freestream_euler_step!(
        rho_n,
        rhou_n,
        rhov_n,
        rhow_n,
        rhoE_n,
        rho,
        rhou,
        rhov,
        rhow,
        rhoE,
        step,
        rho0,
        u0,
        v0,
        w0,
        p0;
        gamma = gamma,
    )
    synchronize_backend(backend)

    mom_scale = max(sqrt(rhou0 * rhou0 + rhov0 * rhov0 + rhow0 * rhow0), rho0 * sqrt(gamma * p0 / rho0))
    err_rho = Float64(maximum(abs.(rho_n .- rho0))) / rho0
    err_rhou = Float64(maximum(abs.(rhou_n .- rhou0))) / mom_scale
    err_rhov = Float64(maximum(abs.(rhov_n .- rhov0))) / mom_scale
    err_rhow = Float64(maximum(abs.(rhow_n .- rhow0))) / mom_scale
    err_rhoE = Float64(maximum(abs.(rhoE_n .- rhoE0))) / rhoE0
    err_mom = max(err_rhou, max(err_rhov, err_rhow))

    return (
        max_rel_rho = err_rho,
        max_rel_mom = err_mom,
        max_rel_rhoE = err_rhoE,
        max_rel_err = max(err_rho, max(err_mom, err_rhoE)),
    )
end
