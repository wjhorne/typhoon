"""
    WallLayerConfig

Configuration parameters governing geometry-agnostic anisotropic wall-layer
bootstrap, column-aligned normal extrusion, tangential-only Lloyd relaxation,
and body-rigid wall-layer motion blending.

Fields:
- `dn_first`: target normal thickness of the first wall-adjacent cell layer
  (first generator placed at wall distance `0.5 * dn_first`)
- `dt_target`: target tangential surface spacing on planar walls (locally
  clamped by `ar_max * dn_first` and the curvature sagitta guard
  `sqrt(4 * R_w * dn_first)`)
- `growth_rate`: geometric normal growth rate `dn_{m+1} = min(dn_m * (1 + growth_rate), dt_k)`
- `ar_max`: hard upper bound on prismatic cell aspect ratio `dt / dn`
- `max_layers`: maximum number of extruded layers per surface column
- `max_thickness`: optional upper bound on total normal extrusion distance
- `outer_isotropic_layers`: additional isotropic layers extruded beyond the
  anisotropic stack
- `fill_core`: continue matched-column layers past isotropy up to the medial
  axis so enclosed channels or ducts are completely filled
- `blend_layers`: transition layer count outside the rigid wall stack over
  which rigid-body advection and tangential-only Lloyd blend smoothly into
  quasi-Lagrangian outer motion
- `surface_relax_sweeps`: tangential surface-repulsion relaxation sweeps on the
  `phi = 0` iso-surface prior to column extrusion
- `lloyd_sweeps`: post-extrusion tangential-only Lloyd relaxation sweeps
- `lloyd_beta`: relaxation factor for post-extrusion tangential Lloyd sweeps
- `seed_domain_walls`: also seed `FACE_SOLID_WALL` domain faces and portals
"""
struct WallLayerConfig
    dn_first::Float64
    dt_target::Float64
    growth_rate::Float64
    ar_max::Float64
    max_layers::Int32
    max_thickness::Float64
    outer_isotropic_layers::Int32
    fill_core::Bool
    blend_layers::Int32
    surface_relax_sweeps::Int32
    lloyd_sweeps::Int32
    lloyd_beta::Float64
    seed_domain_walls::Bool
end

function WallLayerConfig(;
    dn_first::Real = 0.01,
    dt_target::Real = 0.08,
    growth_rate::Real = DEFAULT_GRADATION_RATE,
    ar_max::Real = DEFAULT_AR_MAX,
    max_layers::Integer = 64,
    max_thickness::Real = Inf,
    outer_isotropic_layers::Integer = 0,
    fill_core::Bool = false,
    blend_layers::Integer = 2,
    surface_relax_sweeps::Integer = 3,
    lloyd_sweeps::Integer = 2,
    lloyd_beta::Real = 0.35,
    seed_domain_walls::Bool = true,
)
    dn_f = Float64(dn_first)
    dt_f = Float64(dt_target)
    gr_f = Float64(growth_rate)
    ar_f = Float64(ar_max)
    mt_f = Float64(max_thickness)
    lb_f = Float64(lloyd_beta)

    dn_f > 0.0 || error("WallLayerConfig requires dn_first > 0.")
    dt_f >= dn_f || error("WallLayerConfig requires dt_target >= dn_first.")
    gr_f >= 0.0 || error("WallLayerConfig requires growth_rate >= 0.")
    ar_f >= 1.0 || error("WallLayerConfig requires ar_max >= 1.")
    max_layers >= 1 || error("WallLayerConfig requires max_layers >= 1.")
    mt_f > 0.0 || error("WallLayerConfig requires max_thickness > 0.")
    outer_isotropic_layers >= 0 || error("WallLayerConfig requires outer_isotropic_layers >= 0.")
    blend_layers >= 0 || error("WallLayerConfig requires blend_layers >= 0.")
    surface_relax_sweeps >= 0 || error("WallLayerConfig requires surface_relax_sweeps >= 0.")
    lloyd_sweeps >= 0 || error("WallLayerConfig requires lloyd_sweeps >= 0.")
    0.0 <= lb_f <= 1.0 || error("WallLayerConfig requires lloyd_beta in [0, 1].")

    return WallLayerConfig(
        dn_f,
        dt_f,
        gr_f,
        ar_f,
        Int32(max_layers),
        mt_f,
        Int32(outer_isotropic_layers),
        fill_core,
        Int32(blend_layers),
        Int32(surface_relax_sweeps),
        Int32(lloyd_sweeps),
        lb_f,
        seed_domain_walls,
    )
end

"""
    guarded_tangential_spacing(dn, dt_desired, r_w, ar_max=DEFAULT_AR_MAX) -> Float64

Enforce the anisotropic aspect-ratio cap `dt <= ar_max * dn` and curvature
sagitta guard `dt <= sqrt(4 * R_w * dn)`, never falling below `dn`.
"""
@inline function guarded_tangential_spacing(
    dn::Float64,
    dt_desired::Float64,
    r_w::Float64,
    ar_max::Float64 = DEFAULT_AR_MAX,
)
    dt_lim = min(dt_desired, ar_max * dn)
    if isfinite(r_w) && r_w > 0.0
        dt_lim = min(dt_lim, sqrt(4.0 * r_w * dn))
    end
    return max(dt_lim, dn)
end

"""
    wall_layer_config_from_resolution(res_cfg; l_nu, delta_bl, r_w=Inf, dt_desired=nothing, kwargs...) -> WallLayerConfig

Derive a consistent `WallLayerConfig` from a `ResolutionConfig` and local wall
viscous length `l_nu` and boundary-layer thickness `delta_bl`:
- `res_cfg.wall_model == false` (`:dns`): resolves `dn_first <= min(2 * l_nu, delta_bl / bl_cells)`
  so the first generator sits at `y_1^+ <= 1`, with guarded tangential spacing
  up to `ar_max * dn_first`.
- `res_cfg.wall_model == true` (`:wmles`): lifts `l_nu` and sets
  `dn_first = delta_bl / bl_cells` with guarded tangential spacing.
"""
function wall_layer_config_from_resolution(
    res_cfg::ResolutionConfig;
    l_nu::Real,
    delta_bl::Real,
    r_w::Real = Inf,
    dt_desired::Union{Nothing, Real} = nothing,
    max_thickness::Real = Inf,
    outer_isotropic_layers::Integer = 0,
    fill_core::Bool = false,
    seed_domain_walls::Bool = true,
    surface_relax_sweeps::Integer = 3,
    lloyd_sweeps::Integer = 2,
)
    lnu = Float64(l_nu)
    dbl = Float64(delta_bl)
    rw = Float64(r_w)
    h_bl = dbl / Float64(res_cfg.bl_cells)

    dn_raw = res_cfg.wall_model ? h_bl : min(2.0 * lnu, h_bl)
    if res_cfg.h_min > 0.0
        dn_raw = max(dn_raw, res_cfg.h_min)
    end
    if isfinite(res_cfg.h_max)
        dn_raw = min(dn_raw, res_cfg.h_max)
    end

    dt_base = dt_desired === nothing ? max(h_bl, dn_raw) : Float64(dt_desired)
    if isfinite(rw) && rw > 0.0
        dt_base = min(dt_base, rw / Float64(res_cfg.bl_cells))
    end
    dt_eff = guarded_tangential_spacing(dn_raw, dt_base, rw, res_cfg.ar_max)

    return WallLayerConfig(
        dn_first = dn_raw,
        dt_target = dt_eff,
        growth_rate = res_cfg.gradation_rate,
        ar_max = res_cfg.ar_max,
        max_thickness = max_thickness,
        outer_isotropic_layers = outer_isotropic_layers,
        fill_core = fill_core,
        surface_relax_sweeps = surface_relax_sweeps,
        lloyd_sweeps = lloyd_sweeps,
        seed_domain_walls = seed_domain_walls,
    )
end

"""
    WallLayerState{VF, VI}

Device-resident Structure-of-Arrays metadata tracking anisotropic prismatic
wall-layer membership, normal layer index, column membership, per-cell normal
and tangential spacings, iso-SDF normal height target, and smooth rigid-to-outer
motion transition bounds.
"""
mutable struct WallLayerState{
    VF <: AbstractVector{Float64},
    VI <: AbstractVector{Int32},
}
    is_wall_layer::VI
    layer_index::VI
    column_id::VI
    wall_dn::VF
    wall_dt::VF
    wall_phi_target::VF
    rigid_thickness::Float64
    blend_outer_thickness::Float64
    n_columns::Int32
end

function WallLayerState(backend, n_cells::Integer; rigid_thickness::Real = 0.0, blend_outer_thickness::Real = 0.0)
    nc = Int(n_cells)
    vi = zeros_device(backend, Int32, nc)
    vf = zeros_device(backend, Float64, nc)
    return WallLayerState{typeof(vf), typeof(vi)}(
        vi,
        zeros_device(backend, Int32, nc),
        zeros_device(backend, Int32, nc),
        vf,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        Float64(rigid_thickness),
        Float64(blend_outer_thickness),
        Int32(0),
    )
end

Base.length(ws::WallLayerState) = length(ws.is_wall_layer)

@inline function _detect_bootstrap_slab_axis(domain::AbstractDomain, dt_ref::Float64)
    if !is_unbounded_z(domain) && domain.tag_zmin != FACE_SOLID_WALL && domain.tag_zmax != FACE_SOLID_WALL &&
       (domain.zmax - domain.zmin) <= 1.5 * dt_ref
        return Int32(3)
    elseif !is_unbounded_y(domain) && domain.tag_ymin != FACE_SOLID_WALL && domain.tag_ymax != FACE_SOLID_WALL &&
           (domain.ymax - domain.ymin) <= 1.5 * dt_ref
        return Int32(2)
    elseif !is_unbounded_x(domain) && domain.tag_xmin != FACE_SOLID_WALL && domain.tag_xmax != FACE_SOLID_WALL &&
           (domain.xmax - domain.xmin) <= 1.5 * dt_ref
        return Int32(1)
    end
    return Int32(0)
end

@inline function _slab_midpoint_for_axis(domain::AbstractDomain, slab_axis::Int32)
    if slab_axis == Int32(1)
        return 0.5 * (domain.xmin + domain.xmax)
    elseif slab_axis == Int32(2)
        return 0.5 * (domain.ymin + domain.ymax)
    elseif slab_axis == Int32(3)
        return 0.5 * (domain.zmin + domain.zmax)
    end
    return 0.0
end

@inline function _lock_point_to_slab(
    x::Float64,
    y::Float64,
    z::Float64,
    slab_axis::Int32,
    slab_mid::Float64,
)
    if slab_axis == Int32(1)
        return (slab_mid, y, z)
    elseif slab_axis == Int32(2)
        return (x, slab_mid, z)
    elseif slab_axis == Int32(3)
        return (x, y, slab_mid)
    end
    return (x, y, z)
end

@inline function _clamp_box_to_domain(
    b::NTuple{6, Float64},
    domain::AbstractDomain,
    pad::Float64,
)
    x0 = is_unbounded_x(domain) ? b[1] : max(b[1], domain.xmin - pad)
    x1 = is_unbounded_x(domain) ? b[2] : min(b[2], domain.xmax + pad)
    y0 = is_unbounded_y(domain) ? b[3] : max(b[3], domain.ymin - pad)
    y1 = is_unbounded_y(domain) ? b[4] : min(b[4], domain.ymax + pad)
    z0 = is_unbounded_z(domain) ? b[5] : max(b[5], domain.zmin - pad)
    z1 = is_unbounded_z(domain) ? b[6] : min(b[6], domain.zmax + pad)
    return (x0, x1, y0, y1, z0, z1)
end

function _sdf_local_aabb(
    s::SphereObstacleSDF,
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    return (true, (s.cx - s.radius, s.cx + s.radius, s.cy - s.radius, s.cy + s.radius, s.cz - s.radius, s.cz + s.radius))
end

function _sdf_local_aabb(
    s::Union{CylinderObstacleSDF, CylinderDuctSDF},
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    s_min, s_max = _cylinder_axial_span(s, domain, axial_bounds)
    p0x = s.cx + s_min * s.ax; p0y = s.cy + s_min * s.ay; p0z = s.cz + s_min * s.az
    p1x = s.cx + s_max * s.ax; p1y = s.cy + s_max * s.ay; p1z = s.cz + s_max * s.az
    rx = s.radius * sqrt(max(0.0, 1.0 - s.ax * s.ax))
    ry = s.radius * sqrt(max(0.0, 1.0 - s.ay * s.ay))
    rz = s.radius * sqrt(max(0.0, 1.0 - s.az * s.az))
    return (
        true,
        (
            min(p0x, p1x) - rx, max(p0x, p1x) + rx,
            min(p0y, p1y) - ry, max(p0y, p1y) + ry,
            min(p0z, p1z) - rz, max(p0z, p1z) + rz,
        ),
    )
end

function _sdf_local_aabb(
    s::CapsuleObstacleSDF,
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    return (true, (-s.half_length - s.radius, s.half_length + s.radius, -s.radius, s.radius, -s.radius, s.radius))
end

function _sdf_local_aabb(
    s::StadiumObstacleSDF,
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    z_lo, z_hi = if axial_bounds !== nothing
        axial_bounds
    elseif !is_unbounded_z(domain)
        (domain.zmin, domain.zmax)
    else
        (-2.0 * s.radius, 2.0 * s.radius)
    end
    return (true, (-s.half_length - s.radius, s.half_length + s.radius, -s.radius, s.radius, z_lo, z_hi))
end

function _sdf_local_aabb(
    s::RoundedPlateObstacleSDF,
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    return (
        true,
        (
            -s.half_length - s.radius, s.half_length + s.radius,
            -s.half_width - s.radius, s.half_width + s.radius,
            -s.radius, s.radius,
        ),
    )
end

function _sdf_local_aabb(
    rb::RigidBodySDF,
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    ok, lb = _sdf_local_aabb(rb.inner, domain, axial_bounds, search_bounds)
    ok || return (false, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    xmin = Inf; xmax = -Inf
    ymin = Inf; ymax = -Inf
    zmin = Inf; zmax = -Inf
    for ix in (lb[1], lb[2]), iy in (lb[3], lb[4]), iz in (lb[5], lb[6])
        rx, ry, rz = quat_rotate_vec(rb.quat, ix, iy, iz)
        wx = rb.cx + rx; wy = rb.cy + ry; wz = rb.cz + rz
        xmin = min(xmin, wx); xmax = max(xmax, wx)
        ymin = min(ymin, wy); ymax = max(ymax, wy)
        zmin = min(zmin, wz); zmax = max(zmax, wz)
    end
    return (true, (xmin, xmax, ymin, ymax, zmin, zmax))
end

function _sdf_local_aabb(
    ::EmptySDF,
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    return (false, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
end

function _sdf_local_aabb(
    ::AbstractFluidSDF,
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    if search_bounds !== nothing
        return (true, search_bounds)
    elseif !has_unbounded_axis(domain)
        return (true, (domain.xmin, domain.xmax, domain.ymin, domain.ymax, domain.zmin, domain.zmax))
    end
    return (false, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
end

function _collect_sdf_leaf_boxes!(
    out::Vector{Tuple{AbstractFluidSDF, NTuple{6, Float64}}},
    sdf::CompositeSDF,
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    for comp in sdf.components
        _collect_sdf_leaf_boxes!(out, comp, domain, axial_bounds, search_bounds)
    end
    return out
end

function _collect_sdf_leaf_boxes!(
    out::Vector{Tuple{AbstractFluidSDF, NTuple{6, Float64}}},
    sdf::EmptySDF,
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    return out
end

function _collect_sdf_leaf_boxes!(
    out::Vector{Tuple{AbstractFluidSDF, NTuple{6, Float64}}},
    sdf::AbstractFluidSDF,
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    ok, box = _sdf_local_aabb(sdf, domain, axial_bounds, search_bounds)
    if ok
        push!(out, (sdf, box))
    end
    return out
end

@inline function _project_onto_sdf_zero(
    sdf::AbstractFluidSDF,
    x::Float64,
    y::Float64,
    z::Float64,
    slab_axis::Int32,
    slab_mid::Float64,
    max_iters::Int = 8,
)
    px, py, pz = _lock_point_to_slab(x, y, z, slab_axis, slab_mid)
    phi = Inf
    gx = 0.0; gy = 0.0; gz = 0.0
    for _ in 1:max_iters
        phi, gx, gy, gz = eval_sdf(sdf, px, py, pz)
        if !isfinite(phi)
            return (false, px, py, pz, 0.0, 0.0, 0.0)
        end
        if slab_axis == Int32(1)
            gx = 0.0
        elseif slab_axis == Int32(2)
            gy = 0.0
        elseif slab_axis == Int32(3)
            gz = 0.0
        end
        g2 = gx * gx + gy * gy + gz * gz
        if g2 <= 1.0e-24
            return (false, px, py, pz, 0.0, 0.0, 0.0)
        end
        step_scale = phi / g2
        px -= step_scale * gx
        py -= step_scale * gy
        pz -= step_scale * gz
        px, py, pz = _lock_point_to_slab(px, py, pz, slab_axis, slab_mid)
        if abs(phi) <= 1.0e-12
            break
        end
    end
    phi, gx, gy, gz = eval_sdf(sdf, px, py, pz)
    if slab_axis == Int32(1)
        gx = 0.0
    elseif slab_axis == Int32(2)
        gy = 0.0
    elseif slab_axis == Int32(3)
        gz = 0.0
    end
    gn = sqrt(gx * gx + gy * gy + gz * gz)
    if gn <= 1.0e-12
        return (false, px, py, pz, 0.0, 0.0, 0.0)
    end
    inv_gn = 1.0 / gn
    return (isfinite(phi) && abs(phi) <= 1.0e-7, px, py, pz, gx * inv_gn, gy * inv_gn, gz * inv_gn)
end

@inline function _point_within_domain_bounds_tol(domain::AbstractDomain, x::Float64, y::Float64, z::Float64, tol::Float64)
    if !is_unbounded_x(domain) && !domain.periodic_x && (x < domain.xmin - tol || x > domain.xmax + tol)
        return false
    end
    if !is_unbounded_y(domain) && !domain.periodic_y && (y < domain.ymin - tol || y > domain.ymax + tol)
        return false
    end
    if !is_unbounded_z(domain) && !domain.periodic_z && (z < domain.zmin - tol || z > domain.zmax + tol)
        return false
    end
    return _point_inside_extra_portals_tol(domain.extra_portals, x, y, z, tol)
end

@inline _point_inside_extra_portals_tol(::Tuple{}, x::Float64, y::Float64, z::Float64, tol::Float64) = true
@inline function _point_inside_extra_portals_tol(portals::Tuple, x::Float64, y::Float64, z::Float64, tol::Float64)
    p = first(portals)
    if p.nx * x + p.ny * y + p.nz * z + p.d > tol
        return false
    end
    return _point_inside_extra_portals_tol(Base.tail(portals), x, y, z, tol)
end

function _try_accept_surface_sample!(
    out_x::Vector{Float64},
    out_y::Vector{Float64},
    out_z::Vector{Float64},
    out_nx::Vector{Float64},
    out_ny::Vector{Float64},
    out_nz::Vector{Float64},
    out_rw::Vector{Float64},
    out_dt::Vector{Float64},
    comp_sdf::AbstractFluidSDF,
    full_sdf::AbstractFluidSDF,
    domain::AbstractDomain,
    x0::Float64,
    y0::Float64,
    z0::Float64,
    dn_first::Float64,
    dt_target::Float64,
    ar_max::Float64,
    slab_axis::Int32,
    slab_mid::Float64,
)
    ok, px, py, pz, nx, ny, nz = _project_onto_sdf_zero(comp_sdf, x0, y0, z0, slab_axis, slab_mid)
    ok || return false
    px = wrap_periodic_coord(px, domain.xmin, domain.xmax, domain.periodic_x)
    py = wrap_periodic_coord(py, domain.ymin, domain.ymax, domain.periodic_y)
    pz = wrap_periodic_coord(pz, domain.zmin, domain.zmax, domain.periodic_z)

    tol = 1.0e-6 * max(dn_first, 1.0e-6)
    _point_within_domain_bounds_tol(domain, px, py, pz, tol) || return false

    phi_full, _, _, _, rw = eval_sdf_with_curvature(full_sdf, px, py, pz, dn_first)
    isfinite(phi_full) && abs(phi_full) <= 1.0e-5 * max(dt_target, dn_first) || return false

    eps_probe = 0.25 * dn_first
    tx = wrap_periodic_coord(px + eps_probe * nx, domain.xmin, domain.xmax, domain.periodic_x)
    ty = wrap_periodic_coord(py + eps_probe * ny, domain.ymin, domain.ymax, domain.periodic_y)
    tz = wrap_periodic_coord(pz + eps_probe * nz, domain.zmin, domain.zmax, domain.periodic_z)
    point_inside_domain_and_sdf(domain, full_sdf, tx, ty, tz) || return false

    dt_loc = guarded_tangential_spacing(dn_first, dt_target, rw, ar_max)
    push!(out_x, px)
    push!(out_y, py)
    push!(out_z, pz)
    push!(out_nx, nx)
    push!(out_ny, ny)
    push!(out_nz, nz)
    push!(out_rw, rw)
    push!(out_dt, dt_loc)
    return true
end

function _scan_sdf_component_isosurface!(
    out_x::Vector{Float64},
    out_y::Vector{Float64},
    out_z::Vector{Float64},
    out_nx::Vector{Float64},
    out_ny::Vector{Float64},
    out_nz::Vector{Float64},
    out_rw::Vector{Float64},
    out_dt::Vector{Float64},
    comp_sdf::AbstractFluidSDF,
    full_sdf::AbstractFluidSDF,
    raw_box::NTuple{6, Float64},
    domain::AbstractDomain,
    dn_first::Float64,
    dt_target::Float64,
    ar_max::Float64,
    slab_axis::Int32,
    slab_mid::Float64,
)
    h_coarse = max(0.55 * dt_target, dn_first)
    pad = 1.25 * h_coarse
    box = _clamp_box_to_domain(
        (raw_box[1] - pad, raw_box[2] + pad, raw_box[3] - pad, raw_box[4] + pad, raw_box[5] - pad, raw_box[6] + pad),
        domain,
        0.5 * h_coarse,
    )
    x0, x1, y0, y1, z0, z1 = box
    (x1 > x0 && y1 > y0 && z1 > z0) || return nothing

    nx_c = slab_axis == Int32(1) ? 1 : max(2, ceil(Int, (x1 - x0) / h_coarse))
    ny_c = slab_axis == Int32(2) ? 1 : max(2, ceil(Int, (y1 - y0) / h_coarse))
    nz_c = slab_axis == Int32(3) ? 1 : max(2, ceil(Int, (z1 - z0) / h_coarse))

    dx_c = (x1 - x0) / Float64(nx_c)
    dy_c = (y1 - y0) / Float64(ny_c)
    dz_c = (z1 - z0) / Float64(nz_c)
    diag_half = 0.5 * sqrt(
        (slab_axis == Int32(1) ? 0.0 : dx_c * dx_c) +
        (slab_axis == Int32(2) ? 0.0 : dy_c * dy_c) +
        (slab_axis == Int32(3) ? 0.0 : dz_c * dz_c),
    )
    band_c = 1.15 * diag_half + 0.25 * h_coarse

    for kz in 0:(nz_c - 1), ky in 0:(ny_c - 1), kx in 0:(nx_c - 1)
        cx = slab_axis == Int32(1) ? slab_mid : (x0 + (Float64(kx) + 0.5) * dx_c)
        cy = slab_axis == Int32(2) ? slab_mid : (y0 + (Float64(ky) + 0.5) * dy_c)
        cz = slab_axis == Int32(3) ? slab_mid : (z0 + (Float64(kz) + 0.5) * dz_c)

        phi_c, gx_c, gy_c, gz_c, rw_c = eval_sdf_with_curvature(comp_sdf, cx, cy, cz, dn_first)
        if !isfinite(phi_c) || abs(phi_c) > band_c
            continue
        end

        px_est = cx - phi_c * gx_c
        py_est = cy - phi_c * gy_c
        pz_est = cz - phi_c * gz_c
        _, _, _, _, rw_s = eval_sdf_with_curvature(comp_sdf, px_est, py_est, pz_est, dn_first)
        rw_eff = min(rw_c, rw_s)
        dt_loc = guarded_tangential_spacing(dn_first, dt_target, rw_eff, ar_max)

        sub_n = clamp(ceil(Int, h_coarse / max(0.55 * dt_loc, 0.5 * dn_first)), 1, 8)
        if sub_n == 1
            _try_accept_surface_sample!(
                out_x, out_y, out_z, out_nx, out_ny, out_nz, out_rw, out_dt,
                comp_sdf, full_sdf, domain,
                cx, cy, cz, dn_first, dt_target, ar_max, slab_axis, slab_mid,
            )
        else
            sx_n = slab_axis == Int32(1) ? 1 : sub_n
            sy_n = slab_axis == Int32(2) ? 1 : sub_n
            sz_n = slab_axis == Int32(3) ? 1 : sub_n
            sdx = dx_c / Float64(sx_n)
            sdy = dy_c / Float64(sy_n)
            sdz = dz_c / Float64(sz_n)
            band_f = 0.85 * sqrt(
                (slab_axis == Int32(1) ? 0.0 : sdx * sdx) +
                (slab_axis == Int32(2) ? 0.0 : sdy * sdy) +
                (slab_axis == Int32(3) ? 0.0 : sdz * sdz),
            )
            bx0 = x0 + Float64(kx) * dx_c
            by0 = y0 + Float64(ky) * dy_c
            bz0 = z0 + Float64(kz) * dz_c
            for sz in 0:(sz_n - 1), sy in 0:(sy_n - 1), sx in 0:(sx_n - 1)
                fx = slab_axis == Int32(1) ? slab_mid : (bx0 + (Float64(sx) + 0.5) * sdx)
                fy = slab_axis == Int32(2) ? slab_mid : (by0 + (Float64(sy) + 0.5) * sdy)
                fz = slab_axis == Int32(3) ? slab_mid : (bz0 + (Float64(sz) + 0.5) * sdz)
                phi_f, _, _, _ = eval_sdf(comp_sdf, fx, fy, fz)
                if isfinite(phi_f) && abs(phi_f) <= band_f
                    _try_accept_surface_sample!(
                        out_x, out_y, out_z, out_nx, out_ny, out_nz, out_rw, out_dt,
                        comp_sdf, full_sdf, domain,
                        fx, fy, fz, dn_first, dt_target, ar_max, slab_axis, slab_mid,
                    )
                end
            end
        end
    end
    return nothing
end

function _seed_domain_solid_wall_faces!(
    out_x::Vector{Float64},
    out_y::Vector{Float64},
    out_z::Vector{Float64},
    out_nx::Vector{Float64},
    out_ny::Vector{Float64},
    out_nz::Vector{Float64},
    out_rw::Vector{Float64},
    out_dt::Vector{Float64},
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    dn_first::Float64,
    dt_target::Float64,
    ar_max::Float64,
    slab_axis::Int32,
    slab_mid::Float64,
    search_bounds::Union{Nothing, NTuple{6, Float64}},
)
    dt_face = guarded_tangential_spacing(dn_first, dt_target, Inf, ar_max)
    eps_probe = 0.25 * dn_first

    function seed_axis_wall(axis::Int32, coord::Float64, inward_sign::Float64)
        axis == slab_axis && return nothing
        x_lo = is_unbounded_x(domain) ? (search_bounds === nothing ? 0.0 : search_bounds[1]) : domain.xmin
        x_hi = is_unbounded_x(domain) ? (search_bounds === nothing ? 0.0 : search_bounds[2]) : domain.xmax
        y_lo = is_unbounded_y(domain) ? (search_bounds === nothing ? 0.0 : search_bounds[3]) : domain.ymin
        y_hi = is_unbounded_y(domain) ? (search_bounds === nothing ? 0.0 : search_bounds[4]) : domain.ymax
        z_lo = is_unbounded_z(domain) ? (search_bounds === nothing ? 0.0 : search_bounds[5]) : domain.zmin
        z_hi = is_unbounded_z(domain) ? (search_bounds === nothing ? 0.0 : search_bounds[6]) : domain.zmax

        if axis == Int32(1)
            (y_hi > y_lo && z_hi > z_lo) || return nothing
            ny = slab_axis == Int32(2) ? 1 : max(1, round(Int, (y_hi - y_lo) / dt_face))
            nz = slab_axis == Int32(3) ? 1 : max(1, round(Int, (z_hi - z_lo) / dt_face))
            dy = (y_hi - y_lo) / Float64(ny)
            dz = (z_hi - z_lo) / Float64(nz)
            for kz in 0:(nz - 1), ky in 0:(ny - 1)
                py = slab_axis == Int32(2) ? slab_mid : (y_lo + (Float64(ky) + 0.5) * dy)
                pz = slab_axis == Int32(3) ? slab_mid : (z_lo + (Float64(kz) + 0.5) * dz)
                px = coord
                if point_inside_domain_and_sdf(domain, sdf, px + eps_probe * inward_sign, py, pz)
                    push!(out_x, px); push!(out_y, py); push!(out_z, pz)
                    push!(out_nx, inward_sign); push!(out_ny, 0.0); push!(out_nz, 0.0)
                    push!(out_rw, Inf); push!(out_dt, dt_face)
                end
            end
        elseif axis == Int32(2)
            (x_hi > x_lo && z_hi > z_lo) || return nothing
            nx = slab_axis == Int32(1) ? 1 : max(1, round(Int, (x_hi - x_lo) / dt_face))
            nz = slab_axis == Int32(3) ? 1 : max(1, round(Int, (z_hi - z_lo) / dt_face))
            dx = (x_hi - x_lo) / Float64(nx)
            dz = (z_hi - z_lo) / Float64(nz)
            for kz in 0:(nz - 1), kx in 0:(nx - 1)
                px = slab_axis == Int32(1) ? slab_mid : (x_lo + (Float64(kx) + 0.5) * dx)
                pz = slab_axis == Int32(3) ? slab_mid : (z_lo + (Float64(kz) + 0.5) * dz)
                py = coord
                if point_inside_domain_and_sdf(domain, sdf, px, py + eps_probe * inward_sign, pz)
                    push!(out_x, px); push!(out_y, py); push!(out_z, pz)
                    push!(out_nx, 0.0); push!(out_ny, inward_sign); push!(out_nz, 0.0)
                    push!(out_rw, Inf); push!(out_dt, dt_face)
                end
            end
        else
            (x_hi > x_lo && y_hi > y_lo) || return nothing
            nx = slab_axis == Int32(1) ? 1 : max(1, round(Int, (x_hi - x_lo) / dt_face))
            ny = slab_axis == Int32(2) ? 1 : max(1, round(Int, (y_hi - y_lo) / dt_face))
            dx = (x_hi - x_lo) / Float64(nx)
            dy = (y_hi - y_lo) / Float64(ny)
            for ky in 0:(ny - 1), kx in 0:(nx - 1)
                px = slab_axis == Int32(1) ? slab_mid : (x_lo + (Float64(kx) + 0.5) * dx)
                py = slab_axis == Int32(2) ? slab_mid : (y_lo + (Float64(ky) + 0.5) * dy)
                pz = coord
                if point_inside_domain_and_sdf(domain, sdf, px, py, pz + eps_probe * inward_sign)
                    push!(out_x, px); push!(out_y, py); push!(out_z, pz)
                    push!(out_nx, 0.0); push!(out_ny, 0.0); push!(out_nz, inward_sign)
                    push!(out_rw, Inf); push!(out_dt, dt_face)
                end
            end
        end
        return nothing
    end

    if !is_unbounded_x(domain)
        domain.tag_xmin == FACE_SOLID_WALL && seed_axis_wall(Int32(1), domain.xmin, 1.0)
        domain.tag_xmax == FACE_SOLID_WALL && seed_axis_wall(Int32(1), domain.xmax, -1.0)
    end
    if !is_unbounded_y(domain)
        domain.tag_ymin == FACE_SOLID_WALL && seed_axis_wall(Int32(2), domain.ymin, 1.0)
        domain.tag_ymax == FACE_SOLID_WALL && seed_axis_wall(Int32(2), domain.ymax, -1.0)
    end
    if !is_unbounded_z(domain)
        domain.tag_zmin == FACE_SOLID_WALL && seed_axis_wall(Int32(3), domain.zmin, 1.0)
        domain.tag_zmax == FACE_SOLID_WALL && seed_axis_wall(Int32(3), domain.zmax, -1.0)
    end

    for p in domain.extra_portals
        p.tag == FACE_SOLID_WALL || continue
        psdf = PlaneSDF(p.nx, p.ny, p.nz, p.d)
        ok, pbox = _sdf_local_aabb(psdf, domain, nothing, search_bounds)
        ok || continue
        _scan_sdf_component_isosurface!(
            out_x, out_y, out_z, out_nx, out_ny, out_nz, out_rw, out_dt,
            psdf, CompositeSDF(sdf, psdf), pbox, domain,
            dn_first, dt_face, ar_max, slab_axis, slab_mid,
        )
    end
    return nothing
end

@kernel function relax_surface_points_kernel!(
    out_x,
    out_y,
    out_z,
    @Const(in_x),
    @Const(in_y),
    @Const(in_z),
    @Const(in_dt),
    @Const(sorted_indices),
    @Const(bucket_start),
    @Const(bucket_end),
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    max_search_r::Float64,
    slab_axis::Int32,
    slab_mid::Float64,
    step_scale::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        xi = in_x[i]
        yi = in_y[i]
        zi = in_z[i]
        dti = in_dt[i]

        phi_i, nxi, nyi, nzi, rw_i = eval_wall_distance_and_curvature(domain, sdf, xi, yi, zi, dti)
        if !isfinite(phi_i) || !isfinite(rw_i)
            out_x[i] = xi
            out_y[i] = yi
            out_z[i] = zi
            return
        end

        bx = grid_bucket_coord(xi, gxmin, ginv_dx, gnx, domain.periodic_x)
        by = grid_bucket_coord(yi, gymin, ginv_dy, gny, domain.periodic_y)
        bz = grid_bucket_coord(zi, gzmin, ginv_dz, gnz, domain.periodic_z)

        rx = Int32(ceil(Int, max_search_r * ginv_dx))
        ry = Int32(ceil(Int, max_search_r * ginv_dy))
        rz = Int32(ceil(Int, max_search_r * ginv_dz))

        dx_lo = domain.periodic_x ? max(-rx, -gnx) : max(-rx, -bx)
        dx_hi = domain.periodic_x ? min(rx, gnx) : min(rx, gnx - Int32(1) - bx)
        dy_lo = domain.periodic_y ? max(-ry, -gny) : max(-ry, -by)
        dy_hi = domain.periodic_y ? min(ry, gny) : min(ry, gny - Int32(1) - by)
        dz_lo = domain.periodic_z ? max(-rz, -gnz) : max(-rz, -bz)
        dz_hi = domain.periodic_z ? min(rz, gnz) : min(rz, gnz - Int32(1) - bz)

        fx = 0.0
        fy = 0.0
        fz = 0.0
        w_sum = 0.0

        for dz in dz_lo:dz_hi
            vz = bz + dz
            wz = domain.periodic_z ? mod(vz, gnz) : vz
            for dy in dy_lo:dy_hi
                vy = by + dy
                wy = domain.periodic_y ? mod(vy, gny) : vy
                for dx in dx_lo:dx_hi
                    vx = bx + dx
                    wx = domain.periodic_x ? mod(vx, gnx) : vx
                    b = flat_bucket_index(wx, wy, wz, gnx, gny)
                    bs = bucket_start[b]
                    be = bucket_end[b]
                    bs <= Int32(0) && continue
                    for s in bs:be
                        j = sorted_indices[s]
                        j == i && continue
                        ddx = minimum_image_delta(xi - in_x[j], lx, domain.periodic_x)
                        ddy = minimum_image_delta(yi - in_y[j], ly, domain.periodic_y)
                        ddz = minimum_image_delta(zi - in_z[j], lz, domain.periodic_z)
                        r2 = ddx * ddx + ddy * ddy + ddz * ddz
                        h_ij = 0.5 * (dti + in_dt[j])
                        r_cut = 1.35 * h_ij
                        if r2 > 1.0e-24 && r2 < r_cut * r_cut
                            r = sqrt(r2)
                            q = 1.0 - r / r_cut
                            w = q * q
                            inv_r = 1.0 / r
                            fx += w * (ddx * inv_r) * h_ij
                            fy += w * (ddy * inv_r) * h_ij
                            fz += w * (ddz * inv_r) * h_ij
                            w_sum += w
                        end
                    end
                end
            end
        end

        if w_sum <= 1.0e-20
            out_x[i] = xi
            out_y[i] = yi
            out_z[i] = zi
            return
        end

        disp_x = step_scale * (fx / w_sum)
        disp_y = step_scale * (fy / w_sum)
        disp_z = step_scale * (fz / w_sum)

        dn_proj = disp_x * nxi + disp_y * nyi + disp_z * nzi
        disp_x -= dn_proj * nxi
        disp_y -= dn_proj * nyi
        disp_z -= dn_proj * nzi
        if slab_axis == Int32(1)
            disp_x = 0.0
        elseif slab_axis == Int32(2)
            disp_y = 0.0
        elseif slab_axis == Int32(3)
            disp_z = 0.0
        end

        dmag = sqrt(disp_x * disp_x + disp_y * disp_y + disp_z * disp_z)
        max_d = 0.25 * dti
        if dmag > max_d && dmag > 1.0e-30
            sc = max_d / dmag
            disp_x *= sc; disp_y *= sc; disp_z *= sc
        end

        nx_p = wrap_periodic_coord(xi + disp_x, domain.xmin, domain.xmax, domain.periodic_x)
        ny_p = wrap_periodic_coord(yi + disp_y, domain.ymin, domain.ymax, domain.periodic_y)
        nz_p = wrap_periodic_coord(zi + disp_z, domain.zmin, domain.zmax, domain.periodic_z)
        nx_p, ny_p, nz_p = _lock_point_to_slab(nx_p, ny_p, nz_p, slab_axis, slab_mid)

        for _ in Int32(1):Int32(4)
            ph, gx, gy, gz = eval_sdf(sdf, nx_p, ny_p, nz_p)
            if !isfinite(ph)
                break
            end
            if slab_axis == Int32(1)
                gx = 0.0
            elseif slab_axis == Int32(2)
                gy = 0.0
            elseif slab_axis == Int32(3)
                gz = 0.0
            end
            g2 = gx * gx + gy * gy + gz * gz
            g2 <= 1.0e-24 && break
            nx_p -= (ph / g2) * gx
            ny_p -= (ph / g2) * gy
            nz_p -= (ph / g2) * gz
            nx_p = wrap_periodic_coord(nx_p, domain.xmin, domain.xmax, domain.periodic_x)
            ny_p = wrap_periodic_coord(ny_p, domain.ymin, domain.ymax, domain.periodic_y)
            nz_p = wrap_periodic_coord(nz_p, domain.zmin, domain.zmax, domain.periodic_z)
            nx_p, ny_p, nz_p = _lock_point_to_slab(nx_p, ny_p, nz_p, slab_axis, slab_mid)
        end

        tol = 1.0e-5 * max(dti, 1.0e-6)
        if _point_within_domain_bounds_tol(domain, nx_p, ny_p, nz_p, tol)
            out_x[i] = nx_p
            out_y[i] = ny_p
            out_z[i] = nz_p
        else
            out_x[i] = xi
            out_y[i] = yi
            out_z[i] = zi
        end
    end
end

@kernel function evaluate_surface_normals_and_dt_kernel!(
    nx_out,
    ny_out,
    nz_out,
    rw_out,
    dt_out,
    @Const(sx),
    @Const(sy),
    @Const(sz),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    dn_first::Float64,
    dt_target::Float64,
    ar_max::Float64,
    slab_axis::Int32,
)
    i = Int32(@index(Global))
    @inbounds begin
        _, gx, gy, gz, rw = eval_wall_distance_and_curvature(domain, sdf, sx[i], sy[i], sz[i], dn_first)
        if slab_axis == Int32(1)
            gx = 0.0
        elseif slab_axis == Int32(2)
            gy = 0.0
        elseif slab_axis == Int32(3)
            gz = 0.0
        end
        gn = sqrt(gx * gx + gy * gy + gz * gz)
        if gn > 1.0e-20
            inv_gn = 1.0 / gn
            nx_out[i] = gx * inv_gn
            ny_out[i] = gy * inv_gn
            nz_out[i] = gz * inv_gn
        else
            nx_out[i] = 0.0
            ny_out[i] = 1.0
            nz_out[i] = 0.0
        end
        rw_out[i] = rw
        dt_out[i] = guarded_tangential_spacing(dn_first, dt_target, rw, ar_max)
    end
end

"""
    seed_sdf_isosurface_poisson(backend, sdf, domain, config; axial_bounds=nothing, search_bounds=nothing, min_spacing_factor=0.72) -> NamedTuple

Geometry-agnostic iso-surface Poisson-disk seeder that works for any
`AbstractFluidSDF` (including `SphereObstacleSDF`, `CylinderObstacleSDF`,
`CylinderDuctSDF`, `CapsuleObstacleSDF`, `StadiumObstacleSDF`,
`RoundedPlateObstacleSDF`, `RigidBodySDF`, `CompositeSDF`, and custom
`AbstractFluidSDF` subtypes) as well as planar `FACE_SOLID_WALL` domain faces
and portals.

Uses coarse-to-fine narrow-band iso-surface projection onto `phi = 0`, enforces
the curvature sagitta guard `dt <= sqrt(4 * R_w * dn_first)` and aspect-ratio
cap `dt <= ar_max * dn_first`, filters samples on-device via world-fixed Morton
Poisson-disk filtering, and applies optional tangential surface relaxation.

Returns a device-resident NamedTuple `(x, y, z, nx, ny, nz, rw, dt, slab_axis)`.
"""
function seed_sdf_isosurface_poisson(
    backend,
    sdf::AbstractFluidSDF,
    domain::AbstractDomain,
    config::WallLayerConfig;
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}} = nothing,
    search_bounds::Union{Nothing, NTuple{6, Float64}} = nothing,
    min_spacing_factor::Float64 = 0.72,
)
    slab_axis = _detect_bootstrap_slab_axis(domain, config.dt_target)
    slab_mid = _slab_midpoint_for_axis(domain, slab_axis)

    sx = Float64[]; sy = Float64[]; sz = Float64[]
    snx = Float64[]; sny = Float64[]; snz = Float64[]
    srw = Float64[]; sdt = Float64[]

    leaf_boxes = Tuple{AbstractFluidSDF, NTuple{6, Float64}}[]
    _collect_sdf_leaf_boxes!(leaf_boxes, sdf, domain, axial_bounds, search_bounds)
    for (comp_sdf, box) in leaf_boxes
        _scan_sdf_component_isosurface!(
            sx, sy, sz, snx, sny, snz, srw, sdt,
            comp_sdf, sdf, box, domain,
            config.dn_first, config.dt_target, config.ar_max, slab_axis, slab_mid,
        )
    end

    if config.seed_domain_walls
        _seed_domain_solid_wall_faces!(
            sx, sy, sz, snx, sny, snz, srw, sdt,
            domain, sdf,
            config.dn_first, config.dt_target, config.ar_max, slab_axis, slab_mid, search_bounds,
        )
    end

    n_raw = length(sx)
    n_raw > 0 || error("seed_sdf_isosurface_poisson produced zero surface candidates.")

    dx = to_device(backend, sx)
    dy = to_device(backend, sy)
    dz = to_device(backend, sz)
    dh = to_device(backend, sdt)

    wq = max(0.05 * config.dn_first, 1.0e-7)
    fx, fy, fz, fdt = morton_poisson_disk_filter(
        dx, dy, dz, dh, domain;
        min_spacing_factor = min_spacing_factor,
        world_quantum = wq,
    )
    n_surf = length(fx)
    n_surf > 0 || error("Morton Poisson-disk filtering left zero surface seeds.")

    if config.surface_relax_sweeps > Int32(0) && n_surf > 1
        lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
        ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
        lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0
        max_dt = Float64(maximum(fdt))
        search_r = 1.45 * max_dt
        tx = allocate_device(backend, Float64, n_surf)
        ty = allocate_device(backend, Float64, n_surf)
        tz = allocate_device(backend, Float64, n_surf)

        for _ in 1:Int(config.surface_relax_sweeps)
            grid = build_spatial_grid(backend, fx, fy, fz, domain; target_per_cell = 4.0)
            relax_surface_points_kernel!(backend)(
                tx, ty, tz,
                fx, fy, fz, fdt,
                grid.sorted_indices, grid.bucket_start, grid.bucket_end,
                grid.xmin, grid.ymin, grid.zmin,
                grid.inv_dx, grid.inv_dy, grid.inv_dz,
                grid.nx, grid.ny, grid.nz,
                lx, ly, lz,
                domain, sdf,
                search_r, slab_axis, slab_mid, 0.25;
                ndrange = n_surf,
            )
            fx, tx = tx, fx
            fy, ty = ty, fy
            fz, tz = tz, fz
        end
    end

    fnx = allocate_device(backend, Float64, n_surf)
    fny = allocate_device(backend, Float64, n_surf)
    fnz = allocate_device(backend, Float64, n_surf)
    frw = allocate_device(backend, Float64, n_surf)
    fdt_final = allocate_device(backend, Float64, n_surf)
    evaluate_surface_normals_and_dt_kernel!(backend)(
        fnx, fny, fnz, frw, fdt_final,
        fx, fy, fz,
        domain, sdf,
        config.dn_first, config.dt_target, config.ar_max, slab_axis;
        ndrange = n_surf,
    )

    return (
        x = fx,
        y = fy,
        z = fz,
        nx = fnx,
        ny = fny,
        nz = fnz,
        rw = frw,
        dt = fdt_final,
        slab_axis = slab_axis,
    )
end

@inline function _build_normal_layer_schedule(
    dn_first::Float64,
    dt_max::Float64,
    growth_rate::Float64,
    max_layers::Int,
    max_thickness::Float64;
    cap_dn::Bool = true,
)
    ys = Float64[]
    dns = Float64[]
    y_edge = 0.0
    dn = dn_first
    for _ in 1:max_layers
        y_mid = y_edge + 0.5 * dn
        if isfinite(max_thickness) && y_mid > max_thickness
            break
        end
        push!(ys, y_mid)
        push!(dns, dn)
        y_edge += dn
        dn_next = dn * (1.0 + growth_rate)
        dn = cap_dn ? min(dn_next, dt_max) : dn_next
    end
    return (ys, dns)
end

@kernel function count_column_layers_kernel!(
    col_counts,
    col_aniso_thick,
    col_outer_thick,
    @Const(sx),
    @Const(sy),
    @Const(sz),
    @Const(snx),
    @Const(sny),
    @Const(snz),
    @Const(sdt),
    @Const(sched_y),
    @Const(sched_dn),
    n_sched::Int32,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    outer_isotropic_layers::Int32,
    blend_layers::Int32,
    fill_core::Bool,
)
    k = Int32(@index(Global))
    @inbounds begin
        x0 = sx[k]; y0 = sy[k]; z0 = sz[k]
        nx = snx[k]; ny = sny[k]; nz = snz[k]
        dt_k = sdt[k]

        cnt = Int32(0)
        extra_used = Int32(0)
        reached_iso = false
        aniso_h = 0.0
        outer_h = 0.0
        blend_extra = Int32(0)

        for m in Int32(1):n_sched
            ym = sched_y[m]
            dnm = sched_dn[m]

            if reached_iso && !fill_core
                if extra_used >= outer_isotropic_layers
                    break
                end
                extra_used += Int32(1)
            end

            px = wrap_periodic_coord(x0 + ym * nx, domain.xmin, domain.xmax, domain.periodic_x)
            py = wrap_periodic_coord(y0 + ym * ny, domain.ymin, domain.ymax, domain.periodic_y)
            pz = wrap_periodic_coord(z0 + ym * nz, domain.zmin, domain.zmax, domain.periodic_z)

            point_inside_domain_and_sdf(domain, sdf, px, py, pz) || break
            phi_t, gx_t, gy_t, gz_t, _ = eval_wall_distance_and_curvature(domain, sdf, px, py, pz, dnm)
            if !isfinite(phi_t) || phi_t < 0.88 * ym
                break
            end
            align = gx_t * nx + gy_t * ny + gz_t * nz
            if align < 0.5
                break
            end

            cnt += Int32(1)
            if dnm < 0.92 * dt_k
                aniso_h = ym + 0.5 * dnm
                outer_h = aniso_h
            else
                if !reached_iso
                    reached_iso = true
                    if aniso_h == 0.0
                        aniso_h = ym + 0.5 * dnm
                    end
                    outer_h = ym + 0.5 * dnm
                elseif blend_extra < blend_layers
                    blend_extra += Int32(1)
                    outer_h = ym + 0.5 * dnm
                end
            end
        end

        col_counts[k] = cnt
        col_aniso_thick[k] = aniso_h
        col_outer_thick[k] = max(outer_h, aniso_h + Float64(max(blend_layers, Int32(1))) * dt_k)
    end
end

@kernel function extrude_column_layers_kernel!(
    gen_x,
    gen_y,
    gen_z,
    cell_h,
    is_wall_layer,
    layer_index,
    column_id,
    wall_dn,
    wall_dt,
    wall_phi_target,
    @Const(col_offsets),
    @Const(col_counts),
    @Const(sx),
    @Const(sy),
    @Const(sz),
    @Const(snx),
    @Const(sny),
    @Const(snz),
    @Const(srw),
    @Const(sdt),
    @Const(sched_y),
    @Const(sched_dn),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
)
    k = Int32(@index(Global))
    @inbounds begin
        cnt = col_counts[k]
        cnt <= Int32(0) && return
        base = col_offsets[k] - cnt
        x0 = sx[k]; y0 = sy[k]; z0 = sz[k]
        nx = snx[k]; ny = sny[k]; nz = snz[k]
        rw_k = srw[k]
        dt_k = sdt[k]

        if abs(nx) < 0.9
            tx, ty, tz = 0.0, -nz, ny
        else
            tx, ty, tz = -nz, 0.0, nx
        end
        inv_t = 1.0 / max(sqrt(tx * tx + ty * ty + tz * tz), 1.0e-30)
        tx *= inv_t; ty *= inv_t; tz *= inv_t

        is_convex = false
        if isfinite(rw_k) && rw_k > 0.0
            probe_y = sched_y[Int32(1)]
            probe_t = 0.1 * dt_k
            phi_s, _, _, _ = eval_sdf(
                sdf,
                x0 + probe_y * nx + probe_t * tx,
                y0 + probe_y * ny + probe_t * ty,
                z0 + probe_y * nz + probe_t * tz,
            )
            is_convex = isfinite(phi_s) && phi_s > probe_y
        end

        for m in Int32(1):cnt
            idx = base + m
            ym = sched_y[m]
            dnm = sched_dn[m]
            px = wrap_periodic_coord(x0 + ym * nx, domain.xmin, domain.xmax, domain.periodic_x)
            py = wrap_periodic_coord(y0 + ym * ny, domain.ymin, domain.ymax, domain.periodic_y)
            pz = wrap_periodic_coord(z0 + ym * nz, domain.zmin, domain.zmax, domain.periodic_z)

            dt_at_m = if isfinite(rw_k) && rw_k > 0.0
                if is_convex
                    dt_k * (1.0 + ym / rw_k)
                else
                    max(dt_k * max(1.0 - ym / rw_k, 0.25), dnm)
                end
            else
                dt_k
            end
            is_aniso = dnm < 0.92 * dt_k

            gen_x[idx] = px
            gen_y[idx] = py
            gen_z[idx] = pz
            cell_h[idx] = is_aniso ? min(dnm, dt_k) : max(dnm, dt_at_m)
            is_wall_layer[idx] = is_aniso ? Int32(1) : Int32(0)
            layer_index[idx] = m
            column_id[idx] = k
            wall_dn[idx] = min(dnm, dt_k)
            wall_dt[idx] = dt_at_m
            wall_phi_target[idx] = ym
        end
    end
end

@kernel function filter_cross_column_collisions_kernel!(
    keep_mask,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(wall_dn),
    @Const(column_id),
    @Const(layer_index),
    @Const(sorted_indices),
    @Const(bucket_start),
    @Const(bucket_end),
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    periodic_x::Bool,
    periodic_y::Bool,
    periodic_z::Bool,
    max_search_r::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        xi = gen_x[i]; yi = gen_y[i]; zi = gen_z[i]
        dni = wall_dn[i]
        ci = column_id[i]
        li = layer_index[i]

        bx = grid_bucket_coord(xi, gxmin, ginv_dx, gnx, periodic_x)
        by = grid_bucket_coord(yi, gymin, ginv_dy, gny, periodic_y)
        bz = grid_bucket_coord(zi, gzmin, ginv_dz, gnz, periodic_z)

        rx = Int32(ceil(Int, max_search_r * ginv_dx))
        ry = Int32(ceil(Int, max_search_r * ginv_dy))
        rz = Int32(ceil(Int, max_search_r * ginv_dz))

        dx_lo = periodic_x ? max(-rx, -gnx) : max(-rx, -bx)
        dx_hi = periodic_x ? min(rx, gnx) : min(rx, gnx - Int32(1) - bx)
        dy_lo = periodic_y ? max(-ry, -gny) : max(-ry, -by)
        dy_hi = periodic_y ? min(ry, gny) : min(ry, gny - Int32(1) - by)
        dz_lo = periodic_z ? max(-rz, -gnz) : max(-rz, -bz)
        dz_hi = periodic_z ? min(rz, gnz) : min(rz, gnz - Int32(1) - bz)

        for dz in dz_lo:dz_hi
            vz = bz + dz
            wz = periodic_z ? mod(vz, gnz) : vz
            for dy in dy_lo:dy_hi
                vy = by + dy
                wy = periodic_y ? mod(vy, gny) : vy
                for dx in dx_lo:dx_hi
                    vx = bx + dx
                    wx = periodic_x ? mod(vx, gnx) : vx
                    b = flat_bucket_index(wx, wy, wz, gnx, gny)
                    bs = bucket_start[b]
                    be = bucket_end[b]
                    bs <= Int32(0) && continue
                    for s in bs:be
                        j = sorted_indices[s]
                        j == i && continue
                        column_id[j] == ci && continue
                        ddx = minimum_image_delta(gen_x[j] - xi, lx, periodic_x)
                        ddy = minimum_image_delta(gen_y[j] - yi, ly, periodic_y)
                        ddz = minimum_image_delta(gen_z[j] - zi, lz, periodic_z)
                        r2 = ddx * ddx + ddy * ddy + ddz * ddz
                        r_min = 0.45 * min(dni, wall_dn[j])
                        if r2 < r_min * r_min
                            lj = layer_index[j]
                            if lj < li || (lj == li && j < i)
                                keep_mask[i] = Int32(0)
                                return
                            end
                        end
                    end
                end
            end
        end
        keep_mask[i] = Int32(1)
    end
end

@kernel function tangential_lloyd_relax_step_kernel!(
    gen_x,
    gen_y,
    gen_z,
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(radius_ref),
    use_radius_sq::Bool,
    @Const(volume),
    @Const(is_wall_layer),
    @Const(wall_phi_target),
    @Const(wall_dt),
    has_wall_state::Bool,
    @Const(h_target),
    has_metric::Bool,
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_dist),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    rigid_thickness::Float64,
    blend_outer_thickness::Float64,
    beta::Float64,
    metric_weight::Float64,
    max_step_fraction::Float64,
    preserve_iso_phi::Bool,
    slab_axis::Int32,
    slab_mid::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        volume[i] <= 0.0 && return
        gx = gen_x[i]
        gy = gen_y[i]
        gz = gen_z[i]

        phi_i, nwx, nwy, nwz, _ = eval_wall_distance_and_curvature(domain, sdf, gx, gy, gz)

        w_tan = 0.0
        if has_wall_state && is_wall_layer[i] == Int32(1)
            w_tan = 1.0
        elseif isfinite(phi_i) && blend_outer_thickness > rigid_thickness
            w_tan = 1.0 - smoothstep01((phi_i - rigid_thickness) / (blend_outer_thickness - rigid_thickness))
        elseif isfinite(phi_i) && rigid_thickness > 0.0 && phi_i <= rigid_thickness
            w_tan = 1.0
        end

        dx_m = 0.0; dy_m = 0.0; dz_m = 0.0
        if has_metric
            dx_m, dy_m, dz_m = compute_cell_metric_drift(
                i, h_target,
                cell_face_offsets, cell_face_ids, cell_face_sign,
                face_owner, face_neighbor, face_tag,
                face_area, face_nx, face_ny, face_nz, face_dist,
                metric_weight,
            )
        end

        dx = beta * ((centroid_x[i] - gx) + dx_m)
        dy = beta * ((centroid_y[i] - gy) + dy_m)
        dz = beta * ((centroid_z[i] - gz) + dz_m)

        if w_tan > 0.0 && isfinite(phi_i)
            dn_dot = dx * nwx + dy * nwy + dz * nwz
            dx -= w_tan * dn_dot * nwx
            dy -= w_tan * dn_dot * nwy
            dz -= w_tan * dn_dot * nwz
        end

        if slab_axis == Int32(1)
            dx = 0.0
        elseif slab_axis == Int32(2)
            dy = 0.0
        elseif slab_axis == Int32(3)
            dz = 0.0
        end

        r_cap = if has_wall_state && w_tan > 0.99 && wall_dt[i] > 0.0
            0.5 * wall_dt[i]
        elseif use_radius_sq
            sqrt(max(radius_ref[i], 0.0))
        else
            radius_ref[i]
        end

        step_sq = dx * dx + dy * dy + dz * dz
        max_step = max_step_fraction * r_cap
        if max_step > 0.0 && step_sq > max_step * max_step
            sc = max_step / sqrt(step_sq)
            dx *= sc; dy *= sc; dz *= sc
        end

        phi_lock = (has_wall_state && wall_phi_target[i] > 0.0) ? wall_phi_target[i] : phi_i
        do_lock = preserve_iso_phi && w_tan > 0.99 && isfinite(phi_lock) && phi_lock > 0.0

        factor = 1.0
        for _ in Int32(1):Int32(8)
            nx_p = wrap_periodic_coord(gx + factor * dx, domain.xmin, domain.xmax, domain.periodic_x)
            ny_p = wrap_periodic_coord(gy + factor * dy, domain.ymin, domain.ymax, domain.periodic_y)
            nz_p = wrap_periodic_coord(gz + factor * dz, domain.zmin, domain.zmax, domain.periodic_z)
            nx_p, ny_p, nz_p = _lock_point_to_slab(nx_p, ny_p, nz_p, slab_axis, slab_mid)
            if do_lock
                for _ in Int32(1):Int32(3)
                    ph_c, gxc, gyc, gzc, _ = eval_wall_distance_and_curvature(domain, sdf, nx_p, ny_p, nz_p)
                    if !isfinite(ph_c)
                        break
                    end
                    if slab_axis == Int32(1)
                        gxc = 0.0
                    elseif slab_axis == Int32(2)
                        gyc = 0.0
                    elseif slab_axis == Int32(3)
                        gzc = 0.0
                    end
                    g2 = gxc * gxc + gyc * gyc + gzc * gzc
                    g2 <= 1.0e-24 && break
                    err_phi = ph_c - phi_lock
                    nx_p -= (err_phi / g2) * gxc
                    ny_p -= (err_phi / g2) * gyc
                    nz_p -= (err_phi / g2) * gzc
                    nx_p = wrap_periodic_coord(nx_p, domain.xmin, domain.xmax, domain.periodic_x)
                    ny_p = wrap_periodic_coord(ny_p, domain.ymin, domain.ymax, domain.periodic_y)
                    nz_p = wrap_periodic_coord(nz_p, domain.zmin, domain.zmax, domain.periodic_z)
                    nx_p, ny_p, nz_p = _lock_point_to_slab(nx_p, ny_p, nz_p, slab_axis, slab_mid)
                end
            end
            if point_inside_domain_and_sdf(domain, sdf, nx_p, ny_p, nz_p)
                gen_x[i] = nx_p
                gen_y[i] = ny_p
                gen_z[i] = nz_p
                return
            end
            factor *= 0.5
        end
    end
end

"""
    tangential_lloyd_relax_step!(gen_x, gen_y, gen_z, metrics, domain, sdf; wall_state=nothing, rigid_thickness=0.0, blend_outer_thickness=0.0, beta=0.35, max_step_fraction=0.25, preserve_iso_phi=true, graph=nothing, face_dist=nothing, h_target=nothing, metric_weight=0.0)

Advance generators in-place on-device using tangential-only Lloyd relaxation
`(I - n_w n_w^T)` inside anisotropic wall layers (smoothly blending to full 3D
centroid + metric-weighted Lloyd outside the wall stack) while locking curved
wall-layer generators onto their exact iso-SDF normal heights `phi = y_m`.
"""
function tangential_lloyd_relax_step!(
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    metrics::PolyhedronMetrics,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF;
    wall_state::Union{Nothing, WallLayerState} = nothing,
    rigid_thickness::Float64 = (wall_state === nothing ? 0.0 : wall_state.rigid_thickness),
    blend_outer_thickness::Float64 = (wall_state === nothing ? 0.0 : wall_state.blend_outer_thickness),
    beta::Float64 = 0.35,
    max_step_fraction::Float64 = 0.25,
    preserve_iso_phi::Bool = true,
    graph::Union{Nothing, FaceGraph} = nothing,
    face_dist::Union{Nothing, AbstractVector{Float64}} = nothing,
    h_target::Union{Nothing, AbstractVector{Float64}} = nothing,
    metric_weight::Float64 = 0.0,
)
    n_cells = Int(metrics.n_cells)
    n_cells == 0 && return nothing
    backend = KernelAbstractions.get_backend(gen_x)
    _, _, slab_axis = detect_mesh_dimension(gen_x, gen_y, gen_z, domain)
    slab_mid = _slab_midpoint_for_axis(domain, slab_axis)

    has_ws = wall_state !== nothing && length(wall_state.is_wall_layer) == n_cells
    iwl_arr = has_ws ? wall_state.is_wall_layer : zeros_device(backend, Int32, 1)
    phi_arr = has_ws ? wall_state.wall_phi_target : metrics.volume
    wdt_arr = has_ws ? wall_state.wall_dt : metrics.volume

    has_metric = (h_target !== nothing) && (graph !== nothing) && (face_dist !== nothing) && (metric_weight != 0.0)
    ht_arr = has_metric ? h_target : metrics.volume
    fd_arr = has_metric ? face_dist : metrics.volume
    cfo = has_metric ? graph.cell_face_offsets : zeros_device(backend, Int32, 1)
    cfi = has_metric ? graph.cell_face_ids : zeros_device(backend, Int32, 1)
    cfs = has_metric ? graph.cell_face_sign : zeros_device(backend, Int8, 1)
    fo = has_metric ? graph.face_owner : zeros_device(backend, Int32, 1)
    fn = has_metric ? graph.face_neighbor : zeros_device(backend, Int32, 1)
    ft = has_metric ? graph.face_tag : zeros_device(backend, UInt8, 1)
    fa = has_metric ? graph.face_area : metrics.volume
    fnx = has_metric ? graph.face_nx : metrics.volume
    fny = has_metric ? graph.face_ny : metrics.volume
    fnz = has_metric ? graph.face_nz : metrics.volume

    tangential_lloyd_relax_step_kernel!(backend)(
        gen_x, gen_y, gen_z,
        metrics.centroid_x, metrics.centroid_y, metrics.centroid_z,
        metrics.max_radius_sq, true, metrics.volume,
        iwl_arr, phi_arr, wdt_arr, has_ws,
        ht_arr, has_metric,
        cfo, cfi, cfs, fo, fn, ft, fa, fnx, fny, fnz, fd_arr,
        domain, sdf,
        rigid_thickness, blend_outer_thickness,
        beta, metric_weight, max_step_fraction,
        preserve_iso_phi, slab_axis, slab_mid;
        ndrange = n_cells,
    )
    return nothing
end

"""
    bootstrap_anisotropic_wall_layers(backend, sdf, domain, wall_cfg; active_cfg=nothing, axial_bounds=nothing, search_bounds=nothing, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (ActiveSetState, WallLayerState)

Bootstrap a geometry-agnostic anisotropic prismatic Voronoi wall-layer mesh around
any `AbstractFluidSDF` and/or `FACE_SOLID_WALL` domain boundaries by:
1. Seeding a curvature-guarded Poisson-disk footprint on `phi = 0`,
2. Extruding column-aligned generators along `grad(phi)` with shared geometric
   normal growth until `dn_m approx dt_k` (and optional outer isotropic layers
   or core filling),
3. Filtering only cross-column concave collisions while preserving high-AR
   within-column layering,
4. Performing tangential-only Lloyd regularization locked onto each layer's
   iso-SDF height `phi = y_m`, and populating virtual ambient frontier sites on
   unbounded domains.
"""
function bootstrap_anisotropic_wall_layers(
    backend,
    sdf::AbstractFluidSDF,
    domain::AbstractDomain,
    wall_cfg::WallLayerConfig;
    active_cfg::Union{Nothing, ActiveSetConfig} = nothing,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}} = nothing,
    search_bounds::Union{Nothing, NTuple{6, Float64}} = nothing,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    surf = seed_sdf_isosurface_poisson(
        backend, sdf, domain, wall_cfg;
        axial_bounds = axial_bounds,
        search_bounds = search_bounds,
    )
    n_cols = length(surf.x)
    dt_global_max = Float64(maximum(surf.dt))
    sched_y_h, sched_dn_h = _build_normal_layer_schedule(
        wall_cfg.dn_first,
        dt_global_max,
        wall_cfg.growth_rate,
        Int(wall_cfg.max_layers),
        wall_cfg.max_thickness;
        cap_dn = wall_cfg.fill_core,
    )
    n_sched = length(sched_y_h)
    n_sched > 0 || error("Normal layer schedule is empty.")

    sched_y = to_device(backend, sched_y_h)
    sched_dn = to_device(backend, sched_dn_h)

    col_counts = zeros_device(backend, Int32, n_cols)
    col_aniso_thick = zeros_device(backend, Float64, n_cols)
    col_outer_thick = zeros_device(backend, Float64, n_cols)
    count_column_layers_kernel!(backend)(
        col_counts, col_aniso_thick, col_outer_thick,
        surf.x, surf.y, surf.z,
        surf.nx, surf.ny, surf.nz, surf.dt,
        sched_y, sched_dn, Int32(n_sched),
        domain, sdf,
        wall_cfg.outer_isotropic_layers,
        wall_cfg.blend_layers,
        wall_cfg.fill_core;
        ndrange = n_cols,
    )

    col_offsets = cumsum(col_counts)
    n_raw = Int(sum(col_counts))
    n_raw > 0 || error("Column extrusion produced zero valid fluid generators.")

    rigid_thick = Float64(maximum(col_aniso_thick))
    blend_outer = max(Float64(maximum(col_outer_thick)), rigid_thick + 2.0 * dt_global_max)

    gx_raw = allocate_device(backend, Float64, n_raw)
    gy_raw = allocate_device(backend, Float64, n_raw)
    gz_raw = allocate_device(backend, Float64, n_raw)
    ch_raw = allocate_device(backend, Float64, n_raw)
    iwl_raw = allocate_device(backend, Int32, n_raw)
    lidx_raw = allocate_device(backend, Int32, n_raw)
    cid_raw = allocate_device(backend, Int32, n_raw)
    wdn_raw = allocate_device(backend, Float64, n_raw)
    wdt_raw = allocate_device(backend, Float64, n_raw)
    wphi_raw = allocate_device(backend, Float64, n_raw)

    extrude_column_layers_kernel!(backend)(
        gx_raw, gy_raw, gz_raw, ch_raw,
        iwl_raw, lidx_raw, cid_raw, wdn_raw, wdt_raw, wphi_raw,
        col_offsets, col_counts,
        surf.x, surf.y, surf.z,
        surf.nx, surf.ny, surf.nz, surf.rw, surf.dt,
        sched_y, sched_dn,
        domain, sdf;
        ndrange = n_cols,
    )

    lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
    ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
    lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0
    grid_col = build_spatial_grid(backend, gx_raw, gy_raw, gz_raw, domain; target_per_cell = 4.0)
    keep_mask = zeros_device(backend, Int32, n_raw)
    max_dn_cur = Float64(maximum(wdn_raw))
    filter_cross_column_collisions_kernel!(backend)(
        keep_mask,
        gx_raw, gy_raw, gz_raw, wdn_raw, cid_raw, lidx_raw,
        grid_col.sorted_indices, grid_col.bucket_start, grid_col.bucket_end,
        grid_col.xmin, grid_col.ymin, grid_col.zmin,
        grid_col.inv_dx, grid_col.inv_dy, grid_col.inv_dz,
        grid_col.nx, grid_col.ny, grid_col.nz,
        lx, ly, lz,
        domain.periodic_x, domain.periodic_y, domain.periodic_z,
        0.5 * max_dn_cur;
        ndrange = n_raw,
    )

    pref = cumsum(keep_mask)
    n_cells = Int(sum(keep_mask))
    n_cells > 0 || error("Cross-column collision filtering removed all generators.")

    gx = allocate_device(backend, Float64, n_cells)
    gy = allocate_device(backend, Float64, n_cells)
    gz = allocate_device(backend, Float64, n_cells)
    ch = allocate_device(backend, Float64, n_cells)
    iwl = allocate_device(backend, Int32, n_cells)
    lidx = allocate_device(backend, Int32, n_cells)
    cid = allocate_device(backend, Int32, n_cells)
    wdn = allocate_device(backend, Float64, n_cells)
    wdt = allocate_device(backend, Float64, n_cells)
    wphi = allocate_device(backend, Float64, n_cells)

    compact_by_mask_4f_kernel!(backend)(gx, gy, gz, ch, gx_raw, gy_raw, gz_raw, ch_raw, keep_mask, pref; ndrange = n_raw)
    compact_by_mask_i32_kernel!(backend)(iwl, iwl_raw, keep_mask, pref; ndrange = n_raw)
    compact_by_mask_i32_kernel!(backend)(lidx, lidx_raw, keep_mask, pref; ndrange = n_raw)
    compact_by_mask_i32_kernel!(backend)(cid, cid_raw, keep_mask, pref; ndrange = n_raw)
    compact_by_mask_f_kernel!(backend)(wdn, wdn_raw, keep_mask, pref; ndrange = n_raw)
    compact_by_mask_f_kernel!(backend)(wdt, wdt_raw, keep_mask, pref; ndrange = n_raw)
    compact_by_mask_f_kernel!(backend)(wphi, wphi_raw, keep_mask, pref; ndrange = n_raw)

    ids = allocate_device(backend, UInt64, n_cells)
    fill_sequential_ids_kernel!(backend)(ids, UInt64(1); ndrange = n_cells)
    qsteps = zeros_device(backend, Int32, n_cells)

    active = ActiveSetState(
        gx, gy, gz, ch, ids, qsteps,
        UInt64(n_cells + 1),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
    )
    wall_state = WallLayerState{typeof(gx), typeof(iwl)}(
        iwl, lidx, cid, wdn, wdt, wphi,
        rigid_thick, blend_outer, Int32(n_cols),
    )

    h_max_ext = max(dt_global_max, Float64(maximum(ch)))
    acfg = active_cfg === nothing ? ActiveSetConfig(
        h0 = wall_cfg.dn_first,
        growth_rate = wall_cfg.growth_rate,
        h_max = max(h_max_ext, wall_cfg.dn_first),
        collar_layers = max(1, Int(wall_cfg.outer_isotropic_layers)),
        lloyd_sweeps = 0,
    ) : active_cfg

    if has_unbounded_axis(domain)
        update_virtual_ambient_sites!(active, domain, sdf, acfg)
    end

    if wall_cfg.lloyd_sweeps > Int32(0) && n_cells > 0
        ws = PolyhedronWorkspace(backend, n_cells; max_planes = max_planes, max_vertices = max_vertices)
        metrics = PolyhedronMetrics(backend, n_cells; max_planes = max_planes)
        status = zeros_device(backend, Int32, n_cells)
        h_max_cur = max(dt_global_max, Float64(maximum(active.cell_h)))
        r_init = max(12.0 * h_max_cur, 1.0)
        mband = max(3.5 * wall_cfg.dn_first, 1.5 * h_max_cur)

        for _ in 1:Int(wall_cfg.lloyd_sweeps)
            build_voronoi_cells!(
                ws, metrics, status,
                active.gen_x, active.gen_y, active.gen_z, domain;
                sdf = sdf,
                mirror_band = mband,
                ambient_x = active.amb_x,
                ambient_y = active.amb_y,
                ambient_z = active.amb_z,
                init_radius = r_init,
            )
            Int(maximum(abs.(status))) == 0 || error("Anisotropic wall-layer Lloyd Voronoi build failed.")
            tangential_lloyd_relax_step!(
                active.gen_x, active.gen_y, active.gen_z, metrics, domain, sdf;
                wall_state = wall_state,
                beta = wall_cfg.lloyd_beta,
                max_step_fraction = 0.20,
                preserve_iso_phi = true,
            )
            if has_unbounded_axis(domain)
                update_virtual_ambient_sites!(active, domain, sdf, acfg)
            end
        end
    end

    return (active, wall_state)
end

@kernel function compute_wall_layer_generator_velocity_kernel!(
    ugen_x,
    ugen_y,
    ugen_z,
    @Const(ufluid_x),
    @Const(ufluid_y),
    @Const(ufluid_z),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(volume),
    @Const(is_wall_layer),
    @Const(wall_dt),
    has_wall_state::Bool,
    @Const(h_target),
    has_metric::Bool,
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_dist),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    dt::Float64,
    cx::Float64,
    cy::Float64,
    cz::Float64,
    vx::Float64,
    vy::Float64,
    vz::Float64,
    dq::Quaternion64,
    rigid_thickness::Float64,
    blend_outer_thickness::Float64,
    beta_outer::Float64,
    beta_wall_tangential::Float64,
    metric_weight::Float64,
    max_step_fraction::Float64,
    slab_axis::Int32,
)
    i = Int32(@index(Global))
    @inbounds begin
        vi = volume[i]
        if vi <= 0.0
            ugen_x[i] = ufluid_x[i]
            ugen_y[i] = ufluid_y[i]
            ugen_z[i] = ufluid_z[i]
            return
        end

        gx = gen_x[i]
        gy = gen_y[i]
        gz = gen_z[i]

        phi_i, nwx, nwy, nwz, _ = eval_wall_distance_and_curvature(domain, sdf, gx, gy, gz)

        w_rigid = 0.0
        if has_wall_state && is_wall_layer[i] == Int32(1)
            w_rigid = 1.0
        elseif isfinite(phi_i) && blend_outer_thickness > rigid_thickness
            w_rigid = 1.0 - smoothstep01((phi_i - rigid_thickness) / (blend_outer_thickness - rigid_thickness))
        elseif isfinite(phi_i) && rigid_thickness > 0.0 && phi_i <= rigid_thickness
            w_rigid = 1.0
        end

        inv_dt = 1.0 / dt
        rx = gx - cx
        ry = gy - cy
        rz = gz - cz
        rrx, rry, rrz = quat_rotate_vec(dq, rx, ry, rz)
        urig_x = ((cx + vx * dt + rrx) - gx) * inv_dt
        urig_y = ((cy + vy * dt + rry) - gy) * inv_dt
        urig_z = ((cz + vz * dt + rrz) - gz) * inv_dt

        dx_c = centroid_x[i] - gx
        dy_c = centroid_y[i] - gy
        dz_c = centroid_z[i] - gz

        dx_m = 0.0; dy_m = 0.0; dz_m = 0.0
        if has_metric
            dx_m, dy_m, dz_m = compute_cell_metric_drift(
                i, h_target,
                cell_face_offsets, cell_face_ids, cell_face_sign,
                face_owner, face_neighbor, face_tag,
                face_area, face_nx, face_ny, face_nz, face_dist,
                metric_weight,
            )
        end

        r_cap = compute_cell_graph_radius(
            i, vi,
            cell_face_offsets, cell_face_ids, cell_face_sign,
            face_owner, face_neighbor, face_tag, face_dist,
        )
        max_step = max_step_fraction * r_cap

        dx_out = beta_outer * (dx_c + dx_m)
        dy_out = beta_outer * (dy_c + dy_m)
        dz_out = beta_outer * (dz_c + dz_m)

        s_f = cell_face_offsets[i]
        e_f = cell_face_offsets[i + Int32(1)] - Int32(1)
        onx = 0.0; ony = 0.0; onz = 0.0
        has_open = false
        for idx in s_f:e_f
            f = cell_face_ids[idx]
            if face_tag[f] == FACE_OPEN
                af = face_area[f]
                sgn = Float64(cell_face_sign[idx])
                onx += af * sgn * face_nx[f]
                ony += af * sgn * face_ny[f]
                onz += af * sgn * face_nz[f]
                has_open = true
            end
        end
        if has_open
            on_mag = sqrt(onx * onx + ony * ony + onz * onz)
            if on_mag > 1.0e-30
                inv_on = 1.0 / on_mag
                onx *= inv_on; ony *= inv_on; onz *= inv_on
                open_proj = dx_out * onx + dy_out * ony + dz_out * onz
                if open_proj > 0.0
                    dx_out -= open_proj * onx
                    dy_out -= open_proj * ony
                    dz_out -= open_proj * onz
                end
            end
        end

        step_out_sq = dx_out * dx_out + dy_out * dy_out + dz_out * dz_out
        if max_step > 0.0 && step_out_sq > max_step * max_step
            sc = max_step / sqrt(step_out_sq)
            dx_out *= sc; dy_out *= sc; dz_out *= sc
        end

        dx_tan = beta_wall_tangential * dx_c
        dy_tan = beta_wall_tangential * dy_c
        dz_tan = beta_wall_tangential * dz_c
        if isfinite(phi_i)
            dn_dot = dx_tan * nwx + dy_tan * nwy + dz_tan * nwz
            dx_tan -= dn_dot * nwx
            dy_tan -= dn_dot * nwy
            dz_tan -= dn_dot * nwz
        end
        r_tan_cap = (has_wall_state && wall_dt[i] > 0.0) ? (0.5 * wall_dt[i]) : r_cap
        max_tan = max_step_fraction * r_tan_cap
        step_tan_sq = dx_tan * dx_tan + dy_tan * dy_tan + dz_tan * dz_tan
        if max_tan > 0.0 && step_tan_sq > max_tan * max_tan
            sc = max_tan / sqrt(step_tan_sq)
            dx_tan *= sc; dy_tan *= sc; dz_tan *= sc
        end

        uwall_x = urig_x + dx_tan * inv_dt
        uwall_y = urig_y + dy_tan * inv_dt
        uwall_z = urig_z + dz_tan * inv_dt

        uout_x = ufluid_x[i] + dx_out * inv_dt
        uout_y = ufluid_y[i] + dy_out * inv_dt
        uout_z = ufluid_z[i] + dz_out * inv_dt

        ux = w_rigid * uwall_x + (1.0 - w_rigid) * uout_x
        uy = w_rigid * uwall_y + (1.0 - w_rigid) * uout_y
        uz = w_rigid * uwall_z + (1.0 - w_rigid) * uout_z

        if slab_axis == Int32(1)
            ux = 0.0
        elseif slab_axis == Int32(2)
            uy = 0.0
        elseif slab_axis == Int32(3)
            uz = 0.0
        end

        ugen_x[i] = ux
        ugen_y[i] = uy
        ugen_z[i] = uz
    end
end

"""
    compute_wall_layer_generator_velocity!(ugen_x, ugen_y, ugen_z, ufluid_x, ufluid_y, ufluid_z, gen_x, gen_y, gen_z, step, dt, domain, sdf; wall_state=nothing, rigid_thickness=..., blend_outer_thickness=..., body_center=(0,0,0), body_vel=(0,0,0), body_omega=(0,0,0), rigid_body=nothing, h_target=nothing, beta_outer=0.35, beta_wall_tangential=0.15, metric_weight=0.5, max_step_fraction=0.25)

Compute on-device generator velocities combining exact finite-step body-rigid
advection (`quat_exp_step`, zero centrifugal drift) plus tangential-only Lloyd
relaxation inside anisotropic wall layers, smoothly blended via `smoothstep01`
into full quasi-Lagrangian + metric-weighted Lloyd motion in the outer flow.
"""
function compute_wall_layer_generator_velocity!(
    ugen_x::AbstractVector{Float64},
    ugen_y::AbstractVector{Float64},
    ugen_z::AbstractVector{Float64},
    ufluid_x::AbstractVector{Float64},
    ufluid_y::AbstractVector{Float64},
    ufluid_z::AbstractVector{Float64},
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    step::MovingVoronoiStep,
    dt::Float64,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF;
    wall_state::Union{Nothing, WallLayerState} = nothing,
    rigid_thickness::Float64 = (wall_state === nothing ? 0.0 : wall_state.rigid_thickness),
    blend_outer_thickness::Float64 = (wall_state === nothing ? 0.0 : wall_state.blend_outer_thickness),
    body_center::NTuple{3, Real} = (0.0, 0.0, 0.0),
    body_vel::NTuple{3, Real} = (0.0, 0.0, 0.0),
    body_omega::NTuple{3, Real} = (0.0, 0.0, 0.0),
    rigid_body::Union{Nothing, RigidBody6DOF} = nothing,
    h_target::Union{Nothing, AbstractVector{Float64}} = nothing,
    beta_outer::Float64 = 0.35,
    beta_wall_tangential::Float64 = 0.15,
    metric_weight::Float64 = 0.5,
    max_step_fraction::Float64 = 0.25,
)
    dt > 0.0 || error("dt must be strictly positive.")
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_cells == 0 && return nothing
    backend = KernelAbstractions.get_backend(ugen_x)

    _, _, slab_axis = detect_mesh_dimension(gen_x, gen_y, gen_z, domain)

    cx, cy, cz, vx, vy, vz, wx, wy, wz = if rigid_body !== nothing
        wwx, wwy, wwz = rigid_body_omega_world(rigid_body)
        (
            rigid_body.pos[1], rigid_body.pos[2], rigid_body.pos[3],
            rigid_body.vel[1], rigid_body.vel[2], rigid_body.vel[3],
            wwx, wwy, wwz,
        )
    else
        (
            Float64(body_center[1]), Float64(body_center[2]), Float64(body_center[3]),
            Float64(body_vel[1]), Float64(body_vel[2]), Float64(body_vel[3]),
            Float64(body_omega[1]), Float64(body_omega[2]), Float64(body_omega[3]),
        )
    end
    dq = quat_exp_step(Quaternion64(), wx, wy, wz, dt)

    has_ws = wall_state !== nothing && length(wall_state.is_wall_layer) == n_cells
    iwl_arr = has_ws ? wall_state.is_wall_layer : zeros_device(backend, Int32, 1)
    wdt_arr = has_ws ? wall_state.wall_dt : step.vol_mid
    has_metric = (h_target !== nothing) && (length(h_target) == n_cells) && (metric_weight != 0.0)
    ht_arr = has_metric ? h_target : step.vol_mid

    compute_wall_layer_generator_velocity_kernel!(backend)(
        ugen_x, ugen_y, ugen_z,
        ufluid_x, ufluid_y, ufluid_z,
        gen_x, gen_y, gen_z,
        step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
        step.vol_mid,
        iwl_arr, wdt_arr, has_ws,
        ht_arr, has_metric,
        graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
        graph.face_owner, graph.face_neighbor, graph.face_tag,
        graph.face_area, graph.face_nx, graph.face_ny, graph.face_nz,
        step.face_dist,
        domain, sdf,
        dt,
        cx, cy, cz, vx, vy, vz, dq,
        rigid_thickness, blend_outer_thickness,
        beta_outer, beta_wall_tangential, metric_weight, max_step_fraction,
        slab_axis;
        ndrange = n_cells,
    )
    return nothing
end

@kernel function compute_remap_laplacian_weights_kernel!(
    weights,
    @Const(face_tag),
    @Const(face_area),
    @Const(face_dist),
)
    f = Int32(@index(Global))
    @inbounds begin
        tag = face_tag[f]
        if tag == FACE_INTERIOR || tag == FACE_PERIODIC
            weights[f] = face_area[f] / max(face_dist[f], 1.0e-30)
        else
            weights[f] = 0.0
        end
    end
end

@kernel function compute_remap_laplacian_diag_kernel!(
    diag_out,
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(face_tag),
    @Const(weights),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        acc = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                acc += weights[f]
            end
        end
        diag_out[c] = acc > 1.0e-30 ? acc : 1.0
    end
end

@kernel function apply_remap_laplacian_kernel!(
    y,
    @Const(x),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(weights),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        xc = x[c]
        acc = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0)
                    acc += weights[f] * (xc - x[nbr])
                end
            end
        end
        y[c] = acc
    end
end

@kernel function compute_remap_face_fluxes_kernel!(
    flux_rho,
    flux_rhou,
    flux_rhov,
    flux_rhow,
    flux_rhoE,
    @Const(psi),
    @Const(weights),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(rho_pre),
    @Const(rhou_pre),
    @Const(rhov_pre),
    @Const(rhow_pre),
    @Const(rhoE_pre),
)
    f = Int32(@index(Global))
    @inbounds begin
        tag = face_tag[f]
        if tag == FACE_INTERIOR || tag == FACE_PERIODIC
            o = face_owner[f]
            n = face_neighbor[f]
            if o > Int32(0) && n > Int32(0)
                phi_v = weights[f] * (psi[o] - psi[n])
                donor = phi_v >= 0.0 ? n : o
                flux_rho[f] = phi_v * rho_pre[donor]
                flux_rhou[f] = phi_v * rhou_pre[donor]
                flux_rhov[f] = phi_v * rhov_pre[donor]
                flux_rhow[f] = phi_v * rhow_pre[donor]
                flux_rhoE[f] = phi_v * rhoE_pre[donor]
                return
            end
        end
        flux_rho[f] = 0.0
        flux_rhou[f] = 0.0
        flux_rhov[f] = 0.0
        flux_rhow[f] = 0.0
        flux_rhoE[f] = 0.0
    end
end

@kernel function accumulate_remap_parent_mass_kernel!(
    m_rho,
    m_rhou,
    m_rhov,
    m_rhow,
    m_rhoE,
    @Const(rho_pre),
    @Const(rhou_pre),
    @Const(rhov_pre),
    @Const(rhow_pre),
    @Const(rhoE_pre),
    @Const(vol_pre),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(flux_rho),
    @Const(flux_rhou),
    @Const(flux_rhov),
    @Const(flux_rhow),
    @Const(flux_rhoE),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        vp = vol_pre[c]
        mr = vp * rho_pre[c]
        mu = vp * rhou_pre[c]
        mv = vp * rhov_pre[c]
        mw = vp * rhow_pre[c]
        me = vp * rhoE_pre[c]
        for idx in s:e
            f = cell_face_ids[idx]
            sgn = Float64(cell_face_sign[idx])
            mr += sgn * flux_rho[f]
            mu += sgn * flux_rhou[f]
            mv += sgn * flux_rhov[f]
            mw += sgn * flux_rhow[f]
            me += sgn * flux_rhoE[f]
        end
        m_rho[c] = mr
        m_rhou[c] = mu
        m_rhov[c] = mv
        m_rhow[c] = mw
        m_rhoE[c] = me
    end
end

function _conservative_laplacian_remap_parents!(
    backend,
    state_pre::EulerState,
    vol_pre::AbstractVector{Float64},
    vol_target::AbstractVector{Float64},
    graph_pre::FaceGraph,
    face_dist_pre::AbstractVector{Float64},
)
    n_pre = Int(graph_pre.n_cells)
    n_faces = Int(graph_pre.n_faces)

    m_rho = allocate_device(backend, Float64, n_pre)
    m_rhou = allocate_device(backend, Float64, n_pre)
    m_rhov = allocate_device(backend, Float64, n_pre)
    m_rhow = allocate_device(backend, Float64, n_pre)
    m_rhoE = allocate_device(backend, Float64, n_pre)

    rhs = vol_target .- vol_pre
    sum_vol = max(Float64(sum(vol_pre)), 1.0e-30)
    mean_shift = Float64(sum(rhs)) / Float64(max(n_pre, 1))
    if abs(mean_shift) > 0.0
        rhs .-= mean_shift
    end

    max_rhs = Float64(maximum(abs.(rhs)))
    if max_rhs <= 1.0e-15 * (sum_vol / Float64(max(n_pre, 1))) || n_faces == 0
        m_rho .= vol_pre .* state_pre.rho
        m_rhou .= vol_pre .* state_pre.rhou
        m_rhov .= vol_pre .* state_pre.rhov
        m_rhow .= vol_pre .* state_pre.rhow
        m_rhoE .= vol_pre .* state_pre.rhoE
        return (m_rho, m_rhou, m_rhov, m_rhow, m_rhoE)
    end

    weights = allocate_device(backend, Float64, n_faces)
    compute_remap_laplacian_weights_kernel!(backend)(
        weights, graph_pre.face_tag, graph_pre.face_area, face_dist_pre;
        ndrange = n_faces,
    )
    diag = allocate_device(backend, Float64, n_pre)
    compute_remap_laplacian_diag_kernel!(backend)(
        diag,
        graph_pre.cell_face_offsets, graph_pre.cell_face_ids,
        graph_pre.face_tag, weights;
        ndrange = n_pre,
    )

    psi = zeros_device(backend, Float64, n_pre)
    pcg_ws = PCGWorkspace(backend, n_pre)
    matvec! = (y, x) -> apply_remap_laplacian_kernel!(backend)(
        y, x,
        graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
        graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag, weights;
        ndrange = n_pre,
    )
    solve_pcg!(
        psi, matvec!, rhs, diag, pcg_ws;
        rtol = 1.0e-14,
        atol = 1.0e-30,
        max_iters = max(400, 4 * n_pre),
        zero_mean = true,
    )
    free_pcg_workspace!(pcg_ws)

    flux_rho = allocate_device(backend, Float64, n_faces)
    flux_rhou = allocate_device(backend, Float64, n_faces)
    flux_rhov = allocate_device(backend, Float64, n_faces)
    flux_rhow = allocate_device(backend, Float64, n_faces)
    flux_rhoE = allocate_device(backend, Float64, n_faces)
    compute_remap_face_fluxes_kernel!(backend)(
        flux_rho, flux_rhou, flux_rhov, flux_rhow, flux_rhoE,
        psi, weights,
        graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag,
        state_pre.rho, state_pre.rhou, state_pre.rhov, state_pre.rhow, state_pre.rhoE;
        ndrange = n_faces,
    )

    accumulate_remap_parent_mass_kernel!(backend)(
        m_rho, m_rhou, m_rhov, m_rhow, m_rhoE,
        state_pre.rho, state_pre.rhou, state_pre.rhov, state_pre.rhow, state_pre.rhoE,
        vol_pre,
        graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
        flux_rho, flux_rhou, flux_rhov, flux_rhow, flux_rhoE;
        ndrange = n_pre,
    )
    return (m_rho, m_rhou, m_rhov, m_rhow, m_rhoE)
end

@kernel function measure_wall_cell_extents_kernel!(
    dn_act,
    dt_act,
    nwx_out,
    nwy_out,
    nwz_out,
    tx_out,
    ty_out,
    tz_out,
    phi_out,
    rw_out,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_tag),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_cx),
    @Const(face_cy),
    @Const(face_cz),
    @Const(face_dist),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    slab_axis::Int32,
)
    c = Int32(@index(Global))
    @inbounds begin
        gx = gen_x[c]; gy = gen_y[c]; gz = gen_z[c]
        phi, nwx, nwy, nwz, rw = eval_wall_distance_and_curvature(domain, sdf, gx, gy, gz)
        if slab_axis == Int32(1)
            nwx = 0.0
        elseif slab_axis == Int32(2)
            nwy = 0.0
        elseif slab_axis == Int32(3)
            nwz = 0.0
        end
        nmag = sqrt(nwx * nwx + nwy * nwy + nwz * nwz)
        if nmag > 1.0e-20
            inv_n = 1.0 / nmag
            nwx *= inv_n; nwy *= inv_n; nwz *= inv_n
        else
            nwx = 0.0; nwy = 1.0; nwz = 0.0
        end

        phi_out[c] = phi
        rw_out[c] = rw
        nwx_out[c] = nwx; nwy_out[c] = nwy; nwz_out[c] = nwz

        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        s_lo = 0.0
        s_hi = 0.0
        dt_max = 0.0
        btx = 1.0; bty = 0.0; btz = 0.0

        lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
        ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
        lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

        for idx in s:e
            f = cell_face_ids[idx]
            sgn = Float64(cell_face_sign[idx])
            fnx = sgn * face_nx[f]
            fny = sgn * face_ny[f]
            fnz = sgn * face_nz[f]

            dx = minimum_image_delta(face_cx[f] - gx, lx, domain.periodic_x)
            dy = minimum_image_delta(face_cy[f] - gy, ly, domain.periodic_y)
            dz = minimum_image_delta(face_cz[f] - gz, lz, domain.periodic_z)

            align = fnx * nwx + fny * nwy + fnz * nwz
            if abs(align) > 0.7
                sn = dx * nwx + dy * nwy + dz * nwz
                s_lo = min(s_lo, sn)
                s_hi = max(s_hi, sn)
            else
                is_slab_face = (slab_axis == Int32(1) && abs(fnx) > 0.7) ||
                               (slab_axis == Int32(2) && abs(fny) > 0.7) ||
                               (slab_axis == Int32(3) && abs(fnz) > 0.7)
                if !is_slab_face
                    tx_f = fnx - align * nwx
                    ty_f = fny - align * nwy
                    tz_f = fnz - align * nwz
                    if slab_axis == Int32(1)
                        tx_f = 0.0
                    elseif slab_axis == Int32(2)
                        ty_f = 0.0
                    elseif slab_axis == Int32(3)
                        tz_f = 0.0
                    end
                    tmag = sqrt(tx_f * tx_f + ty_f * ty_f + tz_f * tz_f)
                    if tmag > 1.0e-12
                        tag = face_tag[f]
                        span = (tag == FACE_INTERIOR || tag == FACE_PERIODIC) ? face_dist[f] : 2.0 * abs(dx * fnx + dy * fny + dz * fnz)
                        if span > dt_max
                            dt_max = span
                            inv_t = 1.0 / tmag
                            btx = tx_f * inv_t
                            bty = ty_f * inv_t
                            btz = tz_f * inv_t
                        end
                    end
                end
            end
        end

        dn_act[c] = max(s_hi - s_lo, 0.0)
        dt_act[c] = dt_max
        tx_out[c] = btx; ty_out[c] = bty; tz_out[c] = btz
    end
end

@kernel function propose_normal_sheet_splits_kernel!(
    split_mask,
    c1x,
    c1y,
    c1z,
    c2x,
    c2y,
    c2z,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(dn_act),
    @Const(dn_target),
    @Const(nwx),
    @Const(nwy),
    @Const(nwz),
    @Const(phi_arr),
    @Const(is_wall_layer),
    @Const(layer_index),
    @Const(is_frontier),
    has_wall_state::Bool,
    split_ratio::Float64,
    parity::Int32,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
)
    c = Int32(@index(Global))
    @inbounds begin
        split_mask[c] = Int32(0)
        if is_frontier[c] == Int32(1)
            return
        end
        if has_wall_state
            is_wall_layer[c] == Int32(1) || return
            if parity >= Int32(0) && mod(layer_index[c], Int32(2)) != parity
                return
            end
        end
        dna = dn_act[c]
        dnt = dn_target[c]
        phi = phi_arr[c]
        if !(isfinite(dnt) && dnt > 0.0 && dna > split_ratio * dnt && isfinite(phi) && phi > 0.0)
            return
        end

        delta = min(0.25 * dna, 0.45 * phi)
        delta > 1.0e-12 || return

        gx = gen_x[c]; gy = gen_y[c]; gz = gen_z[c]
        nx = nwx[c]; ny = nwy[c]; nz = nwz[c]
        x1 = wrap_periodic_coord(gx - delta * nx, domain.xmin, domain.xmax, domain.periodic_x)
        y1 = wrap_periodic_coord(gy - delta * ny, domain.ymin, domain.ymax, domain.periodic_y)
        z1 = wrap_periodic_coord(gz - delta * nz, domain.zmin, domain.zmax, domain.periodic_z)
        x2 = wrap_periodic_coord(gx + delta * nx, domain.xmin, domain.xmax, domain.periodic_x)
        y2 = wrap_periodic_coord(gy + delta * ny, domain.ymin, domain.ymax, domain.periodic_y)
        z2 = wrap_periodic_coord(gz + delta * nz, domain.zmin, domain.zmax, domain.periodic_z)

        if point_inside_domain_and_sdf(domain, sdf, x1, y1, z1) &&
           point_inside_domain_and_sdf(domain, sdf, x2, y2, z2)
            split_mask[c] = Int32(1)
            c1x[c] = x1; c1y[c] = y1; c1z[c] = z1
            c2x[c] = x2; c2y[c] = y2; c2z[c] = z2
        end
    end
end

@kernel function apply_paired_splits_active_kernel!(
    new_gx,
    new_gy,
    new_gz,
    new_ch,
    new_id,
    new_qs,
    new_cd,
    new_iwl,
    new_lidx,
    new_cid,
    new_wdn,
    new_wdt,
    new_wphi,
    split_sibling,
    @Const(old_gx),
    @Const(old_gy),
    @Const(old_gz),
    @Const(old_ch),
    @Const(old_id),
    @Const(old_qs),
    @Const(old_cd),
    @Const(old_iwl),
    @Const(old_lidx),
    @Const(old_cid),
    @Const(old_wdn),
    @Const(old_wdt),
    @Const(old_wphi),
    has_wall_state::Bool,
    is_normal_split::Bool,
    @Const(split_mask),
    @Const(split_pref),
    @Const(c1x),
    @Const(c1y),
    @Const(c1z),
    @Const(c2x),
    @Const(c2y),
    @Const(c2z),
    @Const(child_col_id),
    @Const(child1_phi),
    @Const(child2_phi),
    n_old::Int32,
    next_id::UInt64,
    cooldown_val::Int32,
)
    c = Int32(@index(Global))
    @inbounds begin
        if split_mask[c] == Int32(1)
            sib = n_old + split_pref[c]
            split_sibling[c] = sib
            new_gx[c] = c1x[c]; new_gy[c] = c1y[c]; new_gz[c] = c1z[c]
            new_gx[sib] = c2x[c]; new_gy[sib] = c2y[c]; new_gz[sib] = c2z[c]
            ch_new = is_normal_split ? (0.5 * old_ch[c]) : old_ch[c]
            new_ch[c] = ch_new
            new_ch[sib] = ch_new
            new_id[c] = old_id[c]
            new_id[sib] = next_id + UInt64(split_pref[c] - Int32(1))
            new_qs[c] = Int32(0)
            new_qs[sib] = Int32(0)
            new_cd[c] = cooldown_val
            new_cd[sib] = cooldown_val
            if has_wall_state
                new_iwl[c] = old_iwl[c]
                new_iwl[sib] = old_iwl[c]
                if is_normal_split
                    new_lidx[c] = old_lidx[c]
                    new_lidx[sib] = old_lidx[c]
                    new_cid[c] = old_cid[c]
                    new_cid[sib] = old_cid[c]
                    new_wdn[c] = 0.5 * old_wdn[c]
                    new_wdn[sib] = 0.5 * old_wdn[c]
                    new_wdt[c] = old_wdt[c]
                    new_wdt[sib] = old_wdt[c]
                    new_wphi[c] = child1_phi[c]
                    new_wphi[sib] = child2_phi[c]
                else
                    new_lidx[c] = old_lidx[c]
                    new_lidx[sib] = old_lidx[c]
                    new_cid[c] = old_cid[c]
                    new_cid[sib] = child_col_id[c]
                    new_wdn[c] = old_wdn[c]
                    new_wdn[sib] = old_wdn[c]
                    new_wdt[c] = 0.5 * old_wdt[c]
                    new_wdt[sib] = 0.5 * old_wdt[c]
                    new_wphi[c] = old_wphi[c]
                    new_wphi[sib] = old_wphi[c]
                end
            end
        else
            split_sibling[c] = Int32(0)
            new_gx[c] = old_gx[c]; new_gy[c] = old_gy[c]; new_gz[c] = old_gz[c]
            new_ch[c] = old_ch[c]
            new_id[c] = old_id[c]
            new_qs[c] = old_qs[c]
            new_cd[c] = old_cd[c]
            if has_wall_state
                new_iwl[c] = old_iwl[c]
                new_lidx[c] = old_lidx[c]
                new_cid[c] = old_cid[c]
                new_wdn[c] = old_wdn[c]
                new_wdt[c] = old_wdt[c]
                new_wphi[c] = old_wphi[c]
            end
        end
    end
end

@kernel function compute_parent_post_volume_kernel!(
    vol_target,
    @Const(vol_post),
    @Const(split_sibling),
)
    c = Int32(@index(Global))
    @inbounds begin
        sib = split_sibling[c]
        vol_target[c] = sib > Int32(0) ? (vol_post[c] + vol_post[sib]) : vol_post[c]
    end
end

@kernel function distribute_parent_mass_to_children_kernel!(
    rho_out,
    rhou_out,
    rhov_out,
    rhow_out,
    rhoE_out,
    @Const(m_rho),
    @Const(m_rhou),
    @Const(m_rhov),
    @Const(m_rhow),
    @Const(m_rhoE),
    @Const(prim_rho),
    @Const(prim_u),
    @Const(prim_v),
    @Const(prim_w),
    @Const(prim_p),
    @Const(drho_dx),
    @Const(drho_dy),
    @Const(drho_dz),
    @Const(du_dx),
    @Const(du_dy),
    @Const(du_dz),
    @Const(dv_dx),
    @Const(dv_dy),
    @Const(dv_dz),
    @Const(dw_dx),
    @Const(dw_dy),
    @Const(dw_dz),
    @Const(dp_dx),
    @Const(dp_dy),
    @Const(dp_dz),
    @Const(lim_rho),
    @Const(lim_u),
    @Const(lim_v),
    @Const(lim_w),
    @Const(lim_p),
    @Const(split_sibling),
    @Const(vol_post),
    @Const(cent_x_post),
    @Const(cent_y_post),
    @Const(cent_z_post),
    lx::Float64,
    ly::Float64,
    lz::Float64,
    periodic_x::Bool,
    periodic_y::Bool,
    periodic_z::Bool,
    eos::IdealGasEOS,
)
    c = Int32(@index(Global))
    @inbounds begin
        sib = split_sibling[c]
        if sib <= Int32(0)
            inv_v = 1.0 / max(vol_post[c], 1.0e-300)
            rho_out[c] = m_rho[c] * inv_v
            rhou_out[c] = m_rhou[c] * inv_v
            rhov_out[c] = m_rhov[c] * inv_v
            rhow_out[c] = m_rhow[c] * inv_v
            rhoE_out[c] = m_rhoE[c] * inv_v
            return
        end

        v1 = max(vol_post[c], 1.0e-300)
        v2 = max(vol_post[sib], 1.0e-300)
        vpair = v1 + v2
        inv_vp = 1.0 / vpair

        bar_r = m_rho[c] * inv_vp
        bar_ru = m_rhou[c] * inv_vp
        bar_rv = m_rhov[c] * inv_vp
        bar_rw = m_rhow[c] * inv_vp
        bar_rE = m_rhoE[c] * inv_vp

        dx = minimum_image_delta(cent_x_post[sib] - cent_x_post[c], lx, periodic_x)
        dy = minimum_image_delta(cent_y_post[sib] - cent_y_post[c], ly, periodic_y)
        dz = minimum_image_delta(cent_z_post[sib] - cent_z_post[c], lz, periodic_z)

        dr = lim_rho[c] * (drho_dx[c] * dx + drho_dy[c] * dy + drho_dz[c] * dz)
        du = lim_u[c] * (du_dx[c] * dx + du_dy[c] * dy + du_dz[c] * dz)
        dv = lim_v[c] * (dv_dx[c] * dx + dv_dy[c] * dy + dv_dz[c] * dz)
        dw = lim_w[c] * (dw_dx[c] * dx + dw_dy[c] * dy + dw_dz[c] * dz)
        dp = lim_p[c] * (dp_dx[c] * dx + dp_dy[c] * dy + dp_dz[c] * dz)

        r0 = prim_rho[c]; u0 = prim_u[c]; v0 = prim_v[c]; w0 = prim_w[c]; p0 = prim_p[c]
        r_hi = max(r0 + 0.5 * dr, 1.0e-12); r_lo = max(r0 - 0.5 * dr, 1.0e-12)
        u_hi = u0 + 0.5 * du; u_lo = u0 - 0.5 * du
        v_hi = v0 + 0.5 * dv; v_lo = v0 - 0.5 * dv
        w_hi = w0 + 0.5 * dw; w_lo = w0 - 0.5 * dw
        p_hi = max(p0 + 0.5 * dp, 1.0e-12); p_lo = max(p0 - 0.5 * dp, 1.0e-12)

        dU_r = r_hi - r_lo
        dU_ru = r_hi * u_hi - r_lo * u_lo
        dU_rv = r_hi * v_hi - r_lo * v_lo
        dU_rw = r_hi * w_hi - r_lo * w_lo
        dU_rE = eos_total_energy(eos, r_hi, u_hi, v_hi, w_hi, p_hi) -
                eos_total_energy(eos, r_lo, u_lo, v_lo, w_lo, p_lo)

        f1 = v2 * inv_vp
        f2 = v1 * inv_vp
        beta_lim = 1.0
        for _ in Int32(1):Int32(10)
            r1 = bar_r - beta_lim * f1 * dU_r
            ru1 = bar_ru - beta_lim * f1 * dU_ru
            rv1 = bar_rv - beta_lim * f1 * dU_rv
            rw1 = bar_rw - beta_lim * f1 * dU_rw
            rE1 = bar_rE - beta_lim * f1 * dU_rE

            r2 = bar_r + beta_lim * f2 * dU_r
            ru2 = bar_ru + beta_lim * f2 * dU_ru
            rv2 = bar_rv + beta_lim * f2 * dU_rv
            rw2 = bar_rw + beta_lim * f2 * dU_rw
            rE2 = bar_rE + beta_lim * f2 * dU_rE

            if r1 > 1.0e-12 && r2 > 1.0e-12
                p1 = eos_pressure(eos, r1, ru1, rv1, rw1, rE1)
                p2 = eos_pressure(eos, r2, ru2, rv2, rw2, rE2)
                if p1 > 1.0e-12 && p2 > 1.0e-12
                    rho_out[c] = r1; rhou_out[c] = ru1; rhov_out[c] = rv1; rhow_out[c] = rw1; rhoE_out[c] = rE1
                    rho_out[sib] = r2; rhou_out[sib] = ru2; rhov_out[sib] = rv2; rhow_out[sib] = rw2; rhoE_out[sib] = rE2
                    return
                end
            end
            beta_lim *= 0.5
        end

        rho_out[c] = bar_r; rhou_out[c] = bar_ru; rhov_out[c] = bar_rv; rhow_out[c] = bar_rw; rhoE_out[c] = bar_rE
        rho_out[sib] = bar_r; rhou_out[sib] = bar_ru; rhov_out[sib] = bar_rv; rhow_out[sib] = bar_rw; rhoE_out[sib] = bar_rE
    end
end

@kernel function compute_child_phi_targets_kernel!(
    phi1_out,
    phi2_out,
    @Const(split_mask),
    @Const(c1x),
    @Const(c1y),
    @Const(c1z),
    @Const(c2x),
    @Const(c2y),
    @Const(c2z),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
)
    c = Int32(@index(Global))
    @inbounds begin
        if split_mask[c] == Int32(1)
            p1, _, _, _, _ = eval_wall_distance_and_curvature(domain, sdf, c1x[c], c1y[c], c1z[c])
            p2, _, _, _, _ = eval_wall_distance_and_curvature(domain, sdf, c2x[c], c2y[c], c2z[c])
            phi1_out[c] = isfinite(p1) ? p1 : 0.0
            phi2_out[c] = isfinite(p2) ? p2 : 0.0
        else
            phi1_out[c] = 0.0
            phi2_out[c] = 0.0
        end
    end
end

function _reindex_wall_layer_indices!(
    wall_state::WallLayerState,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
)
    n = length(gen_x)
    n == 0 && return nothing
    backend = KernelAbstractions.get_backend(gen_x)
    iwl_h = to_host(wall_state.is_wall_layer)
    cid_h = to_host(wall_state.column_id)
    gx_h = to_host(gen_x); gy_h = to_host(gen_y); gz_h = to_host(gen_z)
    lidx_h = zeros(Int32, n)
    phi_h = zeros(Float64, n)

    buckets = Dict{Int32, Vector{Tuple{Float64, Int}}}()
    for i in 1:n
        cid = cid_h[i]
        cid <= Int32(0) && continue
        ph, _, _, _, _ = eval_wall_distance_and_curvature(domain, sdf, gx_h[i], gy_h[i], gz_h[i])
        phi_h[i] = isfinite(ph) ? ph : 0.0
        vec = get!(buckets, cid) do
            Tuple{Float64, Int}[]
        end
        push!(vec, (phi_h[i], i))
    end
    for (_, vec) in buckets
        sort!(vec; by = first)
        for (rank, (_, idx)) in enumerate(vec)
            lidx_h[idx] = Int32(rank)
        end
    end
    copyto!(wall_state.layer_index, to_device(backend, lidx_h))
    copyto!(wall_state.wall_phi_target, to_device(backend, phi_h))
    return nothing
end

"""
    refine_wall_layers_normal!(active, state, dn_target, eos, domain, sdf, config; wall_state=nothing, step=nothing, split_ratio=DEFAULT_SPLIT_RATIO, max_passes=2, cooldown_steps=DEFAULT_ADAPT_COOLDOWN_STEPS, limiter=BarthJespersenLimiter(), max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, Int)

Insert wall-normal sheets conservatively along `grad(phi)` wherever anisotropic
wall-layer cells exceed `split_ratio * dn_target`. Uses parity-separated sheet
passes so entire wall layers split simultaneously while preserving exact column
alignment, `< 1e-13` mass/momentum/energy conservation, `< 1e-13` free-stream
preservation, and strict density/pressure positivity via graph-Laplacian volume
reconciliation plus Barth-Jespersen limited WLSQ child distribution.
"""
function refine_wall_layers_normal!(
    active::ActiveSetState,
    state::EulerState,
    dn_target::AbstractVector{Float64},
    eos::IdealGasEOS,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    wall_state::Union{Nothing, WallLayerState} = nothing,
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    split_ratio::Float64 = DEFAULT_SPLIT_RATIO,
    max_passes::Integer = 2,
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    limiter::AbstractSlopeLimiter = BarthJespersenLimiter(),
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    ensure_active_cooldown!(active)
    cur_state = state
    cur_dn = copy(dn_target)
    cur_step = step
    total_split = 0

    lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
    ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
    lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

    for pass in 1:Int(max_passes)
        n_old = length(active.gen_x)
        n_old == 0 && break
        length(cur_dn) == n_old || break
        ensure_active_cooldown!(active)

        if cur_step === nothing || pass > 1 || length(cur_step.vol_mid) != n_old
            cur_step = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
            )
        end
        graph_pre = cur_step.graph_mid
        vol_pre = cur_step.vol_mid
        _, _, slab_axis = detect_mesh_dimension(active.gen_x, active.gen_y, active.gen_z, domain)

        is_frontier = zeros_device(backend, Int32, n_old)
        mark_frontier_cells_kernel!(backend)(
            is_frontier,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.face_tag;
            ndrange = n_old,
        )

        dn_act = allocate_device(backend, Float64, n_old)
        dt_act = allocate_device(backend, Float64, n_old)
        nwx = allocate_device(backend, Float64, n_old)
        nwy = allocate_device(backend, Float64, n_old)
        nwz = allocate_device(backend, Float64, n_old)
        tx = allocate_device(backend, Float64, n_old)
        ty = allocate_device(backend, Float64, n_old)
        tz = allocate_device(backend, Float64, n_old)
        phi_arr = allocate_device(backend, Float64, n_old)
        rw_arr = allocate_device(backend, Float64, n_old)

        measure_wall_cell_extents_kernel!(backend)(
            dn_act, dt_act, nwx, nwy, nwz, tx, ty, tz, phi_arr, rw_arr,
            active.gen_x, active.gen_y, active.gen_z,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_tag, graph_pre.face_nx, graph_pre.face_ny, graph_pre.face_nz,
            graph_pre.face_cx, graph_pre.face_cy, graph_pre.face_cz,
            cur_step.face_dist,
            domain, sdf, slab_axis;
            ndrange = n_old,
        )

        has_ws = wall_state !== nothing && length(wall_state.is_wall_layer) == n_old
        iwl_arr = has_ws ? wall_state.is_wall_layer : zeros_device(backend, Int32, 1)
        lidx_arr = has_ws ? wall_state.layer_index : zeros_device(backend, Int32, 1)

        split_mask = zeros_device(backend, Int32, n_old)
        c1x = allocate_device(backend, Float64, n_old)
        c1y = allocate_device(backend, Float64, n_old)
        c1z = allocate_device(backend, Float64, n_old)
        c2x = allocate_device(backend, Float64, n_old)
        c2y = allocate_device(backend, Float64, n_old)
        c2z = allocate_device(backend, Float64, n_old)

        parity = has_ws ? Int32(mod(pass, 2)) : Int32(-1)
        propose_normal_sheet_splits_kernel!(backend)(
            split_mask, c1x, c1y, c1z, c2x, c2y, c2z,
            active.gen_x, active.gen_y, active.gen_z,
            dn_act, cur_dn, nwx, nwy, nwz, phi_arr,
            iwl_arr, lidx_arr, is_frontier, has_ws,
            split_ratio, parity, domain, sdf;
            ndrange = n_old,
        )
        n_split = Int(sum(split_mask))
        if n_split == 0 && has_ws
            parity_alt = Int32(1 - parity)
            propose_normal_sheet_splits_kernel!(backend)(
                split_mask, c1x, c1y, c1z, c2x, c2y, c2z,
                active.gen_x, active.gen_y, active.gen_z,
                dn_act, cur_dn, nwx, nwy, nwz, phi_arr,
                iwl_arr, lidx_arr, is_frontier, has_ws,
                split_ratio, parity_alt, domain, sdf;
                ndrange = n_old,
            )
            n_split = Int(sum(split_mask))
        end
        n_split == 0 && break

        prim_pre = PrimitiveState(backend, n_old)
        conserved_to_primitive!(prim_pre, cur_state, eos)
        grads_pre = PrimitiveGradients(backend, n_old)
        compute_wlsq_gradients!(
            grads_pre, prim_pre, graph_pre,
            cur_step.gen_x_mid, cur_step.gen_y_mid, cur_step.gen_z_mid,
            cur_step.centroid_x_mid, cur_step.centroid_y_mid, cur_step.centroid_z_mid,
            cur_step.face_dist,
        )
        lim_pre = PrimitiveLimiters(backend, n_old)
        compute_slope_limiters!(
            lim_pre, prim_pre, grads_pre, graph_pre, vol_pre,
            cur_step.gen_x_mid, cur_step.gen_y_mid, cur_step.gen_z_mid,
            cur_step.centroid_x_mid, cur_step.centroid_y_mid, cur_step.centroid_z_mid,
            cur_step.face_dist, limiter,
        )

        child1_phi = allocate_device(backend, Float64, n_old)
        child2_phi = allocate_device(backend, Float64, n_old)
        compute_child_phi_targets_kernel!(backend)(
            child1_phi, child2_phi, split_mask, c1x, c1y, c1z, c2x, c2y, c2z, domain, sdf;
            ndrange = n_old,
        )

        split_pref = cumsum(split_mask)
        n_new = n_old + n_split

        new_gx = allocate_device(backend, Float64, n_new)
        new_gy = allocate_device(backend, Float64, n_new)
        new_gz = allocate_device(backend, Float64, n_new)
        new_ch = allocate_device(backend, Float64, n_new)
        new_id = allocate_device(backend, UInt64, n_new)
        new_qs = allocate_device(backend, Int32, n_new)
        new_cd = allocate_device(backend, Int32, n_new)
        new_iwl = has_ws ? allocate_device(backend, Int32, n_new) : zeros_device(backend, Int32, 1)
        new_lidx = has_ws ? allocate_device(backend, Int32, n_new) : zeros_device(backend, Int32, 1)
        new_cid = has_ws ? allocate_device(backend, Int32, n_new) : zeros_device(backend, Int32, 1)
        new_wdn = has_ws ? allocate_device(backend, Float64, n_new) : zeros_device(backend, Float64, 1)
        new_wdt = has_ws ? allocate_device(backend, Float64, n_new) : zeros_device(backend, Float64, 1)
        new_wphi = has_ws ? allocate_device(backend, Float64, n_new) : zeros_device(backend, Float64, 1)
        split_sibling = zeros_device(backend, Int32, n_old)
        dummy_col = zeros_device(backend, Int32, 1)

        apply_paired_splits_active_kernel!(backend)(
            new_gx, new_gy, new_gz, new_ch, new_id, new_qs, new_cd,
            new_iwl, new_lidx, new_cid, new_wdn, new_wdt, new_wphi,
            split_sibling,
            active.gen_x, active.gen_y, active.gen_z, active.cell_h,
            active.gen_id, active.quiescent_steps, active.adapt_cooldown,
            has_ws ? wall_state.is_wall_layer : dummy_col,
            has_ws ? wall_state.layer_index : dummy_col,
            has_ws ? wall_state.column_id : dummy_col,
            has_ws ? wall_state.wall_dn : cur_dn,
            has_ws ? wall_state.wall_dt : cur_dn,
            has_ws ? wall_state.wall_phi_target : cur_dn,
            has_ws, true,
            split_mask, split_pref,
            c1x, c1y, c1z, c2x, c2y, c2z,
            dummy_col, child1_phi, child2_phi,
            Int32(n_old), active.next_gen_id, Int32(max(0, cooldown_steps));
            ndrange = n_old,
        )

        active.gen_x = new_gx; active.gen_y = new_gy; active.gen_z = new_gz
        active.cell_h = new_ch; active.gen_id = new_id
        active.quiescent_steps = new_qs; active.adapt_cooldown = new_cd
        active.next_gen_id += UInt64(n_split)

        if has_ws
            wall_state.is_wall_layer = new_iwl
            wall_state.layer_index = new_lidx
            wall_state.column_id = new_cid
            wall_state.wall_dn = new_wdn
            wall_state.wall_dt = new_wdt
            wall_state.wall_phi_target = new_wphi
            _reindex_wall_layer_indices!(wall_state, active.gen_x, active.gen_y, active.gen_z, domain, sdf)
        end

        step_post = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
        )
        vol_post = step_post.vol_mid
        vol_target = allocate_device(backend, Float64, n_old)
        compute_parent_post_volume_kernel!(backend)(vol_target, vol_post, split_sibling; ndrange = n_old)

        m_rho, m_rhou, m_rhov, m_rhow, m_rhoE = _conservative_laplacian_remap_parents!(
            backend, cur_state, vol_pre, vol_target, graph_pre, cur_step.face_dist,
        )

        next_state = EulerState(backend, n_new)
        distribute_parent_mass_to_children_kernel!(backend)(
            next_state.rho, next_state.rhou, next_state.rhov, next_state.rhow, next_state.rhoE,
            m_rho, m_rhou, m_rhov, m_rhow, m_rhoE,
            prim_pre.rho, prim_pre.u, prim_pre.v, prim_pre.w, prim_pre.p,
            grads_pre.drho_dx, grads_pre.drho_dy, grads_pre.drho_dz,
            grads_pre.du_dx, grads_pre.du_dy, grads_pre.du_dz,
            grads_pre.dv_dx, grads_pre.dv_dy, grads_pre.dv_dz,
            grads_pre.dw_dx, grads_pre.dw_dy, grads_pre.dw_dz,
            grads_pre.dp_dx, grads_pre.dp_dy, grads_pre.dp_dz,
            lim_pre.rho, lim_pre.u, lim_pre.v, lim_pre.w, lim_pre.p,
            split_sibling, vol_post,
            step_post.centroid_x_mid, step_post.centroid_y_mid, step_post.centroid_z_mid,
            lx, ly, lz, domain.periodic_x, domain.periodic_y, domain.periodic_z,
            eos;
            ndrange = n_old,
        )

        next_dn = allocate_device(backend, Float64, n_new)
        copy_dn_to_children_kernel!(backend)(next_dn, cur_dn, split_sibling, Int32(n_old); ndrange = n_old)
        cur_dn = next_dn
        cur_state = next_state
        cur_step = step_post
        total_split += n_split
    end

    return (cur_state, total_split)
end

@kernel function copy_dn_to_children_kernel!(dst, @Const(src), @Const(split_sibling), n_old::Int32)
    c = Int32(@index(Global))
    @inbounds begin
        v = src[c]
        dst[c] = v
        sib = split_sibling[c]
        if sib > Int32(0)
            dst[sib] = v
        end
    end
end

@kernel function find_normal_merge_partners_kernel!(
    merge_role,
    partner_id,
    @Const(dn_act),
    @Const(dn_target),
    @Const(is_wall_layer),
    @Const(layer_index),
    @Const(column_id),
    @Const(is_frontier),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    coarsen_ratio::Float64,
    parity::Int32,
)
    c = Int32(@index(Global))
    @inbounds begin
        merge_role[c] = Int32(0)
        partner_id[c] = Int32(0)
        if is_frontier[c] == Int32(1) || is_wall_layer[c] != Int32(1)
            return
        end
        li = layer_index[c]
        cid = column_id[c]
        (li >= Int32(1) && cid > Int32(0)) || return
        mod(li, Int32(2)) == parity || return
        dnt = dn_target[c]
        (isfinite(dnt) && dnt > 0.0 && dn_act[c] < coarsen_ratio * dnt) || return

        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            (tag == FACE_INTERIOR || tag == FACE_PERIODIC) || continue
            nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
            if nbr > Int32(0) && is_frontier[nbr] == Int32(0) &&
               is_wall_layer[nbr] == Int32(1) && column_id[nbr] == cid &&
               layer_index[nbr] == li + Int32(1)
                dnt_n = dn_target[nbr]
                if isfinite(dnt_n) && dnt_n > 0.0 && dn_act[nbr] < coarsen_ratio * dnt_n
                    merge_role[c] = Int32(1)
                    partner_id[c] = nbr
                    return
                end
            end
        end
    end
end

@kernel function mark_merge_secondaries_kernel!(
    keep_mask,
    merge_into,
    @Const(merge_role),
    @Const(partner_id),
)
    c = Int32(@index(Global))
    @inbounds begin
        if merge_role[c] == Int32(1)
            p = partner_id[c]
            if p > Int32(0)
                keep_mask[p] = Int32(0)
                merge_into[p] = c
            end
        end
    end
end

@kernel function compact_merged_wall_cells_kernel!(
    new_gx,
    new_gy,
    new_gz,
    new_ch,
    new_id,
    new_qs,
    new_cd,
    new_iwl,
    new_lidx,
    new_cid,
    new_wdn,
    new_wdt,
    new_wphi,
    old_to_new,
    @Const(old_gx),
    @Const(old_gy),
    @Const(old_gz),
    @Const(old_ch),
    @Const(old_id),
    @Const(old_qs),
    @Const(old_cd),
    @Const(old_iwl),
    @Const(old_lidx),
    @Const(old_cid),
    @Const(old_wdn),
    @Const(old_wdt),
    @Const(old_wphi),
    @Const(vol_pre),
    @Const(keep_mask),
    @Const(keep_pref),
    @Const(merge_role),
    @Const(partner_id),
    lx::Float64,
    ly::Float64,
    lz::Float64,
    domain::AbstractDomain,
    cooldown_val::Int32,
)
    c = Int32(@index(Global))
    @inbounds begin
        if keep_mask[c] != Int32(1)
            old_to_new[c] = Int32(0)
            return
        end
        pos = keep_pref[c]
        old_to_new[c] = pos
        if merge_role[c] == Int32(1)
            p = partner_id[c]
            v1 = max(vol_pre[c], 1.0e-30)
            v2 = max(vol_pre[p], 1.0e-30)
            w2 = v2 / (v1 + v2)
            dx = minimum_image_delta(old_gx[p] - old_gx[c], lx, domain.periodic_x)
            dy = minimum_image_delta(old_gy[p] - old_gy[c], ly, domain.periodic_y)
            dz = minimum_image_delta(old_gz[p] - old_gz[c], lz, domain.periodic_z)
            new_gx[pos] = wrap_periodic_coord(old_gx[c] + w2 * dx, domain.xmin, domain.xmax, domain.periodic_x)
            new_gy[pos] = wrap_periodic_coord(old_gy[c] + w2 * dy, domain.ymin, domain.ymax, domain.periodic_y)
            new_gz[pos] = wrap_periodic_coord(old_gz[c] + w2 * dz, domain.zmin, domain.zmax, domain.periodic_z)
            dn_sum = old_wdn[c] + old_wdn[p]
            new_ch[pos] = min(dn_sum, old_wdt[c])
            new_id[pos] = old_id[c]
            new_qs[pos] = Int32(0)
            new_cd[pos] = cooldown_val
            new_iwl[pos] = dn_sum < 0.92 * old_wdt[c] ? Int32(1) : Int32(0)
            new_lidx[pos] = old_lidx[c]
            new_cid[pos] = old_cid[c]
            new_wdn[pos] = min(dn_sum, old_wdt[c])
            new_wdt[pos] = old_wdt[c]
            new_wphi[pos] = (1.0 - w2) * old_wphi[c] + w2 * old_wphi[p]
        else
            new_gx[pos] = old_gx[c]; new_gy[pos] = old_gy[c]; new_gz[pos] = old_gz[c]
            new_ch[pos] = old_ch[c]
            new_id[pos] = old_id[c]
            new_qs[pos] = old_qs[c]
            new_cd[pos] = old_cd[c]
            new_iwl[pos] = old_iwl[c]
            new_lidx[pos] = old_lidx[c]
            new_cid[pos] = old_cid[c]
            new_wdn[pos] = old_wdn[c]
            new_wdt[pos] = old_wdt[c]
            new_wphi[pos] = old_wphi[c]
        end
    end
end

@kernel function compute_merge_pre_volume_targets_kernel!(
    vol_target,
    @Const(vol_pre),
    @Const(vol_post),
    @Const(keep_mask),
    @Const(old_to_new),
    @Const(merge_role),
    @Const(partner_id),
    @Const(merge_into),
)
    c = Int32(@index(Global))
    @inbounds begin
        if keep_mask[c] == Int32(1)
            pos = old_to_new[c]
            vp_new = vol_post[pos]
            if merge_role[c] == Int32(1)
                p = partner_id[c]
                v1 = max(vol_pre[c], 1.0e-30)
                v2 = max(vol_pre[p], 1.0e-30)
                vol_target[c] = vp_new * (v1 / (v1 + v2))
            else
                vol_target[c] = vp_new
            end
        else
            owner = merge_into[c]
            pos = old_to_new[owner]
            vp_new = vol_post[pos]
            v1 = max(vol_pre[owner], 1.0e-30)
            v2 = max(vol_pre[c], 1.0e-30)
            vol_target[c] = vp_new * (v2 / (v1 + v2))
        end
    end
end

@kernel function assemble_merged_state_kernel!(
    rho_out,
    rhou_out,
    rhov_out,
    rhow_out,
    rhoE_out,
    @Const(m_rho),
    @Const(m_rhou),
    @Const(m_rhov),
    @Const(m_rhow),
    @Const(m_rhoE),
    @Const(vol_post),
    @Const(keep_mask),
    @Const(old_to_new),
    @Const(merge_role),
    @Const(partner_id),
)
    c = Int32(@index(Global))
    @inbounds begin
        keep_mask[c] == Int32(1) || return
        pos = old_to_new[c]
        inv_v = 1.0 / max(vol_post[pos], 1.0e-300)
        if merge_role[c] == Int32(1)
            p = partner_id[c]
            rho_out[pos] = (m_rho[c] + m_rho[p]) * inv_v
            rhou_out[pos] = (m_rhou[c] + m_rhou[p]) * inv_v
            rhov_out[pos] = (m_rhov[c] + m_rhov[p]) * inv_v
            rhow_out[pos] = (m_rhow[c] + m_rhow[p]) * inv_v
            rhoE_out[pos] = (m_rhoE[c] + m_rhoE[p]) * inv_v
        else
            rho_out[pos] = m_rho[c] * inv_v
            rhou_out[pos] = m_rhou[c] * inv_v
            rhov_out[pos] = m_rhov[c] * inv_v
            rhow_out[pos] = m_rhow[c] * inv_v
            rhoE_out[pos] = m_rhoE[c] * inv_v
        end
    end
end

"""
    coarsen_wall_layers_normal!(active, state, wall_state, dn_target, eos, domain, sdf, config; step=nothing, coarsen_ratio=DEFAULT_COARSEN_RATIO, max_passes=2, cooldown_steps=DEFAULT_ADAPT_COOLDOWN_STEPS, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, Int)

Conservatively merge adjacent over-resolved normal sheets `(m, m+1)` within
each wall column whenever both layers satisfy `dn_act < coarsen_ratio * dn_target`.
Preserves column alignment, `< 1e-13` mass/momentum/energy conservation,
`< 1e-13` free-stream preservation, and strict density/pressure positivity.
"""
function coarsen_wall_layers_normal!(
    active::ActiveSetState,
    state::EulerState,
    wall_state::WallLayerState,
    dn_target::AbstractVector{Float64},
    eos::IdealGasEOS,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    coarsen_ratio::Float64 = DEFAULT_COARSEN_RATIO,
    max_passes::Integer = 2,
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    ensure_active_cooldown!(active)
    cur_state = state
    cur_dn = copy(dn_target)
    cur_step = step
    total_merged = 0

    lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
    ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
    lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

    for pass in 1:Int(max_passes)
        n_old = length(active.gen_x)
        n_old <= 4 && break
        length(cur_dn) == n_old || break
        length(wall_state.is_wall_layer) == n_old || break
        ensure_active_cooldown!(active)

        if cur_step === nothing || pass > 1 || length(cur_step.vol_mid) != n_old
            cur_step = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
            )
        end
        graph_pre = cur_step.graph_mid
        vol_pre = cur_step.vol_mid
        _, _, slab_axis = detect_mesh_dimension(active.gen_x, active.gen_y, active.gen_z, domain)

        is_frontier = zeros_device(backend, Int32, n_old)
        mark_frontier_cells_kernel!(backend)(
            is_frontier,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.face_tag;
            ndrange = n_old,
        )

        dn_act = allocate_device(backend, Float64, n_old)
        dt_act = allocate_device(backend, Float64, n_old)
        nwx = allocate_device(backend, Float64, n_old)
        nwy = allocate_device(backend, Float64, n_old)
        nwz = allocate_device(backend, Float64, n_old)
        tx = allocate_device(backend, Float64, n_old)
        ty = allocate_device(backend, Float64, n_old)
        tz = allocate_device(backend, Float64, n_old)
        phi_arr = allocate_device(backend, Float64, n_old)
        rw_arr = allocate_device(backend, Float64, n_old)

        measure_wall_cell_extents_kernel!(backend)(
            dn_act, dt_act, nwx, nwy, nwz, tx, ty, tz, phi_arr, rw_arr,
            active.gen_x, active.gen_y, active.gen_z,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_tag, graph_pre.face_nx, graph_pre.face_ny, graph_pre.face_nz,
            graph_pre.face_cx, graph_pre.face_cy, graph_pre.face_cz,
            cur_step.face_dist,
            domain, sdf, slab_axis;
            ndrange = n_old,
        )

        merge_role = zeros_device(backend, Int32, n_old)
        partner_id = zeros_device(backend, Int32, n_old)
        parity = Int32(mod(pass, 2))
        find_normal_merge_partners_kernel!(backend)(
            merge_role, partner_id,
            dn_act, cur_dn,
            wall_state.is_wall_layer, wall_state.layer_index, wall_state.column_id,
            is_frontier,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag,
            coarsen_ratio, parity;
            ndrange = n_old,
        )
        n_merge = Int(sum(merge_role))
        if n_merge == 0
            parity_alt = Int32(1 - parity)
            find_normal_merge_partners_kernel!(backend)(
                merge_role, partner_id,
                dn_act, cur_dn,
                wall_state.is_wall_layer, wall_state.layer_index, wall_state.column_id,
                is_frontier,
                graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
                graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag,
                coarsen_ratio, parity_alt;
                ndrange = n_old,
            )
            n_merge = Int(sum(merge_role))
        end
        n_merge == 0 && break

        keep_mask = allocate_device(backend, Int32, n_old)
        fill!(keep_mask, Int32(1))
        merge_into = zeros_device(backend, Int32, n_old)
        mark_merge_secondaries_kernel!(backend)(keep_mask, merge_into, merge_role, partner_id; ndrange = n_old)

        keep_pref = cumsum(keep_mask)
        n_new = Int(sum(keep_mask))
        n_new > 0 || break

        new_gx = allocate_device(backend, Float64, n_new)
        new_gy = allocate_device(backend, Float64, n_new)
        new_gz = allocate_device(backend, Float64, n_new)
        new_ch = allocate_device(backend, Float64, n_new)
        new_id = allocate_device(backend, UInt64, n_new)
        new_qs = allocate_device(backend, Int32, n_new)
        new_cd = allocate_device(backend, Int32, n_new)
        new_iwl = allocate_device(backend, Int32, n_new)
        new_lidx = allocate_device(backend, Int32, n_new)
        new_cid = allocate_device(backend, Int32, n_new)
        new_wdn = allocate_device(backend, Float64, n_new)
        new_wdt = allocate_device(backend, Float64, n_new)
        new_wphi = allocate_device(backend, Float64, n_new)
        old_to_new = zeros_device(backend, Int32, n_old)

        compact_merged_wall_cells_kernel!(backend)(
            new_gx, new_gy, new_gz, new_ch, new_id, new_qs, new_cd,
            new_iwl, new_lidx, new_cid, new_wdn, new_wdt, new_wphi,
            old_to_new,
            active.gen_x, active.gen_y, active.gen_z, active.cell_h,
            active.gen_id, active.quiescent_steps, active.adapt_cooldown,
            wall_state.is_wall_layer, wall_state.layer_index, wall_state.column_id,
            wall_state.wall_dn, wall_state.wall_dt, wall_state.wall_phi_target,
            vol_pre, keep_mask, keep_pref, merge_role, partner_id,
            lx, ly, lz, domain, Int32(max(0, cooldown_steps));
            ndrange = n_old,
        )

        active.gen_x = new_gx; active.gen_y = new_gy; active.gen_z = new_gz
        active.cell_h = new_ch; active.gen_id = new_id
        active.quiescent_steps = new_qs; active.adapt_cooldown = new_cd
        wall_state.is_wall_layer = new_iwl
        wall_state.layer_index = new_lidx
        wall_state.column_id = new_cid
        wall_state.wall_dn = new_wdn
        wall_state.wall_dt = new_wdt
        wall_state.wall_phi_target = new_wphi
        _reindex_wall_layer_indices!(wall_state, active.gen_x, active.gen_y, active.gen_z, domain, sdf)

        step_post = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
        )
        vol_post = step_post.vol_mid

        vol_target = allocate_device(backend, Float64, n_old)
        compute_merge_pre_volume_targets_kernel!(backend)(
            vol_target, vol_pre, vol_post, keep_mask, old_to_new, merge_role, partner_id, merge_into;
            ndrange = n_old,
        )

        m_rho, m_rhou, m_rhov, m_rhow, m_rhoE = _conservative_laplacian_remap_parents!(
            backend, cur_state, vol_pre, vol_target, graph_pre, cur_step.face_dist,
        )

        next_state = EulerState(backend, n_new)
        assemble_merged_state_kernel!(backend)(
            next_state.rho, next_state.rhou, next_state.rhov, next_state.rhow, next_state.rhoE,
            m_rho, m_rhou, m_rhov, m_rhow, m_rhoE,
            vol_post, keep_mask, old_to_new, merge_role, partner_id;
            ndrange = n_old,
        )

        next_dn = allocate_device(backend, Float64, n_new)
        compact_by_mask_f_kernel!(backend)(next_dn, cur_dn, keep_mask, keep_pref; ndrange = n_old)
        cur_dn = next_dn
        cur_state = next_state
        cur_step = step_post
        total_merged += n_merge
    end

    return (cur_state, total_merged)
end

"""
    split_wall_columns_tangential!(active, state, wall_state, dt_target, eos, domain, sdf, config; step=nothing, split_ratio=DEFAULT_SPLIT_RATIO, ar_max=DEFAULT_AR_MAX, cooldown_steps=DEFAULT_ADAPT_COOLDOWN_STEPS, limiter=BarthJespersenLimiter(), max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, Int)

Split entire wall columns tangentially wherever a column exceeds
`split_ratio * dt_target`, violates the curvature sagitta guard
`dt_act > sqrt(4 * R_w * dn_1)`, or exceeds `ar_max * dn_1`.

Projects the two child base footprints onto `phi = 0` along the column's
dominant tangential axis and extrudes every layer of both child columns along
their exact new surface normals `grad(phi)` at the preserved iso-SDF heights
`y_m`, maintaining `< 1e-13` conservation, `< 1e-13` free-stream preservation,
strict positivity, and full column orthogonality.
"""
function split_wall_columns_tangential!(
    active::ActiveSetState,
    state::EulerState,
    wall_state::WallLayerState,
    dt_target::AbstractVector{Float64},
    eos::IdealGasEOS,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    split_ratio::Float64 = DEFAULT_SPLIT_RATIO,
    ar_max::Float64 = DEFAULT_AR_MAX,
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    limiter::AbstractSlopeLimiter = BarthJespersenLimiter(),
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    ensure_active_cooldown!(active)
    n_old = length(active.gen_x)
    (n_old == 0 || length(wall_state.column_id) != n_old) && return (state, 0)

    cur_step = if step !== nothing && length(step.vol_mid) == n_old
        step
    else
        build_active_static_step(
            active, 1.0, domain;
            sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
        )
    end
    graph_pre = cur_step.graph_mid
    vol_pre = cur_step.vol_mid
    _, _, slab_axis = detect_mesh_dimension(active.gen_x, active.gen_y, active.gen_z, domain)
    slab_mid = _slab_midpoint_for_axis(domain, slab_axis)

    is_frontier = zeros_device(backend, Int32, n_old)
    mark_frontier_cells_kernel!(backend)(
        is_frontier,
        graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.face_tag;
        ndrange = n_old,
    )

    dn_act = allocate_device(backend, Float64, n_old)
    dt_act = allocate_device(backend, Float64, n_old)
    nwx = allocate_device(backend, Float64, n_old)
    nwy = allocate_device(backend, Float64, n_old)
    nwz = allocate_device(backend, Float64, n_old)
    tx = allocate_device(backend, Float64, n_old)
    ty = allocate_device(backend, Float64, n_old)
    tz = allocate_device(backend, Float64, n_old)
    phi_arr = allocate_device(backend, Float64, n_old)
    rw_arr = allocate_device(backend, Float64, n_old)

    measure_wall_cell_extents_kernel!(backend)(
        dn_act, dt_act, nwx, nwy, nwz, tx, ty, tz, phi_arr, rw_arr,
        active.gen_x, active.gen_y, active.gen_z,
        graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
        graph_pre.face_tag, graph_pre.face_nx, graph_pre.face_ny, graph_pre.face_nz,
        graph_pre.face_cx, graph_pre.face_cy, graph_pre.face_cz,
        cur_step.face_dist,
        domain, sdf, slab_axis;
        ndrange = n_old,
    )

    gx_h = to_host(active.gen_x); gy_h = to_host(active.gen_y); gz_h = to_host(active.gen_z)
    cid_h = to_host(wall_state.column_id)
    lidx_h = to_host(wall_state.layer_index)
    iwl_h = to_host(wall_state.is_wall_layer)
    wphi_h = to_host(wall_state.wall_phi_target)
    front_h = to_host(is_frontier)
    dna_h = to_host(dn_act); dta_h = to_host(dt_act); dtt_h = to_host(dt_target)
    nwx_h = to_host(nwx); nwy_h = to_host(nwy); nwz_h = to_host(nwz)
    tx_h = to_host(tx); ty_h = to_host(ty); tz_h = to_host(tz)
    phi_h = to_host(phi_arr); rw_h = to_host(rw_arr)

    col_cells = Dict{Int32, Vector{Int}}()
    for i in 1:n_old
        cid = cid_h[i]
        cid > Int32(0) || continue
        push!(get!(col_cells, cid) do; Int[]; end, i)
    end

    split_mask_h = zeros(Int32, n_old)
    c1x_h = zeros(Float64, n_old); c1y_h = zeros(Float64, n_old); c1z_h = zeros(Float64, n_old)
    c2x_h = zeros(Float64, n_old); c2y_h = zeros(Float64, n_old); c2z_h = zeros(Float64, n_old)
    child_col_h = zeros(Int32, n_old)
    next_col_id = wall_state.n_columns
    n_cols_split = 0

    for (cid, cells) in col_cells
        any(front_h[i] == Int32(1) for i in cells) && continue
        any(iwl_h[i] == Int32(1) for i in cells) || continue

        base_i = cells[argmin([lidx_h[i] for i in cells])]
        dn_base = max(dna_h[base_i], 1.0e-12)
        dt_base = dta_h[base_i]
        dt_lim = guarded_tangential_spacing(dn_base, dtt_h[base_i], rw_h[base_i], ar_max)
        need_split = (dt_base > split_ratio * dt_lim) ||
                     (dt_base > 1.05 * ar_max * dn_base) ||
                     (isfinite(rw_h[base_i]) && rw_h[base_i] > 0.0 && dt_base > 1.05 * sqrt(4.0 * rw_h[base_i] * dn_base))
        need_split || continue

        phi_b = phi_h[base_i]
        sx_b = gx_h[base_i] - phi_b * nwx_h[base_i]
        sy_b = gy_h[base_i] - phi_b * nwy_h[base_i]
        sz_b = gz_h[base_i] - phi_b * nwz_h[base_i]
        delta_t = 0.25 * dt_base

        s1x = wrap_periodic_coord(sx_b - delta_t * tx_h[base_i], domain.xmin, domain.xmax, domain.periodic_x)
        s1y = wrap_periodic_coord(sy_b - delta_t * ty_h[base_i], domain.ymin, domain.ymax, domain.periodic_y)
        s1z = wrap_periodic_coord(sz_b - delta_t * tz_h[base_i], domain.zmin, domain.zmax, domain.periodic_z)
        s2x = wrap_periodic_coord(sx_b + delta_t * tx_h[base_i], domain.xmin, domain.xmax, domain.periodic_x)
        s2y = wrap_periodic_coord(sy_b + delta_t * ty_h[base_i], domain.ymin, domain.ymax, domain.periodic_y)
        s2z = wrap_periodic_coord(sz_b + delta_t * tz_h[base_i], domain.zmin, domain.zmax, domain.periodic_z)

        if isfinite(rw_h[base_i])
            ok1, p1x, p1y, p1z, n1x, n1y, n1z = _project_onto_sdf_zero(sdf, s1x, s1y, s1z, slab_axis, slab_mid)
            ok2, p2x, p2y, p2z, n2x, n2y, n2z = _project_onto_sdf_zero(sdf, s2x, s2y, s2z, slab_axis, slab_mid)
            (ok1 && ok2) || continue
            s1x, s1y, s1z = p1x, p1y, p1z
            s2x, s2y, s2z = p2x, p2y, p2z
        else
            n1x, n1y, n1z = nwx_h[base_i], nwy_h[base_i], nwz_h[base_i]
            n2x, n2y, n2z = nwx_h[base_i], nwy_h[base_i], nwz_h[base_i]
        end

        all_valid = true
        for i in cells
            ym = wphi_h[i] > 0.0 ? wphi_h[i] : phi_h[i]
            x1 = wrap_periodic_coord(s1x + ym * n1x, domain.xmin, domain.xmax, domain.periodic_x)
            y1 = wrap_periodic_coord(s1y + ym * n1y, domain.ymin, domain.ymax, domain.periodic_y)
            z1 = wrap_periodic_coord(s1z + ym * n1z, domain.zmin, domain.zmax, domain.periodic_z)
            x2 = wrap_periodic_coord(s2x + ym * n2x, domain.xmin, domain.xmax, domain.periodic_x)
            y2 = wrap_periodic_coord(s2y + ym * n2y, domain.ymin, domain.ymax, domain.periodic_y)
            z2 = wrap_periodic_coord(s2z + ym * n2z, domain.zmin, domain.zmax, domain.periodic_z)
            x1, y1, z1 = _lock_point_to_slab(x1, y1, z1, slab_axis, slab_mid)
            x2, y2, z2 = _lock_point_to_slab(x2, y2, z2, slab_axis, slab_mid)
            if !point_inside_domain_and_sdf(domain, sdf, x1, y1, z1) ||
               !point_inside_domain_and_sdf(domain, sdf, x2, y2, z2)
                all_valid = false
                break
            end
            c1x_h[i] = x1; c1y_h[i] = y1; c1z_h[i] = z1
            c2x_h[i] = x2; c2y_h[i] = y2; c2z_h[i] = z2
        end
        all_valid || continue

        next_col_id += Int32(1)
        n_cols_split += 1
        for i in cells
            split_mask_h[i] = Int32(1)
            child_col_h[i] = next_col_id
        end
    end

    n_cols_split == 0 && return (state, 0)

    split_mask = to_device(backend, split_mask_h)
    c1x = to_device(backend, c1x_h); c1y = to_device(backend, c1y_h); c1z = to_device(backend, c1z_h)
    c2x = to_device(backend, c2x_h); c2y = to_device(backend, c2y_h); c2z = to_device(backend, c2z_h)
    child_col = to_device(backend, child_col_h)
    n_split = Int(sum(split_mask))

    prim_pre = PrimitiveState(backend, n_old)
    conserved_to_primitive!(prim_pre, state, eos)
    grads_pre = PrimitiveGradients(backend, n_old)
    compute_wlsq_gradients!(
        grads_pre, prim_pre, graph_pre,
        cur_step.gen_x_mid, cur_step.gen_y_mid, cur_step.gen_z_mid,
        cur_step.centroid_x_mid, cur_step.centroid_y_mid, cur_step.centroid_z_mid,
        cur_step.face_dist,
    )
    lim_pre = PrimitiveLimiters(backend, n_old)
    compute_slope_limiters!(
        lim_pre, prim_pre, grads_pre, graph_pre, vol_pre,
        cur_step.gen_x_mid, cur_step.gen_y_mid, cur_step.gen_z_mid,
        cur_step.centroid_x_mid, cur_step.centroid_y_mid, cur_step.centroid_z_mid,
        cur_step.face_dist, limiter,
    )

    split_pref = cumsum(split_mask)
    n_new = n_old + n_split

    new_gx = allocate_device(backend, Float64, n_new)
    new_gy = allocate_device(backend, Float64, n_new)
    new_gz = allocate_device(backend, Float64, n_new)
    new_ch = allocate_device(backend, Float64, n_new)
    new_id = allocate_device(backend, UInt64, n_new)
    new_qs = allocate_device(backend, Int32, n_new)
    new_cd = allocate_device(backend, Int32, n_new)
    new_iwl = allocate_device(backend, Int32, n_new)
    new_lidx = allocate_device(backend, Int32, n_new)
    new_cid = allocate_device(backend, Int32, n_new)
    new_wdn = allocate_device(backend, Float64, n_new)
    new_wdt = allocate_device(backend, Float64, n_new)
    new_wphi = allocate_device(backend, Float64, n_new)
    split_sibling = zeros_device(backend, Int32, n_old)

    apply_paired_splits_active_kernel!(backend)(
        new_gx, new_gy, new_gz, new_ch, new_id, new_qs, new_cd,
        new_iwl, new_lidx, new_cid, new_wdn, new_wdt, new_wphi,
        split_sibling,
        active.gen_x, active.gen_y, active.gen_z, active.cell_h,
        active.gen_id, active.quiescent_steps, active.adapt_cooldown,
        wall_state.is_wall_layer, wall_state.layer_index, wall_state.column_id,
        wall_state.wall_dn, wall_state.wall_dt, wall_state.wall_phi_target,
        true, false,
        split_mask, split_pref,
        c1x, c1y, c1z, c2x, c2y, c2z,
        child_col, wall_state.wall_phi_target, wall_state.wall_phi_target,
        Int32(n_old), active.next_gen_id, Int32(max(0, cooldown_steps));
        ndrange = n_old,
    )

    active.gen_x = new_gx; active.gen_y = new_gy; active.gen_z = new_gz
    active.cell_h = new_ch; active.gen_id = new_id
    active.quiescent_steps = new_qs; active.adapt_cooldown = new_cd
    active.next_gen_id += UInt64(n_split)
    wall_state.is_wall_layer = new_iwl
    wall_state.layer_index = new_lidx
    wall_state.column_id = new_cid
    wall_state.wall_dn = new_wdn
    wall_state.wall_dt = new_wdt
    wall_state.wall_phi_target = new_wphi
    wall_state.n_columns = next_col_id

    step_post = build_active_static_step(
        active, 1.0, domain;
        sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
    )
    vol_post = step_post.vol_mid
    vol_target = allocate_device(backend, Float64, n_old)
    compute_parent_post_volume_kernel!(backend)(vol_target, vol_post, split_sibling; ndrange = n_old)

    m_rho, m_rhou, m_rhov, m_rhow, m_rhoE = _conservative_laplacian_remap_parents!(
        backend, state, vol_pre, vol_target, graph_pre, cur_step.face_dist,
    )

    lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
    ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
    lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

    next_state = EulerState(backend, n_new)
    distribute_parent_mass_to_children_kernel!(backend)(
        next_state.rho, next_state.rhou, next_state.rhov, next_state.rhow, next_state.rhoE,
        m_rho, m_rhou, m_rhov, m_rhow, m_rhoE,
        prim_pre.rho, prim_pre.u, prim_pre.v, prim_pre.w, prim_pre.p,
        grads_pre.drho_dx, grads_pre.drho_dy, grads_pre.drho_dz,
        grads_pre.du_dx, grads_pre.du_dy, grads_pre.du_dz,
        grads_pre.dv_dx, grads_pre.dv_dy, grads_pre.dv_dz,
        grads_pre.dw_dx, grads_pre.dw_dy, grads_pre.dw_dz,
        grads_pre.dp_dx, grads_pre.dp_dy, grads_pre.dp_dz,
        lim_pre.rho, lim_pre.u, lim_pre.v, lim_pre.w, lim_pre.p,
        split_sibling, vol_post,
        step_post.centroid_x_mid, step_post.centroid_y_mid, step_post.centroid_z_mid,
        lx, ly, lz, domain.periodic_x, domain.periodic_y, domain.periodic_z,
        eos;
        ndrange = n_old,
    )

    return (next_state, n_split)
end

"""
    adapt_wall_layers!(active, state, wall_state, res_field, eos, domain, sdf, config; step=nothing, res_config=nothing, enable_normal_refine=true, enable_normal_coarsen=true, enable_tangential_split=true, max_passes=2, cooldown_steps=DEFAULT_ADAPT_COOLDOWN_STEPS, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, NamedTuple)

Run one complete directional anisotropic wall-layer adaptation pass driven by
`res_field.dn_target` and `res_field.dt_target`:
1. Normal sheet insertion (`refine_wall_layers_normal!`) where `dn_act > split_ratio * dn_target`,
2. Normal sheet merging (`coarsen_wall_layers_normal!`) where adjacent sheets satisfy `dn_act < coarsen_ratio * dn_target`,
3. Tangential column splitting (`split_wall_columns_tangential!`) where columns violate `dt_target`, `ar_max`, or the curvature sagitta guard `dt <= sqrt(4 * R_w * dn)`.

Returns `(new_state, (n_normal_split, n_normal_merged, n_tangential_split))`.
"""
function adapt_wall_layers!(
    active::ActiveSetState,
    state::EulerState,
    wall_state::WallLayerState,
    res_field::ResolutionField,
    eos::IdealGasEOS,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    res_config::Union{Nothing, ResolutionConfig} = nothing,
    enable_normal_refine::Bool = true,
    enable_normal_coarsen::Bool = true,
    enable_tangential_split::Bool = true,
    max_passes::Integer = 2,
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    split_ratio = res_config === nothing ? DEFAULT_SPLIT_RATIO : res_config.split_ratio
    coarsen_ratio = res_config === nothing ? DEFAULT_COARSEN_RATIO : res_config.coarsen_ratio
    ar_max = res_config === nothing ? DEFAULT_AR_MAX : res_config.ar_max

    cur_state = state
    cur_step = step
    n_nsplit = 0
    n_nmerge = 0
    n_tsplit = 0

    if enable_normal_refine && length(res_field.dn_target) == length(active.gen_x)
        cur_state, n_nsplit = refine_wall_layers_normal!(
            active, cur_state, res_field.dn_target, eos, domain, sdf, config;
            wall_state = wall_state,
            step = cur_step,
            split_ratio = split_ratio,
            max_passes = max_passes,
            cooldown_steps = cooldown_steps,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        if n_nsplit > 0
            cur_step = nothing
        end
    end

    if enable_normal_coarsen && length(res_field.dn_target) == length(active.gen_x)
        cur_state, n_nmerge = coarsen_wall_layers_normal!(
            active, cur_state, wall_state, res_field.dn_target, eos, domain, sdf, config;
            step = cur_step,
            coarsen_ratio = coarsen_ratio,
            max_passes = max_passes,
            cooldown_steps = cooldown_steps,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        if n_nmerge > 0
            cur_step = nothing
        end
    end

    if enable_tangential_split && length(res_field.dt_target) == length(active.gen_x)
        cur_state, n_tsplit = split_wall_columns_tangential!(
            active, cur_state, wall_state, res_field.dt_target, eos, domain, sdf, config;
            step = cur_step,
            split_ratio = split_ratio,
            ar_max = ar_max,
            cooldown_steps = cooldown_steps,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
    end

    return (
        cur_state,
        (
            n_normal_split = n_nsplit,
            n_normal_merged = n_nmerge,
            n_tangential_split = n_tsplit,
        ),
    )
end

