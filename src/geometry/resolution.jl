const DEFAULT_GRADATION_RATE = 0.12
const DEFAULT_GUARD_HOPS = Int32(2)
const DEFAULT_SPLIT_RATIO = 1.35
const DEFAULT_COARSEN_RATIO = 0.6
const DEFAULT_RECYCLE_GAIN_MARGIN = 2.2
const DEFAULT_AR_MAX = 16.0
const DEFAULT_COARSEN_RELAX = 0.15

"""
    ResolutionConfig

Physics- and discretization-driven adaptive Voronoi resolution configuration.

All physical requirements act as strict upper bounds on local spacing so knobs
never conflict. Modeling toggles (`wall_model`, `shock_capturing`, `sgs_model`)
lift microscopic DNS length-scale bounds (`l_nu`, `delta_shock`, `eta`) while
retaining macroscopic feature resolution (`bl_cells`, `feature_cells`,
`wake_decay`, `base_flow_tol`).

Primary user fields:
- `base_flow_tol`: dimensionless base-flow deviation threshold for mesh
  existence and smooth-wave Hessian truncation accuracy (`1e-4` DNS, `1e-3` WMLES)
- `wall_model`: `false` resolves viscous length `l_nu` (`y_1^+ <= 1`); `true`
  lifts `l_nu` for `AlgebraicWMLESWallBC`
- `bl_cells`: minimum cells across local boundary-layer thickness `delta` and
  wall curvature radius `R_w` (`32` DNS, `12` WMLES)
- `shock_capturing`: `false` resolves viscous shock thickness `delta_shock`;
  `true` lifts `delta_shock` and relies on HLLC-LM
- `feature_cells`: minimum cells across vortex cores (`r_c`), shear layers,
  curved shocks (`R_shock`), and entropy layers (`l_s`) (`16` DNS, `8` WMLES)
- `wake_decay`: dimensionless `phi / r_c` downstream wake relaxation coefficient
  (`0.0` untruncated DNS, `0.015` WMLES)
- `sgs_model`: `false` resolves Kolmogorov scale (`h <= 2 * eta`); `true` lifts
  `eta` for `WALESGSModel`
- `max_cells`: per-rank cell budget enforced smoothly via continuous metric
  rescaling (`default 3_000_000`)

Constructors:
- `ResolutionConfig(; kwargs...)` defaults to the `:wmles` preset
- `ResolutionConfig(:dns; kwargs...)` selects the DNS preset
- `ResolutionConfig(:wmles; kwargs...)` selects the WMLES preset
"""
struct ResolutionConfig
    base_flow_tol::Float64
    wall_model::Bool
    bl_cells::Int32
    shock_capturing::Bool
    feature_cells::Int32
    wake_decay::Float64
    sgs_model::Bool
    max_cells::Int64
    gradation_rate::Float64
    ar_max::Float64
    h_min::Float64
    h_max::Float64
    coarsen_relax::Float64
    guard_hops::Int32
    split_ratio::Float64
    coarsen_ratio::Float64
    recycle_gain_margin::Float64
end

function ResolutionConfig(
    preset::Symbol = :wmles;
    base_flow_tol::Union{Nothing, Real} = nothing,
    wall_model::Union{Nothing, Bool} = nothing,
    bl_cells::Union{Nothing, Integer} = nothing,
    shock_capturing::Union{Nothing, Bool} = nothing,
    feature_cells::Union{Nothing, Integer} = nothing,
    wake_decay::Union{Nothing, Real} = nothing,
    sgs_model::Union{Nothing, Bool} = nothing,
    max_cells::Integer = 3_000_000,
    gradation_rate::Real = DEFAULT_GRADATION_RATE,
    ar_max::Real = DEFAULT_AR_MAX,
    h_min::Real = 0.0,
    h_max::Real = Inf,
    coarsen_relax::Real = DEFAULT_COARSEN_RELAX,
    guard_hops::Integer = DEFAULT_GUARD_HOPS,
    split_ratio::Real = DEFAULT_SPLIT_RATIO,
    coarsen_ratio::Real = DEFAULT_COARSEN_RATIO,
    recycle_gain_margin::Real = DEFAULT_RECYCLE_GAIN_MARGIN,
)
    preset in (:wmles, :dns) ||
        error("ResolutionConfig preset must be :wmles or :dns, got $(repr(preset)).")

    is_dns = preset === :dns
    tol_val = Float64(base_flow_tol === nothing ? (is_dns ? 1.0e-4 : 1.0e-3) : base_flow_tol)
    wm_val = wall_model === nothing ? !is_dns : wall_model
    bl_val = Int32(bl_cells === nothing ? (is_dns ? 32 : 12) : bl_cells)
    sc_val = shock_capturing === nothing ? !is_dns : shock_capturing
    fc_val = Int32(feature_cells === nothing ? (is_dns ? 16 : 8) : feature_cells)
    wd_val = Float64(wake_decay === nothing ? (is_dns ? 0.0 : 0.015) : wake_decay)
    sgs_val = sgs_model === nothing ? !is_dns : sgs_model
    mc_val = Int64(max_cells)
    gr_val = Float64(gradation_rate)
    ar_val = Float64(ar_max)
    hmin_val = Float64(h_min)
    hmax_val = Float64(h_max)
    cr_val = Float64(coarsen_relax)
    gh_val = Int32(guard_hops)
    sr_val = Float64(split_ratio)
    cor_val = Float64(coarsen_ratio)
    rgm_val = Float64(recycle_gain_margin)

    tol_val > 0.0 || error("ResolutionConfig requires base_flow_tol > 0.")
    bl_val >= Int32(1) || error("ResolutionConfig requires bl_cells >= 1.")
    fc_val >= Int32(1) || error("ResolutionConfig requires feature_cells >= 1.")
    wd_val >= 0.0 || error("ResolutionConfig requires wake_decay >= 0.")
    mc_val >= Int64(1) || error("ResolutionConfig requires max_cells >= 1.")
    gr_val > 0.0 || error("ResolutionConfig requires gradation_rate > 0.")
    ar_val >= 1.0 || error("ResolutionConfig requires ar_max >= 1.")
    hmin_val >= 0.0 || error("ResolutionConfig requires h_min >= 0.")
    hmax_val > 0.0 && hmax_val >= hmin_val || error("ResolutionConfig requires h_max >= h_min and h_max > 0.")
    0.0 <= cr_val <= 1.0 || error("ResolutionConfig requires coarsen_relax in [0, 1].")
    gh_val >= Int32(1) || error("ResolutionConfig requires guard_hops >= 1.")
    sr_val > 1.0 || error("ResolutionConfig requires split_ratio > 1.")
    0.0 < cor_val < 1.0 || error("ResolutionConfig requires coarsen_ratio in (0, 1).")
    rgm_val > 1.0 || error("ResolutionConfig requires recycle_gain_margin > 1.")

    return ResolutionConfig(
        tol_val,
        wm_val,
        bl_val,
        sc_val,
        fc_val,
        wd_val,
        sgs_val,
        mc_val,
        gr_val,
        ar_val,
        hmin_val,
        hmax_val,
        cr_val,
        gh_val,
        sr_val,
        cor_val,
        rgm_val,
    )
end

"""
    BaseFlowState

Strictly `L_ref`-free background / ambient flow state used by the adaptive
existence sensor `S_i` and smooth-wave normalization.
"""
struct BaseFlowState
    rho::Float64
    u::Float64
    v::Float64
    w::Float64
    p::Float64
    omega_x::Float64
    omega_y::Float64
    omega_z::Float64
    max_body_speed::Float64
end

function BaseFlowState(
    rho::Real,
    u::Real,
    v::Real,
    w::Real,
    p::Real;
    omega_x::Real = 0.0,
    omega_y::Real = 0.0,
    omega_z::Real = 0.0,
    max_body_speed::Real = 0.0,
)
    rf = Float64(rho)
    pf = Float64(p)
    mbs = Float64(max_body_speed)
    rf > 0.0 || error("BaseFlowState requires rho > 0.")
    pf > 0.0 || error("BaseFlowState requires p > 0.")
    mbs >= 0.0 || error("BaseFlowState requires max_body_speed >= 0.")
    return BaseFlowState(
        rf,
        Float64(u),
        Float64(v),
        Float64(w),
        pf,
        Float64(omega_x),
        Float64(omega_y),
        Float64(omega_z),
        mbs,
    )
end

function BaseFlowState(open_bc::UniformOpenBC; max_body_speed::Real = 0.0)
    return BaseFlowState(
        open_bc.rho,
        open_bc.u,
        open_bc.v,
        open_bc.w,
        open_bc.p;
        max_body_speed = max_body_speed,
    )
end

"""
    ResolutionField{VF}

Device-resident Structure-of-Arrays container holding the `L_ref`-free
existence sensor, local physics length scales, gradated isotropic and
anisotropic wall-layer spacing targets, temporal hysteresis memory, and
continuous `max_cells` budget scaling factor `budget_scale`.
"""
mutable struct ResolutionField{VF <: AbstractVector{Float64}}
    sensor_S::VF
    delta_bl::VF
    h_target::VF
    dn_target::VF
    dt_target::VF
    h_prev::VF
    budget_scale::Float64
    h_raw::VF
    phi_wall::VF
    wall_rw::VF
    l_nu::VF
    delta_shock::VF
    r_shock::VF
    l_entropy::VF
    r_vortex::VF
    eta_kolm::VF
    h_wave::VF
    psi_shock::VF
    wall_gx::VF
    wall_gy::VF
    wall_gz::VF
    h_tan_raw::VF
    dn_raw::VF
    h_tan_grad::VF
    h_tan_prev::VF
    scratch_a::VF
    scratch_b::VF
    scratch_c::VF
    has_prev::Bool
end

"""
    ResolutionField(backend, n_cells)

Allocate a `ResolutionField` for `n_cells` cells on `backend`.
"""
function ResolutionField(backend, n_cells::Integer)
    nc = Int(n_cells)
    z = zeros_device(backend, Float64, nc)
    h_prev = zeros_device(backend, Float64, nc)
    fill!(h_prev, Inf)
    h_tan_prev = zeros_device(backend, Float64, nc)
    fill!(h_tan_prev, Inf)
    return ResolutionField{typeof(z)}(
        z,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        h_prev,
        1.0,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        h_tan_prev,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        false,
    )
end

Base.length(field::ResolutionField) = length(field.h_target)

"""
    reset_resolution_hysteresis!(field::ResolutionField) -> ResolutionField

Clear stored previous-step metric memory so the next resolution evaluation does
not apply asymmetric temporal coarsening lag.
"""
function reset_resolution_hysteresis!(field::ResolutionField)
    fill!(field.h_prev, Inf)
    fill!(field.h_tan_prev, Inf)
    field.has_prev = false
    return field
end

"""
    ensure_resolution_field!(field::ResolutionField, n_cells::Integer) -> ResolutionField

Resize all device arrays in `field` on its current backend whenever `n_cells`
differs from `length(field)`, resetting temporal hysteresis on topology change.
"""
function ensure_resolution_field!(field::ResolutionField, n_cells::Integer)
    nc = Int(n_cells)
    length(field.h_target) == nc && return field
    backend = KernelAbstractions.get_backend(field.h_target)
    field.sensor_S = zeros_device(backend, Float64, nc)
    field.delta_bl = zeros_device(backend, Float64, nc)
    field.h_target = zeros_device(backend, Float64, nc)
    field.dn_target = zeros_device(backend, Float64, nc)
    field.dt_target = zeros_device(backend, Float64, nc)
    field.h_prev = zeros_device(backend, Float64, nc)
    fill!(field.h_prev, Inf)
    field.h_raw = zeros_device(backend, Float64, nc)
    field.phi_wall = zeros_device(backend, Float64, nc)
    field.wall_rw = zeros_device(backend, Float64, nc)
    field.l_nu = zeros_device(backend, Float64, nc)
    field.delta_shock = zeros_device(backend, Float64, nc)
    field.r_shock = zeros_device(backend, Float64, nc)
    field.l_entropy = zeros_device(backend, Float64, nc)
    field.r_vortex = zeros_device(backend, Float64, nc)
    field.eta_kolm = zeros_device(backend, Float64, nc)
    field.h_wave = zeros_device(backend, Float64, nc)
    field.psi_shock = zeros_device(backend, Float64, nc)
    field.wall_gx = zeros_device(backend, Float64, nc)
    field.wall_gy = zeros_device(backend, Float64, nc)
    field.wall_gz = zeros_device(backend, Float64, nc)
    field.h_tan_raw = zeros_device(backend, Float64, nc)
    field.dn_raw = zeros_device(backend, Float64, nc)
    field.h_tan_grad = zeros_device(backend, Float64, nc)
    field.h_tan_prev = zeros_device(backend, Float64, nc)
    fill!(field.h_tan_prev, Inf)
    field.scratch_a = zeros_device(backend, Float64, nc)
    field.scratch_b = zeros_device(backend, Float64, nc)
    field.scratch_c = zeros_device(backend, Float64, nc)
    field.has_prev = false
    field.budget_scale = 1.0
    return field
end

"""
    free_resolution_field!(field::ResolutionField)

Release device buffers owned by `field` back to the GPU memory pool.
"""
function free_resolution_field!(field::ResolutionField)
    free_device_array!(field.sensor_S)
    free_device_array!(field.delta_bl)
    free_device_array!(field.h_target)
    free_device_array!(field.dn_target)
    free_device_array!(field.dt_target)
    free_device_array!(field.h_prev)
    free_device_array!(field.h_raw)
    free_device_array!(field.phi_wall)
    free_device_array!(field.wall_rw)
    free_device_array!(field.l_nu)
    free_device_array!(field.delta_shock)
    free_device_array!(field.r_shock)
    free_device_array!(field.l_entropy)
    free_device_array!(field.r_vortex)
    free_device_array!(field.eta_kolm)
    free_device_array!(field.h_wave)
    free_device_array!(field.psi_shock)
    free_device_array!(field.wall_gx)
    free_device_array!(field.wall_gy)
    free_device_array!(field.wall_gz)
    free_device_array!(field.h_tan_raw)
    free_device_array!(field.dn_raw)
    free_device_array!(field.h_tan_grad)
    free_device_array!(field.h_tan_prev)
    free_device_array!(field.scratch_a)
    free_device_array!(field.scratch_b)
    free_device_array!(field.scratch_c)
    return nothing
end

"""
    eval_sdf_with_curvature(sdf, x, y, z, h_local=0.0) -> (phi, gx, gy, gz, R_w)

Evaluate the fluid signed distance `phi`, unit inward fluid gradient
`(gx, gy, gz)`, and nearest-surface minimum curvature radius `R_w = 1 / kappa_max`
(`Inf` for planar walls and `EmptySDF`) on-device.

Built-in `AbstractFluidSDF` primitives use exact analytical principal curvature
radii; arbitrary custom `AbstractFluidSDF` subtypes fall back to a scale-invariant
tangent-plane Weingarten finite-difference shape operator.
"""
@inline eval_sdf_with_curvature(::EmptySDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0) =
    (Inf, 0.0, 0.0, 0.0, Inf)

@inline function eval_sdf_with_curvature(s::PlaneSDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0)
    phi, gx, gy, gz = eval_sdf(s, x, y, z)
    return (phi, gx, gy, gz, Inf)
end

@inline function eval_sdf_with_curvature(s::SphereObstacleSDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0)
    phi, gx, gy, gz = eval_sdf(s, x, y, z)
    return (phi, gx, gy, gz, s.radius)
end

@inline function eval_sdf_with_curvature(s::CylinderDuctSDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0)
    phi, gx, gy, gz = eval_sdf(s, x, y, z)
    return (phi, gx, gy, gz, s.radius)
end

@inline function eval_sdf_with_curvature(s::CylinderObstacleSDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0)
    phi, gx, gy, gz = eval_sdf(s, x, y, z)
    return (phi, gx, gy, gz, s.radius)
end

@inline function eval_sdf_with_curvature(s::CapsuleObstacleSDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0)
    phi, gx, gy, gz = eval_sdf(s, x, y, z)
    return (phi, gx, gy, gz, s.radius)
end

@inline function eval_sdf_with_curvature(s::StadiumObstacleSDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0)
    phi, gx, gy, gz = eval_sdf(s, x, y, z)
    rw = abs(x) <= s.half_length ? Inf : s.radius
    return (phi, gx, gy, gz, rw)
end

@inline function eval_sdf_with_curvature(s::RoundedPlateObstacleSDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0)
    phi, gx, gy, gz = eval_sdf(s, x, y, z)
    rw = (abs(x) <= s.half_length && abs(y) <= s.half_width) ? Inf : s.radius
    return (phi, gx, gy, gz, rw)
end

@inline function eval_sdf_with_curvature(rb::RigidBodySDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0)
    lx, ly, lz = quat_inv_rotate_vec(rb.quat, x - rb.cx, y - rb.cy, z - rb.cz)
    phi, lgx, lgy, lgz, rw = eval_sdf_with_curvature(rb.inner, lx, ly, lz, h_local)
    gx, gy, gz = quat_rotate_vec(rb.quat, lgx, lgy, lgz)
    return (phi, gx, gy, gz, rw)
end

@inline function _eval_composite_curvature_tuple(::Tuple{}, x::Float64, y::Float64, z::Float64, h_local::Float64)
    return (Inf, 0.0, 0.0, 0.0, Inf)
end

@inline function _eval_composite_curvature_tuple(t::Tuple, x::Float64, y::Float64, z::Float64, h_local::Float64)
    phi1, gx1, gy1, gz1, rw1 = eval_sdf_with_curvature(first(t), x, y, z, h_local)
    phi2, gx2, gy2, gz2, rw2 = _eval_composite_curvature_tuple(Base.tail(t), x, y, z, h_local)
    if phi1 <= phi2
        return (phi1, gx1, gy1, gz1, rw1)
    else
        return (phi2, gx2, gy2, gz2, rw2)
    end
end

@inline eval_sdf_with_curvature(c::CompositeSDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0) =
    _eval_composite_curvature_tuple(c.components, x, y, z, h_local)

@inline function eval_sdf_with_curvature(sdf::AbstractFluidSDF, x::Float64, y::Float64, z::Float64, h_local::Float64 = 0.0)
    phi, gx, gy, gz = eval_sdf(sdf, x, y, z)
    if !isfinite(phi)
        return (Inf, 0.0, 0.0, 0.0, Inf)
    end
    n_sq = gx * gx + gy * gy + gz * gz
    if n_sq <= 1.0e-24
        return (phi, gx, gy, gz, Inf)
    end
    if abs(gx) < 0.9
        t1x, t1y, t1z = 0.0, -gz, gy
    else
        t1x, t1y, t1z = -gz, 0.0, gx
    end
    inv_t1 = 1.0 / sqrt(max(t1x * t1x + t1y * t1y + t1z * t1z, 1.0e-30))
    t1x *= inv_t1; t1y *= inv_t1; t1z *= inv_t1
    t2x = gy * t1z - gz * t1y
    t2y = gz * t1x - gx * t1z
    t2z = gx * t1y - gy * t1x

    xw = x - phi * gx
    yw = y - phi * gy
    zw = z - phi * gz
    h_scale = h_local > 0.0 ? h_local : max(abs(phi), 1.0e-6)
    eps_fd = max(1.0e-4 * h_scale, 1.0e-12 * max(h_scale, 1.0))
    inv_2eps = 0.5 / eps_fd

    _, n1px, n1py, n1pz = eval_sdf(sdf, xw + eps_fd * t1x, yw + eps_fd * t1y, zw + eps_fd * t1z)
    _, n1mx, n1my, n1mz = eval_sdf(sdf, xw - eps_fd * t1x, yw - eps_fd * t1y, zw - eps_fd * t1z)
    _, n2px, n2py, n2pz = eval_sdf(sdf, xw + eps_fd * t2x, yw + eps_fd * t2y, zw + eps_fd * t2z)
    _, n2mx, n2my, n2mz = eval_sdf(sdf, xw - eps_fd * t2x, yw - eps_fd * t2y, zw - eps_fd * t2z)

    dn1x = (n1px - n1mx) * inv_2eps
    dn1y = (n1py - n1my) * inv_2eps
    dn1z = (n1pz - n1mz) * inv_2eps
    dn2x = (n2px - n2mx) * inv_2eps
    dn2y = (n2py - n2my) * inv_2eps
    dn2z = (n2pz - n2mz) * inv_2eps

    s11 = dn1x * t1x + dn1y * t1y + dn1z * t1z
    s22 = dn2x * t2x + dn2y * t2y + dn2z * t2z
    s12 = 0.5 * ((dn1x * t2x + dn1y * t2y + dn1z * t2z) + (dn2x * t1x + dn2y * t1y + dn2z * t1z))
    disc = sqrt((s11 - s22) * (s11 - s22) + 4.0 * s12 * s12)
    kappa_max = 0.5 * (abs(s11 + s22) + disc)
    rw = kappa_max > 1.0e-12 / max(h_scale, 1.0e-30) ? (1.0 / kappa_max) : Inf
    return (phi, gx, gy, gz, rw)
end

@inline function _min_wall_portal_tuple(
    ::Tuple{},
    x::Float64,
    y::Float64,
    z::Float64,
    phi::Float64,
    gx::Float64,
    gy::Float64,
    gz::Float64,
    rw::Float64,
)
    return (phi, gx, gy, gz, rw)
end

@inline function _min_wall_portal_tuple(
    portals::Tuple,
    x::Float64,
    y::Float64,
    z::Float64,
    phi::Float64,
    gx::Float64,
    gy::Float64,
    gz::Float64,
    rw::Float64,
)
    p = first(portals)
    if p.tag == FACE_SOLID_WALL
        phi_p = -(p.nx * x + p.ny * y + p.nz * z + p.d)
        if phi_p < phi
            phi = phi_p
            gx = -p.nx
            gy = -p.ny
            gz = -p.nz
            rw = Inf
        end
    end
    return _min_wall_portal_tuple(Base.tail(portals), x, y, z, phi, gx, gy, gz, rw)
end

"""
    eval_wall_distance_and_curvature(domain, sdf, x, y, z, h_local=0.0) -> (phi, gx, gy, gz, R_w)

Evaluate the minimum signed distance `phi`, unit inward normal `(gx, gy, gz)`,
and nearest-surface curvature radius `R_w` across both `sdf` and any planar
`FACE_SOLID_WALL` boundaries or portals of `domain`.
"""
@inline function eval_wall_distance_and_curvature(
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    x::Float64,
    y::Float64,
    z::Float64,
    h_local::Float64 = 0.0,
)
    phi, gx, gy, gz, rw = eval_sdf_with_curvature(sdf, x, y, z, h_local)
    if !is_unbounded_x(domain)
        if domain.tag_xmin == FACE_SOLID_WALL
            d = x - domain.xmin
            if d < phi
                phi = d; gx = 1.0; gy = 0.0; gz = 0.0; rw = Inf
            end
        end
        if domain.tag_xmax == FACE_SOLID_WALL
            d = domain.xmax - x
            if d < phi
                phi = d; gx = -1.0; gy = 0.0; gz = 0.0; rw = Inf
            end
        end
    end
    if !is_unbounded_y(domain)
        if domain.tag_ymin == FACE_SOLID_WALL
            d = y - domain.ymin
            if d < phi
                phi = d; gx = 0.0; gy = 1.0; gz = 0.0; rw = Inf
            end
        end
        if domain.tag_ymax == FACE_SOLID_WALL
            d = domain.ymax - y
            if d < phi
                phi = d; gx = 0.0; gy = -1.0; gz = 0.0; rw = Inf
            end
        end
    end
    if !is_unbounded_z(domain)
        if domain.tag_zmin == FACE_SOLID_WALL
            d = z - domain.zmin
            if d < phi
                phi = d; gx = 0.0; gy = 0.0; gz = 1.0; rw = Inf
            end
        end
        if domain.tag_zmax == FACE_SOLID_WALL
            d = domain.zmax - z
            if d < phi
                phi = d; gx = 0.0; gy = 0.0; gz = -1.0; rw = Inf
            end
        end
    end
    return _min_wall_portal_tuple(domain.extra_portals, x, y, z, phi, gx, gy, gz, rw)
end

@inline function cell_characteristic_length(vol::Float64, dim::Int32, slab_thickness::Float64)
    v = max(vol, 1.0e-30)
    if dim == Int32(2)
        return sqrt(v / max(slab_thickness, 1.0e-30))
    else
        return cbrt(v)
    end
end

"""
    detect_mesh_dimension(gen_x, gen_y, gen_z, domain; n_owned=length(gen_x), comm=nothing) -> (dim::Int32, slab_thickness::Float64, slab_axis::Int32)

Determine in an `L_ref`-free, scale-invariant manner whether the generator cloud
is a 1-layer extruded 2D slab (`dim = 2`, returning the finite extruded thickness
`slab_thickness` and axis index `1|2|3`) or a full 3D discretization (`dim = 3`,
`slab_thickness = 1.0`, `slab_axis = 0`). When `comm` is provided, reduces
coordinate extrema globally across MPI ranks so all ranks agree identically.
"""
function detect_mesh_dimension(
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    domain::AbstractDomain;
    n_owned::Integer = length(gen_x),
    comm::Union{Nothing, MPI.Comm} = nothing,
)
    if is_unbounded_x(domain) && is_unbounded_y(domain) && is_unbounded_z(domain)
        return (Int32(3), 1.0, Int32(0))
    end
    n_eff = min(max(Int(n_owned), 0), length(gen_x))
    backend = KernelAbstractions.get_backend(gen_x)
    if comm === nothing
        n_eff <= 1 && return (Int32(3), 1.0, Int32(0))
        x0, x1, y0, y1, z0, z1 = reduce_bbox3d(backend, gen_x, gen_y, gen_z; n = n_eff)
        span_x = x1 - x0
        span_y = y1 - y0
        span_z = z1 - z0
    else
        x0, x1, y0, y1, z0, z1 = n_eff > 0 ?
            reduce_bbox3d(backend, gen_x, gen_y, gen_z; n = n_eff) :
            (Inf, -Inf, Inf, -Inf, Inf, -Inf)
        loc_pack = Float64[x0, y0, z0, -x1, -y1, -z1, -Float64(n_eff)]
        glob_min = MPI.Allreduce(loc_pack, MPI.MIN, comm)
        if (-glob_min[7]) <= 0.0
            return (Int32(3), 1.0, Int32(0))
        end
        span_x = (-glob_min[4]) - glob_min[1]
        span_y = (-glob_min[5]) - glob_min[2]
        span_z = (-glob_min[6]) - glob_min[3]
    end

    if !is_unbounded_z(domain)
        lz = domain.zmax - domain.zmin
        if isfinite(lz) && lz > 0.0 && span_z <= 1.0e-6 * lz && (span_x > 1.0e-6 * lz || span_y > 1.0e-6 * lz)
            return (Int32(2), lz, Int32(3))
        end
    end
    if !is_unbounded_y(domain)
        ly = domain.ymax - domain.ymin
        if isfinite(ly) && ly > 0.0 && span_y <= 1.0e-6 * ly && (span_x > 1.0e-6 * ly || span_z > 1.0e-6 * ly)
            return (Int32(2), ly, Int32(2))
        end
    end
    if !is_unbounded_x(domain)
        lx = domain.xmax - domain.xmin
        if isfinite(lx) && lx > 0.0 && span_x <= 1.0e-6 * lx && (span_y > 1.0e-6 * lx || span_z > 1.0e-6 * lx)
            return (Int32(2), lx, Int32(1))
        end
    end
    return (Int32(3), 1.0, Int32(0))
end

@kernel function velocity_perturbation_sq_kernel!(
    du_sq,
    @Const(u),
    @Const(v),
    @Const(w),
    ub::Float64,
    vb::Float64,
    wb::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        du = u[c] - ub
        dv = v[c] - vb
        dw = w[c] - wb
        du_sq[c] = du * du + dv * dv + dw * dw
    end
end

@kernel function compute_existence_sensor_kernel!(
    sensor_S,
    @Const(rho),
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(p),
    @Const(du_dy),
    @Const(du_dz),
    @Const(dv_dx),
    @Const(dv_dz),
    @Const(dw_dx),
    @Const(dw_dy),
    @Const(volumes),
    base_flow::BaseFlowState,
    inv_gamma::Float64,
    u_scale::Float64,
    dim::Int32,
    slab_thickness::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        ri = max(rho[c], 1.0e-30)
        pi = max(p[c], 1.0e-30)
        dp_abs = abs(pi - base_flow.p)
        s_p_thermo = dp_abs / base_flow.p
        s_p_dyn = dp_abs / (base_flow.rho * u_scale * u_scale)

        du = u[c] - base_flow.u
        dv = v[c] - base_flow.v
        dw = w[c] - base_flow.w
        s_u = sqrt(du * du + dv * dv + dw * dw) / u_scale

        wx = (dw_dy[c] - dv_dz[c]) - base_flow.omega_x
        wy = (du_dz[c] - dw_dx[c]) - base_flow.omega_y
        wz = (dv_dx[c] - du_dy[c]) - base_flow.omega_z
        h_c = cell_characteristic_length(volumes[c], dim, slab_thickness)
        s_omega = sqrt(wx * wx + wy * wy + wz * wz) * h_c / u_scale

        s_entropy = abs(inv_gamma * log(pi / base_flow.p) - log(ri / base_flow.rho))
        s_rho = abs(ri - base_flow.rho) / base_flow.rho

        sensor_S[c] = max(
            max(s_p_thermo, s_p_dyn),
            max(max(s_u, s_omega), max(s_entropy, s_rho)),
        )
    end
end

"""
    compute_existence_sensor!(sensor_S, prim, grads, volumes, eos, base_flow, dim, slab_thickness; scratch=nothing, u_scale_override=0.0, n_owned=length(sensor_S), comm=nothing) -> (sensor_S, u_scale)

Evaluate the strictly `L_ref`-free dimensionless existence sensor `S_i` on-device:
`S_i = max(|p - p_b|/p_b, |p - p_b|/(rho_b U_scale^2), ||u - u_b||/U_scale, ||omega - omega_b||*h_i/U_scale, |s - s_b|/c_p, |rho - rho_b|/rho_b)`
with `U_scale = max(||u_b||, max_body_speed, max_i ||u_i - u_b||)`, falling back
to the ambient sound speed `c_b` for quiescent / pure-acoustic states. When
`comm` is provided, reduces `max_i ||u_i - u_b||` globally across MPI ranks.
"""
function compute_existence_sensor!(
    sensor_S::AbstractVector{Float64},
    prim::PrimitiveState,
    grads::PrimitiveGradients,
    volumes::AbstractVector{Float64},
    eos::IdealGasEOS,
    base_flow::BaseFlowState,
    dim::Int32,
    slab_thickness::Float64;
    scratch::Union{Nothing, AbstractVector{Float64}} = nothing,
    u_scale_override::Float64 = 0.0,
    n_owned::Integer = length(sensor_S),
    comm::Union{Nothing, MPI.Comm} = nothing,
)
    n_cells = min(max(Int(n_owned), 0), length(sensor_S))
    c_base = eos_sound_speed(eos, base_flow.rho, base_flow.p)
    u_base_mag = sqrt(base_flow.u^2 + base_flow.v^2 + base_flow.w^2)
    if n_cells == 0 && comm === nothing
        u_kin = max(u_base_mag, base_flow.max_body_speed)
        u_scale = u_scale_override > 0.0 ? u_scale_override : (u_kin > 1.0e-12 * c_base ? u_kin : c_base)
        return (sensor_S, u_scale)
    end

    backend = KernelAbstractions.get_backend(sensor_S)
    if u_scale_override > 0.0
        u_scale = u_scale_override
    else
        max_du = if n_cells > 0
            du_buf = scratch === nothing ? allocate_device(backend, Float64, n_cells) : scratch
            velocity_perturbation_sq_kernel!(backend)(
                du_buf,
                prim.u, prim.v, prim.w,
                base_flow.u, base_flow.v, base_flow.w;
                ndrange = n_cells,
            )
            sqrt(max(Float64(maximum(view(du_buf, 1:n_cells))), 0.0))
        else
            0.0
        end
        if comm !== nothing
            max_du = Float64(MPI.Allreduce(max_du, MPI.MAX, comm))
        end
        u_kin = max(max(u_base_mag, base_flow.max_body_speed), max_du)
        u_scale = u_kin > 1.0e-12 * c_base ? u_kin : c_base
    end

    if n_cells > 0
        compute_existence_sensor_kernel!(backend)(
            sensor_S,
            prim.rho, prim.u, prim.v, prim.w, prim.p,
            grads.du_dy, grads.du_dz, grads.dv_dx, grads.dv_dz, grads.dw_dx, grads.dw_dy,
            volumes,
            base_flow,
            1.0 / eos.gamma,
            u_scale,
            dim,
            slab_thickness;
            ndrange = n_cells,
        )
    end
    return (sensor_S, u_scale)
end

@kernel function compute_wall_observables_kernel!(
    phi_wall,
    wall_rw,
    wall_gx,
    wall_gy,
    wall_gz,
    l_nu,
    is_wall_adj,
    is_rot_bl,
    @Const(rho),
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(p),
    @Const(T),
    @Const(du_dy),
    @Const(du_dz),
    @Const(dv_dx),
    @Const(dv_dz),
    @Const(dw_dx),
    @Const(dw_dy),
    @Const(volumes),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(face_tag),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_cx),
    @Const(face_cy),
    @Const(face_cz),
    @Const(face_wn),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    eos::IdealGasEOS,
    wall_bc::AbstractWallBC,
    u_scale::Float64,
    dim::Int32,
    slab_thickness::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        cx = centroid_x[c]
        cy = centroid_y[c]
        cz = centroid_z[c]
        h_c = cell_characteristic_length(volumes[c], dim, slab_thickness)
        phi, gx, gy, gz, rw = eval_wall_distance_and_curvature(domain, sdf, cx, cy, cz, h_c)
        phi_wall[c] = phi
        wall_rw[c] = rw
        wall_gx[c] = gx
        wall_gy[c] = gy
        wall_gz[c] = gz

        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        viscous_wall = eos.mu > 0.0 && (is_noslip_wall(wall_bc) || is_wmles_wall(wall_bc))
        wmles_bc = wmles_model_bc(wall_bc)
        has_wall = false
        l_nu_min = Inf
        uw_ref = 0.0
        vw_ref = 0.0
        ww_ref = 0.0
        n_wall_faces = Int32(0)

        uc = u[c]; vc = v[c]; wc = w[c]
        pc = max(p[c], 1.0e-30)
        Tc = max(T[c], 1.0e-12)
        cp = eos_cp(eos)
        r_rec = cbrt(eos.Pr)

        for idx in s:e
            f = cell_face_ids[idx]
            if face_tag[f] == FACE_SOLID_WALL
                has_wall = true
                nx = face_nx[f]; ny = face_ny[f]; nz = face_nz[f]
                fcx = face_cx[f]; fcy = face_cy[f]; fcz = face_cz[f]
                wn = face_wn[f]
                uw, vw, ww = eval_wall_velocity(wall_bc, fcx, fcy, fcz, nx, ny, nz, wn)
                uw_ref += uw; vw_ref += vw; ww_ref += ww
                n_wall_faces += Int32(1)

                if viscous_wall
                    dw_n = (fcx - cx) * nx + (fcy - cy) * ny + (fcz - cz) * nz
                    y_w = dw_n > 1.0e-15 * max(h_c, 1.0e-30) ? dw_n : max(phi, 1.0e-30)
                    ux_rel = uc - uw
                    uy_rel = vc - vw
                    uz_rel = wc - ww
                    un_rel = ux_rel * nx + uy_rel * ny + uz_rel * nz
                    utx = ux_rel - un_rel * nx
                    uty = uy_rel - un_rel * ny
                    utz = uz_rel - un_rel * nz
                    U_par = sqrt(utx * utx + uty * uty + utz * utz)

                    if U_par > 1.0e-15 * max(u_scale, 1.0e-30) && y_w > 0.0
                        T_rec = Tc + r_rec * 0.5 * U_par * U_par / cp
                        T_wall = if is_isothermal_wall(wall_bc)
                            eval_wall_temperature(wall_bc)
                        elseif is_wmles_wall(wall_bc) && wmles_bc.is_isothermal
                            wmles_bc.T_wall
                        else
                            T_rec
                        end
                        rho_w = max(pc / (eos.R_gas * max(T_wall, 1.0e-12)), 1.0e-30)
                        U_vd = van_driest_velocity(U_par, Tc, T_wall, T_rec)
                        u_tau = solve_spalding_utau(
                            U_vd, y_w, rho_w, eos.mu,
                            wmles_bc.kappa_vk, wmles_bc.B_log, wmles_bc.tol, wmles_bc.max_iters,
                        )
                        if u_tau > 1.0e-30
                            l_nu_f = (eos.mu / rho_w) / u_tau
                            if l_nu_f < l_nu_min
                                l_nu_min = l_nu_f
                            end
                        end
                    end
                end
            end
        end

        l_nu[c] = l_nu_min
        is_wall_adj[c] = has_wall ? 1.0 : 0.0

        wx = dw_dy[c] - dv_dz[c]
        wy = du_dz[c] - dw_dx[c]
        wz = dv_dx[c] - du_dy[c]
        omega_mag = sqrt(wx * wx + wy * wy + wz * wz)

        if isfinite(phi) && phi > 0.0
            if n_wall_faces > Int32(0)
                inv_nw = 1.0 / Float64(n_wall_faces)
                dux = uc - uw_ref * inv_nw
                duy = vc - vw_ref * inv_nw
                duz = wc - ww_ref * inv_nw
            else
                dux = uc; duy = vc; duz = wc
            end
            u_rel_mag = sqrt(dux * dux + duy * duy + duz * duz)
            u_loc = min(u_scale, max(u_rel_mag, 1.0e-3 * u_scale))
            rot_flag = (omega_mag * phi >= 0.055 * u_loc) ||
                (has_wall && isfinite(l_nu_min)) ||
                (has_wall && omega_mag * h_c >= 0.02 * u_loc)
            is_rot_bl[c] = rot_flag ? 1.0 : 0.0
        else
            is_rot_bl[c] = 0.0
        end
    end
end

@kernel function bl_outward_connect_sweep_kernel!(
    conn_dst,
    changed,
    @Const(conn_src),
    @Const(is_rot_bl),
    @Const(phi_wall),
    @Const(wall_gx),
    @Const(wall_gy),
    @Const(wall_gz),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_dist),
)
    c = Int32(@index(Global))
    @inbounds begin
        cur = conn_src[c]
        if cur > 0.5 || is_rot_bl[c] < 0.5
            conn_dst[c] = cur
            changed[c] = 0.0
            return
        end
        phi_c = phi_wall[c]
        gxc = wall_gx[c]; gyc = wall_gy[c]; gzc = wall_gz[c]
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        connected = false
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag != FACE_INTERIOR && tag != FACE_PERIODIC
                continue
            end
            o = face_owner[f]
            nb = face_neighbor[f]
            if nb <= Int32(0) || o == nb
                continue
            end
            j = cell_face_sign[idx] == Int8(1) ? nb : o
            if conn_src[j] < 0.5
                continue
            end
            if phi_wall[j] >= phi_c
                continue
            end
            if gxc * wall_gx[j] + gyc * wall_gy[j] + gzc * wall_gz[j] <= 0.5
                continue
            end
            df = face_dist[f]
            dx_on = df * face_nx[f] + (centroid_x[nb] - gen_x[nb]) - (centroid_x[o] - gen_x[o])
            dy_on = df * face_ny[f] + (centroid_y[nb] - gen_y[nb]) - (centroid_y[o] - gen_y[o])
            dz_on = df * face_nz[f] + (centroid_z[nb] - gen_z[nb]) - (centroid_z[o] - gen_z[o])
            sgn = Float64(cell_face_sign[idx])
            dx_ji = -sgn * dx_on
            dy_ji = -sgn * dy_on
            dz_ji = -sgn * dz_on
            d_mag = sqrt(dx_ji * dx_ji + dy_ji * dy_ji + dz_ji * dz_ji)
            if d_mag > 1.0e-30 && (dx_ji * gxc + dy_ji * gyc + dz_ji * gzc) > 0.25 * d_mag
                connected = true
                break
            end
        end
        conn_dst[c] = connected ? 1.0 : 0.0
        changed[c] = connected ? 1.0 : 0.0
    end
end

@kernel function init_bl_delta_kernel!(
    delta_dst,
    @Const(wall_conn),
    @Const(phi_wall),
    @Const(volumes),
    dim::Int32,
    slab_thickness::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        if wall_conn[c] > 0.5 && isfinite(phi_wall[c])
            h_c = cell_characteristic_length(volumes[c], dim, slab_thickness)
            delta_dst[c] = phi_wall[c] + 0.5 * h_c
        else
            delta_dst[c] = 0.0
        end
    end
end

@kernel function bl_inward_max_sweep_kernel!(
    delta_dst,
    changed,
    @Const(delta_src),
    @Const(wall_conn),
    @Const(phi_wall),
    @Const(wall_gx),
    @Const(wall_gy),
    @Const(wall_gz),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_dist),
)
    c = Int32(@index(Global))
    @inbounds begin
        cur = delta_src[c]
        if wall_conn[c] < 0.5
            delta_dst[c] = 0.0
            changed[c] = 0.0
            return
        end
        phi_c = phi_wall[c]
        gxc = wall_gx[c]; gyc = wall_gy[c]; gzc = wall_gz[c]
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        best = cur
        found_tight = false
        best_loose_align = 0.25
        best_loose_val = cur

        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag != FACE_INTERIOR && tag != FACE_PERIODIC
                continue
            end
            o = face_owner[f]
            nb = face_neighbor[f]
            if nb <= Int32(0) || o == nb
                continue
            end
            j = cell_face_sign[idx] == Int8(1) ? nb : o
            if wall_conn[j] < 0.5 || phi_wall[j] <= phi_c
                continue
            end
            if gxc * wall_gx[j] + gyc * wall_gy[j] + gzc * wall_gz[j] <= 0.5
                continue
            end
            df = face_dist[f]
            dx_on = df * face_nx[f] + (centroid_x[nb] - gen_x[nb]) - (centroid_x[o] - gen_x[o])
            dy_on = df * face_ny[f] + (centroid_y[nb] - gen_y[nb]) - (centroid_y[o] - gen_y[o])
            dz_on = df * face_nz[f] + (centroid_z[nb] - gen_z[nb]) - (centroid_z[o] - gen_z[o])
            sgn = Float64(cell_face_sign[idx])
            dx = sgn * dx_on
            dy = sgn * dy_on
            dz = sgn * dz_on
            d_mag = sqrt(dx * dx + dy * dy + dz * dz)
            if d_mag <= 1.0e-30
                continue
            end
            align = (dx * gxc + dy * gyc + dz * gzc) / d_mag
            dj = delta_src[j]
            if align >= 0.55
                found_tight = true
                if dj > best
                    best = dj
                end
            elseif align > best_loose_align
                best_loose_align = align
                best_loose_val = dj
            end
        end

        if !found_tight && best_loose_val > best
            best = best_loose_val
        end
        delta_dst[c] = best
        changed[c] = (best - cur) > 1.0e-14 * max(best, 1.0e-30) ? 1.0 : 0.0
    end
end

@kernel function seed_wall_connection_kernel!(
    wall_conn,
    @Const(is_wall_adj),
    @Const(is_rot_bl),
)
    c = Int32(@index(Global))
    @inbounds begin
        wall_conn[c] = (is_wall_adj[c] > 0.5 && is_rot_bl[c] > 0.5) ? 1.0 : 0.0
    end
end

"""
    compute_bl_thickness!(field, prim, grads, step, eos, domain, sdf, u_scale, dim, slab_thickness; wall_bc=NoSlipAdiabaticWallBC(), max_sweeps=256, halo=nothing, comm=nothing)

Compute on-device wall distance `phi_wall`, wall curvature radius `wall_rw`,
viscous length `l_nu`, and local boundary-layer thickness `delta_bl` via outward
wall-connected rotational labeling along `+grad(phi)` followed by inward CSR
`max(phi)` propagation along `-grad(phi)`. Supports Julia-side MPI halo
synchronization when `halo` and/or `comm` are provided.
"""
function compute_bl_thickness!(
    field::ResolutionField,
    prim::PrimitiveState,
    grads::PrimitiveGradients,
    step::MovingVoronoiStep,
    eos::IdealGasEOS,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    u_scale::Float64,
    dim::Int32,
    slab_thickness::Float64;
    wall_bc::AbstractWallBC = NoSlipAdiabaticWallBC(),
    max_sweeps::Integer = 256,
    halo = nothing,
    comm::Union{Nothing, MPI.Comm} = nothing,
)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    active_comm = comm !== nothing ? comm : (halo !== nothing ? halo.comm : nothing)
    if n_cells == 0 && active_comm === nothing
        return field
    end
    backend = KernelAbstractions.get_backend(field.h_target)

    is_wall_adj = field.scratch_a
    is_rot_bl = field.scratch_b
    wall_conn_a = field.scratch_c
    wall_conn_b = field.h_tan_grad
    changed_buf = field.dn_raw

    if n_cells > 0
        compute_wall_observables_kernel!(backend)(
            field.phi_wall,
            field.wall_rw,
            field.wall_gx,
            field.wall_gy,
            field.wall_gz,
            field.l_nu,
            is_wall_adj,
            is_rot_bl,
            prim.rho, prim.u, prim.v, prim.w, prim.p, prim.T,
            grads.du_dy, grads.du_dz, grads.dv_dx, grads.dv_dz, grads.dw_dx, grads.dw_dy,
            step.vol_mid,
            step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
            graph.cell_face_offsets, graph.cell_face_ids,
            graph.face_tag, graph.face_nx, graph.face_ny, graph.face_nz,
            graph.face_cx, graph.face_cy, graph.face_cz,
            step.face_wn,
            domain,
            sdf,
            eos,
            wall_bc,
            u_scale,
            dim,
            slab_thickness;
            ndrange = n_cells,
        )

        seed_wall_connection_kernel!(backend)(
            wall_conn_a,
            is_wall_adj,
            is_rot_bl;
            ndrange = n_cells,
        )
    end

    if halo !== nothing
        exchange_packed_halos!((field.phi_wall, field.wall_gx, field.wall_gy, field.wall_gz, is_rot_bl), halo)
    end

    has_seed = n_cells > 0 ? Float64(maximum(view(wall_conn_a, 1:n_cells))) : 0.0
    if active_comm !== nothing
        has_seed = Float64(MPI.Allreduce(has_seed, MPI.MAX, active_comm))
    end
    if has_seed < 0.5
        fill!(field.delta_bl, 0.0)
        return field
    end

    n_global = active_comm === nothing ? n_cells : Int(MPI.Allreduce(Int64(n_cells), MPI.SUM, active_comm))
    n_sweeps = min(max(Int(max_sweeps), 16), max(n_global, 16))
    src_conn = wall_conn_a
    dst_conn = wall_conn_b
    for sw in 1:n_sweeps
        if halo !== nothing
            exchange_halo!(src_conn, halo)
        end
        if n_cells > 0
            bl_outward_connect_sweep_kernel!(backend)(
                dst_conn,
                changed_buf,
                src_conn,
                is_rot_bl,
                field.phi_wall,
                field.wall_gx, field.wall_gy, field.wall_gz,
                step.gen_x_mid, step.gen_y_mid, step.gen_z_mid,
                step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
                graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
                graph.face_owner, graph.face_neighbor, graph.face_tag,
                graph.face_nx, graph.face_ny, graph.face_nz,
                step.face_dist;
                ndrange = n_cells,
            )
        end
        src_conn, dst_conn = dst_conn, src_conn
        if sw <= 2 || sw % 4 == 0 || sw == n_sweeps
            chg = n_cells > 0 ? Float64(maximum(view(changed_buf, 1:n_cells))) : 0.0
            if active_comm !== nothing
                chg = Float64(MPI.Allreduce(chg, MPI.MAX, active_comm))
            end
            if chg < 0.5
                break
            end
        end
    end

    if halo !== nothing
        exchange_halo!(src_conn, halo)
    end

    delta_src = field.delta_bl
    delta_dst = dst_conn
    if n_cells > 0
        init_bl_delta_kernel!(backend)(
            delta_src,
            src_conn,
            field.phi_wall,
            step.vol_mid,
            dim,
            slab_thickness;
            ndrange = n_cells,
        )
    end

    for sw in 1:n_sweeps
        if halo !== nothing
            exchange_halo!(delta_src, halo)
        end
        if n_cells > 0
            bl_inward_max_sweep_kernel!(backend)(
                delta_dst,
                changed_buf,
                delta_src,
                src_conn,
                field.phi_wall,
                field.wall_gx, field.wall_gy, field.wall_gz,
                step.gen_x_mid, step.gen_y_mid, step.gen_z_mid,
                step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
                graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
                graph.face_owner, graph.face_neighbor, graph.face_tag,
                graph.face_nx, graph.face_ny, graph.face_nz,
                step.face_dist;
                ndrange = n_cells,
            )
        end
        delta_src, delta_dst = delta_dst, delta_src
        if sw <= 2 || sw % 4 == 0 || sw == n_sweeps
            chg = n_cells > 0 ? Float64(maximum(view(changed_buf, 1:n_cells))) : 0.0
            if active_comm !== nothing
                chg = Float64(MPI.Allreduce(chg, MPI.MAX, active_comm))
            end
            if chg < 0.5
                break
            end
        end
    end

    if delta_src !== field.delta_bl
        copyto!(field.delta_bl, delta_src)
    end
    if halo !== nothing
        exchange_halo!(field.delta_bl, halo)
    end
    return field
end

@kernel function compute_local_length_scales_kernel!(
    psi_shock,
    delta_shock,
    r_shock,
    l_entropy,
    r_vortex,
    eta_kolm,
    h_wave,
    @Const(rho),
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(p),
    @Const(c_sound),
    @Const(drho_dx), @Const(drho_dy), @Const(drho_dz),
    @Const(du_dx), @Const(du_dy), @Const(du_dz),
    @Const(dv_dx), @Const(dv_dy), @Const(dv_dz),
    @Const(dw_dx), @Const(dw_dy), @Const(dw_dz),
    @Const(dp_dx), @Const(dp_dy), @Const(dp_dz),
    @Const(mu_t),
    has_mu_t::Bool,
    use_inline_wale::Bool,
    wale_model::WALESGSModel,
    @Const(volumes),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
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
    eos::IdealGasEOS,
    base_flow::BaseFlowState,
    base_flow_tol::Float64,
    u_scale::Float64,
    dim::Int32,
    slab_thickness::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        vol = max(volumes[c], 1.0e-30)
        h_c = cell_characteristic_length(vol, dim, slab_thickness)
        inv_h = 1.0 / max(h_c, 1.0e-30)
        rc = max(rho[c], 1.0e-30)
        pc = max(p[c], 1.0e-30)
        cc = max(c_sound[c], 1.0e-30)
        uc = u[c]; vc = v[c]; wc = w[c]

        g_ux = du_dx[c]; g_uy = du_dy[c]; g_uz = du_dz[c]
        g_vx = dv_dx[c]; g_vy = dv_dy[c]; g_vz = dv_dz[c]
        g_wx = dw_dx[c]; g_wy = dw_dy[c]; g_wz = dw_dz[c]
        g_px = dp_dx[c]; g_py = dp_dy[c]; g_pz = dp_dz[c]
        g_rx = drho_dx[c]; g_ry = drho_dy[c]; g_rz = drho_dz[c]

        div_u = g_ux + g_vy + g_wz
        omx = g_wy - g_vz
        omy = g_uz - g_wx
        omz = g_vx - g_uy
        vort_sq = omx * omx + omy * omy + omz * omz
        omega_mag = sqrt(vort_sq)
        om_sq = 0.5 * vort_sq

        s11 = g_ux; s22 = g_vy; s33 = g_wz
        s12 = 0.5 * (g_uy + g_vx)
        s13 = 0.5 * (g_uz + g_wx)
        s23 = 0.5 * (g_vz + g_wy)
        s_sq = s11 * s11 + s22 * s22 + s33 * s33 + 2.0 * (s12 * s12 + s13 * s13 + s23 * s23)
        grad_u_norm = sqrt(
            g_ux * g_ux + g_uy * g_uy + g_uz * g_uz +
            g_vx * g_vx + g_vy * g_vy + g_vz * g_vz +
            g_wx * g_wx + g_wy * g_wy + g_wz * g_wz,
        )

        eps_omega = 1.0e-12 * cc * inv_h
        neg_div = max(-div_u, 0.0)
        phi_duc = (neg_div * neg_div) / (div_u * div_u + vort_sq + eps_omega * eps_omega)

        gp_mag = sqrt(g_px * g_px + g_py * g_py + g_pz * g_pz)
        has_gp = gp_mag > 1.0e-14 * pc * inv_h
        npx = has_gp ? (g_px / gp_mag) : 0.0
        npy = has_gp ? (g_py / gp_mag) : 0.0
        npz = has_gp ? (g_pz / gp_mag) : 0.0
        un_c = uc * npx + vc * npy + wc * npz

        inv_gamma = 1.0 / eos.gamma
        gsx = inv_gamma * g_px / pc - g_rx / rc
        gsy = inv_gamma * g_py / pc - g_ry / rc
        gsz = inv_gamma * g_pz / pc - g_rz / rc
        gs_mag = sqrt(gsx * gsx + gsy * gsy + gsz * gsz)
        l_entropy[c] = gs_mag > 1.0e-14 * inv_h ? (1.0 / gs_mag) : Inf

        nu = eos.mu / rc
        nu_t = if has_mu_t
            max(mu_t[c], 0.0) / rc
        elseif use_inline_wale
            wale_eddy_viscosity(
                rc, vol,
                g_ux, g_uy, g_uz,
                g_vx, g_vy, g_vz,
                g_wx, g_wy, g_wz,
                wale_model,
            ) / rc
        else
            0.0
        end
        eps_diss = 2.0 * (nu + nu_t) * s_sq
        eps_floor = 1.0e-30 * nu * (cc * inv_h) * (cc * inv_h)
        eta_kolm[c] = (eos.mu > 0.0 && eps_diss > eps_floor) ? ((nu * nu * nu / eps_diss)^0.25) : Inf

        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)

        gxx = 0.0; gxy = 0.0; gxz = 0.0; gyy = 0.0; gyz = 0.0; gzz = 0.0
        sn_xx = 0.0; sn_xy = 0.0; sn_xz = 0.0; sn_yy = 0.0; sn_yz = 0.0; sn_zz = 0.0
        sn_wt_sum = 0.0
        sn_cnt = Int32(0)
        bnx_x = 0.0; bnx_y = 0.0; bnx_z = 0.0
        bny_x = 0.0; bny_y = 0.0; bny_z = 0.0
        bnz_x = 0.0; bnz_y = 0.0; bnz_z = 0.0

        b_ux_x = 0.0; b_ux_y = 0.0; b_ux_z = 0.0
        b_uy_x = 0.0; b_uy_y = 0.0; b_uy_z = 0.0
        b_uz_x = 0.0; b_uz_y = 0.0; b_uz_z = 0.0
        b_vx_x = 0.0; b_vx_y = 0.0; b_vx_z = 0.0
        b_vy_x = 0.0; b_vy_y = 0.0; b_vy_z = 0.0
        b_vz_x = 0.0; b_vz_y = 0.0; b_vz_z = 0.0
        b_wx_x = 0.0; b_wx_y = 0.0; b_wx_z = 0.0
        b_wy_x = 0.0; b_wy_y = 0.0; b_wy_z = 0.0
        b_wz_x = 0.0; b_wz_y = 0.0; b_wz_z = 0.0

        b_px_x = 0.0; b_px_y = 0.0; b_px_z = 0.0
        b_py_x = 0.0; b_py_y = 0.0; b_py_z = 0.0
        b_pz_x = 0.0; b_pz_y = 0.0; b_pz_z = 0.0

        b_rx_x = 0.0; b_rx_y = 0.0; b_rx_z = 0.0
        b_ry_x = 0.0; b_ry_y = 0.0; b_ry_z = 0.0
        b_rz_x = 0.0; b_rz_y = 0.0; b_rz_z = 0.0

        sigma_p_max = 0.0
        un_up_max = un_c
        un_dn_min = un_c
        lap_omega_num = 0.0
        has_boundary_face = false

        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag != FACE_INTERIOR && tag != FACE_PERIODIC
                has_boundary_face = true
                continue
            end
            o = face_owner[f]
            nb = face_neighbor[f]
            if nb <= Int32(0) || o == nb
                continue
            end

            df = face_dist[f]
            dx_on = df * face_nx[f] + (centroid_x[nb] - gen_x[nb]) - (centroid_x[o] - gen_x[o])
            dy_on = df * face_ny[f] + (centroid_y[nb] - gen_y[nb]) - (centroid_y[o] - gen_y[o])
            dz_on = df * face_nz[f] + (centroid_z[nb] - gen_z[nb]) - (centroid_z[o] - gen_z[o])
            sgn = Float64(cell_face_sign[idx])
            j = cell_face_sign[idx] == Int8(1) ? nb : o
            dx = sgn * dx_on
            dy = sgn * dy_on
            dz = sgn * dz_on

            dist_sq = dx * dx + dy * dy + dz * dz
            if dist_sq <= 1.0e-30
                continue
            end
            wt = 1.0 / dist_sq
            wtx = wt * dx
            wty = wt * dy
            wtz = wt * dz

            gxx += wtx * dx
            gxy += wtx * dy
            gxz += wtx * dz
            gyy += wty * dy
            gyz += wty * dz
            gzz += wtz * dz

            pj = max(p[j], 1.0e-30)
            sig_p = abs(pj - pc) / max(0.5 * (pj + pc), 1.0e-30)
            if sig_p > sigma_p_max
                sigma_p_max = sig_p
            end

            if has_gp
                un_j = u[j] * npx + v[j] * npy + w[j] * npz
                if pj <= pc && un_j > un_up_max
                    un_up_max = un_j
                end
                if pj >= pc && un_j < un_dn_min
                    un_dn_min = un_j
                end

                gpx_j = dp_dx[j]; gpy_j = dp_dy[j]; gpz_j = dp_dz[j]
                gp_j_mag = sqrt(gpx_j * gpx_j + gpy_j * gpy_j + gpz_j * gpz_j)
                if gp_j_mag > 0.05 * gp_mag
                    inv_gpj = 1.0 / gp_j_mag
                    npx_j = gpx_j * inv_gpj
                    npy_j = gpy_j * inv_gpj
                    npz_j = gpz_j * inv_gpj
                    if npx_j * npx + npy_j * npy + npz_j * npz > 0.0
                        sn_xx += wtx * dx
                        sn_xy += wtx * dy
                        sn_xz += wtx * dz
                        sn_yy += wty * dy
                        sn_yz += wty * dz
                        sn_zz += wtz * dz
                        sn_wt_sum += wt * dist_sq
                        sn_cnt += Int32(1)

                        dnx = npx_j - npx
                        dny = npy_j - npy
                        dnz = npz_j - npz
                        bnx_x += wtx * dnx; bnx_y += wty * dnx; bnx_z += wtz * dnx
                        bny_x += wtx * dny; bny_y += wty * dny; bny_z += wtz * dny
                        bnz_x += wtx * dnz; bnz_y += wty * dnz; bnz_z += wtz * dnz
                    end
                end
            end

            omx_j = dw_dy[j] - dv_dz[j]
            omy_j = du_dz[j] - dw_dx[j]
            omz_j = dv_dx[j] - du_dy[j]
            omega_mag_j = sqrt(omx_j * omx_j + omy_j * omy_j + omz_j * omz_j)
            lap_omega_num += (face_area[f] / max(df, 1.0e-30)) * (omega_mag_j - omega_mag)

            d_ux = du_dx[j] - g_ux; d_uy = du_dy[j] - g_uy; d_uz = du_dz[j] - g_uz
            d_vx = dv_dx[j] - g_vx; d_vy = dv_dy[j] - g_vy; d_vz = dv_dz[j] - g_vz
            d_wx = dw_dx[j] - g_wx; d_wy = dw_dy[j] - g_wy; d_wz = dw_dz[j] - g_wz
            d_px = dp_dx[j] - g_px; d_py = dp_dy[j] - g_py; d_pz = dp_dz[j] - g_pz
            d_rx = drho_dx[j] - g_rx; d_ry = drho_dy[j] - g_ry; d_rz = drho_dz[j] - g_rz

            b_ux_x += wtx * d_ux; b_ux_y += wty * d_ux; b_ux_z += wtz * d_ux
            b_uy_x += wtx * d_uy; b_uy_y += wty * d_uy; b_uy_z += wtz * d_uy
            b_uz_x += wtx * d_uz; b_uz_y += wty * d_uz; b_uz_z += wtz * d_uz
            b_vx_x += wtx * d_vx; b_vx_y += wty * d_vx; b_vx_z += wtz * d_vx
            b_vy_x += wtx * d_vy; b_vy_y += wty * d_vy; b_vy_z += wtz * d_vy
            b_vz_x += wtx * d_vz; b_vz_y += wty * d_vz; b_vz_z += wtz * d_vz
            b_wx_x += wtx * d_wx; b_wx_y += wty * d_wx; b_wx_z += wtz * d_wx
            b_wy_x += wtx * d_wy; b_wy_y += wty * d_wy; b_wy_z += wtz * d_wy
            b_wz_x += wtx * d_wz; b_wz_y += wty * d_wz; b_wz_z += wtz * d_wz

            b_px_x += wtx * d_px; b_px_y += wty * d_px; b_px_z += wtz * d_px
            b_py_x += wtx * d_py; b_py_y += wty * d_py; b_py_z += wtz * d_py
            b_pz_x += wtx * d_pz; b_pz_y += wty * d_pz; b_pz_z += wtz * d_pz

            b_rx_x += wtx * d_rx; b_rx_y += wty * d_rx; b_rx_z += wtz * d_rx
            b_ry_x += wtx * d_ry; b_ry_y += wty * d_ry; b_ry_z += wtz * d_ry
            b_rz_x += wtx * d_rz; b_rz_y += wty * d_rz; b_rz_z += wtz * d_rz
        end

        i00, i01, i02, i11, i12, i22 = invert_sym3x3_regularized(gxx, gxy, gxz, gyy, gyz, gzz)

        h1x, h1y, h1z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_ux_x, b_ux_y, b_ux_z)
        h2x, h2y, h2z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_uy_x, b_uy_y, b_uy_z)
        h3x, h3y, h3z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_uz_x, b_uz_y, b_uz_z)
        h4x, h4y, h4z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_vx_x, b_vx_y, b_vx_z)
        h5x, h5y, h5z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_vy_x, b_vy_y, b_vy_z)
        h6x, h6y, h6z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_vz_x, b_vz_y, b_vz_z)
        h7x, h7y, h7z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_wx_x, b_wx_y, b_wx_z)
        h8x, h8y, h8z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_wy_x, b_wy_y, b_wy_z)
        h9x, h9y, h9z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_wz_x, b_wz_y, b_wz_z)

        hess_u_sq =
            h1x * h1x + h1y * h1y + h1z * h1z +
            h2x * h2x + h2y * h2y + h2z * h2z +
            h3x * h3x + h3y * h3y + h3z * h3z +
            h4x * h4x + h4y * h4y + h4z * h4z +
            h5x * h5x + h5y * h5y + h5z * h5z +
            h6x * h6x + h6y * h6y + h6z * h6z +
            h7x * h7x + h7y * h7y + h7z * h7z +
            h8x * h8x + h8y * h8y + h8z * h8z +
            h9x * h9x + h9y * h9y + h9z * h9z
        hess_u_norm = sqrt(hess_u_sq)

        p1x, p1y, p1z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_px_x, b_px_y, b_px_z)
        p2x, p2y, p2z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_py_x, b_py_y, b_py_z)
        p3x, p3y, p3z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_pz_x, b_pz_y, b_pz_z)
        hess_p_norm = sqrt(
            p1x * p1x + p1y * p1y + p1z * p1z +
            p2x * p2x + p2y * p2y + p2z * p2z +
            p3x * p3x + p3y * p3y + p3z * p3z,
        )

        r1x, r1y, r1z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_rx_x, b_rx_y, b_rx_z)
        r2x, r2y, r2z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_ry_x, b_ry_y, b_ry_z)
        r3x, r3y, r3z = matvec_sym3x3(i00, i01, i02, i11, i12, i22, b_rz_x, b_rz_y, b_rz_z)
        hess_rho_norm = sqrt(
            r1x * r1x + r1y * r1y + r1z * r1z +
            r2x * r2x + r2y * r2y + r2z * r2z +
            r3x * r3x + r3y * r3y + r3z * r3z,
        )

        psi_s = phi_duc * smoothstep01((sigma_p_max - 0.02) / 0.10)
        psi_shock[c] = psi_s

        if psi_s > 0.1 && eos.mu > 0.0
            du_n_jump = max(un_up_max - un_dn_min, 0.0)
            ds_ring = du_n_jump > 1.0e-12 * cc ? (nu / du_n_jump) : Inf
            ds_div = neg_div > 1.0e-12 * cc * inv_h ? sqrt(nu / neg_div) : Inf
            delta_shock[c] = min(ds_ring, ds_div)
        else
            delta_shock[c] = Inf
        end

        if psi_s > 0.1 && has_gp && sn_cnt >= Int32(2)
            sn_reg = sn_wt_sum / Float64(sn_cnt)
            sn_xx += sn_reg * npx * npx
            sn_xy += sn_reg * npx * npy
            sn_xz += sn_reg * npx * npz
            sn_yy += sn_reg * npy * npy
            sn_yz += sn_reg * npy * npz
            sn_zz += sn_reg * npz * npz
            si00, si01, si02, si11, si12, si22 = invert_sym3x3_regularized(
                sn_xx, sn_xy, sn_xz, sn_yy, sn_yz, sn_zz,
            )
            dnx_dx, _, _ = matvec_sym3x3(si00, si01, si02, si11, si12, si22, bnx_x, bnx_y, bnx_z)
            _, dny_dy, _ = matvec_sym3x3(si00, si01, si02, si11, si12, si22, bny_x, bny_y, bny_z)
            _, _, dnz_dz = matvec_sym3x3(si00, si01, si02, si11, si12, si22, bnz_x, bnz_y, bnz_z)
            div_np = dnx_dx + dny_dy + dnz_dz
            r_shock[c] = abs(div_np) > 1.0e-12 * inv_h ? (1.0 / abs(div_np)) : Inf
        else
            r_shock[c] = Inf
        end

        is_rot_feature = (om_sq >= 0.25 * s_sq) && (omega_mag * h_c > base_flow_tol * u_scale)
        if is_rot_feature
            rc_hess = hess_u_norm > 1.0e-14 * grad_u_norm * inv_h ? (2.0 * grad_u_norm / hess_u_norm) : Inf
            lap_omega = lap_omega_num / vol
            rc_lap = (!has_boundary_face && lap_omega < -1.0e-14 * omega_mag * inv_h * inv_h) ?
                sqrt(4.0 * omega_mag / (-lap_omega)) : Inf
            r_vortex[c] = min(rc_hess, rc_lap)
        else
            r_vortex[c] = Inf
        end

        kappa_wave = max(
            hess_p_norm / base_flow.p,
            max(hess_rho_norm / base_flow.rho, hess_u_norm / u_scale),
        )
        h_wave[c] = kappa_wave > 1.0e-14 * inv_h * inv_h ? sqrt(8.0 * base_flow_tol / kappa_wave) : Inf
    end
end

"""
    compute_local_length_scales!(field, prim, grads, step, eos, base_flow, config, u_scale, dim, slab_thickness; mu_t=nothing)

Compute on-device local physics length scales (`psi_shock`, `delta_shock`,
`r_shock`, `l_entropy`, `r_vortex`, `eta_kolm`, `h_wave`) in a single fused
1-ring WLSQ gradient-jump Hessian kernel.
"""
function compute_local_length_scales!(
    field::ResolutionField,
    prim::PrimitiveState,
    grads::PrimitiveGradients,
    step::MovingVoronoiStep,
    eos::IdealGasEOS,
    base_flow::BaseFlowState,
    config::ResolutionConfig,
    u_scale::Float64,
    dim::Int32,
    slab_thickness::Float64;
    mu_t::Union{Nothing, AbstractVector{Float64}} = nothing,
)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_cells == 0 && return field
    backend = KernelAbstractions.get_backend(field.h_target)
    has_mu_t = mu_t !== nothing
    mu_t_arr = has_mu_t ? mu_t : field.scratch_a
    compute_local_length_scales_kernel!(backend)(
        field.psi_shock,
        field.delta_shock,
        field.r_shock,
        field.l_entropy,
        field.r_vortex,
        field.eta_kolm,
        field.h_wave,
        prim.rho, prim.u, prim.v, prim.w, prim.p, prim.c,
        grads.drho_dx, grads.drho_dy, grads.drho_dz,
        grads.du_dx, grads.du_dy, grads.du_dz,
        grads.dv_dx, grads.dv_dy, grads.dv_dz,
        grads.dw_dx, grads.dw_dy, grads.dw_dz,
        grads.dp_dx, grads.dp_dy, grads.dp_dz,
        mu_t_arr,
        has_mu_t,
        config.sgs_model,
        WALESGSModel(),
        step.vol_mid,
        step.gen_x_mid, step.gen_y_mid, step.gen_z_mid,
        step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
        graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
        graph.face_owner, graph.face_neighbor, graph.face_tag,
        graph.face_area, graph.face_nx, graph.face_ny, graph.face_nz,
        step.face_dist,
        eos,
        base_flow,
        config.base_flow_tol,
        u_scale,
        dim,
        slab_thickness;
        ndrange = n_cells,
    )
    return field
end

@kernel function combine_physics_upper_bounds_kernel!(
    h_raw,
    h_tan_raw,
    dn_raw,
    @Const(phi_wall),
    @Const(wall_rw),
    @Const(delta_bl),
    @Const(l_nu),
    @Const(psi_shock),
    @Const(delta_shock),
    @Const(r_shock),
    @Const(l_entropy),
    @Const(r_vortex),
    @Const(eta_kolm),
    @Const(h_wave),
    @Const(volumes),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(face_tag),
    config::ResolutionConfig,
    dim::Int32,
    slab_thickness::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        h_c = cell_characteristic_length(volumes[c], dim, slab_thickness)
        phi = phi_wall[c]
        rw = wall_rw[c]
        dbl = delta_bl[c]
        lnu = l_nu[c]
        psi_s = psi_shock[c]
        dsh = delta_shock[c]
        rsh = r_shock[c]
        ls = l_entropy[c]
        rc = r_vortex[c]
        eta = eta_kolm[c]
        hw = h_wave[c]

        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        has_wall = false
        for idx in s:e
            if face_tag[cell_face_ids[idx]] == FACE_SOLID_WALL
                has_wall = true
                break
            end
        end

        inv_n_bl = 1.0 / Float64(config.bl_cells)
        inv_n_f = 1.0 / Float64(config.feature_cells)

        h_tan = Inf

        if isfinite(rw) && (has_wall || (isfinite(phi) && phi <= 1.5 * h_c))
            h_tan = min(h_tan, rw * inv_n_bl)
        end

        if dbl > 0.0
            h_tan = min(h_tan, dbl * inv_n_bl)
        end

        if !config.shock_capturing && isfinite(dsh)
            h_tan = min(h_tan, dsh)
        end

        if isfinite(rsh)
            h_tan = min(h_tan, rsh * inv_n_f)
        end

        if isfinite(ls) && !(config.shock_capturing && psi_s > 0.25)
            h_tan = min(h_tan, ls * inv_n_f)
        end

        if isfinite(rc)
            wake_factor = isfinite(phi) ? (1.0 + config.wake_decay * max(phi, 0.0) / max(rc, 1.0e-30)) : 1.0
            h_tan = min(h_tan, (rc * inv_n_f) * wake_factor)
        end

        if !config.sgs_model && isfinite(eta)
            h_tan = min(h_tan, 2.0 * eta)
        end

        suppress_wave = (config.shock_capturing && psi_s > 0.25) ||
            (config.wall_model && dbl > 0.0) ||
            (config.sgs_model && isfinite(rc))
        if !suppress_wave && isfinite(hw)
            h_tan = min(h_tan, hw)
        end

        dn = h_tan
        if !config.wall_model && isfinite(lnu)
            dn = min(dn, 2.0 * lnu)
        end

        h_raw[c] = dn
        h_tan_raw[c] = clamp(h_tan, config.h_min, config.h_max)
        dn_raw[c] = clamp(dn, config.h_min, config.h_max)
    end
end

@kernel function bellman_ford_gradation_sweep_kernel!(
    h_dst,
    changed,
    @Const(h_src),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_dist),
    gamma::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        h_orig = h_src[c]
        h_best = h_orig
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag != FACE_INTERIOR && tag != FACE_PERIODIC
                continue
            end
            o = face_owner[f]
            nb = face_neighbor[f]
            if nb <= Int32(0) || o == nb
                continue
            end
            j = cell_face_sign[idx] == Int8(1) ? nb : o
            hj = h_src[j]
            if isfinite(hj)
                cand = hj + gamma * face_dist[f]
                if cand < h_best
                    h_best = cand
                end
            end
        end
        h_dst[c] = h_best
        updated = isfinite(h_best) && (!isfinite(h_orig) || (h_orig - h_best) > 1.0e-14 * max(h_best, 1.0e-30))
        changed[c] = updated ? 1.0 : 0.0
    end
end

"""
    gradate_resolution_field!(h_out, h_in, graph, face_dist, gamma; scratch_a=nothing, scratch_b=nothing, max_sweeps=2048, halo=nothing, comm=nothing) -> h_out

Enforce the isotropic Lipschitz gradation bound
`|h_out[i] - h_out[j]| <= gamma * face_dist[f]` across all interior and periodic
CSR edges via parallel on-device Bellman-Ford sweeps without relaxing any input
bound (`h_out[i] <= h_in[i]`). Supports cross-rank MPI halo synchronization when
`halo` and/or `comm` are provided.
"""
function gradate_resolution_field!(
    h_out::AbstractVector{Float64},
    h_in::AbstractVector{Float64},
    graph::FaceGraph,
    face_dist::AbstractVector{Float64},
    gamma::Float64;
    scratch_a::Union{Nothing, AbstractVector{Float64}} = nothing,
    scratch_b::Union{Nothing, AbstractVector{Float64}} = nothing,
    max_sweeps::Integer = 2048,
    halo = nothing,
    comm::Union{Nothing, MPI.Comm} = nothing,
)
    n_cells = Int(graph.n_cells)
    n_total = length(h_out)
    active_comm = comm !== nothing ? comm : (halo !== nothing ? halo.comm : nothing)
    if n_cells == 0 && active_comm === nothing
        return h_out
    end
    backend = KernelAbstractions.get_backend(h_out)
    buf_alt = scratch_a === nothing ? allocate_device(backend, Float64, max(n_total, 1)) : scratch_a
    changed = scratch_b === nothing ? allocate_device(backend, Float64, max(n_total, 1)) : scratch_b

    if n_total > 0
        copyto!(h_out, h_in)
    end
    src = h_out
    dst = buf_alt
    n_global = active_comm === nothing ? n_cells : Int(MPI.Allreduce(Int64(n_cells), MPI.SUM, active_comm))
    limit = min(max(Int(max_sweeps), 16), max(n_global, 16))
    for sw in 1:limit
        if halo !== nothing
            exchange_halo!(src, halo)
        end
        if n_cells > 0
            bellman_ford_gradation_sweep_kernel!(backend)(
                dst,
                changed,
                src,
                graph.cell_face_offsets,
                graph.cell_face_ids,
                graph.cell_face_sign,
                graph.face_owner,
                graph.face_neighbor,
                graph.face_tag,
                face_dist,
                gamma;
                ndrange = n_cells,
            )
        end
        src, dst = dst, src
        if sw <= 2 || sw % 4 == 0 || sw == limit
            chg = n_cells > 0 ? Float64(maximum(view(changed, 1:n_cells))) : 0.0
            if active_comm !== nothing
                chg = Float64(MPI.Allreduce(chg, MPI.MAX, active_comm))
            end
            if chg < 0.5
                break
            end
        end
    end
    if src !== h_out && n_total > 0
        copyto!(h_out, src)
    end
    if halo !== nothing
        exchange_halo!(h_out, halo)
    end
    return h_out
end

@kernel function compute_anisotropic_targets_kernel!(
    h_target,
    dt_target,
    @Const(dn_target),
    @Const(h_tan_grad),
    @Const(wall_rw),
    ar_max::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        dn = dn_target[c]
        if !isfinite(dn)
            h_target[c] = Inf
            dt_target[c] = Inf
        else
            dt = min(h_tan_grad[c], ar_max * dn)
            rw = wall_rw[c]
            if isfinite(rw) && rw > 0.0
                dt = min(dt, sqrt(4.0 * rw * dn))
            end
            dt = max(dt, dn)
            h_target[c] = dn
            dt_target[c] = dt
        end
    end
end

@kernel function cell_predicted_count_kernel!(
    counts,
    @Const(volumes),
    @Const(dn_target),
    @Const(dt_target),
    dim::Int32,
    slab_thickness::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        dn = dn_target[c]
        dt = dt_target[c]
        if isfinite(dn) && isfinite(dt) && dn > 0.0 && dt > 0.0
            v_star = dim == Int32(2) ? (slab_thickness * dn * dt) : (dn * dt * dt)
            counts[c] = max(volumes[c], 0.0) / max(v_star, 1.0e-300)
        else
            counts[c] = 0.0
        end
    end
end

"""
    predict_cell_count(volumes, dn_target, dt_target, dim, slab_thickness; n_owned=length(volumes), comm=nothing, scratch=nothing) -> Float64

Compute the continuous predicted cell count `N_pred = sum_i V_i / V_i^*` on-device
over owned cells `1:n_owned`, using `V_i^* = dn_i * dt_i^2` in 3D (`dim == 3`) and
`V_i^* = slab_thickness * dn_i * dt_i` on extruded 2D slabs (`dim == 2`). When
`comm` is provided, performs a Julia-side `MPI.Allreduce(..., MPI.SUM, comm)`
to return the global predicted cell count across all ranks.
"""
function predict_cell_count(
    volumes::AbstractVector{Float64},
    dn_target::AbstractVector{Float64},
    dt_target::AbstractVector{Float64},
    dim::Int32,
    slab_thickness::Float64;
    n_owned::Integer = length(volumes),
    comm::Union{Nothing, MPI.Comm} = nothing,
    scratch::Union{Nothing, AbstractVector{Float64}} = nothing,
)
    n_cells = min(max(Int(n_owned), 0), length(volumes))
    local_pred = if n_cells == 0
        0.0
    else
        backend = KernelAbstractions.get_backend(volumes)
        buf = scratch === nothing ? allocate_device(backend, Float64, n_cells) : scratch
        cell_predicted_count_kernel!(backend)(
            buf,
            volumes,
            dn_target,
            dt_target,
            dim,
            slab_thickness;
            ndrange = n_cells,
        )
        Float64(sum(view(buf, 1:n_cells)))
    end
    return comm === nothing ? local_pred : Float64(MPI.Allreduce(local_pred, MPI.SUM, comm))
end

function predict_cell_count(
    volumes::AbstractVector{Float64},
    h_target::AbstractVector{Float64},
    dim::Int32,
    slab_thickness::Float64;
    n_owned::Integer = length(volumes),
    comm::Union{Nothing, MPI.Comm} = nothing,
    scratch::Union{Nothing, AbstractVector{Float64}} = nothing,
)
    return predict_cell_count(
        volumes,
        h_target,
        h_target,
        dim,
        slab_thickness;
        n_owned = n_owned,
        comm = comm,
        scratch = scratch,
    )
end

@kernel function scale_metric_kernel!(dst, @Const(src), s::Float64)
    c = Int32(@index(Global))
    @inbounds begin
        v = src[c]
        dst[c] = isfinite(v) ? (s * v) : Inf
    end
end

@kernel function apply_asymmetric_hysteresis_kernel!(
    h_out,
    @Const(h_new),
    @Const(h_prev),
    coarsen_relax::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        hn = h_new[c]
        hp = h_prev[c]
        if !isfinite(hp)
            h_out[c] = hn
        elseif !isfinite(hn)
            h_out[c] = hp * (1.0 + coarsen_relax)
        elseif hn <= hp
            h_out[c] = hn
        else
            h_out[c] = hp + coarsen_relax * (hn - hp)
        end
    end
end

"""
    compute_resolution_field!(field, state, step, eos, base_flow, domain, sdf, config; prim=nothing, grads=nothing, mu_t=nothing, wall_bc=NoSlipAdiabaticWallBC(), update_hysteresis=true, halo=nothing, comm=nothing, n_owned=nothing, global_max_cells=nothing) -> ResolutionField

Evaluate the complete `L_ref`-free physics-driven resolution metric on-device:
1. Existence sensor `S_i` and dynamic velocity scale `U_scale`
2. Wall curvature `R_w`, viscous length `l_nu`, and CSR wall-normal BL thickness `delta_bl`
3. Fused 1-ring WLSQ gradient-jump Hessian observables (`psi_shock`, `delta_shock`,
   `r_shock`, `l_entropy`, `r_vortex`, `eta_kolm`, `h_wave`)
4. Strict upper-bound combination and `[h_min, h_max]` clamping
5. CSR Bellman-Ford Lipschitz gradation (`|h_i^* - h_j^*| <= gamma * d_ij`)
6. Asymmetric temporal hysteresis (instant refinement, relaxed coarsening)
7. Continuous `max_cells` budget scaling (`budget_scale >= 1.0`) preserving both
   `N_pred <= max_cells` and the exact Lipschitz gradation bound, plus anisotropic
   wall-layer targets `(dn_target, dt_target)` respecting the curvature sagitta
   guard `dt <= sqrt(4 * R_w * dn)` and `AR <= ar_max`.

When `comm` and/or `halo` are supplied, all reductions (`U_scale`, Bellman-Ford
convergence, global `N_pred`, and global `s_budget` against `global_max_cells`,
defaulting to `config.max_cells * MPI.Comm_size(comm)`) execute strictly on the
Julia side via `MPI.jl` with zero MPI across FFI.
"""
function compute_resolution_field!(
    field::ResolutionField,
    state::EulerState,
    step::MovingVoronoiStep,
    eos::IdealGasEOS,
    base_flow::BaseFlowState,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ResolutionConfig;
    prim::Union{Nothing, PrimitiveState} = nothing,
    grads::Union{Nothing, PrimitiveGradients} = nothing,
    mu_t::Union{Nothing, AbstractVector{Float64}} = nothing,
    wall_bc::AbstractWallBC = NoSlipAdiabaticWallBC(),
    update_hysteresis::Bool = true,
    halo = nothing,
    comm::Union{Nothing, MPI.Comm} = nothing,
    n_owned::Union{Nothing, Integer} = nothing,
    global_max_cells::Union{Nothing, Real} = nothing,
)
    graph = step.graph_mid
    active_comm = comm !== nothing ? comm : (halo !== nothing ? halo.comm : nothing)
    n_owned_eff = halo !== nothing ? Int(halo.n_owned) : (n_owned === nothing ? Int(graph.n_cells) : Int(n_owned))
    n_alloc = halo !== nothing ? Int(halo.n_total) : Int(graph.n_cells)
    ensure_resolution_field!(field, n_alloc)
    if n_owned_eff == 0 && active_comm === nothing
        return field
    end

    backend = KernelAbstractions.get_backend(field.h_target)
    p_ws = prim === nothing ? PrimitiveState(backend, n_alloc) : prim
    if prim === nothing
        if n_owned_eff > 0
            conserved_to_primitive_kernel!(backend)(
                p_ws.rho, p_ws.u, p_ws.v, p_ws.w, p_ws.p, p_ws.T, p_ws.c,
                state.rho, state.rhou, state.rhov, state.rhow, state.rhoE,
                eos;
                ndrange = n_owned_eff,
            )
        end
        if halo !== nothing
            exchange_primitive_halo!(p_ws, halo)
        end
    end
    g_ws = grads === nothing ? PrimitiveGradients(backend, n_alloc) : grads
    if grads === nothing
        if n_owned_eff > 0
            compute_wlsq_gradients!(
                g_ws,
                p_ws,
                graph,
                step.gen_x_mid,
                step.gen_y_mid,
                step.gen_z_mid,
                step.centroid_x_mid,
                step.centroid_y_mid,
                step.centroid_z_mid,
                step.face_dist,
            )
        end
        if halo !== nothing
            exchange_gradient_halo!(g_ws, halo)
        end
    end

    dim, slab_thickness, _ = detect_mesh_dimension(
        step.gen_x_mid,
        step.gen_y_mid,
        step.gen_z_mid,
        domain;
        n_owned = n_owned_eff,
        comm = active_comm,
    )

    _, u_scale = compute_existence_sensor!(
        field.sensor_S,
        p_ws,
        g_ws,
        step.vol_mid,
        eos,
        base_flow,
        dim,
        slab_thickness;
        scratch = field.scratch_a,
        n_owned = n_owned_eff,
        comm = active_comm,
    )

    compute_bl_thickness!(
        field,
        p_ws,
        g_ws,
        step,
        eos,
        domain,
        sdf,
        u_scale,
        dim,
        slab_thickness;
        wall_bc = wall_bc,
        halo = halo,
        comm = active_comm,
    )

    compute_local_length_scales!(
        field,
        p_ws,
        g_ws,
        step,
        eos,
        base_flow,
        config,
        u_scale,
        dim,
        slab_thickness;
        mu_t = mu_t,
    )

    if n_owned_eff > 0
        combine_physics_upper_bounds_kernel!(backend)(
            field.h_raw,
            field.h_tan_raw,
            field.dn_raw,
            field.phi_wall,
            field.wall_rw,
            field.delta_bl,
            field.l_nu,
            field.psi_shock,
            field.delta_shock,
            field.r_shock,
            field.l_entropy,
            field.r_vortex,
            field.eta_kolm,
            field.h_wave,
            step.vol_mid,
            graph.cell_face_offsets,
            graph.cell_face_ids,
            graph.face_tag,
            config,
            dim,
            slab_thickness;
            ndrange = n_owned_eff,
        )
    end

    gradate_resolution_field!(
        field.dn_target,
        field.dn_raw,
        graph,
        step.face_dist,
        config.gradation_rate;
        scratch_a = field.scratch_a,
        scratch_b = field.scratch_b,
        halo = halo,
        comm = active_comm,
    )
    gradate_resolution_field!(
        field.h_tan_grad,
        field.h_tan_raw,
        graph,
        step.face_dist,
        config.gradation_rate;
        scratch_a = field.scratch_a,
        scratch_b = field.scratch_b,
        halo = halo,
        comm = active_comm,
    )

    if field.has_prev && config.coarsen_relax < 1.0
        if n_owned_eff > 0
            apply_asymmetric_hysteresis_kernel!(backend)(
                field.scratch_c,
                field.dn_target,
                field.h_prev,
                config.coarsen_relax;
                ndrange = n_owned_eff,
            )
            copyto!(view(field.dn_raw, 1:n_owned_eff), view(field.scratch_c, 1:n_owned_eff))
        end
        gradate_resolution_field!(
            field.dn_target,
            field.dn_raw,
            graph,
            step.face_dist,
            config.gradation_rate;
            scratch_a = field.scratch_a,
            scratch_b = field.scratch_b,
            halo = halo,
            comm = active_comm,
        )
        if n_owned_eff > 0
            apply_asymmetric_hysteresis_kernel!(backend)(
                field.scratch_c,
                field.h_tan_grad,
                field.h_tan_prev,
                config.coarsen_relax;
                ndrange = n_owned_eff,
            )
            copyto!(view(field.h_tan_raw, 1:n_owned_eff), view(field.scratch_c, 1:n_owned_eff))
        end
        gradate_resolution_field!(
            field.h_tan_grad,
            field.h_tan_raw,
            graph,
            step.face_dist,
            config.gradation_rate;
            scratch_a = field.scratch_a,
            scratch_b = field.scratch_b,
            halo = halo,
            comm = active_comm,
        )
    end

    if n_owned_eff > 0
        compute_anisotropic_targets_kernel!(backend)(
            field.h_target,
            field.dt_target,
            field.dn_target,
            field.h_tan_grad,
            field.wall_rw,
            config.ar_max;
            ndrange = n_owned_eff,
        )
    end

    budget_cap = if global_max_cells !== nothing
        Float64(global_max_cells)
    elseif active_comm !== nothing
        Float64(config.max_cells) * Float64(MPI.Comm_size(active_comm))
    else
        Float64(config.max_cells)
    end

    n_pred = predict_cell_count(
        step.vol_mid,
        field.dn_target,
        field.dt_target,
        dim,
        slab_thickness;
        n_owned = n_owned_eff,
        comm = active_comm,
        scratch = field.scratch_a,
    )

    s_budget = 1.0
    if n_pred > budget_cap
        inv_dim = 1.0 / Float64(dim)
        target_cap = budget_cap * (1.0 - 1.0e-12)
        s_budget = (n_pred / target_cap)^inv_dim
        for _ in 1:16
            if n_owned_eff > 0
                scale_metric_kernel!(backend)(field.scratch_c, field.dn_raw, s_budget; ndrange = n_owned_eff)
            end
            gradate_resolution_field!(
                field.dn_target,
                field.scratch_c,
                graph,
                step.face_dist,
                config.gradation_rate;
                scratch_a = field.scratch_a,
                scratch_b = field.scratch_b,
                halo = halo,
                comm = active_comm,
            )
            if n_owned_eff > 0
                scale_metric_kernel!(backend)(field.scratch_c, field.h_tan_raw, s_budget; ndrange = n_owned_eff)
            end
            gradate_resolution_field!(
                field.h_tan_grad,
                field.scratch_c,
                graph,
                step.face_dist,
                config.gradation_rate;
                scratch_a = field.scratch_a,
                scratch_b = field.scratch_b,
                halo = halo,
                comm = active_comm,
            )
            if n_owned_eff > 0
                compute_anisotropic_targets_kernel!(backend)(
                    field.h_target,
                    field.dt_target,
                    field.dn_target,
                    field.h_tan_grad,
                    field.wall_rw,
                    config.ar_max;
                    ndrange = n_owned_eff,
                )
            end
            n_cur = predict_cell_count(
                step.vol_mid,
                field.dn_target,
                field.dt_target,
                dim,
                slab_thickness;
                n_owned = n_owned_eff,
                comm = active_comm,
                scratch = field.scratch_a,
            )
            if n_cur <= budget_cap
                break
            end
            ratio = (n_cur / target_cap)^inv_dim
            s_budget *= max(ratio, 1.0 + 1.0e-9)
        end
    end

    if halo !== nothing
        exchange_packed_halos!((field.h_target, field.dn_target, field.dt_target, field.sensor_S), halo)
    end

    field.budget_scale = s_budget
    if update_hysteresis
        if n_alloc > 0
            copyto!(field.h_prev, field.h_target)
            copyto!(field.h_tan_prev, field.h_tan_grad)
        end
        field.has_prev = true
    end
    return field
end
