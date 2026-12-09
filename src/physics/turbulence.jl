"""
    AbstractTurbulenceModel

Abstract supertype for GPU-compatible (`isbits`) subfilter-scale turbulence
closures evaluated on the 3D Voronoi cell velocity-gradient tensor.
"""
abstract type AbstractTurbulenceModel end

"""
    NoTurbulenceModel()

Laminar / DNS closure with zero subfilter-scale eddy viscosity (`mu_t == 0`).
"""
struct NoTurbulenceModel <: AbstractTurbulenceModel end

"""
    WALESGSModel(; Cw=0.325, Pr_t=0.85, eps_wale=1.0e-30)

Wall-Adapting Local Eddy-viscosity (WALE) subfilter-scale LES model
(Nicoud & Ducros, 1999) formulated directly on the local 3D Voronoi
velocity-gradient tensor `g_ij = du_i / dx_j` and filter width `Delta = V^(1/3)`.

Produces strictly non-negative eddy viscosity, vanishes identically in pure
laminar shear and solid-body rotation, and recovers exact `O(y^3)` near-wall
asymptotic scaling without test filtering or extra MPI halo exchanges.
"""
struct WALESGSModel <: AbstractTurbulenceModel
    Cw::Float64
    Pr_t::Float64
    eps_wale::Float64
end

function WALESGSModel(;
    Cw::Float64 = 0.325,
    Pr_t::Float64 = 0.85,
    eps_wale::Float64 = 1.0e-30,
)
    Cw >= 0.0 || error("WALESGSModel requires Cw >= 0.0.")
    Pr_t > 0.0 || error("WALESGSModel requires Pr_t > 0.0.")
    eps_wale > 0.0 || error("WALESGSModel requires eps_wale > 0.0.")
    return WALESGSModel(Cw, Pr_t, eps_wale)
end

@inline is_turbulence_active(::NoTurbulenceModel) = false
@inline is_turbulence_active(::WALESGSModel) = true
@inline turbulence_prandtl(::NoTurbulenceModel) = 0.85
@inline turbulence_prandtl(model::WALESGSModel) = model.Pr_t

"""
    wale_eddy_viscosity(rho, vol, dux, duy, duz, dvx, dvy, dvz, dwx, dwy, dwz, model) -> Float64

Evaluate the scalar WALE dynamic eddy viscosity `mu_t = rho * nu_t` for a single
3D Voronoi cell from its density, volume, and velocity-gradient tensor.
"""
@inline function wale_eddy_viscosity(
    rho::Float64,
    vol::Float64,
    dux::Float64, duy::Float64, duz::Float64,
    dvx::Float64, dvy::Float64, dvz::Float64,
    dwx::Float64, dwy::Float64, dwz::Float64,
    model::WALESGSModel,
)
    s11 = dux
    s22 = dvy
    s33 = dwz
    s12 = 0.5 * (duy + dvx)
    s13 = 0.5 * (duz + dwx)
    s23 = 0.5 * (dvz + dwy)
    s_sq = s11 * s11 + s22 * s22 + s33 * s33 + 2.0 * (s12 * s12 + s13 * s13 + s23 * s23)

    g2_11 = dux * dux + duy * dvx + duz * dwx
    g2_12 = dux * duy + duy * dvy + duz * dwy
    g2_13 = dux * duz + duy * dvz + duz * dwz
    g2_21 = dvx * dux + dvy * dvx + dvz * dwx
    g2_22 = dvx * duy + dvy * dvy + dvz * dwy
    g2_23 = dvx * duz + dvy * dvz + dvz * dwz
    g2_31 = dwx * dux + dwy * dvx + dwz * dwx
    g2_32 = dwx * duy + dwy * dvy + dwz * dwy
    g2_33 = dwx * duz + dwy * dvz + dwz * dwz

    trace_g2_third = (g2_11 + g2_22 + g2_33) / 3.0
    sd11 = g2_11 - trace_g2_third
    sd22 = g2_22 - trace_g2_third
    sd33 = g2_33 - trace_g2_third
    sd12 = 0.5 * (g2_12 + g2_21)
    sd13 = 0.5 * (g2_13 + g2_31)
    sd23 = 0.5 * (g2_23 + g2_32)
    sd_sq = sd11 * sd11 + sd22 * sd22 + sd33 * sd33 + 2.0 * (sd12 * sd12 + sd13 * sd13 + sd23 * sd23)

    if sd_sq <= 0.0
        return 0.0
    end

    sd_sqrt = sqrt(sd_sq)
    num = sd_sq * sd_sqrt
    s_pow_52 = (s_sq > 0.0) ? (s_sq * s_sq * sqrt(s_sq)) : 0.0
    sd_pow_54 = sd_sq * sqrt(sd_sqrt)
    denom = s_pow_52 + sd_pow_54 + model.eps_wale

    delta = cbrt(max(vol, 1.0e-30))
    ls = model.Cw * delta
    nu_t = (ls * ls) * (num / denom)
    return max(rho, 0.0) * nu_t
end

@kernel function compute_wale_eddy_viscosity_kernel!(
    mu_t,
    @Const(rho),
    @Const(volume),
    @Const(du_dx), @Const(du_dy), @Const(du_dz),
    @Const(dv_dx), @Const(dv_dy), @Const(dv_dz),
    @Const(dw_dx), @Const(dw_dy), @Const(dw_dz),
    model::WALESGSModel,
)
    c = Int32(@index(Global))
    @inbounds begin
        mu_t[c] = wale_eddy_viscosity(
            rho[c],
            volume[c],
            du_dx[c], du_dy[c], du_dz[c],
            dv_dx[c], dv_dy[c], dv_dz[c],
            dw_dx[c], dw_dy[c], dw_dz[c],
            model,
        )
    end
end

"""
    compute_wale_eddy_viscosity!(mu_t, prim, grads, volume, model)

Populate per-cell dynamic eddy viscosity `mu_t` on-device from decoded cell
primitives, WLSQ velocity gradients, and cell volumes. Fills `mu_t` with zeros
when `model` is `NoTurbulenceModel`.
"""
function compute_wale_eddy_viscosity!(
    mu_t::AbstractVector{Float64},
    prim::PrimitiveState,
    grads::PrimitiveGradients,
    volume::AbstractVector{Float64},
    model::AbstractTurbulenceModel,
)
    n_cells = length(mu_t)
    n_cells == 0 && return mu_t
    if !is_turbulence_active(model)
        fill!(mu_t, 0.0)
        return mu_t
    end
    backend = KernelAbstractions.get_backend(mu_t)
    compute_wale_eddy_viscosity_kernel!(backend)(
        mu_t,
        prim.rho,
        volume,
        grads.du_dx, grads.du_dy, grads.du_dz,
        grads.dv_dx, grads.dv_dy, grads.dv_dz,
        grads.dw_dx, grads.dw_dy, grads.dw_dz,
        model;
        ndrange = n_cells,
    )
    return mu_t
end

"""
    AlgebraicWMLESWallBC(; ux=0.0, uy=0.0, uz=0.0, is_isothermal=false, T_wall=0.0, kappa_vk=0.41, B_log=5.2, Pr_t=0.85, tol=1.0e-10, max_iters=40)

Strictly cell-local first-cell compressible algebraic equilibrium wall model
(Spalding / van Driest law in the moving wall frame) evaluated directly on
clipped `FACE_SOLID_WALL` faces without off-wall ray-casting or 1D wall grids.
"""
struct AlgebraicWMLESWallBC <: AbstractWallBC
    ux::Float64
    uy::Float64
    uz::Float64
    is_isothermal::Bool
    T_wall::Float64
    kappa_vk::Float64
    B_log::Float64
    Pr_t::Float64
    tol::Float64
    max_iters::Int32
end

function AlgebraicWMLESWallBC(;
    ux::Float64 = 0.0,
    uy::Float64 = 0.0,
    uz::Float64 = 0.0,
    is_isothermal::Bool = false,
    T_wall::Float64 = 0.0,
    kappa_vk::Float64 = 0.41,
    B_log::Float64 = 5.2,
    Pr_t::Float64 = 0.85,
    tol::Float64 = 1.0e-10,
    max_iters::Integer = 40,
)
    kappa_vk > 0.0 || error("AlgebraicWMLESWallBC requires kappa_vk > 0.0.")
    Pr_t > 0.0 || error("AlgebraicWMLESWallBC requires Pr_t > 0.0.")
    tol > 0.0 || error("AlgebraicWMLESWallBC requires tol > 0.0.")
    max_iters > 0 || error("AlgebraicWMLESWallBC requires max_iters > 0.")
    if is_isothermal && T_wall <= 0.0
        error("Isothermal AlgebraicWMLESWallBC requires T_wall > 0.0.")
    end
    return AlgebraicWMLESWallBC(
        ux, uy, uz, is_isothermal, T_wall, kappa_vk, B_log, Pr_t, tol, Int32(max_iters),
    )
end

@inline is_wmles_wall(::AbstractWallBC) = false
@inline is_wmles_wall(::AlgebraicWMLESWallBC) = true
@inline wmles_model_bc(bc::AlgebraicWMLESWallBC) = bc
@inline wmles_model_bc(::AbstractWallBC) = AlgebraicWMLESWallBC()

@inline function eval_wall_tangential_velocity(
    bc::AlgebraicWMLESWallBC,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    wn::Float64,
)
    un_spec = bc.ux * nx + bc.uy * ny + bc.uz * nz
    return (
        bc.ux + (wn - un_spec) * nx,
        bc.uy + (wn - un_spec) * ny,
        bc.uz + (wn - un_spec) * nz,
    )
end

"""
    WMLESFilterState{VF}

Strictly cell-local Yang-style exponential temporal filter state storing
time-filtered cell primitives `(rho, u, v, w, T)` to suppress log-layer
mismatch on coarse wall-adjacent Voronoi cells without stencil lookups.
"""
mutable struct WMLESFilterState{VF <: AbstractVector{Float64}}
    rho::VF
    u::VF
    v::VF
    w::VF
    T::VF
    T_filter::Float64
    initialized::Bool
end

"""
    WMLESFilterState(backend, n_cells; T_filter=0.0)

Allocate a `WMLESFilterState` for `n_cells` cells on `backend` with exponential
filter timescale `T_filter` (`T_filter <= 0.0` bypasses temporal smoothing).
"""
function WMLESFilterState(backend, n_cells::Integer; T_filter::Float64 = 0.0)
    nc = Int(n_cells)
    rho = zeros_device(backend, Float64, nc)
    return WMLESFilterState{typeof(rho)}(
        rho,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        T_filter,
        false,
    )
end

"""
    initialize_wmles_filter!(filter::WMLESFilterState, prim::PrimitiveState)

Seed the temporal filter arrays on-device from an instantaneous `PrimitiveState`.
"""
function initialize_wmles_filter!(filter::WMLESFilterState, prim::PrimitiveState)
    copyto!(filter.rho, prim.rho)
    copyto!(filter.u, prim.u)
    copyto!(filter.v, prim.v)
    copyto!(filter.w, prim.w)
    copyto!(filter.T, prim.T)
    filter.initialized = true
    return filter
end

@kernel function update_wmles_filter_kernel!(
    f_rho, f_u, f_v, f_w, f_T,
    @Const(rho), @Const(u), @Const(v), @Const(w), @Const(T),
    eps_f::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        one_minus_eps = 1.0 - eps_f
        f_rho[c] = one_minus_eps * f_rho[c] + eps_f * rho[c]
        f_u[c] = one_minus_eps * f_u[c] + eps_f * u[c]
        f_v[c] = one_minus_eps * f_v[c] + eps_f * v[c]
        f_w[c] = one_minus_eps * f_w[c] + eps_f * w[c]
        f_T[c] = one_minus_eps * f_T[c] + eps_f * T[c]
    end
end

"""
    update_wmles_filter!(filter::WMLESFilterState, prim::PrimitiveState, dt::Float64)

Advance the cell-local exponential temporal filter on-device using
`eps_f = (dt / T_filter) / (1 + dt / T_filter)`. Initializes from `prim` on the
first call or when `T_filter <= 0.0`.
"""
function update_wmles_filter!(
    filter::WMLESFilterState,
    prim::PrimitiveState,
    dt::Float64,
)
    n_cells = length(prim)
    if length(filter.rho) != n_cells
        backend = KernelAbstractions.get_backend(prim.rho)
        filter.rho = zeros_device(backend, Float64, n_cells)
        filter.u = zeros_device(backend, Float64, n_cells)
        filter.v = zeros_device(backend, Float64, n_cells)
        filter.w = zeros_device(backend, Float64, n_cells)
        filter.T = zeros_device(backend, Float64, n_cells)
        filter.initialized = false
    end
    if !filter.initialized || filter.T_filter <= 0.0 || dt <= 0.0
        return initialize_wmles_filter!(filter, prim)
    end
    n_cells == 0 && return filter
    ratio = dt / filter.T_filter
    eps_f = ratio / (1.0 + ratio)
    backend = KernelAbstractions.get_backend(prim.rho)
    update_wmles_filter_kernel!(backend)(
        filter.rho, filter.u, filter.v, filter.w, filter.T,
        prim.rho, prim.u, prim.v, prim.w, prim.T,
        eps_f;
        ndrange = n_cells,
    )
    return filter
end

"""
    spalding_yplus(u_plus, kappa_vk=0.41, B_log=5.2) -> Float64

Evaluate Spalding's unified law of the wall `y+(u+)` spanning viscous sublayer,
buffer layer, and logarithmic layer smoothly.
"""
@inline function spalding_yplus(
    u_plus::Float64,
    kappa_vk::Float64 = 0.41,
    B_log::Float64 = 5.2,
)
    ku = kappa_vk * u_plus
    exp_neg_kB = exp(-kappa_vk * B_log)
    return u_plus + exp_neg_kB * (exp(ku) - 1.0 - ku - 0.5 * ku * ku - (ku * ku * ku) / 6.0)
end

"""
    solve_spalding_utau(U_par, y_w, rho_w, mu_w; kappa_vk=0.41, B_log=5.2, tol=1.0e-10, max_iters=40) -> Float64

Solve Spalding's algebraic wall law for the friction velocity `u_tau` using
globally convergent safeguarded Newton-Raphson on-device to relative tolerance
`tol`. Smoothly recovers the exact laminar sublayer limit `u_tau = sqrt(nu_w * U_par / y_w)`
as `Re_y = rho_w * U_par * y_w / mu_w -> 0`.
"""
@inline function solve_spalding_utau(
    U_par::Float64,
    y_w::Float64,
    rho_w::Float64,
    mu_w::Float64,
    kappa_vk::Float64 = 0.41,
    B_log::Float64 = 5.2,
    tol::Float64 = 1.0e-10,
    max_iters::Int32 = Int32(40),
)
    if U_par <= 1.0e-15 || y_w <= 0.0 || rho_w <= 0.0 || mu_w <= 0.0
        return 0.0
    end
    re_y = rho_w * U_par * y_w / mu_w
    u_lam = sqrt(re_y)
    if re_y <= 1.0e-6
        return U_par / max(u_lam, 1.0e-30)
    end

    exp_neg_kB = exp(-kappa_vk * B_log)
    lo = 0.0
    hi = u_lam
    u_log = re_y > 10.0 ? ((log(re_y) / kappa_vk) + B_log) : u_lam
    u_p = clamp(u_log, 0.1 * min(u_lam, 1.0), hi)
    if re_y > 100.0
        u_try = min(hi, u_log)
        ku_try = min(kappa_vk * u_try, 80.0)
        eku_try = exp(ku_try)
        yp_try = u_try + exp_neg_kB * (eku_try - 1.0 - ku_try - 0.5 * ku_try * ku_try - (ku_try * ku_try * ku_try) / 6.0)
        if yp_try > re_y / u_try
            hi = u_try
        end
        u_p = min(u_p, hi)
    end
    if u_p <= 0.0 || u_p > hi
        u_p = 0.5 * hi
    end

    for _ in Int32(1):max_iters
        ku = min(kappa_vk * u_p, 80.0)
        eku = exp(ku)
        poly_val = eku - 1.0 - ku - 0.5 * ku * ku - (ku * ku * ku) / 6.0
        poly_der = kappa_vk * (eku - 1.0 - ku - 0.5 * ku * ku)

        y_p = u_p + exp_neg_kB * poly_val
        inv_up = 1.0 / u_p
        f_val = y_p - re_y * inv_up
        df_du = 1.0 + exp_neg_kB * poly_der + re_y * inv_up * inv_up

        if f_val > 0.0
            hi = min(hi, u_p)
        else
            lo = max(lo, u_p)
        end

        step = f_val / df_du
        u_next = u_p - step
        if !(u_next > lo && u_next < hi)
            u_next = 0.5 * (lo + hi)
        end

        rel_err = abs(f_val) / max(y_p, 1.0)
        rel_step = abs(u_next - u_p) / max(u_next, 1.0e-30)
        u_p = u_next
        if rel_err <= tol && rel_step <= tol
            break
        end
    end

    return U_par / max(u_p, 1.0e-30)
end

"""
    van_driest_velocity(U_par, T_cell, T_wall, T_recovery) -> Float64

Evaluate the compressible van Driest transformed velocity `U_vd` accounting
for wall-to-cell density variation under the Crocco-Busemann temperature-
velocity relation. Smoothly reduces to `U_par` in the constant-density limit.
"""
@inline function van_driest_velocity(
    U_par::Float64,
    T_cell::Float64,
    T_wall::Float64,
    T_recovery::Float64,
)
    if U_par <= 1.0e-15 || T_wall <= 0.0 || T_cell <= 0.0
        return U_par
    end
    dT_rec = max(T_recovery - T_cell, 0.0)
    b_cb = (T_recovery - T_wall) / T_wall
    a_sq = dT_rec / T_wall
    if a_sq <= 1.0e-10
        if abs(b_cb) <= 1.0e-10
            return U_par
        end
        ratio = max(1.0 + b_cb, 1.0e-6)
        return U_par * (2.0 * (sqrt(ratio) - 1.0) / b_cb)
    end
    a_cb = sqrt(a_sq)
    disc = sqrt(b_cb * b_cb + 4.0 * a_sq)
    arg1 = clamp((2.0 * a_sq - b_cb) / disc, -1.0, 1.0)
    arg2 = clamp(-b_cb / disc, -1.0, 1.0)
    return (U_par / a_cb) * (asin(arg1) - asin(arg2))
end

"""
    eval_wmles_wall_flux(rho_f, u_f, v_f, w_f, p_f, T_f, uw, vw, ww, nx, ny, nz, y_w, eos, bc) -> (vfu, vfv, vfw, vfe, tau_w, q_out)

Evaluate strictly cell-local compressible algebraic WMLES momentum and energy
fluxes leaving the fluid across a `FACE_SOLID_WALL` face with fluid-outward
normal `(nx, ny, nz)` and moving-wall velocity `(uw, vw, ww)`.
"""
@inline function eval_wmles_wall_flux(
    rho_f::Float64,
    u_f::Float64,
    v_f::Float64,
    w_f::Float64,
    p_f::Float64,
    T_f::Float64,
    uw::Float64,
    vw::Float64,
    ww::Float64,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    y_w::Float64,
    eos::IdealGasEOS,
    bc::AlgebraicWMLESWallBC,
)
    if eos.mu <= 0.0 || y_w <= 0.0
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    end

    ux_rel = u_f - uw
    uy_rel = v_f - vw
    uz_rel = w_f - ww
    un_rel = ux_rel * nx + uy_rel * ny + uz_rel * nz
    utx = ux_rel - un_rel * nx
    uty = uy_rel - un_rel * ny
    utz = uz_rel - un_rel * nz
    U_par = sqrt(utx * utx + uty * uty + utz * utz)

    cp = eos_cp(eos)
    r_rec = cbrt(eos.Pr)
    T_cell = max(T_f, 1.0e-12)
    T_rec = T_cell + r_rec * 0.5 * U_par * U_par / cp
    T_wall = bc.is_isothermal ? bc.T_wall : T_rec
    rho_w = max(p_f / (eos.R_gas * max(T_wall, 1.0e-12)), 1.0e-30)
    mu_w = eos.mu

    if U_par <= 1.0e-15
        q_out = bc.is_isothermal ? (-eos_kappa(eos) * (T_wall - T_cell) / y_w) : 0.0
        return (0.0, 0.0, 0.0, q_out, 0.0, q_out)
    end

    U_vd = van_driest_velocity(U_par, T_cell, T_wall, T_rec)
    u_tau = solve_spalding_utau(
        U_vd, y_w, rho_w, mu_w, bc.kappa_vk, bc.B_log, bc.tol, bc.max_iters,
    )
    tau_w = rho_w * u_tau * u_tau
    inv_U = 1.0 / U_par
    tx = utx * inv_U
    ty = uty * inv_U
    tz = utz * inv_U

    vfu = tau_w * tx
    vfv = tau_w * ty
    vfw = tau_w * tz

    q_out = 0.0
    if bc.is_isothermal
        y_plus = rho_w * u_tau * y_w / mu_w
        q_lam = -eos_kappa(eos) * (T_wall - T_cell) / y_w
        q_turb = -(tau_w * inv_U) * (cp / bc.Pr_t) * (T_wall - T_rec)
        blend = smoothstep01((y_plus - 5.0) / 10.0)
        q_out = (1.0 - blend) * q_lam + blend * q_turb
    end

    vfe = (vfu * uw + vfv * vw + vfw * ww) + q_out
    return (vfu, vfv, vfw, vfe, tau_w, q_out)
end

@kernel function apply_volumetric_body_force_kernel!(
    rhou,
    rhov,
    rhow,
    rhoE,
    @Const(rho),
    fx::Float64,
    fy::Float64,
    fz::Float64,
    dt::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        r = max(rho[c], 1.0e-30)
        inv_r = 1.0 / r
        ru0 = rhou[c]
        rv0 = rhov[c]
        rw0 = rhow[c]
        ru1 = ru0 + dt * fx
        rv1 = rv0 + dt * fy
        rw1 = rw0 + dt * fz
        rhou[c] = ru1
        rhov[c] = rv1
        rhow[c] = rw1
        dke = 0.5 * inv_r * ((ru1 * ru1 + rv1 * rv1 + rw1 * rw1) - (ru0 * ru0 + rv0 * rv0 + rw0 * rw0))
        rhoE[c] += dke
    end
end

"""
    apply_volumetric_body_force!(state::EulerState, fx, fy, fz, dt)

Apply a constant volumetric momentum source `(fx, fy, fz)` (force per unit
volume, e.g. streamwise channel pressure gradient `fx = tau_w / delta`) to
`state` on-device over time step `dt`, updating kinetic energy consistently so
internal energy / temperature is preserved.
"""
function apply_volumetric_body_force!(
    state::EulerState,
    fx::Float64,
    fy::Float64,
    fz::Float64,
    dt::Float64,
)
    n_cells = length(state)
    (n_cells == 0 || dt == 0.0) && return state
    if fx == 0.0 && fy == 0.0 && fz == 0.0
        return state
    end
    backend = KernelAbstractions.get_backend(state.rho)
    apply_volumetric_body_force_kernel!(backend)(
        state.rhou,
        state.rhov,
        state.rhow,
        state.rhoE,
        state.rho,
        fx, fy, fz, dt;
        ndrange = n_cells,
    )
    return state
end
