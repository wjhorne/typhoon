@inline function safe_specific_enthalpy(
    eos::IdealGasEOS,
    rho_star::Float64,
    p_star::Float64,
    rho_n::Float64,
    p_n::Float64,
)
    r_eff = rho_star > 1.0e-6 * rho_n ? rho_star : rho_n
    p_eff = p_star > 1.0e-6 * p_n ? p_star : p_n
    return eos_specific_enthalpy(eos, max(r_eff, 1.0e-30), max(p_eff, 1.0e-30))
end

"""
    IMEXConfig{L, O, W}

Configuration for the unified face-blended IMEX Helmholtz all-speed solver.

Fields:
- `fv`: `ExplicitFVConfig` used for Stage A explicit predictor and BCs
- `cfl_stiff_lo`, `cfl_stiff_hi`: acoustic-CFL smoothstep ramp bounds for `theta_stiff` (defaults `0.5`, `1.0`)
- `sigma_p_lo`, `sigma_p_hi`: normalized face pressure-jump ramp bounds for `psi_shock` (defaults `0.05`, `0.25`)
- `eps_omega`: regularization floor in the compressive Ducros denominator (default `1.0e-12`)
- `shock_dilation_rings`: number of 1-ring neighbor dilations applied to `psi_shock` (default `1`)
- `picard_iters`: number of optional nonlinear Picard residual sub-iterations `R_NL` (default `0`)
- `pcg_rtol`, `pcg_atol`, `pcg_max_iters`: stopping tolerances for the on-device Jacobi-PCG Helmholtz solve
- `cfl_conv`, `cfl_exp`: convective and shock-face explicit acoustic CFL limits for `compute_imex_dt`
- `ma_limit_implicit`: HLLC-LM low-Mach cutoff used for the implicit share of each interior face.
  The explicit Stage A star-pressure dissipation is evaluated with
  `phi_eff = (1 - theta_f) * phi(Ma / fv.ma_limit) + theta_f * phi(Ma / ma_limit_implicit)`, so
  faces with resolved acoustics keep standard HLLC-LM while implicit faces carry dissipation at
  the advective speed `phi c ~ (pi/2) |u| / ma_limit_implicit` (default `1.0`)
- `pressure_dissipation_cfl`: explicit stability bound on `phi_eff * c * dt / d` for that
  dissipation, enforced by `compute_imex_dt` (default `0.8`)
- `rhie_chow_coeff`: scale of the implicit Rhie-Chow pressure dissipation carried by the
  implicit share `theta_f` of each interior face mass flux (default `1.0`, `0.0` disables)
- `rhie_chow_time_scale`: `:acoustic` uses `tau = min(L / (2 c), dt_stage)`, which equals the
  HLLC mass-flux dissipation time where faces start blending implicit (`c dt / d = 0.5`) and is
  independent of `dt` on fully implicit faces; `:convective` uses
  `tau = L / max(|u - w|, phi c, 2 nu / L, mach_floor c)` (default `:acoustic`)
- `rhie_chow_mach_floor`: lower bound on the convective Rhie-Chow velocity scale as a fraction
  of the sound speed (default `1.0e-3`)
"""
struct IMEXConfig{
    L <: AbstractSlopeLimiter,
    O <: AbstractOpenBC,
    W <: AbstractWallBC,
    T <: AbstractTurbulenceModel,
}
    fv::ExplicitFVConfig{L, O, W, T}
    cfl_stiff_lo::Float64
    cfl_stiff_hi::Float64
    sigma_p_lo::Float64
    sigma_p_hi::Float64
    eps_omega::Float64
    shock_dilation_rings::Int32
    picard_iters::Int32
    pcg_rtol::Float64
    pcg_atol::Float64
    pcg_max_iters::Int32
    cfl_conv::Float64
    cfl_exp::Float64
    preconditioner::Symbol
    amg_config::AMGConfig
    ma_limit_implicit::Float64
    pressure_dissipation_cfl::Float64
    rhie_chow_coeff::Float64
    rhie_chow_time_scale::Symbol
    rhie_chow_mach_floor::Float64
end

function IMEXConfig(
    fv::ExplicitFVConfig = ExplicitFVConfig();
    cfl_stiff_lo::Float64 = 0.5,
    cfl_stiff_hi::Float64 = 1.0,
    sigma_p_lo::Float64 = 0.05,
    sigma_p_hi::Float64 = 0.25,
    eps_omega::Float64 = 1.0e-12,
    shock_dilation_rings::Integer = 1,
    picard_iters::Integer = 0,
    pcg_rtol::Float64 = 1.0e-10,
    pcg_atol::Float64 = 1.0e-14,
    pcg_max_iters::Integer = 500,
    cfl_conv::Float64 = 0.4,
    cfl_exp::Float64 = 0.4,
    preconditioner::Symbol = :auto,
    amg_config::AMGConfig = AMGConfig(),
    ma_limit_implicit::Float64 = 1.0,
    pressure_dissipation_cfl::Float64 = 0.8,
    rhie_chow_coeff::Float64 = 1.0,
    rhie_chow_time_scale::Symbol = :acoustic,
    rhie_chow_mach_floor::Float64 = 1.0e-3,
)
    cfl_stiff_hi > cfl_stiff_lo || error("IMEXConfig requires cfl_stiff_hi > cfl_stiff_lo.")
    sigma_p_hi > sigma_p_lo || error("IMEXConfig requires sigma_p_hi > sigma_p_lo.")
    eps_omega > 0.0 || error("IMEXConfig requires eps_omega > 0.0.")
    shock_dilation_rings >= 0 || error("IMEXConfig requires shock_dilation_rings >= 0.")
    picard_iters >= 0 || error("IMEXConfig requires picard_iters >= 0.")
    pcg_max_iters > 0 || error("IMEXConfig requires pcg_max_iters > 0.")
    cfl_conv > 0.0 || error("IMEXConfig requires cfl_conv > 0.0.")
    cfl_exp > 0.0 || error("IMEXConfig requires cfl_exp > 0.0.")
    preconditioner in (:auto, :amg, :jacobi) ||
        error("IMEXConfig requires preconditioner in (:auto, :amg, :jacobi).")
    ma_limit_implicit >= 0.0 || error("IMEXConfig requires ma_limit_implicit >= 0.0.")
    pressure_dissipation_cfl > 0.0 || error("IMEXConfig requires pressure_dissipation_cfl > 0.0.")
    rhie_chow_coeff >= 0.0 || error("IMEXConfig requires rhie_chow_coeff >= 0.0.")
    rhie_chow_time_scale in (:acoustic, :convective) ||
        error("IMEXConfig requires rhie_chow_time_scale in (:acoustic, :convective).")
    rhie_chow_mach_floor > 0.0 || error("IMEXConfig requires rhie_chow_mach_floor > 0.0.")
    return IMEXConfig(
        fv,
        cfl_stiff_lo,
        cfl_stiff_hi,
        sigma_p_lo,
        sigma_p_hi,
        eps_omega,
        Int32(shock_dilation_rings),
        Int32(picard_iters),
        pcg_rtol,
        pcg_atol,
        Int32(pcg_max_iters),
        cfl_conv,
        cfl_exp,
        preconditioner,
        amg_config,
        ma_limit_implicit,
        pressure_dissipation_cfl,
        rhie_chow_coeff,
        rhie_chow_time_scale,
        rhie_chow_mach_floor,
    )
end

"""
    IMEXStepResult

Diagnostic telemetry returned by `advance_imex_step!`.
"""
struct IMEXStepResult
    pcg_result::PCGResult
    total_pcg_iters::Int32
    picard_iters::Int32
    max_theta::Float64
    mean_theta::Float64
    max_psi_shock::Float64
    max_cfl_a::Float64
    b_lin_norm::Float64
    delta_p_max::Float64
end

"""
    IMEXWorkspace{VF}

Reusable device-resident workspace for unified face-blended IMEX steps,
combining Stage A `ExplicitFVWorkspace`, Stage B enthalpy-weighted Helmholtz
coefficients, sensor fields, and `PCGWorkspace`.
"""
mutable struct IMEXWorkspace{VF <: AbstractVector{Float64}}
    fv_ws::ExplicitFVWorkspace{VF}
    state_star::EulerState{VF}
    prim_star::PrimitiveState{VF}
    rk_stage1::EulerState{VF}
    p_ref::VF
    pcg_ws::PCGWorkspace{VF}
    phi_duc::VF
    cell_psi_max::VF
    helmholtz_diag::VF
    b_lin::VF
    rhs_total::VF
    delta_p::VF
    cell_inv_dt::VF
    face_cfl_a::VF
    theta_stiff::VF
    psi_shock::VF
    theta::VF
    face_active_mask::VF
    face_h_tilde::VF
    face_u_tilde::VF
    face_v_tilde::VF
    face_w_tilde::VF
    face_H_tilde::VF
    face_dm_star::VF
    face_dm::VF
    face_weight::VF
    face_pressure_coupling::VF
    face_inv_dt::VF
    face_pdiss_inv_dt::VF
    corr_rho::VF
    corr_rhou::VF
    corr_rhov::VF
    corr_rhow::VF
    corr_rhoE::VF
end

function IMEXWorkspace(backend, n_cells::Integer, n_faces::Integer)
    nc = Int(n_cells)
    nf = max(Int(n_faces), 1)
    phi_duc = zeros_device(backend, Float64, nc)
    return IMEXWorkspace{typeof(phi_duc)}(
        ExplicitFVWorkspace(backend, nc, nf),
        EulerState(backend, nc),
        PrimitiveState(backend, nc),
        EulerState(backend, nc),
        zeros_device(backend, Float64, nc),
        PCGWorkspace(backend, nc),
        phi_duc,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
    )
end

function ensure_imex_workspace!(
    ws::IMEXWorkspace,
    n_cells::Integer,
    n_faces::Integer,
)
    backend = KernelAbstractions.get_backend(ws.phi_duc)
    nc = Int(n_cells)
    nf = max(Int(n_faces), 1)
    ensure_explicit_workspace!(ws.fv_ws, nc, nf)
    if length(ws.phi_duc) != nc
        ws.state_star = EulerState(backend, nc)
        ws.prim_star = PrimitiveState(backend, nc)
        ws.rk_stage1 = EulerState(backend, nc)
        ws.p_ref = zeros_device(backend, Float64, nc)
        ws.pcg_ws = PCGWorkspace(backend, nc)
        ws.phi_duc = zeros_device(backend, Float64, nc)
        ws.cell_psi_max = zeros_device(backend, Float64, nc)
        ws.helmholtz_diag = zeros_device(backend, Float64, nc)
        ws.b_lin = zeros_device(backend, Float64, nc)
        ws.rhs_total = zeros_device(backend, Float64, nc)
        ws.delta_p = zeros_device(backend, Float64, nc)
        ws.cell_inv_dt = zeros_device(backend, Float64, nc)
    end
    if length(ws.theta) < nf
        ws.face_cfl_a = zeros_device(backend, Float64, nf)
        ws.theta_stiff = zeros_device(backend, Float64, nf)
        ws.psi_shock = zeros_device(backend, Float64, nf)
        ws.theta = zeros_device(backend, Float64, nf)
        ws.face_active_mask = zeros_device(backend, Float64, nf)
        ws.face_h_tilde = zeros_device(backend, Float64, nf)
        ws.face_u_tilde = zeros_device(backend, Float64, nf)
        ws.face_v_tilde = zeros_device(backend, Float64, nf)
        ws.face_w_tilde = zeros_device(backend, Float64, nf)
        ws.face_H_tilde = zeros_device(backend, Float64, nf)
        ws.face_dm_star = zeros_device(backend, Float64, nf)
        ws.face_dm = zeros_device(backend, Float64, nf)
        ws.face_weight = zeros_device(backend, Float64, nf)
        ws.face_pressure_coupling = zeros_device(backend, Float64, nf)
        ws.face_inv_dt = zeros_device(backend, Float64, nf)
        ws.face_pdiss_inv_dt = zeros_device(backend, Float64, nf)
        ws.corr_rho = zeros_device(backend, Float64, nf)
        ws.corr_rhou = zeros_device(backend, Float64, nf)
        ws.corr_rhov = zeros_device(backend, Float64, nf)
        ws.corr_rhow = zeros_device(backend, Float64, nf)
        ws.corr_rhoE = zeros_device(backend, Float64, nf)
    end
    return ws
end

@kernel function compute_compressive_ducros_kernel!(
    phi_duc,
    @Const(du_dx), @Const(du_dy), @Const(du_dz),
    @Const(dv_dx), @Const(dv_dy), @Const(dv_dz),
    @Const(dw_dx), @Const(dw_dy), @Const(dw_dz),
    eps_omega_sq::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        div_u = du_dx[c] + dv_dy[c] + dw_dz[c]
        wx = dw_dy[c] - dv_dz[c]
        wy = du_dz[c] - dw_dx[c]
        wz = dv_dx[c] - du_dy[c]
        vort_sq = wx * wx + wy * wy + wz * wz
        neg_div = max(-div_u, 0.0)
        denom = div_u * div_u + vort_sq + eps_omega_sq
        phi_duc[c] = (neg_div * neg_div) / denom
    end
end

@kernel function compute_raw_imex_face_sensors_kernel!(
    face_cfl_a,
    theta_stiff,
    psi_shock,
    face_active_mask,
    @Const(rho),
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(p),
    @Const(c_sound),
    @Const(phi_duc),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_cx),
    @Const(face_cy),
    @Const(face_cz),
    @Const(face_wn),
    @Const(face_dist),
    eos::IdealGasEOS,
    open_bc::AbstractOpenBC,
    wall_bc::AbstractWallBC,
    dt::Float64,
    t::Float64,
    cfl_stiff_lo::Float64,
    inv_cfl_span::Float64,
    sigma_p_lo::Float64,
    inv_sigma_span::Float64,
)
    f = Int32(@index(Global))
    @inbounds begin
        o = face_owner[f]
        nb = face_neighbor[f]
        tag = face_tag[f]
        df = max(face_dist[f], 1.0e-15)

        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nb > Int32(0)
            if o == nb
                face_cfl_a[f] = 0.0
                theta_stiff[f] = 0.0
                psi_shock[f] = 0.0
                face_active_mask[f] = 0.0
            else
                c_max = max(c_sound[o], c_sound[nb])
                cfl_a = c_max * dt / df
                ts = smoothstep01((cfl_a - cfl_stiff_lo) * inv_cfl_span)
                duc_f = max(phi_duc[o], phi_duc[nb])
                p_o = p[o]
                p_nb = p[nb]
                p_avg = max(0.5 * (p_o + p_nb), 1.0e-30)
                sigma_p = abs(p_nb - p_o) / p_avg
                ps = duc_f * smoothstep01((sigma_p - sigma_p_lo) * inv_sigma_span)
                face_cfl_a[f] = cfl_a
                theta_stiff[f] = ts
                psi_shock[f] = ps
                face_active_mask[f] = 1.0
            end
        elseif tag == FACE_OPEN || (tag == FACE_SOLID_WALL && is_characteristic_wall(wall_bc))
            nx = face_nx[f]
            ny = face_ny[f]
            nz = face_nz[f]
            wn = face_wn[f]
            if tag == FACE_OPEN
                rho_ref, u_ref, v_ref, w_ref, p_ref = eval_open_bc(
                    open_bc,
                    face_cx[f], face_cy[f], face_cz[f],
                    nx, ny, nz,
                    t,
                    rho[o], u[o], v[o], w[o], p[o],
                )
            else
                rho_ref, u_ref, v_ref, w_ref, p_ref = eval_characteristic_wall_state(wall_bc)
            end
            c_ref = eos_sound_speed(eos, rho_ref, p_ref)
            c_o = c_sound[o]
            c_max = max(c_o, c_ref)
            cfl_a = c_max * dt / (2.0 * df)
            un_o_rel = abs((u[o] * nx + v[o] * ny + w[o] * nz) - wn)
            un_ref_rel = abs((u_ref * nx + v_ref * ny + w_ref * nz) - wn)
            is_supersonic_open = (un_o_rel >= c_o) || (un_ref_rel >= c_ref)
            ts = is_supersonic_open ? 0.0 : smoothstep01((cfl_a - cfl_stiff_lo) * inv_cfl_span)
            p_o = p[o]
            p_avg = max(0.5 * (p_o + p_ref), 1.0e-30)
            sigma_p = abs(p_ref - p_o) / p_avg
            ps = phi_duc[o] * smoothstep01((sigma_p - sigma_p_lo) * inv_sigma_span)
            face_cfl_a[f] = cfl_a
            theta_stiff[f] = ts
            psi_shock[f] = ps
            face_active_mask[f] = 1.0
        else
            cfl_a = c_sound[o] * dt / (2.0 * df)
            ts = smoothstep01((cfl_a - cfl_stiff_lo) * inv_cfl_span)
            face_cfl_a[f] = cfl_a
            theta_stiff[f] = ts
            psi_shock[f] = 0.0
            face_active_mask[f] = 1.0
        end
    end
end

@kernel function reduce_cell_max_psi_kernel!(
    cell_psi_max,
    @Const(psi_shock),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        m = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            v = psi_shock[f]
            if v > m
                m = v
            end
        end
        cell_psi_max[c] = m
    end
end

@kernel function dilate_face_psi_kernel!(
    psi_shock,
    @Const(cell_psi_max),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    f = Int32(@index(Global))
    @inbounds begin
        o = face_owner[f]
        nb = face_neighbor[f]
        tag = face_tag[f]
        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nb > Int32(0)
            if o != nb
                psi_shock[f] = max(psi_shock[f], max(cell_psi_max[o], cell_psi_max[nb]))
            else
                psi_shock[f] = 0.0
            end
        else
            psi_shock[f] = max(psi_shock[f], cell_psi_max[o])
        end
    end
end

@kernel function finalize_imex_theta_kernel!(
    theta,
    @Const(theta_stiff),
    @Const(psi_shock),
)
    f = Int32(@index(Global))
    @inbounds theta[f] = theta_stiff[f] * (1.0 - psi_shock[f])
end

"""
    compute_imex_sensors!(ws, prim, grads, step, config; dt=step.dt, t=0.0) -> IMEXWorkspace

Compute the Galilean-invariant, contact-safe face-blending sensor
`theta_f = theta_stiff_f * (1 - psi_shock_f)` on-device, including compressive
Ducros evaluation, pressure-jump shock detection, and optional 1-ring dilation.
"""
function compute_imex_sensors!(
    ws::IMEXWorkspace,
    prim::PrimitiveState,
    grads::PrimitiveGradients,
    step::MovingVoronoiStep,
    config::IMEXConfig;
    dt::Float64 = step.dt,
    t::Float64 = 0.0,
)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_faces = Int(graph.n_faces)
    ensure_imex_workspace!(ws, n_cells, n_faces)
    n_cells == 0 && return ws

    backend = KernelAbstractions.get_backend(prim.rho)
    compute_compressive_ducros_kernel!(backend)(
        ws.phi_duc,
        grads.du_dx, grads.du_dy, grads.du_dz,
        grads.dv_dx, grads.dv_dy, grads.dv_dz,
        grads.dw_dx, grads.dw_dy, grads.dw_dz,
        config.eps_omega * config.eps_omega;
        ndrange = n_cells,
    )

    if n_faces > 0
        compute_raw_imex_face_sensors_kernel!(backend)(
            ws.face_cfl_a,
            ws.theta_stiff,
            ws.psi_shock,
            ws.face_active_mask,
            prim.rho,
            prim.u,
            prim.v,
            prim.w,
            prim.p,
            prim.c,
            ws.phi_duc,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            graph.face_cx,
            graph.face_cy,
            graph.face_cz,
            step.face_wn,
            step.face_dist,
            config.fv.eos,
            config.fv.open_bc,
            config.fv.wall_bc,
            dt,
            t,
            config.cfl_stiff_lo,
            1.0 / (config.cfl_stiff_hi - config.cfl_stiff_lo),
            config.sigma_p_lo,
            1.0 / (config.sigma_p_hi - config.sigma_p_lo);
            ndrange = n_faces,
        )

        for _ in Int32(1):config.shock_dilation_rings
            reduce_cell_max_psi_kernel!(backend)(
                ws.cell_psi_max,
                ws.psi_shock,
                graph.cell_face_offsets,
                graph.cell_face_ids;
                ndrange = n_cells,
            )
            dilate_face_psi_kernel!(backend)(
                ws.psi_shock,
                ws.cell_psi_max,
                graph.face_owner,
                graph.face_neighbor,
                graph.face_tag;
                ndrange = n_faces,
            )
        end

        finalize_imex_theta_kernel!(backend)(
            ws.theta,
            ws.theta_stiff,
            ws.psi_shock;
            ndrange = n_faces,
        )
    end
    return ws
end

@kernel function compute_imex_conv_inv_dt_kernel!(
    cell_inv_dt,
    @Const(rho),
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(volume),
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
    @Const(face_wn),
    @Const(face_dist),
    @Const(mu_t),
    mu_eff_lam::Float64,
    turb_cfl_factor::Float64,
    has_mu_t::Bool,
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        rc = max(rho[c], 1.0e-30)
        uc = u[c]
        vc = v[c]
        wc = w[c]
        vol = max(volume[c], 1.0e-30)
        mu_eff = mu_eff_lam + (has_mu_t ? (mu_t[c] * turb_cfl_factor) : 0.0)

        conv_sum = 0.0
        visc_sum = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_PERIODIC && face_owner[f] == face_neighbor[f]
                continue
            end
            sgn = Float64(cell_face_sign[idx])
            nx = sgn * face_nx[f]
            ny = sgn * face_ny[f]
            nz = sgn * face_nz[f]
            wn = sgn * face_wn[f]
            area = face_area[f]
            un_rel = abs((uc * nx + vc * ny + wc * nz) - wn)
            conv_sum += un_rel * area
            if mu_eff > 0.0
                df = max(face_dist[f], 1.0e-15)
                visc_sum += area / df
            end
        end

        rate = 0.5 * conv_sum / vol
        if mu_eff > 0.0
            rate += (2.0 * mu_eff / (rc * vol)) * visc_sum
        end
        cell_inv_dt[c] = rate
    end
end

@kernel function compute_imex_shock_inv_dt_kernel!(
    face_inv_dt,
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(c_sound),
    @Const(psi_shock),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_wn),
    @Const(face_dist),
)
    f = Int32(@index(Global))
    @inbounds begin
        if psi_shock[f] <= 0.0
            face_inv_dt[f] = 0.0
            return
        end
        o = face_owner[f]
        nb = face_neighbor[f]
        tag = face_tag[f]
        df = max(face_dist[f], 1.0e-15)
        nx = face_nx[f]
        ny = face_ny[f]
        nz = face_nz[f]
        wn = face_wn[f]

        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nb > Int32(0)
            if o == nb
                face_inv_dt[f] = 0.0
            else
                c_max = max(c_sound[o], c_sound[nb])
                uf = 0.5 * (u[o] + u[nb]) - wn * nx
                vf = 0.5 * (v[o] + v[nb]) - wn * ny
                wf = 0.5 * (w[o] + w[nb]) - wn * nz
                u_rel = sqrt(uf * uf + vf * vf + wf * wf)
                face_inv_dt[f] = (c_max + u_rel) / df
            end
        else
            uf = u[o] - wn * nx
            vf = v[o] - wn * ny
            wf = w[o] - wn * nz
            u_rel = sqrt(uf * uf + vf * vf + wf * wf)
            face_inv_dt[f] = (c_sound[o] + u_rel) / (2.0 * df)
        end
    end
end

"""
    compute_imex_dt(state, step, config; workspace=nothing, t=0.0, dt_max=Inf) -> Float64

Compute the coupled global IMEX time step bound on-device:
- Convective (and explicit viscous) CFL bound across all cells (skipping 1-layer
  self-periodic extrusion faces), and
- Explicit acoustic+convective CFL bound strictly on shock-active faces
  (`psi_shock > 0`).
"""
function compute_imex_dt(
    state::EulerState,
    step::MovingVoronoiStep,
    config::IMEXConfig;
    workspace::Union{Nothing, IMEXWorkspace} = nothing,
    t::Float64 = 0.0,
    dt_max::Float64 = Inf,
)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_faces = Int(graph.n_faces)
    n_cells == 0 && return dt_max

    backend = KernelAbstractions.get_backend(state.rho)
    ws = workspace === nothing ? IMEXWorkspace(backend, n_cells, n_faces) : workspace
    ensure_imex_workspace!(ws, n_cells, n_faces)

    conserved_to_primitive!(ws.fv_ws.prim, state, config.fv.eos)
    compute_wlsq_gradients!(
        ws.fv_ws.grads,
        ws.fv_ws.prim,
        graph,
        step.gen_x_mid,
        step.gen_y_mid,
        step.gen_z_mid,
        step.centroid_x_mid,
        step.centroid_y_mid,
        step.centroid_z_mid,
        step.face_dist,
    )
    compute_imex_sensors!(ws, ws.fv_ws.prim, ws.fv_ws.grads, step, config; dt = step.dt, t = t)

    eos = config.fv.eos
    has_turb = is_turbulence_active(config.fv.turbulence)
    if has_turb
        compute_wale_eddy_viscosity!(ws.fv_ws.mu_t, ws.fv_ws.prim, ws.fv_ws.grads, step.vol_mid, config.fv.turbulence)
    end
    mu_eff_lam = eos.mu > 0.0 ? eos.mu * max(4.0 / 3.0, eos.gamma / eos.Pr) : 0.0
    turb_factor = max(4.0 / 3.0, eos.gamma / turbulence_prandtl(config.fv.turbulence))
    compute_imex_conv_inv_dt_kernel!(backend)(
        ws.cell_inv_dt,
        ws.fv_ws.prim.rho,
        ws.fv_ws.prim.u,
        ws.fv_ws.prim.v,
        ws.fv_ws.prim.w,
        step.vol_mid,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.cell_face_sign,
        graph.face_owner,
        graph.face_neighbor,
        graph.face_tag,
        graph.face_area,
        graph.face_nx,
        graph.face_ny,
        graph.face_nz,
        step.face_wn,
        step.face_dist,
        ws.fv_ws.mu_t,
        mu_eff_lam,
        turb_factor,
        has_turb;
        ndrange = n_cells,
    )

    if n_faces > 0
        compute_imex_shock_inv_dt_kernel!(backend)(
            ws.face_inv_dt,
            ws.fv_ws.prim.u,
            ws.fv_ws.prim.v,
            ws.fv_ws.prim.w,
            ws.fv_ws.prim.c,
            ws.psi_shock,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            step.face_wn,
            step.face_dist;
            ndrange = n_faces,
        )
    end
    synchronize_backend(backend)

    max_conv_rate = Float64(maximum(ws.cell_inv_dt))
    dt_conv = max_conv_rate > 0.0 ? (config.cfl_conv / max_conv_rate) : Inf

    dt_shock = Inf
    if n_faces > 0
        max_shock_rate = Float64(maximum(view(ws.face_inv_dt, 1:n_faces)))
        if max_shock_rate > 0.0
            dt_shock = config.cfl_exp / max_shock_rate
        end
    end

    dt_pressure_dissipation = Inf
    if n_faces > 0
        compute_pressure_dissipation_inv_dt_kernel!(backend)(
            ws.face_pdiss_inv_dt,
            ws.fv_ws.prim.u,
            ws.fv_ws.prim.v,
            ws.fv_ws.prim.w,
            ws.fv_ws.prim.c,
            ws.theta,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            step.face_wn,
            step.face_dist,
            config.fv.ma_limit,
            config.ma_limit_implicit;
            ndrange = n_faces,
        )
        synchronize_backend(backend)
        max_pdiss_rate = Float64(maximum(view(ws.face_pdiss_inv_dt, 1:n_faces)))
        if max_pdiss_rate > 0.0
            dt_pressure_dissipation = config.pressure_dissipation_cfl / max_pdiss_rate
        end
    end

    return min(dt_max, min(dt_conv, min(dt_shock, dt_pressure_dissipation)))
end

@kernel function assemble_imex_face_terms_kernel!(
    face_h_tilde,
    face_u_tilde,
    face_v_tilde,
    face_w_tilde,
    face_H_tilde,
    face_dm_star,
    face_weight,
    @Const(theta),
    @Const(rho_n),
    @Const(p_n),
    @Const(rho_star),
    @Const(rhou_star),
    @Const(rhov_star),
    @Const(rhow_star),
    @Const(u_star),
    @Const(v_star),
    @Const(w_star),
    @Const(p_star),
    @Const(c_star),
    @Const(flux_rho),
    @Const(face_p_fast),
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
    @Const(face_wn),
    @Const(face_dist),
    eos::IdealGasEOS,
    open_bc::AbstractOpenBC,
    wall_bc::AbstractWallBC,
    dt::Float64,
    t::Float64,
)
    f = Int32(@index(Global))
    @inbounds begin
        o = face_owner[f]
        nb = face_neighbor[f]
        tag = face_tag[f]
        area = face_area[f]
        nx = face_nx[f]
        ny = face_ny[f]
        nz = face_nz[f]
        wn = face_wn[f]
        df = max(face_dist[f], 1.0e-15)
        th = theta[f]

        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nb > Int32(0)
            if o == nb
                face_h_tilde[f] = 0.0
                face_u_tilde[f] = 0.0
                face_v_tilde[f] = 0.0
                face_w_tilde[f] = 0.0
                face_H_tilde[f] = 0.0
                face_dm_star[f] = 0.0
                face_weight[f] = 0.0
            else
                h_o = safe_specific_enthalpy(eos, rho_star[o], p_star[o], rho_n[o], p_n[o])
                h_nb = safe_specific_enthalpy(eos, rho_star[nb], p_star[nb], rho_n[nb], p_n[nb])
                ht = 0.5 * (h_o + h_nb)
                ut = 0.5 * (u_star[o] + u_star[nb])
                vt = 0.5 * (v_star[o] + v_star[nb])
                wt = 0.5 * (w_star[o] + w_star[nb])
                Ht = ht + 0.5 * (ut * ut + vt * vt + wt * wt)

                rhou_f = 0.5 * (rhou_star[o] + rhou_star[nb])
                rhov_f = 0.5 * (rhov_star[o] + rhov_star[nb])
                rhow_f = 0.5 * (rhow_star[o] + rhow_star[nb])
                rho_f = 0.5 * (rho_star[o] + rho_star[nb])
                F_rho_star = area > 0.0 ? (flux_rho[f] / area) : 0.0
                dm_s = (rhou_f * nx + rhov_f * ny + rhow_f * nz - rho_f * wn) - F_rho_star

                face_h_tilde[f] = ht
                face_u_tilde[f] = ut
                face_v_tilde[f] = vt
                face_w_tilde[f] = wt
                face_H_tilde[f] = Ht
                face_dm_star[f] = dm_s
                face_weight[f] = th * ht * area / df
            end
        elseif tag == FACE_OPEN || (tag == FACE_SOLID_WALL && is_characteristic_wall(wall_bc))
            if tag == FACE_OPEN
                _, u_ref, v_ref, w_ref, p_ref = eval_open_bc(
                    open_bc,
                    face_cx[f], face_cy[f], face_cz[f],
                    nx, ny, nz,
                    t,
                    rho_star[o], u_star[o], v_star[o], w_star[o], p_star[o],
                )
            else
                _, u_ref, v_ref, w_ref, p_ref = eval_characteristic_wall_state(wall_bc)
            end
            ht = safe_specific_enthalpy(eos, rho_star[o], p_star[o], rho_n[o], p_n[o])
            ut = u_star[o]
            vt = v_star[o]
            wt = w_star[o]
            Ht = ht + 0.5 * (ut * ut + vt * vt + wt * wt)
            cf = max(c_star[o], 1.0e-15)
            rf = max(rho_star[o], 1.0e-15 * rho_n[o])
            un_star = ut * nx + vt * ny + wt * nz
            un_ref = u_ref * nx + v_ref * ny + w_ref * nz
            open_bracket = (p_ref - face_p_fast[f]) + rf * cf * (un_star - un_ref)

            face_h_tilde[f] = ht
            face_u_tilde[f] = ut
            face_v_tilde[f] = vt
            face_w_tilde[f] = wt
            face_H_tilde[f] = Ht
            face_dm_star[f] = -open_bracket / cf
            face_weight[f] = th * ht * area / (cf * dt)
        else
            face_h_tilde[f] = 0.0
            face_u_tilde[f] = 0.0
            face_v_tilde[f] = 0.0
            face_w_tilde[f] = 0.0
            face_H_tilde[f] = 0.0
            face_dm_star[f] = 0.0
            face_weight[f] = 0.0
        end
    end
end

@kernel function apply_implicit_rhie_chow_coupling_kernel!(
    face_dm_star,
    face_weight,
    face_pressure_coupling,
    @Const(theta),
    @Const(face_h_tilde),
    @Const(face_u_tilde),
    @Const(face_v_tilde),
    @Const(face_w_tilde),
    @Const(rho_star),
    @Const(c_star),
    @Const(p_lagged),
    @Const(dp_dx),
    @Const(dp_dy),
    @Const(dp_dz),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_wn),
    @Const(face_dist),
    mu::Float64,
    ma_limit::Float64,
    rhie_chow_coeff::Float64,
    rhie_chow_mach_floor::Float64,
    dt::Float64,
    use_acoustic_rc_time::Bool,
)
    f = Int32(@index(Global))
    @inbounds begin
        o = face_owner[f]
        nb = face_neighbor[f]
        tag = face_tag[f]
        df = max(face_dist[f], 1.0e-15)
        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nb > Int32(0) && o != nb
            nx = face_nx[f]
            ny = face_ny[f]
            nz = face_nz[f]
            dx_on = df * nx + (centroid_x[nb] - gen_x[nb]) - (centroid_x[o] - gen_x[o])
            dy_on = df * ny + (centroid_y[nb] - gen_y[nb]) - (centroid_y[o] - gen_y[o])
            dz_on = df * nz + (centroid_z[nb] - gen_z[nb]) - (centroid_z[o] - gen_z[o])
            centroid_span = max(sqrt(dx_on * dx_on + dy_on * dy_on + dz_on * dz_on), 1.0e-15)

            wn = face_wn[f]
            rel_u = face_u_tilde[f] - wn * nx
            rel_v = face_v_tilde[f] - wn * ny
            rel_w = face_w_tilde[f] - wn * nz
            rel_speed = sqrt(rel_u * rel_u + rel_v * rel_v + rel_w * rel_w)
            c_f = max(0.5 * (c_star[o] + c_star[nb]), 1.0e-30)
            rho_f = max(0.5 * (rho_star[o] + rho_star[nb]), 1.0e-30)
            low_mach_weight = ma_limit > 0.0 ? sin(min(1.0, rel_speed / (c_f * ma_limit)) * (0.5 * pi)) : 1.0
            viscous_speed = 2.0 * mu / (rho_f * centroid_span)
            coupling_speed = max(max(rel_speed, low_mach_weight * c_f), max(viscous_speed, rhie_chow_mach_floor * c_f))
            tau_rc = rhie_chow_coeff * centroid_span / coupling_speed
            if use_acoustic_rc_time
                tau_rc = rhie_chow_coeff * min(centroid_span / (2.0 * c_f), dt)
            end

            compact_minus_wide_dp = (p_lagged[nb] - p_lagged[o]) -
                0.5 * ((dp_dx[o] + dp_dx[nb]) * dx_on + (dp_dy[o] + dp_dy[nb]) * dy_on + (dp_dz[o] + dp_dz[nb]) * dz_on)
            compact_coupling = tau_rc / centroid_span
            pressure_coupling = dt / df + compact_coupling

            face_dm_star[f] -= compact_coupling * compact_minus_wide_dp
            face_weight[f] = theta[f] * face_h_tilde[f] * face_area[f] * pressure_coupling / dt
            face_pressure_coupling[f] = pressure_coupling
        else
            face_pressure_coupling[f] = dt / df
        end
    end
end

@kernel function assemble_helmholtz_cell_system_kernel!(
    helmholtz_diag,
    b_lin,
    @Const(p_n),
    @Const(p_star),
    @Const(vol_end),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    @Const(theta),
    @Const(face_h_tilde),
    @Const(face_dm_star),
    @Const(face_weight),
    wall_bc::AbstractWallBC,
    gamma::Float64,
    dt::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        inv_dt = 1.0 / dt
        mass_diag = vol_end[c] / ((gamma - 1.0) * dt * dt)
        diag_c = mass_diag
        rhs_c = mass_diag * (p_star[c] - p_n[c])

        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                o = face_owner[f]
                nb = face_neighbor[f]
                if o != nb
                    sgn = Float64(cell_face_sign[idx])
                    diag_c += face_weight[f]
                    rhs_c -= (sgn * inv_dt) * theta[f] * face_h_tilde[f] * face_dm_star[f] * face_area[f]
                end
            elseif tag == FACE_OPEN || (tag == FACE_SOLID_WALL && is_characteristic_wall(wall_bc))
                sgn = Float64(cell_face_sign[idx])
                diag_c += face_weight[f]
                rhs_c -= (sgn * inv_dt) * theta[f] * face_h_tilde[f] * face_dm_star[f] * face_area[f]
            end
        end

        helmholtz_diag[c] = diag_c
        b_lin[c] = rhs_c
    end
end

@kernel function apply_helmholtz_kernel!(
    y,
    @Const(v),
    @Const(helmholtz_diag),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_weight),
)
    c = Int32(@index(Global))
    @inbounds begin
        acc = helmholtz_diag[c] * v[c]
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                o = face_owner[f]
                nb = face_neighbor[f]
                if o != nb
                    other = (o == c) ? nb : o
                    acc -= face_weight[f] * v[other]
                end
            end
        end
        y[c] = acc
    end
end

"""
    apply_helmholtz_operator!(y, v, ws, graph)

Apply the assembled enthalpy-weighted SPD Helmholtz operator `y = A v` on-device
without atomics.
"""
function apply_helmholtz_operator!(
    y::AbstractVector{Float64},
    v::AbstractVector{Float64},
    ws::IMEXWorkspace,
    graph::FaceGraph,
)
    n_cells = Int(graph.n_cells)
    n_cells == 0 && return y
    backend = KernelAbstractions.get_backend(y)
    apply_helmholtz_kernel!(backend)(
        y,
        v,
        ws.helmholtz_diag,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.face_owner,
        graph.face_neighbor,
        graph.face_tag,
        ws.face_weight;
        ndrange = n_cells,
    )
    return y
end

@kernel function compute_imex_stage_b_fluxes_kernel!(
    face_dm,
    corr_rho,
    corr_rhou,
    corr_rhov,
    corr_rhow,
    corr_rhoE,
    @Const(delta_p),
    @Const(theta),
    @Const(face_u_tilde),
    @Const(face_v_tilde),
    @Const(face_w_tilde),
    @Const(face_H_tilde),
    @Const(face_dm_star),
    @Const(c_star),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_wn),
    @Const(face_pressure_coupling),
    wall_bc::AbstractWallBC,
    dt::Float64,
)
    f = Int32(@index(Global))
    @inbounds begin
        o = face_owner[f]
        nb = face_neighbor[f]
        tag = face_tag[f]
        area = face_area[f]
        nx = face_nx[f]
        ny = face_ny[f]
        nz = face_nz[f]
        wn = face_wn[f]
        th = theta[f]

        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nb > Int32(0)
            if o == nb
                face_dm[f] = 0.0
                corr_rho[f] = 0.0
                corr_rhou[f] = 0.0
                corr_rhov[f] = 0.0
                corr_rhow[f] = 0.0
                corr_rhoE[f] = 0.0
            else
                dp_o = delta_p[o]
                dp_nb = delta_p[nb]
                dm = th * (face_dm_star[f] - face_pressure_coupling[f] * (dp_nb - dp_o))
                tdp = th * 0.5 * (dp_o + dp_nb)
                face_dm[f] = dm
                corr_rho[f] = dm * area
                corr_rhou[f] = (face_u_tilde[f] * dm + tdp * nx) * area
                corr_rhov[f] = (face_v_tilde[f] * dm + tdp * ny) * area
                corr_rhow[f] = (face_w_tilde[f] * dm + tdp * nz) * area
                corr_rhoE[f] = (face_H_tilde[f] * dm + tdp * wn) * area
            end
        elseif tag == FACE_OPEN || (tag == FACE_SOLID_WALL && is_characteristic_wall(wall_bc))
            dp_o = delta_p[o]
            cf = max(c_star[o], 1.0e-15)
            dm = th * (face_dm_star[f] + dp_o / cf)
            tdp = th * dp_o
            face_dm[f] = dm
            corr_rho[f] = dm * area
            corr_rhou[f] = (face_u_tilde[f] * dm + tdp * nx) * area
            corr_rhov[f] = (face_v_tilde[f] * dm + tdp * ny) * area
            corr_rhow[f] = (face_w_tilde[f] * dm + tdp * nz) * area
            corr_rhoE[f] = (face_H_tilde[f] * dm + tdp * wn) * area
        else
            tdp = th * delta_p[o]
            face_dm[f] = 0.0
            corr_rho[f] = 0.0
            corr_rhou[f] = (tdp * nx) * area
            corr_rhov[f] = (tdp * ny) * area
            corr_rhow[f] = (tdp * nz) * area
            corr_rhoE[f] = (tdp * wn) * area
        end
    end
end

@kernel function apply_imex_stage_b_update_kernel!(
    rho_next,
    rhou_next,
    rhov_next,
    rhow_next,
    rhoE_next,
    @Const(rho_star),
    @Const(rhou_star),
    @Const(rhov_star),
    @Const(rhow_star),
    @Const(rhoE_star),
    @Const(vol_end),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(corr_rho),
    @Const(corr_rhou),
    @Const(corr_rhov),
    @Const(corr_rhow),
    @Const(corr_rhoE),
    dt::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        cr = 0.0
        cu = 0.0
        cv = 0.0
        cw = 0.0
        ce = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            sgn = Float64(cell_face_sign[idx])
            cr += sgn * corr_rho[f]
            cu += sgn * corr_rhou[f]
            cv += sgn * corr_rhov[f]
            cw += sgn * corr_rhow[f]
            ce += sgn * corr_rhoE[f]
        end
        dt_inv_v = dt / vol_end[c]
        rho_next[c] = rho_star[c] - dt_inv_v * cr
        rhou_next[c] = rhou_star[c] - dt_inv_v * cu
        rhov_next[c] = rhov_star[c] - dt_inv_v * cv
        rhow_next[c] = rhow_star[c] - dt_inv_v * cw
        rhoE_next[c] = rhoE_star[c] - dt_inv_v * ce
    end
end

@kernel function assemble_imex_picard_rhs_kernel!(
    rhs_total,
    @Const(b_lin),
    @Const(delta_p),
    @Const(u_star),
    @Const(v_star),
    @Const(w_star),
    @Const(rho_m),
    @Const(rhou_m),
    @Const(rhov_m),
    @Const(rhow_m),
    @Const(vol_end),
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
    @Const(face_wn),
    @Const(theta),
    @Const(face_u_tilde),
    @Const(face_v_tilde),
    @Const(face_w_tilde),
    @Const(face_dm),
    dt::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        uc = u_star[c]
        vc = v_star[c]
        wc = w_star[c]
        inv_dt = 1.0 / dt

        r_nl = 0.0
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            o = face_owner[f]
            nb = face_neighbor[f]
            if tag == FACE_PERIODIC && o == nb
                continue
            end
            sgn = Float64(cell_face_sign[idx])
            area = face_area[f]
            th = theta[f]
            dm_out = sgn * face_dm[f]

            if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nb > Int32(0)
                du = face_u_tilde[f] - uc
                dv = face_v_tilde[f] - vc
                dw = face_w_tilde[f] - wc
                r_nl -= (0.5 * inv_dt) * (du * du + dv * dv + dw * dw) * dm_out * area
                dp_f = 0.5 * (delta_p[o] + delta_p[nb])
            else
                dp_f = delta_p[o]
            end

            rel_wn = sgn * (face_wn[f] - (uc * face_nx[f] + vc * face_ny[f] + wc * face_nz[f]))
            r_nl -= inv_dt * th * dp_f * rel_wn * area
        end

        rm = max(rho_m[c], 1.0e-30)
        inv_rm = 1.0 / rm
        du_m = rhou_m[c] * inv_rm - uc
        dv_m = rhov_m[c] * inv_rm - vc
        dw_m = rhow_m[c] * inv_rm - wc
        r_nl -= 0.5 * (vol_end[c] * inv_dt * inv_dt) * rm * (du_m * du_m + dv_m * dv_m + dw_m * dw_m)

        rhs_total[c] = b_lin[c] + r_nl
    end
end

@kernel function average_stage_pressure_kernel!(p_ref, @Const(p0), @Const(p1))
    c = Int32(@index(Global))
    @inbounds p_ref[c] = 0.5 * (p0[c] + p1[c])
end

@kernel function imex_reduce_face_stats_kernel!(
    red_out,
    @Const(theta),
    @Const(face_active_mask),
    @Const(psi_shock),
    @Const(face_cfl_a),
    n_faces::Int32,
    n_groups::Int32,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    s_mth = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_mcfl = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_sth = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_sact = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_mpsi = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)

    l_mth = 0.0
    l_mcfl = 0.0
    l_sth = 0.0
    l_sact = 0.0
    l_mpsi = 0.0
    stride = n_groups * Int32(PCG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(PCG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n_faces
        th = theta[idx]
        cf = face_cfl_a[idx]
        ps = psi_shock[idx]
        l_mth = max(l_mth, th)
        l_mcfl = max(l_mcfl, cf)
        l_sth += th
        l_sact += Float64(face_active_mask[idx])
        l_mpsi = max(l_mpsi, ps)
        idx += stride
    end

    @inbounds begin
        s_mth[tid] = l_mth
        s_mcfl[tid] = l_mcfl
        s_sth[tid] = l_sth
        s_sact[tid] = l_sact
        s_mpsi[tid] = l_mpsi
    end
    @synchronize()

    off = Int32(PCG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s_mth[tid] = max(s_mth[tid], s_mth[tid + off])
                s_mcfl[tid] = max(s_mcfl[tid], s_mcfl[tid + off])
                s_sth[tid] += s_sth[tid + off]
                s_sact[tid] += s_sact[tid + off]
                s_mpsi[tid] = max(s_mpsi[tid], s_mpsi[tid + off])
            end
        end
        @synchronize()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(5)
        @inbounds begin
            red_out[base + Int32(1)] = s_mth[1]
            red_out[base + Int32(2)] = s_mcfl[1]
            red_out[base + Int32(3)] = s_sth[1]
            red_out[base + Int32(4)] = s_sact[1]
            red_out[base + Int32(5)] = s_mpsi[1]
        end
    end
end

function reduce_imex_face_stats(backend, ws::IMEXWorkspace, n_faces::Int)
    if n_faces <= 0
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    end
    if backend isa CPU
        mth = 0.0; mcfl = 0.0; sth = 0.0; sact = 0.0; mpsi = 0.0
        th_arr = ws.theta
        cf_arr = ws.face_cfl_a
        ma_arr = ws.face_active_mask
        ps_arr = ws.psi_shock
        @inbounds for i in 1:n_faces
            th = th_arr[i]
            cf = cf_arr[i]
            ps = ps_arr[i]
            th > mth && (mth = th)
            cf > mcfl && (mcfl = cf)
            ps > mpsi && (mpsi = ps)
            sth += th
            sact += Float64(ma_arr[i])
        end
        return (mth, mcfl, sth, sact, mpsi)
    end
    n_groups = min(cld(n_faces, PCG_REDUCE_BLOCK_SIZE), PCG_REDUCE_MAX_BLOCKS)
    imex_reduce_face_stats_kernel!(backend, PCG_REDUCE_BLOCK_SIZE)(
        ws.pcg_ws.red_dev,
        ws.theta,
        ws.face_active_mask,
        ws.psi_shock,
        ws.face_cfl_a,
        Int32(n_faces),
        Int32(n_groups);
        ndrange = n_groups * PCG_REDUCE_BLOCK_SIZE,
    )
    copyto!(ws.pcg_ws.red_host, 1, ws.pcg_ws.red_dev, 1, 5 * n_groups)
    mth = 0.0; mcfl = 0.0; sth = 0.0; sact = 0.0; mpsi = 0.0
    @inbounds for g in 0:(n_groups - 1)
        base = 5 * g
        v1 = ws.pcg_ws.red_host[base + 1]
        v2 = ws.pcg_ws.red_host[base + 2]
        v5 = ws.pcg_ws.red_host[base + 5]
        v1 > mth && (mth = v1)
        v2 > mcfl && (mcfl = v2)
        sth += ws.pcg_ws.red_host[base + 3]
        sact += ws.pcg_ws.red_host[base + 4]
        v5 > mpsi && (mpsi = v5)
    end
    return (mth, mcfl, sth, sact, mpsi)
end

function solve_imex_stage_b!(
    state_next::EulerState,
    ws::IMEXWorkspace,
    step::MovingVoronoiStep,
    config::IMEXConfig,
    p_ref_vec::AbstractVector{Float64},
    dt_stage::Float64,
    t_stage::Float64;
    amg_prec_reuse = nothing,
    keep_amg::Bool = false,
)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_faces = Int(graph.n_faces)
    backend = KernelAbstractions.get_backend(state_next.rho)

    conserved_to_primitive!(ws.prim_star, ws.state_star, config.fv.eos)

    if n_faces > 0
        assemble_imex_face_terms_kernel!(backend)(
            ws.face_h_tilde,
            ws.face_u_tilde,
            ws.face_v_tilde,
            ws.face_w_tilde,
            ws.face_H_tilde,
            ws.face_dm_star,
            ws.face_weight,
            ws.theta,
            ws.fv_ws.prim.rho,
            p_ref_vec,
            ws.prim_star.rho,
            ws.state_star.rhou,
            ws.state_star.rhov,
            ws.state_star.rhow,
            ws.prim_star.u,
            ws.prim_star.v,
            ws.prim_star.w,
            ws.prim_star.p,
            ws.prim_star.c,
            ws.fv_ws.flux_rho,
            ws.fv_ws.face_p_fast,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            graph.face_area,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            graph.face_cx,
            graph.face_cy,
            graph.face_cz,
            step.face_wn,
            step.face_dist,
            config.fv.eos,
            config.fv.open_bc,
            config.fv.wall_bc,
            dt_stage,
            t_stage;
            ndrange = n_faces,
        )
        apply_implicit_rhie_chow_coupling_kernel!(backend)(
            ws.face_dm_star,
            ws.face_weight,
            ws.face_pressure_coupling,
            ws.theta,
            ws.face_h_tilde,
            ws.face_u_tilde,
            ws.face_v_tilde,
            ws.face_w_tilde,
            ws.prim_star.rho,
            ws.prim_star.c,
            ws.fv_ws.prim.p,
            ws.fv_ws.grads.dp_dx,
            ws.fv_ws.grads.dp_dy,
            ws.fv_ws.grads.dp_dz,
            step.gen_x_mid,
            step.gen_y_mid,
            step.gen_z_mid,
            step.centroid_x_mid,
            step.centroid_y_mid,
            step.centroid_z_mid,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            graph.face_area,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            step.face_wn,
            step.face_dist,
            config.fv.eos.mu,
            config.fv.ma_limit,
            config.rhie_chow_coeff,
            config.rhie_chow_mach_floor,
            dt_stage,
            config.rhie_chow_time_scale == :acoustic;
            ndrange = n_faces,
        )
    end

    assemble_helmholtz_cell_system_kernel!(backend)(
        ws.helmholtz_diag,
        ws.b_lin,
        p_ref_vec,
        ws.prim_star.p,
        step.vol_end,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.cell_face_sign,
        graph.face_owner,
        graph.face_neighbor,
        graph.face_tag,
        graph.face_area,
        ws.theta,
        ws.face_h_tilde,
        ws.face_dm_star,
        ws.face_weight,
        config.fv.wall_bc,
        config.fv.eos.gamma,
        dt_stage;
        ndrange = n_cells,
    )

    apply_A! = (y, v) -> apply_helmholtz_operator!(y, v, ws, graph)
    max_theta, max_cfl_a, sum_theta, n_active, max_psi = reduce_imex_face_stats(backend, ws, n_faces)
    rr_b, _ = pcg_local_reduce_rr_sumr(backend, ws.pcg_ws, ws.b_lin, ws.helmholtz_diag, n_cells, false)
    b_lin_norm = sqrt(max(0.0, rr_b))

    prec_choice = resolve_preconditioner_choice(
        config.preconditioner,
        n_cells;
        is_imex = true,
        max_theta = max_theta,
        max_cfl_a = max_cfl_a,
    )
    reused_amg = false
    amg_prec = if prec_choice == :amg && b_lin_norm > config.pcg_atol
        if amg_prec_reuse !== nothing
            reused_amg = true
            amg_prec_reuse
        else
            cand = build_amg_hierarchy(
                graph,
                ws.face_weight,
                ws.helmholtz_diag;
                n_owned = n_cells,
                n_total = n_cells,
                config = config.amg_config,
                zero_mean = false,
            )
            if amg_is_degenerate_single_level(cand)
                free_amg_hierarchy!(cand)
                nothing
            else
                cand
            end
        end
    else
        nothing
    end
    use_flex = (amg_prec !== nothing) && (config.amg_config.cycle == :kcycle)
    apply_A_eff! = (amg_prec !== nothing && !reused_amg) ? ((y, v) -> apply_amg_matrix!(y, v, amg_prec.levels[1].mat)) : apply_A!

    copyto!(ws.rhs_total, ws.b_lin)
    pcg_res = solve_pcg!(
        ws.delta_p,
        apply_A_eff!,
        ws.rhs_total,
        ws.helmholtz_diag,
        ws.pcg_ws;
        rtol = config.pcg_rtol,
        atol = config.pcg_atol,
        max_iters = config.pcg_max_iters,
        zero_mean = false,
        warm_start = false,
        preconditioner = amg_prec,
        flexible = use_flex,
    )
    total_iters = pcg_res.iterations

    apply_stage_b! = () -> begin
        if n_faces > 0
            compute_imex_stage_b_fluxes_kernel!(backend)(
                ws.face_dm,
                ws.corr_rho,
                ws.corr_rhou,
                ws.corr_rhov,
                ws.corr_rhow,
                ws.corr_rhoE,
                ws.delta_p,
                ws.theta,
                ws.face_u_tilde,
                ws.face_v_tilde,
                ws.face_w_tilde,
                ws.face_H_tilde,
                ws.face_dm_star,
                ws.prim_star.c,
                graph.face_owner,
                graph.face_neighbor,
                graph.face_tag,
                graph.face_area,
                graph.face_nx,
                graph.face_ny,
                graph.face_nz,
                step.face_wn,
                ws.face_pressure_coupling,
                config.fv.wall_bc,
                dt_stage;
                ndrange = n_faces,
            )
        end
        apply_imex_stage_b_update_kernel!(backend)(
            state_next.rho,
            state_next.rhou,
            state_next.rhov,
            state_next.rhow,
            state_next.rhoE,
            ws.state_star.rho,
            ws.state_star.rhou,
            ws.state_star.rhov,
            ws.state_star.rhow,
            ws.state_star.rhoE,
            step.vol_end,
            graph.cell_face_offsets,
            graph.cell_face_ids,
            graph.cell_face_sign,
            ws.corr_rho,
            ws.corr_rhou,
            ws.corr_rhov,
            ws.corr_rhow,
            ws.corr_rhoE,
            dt_stage;
            ndrange = n_cells,
        )
    end

    apply_stage_b!()

    picard_done = Int32(0)
    for _ in Int32(1):config.picard_iters
        picard_done += Int32(1)
        assemble_imex_picard_rhs_kernel!(backend)(
            ws.rhs_total,
            ws.b_lin,
            ws.delta_p,
            ws.prim_star.u,
            ws.prim_star.v,
            ws.prim_star.w,
            state_next.rho,
            state_next.rhou,
            state_next.rhov,
            state_next.rhow,
            step.vol_end,
            graph.cell_face_offsets,
            graph.cell_face_ids,
            graph.cell_face_sign,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            graph.face_area,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            step.face_wn,
            ws.theta,
            ws.face_u_tilde,
            ws.face_v_tilde,
            ws.face_w_tilde,
            ws.face_dm,
            dt_stage;
            ndrange = n_cells,
        )
        pcg_res = solve_pcg!(
            ws.delta_p,
            apply_A_eff!,
            ws.rhs_total,
            ws.helmholtz_diag,
            ws.pcg_ws;
            rtol = config.pcg_rtol,
            atol = config.pcg_atol,
            max_iters = config.pcg_max_iters,
            zero_mean = false,
            warm_start = true,
            preconditioner = amg_prec,
            flexible = use_flex,
        )
        total_iters += pcg_res.iterations
        apply_stage_b!()
    end

    if amg_prec !== nothing && !reused_amg && !keep_amg
        free_amg_hierarchy!(amg_prec)
        amg_prec = nothing
    end

    mean_theta = n_active > 0.0 ? (sum_theta / n_active) : 0.0
    dp_max = n_cells > 0 ? Float64(maximum(abs, ws.delta_p)) : 0.0

    res = IMEXStepResult(
        pcg_res,
        total_iters,
        picard_done,
        max_theta,
        mean_theta,
        max_psi,
        max_cfl_a,
        b_lin_norm,
        dp_max,
    )
    return keep_amg ? (res, amg_prec) : res
end

@inline function blended_low_mach_weight(ma_loc::Float64, theta::Float64, ma_limit::Float64, ma_limit_implicit::Float64)
    return (1.0 - theta) * hllc_lm_low_mach_weight(ma_loc, ma_limit) + theta * hllc_lm_low_mach_weight(ma_loc, ma_limit_implicit)
end

@kernel function compute_pressure_dissipation_inv_dt_kernel!(
    face_pdiss_inv_dt,
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(c_sound),
    @Const(theta),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_wn),
    @Const(face_dist),
    ma_limit::Float64,
    ma_limit_implicit::Float64,
)
    f = Int32(@index(Global))
    @inbounds begin
        o = face_owner[f]
        nb = face_neighbor[f]
        tag = face_tag[f]
        face_pdiss_inv_dt[f] = 0.0
        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nb > Int32(0) && o != nb
            nx = face_nx[f]
            ny = face_ny[f]
            nz = face_nz[f]
            wn = face_wn[f]
            un_o = u[o] * nx + v[o] * ny + w[o] * nz
            un_nb = u[nb] * nx + v[nb] * ny + w[nb] * nz
            q_o = un_o - wn
            q_nb = un_nb - wn
            ut_sq_o = max(u[o] * u[o] + v[o] * v[o] + w[o] * w[o] - un_o * un_o, 0.0)
            ut_sq_nb = max(u[nb] * u[nb] + v[nb] * v[nb] + w[nb] * w[nb] - un_nb * un_nb, 0.0)
            c_min = max(min(c_sound[o], c_sound[nb]), 1.0e-30)
            ma_loc = max(sqrt(q_o * q_o + ut_sq_o), sqrt(q_nb * q_nb + ut_sq_nb)) / c_min
            phi_eff = blended_low_mach_weight(ma_loc, theta[f], ma_limit, ma_limit_implicit)
            c_max = max(c_sound[o], c_sound[nb])
            face_pdiss_inv_dt[f] = phi_eff * c_max / max(face_dist[f], 1.0e-15)
        end
    end
end

@kernel function blend_implicit_low_mach_dissipation_kernel!(
    flux_rhou,
    flux_rhov,
    flux_rhow,
    flux_rhoE,
    face_p_fast,
    @Const(face_pstar_dissipation),
    @Const(face_ma_loc),
    @Const(face_energy_pstar_factor),
    @Const(theta),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    ma_limit::Float64,
    ma_limit_implicit::Float64,
)
    f = Int32(@index(Global))
    @inbounds begin
        o = face_owner[f]
        nb = face_neighbor[f]
        tag = face_tag[f]
        th = theta[f]
        dissipation = face_pstar_dissipation[f]
        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nb > Int32(0) && o != nb && th > 0.0 && dissipation != 0.0
            ma_loc = face_ma_loc[f]
            phi_used = hllc_lm_low_mach_weight(ma_loc, ma_limit)
            if phi_used > 1.0e-12
                phi_eff = blended_low_mach_weight(ma_loc, th, ma_limit, ma_limit_implicit)
                delta_dissipation = (phi_eff / phi_used - 1.0) * dissipation
                a = face_area[f]
                flux_rhou[f] += delta_dissipation * face_nx[f] * a
                flux_rhov[f] += delta_dissipation * face_ny[f] * a
                flux_rhow[f] += delta_dissipation * face_nz[f] * a
                flux_rhoE[f] += delta_dissipation * face_energy_pstar_factor[f] * a
                face_p_fast[f] += delta_dissipation
            end
        end
    end
end

"""
    blend_implicit_low_mach_dissipation!(ws, graph, config)

Re-weight the explicit HLLC-LM star-pressure dissipation of each interior face from
`phi(Ma / fv.ma_limit)` to `phi_eff = (1 - theta_f) phi(Ma / fv.ma_limit) + theta_f phi(Ma / ma_limit_implicit)`.

The star-pressure dissipation `D_f = p*_LM - (p_L + p_R)/2` stays explicit in Stage A at any
`theta_f`; with the standard cutoff its low-Mach velocity scale `phi c ~ (pi/2)|u|/ma_limit`
exceeds the advective speed several times and limits the explicit step to
`phi c dt / d <~ 0.85`. Implicit faces instead carry it at the advective speed. The update is
algebraically identical to evaluating HLLC-LM with `phi_eff`: only the momentum flux
`D_f n` and the energy flux `D_f dF_rhoE/dp*` change. Must run after `compute_imex_sensors!`.
"""
function blend_implicit_low_mach_dissipation!(ws::IMEXWorkspace, graph, config::IMEXConfig)
    n_faces = Int(graph.n_faces)
    n_faces == 0 && return ws
    config.ma_limit_implicit == config.fv.ma_limit && return ws
    backend = KernelAbstractions.get_backend(ws.theta)
    blend_implicit_low_mach_dissipation_kernel!(backend)(
        ws.fv_ws.flux_rhou,
        ws.fv_ws.flux_rhov,
        ws.fv_ws.flux_rhow,
        ws.fv_ws.flux_rhoE,
        ws.fv_ws.face_p_fast,
        ws.fv_ws.face_pstar_dissipation,
        ws.fv_ws.face_ma_loc,
        ws.fv_ws.face_energy_pstar_factor,
        ws.theta,
        graph.face_owner,
        graph.face_neighbor,
        graph.face_tag,
        graph.face_area,
        graph.face_nx,
        graph.face_ny,
        graph.face_nz,
        config.fv.ma_limit,
        config.ma_limit_implicit;
        ndrange = n_faces,
    )
    return ws
end

@kernel function damp_implicit_wall_acoustic_flux_kernel!(
    flux_rhou,
    flux_rhov,
    flux_rhow,
    flux_rhoE,
    face_p_fast,
    @Const(p_owner),
    @Const(theta),
    @Const(face_owner),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_wn),
    wall_bc::AbstractWallBC,
)
    f = Int32(@index(Global))
    @inbounds begin
        if face_tag[f] == FACE_SOLID_WALL && !is_characteristic_wall(wall_bc)
            th = theta[f]
            if th > 0.0
                o = face_owner[f]
                dp_imp = th * (face_p_fast[f] - p_owner[o])
                if dp_imp != 0.0
                    a = face_area[f]
                    flux_rhou[f] -= dp_imp * face_nx[f] * a
                    flux_rhov[f] -= dp_imp * face_ny[f] * a
                    flux_rhow[f] -= dp_imp * face_nz[f] * a
                    flux_rhoE[f] -= dp_imp * face_wn[f] * a
                    face_p_fast[f] -= dp_imp
                end
            end
        end
    end
end

"""
    advance_imex_step!(state_next, state, step, config; workspace=nothing, t=0.0) -> IMEXStepResult

Advance conserved Euler variables across `step` using the unified face-blended
IMEX Helmholtz solver:
1. **Stage A** moving-frame explicit HLLC-LM predictor (`advance_explicit_fv_step!`),
2. Galilean-invariant, contact-safe face sensor `theta_f = theta_stiff * (1 - psi_shock)`
   with optional 1-ring shock-foot dilation,
3. **Stage B** enthalpy-weighted strictly SPD Helmholtz solve on-device via
   Jacobi-PCG (`solve_pcg!`) with Robin non-reflecting open BCs and optional
   Picard nonlinear residual sub-iterations `R_NL`,
4. Strictly telescoping conservative Stage B corrector updates guaranteeing
   machine-precision global conservation even at finite PCG tolerances.
"""
function advance_imex_step!(
    state_next::EulerState,
    state::EulerState,
    step::MovingVoronoiStep,
    config::IMEXConfig;
    workspace::Union{Nothing, IMEXWorkspace} = nothing,
    t::Float64 = 0.0,
    wmles_filter::Union{Nothing, WMLESFilterState} = nothing,
    keep_amg::Bool = false,
)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_faces = Int(graph.n_faces)
    backend = KernelAbstractions.get_backend(state.rho)
    ws = workspace === nothing ? IMEXWorkspace(backend, n_cells, n_faces) : workspace
    ensure_imex_workspace!(ws, n_cells, n_faces)

    if n_cells == 0
        empty_res = IMEXStepResult(
            PCGResult(true, Int32(0), 0.0, 0.0, 0.0),
            Int32(0),
            Int32(0),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        return keep_amg ? (empty_res, nothing) : empty_res
    end

    compute_explicit_face_fluxes!(ws.fv_ws, state, step, config.fv; t = t, wmles_filter = wmles_filter)

    if (config.fv.limiter isa FirstOrderLimiter) && (config.fv.eos.mu <= 0.0) && !is_turbulence_active(config.fv.turbulence)
        compute_wlsq_gradients!(
            ws.fv_ws.grads,
            ws.fv_ws.prim,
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

    compute_imex_sensors!(ws, ws.fv_ws.prim, ws.fv_ws.grads, step, config; dt = step.dt, t = t)
    blend_implicit_low_mach_dissipation!(ws, graph, config)

    if n_faces > 0
        damp_implicit_wall_acoustic_flux_kernel!(backend)(
            ws.fv_ws.flux_rhou,
            ws.fv_ws.flux_rhov,
            ws.fv_ws.flux_rhow,
            ws.fv_ws.flux_rhoE,
            ws.fv_ws.face_p_fast,
            ws.fv_ws.prim.p,
            ws.theta,
            graph.face_owner,
            graph.face_tag,
            graph.face_area,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            step.face_wn,
            config.fv.wall_bc;
            ndrange = n_faces,
        )
    end

    apply_fv_update_kernel!(backend)(
        ws.state_star.rho,
        ws.state_star.rhou,
        ws.state_star.rhov,
        ws.state_star.rhow,
        ws.state_star.rhoE,
        state.rho,
        state.rhou,
        state.rhov,
        state.rhow,
        state.rhoE,
        step.vol_start,
        step.vol_end,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.cell_face_sign,
        ws.fv_ws.flux_rho,
        ws.fv_ws.flux_rhou,
        ws.fv_ws.flux_rhov,
        ws.fv_ws.flux_rhow,
        ws.fv_ws.flux_rhoE,
        step.dt;
        ndrange = n_cells,
    )

    return solve_imex_stage_b!(state_next, ws, step, config, ws.fv_ws.prim.p, step.dt, t; keep_amg = keep_amg)
end

"""
    advance_imex_rk2!(state_next, state, step, config; workspace=nothing, t=0.0) -> IMEXStepResult

Advance conserved Euler variables across `step` using a two-stage, unconditionally
acoustically stable, strictly conservative 2nd-order IMEX-SSP2(Heun) integrator:
- Stage 1: full-step `advance_imex_step!` producing `U^{(1)}`.
- Stage 2: SSP-RK2 convective/viscous predictor `V^{n+1} U^{**} = 0.5(V^n U^n + V^{n+1} U^{(1)}) - 0.5 dt R_A(U^{(1)})`
  followed by a half-step (`0.5 * dt`) enthalpy-weighted SPD Helmholtz Stage B correction.

Reduces identically to `advance_explicit_fv_ssprk2!` when `theta_f == 0`, preserves
exact moving-mesh free-stream and machine-precision global conservation.
"""
function advance_imex_rk2!(
    state_next::EulerState,
    state::EulerState,
    step::MovingVoronoiStep,
    config::IMEXConfig;
    workspace::Union{Nothing, IMEXWorkspace} = nothing,
    t::Float64 = 0.0,
    wmles_filter::Union{Nothing, WMLESFilterState} = nothing,
)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_faces = Int(graph.n_faces)
    backend = KernelAbstractions.get_backend(state.rho)
    ws = workspace === nothing ? IMEXWorkspace(backend, n_cells, n_faces) : workspace
    ensure_imex_workspace!(ws, n_cells, n_faces)

    if n_cells == 0
        empty_res = IMEXStepResult(
            PCGResult(true, Int32(0), 0.0, 0.0, 0.0),
            Int32(0),
            Int32(0),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        return keep_amg ? (empty_res, nothing) : empty_res
    end

    res1, amg_stage1 = advance_imex_step!(ws.rk_stage1, state, step, config; workspace = ws, t = t, wmles_filter = wmles_filter, keep_amg = true)
    copyto!(ws.p_ref, ws.fv_ws.prim.p)

    t_s2 = t + step.dt
    compute_explicit_face_fluxes!(ws.fv_ws, ws.rk_stage1, step, config.fv; t = t_s2, wmles_filter = wmles_filter)

    if (config.fv.limiter isa FirstOrderLimiter) && (config.fv.eos.mu <= 0.0) && !is_turbulence_active(config.fv.turbulence)
        compute_wlsq_gradients!(
            ws.fv_ws.grads,
            ws.fv_ws.prim,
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

    average_stage_pressure_kernel!(backend)(ws.p_ref, ws.p_ref, ws.fv_ws.prim.p; ndrange = n_cells)
    compute_imex_sensors!(ws, ws.fv_ws.prim, ws.fv_ws.grads, step, config; dt = step.dt, t = t_s2)
    blend_implicit_low_mach_dissipation!(ws, graph, config)

    if n_faces > 0
        damp_implicit_wall_acoustic_flux_kernel!(backend)(
            ws.fv_ws.flux_rhou,
            ws.fv_ws.flux_rhov,
            ws.fv_ws.flux_rhow,
            ws.fv_ws.flux_rhoE,
            ws.fv_ws.face_p_fast,
            ws.fv_ws.prim.p,
            ws.theta,
            graph.face_owner,
            graph.face_tag,
            graph.face_area,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            step.face_wn,
            config.fv.wall_bc;
            ndrange = n_faces,
        )
    end

    apply_ssprk2_stage2_kernel!(backend)(
        ws.state_star.rho,
        ws.state_star.rhou,
        ws.state_star.rhov,
        ws.state_star.rhow,
        ws.state_star.rhoE,
        state.rho,
        state.rhou,
        state.rhov,
        state.rhow,
        state.rhoE,
        ws.rk_stage1.rho,
        ws.rk_stage1.rhou,
        ws.rk_stage1.rhov,
        ws.rk_stage1.rhow,
        ws.rk_stage1.rhoE,
        step.vol_start,
        step.vol_end,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.cell_face_sign,
        ws.fv_ws.flux_rho,
        ws.fv_ws.flux_rhou,
        ws.fv_ws.flux_rhov,
        ws.fv_ws.flux_rhow,
        ws.fv_ws.flux_rhoE,
        step.dt;
        ndrange = n_cells,
    )

    res2 = try
        solve_imex_stage_b!(state_next, ws, step, config, ws.p_ref, 0.5 * step.dt, t_s2; amg_prec_reuse = amg_stage1)
    finally
        if amg_stage1 !== nothing
            free_amg_hierarchy!(amg_stage1)
        end
    end

    return IMEXStepResult(
        res2.pcg_result,
        res1.total_pcg_iters + res2.total_pcg_iters,
        res1.picard_iters + res2.picard_iters,
        max(res1.max_theta, res2.max_theta),
        0.5 * (res1.mean_theta + res2.mean_theta),
        max(res1.max_psi_shock, res2.max_psi_shock),
        max(res1.max_cfl_a, res2.max_cfl_a),
        max(res1.b_lin_norm, res2.b_lin_norm),
        max(res1.delta_p_max, res2.delta_p_max),
    )
end
