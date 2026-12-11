"""
    hllc_lm_low_mach_weight(ma_loc, ma_limit)

HLLC-LM low-Mach pressure-dissipation weight `phi = sin(min(1, ma_loc / ma_limit) * pi / 2)`;
`ma_limit = 0` returns `1` (unmodified HLLC).
"""
@inline hllc_lm_low_mach_weight(ma_loc::Float64, ma_limit::Float64) =
    ma_limit > 0.0 ? sin(min(1.0, ma_loc / ma_limit) * (0.5 * pi)) : 1.0

"""
    hllc_lm_flux(rhoL, uL, vL, wL, pL, rhoR, uR, vR, wR, pR, nx, ny, nz, wn, gamma, ma_limit)

Evaluate the 3D moving-frame low-Mach-consistent HLLC-LM numerical flux
(Fleischmann et al. 2020) per unit area across a face with outward unit normal
`(nx, ny, nz)` and normal mesh velocity `wn = w_f . n_f`.

Returns the 6-tuple `(f_rho, f_rhou, f_rhov, f_rhow, f_rhoE, p_star_lm)`.

Properties:
- Exact moving-frame consistency: `U_L == U_R` yields the exact physical flux.
- Exact contact preservation and skew-symmetry under `(L <-> R, n -> -n, wn -> -wn)`.
- Low-Mach asymptotic pressure diffusion scales as `O(Ma * rho * c * du_n) = O(Ma^2 p_0)`
  when `ma_limit > 0`, while recovering full shock-capturing HLLC when the local
  relative or contact Mach number reaches `ma_limit`.
- Passing `ma_limit = 0.0` recovers unmodified moving-frame HLLC for diagnostics.
"""
@inline function hllc_lm_flux(
    rhoL::Float64,
    uL::Float64,
    vL::Float64,
    wL::Float64,
    pL::Float64,
    rhoR::Float64,
    uR::Float64,
    vR::Float64,
    wR::Float64,
    pR::Float64,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    wn::Float64,
    gamma::Float64,
    ma_limit::Float64,
)
    f_rho, f_rhou, f_rhov, f_rhow, f_rhoE, p_star_lm, _, _, _ = hllc_lm_flux_with_low_mach_data(
        rhoL, uL, vL, wL, pL,
        rhoR, uR, vR, wR, pR,
        nx, ny, nz, wn,
        gamma, ma_limit,
    )
    return (f_rho, f_rhou, f_rhov, f_rhow, f_rhoE, p_star_lm)
end

"""
    hllc_lm_flux_with_low_mach_data(rhoL, uL, vL, wL, pL, rhoR, uR, vR, wR, pR, nx, ny, nz, wn, gamma, ma_limit)

Same flux as `hllc_lm_flux`, additionally returning the data needed to re-weight the
low-Mach pressure dissipation after the fact as a 9-tuple
`(f_rho, f_rhou, f_rhov, f_rhow, f_rhoE, p_star_lm, pstar_dissipation, ma_loc, energy_pstar_factor)`:
- `pstar_dissipation = p*_LM - (p_L + p_R)/2 = phi * (p*_HLLC - p_avg)`, zero on supersonic faces,
- `ma_loc`, the local Mach number entering `phi = sin(min(1, ma_loc / ma_limit) * pi / 2)`,
- `energy_pstar_factor = dF_rhoE / dp*_LM = un_s * S_K / (S_K - S*)` for the upwind star side `K`.
Rescaling `phi -> phi'` changes the momentum flux by `(phi'/phi - 1) * pstar_dissipation * n` and the
energy flux by `(phi'/phi - 1) * pstar_dissipation * energy_pstar_factor`, and nothing else.
"""
@inline function hllc_lm_flux_with_low_mach_data(
    rhoL::Float64,
    uL::Float64,
    vL::Float64,
    wL::Float64,
    pL::Float64,
    rhoR::Float64,
    uR::Float64,
    vR::Float64,
    wR::Float64,
    pR::Float64,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    wn::Float64,
    gamma::Float64,
    ma_limit::Float64,
)
    unL = uL * nx + vL * ny + wL * nz
    unR = uR * nx + vR * ny + wR * nz
    qL = unL - wn
    qR = unR - wn

    inv_gm1 = 1.0 / (gamma - 1.0)
    keL = 0.5 * (uL * uL + vL * vL + wL * wL)
    keR = 0.5 * (uR * uR + vR * vR + wR * wR)
    EL = inv_gm1 * (pL / rhoL) + keL
    ER = inv_gm1 * (pR / rhoR) + keR
    HL = EL + pL / rhoL
    HR = ER + pR / rhoR

    cL = sqrt(max(gamma * pL / rhoL, 1.0e-30))
    cR = sqrt(max(gamma * pR / rhoR, 1.0e-30))

    srL = sqrt(max(rhoL, 1.0e-30))
    srR = sqrt(max(rhoR, 1.0e-30))
    inv_sr = 1.0 / (srL + srR)
    u_roe = (srL * uL + srR * uR) * inv_sr
    v_roe = (srL * vL + srR * vR) * inv_sr
    w_roe = (srL * wL + srR * wR) * inv_sr
    H_roe = (srL * HL + srR * HR) * inv_sr
    ke_roe = 0.5 * (u_roe * u_roe + v_roe * v_roe + w_roe * w_roe)
    c_roe = sqrt(max((gamma - 1.0) * (H_roe - ke_roe), 1.0e-30))
    q_roe = (u_roe * nx + v_roe * ny + w_roe * nz) - wn

    SL = min(qL - cL, q_roe - c_roe)
    SR = max(qR + cR, q_roe + c_roe)

    if SL >= 0.0
        f_rho = rhoL * qL
        return (
            f_rho,
            f_rho * uL + pL * nx,
            f_rho * vL + pL * ny,
            f_rho * wL + pL * nz,
            rhoL * EL * qL + pL * unL,
            pL,
            0.0,
            0.0,
            0.0,
        )
    end

    if SR <= 0.0
        f_rho = rhoR * qR
        return (
            f_rho,
            f_rho * uR + pR * nx,
            f_rho * vR + pR * ny,
            f_rho * wR + pR * nz,
            rhoR * ER * qR + pR * unR,
            pR,
            0.0,
            0.0,
            0.0,
        )
    end

    aL = rhoL * (SL - qL)
    aR = rhoR * (SR - qR)
    S_star = (pR - pL + aL * qL - aR * qR) / (aL - aR)

    p_star_hllc = 0.5 * ((pL + aL * (S_star - qL)) + (pR + aR * (S_star - qR)))

    utL_sq = max(2.0 * keL - unL * unL, 0.0)
    utR_sq = max(2.0 * keR - unR * unR, 0.0)
    maL = sqrt(qL * qL + utL_sq) / cL
    maR = sqrt(qR * qR + utR_sq) / cR
    ma_star = abs(S_star) / min(cL, cR)
    ma_loc = max(max(maL, maR), ma_star)

    phi = hllc_lm_low_mach_weight(ma_loc, ma_limit)
    p_avg = 0.5 * (pL + pR)
    p_star_lm = p_avg + phi * (p_star_hllc - p_avg)

    un_s = S_star + wn

    if S_star >= 0.0
        inv_dL = 1.0 / (SL - S_star)
        rho_s = aL * inv_dL
        du = S_star - qL
        u_s = uL + du * nx
        v_s = vL + du * ny
        w_s = wL + du * nz
        rhoE_s = rho_s * EL + (p_star_lm * un_s - pL * unL) * inv_dL
        f_rho = S_star * rho_s
        return (
            f_rho,
            f_rho * u_s + p_star_lm * nx,
            f_rho * v_s + p_star_lm * ny,
            f_rho * w_s + p_star_lm * nz,
            S_star * rhoE_s + p_star_lm * un_s,
            p_star_lm,
            p_star_lm - p_avg,
            ma_loc,
            un_s * SL * inv_dL,
        )
    else
        inv_dR = 1.0 / (SR - S_star)
        rho_s = aR * inv_dR
        du = S_star - qR
        u_s = uR + du * nx
        v_s = vR + du * ny
        w_s = wR + du * nz
        rhoE_s = rho_s * ER + (p_star_lm * un_s - pR * unR) * inv_dR
        f_rho = S_star * rho_s
        return (
            f_rho,
            f_rho * u_s + p_star_lm * nx,
            f_rho * v_s + p_star_lm * ny,
            f_rho * w_s + p_star_lm * nz,
            S_star * rhoE_s + p_star_lm * un_s,
            p_star_lm,
            p_star_lm - p_avg,
            ma_loc,
            un_s * SR * inv_dR,
        )
    end
end

"""
    moving_wall_hllc_lm_flux(rhoL, uL, vL, wL, pL, nx, ny, nz, wn, gamma, ma_limit)

Evaluate the exact impermeable moving-wall Riemann flux by reflecting the
relative normal velocity `(u_L - w_n n) . n` across the moving wall and passing
the symmetric mirror state through `hllc_lm_flux`.

Guarantees identically zero mass flux (`f_rho == 0`), exact shock reflection,
low-Mach pressure consistency, and exact wall work `f_rhoE == p_wall * wn`.
"""
@inline function moving_wall_hllc_lm_flux(
    rhoL::Float64,
    uL::Float64,
    vL::Float64,
    wL::Float64,
    pL::Float64,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    wn::Float64,
    gamma::Float64,
    ma_limit::Float64,
)
    unL = uL * nx + vL * ny + wL * nz
    dv = 2.0 * (wn - unL)
    uR = uL + dv * nx
    vR = vL + dv * ny
    wR = wL + dv * nz

    _, _, _, _, _, p_wall = hllc_lm_flux(
        rhoL,
        uL,
        vL,
        wL,
        pL,
        rhoL,
        uR,
        vR,
        wR,
        pL,
        nx,
        ny,
        nz,
        wn,
        gamma,
        ma_limit,
    )

    return (
        0.0,
        p_wall * nx,
        p_wall * ny,
        p_wall * nz,
        p_wall * wn,
        p_wall,
    )
end
