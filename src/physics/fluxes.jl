@inline function newtonian_viscous_flux(
    dux::Float64, duy::Float64, duz::Float64,
    dvx::Float64, dvy::Float64, dvz::Float64,
    dwx::Float64, dwy::Float64, dwz::Float64,
    dTx::Float64, dTy::Float64, dTz::Float64,
    uf::Float64, vf::Float64, wf::Float64,
    nx::Float64, ny::Float64, nz::Float64,
    mu::Float64,
    kappa::Float64,
)
    div_u = dux + dvy + dwz
    two_thirds_div = (2.0 / 3.0) * div_u

    txx = mu * (2.0 * dux - two_thirds_div)
    tyy = mu * (2.0 * dvy - two_thirds_div)
    tzz = mu * (2.0 * dwz - two_thirds_div)
    txy = mu * (duy + dvx)
    txz = mu * (duz + dwx)
    tyz = mu * (dvz + dwy)

    tnx = txx * nx + txy * ny + txz * nz
    tny = txy * nx + tyy * ny + tyz * nz
    tnz = txz * nx + tyz * ny + tzz * nz

    q_dot_n = -kappa * (dTx * nx + dTy * ny + dTz * nz)
    tau_u_dot_n = tnx * uf + tny * vf + tnz * wf

    return (-tnx, -tny, -tnz, -(tau_u_dot_n - q_dot_n))
end

@kernel function compute_explicit_face_fluxes_kernel!(
    flux_rho,
    flux_rhou,
    flux_rhov,
    flux_rhow,
    flux_rhoE,
    face_p_fast,
    face_pstar_dissipation,
    face_ma_loc,
    face_energy_pstar_factor,
    @Const(rho),
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(p),
    @Const(T),
    @Const(drho_dx), @Const(drho_dy), @Const(drho_dz),
    @Const(du_dx), @Const(du_dy), @Const(du_dz),
    @Const(dv_dx), @Const(dv_dy), @Const(dv_dz),
    @Const(dw_dx), @Const(dw_dy), @Const(dw_dz),
    @Const(dp_dx), @Const(dp_dy), @Const(dp_dz),
    @Const(dT_dx), @Const(dT_dy), @Const(dT_dz),
    @Const(lim_rho),
    @Const(lim_u),
    @Const(lim_v),
    @Const(lim_w),
    @Const(lim_p),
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
    @Const(face_cx),
    @Const(face_cy),
    @Const(face_cz),
    @Const(face_wn),
    @Const(face_dist),
    @Const(mu_t),
    @Const(filt_rho),
    @Const(filt_u),
    @Const(filt_v),
    @Const(filt_w),
    @Const(filt_T),
    eos::IdealGasEOS,
    ma_limit::Float64,
    open_bc::AbstractOpenBC,
    wall_bc::AbstractWallBC,
    has_turbulence::Bool,
    Pr_t::Float64,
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
        cx = face_cx[f]
        cy = face_cy[f]
        cz = face_cz[f]
        wn = face_wn[f]
        df = face_dist[f]
        pstar_dissipation = 0.0
        ma_loc = 0.0
        energy_pstar_factor = 0.0

        rxL = cx - centroid_x[o]
        ryL = cy - centroid_y[o]
        rzL = cz - centroid_z[o]

        arL = lim_rho[o]
        auL = lim_u[o]
        avL = lim_v[o]
        awL = lim_w[o]
        apL = lim_p[o]

        rhoL = rho[o] + arL * (drho_dx[o] * rxL + drho_dy[o] * ryL + drho_dz[o] * rzL)
        uL = u[o] + auL * (du_dx[o] * rxL + du_dy[o] * ryL + du_dz[o] * rzL)
        vL = v[o] + avL * (dv_dx[o] * rxL + dv_dy[o] * ryL + dv_dz[o] * rzL)
        wL = w[o] + awL * (dw_dx[o] * rxL + dw_dy[o] * ryL + dw_dz[o] * rzL)
        pL = p[o] + apL * (dp_dx[o] * rxL + dp_dy[o] * ryL + dp_dz[o] * rzL)

        rhoL = max(rhoL, 1.0e-15 * rho[o])
        pL = max(pL, 1.0e-15 * p[o])

        fr = 0.0
        fu = 0.0
        fv = 0.0
        fw = 0.0
        fe = 0.0
        pf = pL

        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && nb > Int32(0)
            dx_on = df * nx + (centroid_x[nb] - gen_x[nb]) - (centroid_x[o] - gen_x[o])
            dy_on = df * ny + (centroid_y[nb] - gen_y[nb]) - (centroid_y[o] - gen_y[o])
            dz_on = df * nz + (centroid_z[nb] - gen_z[nb]) - (centroid_z[o] - gen_z[o])

            rxR = rxL - dx_on
            ryR = ryL - dy_on
            rzR = rzL - dz_on

            arR = lim_rho[nb]
            auR = lim_u[nb]
            avR = lim_v[nb]
            awR = lim_w[nb]
            apR = lim_p[nb]

            rhoR = rho[nb] + arR * (drho_dx[nb] * rxR + drho_dy[nb] * ryR + drho_dz[nb] * rzR)
            uR = u[nb] + auR * (du_dx[nb] * rxR + du_dy[nb] * ryR + du_dz[nb] * rzR)
            vR = v[nb] + avR * (dv_dx[nb] * rxR + dv_dy[nb] * ryR + dv_dz[nb] * rzR)
            wR = w[nb] + awR * (dw_dx[nb] * rxR + dw_dy[nb] * ryR + dw_dz[nb] * rzR)
            pR = p[nb] + apR * (dp_dx[nb] * rxR + dp_dy[nb] * ryR + dp_dz[nb] * rzR)

            rhoR = max(rhoR, 1.0e-15 * rho[nb])
            pR = max(pR, 1.0e-15 * p[nb])

            fr, fu, fv, fw, fe, pf, pstar_dissipation, ma_loc, energy_pstar_factor = hllc_lm_flux_with_low_mach_data(
                rhoL, uL, vL, wL, pL,
                rhoR, uR, vR, wR, pR,
                nx, ny, nz, wn,
                eos.gamma, ma_limit,
            )

            mu_f = eos.mu + (has_turbulence ? (0.5 * (mu_t[o] + mu_t[nb])) : 0.0)
            if mu_f > 0.0
                dist_on = sqrt(dx_on * dx_on + dy_on * dy_on + dz_on * dz_on)
                if dist_on > 1.0e-15
                    inv_d = 1.0 / dist_on
                    ex = dx_on * inv_d
                    ey = dy_on * inv_d
                    ez = dz_on * inv_d

                    dux_avg = 0.5 * (du_dx[o] + du_dx[nb])
                    duy_avg = 0.5 * (du_dy[o] + du_dy[nb])
                    duz_avg = 0.5 * (du_dz[o] + du_dz[nb])
                    dvx_avg = 0.5 * (dv_dx[o] + dv_dx[nb])
                    dvy_avg = 0.5 * (dv_dy[o] + dv_dy[nb])
                    dvz_avg = 0.5 * (dv_dz[o] + dv_dz[nb])
                    dwx_avg = 0.5 * (dw_dx[o] + dw_dx[nb])
                    dwy_avg = 0.5 * (dw_dy[o] + dw_dy[nb])
                    dwz_avg = 0.5 * (dw_dz[o] + dw_dz[nb])
                    dTx_avg = 0.5 * (dT_dx[o] + dT_dx[nb])
                    dTy_avg = 0.5 * (dT_dy[o] + dT_dy[nb])
                    dTz_avg = 0.5 * (dT_dz[o] + dT_dz[nb])

                    cu = (u[nb] - u[o]) * inv_d - (dux_avg * ex + duy_avg * ey + duz_avg * ez)
                    cv = (v[nb] - v[o]) * inv_d - (dvx_avg * ex + dvy_avg * ey + dvz_avg * ez)
                    cw = (w[nb] - w[o]) * inv_d - (dwx_avg * ex + dwy_avg * ey + dwz_avg * ez)
                    cT = (T[nb] - T[o]) * inv_d - (dTx_avg * ex + dTy_avg * ey + dTz_avg * ez)

                    dux_f = dux_avg + cu * ex
                    duy_f = duy_avg + cu * ey
                    duz_f = duz_avg + cu * ez
                    dvx_f = dvx_avg + cv * ex
                    dvy_f = dvy_avg + cv * ey
                    dvz_f = dvz_avg + cv * ez
                    dwx_f = dwx_avg + cw * ex
                    dwy_f = dwy_avg + cw * ey
                    dwz_f = dwz_avg + cw * ez
                    dTx_f = dTx_avg + cT * ex
                    dTy_f = dTy_avg + cT * ey
                    dTz_f = dTz_avg + cT * ez

                    uf = 0.5 * (u[o] + u[nb])
                    vf = 0.5 * (v[o] + v[nb])
                    wf = 0.5 * (w[o] + w[nb])
                    kappa_f = eos_kappa(eos) + (has_turbulence ? (0.5 * (mu_t[o] + mu_t[nb]) * eos_cp(eos) / Pr_t) : 0.0)

                    vfu, vfv, vfw, vfe = newtonian_viscous_flux(
                        dux_f, duy_f, duz_f,
                        dvx_f, dvy_f, dvz_f,
                        dwx_f, dwy_f, dwz_f,
                        dTx_f, dTy_f, dTz_f,
                        uf, vf, wf,
                        nx, ny, nz,
                        mu_f, kappa_f,
                    )
                    fu += vfu
                    fv += vfv
                    fw += vfw
                    fe += vfe
                end
            end
        elseif tag == FACE_SOLID_WALL
            if is_characteristic_wall(wall_bc)
                rhoW, uW, vW, wW, pW = eval_characteristic_wall_state(wall_bc)
                fr, fu, fv, fw, fe, pf = hllc_lm_flux(
                    rhoL, uL, vL, wL, pL,
                    rhoW, uW, vW, wW, pW,
                    nx, ny, nz, wn,
                    eos.gamma, ma_limit,
                )
            else
                fr, fu, fv, fw, fe, pf = moving_wall_hllc_lm_flux(
                    rhoL, uL, vL, wL, pL,
                    nx, ny, nz, wn,
                    eos.gamma, ma_limit,
                )
                if eos.mu > 0.0 && is_wmles_wall(wall_bc)
                    dw_n = max(rxL * nx + ryL * ny + rzL * nz, 1.0e-12 * max(df, 1.0e-12))
                    uw, vw, ww = eval_wall_velocity(wall_bc, cx, cy, cz, nx, ny, nz, wn)
                    vfu, vfv, vfw, vfe, _, _ = eval_wmles_wall_flux(
                        filt_rho[o], filt_u[o], filt_v[o], filt_w[o], p[o], filt_T[o],
                        uw, vw, ww,
                        nx, ny, nz,
                        dw_n,
                        eos,
                        wmles_model_bc(wall_bc),
                    )
                    fu += vfu
                    fv += vfv
                    fw += vfw
                    fe += vfe
                elseif eos.mu > 0.0 && is_noslip_wall(wall_bc)
                    dw_n = max(rxL * nx + ryL * ny + rzL * nz, 1.0e-12 * max(df, 1.0e-12))
                    inv_dw = 1.0 / dw_n
                    uw, vw, ww = eval_wall_velocity(wall_bc, cx, cy, cz, nx, ny, nz, wn)
                    du_dn = (uw - u[o]) * inv_dw
                    dv_dn = (vw - v[o]) * inv_dw
                    dw_dn = (ww - w[o]) * inv_dw
                    dT_dn = is_isothermal_wall(wall_bc) ? ((eval_wall_temperature(wall_bc) - T[o]) * inv_dw) : 0.0

                    vfu, vfv, vfw, vfe = newtonian_viscous_flux(
                        du_dn * nx, du_dn * ny, du_dn * nz,
                        dv_dn * nx, dv_dn * ny, dv_dn * nz,
                        dw_dn * nx, dw_dn * ny, dw_dn * nz,
                        dT_dn * nx, dT_dn * ny, dT_dn * nz,
                        uw, vw, ww,
                        nx, ny, nz,
                        eos.mu, eos_kappa(eos),
                    )
                    fu += vfu
                    fv += vfv
                    fw += vfw
                    fe += vfe
                end
            end
        else
            rhoR, uR, vR, wR, pR = eval_open_bc(
                open_bc,
                cx, cy, cz,
                nx, ny, nz,
                t,
                rhoL, uL, vL, wL, pL,
            )
            fr, fu, fv, fw, fe, pf = hllc_lm_flux(
                rhoL, uL, vL, wL, pL,
                rhoR, uR, vR, wR, pR,
                nx, ny, nz, wn,
                eos.gamma, ma_limit,
            )
        end

        flux_rho[f] = fr * area
        flux_rhou[f] = fu * area
        flux_rhov[f] = fv * area
        flux_rhow[f] = fw * area
        flux_rhoE[f] = fe * area
        face_p_fast[f] = pf
        face_pstar_dissipation[f] = pstar_dissipation
        face_ma_loc[f] = ma_loc
        face_energy_pstar_factor[f] = energy_pstar_factor
    end
end
