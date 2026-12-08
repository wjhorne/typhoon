using Test
using CUDA
using HDF5
using LinearAlgebra
using Random
using Typhoon

function m4u_backends()
    list = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(list, CUDABackend())
    end
    return list
end

function m4u_jittered_box_generators(
    nx::Int,
    ny::Int,
    nz::Int,
    domain::DomainBounds;
    jitter::Float64 = 0.18,
    seed::Int = 4041,
)
    rng = MersenneTwister(seed)
    lx, ly, lz = domain_lengths(domain)
    dx = lx / nx
    dy = ly / ny
    dz = lz / nz
    n = nx * ny * nz
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    idx = 0
    for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
        idx += 1
        jx = jitter * (2.0 * rand(rng) - 1.0) * dx
        jy = jitter * (2.0 * rand(rng) - 1.0) * dy
        jz = jitter * (2.0 * rand(rng) - 1.0) * dz
        gx[idx] = clamp(domain.xmin + (i + 0.5) * dx + jx, domain.xmin + 0.05 * dx, domain.xmax - 0.05 * dx)
        gy[idx] = clamp(domain.ymin + (j + 0.5) * dy + jy, domain.ymin + 0.05 * dy, domain.ymax - 0.05 * dy)
        gz[idx] = clamp(domain.zmin + (k + 0.5) * dz + jz, domain.zmin + 0.05 * dz, domain.zmax - 0.05 * dz)
    end
    return gx, gy, gz
end

@testset "M4 Explicit FV Unit Tests" begin
    @testset "IdealGasEOS and conserved/primitive round-trip" begin
        eos = IdealGasEOS(; gamma = 1.4, R_gas = 287.058, mu = 1.8e-5, Pr = 0.72)
        @test isapprox(eos_cv(eos), 287.058 / 0.4; rtol = 1.0e-14)
        @test isapprox(eos_cp(eos), 1.4 * 287.058 / 0.4; rtol = 1.0e-14)
        @test isapprox(eos_kappa(eos), eos.mu * eos_cp(eos) / eos.Pr; rtol = 1.0e-14)

        n = 32
        rng = MersenneTwister(401)
        rho_h = 0.5 .+ 2.0 .* rand(rng, n)
        u_h = -3.0 .+ 6.0 .* rand(rng, n)
        v_h = -2.0 .+ 4.0 .* rand(rng, n)
        w_h = -1.5 .+ 3.0 .* rand(rng, n)
        p_h = 0.2 .+ 5.0 .* rand(rng, n)
        vol_h = 0.1 .+ 0.5 .* rand(rng, n)

        for backend in m4u_backends()
            state = EulerState(backend, n)
            prim = PrimitiveState(backend, n)
            set_primitive_state!(
                state,
                eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )
            conserved_to_primitive!(prim, state, eos)
            synchronize_backend(backend)

            @test maximum(abs.(to_host(prim.rho) .- rho_h)) < 1.0e-14
            @test maximum(abs.(to_host(prim.u) .- u_h)) < 1.0e-14
            @test maximum(abs.(to_host(prim.v) .- v_h)) < 1.0e-14
            @test maximum(abs.(to_host(prim.w) .- w_h)) < 1.0e-14
            @test maximum(abs.(to_host(prim.p) .- p_h)) < 1.0e-13
            T_ref = p_h ./ (rho_h .* eos.R_gas)
            c_ref = sqrt.(eos.gamma .* p_h ./ rho_h)
            @test maximum(abs.(to_host(prim.T) .- T_ref)) < 1.0e-13
            @test maximum(abs.(to_host(prim.c) .- c_ref)) < 1.0e-14

            totals = compute_conserved_totals(state, to_device(backend, vol_h))
            @test isapprox(totals.mass, sum(vol_h .* rho_h); rtol = 1.0e-14)
            @test isapprox(totals.mom_x, sum(vol_h .* rho_h .* u_h); rtol = 1.0e-14)
            @test isapprox(totals.mom_y, sum(vol_h .* rho_h .* v_h); rtol = 1.0e-14)
            @test isapprox(totals.mom_z, sum(vol_h .* rho_h .* w_h); rtol = 1.0e-14)
            rhoE_ref = p_h ./ (eos.gamma - 1.0) .+ 0.5 .* rho_h .* (u_h .^ 2 .+ v_h .^ 2 .+ w_h .^ 2)
            @test isapprox(totals.energy, sum(vol_h .* rhoE_ref); rtol = 1.0e-14)
        end
    end

    @testset "Moving-frame HLLC-LM consistency, symmetry, contact, and low-Mach scaling" begin
        gamma = 1.4
        nvec = normalize([0.35, -0.62, 0.70])
        nx, ny, nz = nvec[1], nvec[2], nvec[3]

        rho0, u0, v0, w0, p0 = 1.3, 0.8, -0.4, 0.5, 2.1
        wn = -0.35
        un0 = u0 * nx + v0 * ny + w0 * nz
        q0 = un0 - wn
        rhoE0 = p0 / (gamma - 1.0) + 0.5 * rho0 * (u0^2 + v0^2 + w0^2)
        f_rho, f_ru, f_rv, f_rw, f_rE, p_star = hllc_lm_flux(
            rho0, u0, v0, w0, p0,
            rho0, u0, v0, w0, p0,
            nx, ny, nz, wn, gamma, 0.3,
        )
        @test abs(f_rho - rho0 * q0) < 1.0e-14
        @test abs(f_ru - (rho0 * q0 * u0 + p0 * nx)) < 1.0e-14
        @test abs(f_rv - (rho0 * q0 * v0 + p0 * ny)) < 1.0e-14
        @test abs(f_rw - (rho0 * q0 * w0 + p0 * nz)) < 1.0e-14
        @test abs(f_rE - (rhoE0 * q0 + p0 * un0)) < 1.0e-14
        @test abs(p_star - p0) < 1.0e-14

        for (rhoL, uL, vL, wL, pL, rhoR, uR, vR, wR, pR, w_n) in [
            (1.2, 0.3, -0.2, 0.1, 1.5, 0.8, -0.4, 0.5, -0.2, 1.1, 0.25),
            (1.0, 5.0, 0.2, -0.3, 1.0, 0.5, 4.5, -0.1, 0.2, 0.4, 0.1),
            (0.6, -4.5, 0.1, 0.4, 0.5, 1.4, -5.2, -0.3, 0.2, 1.2, -0.2),
        ]
            fl = hllc_lm_flux(rhoL, uL, vL, wL, pL, rhoR, uR, vR, wR, pR, nx, ny, nz, w_n, gamma, 0.3)
            fr = hllc_lm_flux(rhoR, uR, vR, wR, pR, rhoL, uL, vL, wL, pL, -nx, -ny, -nz, -w_n, gamma, 0.3)
            for k in 1:5
                @test abs(fl[k] + fr[k]) < 1.0e-13 * max(1.0, abs(fl[k]))
            end
            @test abs(fl[6] - fr[6]) < 1.0e-13 * max(1.0, abs(fl[6]))
        end

        un_c = 0.65
        wn_c = 0.2
        q_c = un_c - wn_c
        t1 = normalize([-ny, nx, 0.0])
        uLc = un_c * nvec .+ 0.7 .* t1
        uRc = un_c * nvec .- 0.4 .* t1
        rhoLc, rhoRc, pc = 2.4, 0.6, 1.8
        fc = hllc_lm_flux(
            rhoLc, uLc[1], uLc[2], uLc[3], pc,
            rhoRc, uRc[1], uRc[2], uRc[3], pc,
            nx, ny, nz, wn_c, gamma, 0.3,
        )
        @test abs(fc[1] - rhoLc * q_c) < 1.0e-13
        @test abs(fc[2] - (rhoLc * q_c * uLc[1] + pc * nx)) < 1.0e-13
        @test abs(fc[3] - (rhoLc * q_c * uLc[2] + pc * ny)) < 1.0e-13
        @test abs(fc[4] - (rhoLc * q_c * uLc[3] + pc * nz)) < 1.0e-13
        @test abs(fc[6] - pc) < 1.0e-13

        rho_lm = 1.0
        p_lm = 1.0e5
        c_lm = sqrt(gamma * p_lm / rho_lm)
        machs = [1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4]
        dp_lm = Float64[]
        dp_std = Float64[]
        for ma in machs
            uL_m = ma * c_lm
            uR_m = 0.5 * ma * c_lm
            _, _, _, _, _, ps_lm = hllc_lm_flux(
                rho_lm, uL_m, 0.0, 0.0, p_lm,
                rho_lm, uR_m, 0.0, 0.0, p_lm,
                1.0, 0.0, 0.0, 0.0, gamma, 0.3,
            )
            _, _, _, _, _, ps_std = hllc_lm_flux(
                rho_lm, uL_m, 0.0, 0.0, p_lm,
                rho_lm, uR_m, 0.0, 0.0, p_lm,
                1.0, 0.0, 0.0, 0.0, gamma, 0.0,
            )
            push!(dp_lm, abs(ps_lm - p_lm) / p_lm)
            push!(dp_std, abs(ps_std - p_lm) / p_lm)
        end
        slope_lm = log10(dp_lm[2] / dp_lm[4]) / log10(machs[2] / machs[4])
        slope_std = log10(dp_std[2] / dp_std[4]) / log10(machs[2] / machs[4])
        @test slope_lm > 1.95
        @test abs(slope_std - 1.0) < 0.05
        @test dp_lm[4] < 1.0e-3 * dp_std[4]

        fw_eq = moving_wall_hllc_lm_flux(1.2, 0.4 * nx, 0.4 * ny, 0.4 * nz, 2.5, nx, ny, nz, 0.4, gamma, 0.3)
        @test fw_eq[1] == 0.0
        @test abs(fw_eq[6] - 2.5) < 1.0e-14
        @test abs(fw_eq[5] - 2.5 * 0.4) < 1.0e-14

        fw_imp = moving_wall_hllc_lm_flux(1.2, 1.5 * nx, 1.5 * ny, 1.5 * nz, 2.5, nx, ny, nz, 0.2, gamma, 0.3)
        @test fw_imp[1] == 0.0
        @test fw_imp[6] > 2.5
        @test abs(fw_imp[5] - fw_imp[6] * 0.2) < 1.0e-14

        fw_rec = moving_wall_hllc_lm_flux(1.2, -0.8 * nx, -0.8 * ny, -0.8 * nz, 2.5, nx, ny, nz, 0.2, gamma, 0.3)
        @test fw_rec[1] == 0.0
        @test fw_rec[6] < 2.5
    end

    @testset "WLSQ linear-field recovery and slope limiters on 3D box and extruded slab" begin
        eos = IdealGasEOS()
        domain_box = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        gx_h, gy_h, gz_h = m4u_jittered_box_generators(4, 4, 4, domain_box; jitter = 0.2, seed = 402)

        domain_slab = extruded_slab_domain(0.0, 1.0, 0.0, 0.04, 0.0, 0.02; x_tag = FACE_SOLID_WALL)
        sx_h, sy_h, sz_h = m4u_jittered_box_generators(12, 1, 1, domain_slab; jitter = 0.0, seed = 403)

        cpu_dp_dx = nothing

        for backend in m4u_backends()
            step_box = build_static_voronoi_step(
                to_device(backend, gx_h),
                to_device(backend, gy_h),
                to_device(backend, gz_h),
                0.01,
                domain_box,
            )
            cx = to_host(step_box.centroid_x_mid)
            cy = to_host(step_box.centroid_y_mid)
            cz = to_host(step_box.centroid_z_mid)

            rho_lin = 1.5 .+ 0.3 .* cx .- 0.2 .* cy .+ 0.4 .* cz
            u_lin = -0.2 .+ 0.5 .* cx .+ 0.1 .* cy .- 0.3 .* cz
            v_lin = 0.4 .- 0.2 .* cx .+ 0.6 .* cy .+ 0.2 .* cz
            w_lin = 0.1 .+ 0.15 .* cx .- 0.25 .* cy .+ 0.35 .* cz
            p_lin = 2.0 .+ 0.7 .* cx .+ 0.3 .* cy .- 0.5 .* cz

            state = EulerState(backend, length(gx_h))
            set_primitive_state!(
                state,
                eos,
                to_device(backend, rho_lin),
                to_device(backend, u_lin),
                to_device(backend, v_lin),
                to_device(backend, w_lin),
                to_device(backend, p_lin),
            )
            prim = PrimitiveState(backend, length(gx_h))
            conserved_to_primitive!(prim, state, eos)
            grads = PrimitiveGradients(backend, length(gx_h))
            compute_wlsq_gradients!(
                grads,
                prim,
                step_box.graph_mid,
                step_box.gen_x_mid,
                step_box.gen_y_mid,
                step_box.gen_z_mid,
                step_box.centroid_x_mid,
                step_box.centroid_y_mid,
                step_box.centroid_z_mid,
                step_box.face_dist,
            )
            synchronize_backend(backend)

            @test maximum(abs.(to_host(grads.drho_dx) .- 0.3)) < 1.0e-12
            @test maximum(abs.(to_host(grads.drho_dy) .- (-0.2))) < 1.0e-12
            @test maximum(abs.(to_host(grads.drho_dz) .- 0.4)) < 1.0e-12
            @test maximum(abs.(to_host(grads.du_dx) .- 0.5)) < 1.0e-12
            @test maximum(abs.(to_host(grads.dp_dx) .- 0.7)) < 1.0e-12
            @test maximum(abs.(to_host(grads.dp_dy) .- 0.3)) < 1.0e-12
            @test maximum(abs.(to_host(grads.dp_dz) .- (-0.5))) < 1.0e-12

            if backend isa CPU
                cpu_dp_dx = to_host(grads.dp_dx)
            else
                @test maximum(abs.(to_host(grads.dp_dx) .- cpu_dp_dx)) < 1.0e-13
            end

            step_slab = build_static_voronoi_step(
                to_device(backend, sx_h),
                to_device(backend, sy_h),
                to_device(backend, sz_h),
                0.01,
                domain_slab,
            )
            scx = to_host(step_slab.centroid_x_mid)
            rho_s = 1.2 .+ 0.8 .* scx
            u_s = 0.5 .* scx
            z_s = zeros(length(scx))
            p_s = 1.0 .+ 1.5 .* scx
            st_s = EulerState(backend, length(scx))
            set_primitive_state!(
                st_s, eos,
                to_device(backend, rho_s),
                to_device(backend, u_s),
                to_device(backend, z_s),
                to_device(backend, z_s),
                to_device(backend, p_s),
            )
            pr_s = PrimitiveState(backend, length(scx))
            conserved_to_primitive!(pr_s, st_s, eos)
            gr_s = PrimitiveGradients(backend, length(scx))
            compute_wlsq_gradients!(
                gr_s, pr_s, step_slab.graph_mid,
                step_slab.gen_x_mid, step_slab.gen_y_mid, step_slab.gen_z_mid,
                step_slab.centroid_x_mid, step_slab.centroid_y_mid, step_slab.centroid_z_mid,
                step_slab.face_dist,
            )
            synchronize_backend(backend)
            @test maximum(abs.(to_host(gr_s.drho_dx) .- 0.8)) < 1.0e-12
            @test maximum(abs.(to_host(gr_s.drho_dy))) < 1.0e-13
            @test maximum(abs.(to_host(gr_s.drho_dz))) < 1.0e-13
            @test maximum(abs.(to_host(gr_s.dp_dx) .- 1.5)) < 1.0e-12
            @test maximum(abs.(to_host(gr_s.dp_dy))) < 1.0e-13
            @test maximum(abs.(to_host(gr_s.dp_dz))) < 1.0e-13

            p_jump = [x < 0.5 ? 1.0e6 : 1.0 for x in scx]
            set_primitive_state!(
                st_s, eos,
                to_device(backend, ones(length(scx))),
                to_device(backend, z_s),
                to_device(backend, z_s),
                to_device(backend, z_s),
                to_device(backend, p_jump),
            )
            conserved_to_primitive!(pr_s, st_s, eos)
            compute_wlsq_gradients!(
                gr_s, pr_s, step_slab.graph_mid,
                step_slab.gen_x_mid, step_slab.gen_y_mid, step_slab.gen_z_mid,
                step_slab.centroid_x_mid, step_slab.centroid_y_mid, step_slab.centroid_z_mid,
                step_slab.face_dist,
            )
            lims_bj = PrimitiveLimiters(backend, length(scx))
            compute_slope_limiters!(
                lims_bj, pr_s, gr_s, step_slab.graph_mid, step_slab.vol_mid,
                step_slab.gen_x_mid, step_slab.gen_y_mid, step_slab.gen_z_mid,
                step_slab.centroid_x_mid, step_slab.centroid_y_mid, step_slab.centroid_z_mid,
                step_slab.face_dist, BarthJespersenLimiter(),
            )
            lims_vk = PrimitiveLimiters(backend, length(scx))
            compute_slope_limiters!(
                lims_vk, pr_s, gr_s, step_slab.graph_mid, step_slab.vol_mid,
                step_slab.gen_x_mid, step_slab.gen_y_mid, step_slab.gen_z_mid,
                step_slab.centroid_x_mid, step_slab.centroid_y_mid, step_slab.centroid_z_mid,
                step_slab.face_dist, VenkatakrishnanLimiter(0.3),
            )
            synchronize_backend(backend)
            lp_bj = to_host(lims_bj.p)
            lp_vk = to_host(lims_vk.p)
            @test all(x -> 0.0 <= x <= 1.0, lp_bj)
            @test all(x -> 0.0 <= x <= 1.0, lp_vk)
            @test minimum(lp_bj) == 0.0
        end
    end

    @testset "Newtonian viscous Couette shear stress and Fourier heat flux" begin
        mu_val = 2.5e-2
        eos = IdealGasEOS(; gamma = 1.4, R_gas = 1.0, mu = mu_val, Pr = 0.72)
        kappa_val = eos_kappa(eos)
        H = 1.0
        U_top = 0.4
        T_bot = 1.0
        T_top = 2.0
        p0 = 10.0

        domain = DomainBounds(
            0.0, 0.25,
            0.0, H,
            0.0, 0.25;
            tag_xmin = FACE_PERIODIC, tag_xmax = FACE_PERIODIC,
            tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_SOLID_WALL,
            tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC,
        )
        gx_h, gy_h, gz_h = m4u_jittered_box_generators(1, 8, 1, domain; jitter = 0.0, seed = 404)

        for backend in m4u_backends()
            step = build_static_voronoi_step(
                to_device(backend, gx_h),
                to_device(backend, gy_h),
                to_device(backend, gz_h),
                1.0e-3,
                domain,
            )
            cy = to_host(step.centroid_y_mid)
            u_prof = U_top .* (cy ./ H)
            T_prof = T_bot .+ (T_top - T_bot) .* (cy ./ H)
            rho_prof = p0 ./ (eos.R_gas .* T_prof)
            z_arr = zeros(length(cy))
            p_arr = fill(p0, length(cy))

            state = EulerState(backend, length(cy))
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_prof),
                to_device(backend, u_prof),
                to_device(backend, z_arr),
                to_device(backend, z_arr),
                to_device(backend, p_arr),
            )
            cfg = ExplicitFVConfig(;
                eos = eos,
                ma_limit = 0.3,
                limiter = UnlimitedLimiter(),
                wall_bc = SlipAdiabaticWallBC(),
            )
            ws_fv = ExplicitFVWorkspace(backend, length(cy), Int(step.graph_mid.n_faces))
            compute_explicit_face_fluxes!(ws_fv, state, step, cfg)
            synchronize_backend(backend)

            g = step.graph_mid
            tags = to_host(g.face_tag)
            ny_h = to_host(g.face_ny)
            area_h = to_host(g.face_area)
            fru_h = to_host(ws_fv.flux_rhou)
            frE_h = to_host(ws_fv.flux_rhoE)
            cy_f = to_host(g.face_cy)

            tau_xy_exact = mu_val * (U_top / H)
            q_y_exact = -kappa_val * ((T_top - T_bot) / H)

            n_checked = 0
            for f in 1:Int(g.n_faces)
                if tags[f] == FACE_INTERIOR && abs(ny_h[f]) > 0.99
                    n_checked += 1
                    sgn = ny_h[f] > 0.0 ? 1.0 : -1.0
                    expected_fru = -sgn * tau_xy_exact * area_h[f]
                    u_f_exact = U_top * (cy_f[f] / H)
                    expected_frE = -sgn * (tau_xy_exact * u_f_exact - q_y_exact) * area_h[f]
                    @test abs(fru_h[f] - expected_fru) < 1.0e-12
                    @test abs(frE_h[f] - expected_frE) < 1.0e-12
                end
            end
            @test n_checked == 7
        end
    end

    @testset "VTKHDF 3D polyhedral export and schema readback" begin
        eos = IdealGasEOS()
        domain = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        sdf = SphereObstacleSDF(0.5, 0.5, 0.5, 0.22)
        gx_all, gy_all, gz_all = m4u_jittered_box_generators(4, 4, 4, domain; jitter = 0.15, seed = 405)
        keep = [point_inside_domain_and_sdf(domain, sdf, gx_all[i], gy_all[i], gz_all[i]) && eval_sdf(sdf, gx_all[i], gy_all[i], gz_all[i])[1] > 0.04 for i in eachindex(gx_all)]
        gx_h = gx_all[keep]
        gy_h = gy_all[keep]
        gz_h = gz_all[keep]
        n = length(gx_h)

        for backend in m4u_backends()
            ws = PolyhedronWorkspace(backend, n)
            metrics = PolyhedronMetrics(backend, n)
            status = zeros_device(backend, Int32, n)
            gx_d = to_device(backend, gx_h)
            gy_d = to_device(backend, gy_h)
            gz_d = to_device(backend, gz_h)
            build_voronoi_cells!(ws, metrics, status, gx_d, gy_d, gz_d, domain; sdf = sdf)
            @test Int(maximum(abs.(status))) == 0

            state = EulerState(backend, n)
            rho_h = 1.0 .+ 0.2 .* gx_h
            u_h = 0.3 .* ones(n)
            v_h = -0.1 .* gy_h
            w_h = 0.05 .* gz_h
            p_h = 1.5 .+ 0.4 .* gz_h
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )

            mktempdir() do tmpdir
                outpath = joinpath(tmpdir, "voronoi_sphere.vtkhdf")
                info = write_vtkhdf_polyhedra(
                    outpath,
                    ws,
                    metrics,
                    gx_d,
                    gy_d,
                    gz_d,
                    state,
                    eos;
                    time = 0.125,
                    extra_cell_scalars = (cell_id = Float64.(1:n),),
                )
                @test isfile(outpath)
                @test info.n_cells == n
                @test info.n_points > 4 * n
                @test info.n_faces >= 4 * n

                HDF5.h5open(outpath, "r") do f
                    root = f["VTKHDF"]
                    @test read(HDF5.attributes(root)["Version"]) == Int64[2, 2]
                    @test read(HDF5.attributes(root)["Type"]) == "UnstructuredGrid"

                    npts = read(root["NumberOfPoints"])[1]
                    ncells = read(root["NumberOfCells"])[1]
                    nconn = read(root["NumberOfConnectivityIds"])[1]
                    nfaces = read(root["NumberOfFaces"])[1]
                    nfconn = read(root["NumberOfFaceConnectivityIds"])[1]
                    np2f = read(root["NumberOfPolyhedronToFaceIds"])[1]

                    @test npts == info.n_points
                    @test ncells == n
                    @test nfaces == info.n_faces

                    pts = read(root["Points"])
                    types = read(root["Types"])
                    conn = read(root["Connectivity"])
                    offs = read(root["Offsets"])
                    fconn = read(root["FaceConnectivity"])
                    foffs = read(root["FaceOffsets"])
                    p2f = read(root["PolyhedronToFaces"])
                    poffs = read(root["PolyhedronOffsets"])

                    @test size(pts) == (3, npts)
                    @test length(types) == ncells
                    @test all(==(VTK_CELL_TYPE_POLYHEDRON), types)
                    @test length(conn) == nconn
                    @test length(offs) == ncells + 1
                    @test offs[1] == 0 && offs[end] == nconn
                    @test length(fconn) == nfconn
                    @test length(foffs) == nfaces + 1
                    @test foffs[1] == 0 && foffs[end] == nfconn
                    @test length(p2f) == np2f
                    @test length(poffs) == ncells + 1
                    @test poffs[1] == 0 && poffs[end] == np2f

                    @test all(i -> (foffs[i + 1] - foffs[i]) >= 3, 1:nfaces)
                    @test all(pid -> 0 <= pid < npts, fconn)
                    @test all(fid -> 0 <= fid < nfaces, p2f)
                    @test all(i -> (poffs[i + 1] - poffs[i]) >= 4, 1:ncells)

                    cd = root["CellData"]
                    @test maximum(abs.(read(cd["rho"]) .- rho_h)) < 1.0e-14
                    @test maximum(abs.(read(cd["pressure"]) .- p_h)) < 1.0e-13
                    @test maximum(abs.(read(cd["volume"]) .- to_host(metrics.volume))) < 1.0e-14
                    vel = read(cd["velocity"])
                    @test size(vel) == (3, ncells)
                    @test maximum(abs.(vel[1, :] .- u_h)) < 1.0e-14
                    @test maximum(abs.(vel[2, :] .- v_h)) < 1.0e-14
                    @test maximum(abs.(vel[3, :] .- w_h)) < 1.0e-14
                    @test read(cd["cell_id"]) == Float64.(1:n)
                    @test read(root["FieldData"]["Time"]) == [0.125]
                end
            end
        end
    end
end
