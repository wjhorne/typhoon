using Test
using CUDA
using LinearAlgebra
using Random
using Typhoon

function m4c_backends()
    list = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(list, CUDABackend())
    end
    return list
end

function m4c_grid_generators(
    nx::Int,
    ny::Int,
    nz::Int,
    domain::DomainBounds;
    jitter::Float64 = 0.0,
    seed::Int = 5001,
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
        x = domain.xmin + (i + 0.5) * dx + jx
        y = domain.ymin + (j + 0.5) * dy + jy
        z = domain.zmin + (k + 0.5) * dz + jz
        gx[idx] = domain.periodic_x ? x : clamp(x, domain.xmin + 0.05 * dx, domain.xmax - 0.05 * dx)
        gy[idx] = domain.periodic_y ? y : clamp(y, domain.ymin + 0.05 * dy, domain.ymax - 0.05 * dy)
        gz[idx] = domain.periodic_z ? z : clamp(z, domain.zmin + 0.05 * dz, domain.zmax - 0.05 * dz)
    end
    return gx, gy, gz
end

function m4c_exact_sod_solution(x::Float64, t::Float64; x0::Float64 = 0.5, gamma::Float64 = 1.4)
    rhoL, uL, pL = 1.0, 0.0, 1.0
    rhoR, uR, pR = 0.125, 0.0, 0.1
    cL = sqrt(gamma * pL / rhoL)
    cR = sqrt(gamma * pR / rhoR)
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0

    f_branch(p, rhoK, pK, cK) = begin
        if p > pK
            A = 2.0 / (gp1 * rhoK)
            B = (gm1 / gp1) * pK
            s = sqrt(A / (p + B))
            return ((p - pK) * s, s * (1.0 - 0.5 * (p - pK) / (p + B)))
        else
            pr = p / pK
            val = (2.0 * cK / gm1) * (pr^(gm1 / (2.0 * gamma)) - 1.0)
            der = (1.0 / (rhoK * cK)) * pr^(-(gp1 / (2.0 * gamma)))
            return (val, der)
        end
    end

    p_star = 0.5 * (pL + pR)
    for _ in 1:40
        fL, dfL = f_branch(p_star, rhoL, pL, cL)
        fR, dfR = f_branch(p_star, rhoR, pR, cR)
        res = fL + fR + (uR - uL)
        dp = -res / (dfL + dfR)
        p_star = max(1.0e-12, p_star + dp)
        abs(dp) < 1.0e-13 * p_star && break
    end
    fL, _ = f_branch(p_star, rhoL, pL, cL)
    fR, _ = f_branch(p_star, rhoR, pR, cR)
    u_star = 0.5 * (uL + uR) + 0.5 * (fR - fL)

    xi = (x - x0) / t
    if xi <= u_star
        c_star_L = cL * (p_star / pL)^(gm1 / (2.0 * gamma))
        s_head = uL - cL
        s_tail = u_star - c_star_L
        if xi <= s_head
            return (rhoL, uL, pL)
        elseif xi >= s_tail
            rho_star_L = rhoL * (p_star / pL)^(1.0 / gamma)
            return (rho_star_L, u_star, p_star)
        else
            u_fan = (2.0 / gp1) * (cL + 0.5 * gm1 * uL + xi)
            c_fan = (2.0 / gp1) * (cL + 0.5 * gm1 * (uL - xi))
            rho_fan = rhoL * (c_fan / cL)^(2.0 / gm1)
            p_fan = pL * (c_fan / cL)^(2.0 * gamma / gm1)
            return (rho_fan, u_fan, p_fan)
        end
    else
        s_shock = uR + cR * sqrt((gp1 / (2.0 * gamma)) * (p_star / pR) + gm1 / (2.0 * gamma))
        if xi >= s_shock
            return (rhoR, uR, pR)
        else
            pr = p_star / pR
            g_ratio = gm1 / gp1
            rho_star_R = rhoR * (pr + g_ratio) / (g_ratio * pr + 1.0)
            return (rho_star_R, u_star, p_star)
        end
    end
end

@testset "M4 Explicit All-Speed FV Credibility Gates" begin
    @testset "Gate 1: Free-stream preservation (< 1e-13) on moving/deforming 3D sphere, piston, and closed box" begin
        eos = IdealGasEOS(; gamma = 1.4, mu = 0.0)

        domain_open = DomainBounds(
            0.0, 1.0,
            0.0, 1.0,
            0.0, 1.0;
            tag_xmin = FACE_OPEN, tag_xmax = FACE_OPEN,
            tag_ymin = FACE_OPEN, tag_ymax = FACE_OPEN,
            tag_zmin = FACE_OPEN, tag_zmax = FACE_OPEN,
        )
        sdf0 = SphereObstacleSDF(0.47, 0.50, 0.50, 0.19)
        gx_all, gy_all, gz_all = m4c_grid_generators(4, 4, 4, domain_open; jitter = 0.14, seed = 5101)
        keep = [point_inside_domain_and_sdf(domain_open, sdf0, gx_all[i], gy_all[i], gz_all[i]) && eval_sdf(sdf0, gx_all[i], gy_all[i], gz_all[i])[1] > 0.05 for i in eachindex(gx_all)]
        gx0_h = gx_all[keep]
        gy0_h = gy_all[keep]
        gz0_h = gz_all[keep]
        n_sph = length(gx0_h)

        rho0, u0, v0, w0, p0 = 1.25, 0.40, -0.25, 0.15, 2.0
        rhoE0 = eos_total_energy(eos, rho0, u0, v0, w0, p0)
        mom_scale = max(rho0 * sqrt(u0^2 + v0^2 + w0^2), rho0 * eos_sound_speed(eos, rho0, p0))

        for backend in m4c_backends()
            gx = to_device(backend, copy(gx0_h))
            gy = to_device(backend, copy(gy0_h))
            gz = to_device(backend, copy(gz0_h))
            state = EulerState(backend, n_sph)
            state_next = EulerState(backend, n_sph)
            initialize_uniform_state!(state, eos, rho0, u0, v0, w0, p0)
            cfg = ExplicitFVConfig(;
                eos = eos,
                ma_limit = 0.3,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(rho0, u0, v0, w0, p0),
                wall_bc = CharacteristicWallBC(rho0, u0, v0, w0, p0),
            )
            ws_fv = ExplicitFVWorkspace(backend, n_sph, max(8 * n_sph, 64))

            dt = 0.05
            for s in 0:2
                t0 = s * dt
                t1 = (s + 1) * dt
                sdf_s = SphereObstacleSDF(0.47 + 0.18 * t0, 0.50 - 0.10 * t0, 0.50 + 0.08 * t0, 0.19 + 0.12 * t0)
                sdf_e = SphereObstacleSDF(0.47 + 0.18 * t1, 0.50 - 0.10 * t1, 0.50 + 0.08 * t1, 0.19 + 0.12 * t1)
                gxh = to_host(gx)
                gyh = to_host(gy)
                gzh = to_host(gz)
                vx_h = [0.22 * sin(2pi * gyh[i]) for i in 1:n_sph]
                vy_h = [-0.18 * cos(2pi * gxh[i]) for i in 1:n_sph]
                vz_h = [0.15 * sin(2pi * (gxh[i] + gyh[i])) for i in 1:n_sph]

                step = build_moving_voronoi_step(
                    gx, gy, gz,
                    to_device(backend, vx_h),
                    to_device(backend, vy_h),
                    to_device(backend, vz_h),
                    dt,
                    domain_open;
                    sdf_start = sdf_s,
                    sdf_end = sdf_e,
                    wall_margin = 0.03,
                )
                advance_explicit_fv_ssprk2!(state_next, state, step, cfg; workspace = ws_fv, t = t0)
                copy_state!(state, state_next)
                gx = step.gen_x_end
                gy = step.gen_y_end
                gz = step.gen_z_end
            end
            synchronize_backend(backend)

            err_rho = Float64(maximum(abs.(state.rho .- rho0))) / rho0
            err_mom = max(
                Float64(maximum(abs.(state.rhou .- rho0 * u0))),
                Float64(maximum(abs.(state.rhov .- rho0 * v0))),
                Float64(maximum(abs.(state.rhow .- rho0 * w0))),
            ) / mom_scale
            err_rhoE = Float64(maximum(abs.(state.rhoE .- rhoE0))) / rhoE0
            @test max(err_rho, err_mom, err_rhoE) < 1.0e-13
        end

        domain_closed = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        cx0_h, cy0_h, cz0_h = m4c_grid_generators(4, 4, 4, domain_closed; jitter = 0.16, seed = 5102)
        n_box = length(cx0_h)
        u_piston = 0.35
        sdf_p0 = plane_sdf_from_point_normal(0.18, 0.0, 0.0, -1.0, 0.0, 0.0)
        keep_p = [point_inside_domain_and_sdf(domain_closed, sdf_p0, cx0_h[i], cy0_h[i], cz0_h[i]) && eval_sdf(sdf_p0, cx0_h[i], cy0_h[i], cz0_h[i])[1] > 0.04 for i in 1:n_box]
        px0_h = cx0_h[keep_p]
        py0_h = cy0_h[keep_p]
        pz0_h = cz0_h[keep_p]
        n_pis = length(px0_h)

        domain_piston = DomainBounds(
            0.0, 1.0,
            0.0, 1.0,
            0.0, 1.0;
            tag_xmin = FACE_SOLID_WALL, tag_xmax = FACE_OPEN,
            tag_ymin = FACE_PERIODIC, tag_ymax = FACE_PERIODIC,
            tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC,
        )
        for backend in m4c_backends()
            st_p = EulerState(backend, n_pis)
            st_p_next = EulerState(backend, n_pis)
            initialize_uniform_state!(st_p, eos, 1.1, u_piston, 0.0, 0.0, 1.8)
            dt_p = 0.05
            sdf_p1 = plane_sdf_from_point_normal(0.18 + u_piston * dt_p, 0.0, 0.0, -1.0, 0.0, 0.0)
            vx_p = [u_piston + 0.15 * sin(2pi * py0_h[i]) for i in 1:n_pis]
            vy_p = [0.20 * cos(2pi * px0_h[i]) for i in 1:n_pis]
            vz_p = [-0.15 * sin(2pi * pz0_h[i]) for i in 1:n_pis]
            step_p = build_moving_voronoi_step(
                to_device(backend, px0_h),
                to_device(backend, py0_h),
                to_device(backend, pz0_h),
                to_device(backend, vx_p),
                to_device(backend, vy_p),
                to_device(backend, vz_p),
                dt_p,
                domain_piston;
                sdf_start = sdf_p0,
                sdf_end = sdf_p1,
                wall_margin = 0.02,
            )
            cfg_p = ExplicitFVConfig(;
                eos = eos,
                ma_limit = 0.3,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(1.1, u_piston, 0.0, 0.0, 1.8),
                wall_bc = SlipAdiabaticWallBC(),
            )
            advance_explicit_fv_ssprk2!(st_p_next, st_p, step_p, cfg_p)
            synchronize_backend(backend)
            rhoE_p = eos_total_energy(eos, 1.1, u_piston, 0.0, 0.0, 1.8)
            @test Float64(maximum(abs.(st_p_next.rho .- 1.1))) / 1.1 < 1.0e-13
            @test Float64(maximum(abs.(st_p_next.rhou .- 1.1 * u_piston))) < 1.0e-13
            @test Float64(maximum(abs.(st_p_next.rhoE .- rhoE_p))) / rhoE_p < 1.0e-13

            st_c = EulerState(backend, n_box)
            st_c_next = EulerState(backend, n_box)
            initialize_uniform_state!(st_c, eos, 1.4, 0.0, 0.0, 0.0, 2.2)
            vx_c = [0.35 * sin(2pi * cy0_h[i]) * cos(2pi * cz0_h[i]) for i in 1:n_box]
            vy_c = [-0.30 * cos(2pi * cx0_h[i]) * sin(2pi * cz0_h[i]) for i in 1:n_box]
            vz_c = [0.25 * sin(2pi * cx0_h[i]) * sin(2pi * cy0_h[i]) for i in 1:n_box]
            step_c = build_moving_voronoi_step(
                to_device(backend, cx0_h),
                to_device(backend, cy0_h),
                to_device(backend, cz0_h),
                to_device(backend, vx_c),
                to_device(backend, vy_c),
                to_device(backend, vz_c),
                0.08,
                domain_closed;
                wall_margin = 0.02,
            )
            cfg_c = ExplicitFVConfig(; eos = eos, ma_limit = 0.3, limiter = VenkatakrishnanLimiter(0.3), wall_bc = SlipAdiabaticWallBC())
            advance_explicit_fv_ssprk2!(st_c_next, st_c, step_c, cfg_c)
            synchronize_backend(backend)
            rhoE_c = eos_total_energy(eos, 1.4, 0.0, 0.0, 0.0, 2.2)
            @test Float64(maximum(abs.(st_c_next.rho .- 1.4))) / 1.4 < 1.0e-13
            @test Float64(maximum(abs.(st_c_next.rhou))) < 1.0e-13
            @test Float64(maximum(abs.(st_c_next.rhoE .- rhoE_c))) / rhoE_c < 1.0e-13
        end
    end

    @testset "Gate 2: Exact global conservation (< 1e-13) on periodic and closed moving 3D domains with flips" begin
        eos_visc = IdealGasEOS(; gamma = 1.4, R_gas = 1.0, mu = 1.0e-3, Pr = 0.72)
        domain_per = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        gx0_h, gy0_h, gz0_h = m4c_grid_generators(4, 4, 4, domain_per; jitter = 0.18, seed = 5201)
        n = length(gx0_h)

        cpu_final_rho = nothing

        for backend in m4c_backends()
            gx = to_device(backend, copy(gx0_h))
            gy = to_device(backend, copy(gy0_h))
            gz = to_device(backend, copy(gz0_h))

            rho_init = [1.0 + 0.25 * sin(2pi * gx0_h[i]) * cos(2pi * gy0_h[i]) for i in 1:n]
            u_init = [0.35 + 0.20 * sin(2pi * gy0_h[i]) for i in 1:n]
            v_init = [-0.20 + 0.18 * cos(2pi * gz0_h[i]) for i in 1:n]
            w_init = [0.15 - 0.12 * sin(2pi * gx0_h[i]) for i in 1:n]
            p_init = [1.5 + 0.30 * cos(2pi * gx0_h[i]) * cos(2pi * gz0_h[i]) for i in 1:n]

            state = EulerState(backend, n)
            state_next = EulerState(backend, n)
            set_primitive_state!(
                state, eos_visc,
                to_device(backend, rho_init),
                to_device(backend, u_init),
                to_device(backend, v_init),
                to_device(backend, w_init),
                to_device(backend, p_init),
            )

            cfg = ExplicitFVConfig(; eos = eos_visc, ma_limit = 0.3, limiter = VenkatakrishnanLimiter(0.3))
            ws_fv = ExplicitFVWorkspace(backend, n, 12 * n)

            dt = 0.04
            totals_init = nothing
            total_flips = 0
            vol_last = nothing

            for s in 1:4
                gxh = to_host(gx)
                gyh = to_host(gy)
                gzh = to_host(gz)
                vx_h = [0.9 * sin(2pi * gyh[i]) for i in 1:n]
                vy_h = [0.9 * cos(2pi * gzh[i]) for i in 1:n]
                vz_h = [-0.8 * sin(2pi * gxh[i]) for i in 1:n]
                step = build_moving_voronoi_step(
                    gx, gy, gz,
                    to_device(backend, vx_h),
                    to_device(backend, vy_h),
                    to_device(backend, vz_h),
                    dt,
                    domain_per,
                )
                if s == 1
                    totals_init = compute_conserved_totals(state, step.vol_start)
                end
                total_flips += Int(step.topology_stats.n_flipped_faces)
                advance_explicit_fv_ssprk2!(state_next, state, step, cfg; workspace = ws_fv, t = (s - 1) * dt)
                copy_state!(state, state_next)
                gx = step.gen_x_end
                gy = step.gen_y_end
                gz = step.gen_z_end
                vol_last = step.vol_end
            end
            synchronize_backend(backend)
            totals_end = compute_conserved_totals(state, vol_last)

            @test total_flips > 0
            @test abs(totals_end.mass - totals_init.mass) / totals_init.mass < 1.0e-13
            @test abs(totals_end.mom_x - totals_init.mom_x) / max(abs(totals_init.mom_x), 1.0) < 1.0e-13
            @test abs(totals_end.mom_y - totals_init.mom_y) / max(abs(totals_init.mom_y), 1.0) < 1.0e-13
            @test abs(totals_end.mom_z - totals_init.mom_z) / max(abs(totals_init.mom_z), 1.0) < 1.0e-13
            @test abs(totals_end.energy - totals_init.energy) / totals_init.energy < 1.0e-13

            if backend isa CPU
                cpu_final_rho = to_host(state.rho)
            else
                @test maximum(abs.(to_host(state.rho) .- cpu_final_rho)) < 1.0e-12
            end
        end

        domain_closed = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        bx0_h, by0_h, bz0_h = m4c_grid_generators(4, 4, 4, domain_closed; jitter = 0.16, seed = 5202)
        eos_inv = IdealGasEOS(; gamma = 1.4, mu = 0.0)
        for backend in m4c_backends()
            rho_b = [1.0 + 0.5 * exp(-20.0 * ((bx0_h[i] - 0.5)^2 + (by0_h[i] - 0.5)^2 + (bz0_h[i] - 0.5)^2)) for i in 1:n]
            p_b = [1.0 + 2.0 * exp(-20.0 * ((bx0_h[i] - 0.5)^2 + (by0_h[i] - 0.5)^2 + (bz0_h[i] - 0.5)^2)) for i in 1:n]
            z_b = zeros(n)
            state = EulerState(backend, n)
            state_next = EulerState(backend, n)
            set_primitive_state!(
                state, eos_inv,
                to_device(backend, rho_b),
                to_device(backend, z_b),
                to_device(backend, z_b),
                to_device(backend, z_b),
                to_device(backend, p_b),
            )
            vx_b = [0.45 * sin(2pi * by0_h[i]) for i in 1:n]
            vy_b = [-0.40 * sin(2pi * bz0_h[i]) for i in 1:n]
            vz_b = [0.35 * sin(2pi * bx0_h[i]) for i in 1:n]
            step = build_moving_voronoi_step(
                to_device(backend, bx0_h),
                to_device(backend, by0_h),
                to_device(backend, bz0_h),
                to_device(backend, vx_b),
                to_device(backend, vy_b),
                to_device(backend, vz_b),
                0.03,
                domain_closed;
                wall_margin = 0.02,
            )
            tot0 = compute_conserved_totals(state, step.vol_start)
            cfg_b = ExplicitFVConfig(; eos = eos_inv, ma_limit = 0.3, limiter = BarthJespersenLimiter(), wall_bc = SlipAdiabaticWallBC())
            advance_explicit_fv_ssprk2!(state_next, state, step, cfg_b)
            synchronize_backend(backend)
            tot1 = compute_conserved_totals(state_next, step.vol_end)
            @test abs(tot1.mass - tot0.mass) / tot0.mass < 1.0e-13
            @test abs(tot1.energy - tot0.energy) / tot0.energy < 1.0e-13
        end
    end

    @testset "Gate 3: Extruded-3D Sod shock tube matches analytical Riemann solution monotonically" begin
        eos = IdealGasEOS(; gamma = 1.4, mu = 0.0)
        nx = 100
        domain = extruded_slab_domain(
            0.0, 1.0,
            0.0, 0.02,
            0.0, 0.02;
            x_tag = FACE_SOLID_WALL,
        )
        gx_h, gy_h, gz_h = m4c_grid_generators(nx, 1, 1, domain; jitter = 0.0, seed = 5301)

        cpu_rho_sod = nothing
        t_end = 0.2

        for backend in m4c_backends()
            step0 = build_static_voronoi_step(
                to_device(backend, gx_h),
                to_device(backend, gy_h),
                to_device(backend, gz_h),
                1.0e-3,
                domain,
            )
            cx_h = to_host(step0.centroid_x_mid)
            rho_init = [x < 0.5 ? 1.0 : 0.125 for x in cx_h]
            u_init = zeros(nx)
            p_init = [x < 0.5 ? 1.0 : 0.1 for x in cx_h]

            state = EulerState(backend, nx)
            state_next = EulerState(backend, nx)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_init),
                to_device(backend, u_init),
                to_device(backend, u_init),
                to_device(backend, u_init),
                to_device(backend, p_init),
            )
            tot0 = compute_conserved_totals(state, step0.vol_start)

            cfg = ExplicitFVConfig(;
                eos = eos,
                ma_limit = 0.3,
                limiter = BarthJespersenLimiter(),
                wall_bc = SlipAdiabaticWallBC(),
            )
            ws_fv = ExplicitFVWorkspace(backend, nx, Int(step0.graph_mid.n_faces))

            t = 0.0
            while t < t_end - 1.0e-12
                conserved_to_primitive!(ws_fv.prim, state, eos)
                dt_cfl = compute_explicit_dt(ws_fv.prim, eos, step0.graph_mid, step0.vol_mid, step0.face_dist; cfl = 0.45)
                dt = min(dt_cfl, t_end - t)
                advance_explicit_fv_ssprk2!(state_next, state, with_dt(step0, dt), cfg; workspace = ws_fv, t = t)
                copy_state!(state, state_next)
                t += dt
            end
            conserved_to_primitive!(ws_fv.prim, state, eos)
            synchronize_backend(backend)

            tot1 = compute_conserved_totals(state, step0.vol_end)
            @test abs(tot1.mass - tot0.mass) / tot0.mass < 1.0e-13
            @test abs(tot1.energy - tot0.energy) / tot0.energy < 1.0e-13

            rho_num = to_host(ws_fv.prim.rho)
            u_num = to_host(ws_fv.prim.u)
            v_num = to_host(ws_fv.prim.v)
            w_num = to_host(ws_fv.prim.w)
            p_num = to_host(ws_fv.prim.p)
            vol_h = to_host(step0.vol_mid)
            vol_tot = sum(vol_h)

            rho_ex = Float64[]
            u_ex = Float64[]
            p_ex = Float64[]
            for x in cx_h
                r, u, p = m4c_exact_sod_solution(x, t_end)
                push!(rho_ex, r)
                push!(u_ex, u)
                push!(p_ex, p)
            end

            l1_rho = sum(vol_h .* abs.(rho_num .- rho_ex)) / vol_tot
            l1_u = sum(vol_h .* abs.(u_num .- u_ex)) / vol_tot
            l1_p = sum(vol_h .* abs.(p_num .- p_ex)) / vol_tot

            @test l1_rho < 0.02
            @test l1_u < 0.03
            @test l1_p < 0.02
            @test maximum(abs.(v_num)) < 1.0e-13
            @test maximum(abs.(w_num)) < 1.0e-13
            @test minimum(rho_num) >= 0.124
            @test maximum(rho_num) <= 1.005
            @test minimum(p_num) >= 0.099
            @test maximum(p_num) <= 1.005

            shock_idx = findlast(i -> p_num[i] > 0.2, 1:nx)
            @test shock_idx !== nothing
            @test abs(cx_h[shock_idx] - (0.5 + 1.75216 * t_end)) < 0.03

            if backend isa CPU
                cpu_rho_sod = rho_num
            else
                @test maximum(abs.(rho_num .- cpu_rho_sod)) < 1.0e-12
            end
        end

        nx_mov = 60
        gx_m, gy_m, gz_m = m4c_grid_generators(nx_mov, 1, 1, domain; jitter = 0.0, seed = 5302)
        for backend in m4c_backends()
            gx = to_device(backend, copy(gx_m))
            gy = to_device(backend, copy(gy_m))
            gz = to_device(backend, copy(gz_m))
            rho_m = [x < 0.5 ? 1.0 : 0.125 for x in gx_m]
            u_m = zeros(nx_mov)
            p_m = [x < 0.5 ? 1.0 : 0.1 for x in gx_m]
            state = EulerState(backend, nx_mov)
            state_next = EulerState(backend, nx_mov)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_m),
                to_device(backend, u_m),
                to_device(backend, u_m),
                to_device(backend, u_m),
                to_device(backend, p_m),
            )
            cfg_m = ExplicitFVConfig(; eos = eos, ma_limit = 0.3, limiter = BarthJespersenLimiter(), wall_bc = SlipAdiabaticWallBC())
            ws_fv = ExplicitFVWorkspace(backend, nx_mov, 8 * nx_mov)

            t_m = 0.0
            t_m_end = 0.08
            dt_m = 0.004
            n_steps = round(Int, t_m_end / dt_m)
            cx_final = nothing
            vol_final = nothing
            tot0_m = nothing
            for s in 1:n_steps
                conserved_to_primitive!(ws_fv.prim, state, eos)
                synchronize_backend(backend)
                u_h = to_host(ws_fv.prim.u)
                gxh = to_host(gx)
                vx_gen = [0.5 * u_h[i] * clamp(min(gxh[i], 1.0 - gxh[i]) / 0.1, 0.0, 1.0) for i in 1:nx_mov]
                step = build_moving_voronoi_step(
                    gx, gy, gz,
                    to_device(backend, vx_gen),
                    zeros_device(backend, Float64, nx_mov),
                    zeros_device(backend, Float64, nx_mov),
                    dt_m,
                    domain;
                    wall_margin = 0.004,
                )
                if s == 1
                    tot0_m = compute_conserved_totals(state, step.vol_start)
                end
                advance_explicit_fv_ssprk2!(state_next, state, step, cfg_m; workspace = ws_fv, t = t_m)
                copy_state!(state, state_next)
                gx = step.gen_x_end
                gy = step.gen_y_end
                gz = step.gen_z_end
                cx_final = to_host(step.gen_x_end)
                vol_final = step.vol_end
                t_m += dt_m
            end
            conserved_to_primitive!(ws_fv.prim, state, eos)
            synchronize_backend(backend)
            tot1_m = compute_conserved_totals(state, vol_final)
            @test abs(tot1_m.mass - tot0_m.mass) / tot0_m.mass < 1.0e-13
            @test abs(tot1_m.energy - tot0_m.energy) / tot0_m.energy < 1.0e-13
            rho_num_m = to_host(ws_fv.prim.rho)
            p_num_m = to_host(ws_fv.prim.p)
            @test minimum(rho_num_m) >= 0.124
            @test maximum(rho_num_m) <= 1.005
            @test minimum(p_num_m) >= 0.099
            @test maximum(p_num_m) <= 1.005
            vol_h_m = to_host(vol_final)
            rho_ex_m = [m4c_exact_sod_solution(x, t_m)[1] for x in cx_final]
            l1_rho_m = sum(vol_h_m .* abs.(rho_num_m .- rho_ex_m)) / sum(vol_h_m)
            @test l1_rho_m < 0.025
        end
    end

    @testset "Gate 4: 3D Sedov-Taylor point blast preserves spherical symmetry and analytical shock radius" begin
        eos = IdealGasEOS(; gamma = 1.4, mu = 0.0)
        n1d = 21
        domain = closed_box_domain(-0.5, 0.5, -0.5, 0.5, -0.5, 0.5)
        gx_h, gy_h, gz_h = m4c_grid_generators(n1d, n1d, n1d, domain; jitter = 0.0, seed = 5401)
        n_cells = length(gx_h)
        h = 1.0 / n1d
        E0 = 1.0
        rho0 = 1.0
        p_bg = 1.0e-5
        t_end = 0.055
        beta_sedov_3d = 1.15167
        R_exact = beta_sedov_3d * (E0 * t_end^2 / rho0)^0.2

        cpu_rho_sedov = nothing

        for backend in m4c_backends()
            step0 = build_static_voronoi_step(
                to_device(backend, gx_h),
                to_device(backend, gy_h),
                to_device(backend, gz_h),
                1.0e-4,
                domain,
            )
            cx = to_host(step0.centroid_x_mid)
            cy = to_host(step0.centroid_y_mid)
            cz = to_host(step0.centroid_z_mid)
            vol_h = to_host(step0.vol_mid)

            r_cell = sqrt.(cx .^ 2 .+ cy .^ 2 .+ cz .^ 2)
            r0 = 1.0 * h
            weights = [exp(-(r / r0)^2) for r in r_cell]
            e_norm = E0 / sum(vol_h .* weights)
            p_init = [p_bg + (eos.gamma - 1.0) * e_norm * weights[i] for i in 1:n_cells]
            rho_init = fill(rho0, n_cells)
            z_init = zeros(n_cells)

            state = EulerState(backend, n_cells)
            state_next = EulerState(backend, n_cells)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_init),
                to_device(backend, z_init),
                to_device(backend, z_init),
                to_device(backend, z_init),
                to_device(backend, p_init),
            )
            tot0 = compute_conserved_totals(state, step0.vol_start)

            cfg = ExplicitFVConfig(;
                eos = eos,
                ma_limit = 0.3,
                limiter = BarthJespersenLimiter(),
                wall_bc = SlipAdiabaticWallBC(),
            )
            ws_fv = ExplicitFVWorkspace(backend, n_cells, Int(step0.graph_mid.n_faces))

            t = 0.0
            while t < t_end - 1.0e-12
                conserved_to_primitive!(ws_fv.prim, state, eos)
                dt_cfl = compute_explicit_dt(ws_fv.prim, eos, step0.graph_mid, step0.vol_mid, step0.face_dist; cfl = 0.35)
                dt = min(dt_cfl, t_end - t)
                advance_explicit_fv_ssprk2!(state_next, state, with_dt(step0, dt), cfg; workspace = ws_fv, t = t)
                copy_state!(state, state_next)
                t += dt
            end
            conserved_to_primitive!(ws_fv.prim, state, eos)
            synchronize_backend(backend)

            tot1 = compute_conserved_totals(state, step0.vol_end)
            @test abs(tot1.mass - tot0.mass) / tot0.mass < 1.0e-13
            @test abs(tot1.energy - tot0.energy) / tot0.energy < 1.0e-13
            @test abs(tot1.mom_x) < 1.0e-12
            @test abs(tot1.mom_y) < 1.0e-12
            @test abs(tot1.mom_z) < 1.0e-12

            rho_num = to_host(ws_fv.prim.rho)
            p_num = to_host(ws_fv.prim.p)
            @test minimum(rho_num) > 0.0
            @test minimum(p_num) > 0.0

            rho_max = maximum(rho_num)
            @test rho_max > 2.2
            peak_mask = rho_num .>= 0.85 * rho_max
            r_peaks = r_cell[peak_mask]
            r_mean = sum(r_peaks) / length(r_peaks)
            r_std = sqrt(sum((r_peaks .- r_mean) .^ 2) / length(r_peaks))
            @test abs(r_mean - R_exact) < 1.2 * h
            @test r_std / r_mean < 0.08

            mid = (n1d + 1) ÷ 2
            lin_idx(i, j, k) = (k - 1) * n1d * n1d + (j - 1) * n1d + i
            axis_x = [rho_num[lin_idx(i, mid, mid)] for i in 1:n1d]
            axis_y = [rho_num[lin_idx(mid, i, mid)] for i in 1:n1d]
            axis_z = [rho_num[lin_idx(mid, mid, i)] for i in 1:n1d]
            @test maximum(abs.(axis_x .- axis_y)) < 1.0e-12
            @test maximum(abs.(axis_x .- axis_z)) < 1.0e-12
            @test maximum(abs.(axis_x .- reverse(axis_x))) < 1.0e-12

            if backend isa CPU
                cpu_rho_sedov = rho_num
            else
                @test maximum(abs.(rho_num .- cpu_rho_sedov)) < 1.0e-12
            end
        end
    end
end
