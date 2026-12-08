using Test
using LinearAlgebra
using Random
using CUDA
using KernelAbstractions
using Typhoon

function m5c_test_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function m5c_lattice_generators(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.0, seed::Int = 601)
    rng = MersenneTwister(seed)
    lx, ly, lz = domain_lengths(domain)
    hx = lx / nx
    hy = ly / ny
    hz = lz / nz
    n = nx * ny * nz
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    idx = 0
    for k in 1:nz, j in 1:ny, i in 1:nx
        idx += 1
        x = domain.xmin + (i - 0.5 + jitter * (2.0 * rand(rng) - 1.0)) * hx
        y = domain.ymin + (j - 0.5 + jitter * (2.0 * rand(rng) - 1.0)) * hy
        z = domain.zmin + (k - 0.5 + jitter * (2.0 * rand(rng) - 1.0)) * hz
        gx[idx] = clamp(x, domain.xmin + 1.0e-6 * hx, domain.xmax - 1.0e-6 * hx)
        gy[idx] = clamp(y, domain.ymin + 1.0e-6 * hy, domain.ymax - 1.0e-6 * hy)
        gz[idx] = clamp(z, domain.zmin + 1.0e-6 * hz, domain.zmax - 1.0e-6 * hz)
    end
    return gx, gy, gz
end

function m5c_compute_kinetic_energy(state::EulerState, vol::AbstractVector{Float64})
    rho = to_host(state.rho)
    rhou = to_host(state.rhou)
    rhov = to_host(state.rhov)
    rhow = to_host(state.rhow)
    v = to_host(vol)
    ke = 0.0
    vtot = 0.0
    @inbounds for i in eachindex(rho)
        ke += 0.5 * (rhou[i]^2 + rhov[i]^2 + rhow[i]^2) / rho[i] * v[i]
        vtot += v[i]
    end
    return ke / vtot
end

function m5c_discrete_divergence_l2(state::EulerState, step::MovingVoronoiStep)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    rho = to_host(state.rho)
    u = to_host(state.rhou) ./ rho
    v = to_host(state.rhov) ./ rho
    w = to_host(state.rhow) ./ rho
    vol = to_host(step.vol_end)

    offsets = to_host(graph.cell_face_offsets)
    fids = to_host(graph.cell_face_ids)
    fsgn = to_host(graph.cell_face_sign)
    fo = to_host(graph.face_owner)
    fn = to_host(graph.face_neighbor)
    ftag = to_host(graph.face_tag)
    farea = to_host(graph.face_area)
    fnx = to_host(graph.face_nx)
    fny = to_host(graph.face_ny)
    fnz = to_host(graph.face_nz)

    div_sq_sum = 0.0
    vtot = 0.0
    @inbounds for c in 1:n_cells
        s = Int(offsets[c])
        e = Int(offsets[c + 1]) - 1
        flux_sum = 0.0
        for idx in s:e
            f = Int(fids[idx])
            o = Int(fo[f])
            nb = Int(fn[f])
            tag = ftag[f]
            if tag == FACE_PERIODIC && o == nb
                continue
            end
            sgn = Float64(fsgn[idx])
            uf = 0.5 * (u[o] + u[nb])
            vf = 0.5 * (v[o] + v[nb])
            wf = 0.5 * (w[o] + w[nb])
            flux_sum += sgn * (uf * fnx[f] + vf * fny[f] + wf * fnz[f]) * farea[f]
        end
        div_c = flux_sum / vol[c]
        div_sq_sum += div_c * div_c * vol[c]
        vtot += vol[c]
    end
    return sqrt(div_sq_sum / vtot)
end

function m5c_graded_cylinder_generators(
    domain::DomainBounds,
    cyl::CylinderObstacleSDF;
    nx_bg::Int = 36,
    ny_bg::Int = 32,
)
    lx, ly, _ = domain_lengths(domain)
    hx = lx / nx_bg
    hy = ly / ny_bg
    zc = 0.5 * (domain.zmin + domain.zmax)
    R = cyl.radius

    gx = Float64[]
    gy = Float64[]
    gz = Float64[]

    for j in 1:ny_bg, i in 1:nx_bg
        x = domain.xmin + (i - 0.5) * hx
        y = domain.ymin + (j - 0.5) * hy
        r = hypot(x - cyl.cx, y - cyl.cy)
        ang = abs(atan(y - cyl.cy, -(x - cyl.cx)))
        in_nose_pocket = (r < R + 0.036) && (ang < 0.38)
        if r > R + 0.012 && !in_nose_pocket
            push!(gx, x)
            push!(gy, y)
            push!(gz, zc)
        end
    end

    nose_layers = (
        (R + 0.0015, 13, 0.21),
        (R + 0.0040, 13, 0.22),
        (R + 0.0080, 11, 0.24),
        (R + 0.0145, 11, 0.26),
    )
    for (rr, nc, half_ang) in nose_layers
        for m in 0:(nc - 1)
            ang = pi - half_ang + (2.0 * half_ang) * (m / max(nc - 1, 1))
            x = cyl.cx + rr * cos(ang)
            y = cyl.cy + rr * sin(ang)
            if point_inside_domain_and_sdf(domain, cyl, x, y, zc)
                push!(gx, x)
                push!(gy, y)
                push!(gz, zc)
            end
        end
    end
    return gx, gy, gz
end

function m5c_stretched_tgv_generators(n1d::Int, domain::DomainBounds; alpha::Float64 = 0.37)
    n = n1d * n1d * n1d
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    xy_coords = [2.0 * pi * (i - 0.5) / n1d for i in 1:n1d]
    z_coords = [let xi = 2.0 * pi * (k - 0.5) / n1d; xi + alpha * sin(2.0 * xi) end for k in 1:n1d]
    idx = 0
    for k in 1:n1d, j in 1:n1d, i in 1:n1d
        idx += 1
        gx[idx] = xy_coords[i]
        gy[idx] = xy_coords[j]
        gz[idx] = z_coords[k]
    end
    return gx, gy, gz
end

function m5c_face_flux_divergence_l2(state_next::EulerState, state_prev::EulerState, vol::AbstractVector{Float64}, dt::Float64, rho0::Float64)
    r1 = to_host(state_next.rho)
    r0 = to_host(state_prev.rho)
    v = to_host(vol)
    acc = 0.0
    vtot = 0.0
    @inbounds for i in eachindex(r1)
        d = -(r1[i] - r0[i]) / (rho0 * dt)
        acc += d * d * v[i]
        vtot += v[i]
    end
    return sqrt(acc / vtot)
end

@testset "M5 IMEX Helmholtz credibility gates" begin
    for backend in m5c_test_backends()
        bname = backend isa CPU ? "CPU" : "CUDA"

        @testset "Gate 1: Uniform moving free-stream (b_lin == 0 => dp == 0) [$bname]" begin
            domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            gx_h, gy_h, gz_h = m5c_lattice_generators(6, 6, 6, domain; jitter = 0.1, seed = 611)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)
            n = length(gx_h)

            eos = IdealGasEOS(gamma = 1.4, mu = 1.0e-3)
            rho0, u0, v0, w0, p0 = 1.2, 0.4, -0.25, 0.15, 200.0
            c0 = eos_sound_speed(eos, rho0, p0)
            rhoE0 = eos_total_energy(eos, rho0, u0, v0, w0, p0)
            fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter())
            imex_cfg = IMEXConfig(fv_cfg; picard_iters = 1, pcg_rtol = 1.0e-12, pcg_atol = 1.0e-14)

            state = EulerState(backend, n)
            state_next = EulerState(backend, n)
            initialize_uniform_state!(state, eos, rho0, u0, v0, w0, p0)

            dt = 0.15
            max_b_rel = 0.0
            max_dp = 0.0
            min_max_theta = 1.0
            ws_fs = IMEXWorkspace(backend, n, 1)
            for s in 1:4
                ghx = to_host(gx)
                ghy = to_host(gy)
                ghz = to_host(gz)
                phase = 0.4 * s
                vx = to_device(backend, [0.35 * sin(2.0 * pi * ghy[i] + phase) for i in 1:n])
                vy = to_device(backend, [0.35 * cos(2.0 * pi * ghz[i] - phase) for i in 1:n])
                vz = to_device(backend, [0.35 * sin(2.0 * pi * ghx[i] + 0.5 * phase) for i in 1:n])
                step = build_moving_voronoi_step(gx, gy, gz, vx, vy, vz, dt, domain)
                res = advance_imex_step!(state_next, state, step, imex_cfg; workspace = ws_fs)
                diag_scale = p0 * sqrt(max(0.0, Float64(dot(ws_fs.helmholtz_diag, ws_fs.helmholtz_diag))))
                max_b_rel = max(max_b_rel, res.b_lin_norm / max(diag_scale, 1.0))
                max_dp = max(max_dp, res.delta_p_max)
                min_max_theta = min(min_max_theta, res.max_theta)
                copy_state!(state, state_next)
                copyto!(gx, step.gen_x_end)
                copyto!(gy, step.gen_y_end)
                copyto!(gz, step.gen_z_end)
            end
            synchronize_backend(backend)
            @test min_max_theta > 0.99
            @test max_b_rel < 1.0e-12
            @test max_dp / p0 < 1.0e-12
            @test maximum(abs.(to_host(state.rho) .- rho0)) / rho0 < 1.0e-12
            @test maximum(abs.(to_host(state.rhou) .- rho0 * u0)) / (rho0 * c0) < 1.0e-12
            @test maximum(abs.(to_host(state.rhoE) .- rhoE0)) / rhoE0 < 1.0e-12

            dom_open = DomainBounds(0.0, 1.0, 0.0, 1.0, 0.0, 1.0;
                tag_xmin = FACE_OPEN, tag_xmax = FACE_OPEN,
                tag_ymin = FACE_OPEN, tag_ymax = FACE_OPEN,
                tag_zmin = FACE_OPEN, tag_zmax = FACE_OPEN)
            sdf0 = SphereObstacleSDF(0.45, 0.5, 0.5, 0.16)
            sdf1 = SphereObstacleSDF(0.52, 0.5, 0.5, 0.17)
            gx0_all, gy0_all, gz0_all = m5c_lattice_generators(6, 6, 6, dom_open; jitter = 0.08, seed = 612)
            keep = [point_inside_domain_and_sdf(dom_open, sdf0, gx0_all[i], gy0_all[i], gz0_all[i]) &&
                    eval_sdf(sdf0, gx0_all[i], gy0_all[i], gz0_all[i])[1] > 0.03 &&
                    eval_sdf(sdf1, gx0_all[i], gy0_all[i], gz0_all[i])[1] > 0.03 for i in eachindex(gx0_all)]
            gx_s = to_device(backend, gx0_all[keep])
            gy_s = to_device(backend, gy0_all[keep])
            gz_s = to_device(backend, gz0_all[keep])
            ns = length(gx_s)
            vx_s = zeros_device(backend, Float64, ns)
            vy_s = zeros_device(backend, Float64, ns)
            vz_s = zeros_device(backend, Float64, ns)

            step_s = build_moving_voronoi_step(
                gx_s, gy_s, gz_s, vx_s, vy_s, vz_s, 0.15, dom_open;
                sdf_start = sdf0, sdf_end = sdf1, mirror_band = 0.2,
            )
            fv_s = ExplicitFVConfig(
                eos = eos,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(rho0, u0, v0, w0, p0),
                wall_bc = CharacteristicWallBC(rho0, u0, v0, w0, p0),
            )
            imex_s = IMEXConfig(fv_s; picard_iters = 0, pcg_rtol = 1.0e-12, pcg_atol = 1.0e-14)
            st_s = EulerState(backend, ns)
            st_s_next = EulerState(backend, ns)
            initialize_uniform_state!(st_s, eos, rho0, u0, v0, w0, p0)
            res_s = advance_imex_step!(st_s_next, st_s, step_s, imex_s)
            synchronize_backend(backend)
            @test res_s.max_theta > 0.99
            @test res_s.b_lin_norm < 1.0e-9
            @test res_s.delta_p_max < 1.0e-11
            @test maximum(abs.(to_host(st_s_next.rho) .- rho0)) / rho0 < 1.0e-12
            @test maximum(abs.(to_host(st_s_next.rhoE) .- rhoE0)) / rhoE0 < 1.0e-12
        end

        @testset "Gate 2: 3D Taylor-Green Vortex at Ma = 0.05, CFL_a > 20 [$bname]" begin
            domain = periodic_box_domain(0.0, 2.0 * pi, 0.0, 2.0 * pi, 0.0, 2.0 * pi)
            nx_tgv = 16
            gx_h, gy_h, gz_h = m5c_stretched_tgv_generators(nx_tgv, domain; alpha = 0.40)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)
            n = length(gx_h)

            Ma = 0.05
            Re = 120.0
            rho0 = 1.0
            V0 = 1.0
            gamma = 1.4
            eos = IdealGasEOS(gamma = gamma, mu = rho0 * V0 / Re, Pr = 0.72)

            fv_cfg = ExplicitFVConfig(eos = eos, limiter = UnlimitedLimiter(), ma_limit = 0.3)
            imex_cfg = IMEXConfig(fv_cfg; picard_iters = 0, pcg_rtol = 1.0e-10, pcg_atol = 1.0e-14, cfl_conv = 0.45)

            step_base = build_static_voronoi_step(gx, gy, gz, 0.09, domain)
            cx_h = to_host(step_base.centroid_x_mid)
            cy_h = to_host(step_base.centroid_y_mid)
            cz_h = to_host(step_base.centroid_z_mid)

            function init_tgv!(st::EulerState, ma_val::Float64)
                c_val = V0 / ma_val
                p_val = rho0 * c_val * c_val / gamma
                u_init = [V0 * sin(cx_h[i]) * cos(cy_h[i]) * cos(cz_h[i]) for i in 1:n]
                v_init = [-V0 * cos(cx_h[i]) * sin(cy_h[i]) * cos(cz_h[i]) for i in 1:n]
                w_init = zeros(n)
                p_init = [p_val + (rho0 * V0 * V0 / 16.0) * (cos(2.0 * cx_h[i]) + cos(2.0 * cy_h[i])) * (cos(2.0 * cz_h[i]) + 2.0) for i in 1:n]
                set_primitive_state!(
                    st, eos,
                    to_device(backend, fill(rho0, n)),
                    to_device(backend, u_init),
                    to_device(backend, v_init),
                    to_device(backend, w_init),
                    to_device(backend, p_init),
                )
            end

            state = EulerState(backend, n)
            state_next = EulerState(backend, n)
            init_tgv!(state, Ma)
            ws = IMEXWorkspace(backend, n, Int(step_base.graph_mid.n_faces))

            dt_run = 0.09
            step_run = with_dt(step_base, dt_run)

            tot0 = compute_conserved_totals(state, step_run.vol_start)
            ke_prev = m5c_compute_kinetic_energy(state, step_run.vol_start)
            peak_diss_imex = 0.0
            max_cfl_a_seen = 0.0
            max_pcg_iters = Int32(0)
            t_cur = 0.0
            n_steps = 36
            for _ in 1:n_steps
                res = advance_imex_rk2!(state_next, state, step_run, imex_cfg; workspace = ws, t = t_cur)
                @test res.pcg_result.converged
                max_cfl_a_seen = max(max_cfl_a_seen, res.max_cfl_a)
                max_pcg_iters = max(max_pcg_iters, res.total_pcg_iters)
                ke_now = m5c_compute_kinetic_energy(state_next, step_run.vol_end)
                diss = -(ke_now - ke_prev) / dt_run
                peak_diss_imex = max(peak_diss_imex, diss)
                ke_prev = ke_now
                copy_state!(state, state_next)
                t_cur += dt_run
            end
            tot1 = compute_conserved_totals(state, step_run.vol_end)

            @test max_cfl_a_seen > 20.0
            @test max_pcg_iters < Int32(250)
            @test abs(tot1.mass - tot0.mass) / abs(tot0.mass) < 1.0e-13
            @test abs(tot1.energy - tot0.energy) / abs(tot0.energy) < 1.0e-13

            dt_fine = dt_run / 3.0
            step_fine = with_dt(step_base, dt_fine)
            init_tgv!(state, Ma)
            ke_prev = m5c_compute_kinetic_energy(state, step_fine.vol_start)
            peak_diss_ref = 0.0
            t_cur = 0.0
            for _ in 1:(3 * n_steps)
                res = advance_imex_rk2!(state_next, state, step_fine, imex_cfg; workspace = ws, t = t_cur)
                @test res.pcg_result.converged
                ke_now = m5c_compute_kinetic_energy(state_next, step_fine.vol_end)
                diss = -(ke_now - ke_prev) / dt_fine
                peak_diss_ref = max(peak_diss_ref, diss)
                ke_prev = ke_now
                copy_state!(state, state_next)
                t_cur += dt_fine
            end
            peak_rel_err = abs(peak_diss_imex - peak_diss_ref) / peak_diss_ref
            @test peak_diss_imex > 0.004 && peak_diss_imex < 0.025
            @test peak_rel_err < 0.02

            function run_tgv_divs(ma_val::Float64)
                init_tgv!(state, ma_val)
                flux_div = 0.0
                for _ in 1:6
                    res = advance_imex_rk2!(state_next, state, step_run, imex_cfg; workspace = ws)
                    @test res.pcg_result.converged
                    flux_div = m5c_face_flux_divergence_l2(state_next, state, step_run.vol_end, dt_run, rho0)
                    copy_state!(state, state_next)
                end
                cell_div = m5c_discrete_divergence_l2(state, step_run)
                return (flux_div, cell_div)
            end

            flux_div_05, cell_div_05 = run_tgv_divs(0.05)
            flux_div_025, _ = run_tgv_divs(0.025)
            @test cell_div_05 < 5.0 * 0.05 * 0.05
            @test flux_div_05 < 0.2 * 0.05 * 0.05
            @test flux_div_025 < 0.2 * 0.025 * 0.025
            @test flux_div_025 < 0.5 * flux_div_05
        end

        @testset "Gate 3: Mach 2.5 blunt-body bow shock + subsonic stagnation zone [$bname]" begin
            domain = DomainBounds(-0.75, 0.75, -0.65, 0.65, 0.0, 0.04;
                tag_xmin = FACE_OPEN, tag_xmax = FACE_OPEN,
                tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_SOLID_WALL,
                tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC)
            R = 0.15
            cyl = CylinderObstacleSDF(0.0, 0.0, 0.02, 0.0, 0.0, 1.0, R)
            gx_h, gy_h, gz_h = m5c_graded_cylinder_generators(domain, cyl; nx_bg = 36, ny_bg = 32)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)
            n = length(gx_h)

            M_inf = 2.5
            gamma = 1.4
            rho_inf = 1.0
            p_inf = 1.0
            c_inf = sqrt(gamma * p_inf / rho_inf)
            u_inf = M_inf * c_inf
            eos = IdealGasEOS(gamma = gamma, mu = 0.0)
            fv_cfg = ExplicitFVConfig(
                eos = eos,
                ma_limit = 0.3,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf),
                wall_bc = SlipAdiabaticWallBC(),
            )
            imex_cfg = IMEXConfig(
                fv_cfg;
                shock_dilation_rings = 1,
                picard_iters = 0,
                pcg_rtol = 1.0e-8,
                pcg_atol = 1.0e-13,
                cfl_conv = 0.42,
                cfl_exp = 0.38,
            )

            step_base = build_static_voronoi_step(gx, gy, gz, 0.005, domain; sdf = cyl, mirror_band = 0.08)
            n_faces = Int(step_base.graph_mid.n_faces)
            ws = IMEXWorkspace(backend, n, n_faces)
            state = EulerState(backend, n)
            state_next = EulerState(backend, n)
            initialize_uniform_state!(state, eos, rho_inf, u_inf, 0.0, 0.0, p_inf)

            t_cur = 0.0
            t_end = 0.65
            n_steps = 0
            max_energy_balance_err = 0.0
            ftag_h = to_host(step_base.graph_mid.face_tag)

            while t_cur < t_end && n_steps < 600
                dt_step = compute_imex_dt(state, step_base, imex_cfg; workspace = ws, t = t_cur, dt_max = 0.02)
                step_cur = with_dt(step_base, dt_step)
                tot_before = compute_conserved_totals(state, step_cur.vol_start)
                res = advance_imex_step!(state_next, state, step_cur, imex_cfg; workspace = ws, t = t_cur)
                @test res.pcg_result.converged
                if n_steps == 0 || t_cur + dt_step >= t_end
                    tot_after = compute_conserved_totals(state_next, step_cur.vol_end)
                    fE_a = to_host(view(ws.fv_ws.flux_rhoE, 1:n_faces))
                    fE_b = to_host(view(ws.corr_rhoE, 1:n_faces))
                    open_flux_E = 0.0
                    @inbounds for f in 1:n_faces
                        if ftag_h[f] == FACE_OPEN
                            open_flux_E += fE_a[f] + fE_b[f]
                        end
                    end
                    bal_err = abs((tot_after.energy - tot_before.energy) + dt_step * open_flux_E) / abs(tot_before.energy)
                    max_energy_balance_err = max(max_energy_balance_err, bal_err)
                end
                copy_state!(state, state_next)
                t_cur += dt_step
                n_steps += 1
            end

            prim = PrimitiveState(backend, n)
            conserved_to_primitive!(prim, state, eos)
            synchronize_backend(backend)

            p_h = to_host(prim.p)
            rho_h = to_host(prim.rho)
            cx_h = to_host(step_base.centroid_x_mid)
            cy_h = to_host(step_base.centroid_y_mid)
            theta_h = to_host(view(ws.theta, 1:n_faces))
            psi_h = to_host(view(ws.psi_shock, 1:n_faces))
            mask_h = to_host(view(ws.face_active_mask, 1:n_faces))

            @test minimum(p_h) > 0.0
            @test minimum(rho_h) > 0.0
            @test maximum(psi_h) > 0.99
            @test count(f -> mask_h[f] > 0.5 && psi_h[f] > 0.9 && theta_h[f] < 1.0e-6, 1:n_faces) >= 8
            @test maximum(theta_h) > 0.5
            @test max_energy_balance_err < 1.0e-13

            p_stag_exact = 8.5254 * p_inf
            nose_idx = findall(i -> abs(cy_h[i]) < 0.04 && cx_h[i] < -R && cx_h[i] > -R - 0.04, 1:n)
            @test !isempty(nose_idx)
            @test minimum(p_h[nose_idx]) > 4.0 * p_inf
            p_stag_num = maximum(p_h[nose_idx])
            @test abs(p_stag_num - p_stag_exact) / p_stag_exact < 0.12

            center_idx = findall(i -> abs(cy_h[i]) < 0.035 && cx_h[i] < -R && cx_h[i] > -0.65, 1:n)
            order = sortperm(cx_h[center_idx])
            center_sorted = center_idx[order]
            p_mid = 0.5 * (p_inf + 7.125 * p_inf)
            shock_pos = NaN
            for k in 1:(length(center_sorted) - 1)
                i1 = center_sorted[k]
                i2 = center_sorted[k + 1]
                if p_h[i1] < p_mid && p_h[i2] >= p_mid
                    frac = (p_mid - p_h[i1]) / max(p_h[i2] - p_h[i1], 1.0e-12)
                    shock_pos = cx_h[i1] + frac * (cx_h[i2] - cx_h[i1])
                    break
                end
            end
            standoff_num = (-R) - shock_pos
            standoff_billig = 0.386 * exp(4.67 / (M_inf * M_inf)) * R
            @test isfinite(standoff_num)
            @test abs(standoff_num - standoff_billig) / R < 0.25
        end
    end
end
