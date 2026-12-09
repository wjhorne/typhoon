using Test
using CUDA
using KernelAbstractions
using LinearAlgebra
using Typhoon

function m7_cred_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function build_channel_voronoi_cloud(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.06)
    lx, ly, lz = domain_lengths(domain)
    dx, dy, dz = lx / nx, ly / ny, lz / nz
    n = nx * ny * nz
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    idx = 0
    for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
        idx += 1
        jx = jitter * dx * sin(1.7 * i + 2.3 * j + 3.1 * k)
        jy = (j == 0 || j == ny - 1) ? 0.0 : (jitter * dy * cos(1.3 * i + 1.9 * j - 2.1 * k))
        jz = jitter * dz * sin(2.1 * i - 1.5 * j + 1.1 * k)
        gx[idx] = domain.xmin + (i + 0.5) * dx + jx
        gy[idx] = domain.ymin + (j + 0.5) * dy + jy
        gz[idx] = domain.zmin + (k + 0.5) * dz + jz
    end
    return gx, gy, gz
end

function run_wmles_channel_benchmark(backend, re_tau_target::Float64)
    delta = 1.0
    lx = 2.0 * delta
    ly = 2.0 * delta
    lz = 1.0 * delta
    domain = DomainBounds(
        0.0, lx, 0.0, ly, 0.0, lz;
        tag_xmin = FACE_PERIODIC, tag_xmax = FACE_PERIODIC,
        tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_SOLID_WALL,
        tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC,
    )

    nx, ny, nz = 6, 10, 4
    gx_h, gy_h, gz_h = build_channel_voronoi_cloud(nx, ny, nz, domain; jitter = 0.05)
    gx = to_device(backend, gx_h)
    gy = to_device(backend, gy_h)
    gz = to_device(backend, gz_h)

    rho0 = 1.0
    u_tau_target = 1.0
    mu = rho0 * u_tau_target * delta / re_tau_target
    kappa_vk = 0.41
    B_log = 5.2
    u_bulk_theory = u_tau_target * (log(re_tau_target) / kappa_vk + B_log - 1.0 / kappa_vk)
    u_center_theory = u_tau_target * (log(re_tau_target) / kappa_vk + B_log)
    c_target = u_center_theory / 0.03
    gamma = 1.4
    p0 = rho0 * c_target^2 / gamma
    eos = IdealGasEOS(gamma = gamma, R_gas = 1.0, mu = mu, Pr = 0.72)

    step0 = build_static_voronoi_step(gx, gy, gz, 1.0e-3, domain)
    n = length(gx)
    cy_h = to_host(step0.centroid_y_mid)
    cx_h = to_host(step0.centroid_x_mid)
    cz_h = to_host(step0.centroid_z_mid)
    vol_h = to_host(step0.vol_mid)

    rho_init = fill(rho0, n)
    u_init = Vector{Float64}(undef, n)
    v_init = Vector{Float64}(undef, n)
    w_init = Vector{Float64}(undef, n)
    p_init = fill(p0, n)
    for i in 1:n
        yw = max(min(cy_h[i], ly - cy_h[i]), 1.0e-6)
        yp = max(rho0 * u_tau_target * yw / mu, 1.0)
        u_mean = 0.98 * u_tau_target * (log(yp) / kappa_vk + B_log)
        pert = 0.02 * u_tau_target * sin(2π * cx_h[i] / lx) * sin(π * cy_h[i] / delta) * cos(2π * cz_h[i] / lz)
        u_init[i] = max(u_mean + pert, 0.1 * u_tau_target)
        v_init[i] = 0.01 * u_tau_target * sin(2π * cx_h[i] / lx) * sin(π * cy_h[i] / ly) * sin(2π * cz_h[i] / lz)
        w_init[i] = 0.01 * u_tau_target * cos(2π * cx_h[i] / lx) * sin(π * cy_h[i] / ly) * cos(2π * cz_h[i] / lz)
    end

    state = EulerState(backend, n)
    state_next = EulerState(backend, n)
    set_primitive_state!(
        state, eos,
        to_device(backend, rho_init), to_device(backend, u_init),
        to_device(backend, v_init), to_device(backend, w_init), to_device(backend, p_init),
    )

    wall_bc = AlgebraicWMLESWallBC(kappa_vk = kappa_vk, B_log = B_log, Pr_t = 0.85, tol = 1.0e-10)
    fv_cfg = ExplicitFVConfig(
        eos = eos,
        limiter = VenkatakrishnanLimiter(),
        wall_bc = wall_bc,
        turbulence = WALESGSModel(Cw = 0.325, Pr_t = 0.85),
    )
    imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-10, pcg_atol = 1.0e-13, pcg_max_iters = 300, cfl_conv = 0.30)
    imex_ws = IMEXWorkspace(backend, n, Int(step0.graph_mid.n_faces))

    dt = compute_imex_dt(state, step0, imex_cfg; workspace = imex_ws)
    step = with_dt(step0, dt)

    wmles_filter = WMLESFilterState(backend, n; T_filter = 5.0 * dt)
    conserved_to_primitive!(imex_ws.fv_ws.prim, state, eos)
    initialize_wmles_filter!(wmles_filter, imex_ws.fv_ws.prim)

    fx_drive = rho0 * u_tau_target^2 / delta
    tot0 = compute_conserved_totals(state, step.vol_mid)
    max_cfl_a = 0.0

    for _ in 1:80
        dt_cur = min(dt, compute_imex_dt(state, step, imex_cfg; workspace = imex_ws))
        step_cur = with_dt(step0, dt_cur)
        res = advance_imex_step!(state_next, state, step_cur, imex_cfg; workspace = imex_ws, wmles_filter = wmles_filter)
        max_cfl_a = max(max_cfl_a, res.max_cfl_a)
        apply_volumetric_body_force!(state_next, fx_drive, 0.0, 0.0, dt_cur)
        conserved_to_primitive!(imex_ws.fv_ws.prim, state_next, eos)
        update_wmles_filter!(wmles_filter, imex_ws.fv_ws.prim, dt_cur)
        copy_state!(state, state_next)
    end
    synchronize_backend(backend)

    tot1 = compute_conserved_totals(state, step.vol_mid)
    tr = integrate_wall_forces_and_torques(step.graph_mid, imex_ws, (0.5 * lx, delta, 0.5 * lz))
    tau_w_meas = tr.force[1] / tr.wall_area
    u_tau_meas = sqrt(max(tau_w_meas / rho0, 0.0))

    conserved_to_primitive!(imex_ws.fv_ws.prim, state, eos)
    synchronize_backend(backend)
    u_h = to_host(imex_ws.fv_ws.prim.u)
    u_bulk_meas = sum(vol_h .* u_h) / sum(vol_h)

    wall_cells = [i for i in 1:n if min(cy_h[i], ly - cy_h[i]) < 0.15 * delta]
    yw_mean = sum(min(cy_h[i], ly - cy_h[i]) for i in wall_cells) / length(wall_cells)
    u_wall_mean = sum(u_h[i] for i in wall_cells) / length(wall_cells)
    y_plus_first = rho0 * u_tau_meas * yw_mean / mu
    u_plus_first = u_wall_mean / u_tau_meas
    u_plus_log = log(y_plus_first) / kappa_vk + B_log

    cf_meas = 2.0 * (u_tau_meas / u_bulk_meas)^2
    cf_log_theory = 2.0 * (u_tau_target / u_bulk_theory)^2
    re_b = rho0 * u_bulk_meas * (2.0 * delta) / mu
    cf_dean = 0.073 * re_b^(-0.25)

    return (
        mass_rel_err = abs(tot1.mass - tot0.mass) / tot0.mass,
        tau_w_rel_err = abs(tau_w_meas - rho0 * u_tau_target^2) / (rho0 * u_tau_target^2),
        u_plus_rel_err = abs(u_plus_first - u_plus_log) / u_plus_log,
        cf_rel_err_log = abs(cf_meas - cf_log_theory) / cf_log_theory,
        cf_meas = cf_meas,
        cf_dean = cf_dean,
        y_plus_first = y_plus_first,
        max_cfl_a = max_cfl_a,
    )
end

@testset "M7 Credibility: WMLES Turbulent Channel (Re_tau=1000, 5200) & 6-DOF Coupling" begin
    @testset "Gate 1: WMLES Turbulent Channel Flow (Re_tau = 1000 & 5200)" begin
        for backend in m7_cred_backends()
            res1000 = run_wmles_channel_benchmark(backend, 1000.0)
            @test res1000.mass_rel_err < 1.0e-12
            @test res1000.y_plus_first > 80.0
            @test res1000.max_cfl_a > 5.0
            @test res1000.tau_w_rel_err < 0.05
            @test res1000.u_plus_rel_err < 0.05
            @test res1000.cf_rel_err_log < 0.05

            res5200 = run_wmles_channel_benchmark(backend, 5200.0)
            @test res5200.mass_rel_err < 1.0e-12
            @test res5200.y_plus_first > 400.0
            @test res5200.max_cfl_a > 5.0
            @test res5200.tau_w_rel_err < 0.05
            @test res5200.u_plus_rel_err < 0.05
            @test res5200.cf_rel_err_log < 0.05
        end
    end

    @testset "Gate 2a: 6-DOF Coupled Pitching & Translating 3D Capsule in Supersonic Flow" begin
        for backend in m7_cred_backends()
            domain = DomainBounds(
                -1.0, 1.4, -0.9, 0.9, -0.9, 0.9;
                tag_xmin = FACE_OPEN, tag_xmax = FACE_OPEN,
                tag_ymin = FACE_OPEN, tag_ymax = FACE_OPEN,
                tag_zmin = FACE_OPEN, tag_zmax = FACE_OPEN,
            )
            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0e-4, Pr = 0.72)
            rho_inf = 1.0
            p_inf = 1.0
            c_inf = eos_sound_speed(eos, rho_inf, p_inf)
            u_inf = 1.8 * c_inf
            open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf)

            inner_cap = CapsuleObstacleSDF(0.16, 0.11)
            q0 = quat_from_axis_angle(0.0, 0.0, 1.0, 0.35)
            rb = RigidBody6DOF(
                mass = 0.35,
                inertia_body = (0.004, 0.012, 0.012),
                pos = (-0.1, 0.0, 0.0),
                vel = (0.0, 0.0, 0.0),
                quat = q0,
                omega_body = (0.0, 0.0, 0.0),
                lock_translation = (false, false, true),
                lock_rotation = (true, true, false),
            )
            sdf_cur = rigid_body_sdf(rb, inner_cap)

            nx, ny, nz = 10, 8, 8
            lx, ly, lz = domain_lengths(domain)
            dx, dy, dz = lx / nx, ly / ny, lz / nz
            gx_v = Float64[]; gy_v = Float64[]; gz_v = Float64[]
            for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
                x = domain.xmin + (i + 0.5) * dx + 0.08 * dx * sin(1.5 * i + 2.1 * j + k)
                y = domain.ymin + (j + 0.5) * dy + 0.08 * dy * cos(1.9 * i - 1.3 * j + k)
                z = domain.zmin + (k + 0.5) * dz + 0.08 * dz * sin(0.8 * i + 1.7 * j - 1.4 * k)
                if eval_sdf(sdf_cur, x, y, z)[1] > 0.04
                    push!(gx_v, x); push!(gy_v, y); push!(gz_v, z)
                end
            end

            gx = to_device(backend, gx_v)
            gy = to_device(backend, gy_v)
            gz = to_device(backend, gz_v)
            n = length(gx)
            state = EulerState(backend, n)
            state_next = EulerState(backend, n)
            initialize_uniform_state!(state, eos, rho_inf, u_inf, 0.0, 0.0, p_inf)

            dt = 0.008
            max_gcl = 0.0
            fx_hist = Float64[]
            tz_hist = Float64[]
            pos_x0 = rb.pos[1]
            qw0 = rb.quat.w

            for step_idx in 1:14
                vx_d = zeros_device(backend, Float64, n)
                vy_d = zeros_device(backend, Float64, n)
                vz_d = zeros_device(backend, Float64, n)
                sdf_start = rigid_body_sdf(rb, inner_cap)

                rb_pred = advance_rigid_body_6dof(
                    rb,
                    isempty(fx_hist) ? (0.0, 0.0, 0.0) : (fx_hist[end], 0.0, 0.0),
                    isempty(tz_hist) ? (0.0, 0.0, 0.0) : (0.0, 0.0, tz_hist[end]),
                    dt,
                )
                sdf_end = rigid_body_sdf(rb_pred, inner_cap)

                step = build_moving_voronoi_step(
                    gx, gy, gz, vx_d, vy_d, vz_d, dt, domain;
                    sdf_start = sdf_start, sdf_end = sdf_end, mirror_band = 0.32,
                )
                gcl = compute_gcl_residuals(step)
                max_gcl = max(max_gcl, gcl.max_abs)

                wall_bc = RigidBodyWallBC(rb, NoSlipAdiabaticWallBC())
                fv_cfg = ExplicitFVConfig(
                    eos = eos,
                    limiter = BarthJespersenLimiter(),
                    open_bc = open_bc,
                    wall_bc = wall_bc,
                    turbulence = WALESGSModel(),
                )
                imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-10)
                imex_ws = IMEXWorkspace(backend, n, Int(step.graph_mid.n_faces))
                res = advance_imex_step!(state_next, state, step, imex_cfg; workspace = imex_ws, t = (step_idx - 1) * dt)
                @test res.pcg_result.converged

                tr = integrate_wall_forces_and_torques(step.graph_mid, imex_ws, rb.pos)
                push!(fx_hist, tr.force[1])
                push!(tz_hist, tr.torque[3])

                rb = advance_rigid_body_6dof(rb, tr.force, tr.torque, dt)
                copyto!(gx, step.gen_x_end)
                copyto!(gy, step.gen_y_end)
                copyto!(gz, step.gen_z_end)
                copy_state!(state, state_next)
            end
            synchronize_backend(backend)

            @test max_gcl < 1.0e-11
            @test all(isfinite, fx_hist) && all(isfinite, tz_hist)
            @test fx_hist[end] > 0.0
            @test rb.pos[1] > pos_x0
            @test maximum(abs.(tz_hist)) > 1.0e-4
            @test abs(rb.quat.w - qw0) > 1.0e-6

            prim = PrimitiveState(backend, n)
            conserved_to_primitive!(prim, state, eos)
            synchronize_backend(backend)
            p_h = to_host(prim.p)
            @test all(>(0.0), p_h) && all(isfinite, p_h)
        end
    end

    @testset "Gate 2b: Close-Contact Dual-Body Separation Force Continuity & GCL" begin
        for backend in m7_cred_backends()
            domain = DomainBounds(
                -1.0, 1.0, -1.0, 1.0, -0.8, 0.8;
                tag_xmin = FACE_OPEN, tag_xmax = FACE_OPEN,
                tag_ymin = FACE_OPEN, tag_ymax = FACE_OPEN,
                tag_zmin = FACE_OPEN, tag_zmax = FACE_OPEN,
            )
            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.0)
            rho_inf = 1.0; p_inf = 1.0
            c_inf = eos_sound_speed(eos, rho_inf, p_inf)
            u_inf = 1.6 * c_inf
            open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf)

            r_sp = 0.16
            y_sep0 = 0.22
            vy_sep = 0.8
            s1_0 = SphereObstacleSDF(0.0,  y_sep0, 0.0, r_sp)
            s2_0 = SphereObstacleSDF(0.0, -y_sep0, 0.0, r_sp)
            sdf0 = CompositeSDF(s1_0, s2_0)

            nx, ny, nz = 9, 9, 7
            lx, ly, lz = domain_lengths(domain)
            dx, dy, dz = lx / nx, ly / ny, lz / nz
            gx_v = Float64[]; gy_v = Float64[]; gz_v = Float64[]
            for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
                x = domain.xmin + (i + 0.5) * dx + 0.07 * dx * sin(1.3 * i + 2.2 * j + k)
                y = domain.ymin + (j + 0.5) * dy + 0.07 * dy * cos(1.7 * i - 1.1 * j + k)
                z = domain.zmin + (k + 0.5) * dz + 0.07 * dz * sin(0.9 * i + 1.5 * j - 1.2 * k)
                if eval_sdf(sdf0, x, y, z)[1] > 0.04
                    push!(gx_v, x); push!(gy_v, y); push!(gz_v, z)
                end
            end

            gx = to_device(backend, gx_v)
            gy = to_device(backend, gy_v)
            gz = to_device(backend, gz_v)
            n = length(gx)
            state = EulerState(backend, n)
            state_next = EulerState(backend, n)
            initialize_uniform_state!(state, eos, rho_inf, u_inf, 0.0, 0.0, p_inf)

            dt = 0.01
            max_gcl = 0.0
            f1_hist = Float64[]
            f2_hist = Float64[]
            for step_idx in 1:10
                t0 = (step_idx - 1) * dt
                t1 = step_idx * dt
                s1_a = SphereObstacleSDF(0.0,  y_sep0 + vy_sep * t0, 0.0, r_sp)
                s2_a = SphereObstacleSDF(0.0, -y_sep0 - vy_sep * t0, 0.0, r_sp)
                s1_b = SphereObstacleSDF(0.0,  y_sep0 + vy_sep * t1, 0.0, r_sp)
                s2_b = SphereObstacleSDF(0.0, -y_sep0 - vy_sep * t1, 0.0, r_sp)
                sdf_a = CompositeSDF(s1_a, s2_a)
                sdf_b = CompositeSDF(s1_b, s2_b)

                vx_d = zeros_device(backend, Float64, n)
                vy_d = zeros_device(backend, Float64, n)
                vz_d = zeros_device(backend, Float64, n)
                step = build_moving_voronoi_step(
                    gx, gy, gz, vx_d, vy_d, vz_d, dt, domain;
                    sdf_start = sdf_a, sdf_end = sdf_b, mirror_band = 0.30,
                )
                gcl = compute_gcl_residuals(step)
                max_gcl = max(max_gcl, gcl.max_abs)

                fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter(), open_bc = open_bc, wall_bc = SlipAdiabaticWallBC())
                imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-10)
                imex_ws = IMEXWorkspace(backend, n, Int(step.graph_mid.n_faces))
                res = advance_imex_step!(state_next, state, step, imex_cfg; workspace = imex_ws, t = t0)
                @test res.pcg_result.converged

                s1_m = interpolate_sdf(s1_a, s1_b, 0.5)
                s2_m = interpolate_sdf(s2_a, s2_b, 0.5)
                tr1 = integrate_wall_forces_and_torques(step.graph_mid, imex_ws, (0.0, s1_m.cy, 0.0); body_sdf = s1_m, sdf_tol = 0.08)
                tr2 = integrate_wall_forces_and_torques(step.graph_mid, imex_ws, (0.0, s2_m.cy, 0.0); body_sdf = s2_m, sdf_tol = 0.08)
                @test tr1.wall_area > 0.1 && tr2.wall_area > 0.1
                push!(f1_hist, tr1.force[1])
                push!(f2_hist, tr2.force[1])

                copyto!(gx, step.gen_x_end)
                copyto!(gy, step.gen_y_end)
                copyto!(gz, step.gen_z_end)
                copy_state!(state, state_next)
            end
            synchronize_backend(backend)

            @test max_gcl < 1.0e-11
            @test all(isfinite, f1_hist) && all(isfinite, f2_hist)
            @test f1_hist[end] > 0.0 && f2_hist[end] > 0.0
            prim = PrimitiveState(backend, n)
            conserved_to_primitive!(prim, state, eos)
            synchronize_backend(backend)
            p_h = to_host(prim.p)
            @test all(>(0.0), p_h) && maximum(p_h) < 12.0 * p_inf
        end
    end
end
