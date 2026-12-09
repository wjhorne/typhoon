using Test
using CUDA
using KernelAbstractions
using LinearAlgebra
using Typhoon

function m7_test_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function build_jittered_box_cloud(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.14)
    lx, ly, lz = domain_lengths(domain)
    dx, dy, dz = lx / nx, ly / ny, lz / nz
    n = nx * ny * nz
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    idx = 0
    for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
        idx += 1
        jx = jitter * dx * sin(1.7 * i + 2.3 * j + 3.1 * k + 0.4)
        jy = jitter * dy * cos(2.1 * i - 1.3 * j + 1.9 * k + 0.7)
        jz = jitter * dz * sin(0.9 * i + 2.7 * j - 1.5 * k + 1.1)
        gx[idx] = domain.xmin + (i + 0.5) * dx + jx
        gy[idx] = domain.ymin + (j + 0.5) * dy + jy
        gz[idx] = domain.zmin + (k + 0.5) * dz + jz
    end
    return gx, gy, gz
end

@testset "M7 Unit: WALE SGS, Local Algebraic WMLES & 6-DOF Rigid-Body Coupling" begin
    @testset "WALE analytical invariants (shear, rotation, y^3 near-wall scaling)" begin
        model = WALESGSModel(Cw = 0.325, Pr_t = 0.85)
        vol = 0.01^3
        rho = 1.225

        @test wale_eddy_viscosity(rho, vol, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, model) == 0.0
        @test wale_eddy_viscosity(rho, vol, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, model) == 0.0
        @test wale_eddy_viscosity(rho, vol, 0.0, -7.0, 0.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, model) > 0.0

        mu_3d = wale_eddy_viscosity(rho, vol, 1.5, -2.0, 0.8, 1.2, -0.7, 0.9, -0.5, 1.4, -0.8, model)
        @test mu_3d > 0.0 && isfinite(mu_3d)

        ys = [1.0e-2, 5.0e-3, 2.5e-3]
        nu_vals = Float64[]
        for y in ys
            dux = 0.7 * y
            duy = 10.0 + 0.5 * y
            duz = 0.4 * y
            dvx = 0.3 * y * y
            dvy = -1.1 * y
            dvz = 0.2 * y * y
            dwx = 0.6 * y
            dwy = 6.0 + 0.3 * y
            dwz = 0.4 * y
            push!(nu_vals, wale_eddy_viscosity(1.0, vol, dux, duy, duz, dvx, dvy, dvz, dwx, dwy, dwz, model))
        end
        slope1 = log(nu_vals[1] / nu_vals[2]) / log(ys[1] / ys[2])
        slope2 = log(nu_vals[2] / nu_vals[3]) / log(ys[2] / ys[3])
        @test abs(slope1 - 3.0) < 0.1
        @test abs(slope2 - 3.0) < 0.06
    end

    @testset "Spalding wall law Newton-Raphson & compressible WMLES flux" begin
        rho_w = 1.2
        mu_w = 1.8e-5
        y_w = 0.01
        for re_y in (1.0e-3, 1.0, 25.0, 250.0, 5.0e3, 1.0e5, 5.0e6)
            U_par = re_y * mu_w / (rho_w * y_w)
            u_tau = solve_spalding_utau(U_par, y_w, rho_w, mu_w, 0.41, 5.2, 1.0e-10, Int32(40))
            @test u_tau > 0.0 && isfinite(u_tau)
            u_plus = U_par / u_tau
            y_plus = rho_w * u_tau * y_w / mu_w
            y_sp = spalding_yplus(u_plus, 0.41, 5.2)
            @test abs(y_sp - y_plus) / max(y_plus, 1.0) < 1.0e-10
        end

        U_lam = 1.0e-3 * mu_w / (rho_w * y_w)
        ut_lam = solve_spalding_utau(U_lam, y_w, rho_w, mu_w)
        @test abs(rho_w * ut_lam^2 - mu_w * U_lam / y_w) / (mu_w * U_lam / y_w) < 1.0e-4

        U_log = 5.0e4 * mu_w / (rho_w * y_w)
        ut_log = solve_spalding_utau(U_log, y_w, rho_w, mu_w)
        yp_log = rho_w * ut_log * y_w / mu_w
        up_log = U_log / ut_log
        @test abs(up_log - (log(yp_log) / 0.41 + 5.2)) < 0.05

        @test van_driest_velocity(20.0, 300.0, 300.0, 300.0) == 20.0
        @test 0.0 < van_driest_velocity(500.0, 300.0, 300.0, 420.0) < 500.0

        eos = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = 1.8e-5, Pr = 0.72)
        bc_ad = AlgebraicWMLESWallBC()
        vfu1, vfv1, vfw1, vfe1, tw1, q1 = eval_wmles_wall_flux(
            1.2, 15.0, 0.0, 0.0, 101325.0, 294.2,
            0.0, 0.0, 0.0,
            0.0, -1.0, 0.0,
            0.01, eos, bc_ad,
        )
        vfu2, vfv2, vfw2, vfe2, tw2, q2 = eval_wmles_wall_flux(
            1.2, 25.0, 0.0, 0.0, 101325.0, 294.2,
            10.0, 0.0, 0.0,
            0.0, -1.0, 0.0,
            0.01, eos, bc_ad,
        )
        @test tw1 > 0.0
        @test abs(tw1 - tw2) / tw1 < 1.0e-12
        @test abs(vfu1 - vfu2) / vfu1 < 1.0e-12
        @test q1 == 0.0 && q2 == 0.0
        @test abs(vfe1) < 1.0e-15
        @test abs(vfe2 - tw2 * 10.0) / abs(tw2 * 10.0) < 1.0e-12

        bc_hot = AlgebraicWMLESWallBC(is_isothermal = true, T_wall = 350.0)
        _, _, _, _, _, q_hot = eval_wmles_wall_flux(
            1.2, 15.0, 0.0, 0.0, 101325.0, 294.2,
            0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.01, eos, bc_hot,
        )
        @test q_hot < 0.0

        bc_cold = AlgebraicWMLESWallBC(is_isothermal = true, T_wall = 250.0)
        _, _, _, _, _, q_cold = eval_wmles_wall_flux(
            1.2, 15.0, 0.0, 0.0, 101325.0, 294.2,
            0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.01, eos, bc_cold,
        )
        @test q_cold > 0.0
    end

    @testset "Quaternion algebra, RigidBodySDF & 6-DOF torque-free conservation" begin
        q1 = quat_from_axis_angle(1.0, 2.0, -0.5, 0.9)
        q2 = quat_from_axis_angle(-0.3, 1.0, 1.4, -1.2)
        @test abs(sqrt(q1.w^2 + q1.x^2 + q1.y^2 + q1.z^2) - 1.0) < 1.0e-14

        rx, ry, rz = quat_rotate_vec(q1, 1.3, -0.7, 2.2)
        bx, by, bz = quat_inv_rotate_vec(q1, rx, ry, rz)
        @test norm([bx - 1.3, by + 0.7, bz - 2.2]) < 1.0e-13

        qm = quat_slerp(q1, q2, 0.5)
        @test abs(sqrt(qm.w^2 + qm.x^2 + qm.y^2 + qm.z^2) - 1.0) < 1.0e-14

        cap = CapsuleObstacleSDF(0.15, 0.08)
        rb_sdf = RigidBodySDF(cap, 0.3, -0.2, 0.1, q1)
        for pt in ((0.6, 0.1, 0.2), (0.3, 0.1, 0.1), (-0.1, -0.4, 0.3))
            phi, gx, gy, gz = eval_sdf(rb_sdf, pt[1], pt[2], pt[3])
            @test abs(sqrt(gx^2 + gy^2 + gz^2) - 1.0) < 1.0e-13
            @test isfinite(phi)
        end

        rb = RigidBody6DOF(
            mass = 2.5,
            inertia_body = (1.0, 2.0, 3.0),
            pos = (0.0, 0.0, 0.0),
            vel = (1.0, -0.5, 0.2),
            quat = q1,
            omega_body = (1.2, 2.5, -0.9),
            gravity = (0.0, 0.0, 0.0),
        )
        L0 = collect(rigid_body_angular_momentum_world(rb))
        ke0 = rigid_body_kinetic_energy(rb)
        cur = rb
        dt = 0.01
        for _ in 1:200
            cur = advance_rigid_body_6dof(cur, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), dt; substeps = 8)
        end
        L1 = collect(rigid_body_angular_momentum_world(cur))
        ke1 = rigid_body_kinetic_energy(cur)
        qnorm = sqrt(cur.quat.w^2 + cur.quat.x^2 + cur.quat.y^2 + cur.quat.z^2)
        @test norm(L1 - L0) / norm(L0) < 1.0e-11
        @test abs(ke1 - ke0) / ke0 < 1.0e-11
        @test abs(qnorm - 1.0) < 1.0e-14
        @test norm(collect(cur.pos) - [2.0, -1.0, 0.4]) < 1.0e-13
    end

    @testset "On-device WALE + WMLES filter + 6-DOF wall traction (CPU & CUDA)" begin
        domain_p = periodic_box_domain(0.0, 2π, 0.0, 2π, 0.0, 2π)
        gx_p, gy_p, gz_p = build_jittered_box_cloud(6, 6, 6, domain_p; jitter = 0.12)
        eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0e-3, Pr = 0.72)
        wale = WALESGSModel(Cw = 0.325, Pr_t = 0.85)

        cpu_mu_t = nothing
        cpu_rho_next = nothing

        for backend in m7_test_backends()
            gx = to_device(backend, gx_p)
            gy = to_device(backend, gy_p)
            gz = to_device(backend, gz_p)
            step = build_static_voronoi_step(gx, gy, gz, 0.01, domain_p)
            n = length(gx)

            cx_h = to_host(step.centroid_x_mid)
            cy_h = to_host(step.centroid_y_mid)
            cz_h = to_host(step.centroid_z_mid)
            rho0 = fill(1.0, n)
            u0 = [sin(cx_h[i]) * cos(cy_h[i]) * cos(cz_h[i]) for i in 1:n]
            v0 = [-cos(cx_h[i]) * sin(cy_h[i]) * cos(cz_h[i]) for i in 1:n]
            w0 = [0.2 * sin(cx_h[i]) * sin(cy_h[i]) * sin(cz_h[i]) for i in 1:n]
            p0 = [10.0 + (cos(2 * cx_h[i]) + cos(2 * cy_h[i])) * (cos(2 * cz_h[i]) + 2.0) / 16.0 for i in 1:n]

            state = EulerState(backend, n)
            state_next = EulerState(backend, n)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho0), to_device(backend, u0), to_device(backend, v0),
                to_device(backend, w0), to_device(backend, p0),
            )

            cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter(), turbulence = wale)
            ws = ExplicitFVWorkspace(backend, n, Int(step.graph_mid.n_faces))

            tot0 = compute_conserved_totals(state, step.vol_mid)
            advance_explicit_fv_step!(state_next, state, step, cfg; workspace = ws)
            synchronize_backend(backend)
            tot1 = compute_conserved_totals(state_next, step.vol_mid)

            mu_t_h = to_host(ws.mu_t)
            @test all(>=(0.0), mu_t_h)
            @test maximum(mu_t_h) > 0.0
            @test abs(tot1.mass - tot0.mass) / tot0.mass < 1.0e-13
            @test abs(tot1.mom_x - tot0.mom_x) < 1.0e-12
            @test abs(tot1.mom_y - tot0.mom_y) < 1.0e-12
            @test abs(tot1.mom_z - tot0.mom_z) < 1.0e-12
            @test abs(tot1.energy - tot0.energy) / tot0.energy < 1.0e-13

            dt_lam = compute_explicit_dt(ws.prim, eos, step.graph_mid, step.vol_mid, step.face_dist)
            dt_turb = compute_explicit_dt(ws.prim, eos, step.graph_mid, step.vol_mid, step.face_dist; mu_t = ws.mu_t, Pr_t = wale.Pr_t)
            @test dt_turb <= dt_lam

            filt = WMLESFilterState(backend, n; T_filter = 0.05)
            initialize_wmles_filter!(filt, ws.prim)
            prim_hi = PrimitiveState(backend, n)
            fill!(prim_hi.rho, 2.0); fill!(prim_hi.u, 5.0); fill!(prim_hi.v, 0.0); fill!(prim_hi.w, 0.0); fill!(prim_hi.T, 1.0)
            update_wmles_filter!(filt, prim_hi, 0.05)
            synchronize_backend(backend)
            @test maximum(abs.(to_host(filt.rho) .- 0.5 .* (rho0 .+ 2.0))) < 1.0e-13

            if backend isa CPU
                cpu_mu_t = mu_t_h
                cpu_rho_next = to_host(state_next.rho)
            else
                @test maximum(abs.(mu_t_h .- cpu_mu_t)) / maximum(cpu_mu_t) < 1.0e-12
                @test maximum(abs.(to_host(state_next.rho) .- cpu_rho_next)) < 1.0e-12
            end

            domain_b = closed_box_domain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            rb_q = quat_from_axis_angle(0.2, -0.5, 1.0, 0.6)
            rb_obj = RigidBody6DOF(mass = 2.0, inertia_body = (0.1, 0.2, 0.2), pos = (0.05, -0.04, 0.02), quat = rb_q)
            cap_sdf = rigid_body_sdf(rb_obj, CapsuleObstacleSDF(0.16, 0.14))

            bx_all, by_all, bz_all = build_jittered_box_cloud(9, 9, 9, domain_b; jitter = 0.10)
            keep = [eval_sdf(cap_sdf, bx_all[i], by_all[i], bz_all[i])[1] > 0.03 for i in eachindex(bx_all)]
            bx = to_device(backend, bx_all[keep])
            by = to_device(backend, by_all[keep])
            bz = to_device(backend, bz_all[keep])

            step_b = build_static_voronoi_step(bx, by, bz, 0.005, domain_b; sdf = cap_sdf, mirror_band = 0.35)
            closure = compute_csr_closure_residuals(step_b.graph_mid)
            @test maximum(to_host(closure)) < 1.0e-12

            nb = length(bx)
            st_b = EulerState(backend, nb)
            st_b_next = EulerState(backend, nb)
            eos_inv = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.0)
            initialize_uniform_state!(st_b, eos_inv, 1.0, 0.0, 0.0, 0.0, 1.5)
            cfg_b = ExplicitFVConfig(eos = eos_inv, wall_bc = RigidBodyWallBC(rb_obj, SlipAdiabaticWallBC()))
            ws_b = advance_explicit_fv_step!(st_b_next, st_b, step_b, cfg_b)
            synchronize_backend(backend)

            tr = integrate_wall_forces_and_torques(
                step_b.graph_mid, ws_b, rb_obj.pos;
                body_sdf = cap_sdf, sdf_tol = 0.08,
            )
            @test tr.wall_area > 0.3
            @test norm(collect(tr.force)) < 1.0e-11
            @test norm(collect(tr.torque)) < 1.0e-11

            st_imex_next = EulerState(backend, nb)
            imex_cfg = IMEXConfig(cfg_b; pcg_rtol = 1.0e-12)
            imex_ws = IMEXWorkspace(backend, nb, Int(step_b.graph_mid.n_faces))
            set_primitive_state!(
                st_b, eos_inv,
                to_device(backend, fill(1.0, nb)),
                to_device(backend, fill(0.3, nb)),
                to_device(backend, fill(0.0, nb)),
                to_device(backend, fill(0.0, nb)),
                to_device(backend, [1.5 + 0.2 * to_host(step_b.centroid_x_mid)[i] for i in 1:nb]),
            )
            tot_before = compute_conserved_totals(st_b, step_b.vol_mid)
            advance_imex_step!(st_imex_next, st_b, step_b, imex_cfg; workspace = imex_ws)
            synchronize_backend(backend)
            tot_after = compute_conserved_totals(st_imex_next, step_b.vol_mid)
            tr_all = integrate_wall_forces_and_torques(step_b.graph_mid, imex_ws, rb_obj.pos)
            @test abs((tot_after.mom_x - tot_before.mom_x) + step_b.dt * tr_all.force[1]) < 1.0e-11
            @test abs((tot_after.mom_y - tot_before.mom_y) + step_b.dt * tr_all.force[2]) < 1.0e-11
            @test abs((tot_after.mom_z - tot_before.mom_z) + step_b.dt * tr_all.force[3]) < 1.0e-11
        end
    end
end
