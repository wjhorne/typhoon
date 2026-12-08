using Test
using LinearAlgebra
using Random
using CUDA
using KernelAbstractions
using Typhoon

function m5u_test_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function m5u_lattice_generators(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.0, seed::Int = 501)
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

@testset "M5 IMEX Helmholtz unit tests" begin
    @testset "smoothstep01 ramp and clamping" begin
        @test smoothstep01(-1.0) == 0.0
        @test smoothstep01(0.0) == 0.0
        @test isapprox(smoothstep01(0.25), 0.15625; atol = 1.0e-15)
        @test isapprox(smoothstep01(0.5), 0.5; atol = 1.0e-15)
        @test isapprox(smoothstep01(0.75), 0.84375; atol = 1.0e-15)
        @test smoothstep01(1.0) == 1.0
        @test smoothstep01(2.5) == 1.0
    end

    for backend in m5u_test_backends()
        bname = backend isa CPU ? "CPU" : "CUDA"

        @testset "Sensor properties (contact-safe, shock, expansion, Galilean) [$bname]" begin
            domain = extruded_slab_domain(0.0, 1.0, 0.0, 0.25, 0.0, 0.05;
                x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            gx_h, gy_h, gz_h = m5u_lattice_generators(16, 4, 1, domain; jitter = 0.0)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)
            n = length(gx_h)
            hx = 1.0 / 16.0

            eos = IdealGasEOS(gamma = 1.4, mu = 0.0)
            fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter())
            imex_cfg = IMEXConfig(fv_cfg; shock_dilation_rings = 1)
            dt_stiff = 8.0 * hx / sqrt(1.4)
            step = build_static_voronoi_step(gx, gy, gz, dt_stiff, domain)
            ws = IMEXWorkspace(backend, n, Int(step.graph_mid.n_faces))
            state = EulerState(backend, n)

            rho_contact = [x < 0.5 ? 1.0 : 10.0 for x in gx_h]
            u_contact = fill(0.15, n)
            v_contact = zeros(n)
            w_contact = zeros(n)
            p_contact = fill(1.0, n)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_contact),
                to_device(backend, u_contact),
                to_device(backend, v_contact),
                to_device(backend, w_contact),
                to_device(backend, p_contact),
            )
            conserved_to_primitive!(ws.fv_ws.prim, state, eos)
            compute_wlsq_gradients!(
                ws.fv_ws.grads, ws.fv_ws.prim, step.graph_mid,
                step.gen_x_mid, step.gen_y_mid, step.gen_z_mid,
                step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
                step.face_dist,
            )
            compute_imex_sensors!(ws, ws.fv_ws.prim, ws.fv_ws.grads, step, imex_cfg)
            synchronize_backend(backend)
            psi_c = to_host(view(ws.psi_shock, 1:Int(step.graph_mid.n_faces)))
            theta_c = to_host(view(ws.theta, 1:Int(step.graph_mid.n_faces)))
            mask_c = to_host(view(ws.face_active_mask, 1:Int(step.graph_mid.n_faces)))
            @test maximum(psi_c) == 0.0
            active_idx = findall(m -> m > 0.5, mask_c)
            @test minimum(theta_c[active_idx]) > 0.999999

            rho_shock = [x < 0.5 ? 3.5 : 1.0 for x in gx_h]
            u_shock = [x < 0.5 ? 2.5 : 0.0 for x in gx_h]
            p_shock = [x < 0.5 ? 6.0 : 1.0 for x in gx_h]
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_shock),
                to_device(backend, u_shock),
                to_device(backend, zeros(n)),
                to_device(backend, zeros(n)),
                to_device(backend, p_shock),
            )
            conserved_to_primitive!(ws.fv_ws.prim, state, eos)
            compute_wlsq_gradients!(
                ws.fv_ws.grads, ws.fv_ws.prim, step.graph_mid,
                step.gen_x_mid, step.gen_y_mid, step.gen_z_mid,
                step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
                step.face_dist,
            )
            compute_imex_sensors!(ws, ws.fv_ws.prim, ws.fv_ws.grads, step, imex_cfg)
            synchronize_backend(backend)
            psi_s = to_host(view(ws.psi_shock, 1:Int(step.graph_mid.n_faces)))
            theta_s = to_host(view(ws.theta, 1:Int(step.graph_mid.n_faces)))
            phi_s = to_host(ws.phi_duc)
            @test maximum(psi_s) > 0.999
            @test count(f -> mask_c[f] > 0.5 && theta_s[f] < 1.0e-6, eachindex(theta_s)) >= 12
            @test count(f -> mask_c[f] > 0.5 && theta_s[f] > 0.999, eachindex(theta_s)) >= 12

            set_primitive_state!(
                state, eos,
                to_device(backend, rho_shock),
                to_device(backend, u_shock .+ 37.25),
                to_device(backend, fill(-14.5, n)),
                to_device(backend, fill(8.75, n)),
                to_device(backend, p_shock),
            )
            conserved_to_primitive!(ws.fv_ws.prim, state, eos)
            compute_wlsq_gradients!(
                ws.fv_ws.grads, ws.fv_ws.prim, step.graph_mid,
                step.gen_x_mid, step.gen_y_mid, step.gen_z_mid,
                step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
                step.face_dist,
            )
            compute_imex_sensors!(ws, ws.fv_ws.prim, ws.fv_ws.grads, step, imex_cfg)
            synchronize_backend(backend)
            @test maximum(abs.(to_host(ws.phi_duc) .- phi_s)) < 1.0e-12
            @test maximum(abs.(to_host(view(ws.psi_shock, 1:Int(step.graph_mid.n_faces))) .- psi_s)) < 1.0e-12
            @test maximum(abs.(to_host(view(ws.theta, 1:Int(step.graph_mid.n_faces))) .- theta_s)) < 1.0e-12

            domain_open = extruded_slab_domain(0.0, 1.0, 0.0, 0.25, 0.0, 0.05;
                x_tag = FACE_OPEN, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            step_open = build_static_voronoi_step(gx, gy, gz, dt_stiff, domain_open)
            ws_open = IMEXWorkspace(backend, n, Int(step_open.graph_mid.n_faces))
            u_exp = [0.2 + 2.0 * x for x in gx_h]
            p_exp = [1.0 + 3.0 * x for x in gx_h]
            set_primitive_state!(
                state, eos,
                to_device(backend, fill(1.0, n)),
                to_device(backend, u_exp),
                to_device(backend, zeros(n)),
                to_device(backend, zeros(n)),
                to_device(backend, p_exp),
            )
            conserved_to_primitive!(ws_open.fv_ws.prim, state, eos)
            compute_wlsq_gradients!(
                ws_open.fv_ws.grads, ws_open.fv_ws.prim, step_open.graph_mid,
                step_open.gen_x_mid, step_open.gen_y_mid, step_open.gen_z_mid,
                step_open.centroid_x_mid, step_open.centroid_y_mid, step_open.centroid_z_mid,
                step_open.face_dist,
            )
            compute_imex_sensors!(ws_open, ws_open.fv_ws.prim, ws_open.fv_ws.grads, step_open, imex_cfg)
            synchronize_backend(backend)
            @test maximum(to_host(ws_open.phi_duc)) < 1.0e-14
            @test maximum(to_host(view(ws_open.psi_shock, 1:Int(step_open.graph_mid.n_faces)))) == 0.0
        end

        @testset "Coupled global IMEX dt bound [$bname]" begin
            domain = periodic_box_domain(0.0, 2.0 * pi, 0.0, 2.0 * pi, 0.0, 2.0 * pi)
            gx_h, gy_h, gz_h = m5u_lattice_generators(6, 6, 6, domain; jitter = 0.05, seed = 502)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)
            n = length(gx_h)
            eos = IdealGasEOS(gamma = 1.4, mu = 0.0)
            p0 = 400.0 / 1.4
            u_tgv = [sin(gx_h[i]) * cos(gy_h[i]) * cos(gz_h[i]) for i in 1:n]
            v_tgv = [-cos(gx_h[i]) * sin(gy_h[i]) * cos(gz_h[i]) for i in 1:n]
            w_tgv = zeros(n)
            p_tgv = [p0 + (1.0 / 16.0) * (cos(2.0 * gx_h[i]) + cos(2.0 * gy_h[i])) * (cos(2.0 * gz_h[i]) + 2.0) for i in 1:n]
            state = EulerState(backend, n)
            set_primitive_state!(
                state, eos,
                to_device(backend, fill(1.0, n)),
                to_device(backend, u_tgv),
                to_device(backend, v_tgv),
                to_device(backend, w_tgv),
                to_device(backend, p_tgv),
            )
            step = build_static_voronoi_step(gx, gy, gz, 0.1, domain)
            imex_cfg = IMEXConfig(ExplicitFVConfig(eos = eos); cfl_conv = 0.4, cfl_exp = 0.4)
            dt_exp = compute_explicit_dt(state, eos, step; cfl = 0.4)
            dt_imex = compute_imex_dt(state, step, imex_cfg)
            @test dt_imex > 15.0 * dt_exp

            rho_sh = [gx_h[i] < pi ? 3.5 : 1.0 for i in 1:n]
            u_sh = [gx_h[i] < pi ? 1.5 : 0.0 for i in 1:n]
            p_sh = [gx_h[i] < pi ? 8.0 : 1.0 for i in 1:n]
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_sh),
                to_device(backend, u_sh),
                to_device(backend, zeros(n)),
                to_device(backend, zeros(n)),
                to_device(backend, p_sh),
            )
            dt_exp_sh = compute_explicit_dt(state, eos, step; cfl = 0.4)
            dt_imex_sh = compute_imex_dt(state, step, imex_cfg)
            @test dt_imex_sh <= 2.5 * dt_exp_sh
        end

        @testset "Helmholtz SPD symmetry & strict positivity across 20x density jump [$bname]" begin
            for open_flag in (false, true)
                domain = open_flag ?
                    DomainBounds(0.0, 1.0, 0.0, 1.0, 0.0, 1.0;
                        tag_xmin = FACE_OPEN, tag_xmax = FACE_OPEN,
                        tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_SOLID_WALL,
                        tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC) :
                    periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
                gx_h, gy_h, gz_h = m5u_lattice_generators(5, 5, 5, domain; jitter = 0.12, seed = 503)
                gx = to_device(backend, gx_h)
                gy = to_device(backend, gy_h)
                gz = to_device(backend, gz_h)
                n = length(gx_h)
                eos = IdealGasEOS(gamma = 1.4, mu = 0.0)
                fv_cfg = ExplicitFVConfig(
                    eos = eos,
                    open_bc = UniformOpenBC(1.0, 0.0, 0.0, 0.0, 50.0),
                )
                imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-12)
                step = build_static_voronoi_step(gx, gy, gz, 0.4, domain)
                ws = IMEXWorkspace(backend, n, Int(step.graph_mid.n_faces))
                state = EulerState(backend, n)
                state_next = EulerState(backend, n)

                rho_h = [gx_h[i] < 0.5 ? 1.0 : 20.0 for i in 1:n]
                p_h = [50.0 + 0.05 * sin(2.0 * pi * gx_h[i]) * cos(2.0 * pi * gy_h[i]) for i in 1:n]
                set_primitive_state!(
                    state, eos,
                    to_device(backend, rho_h),
                    to_device(backend, fill(0.05, n)),
                    to_device(backend, zeros(n)),
                    to_device(backend, zeros(n)),
                    to_device(backend, p_h),
                )
                res = advance_imex_step!(state_next, state, step, imex_cfg; workspace = ws)
                @test res.pcg_result.converged
                @test res.max_theta > 0.99

                rng = MersenneTwister(504)
                x_d = to_device(backend, randn(rng, n))
                y_d = to_device(backend, randn(rng, n))
                ones_d = to_device(backend, ones(n))
                Ax_d = zeros_device(backend, Float64, n)
                Ay_d = zeros_device(backend, Float64, n)
                A1_d = zeros_device(backend, Float64, n)

                apply_helmholtz_operator!(Ax_d, x_d, ws, step.graph_mid)
                apply_helmholtz_operator!(Ay_d, y_d, ws, step.graph_mid)
                apply_helmholtz_operator!(A1_d, ones_d, ws, step.graph_mid)
                synchronize_backend(backend)

                xAy = Float64(dot(x_d, Ay_d))
                yAx = Float64(dot(y_d, Ax_d))
                xAx = Float64(dot(x_d, Ax_d))
                oneAone = Float64(dot(ones_d, A1_d))

                @test abs(xAy - yAx) <= 1.0e-12 * max(abs(xAy), abs(yAx), 1.0)
                @test xAx > 0.0
                @test oneAone > 0.0
            end
        end

        @testset "Zero-theta exact explicit identity & Picard algebraic consistency [$bname]" begin
            domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            gx_h, gy_h, gz_h = m5u_lattice_generators(5, 5, 5, domain; jitter = 0.08, seed = 505)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)
            n = length(gx_h)
            eos = IdealGasEOS(gamma = 1.4, mu = 0.0)
            fv_cfg = ExplicitFVConfig(eos = eos, limiter = VenkatakrishnanLimiter())

            rho_h = [1.0 + 0.1 * sin(2.0 * pi * gx_h[i]) for i in 1:n]
            u_h = [0.4 * cos(2.0 * pi * gy_h[i]) for i in 1:n]
            v_h = [0.3 * sin(2.0 * pi * gz_h[i]) for i in 1:n]
            w_h = [0.2 * cos(2.0 * pi * gx_h[i]) for i in 1:n]
            p_h = [10.0 + 0.5 * sin(2.0 * pi * gx_h[i]) * cos(2.0 * pi * gy_h[i]) for i in 1:n]

            state = EulerState(backend, n)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )

            dt_small = 0.01
            step_small = build_static_voronoi_step(gx, gy, gz, dt_small, domain)
            imex_cfg0 = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-13)
            st_exp = EulerState(backend, n)
            st_imex = EulerState(backend, n)
            advance_explicit_fv_step!(st_exp, state, step_small, fv_cfg)
            res0 = advance_imex_step!(st_imex, state, step_small, imex_cfg0)
            synchronize_backend(backend)
            @test res0.max_theta == 0.0
            @test maximum(abs.(to_host(st_imex.rho) .- to_host(st_exp.rho))) < 1.0e-14
            @test maximum(abs.(to_host(st_imex.rhou) .- to_host(st_exp.rhou))) < 1.0e-14
            @test maximum(abs.(to_host(st_imex.rhoE) .- to_host(st_exp.rhoE))) < 1.0e-14

            advance_explicit_fv_ssprk2!(st_exp, state, step_small, fv_cfg)
            res_rk0 = advance_imex_rk2!(st_imex, state, step_small, imex_cfg0)
            synchronize_backend(backend)
            @test res_rk0.max_theta == 0.0
            @test maximum(abs.(to_host(st_imex.rho) .- to_host(st_exp.rho))) < 1.0e-14
            @test maximum(abs.(to_host(st_imex.rhou) .- to_host(st_exp.rhou))) < 1.0e-14
            @test maximum(abs.(to_host(st_imex.rhoE) .- to_host(st_exp.rhoE))) < 1.0e-14

            dt_big = 0.25
            step_big = build_static_voronoi_step(gx, gy, gz, dt_big, domain)
            ws_pic = IMEXWorkspace(backend, n, Int(step_big.graph_mid.n_faces))
            prim_out = PrimitiveState(backend, n)

            cfg_p0 = IMEXConfig(fv_cfg; picard_iters = 0, pcg_rtol = 1.0e-13, pcg_atol = 1.0e-15)
            advance_imex_step!(st_imex, state, step_big, cfg_p0; workspace = ws_pic)
            conserved_to_primitive!(prim_out, st_imex, eos)
            synchronize_backend(backend)
            err_p0 = maximum(abs.(to_host(prim_out.p) .- (p_h .+ to_host(ws_pic.delta_p)))) / 10.0

            cfg_p4 = IMEXConfig(fv_cfg; picard_iters = 4, pcg_rtol = 1.0e-13, pcg_atol = 1.0e-15)
            res_p4 = advance_imex_step!(st_imex, state, step_big, cfg_p4; workspace = ws_pic)
            conserved_to_primitive!(prim_out, st_imex, eos)
            synchronize_backend(backend)
            err_p4 = maximum(abs.(to_host(prim_out.p) .- (p_h .+ to_host(ws_pic.delta_p)))) / 10.0

            @test res_p4.pcg_result.converged
            @test err_p4 < 1.0e-9
            @test err_p4 < 1.0e-4 * max(err_p0, 1.0e-12)
        end

        @testset "Strict conservation at loose PCG tolerance & moving-mesh free-stream [$bname]" begin
            domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            gx_h, gy_h, gz_h = m5u_lattice_generators(5, 5, 5, domain; jitter = 0.1, seed = 506)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)
            n = length(gx_h)

            vx = to_device(backend, [0.4 * sin(2.0 * pi * gy_h[i]) for i in 1:n])
            vy = to_device(backend, [0.4 * cos(2.0 * pi * gz_h[i]) for i in 1:n])
            vz = to_device(backend, [0.4 * sin(2.0 * pi * gx_h[i]) for i in 1:n])
            dt = 0.25
            step = build_moving_voronoi_step(gx, gy, gz, vx, vy, vz, dt, domain)

            eos = IdealGasEOS(gamma = 1.4, mu = 1.0e-3)
            fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter())
            imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-5, pcg_atol = 1.0e-14)

            state_fs = EulerState(backend, n)
            state_fs_next = EulerState(backend, n)
            initialize_uniform_state!(state_fs, eos, 1.25, 0.35, -0.2, 0.15, 100.0)
            res_fs = advance_imex_step!(state_fs_next, state_fs, step, imex_cfg)
            synchronize_backend(backend)
            @test res_fs.max_theta > 0.99
            @test res_fs.b_lin_norm < 1.0e-10
            @test res_fs.delta_p_max < 1.0e-11
            c0_fs = eos_sound_speed(eos, 1.25, 100.0)
            @test maximum(abs.(to_host(state_fs_next.rho) .- 1.25)) < 1.0e-13
            @test maximum(abs.(to_host(state_fs_next.rhou) .- (1.25 * 0.35))) < 1.0e-13 * (1.25 * c0_fs)
            @test maximum(abs.(to_host(state_fs_next.rhoE) .- eos_total_energy(eos, 1.25, 0.35, -0.2, 0.15, 100.0))) < 1.0e-11

            rho_h = [gx_h[i] < 0.5 ? 2.2 : 1.0 for i in 1:n]
            u_h = [gx_h[i] < 0.5 ? 0.8 : -0.1 for i in 1:n]
            v_h = [0.2 * sin(2.0 * pi * gy_h[i]) for i in 1:n]
            w_h = [0.15 * cos(2.0 * pi * gz_h[i]) for i in 1:n]
            p_h = [gx_h[i] < 0.5 ? 8.0 : 5.0 for i in 1:n]
            state_nt = EulerState(backend, n)
            state_nt_next = EulerState(backend, n)
            set_primitive_state!(
                state_nt, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )
            tot0 = compute_conserved_totals(state_nt, step.vol_start)
            res_nt = advance_imex_step!(state_nt_next, state_nt, step, imex_cfg)
            tot1 = compute_conserved_totals(state_nt_next, step.vol_end)
            @test res_nt.pcg_result.converged
            @test abs(tot1.mass - tot0.mass) / abs(tot0.mass) < 1.0e-14
            @test abs(tot1.mom_x - tot0.mom_x) / max(abs(tot0.mom_x), 1.0) < 1.0e-14
            @test abs(tot1.mom_y - tot0.mom_y) / max(abs(tot0.mom_y), 1.0) < 1.0e-14
            @test abs(tot1.mom_z - tot0.mom_z) / max(abs(tot0.mom_z), 1.0) < 1.0e-14
            @test abs(tot1.energy - tot0.energy) / abs(tot0.energy) < 1.0e-14
        end
    end

    if CUDA.functional()
        @testset "CPU vs CUDA exact IMEX parity" begin
            CUDA.allowscalar(false)
            domain = DomainBounds(0.0, 1.0, 0.0, 1.0, 0.0, 1.0;
                tag_xmin = FACE_OPEN, tag_xmax = FACE_OPEN,
                tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_SOLID_WALL,
                tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC)
            gx_h, gy_h, gz_h = m5u_lattice_generators(5, 5, 5, domain; jitter = 0.1, seed = 507)
            n = length(gx_h)
            eos = IdealGasEOS(gamma = 1.4, mu = 2.0e-3)
            fv_cfg = ExplicitFVConfig(
                eos = eos,
                limiter = VenkatakrishnanLimiter(),
                open_bc = UniformOpenBC(1.0, 0.2, 0.0, 0.0, 25.0),
                wall_bc = SlipAdiabaticWallBC(),
            )
            imex_cfg = IMEXConfig(fv_cfg; picard_iters = 1, pcg_rtol = 1.0e-12)

            rho_h = [1.0 + 0.15 * sin(2.0 * pi * gx_h[i]) for i in 1:n]
            u_h = [0.2 + 0.1 * cos(2.0 * pi * gy_h[i]) for i in 1:n]
            v_h = [0.08 * sin(2.0 * pi * gz_h[i]) for i in 1:n]
            w_h = [0.05 * cos(2.0 * pi * gx_h[i]) for i in 1:n]
            p_h = [25.0 + 0.4 * sin(2.0 * pi * gx_h[i]) * cos(2.0 * pi * gy_h[i]) for i in 1:n]

            step_cpu = build_static_voronoi_step(gx_h, gy_h, gz_h, 0.25, domain)
            step_gpu = build_static_voronoi_step(
                to_device(CUDABackend(), gx_h),
                to_device(CUDABackend(), gy_h),
                to_device(CUDABackend(), gz_h),
                0.25,
                domain,
            )

            st_cpu = EulerState(CPU(), n)
            st_cpu_next = EulerState(CPU(), n)
            set_primitive_state!(st_cpu, eos, rho_h, u_h, v_h, w_h, p_h)
            ws_cpu = IMEXWorkspace(CPU(), n, Int(step_cpu.graph_mid.n_faces))
            res_cpu = advance_imex_step!(st_cpu_next, st_cpu, step_cpu, imex_cfg; workspace = ws_cpu)

            st_gpu = EulerState(CUDABackend(), n)
            st_gpu_next = EulerState(CUDABackend(), n)
            set_primitive_state!(
                st_gpu, eos,
                to_device(CUDABackend(), rho_h),
                to_device(CUDABackend(), u_h),
                to_device(CUDABackend(), v_h),
                to_device(CUDABackend(), w_h),
                to_device(CUDABackend(), p_h),
            )
            ws_gpu = IMEXWorkspace(CUDABackend(), n, Int(step_gpu.graph_mid.n_faces))
            res_gpu = advance_imex_step!(st_gpu_next, st_gpu, step_gpu, imex_cfg; workspace = ws_gpu)
            synchronize_backend(CUDABackend())

            @test res_cpu.pcg_result.converged && res_gpu.pcg_result.converged
            @test maximum(abs.(to_host(ws_gpu.delta_p) .- ws_cpu.delta_p)) < 1.0e-11
            @test maximum(abs.(to_host(st_gpu_next.rho) .- st_cpu_next.rho)) < 1.0e-12
            @test maximum(abs.(to_host(st_gpu_next.rhou) .- st_cpu_next.rhou)) < 1.0e-12
            @test maximum(abs.(to_host(st_gpu_next.rhov) .- st_cpu_next.rhov)) < 1.0e-12
            @test maximum(abs.(to_host(st_gpu_next.rhow) .- st_cpu_next.rhow)) < 1.0e-12
            @test maximum(abs.(to_host(st_gpu_next.rhoE) .- st_cpu_next.rhoE)) < 1.0e-11
        end
    end
end
