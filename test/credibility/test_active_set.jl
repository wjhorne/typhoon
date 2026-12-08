using Test
using CUDA
using KernelAbstractions
using Typhoon

function m6c_available_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function m6c_freestream_error(
    state::EulerState,
    eos::IdealGasEOS,
    ref::ActiveSetReference,
)
    rho_b = ref.rho_base
    rhou_b = rho_b * ref.u_base
    rhov_b = rho_b * ref.v_base
    rhow_b = rho_b * ref.w_base
    rhoE_b = eos_total_energy(eos, rho_b, ref.u_base, ref.v_base, ref.w_base, ref.p_base)
    mom_scale = max(rho_b * ref.c_ref, sqrt(rhou_b^2 + rhov_b^2 + rhow_b^2))
    er = maximum(abs.(to_host(state.rho) .- rho_b)) / rho_b
    eu = maximum(abs.(to_host(state.rhou) .- rhou_b)) / mom_scale
    ev = maximum(abs.(to_host(state.rhov) .- rhov_b)) / mom_scale
    ew = maximum(abs.(to_host(state.rhow) .- rhow_b)) / mom_scale
    ee = maximum(abs.(to_host(state.rhoE) .- rhoE_b)) / rhoE_b
    return max(er, eu, ev, ew, ee)
end

function m6c_excess_totals(
    state::EulerState,
    vol::AbstractVector{Float64},
    eos::IdealGasEOS,
    ref::ActiveSetReference,
)
    v = to_host(vol)
    rho = to_host(state.rho)
    rhou = to_host(state.rhou)
    rhov = to_host(state.rhov)
    rhow = to_host(state.rhow)
    rhoE = to_host(state.rhoE)
    rho_b = ref.rho_base
    rhou_b = rho_b * ref.u_base
    rhov_b = rho_b * ref.v_base
    rhow_b = rho_b * ref.w_base
    rhoE_b = eos_total_energy(eos, rho_b, ref.u_base, ref.v_base, ref.w_base, ref.p_base)
    return (
        mass = sum(v .* (rho .- rho_b)),
        mom_x = sum(v .* (rhou .- rhou_b)),
        mom_y = sum(v .* (rhov .- rhov_b)),
        mom_z = sum(v .* (rhow .- rhow_b)),
        energy = sum(v .* (rhoE .- rhoE_b)),
    )
end

function m6c_max_frontier_pressure_err(
    state::EulerState,
    step::MovingVoronoiStep,
    eos::IdealGasEOS,
    p_inf::Float64,
)
    n_cells = length(state)
    backend = KernelAbstractions.get_backend(state.rho)
    prim = PrimitiveState(backend, n_cells)
    conserved_to_primitive!(prim, state, eos)
    synchronize_backend(backend)
    p_h = to_host(prim.p)
    tags = to_host(step.graph_mid.face_tag)
    owners = to_host(step.graph_mid.face_owner)
    max_err = 0.0
    for f in eachindex(tags)
        if tags[f] == FACE_OPEN
            c = Int(owners[f])
            err = abs(p_h[c] - p_inf) / p_inf
            if err > max_err
                max_err = err
            end
        end
    end
    return max_err
end

function m6c_compute_quasilagrangian_vel(
    backend,
    active::ActiveSetState,
    state::EulerState,
    step::MovingVoronoiStep,
    eos::IdealGasEOS,
    dt::Float64;
    beta_lloyd::Float64 = 0.25,
    max_lloyd_frac::Float64 = 0.25,
)
    n = length(active)
    prim = PrimitiveState(backend, n)
    conserved_to_primitive!(prim, state, eos)
    vx = allocate_device(backend, Float64, n)
    vy = allocate_device(backend, Float64, n)
    vz = allocate_device(backend, Float64, n)

    cx_h = to_host(step.centroid_x_mid)
    cy_h = to_host(step.centroid_y_mid)
    cz_h = to_host(step.centroid_z_mid)
    gx_h = to_host(active.gen_x)
    gy_h = to_host(active.gen_y)
    gz_h = to_host(active.gen_z)
    ch_h = to_host(active.cell_h)
    u_h = to_host(prim.u)
    v_h = to_host(prim.v)
    w_h = to_host(prim.w)

    vx_h = Vector{Float64}(undef, n)
    vy_h = Vector{Float64}(undef, n)
    vz_h = Vector{Float64}(undef, n)
    inv_dt = 1.0 / dt
    for i in 1:n
        dx = beta_lloyd * (cx_h[i] - gx_h[i])
        dy = beta_lloyd * (cy_h[i] - gy_h[i])
        dz = beta_lloyd * (cz_h[i] - gz_h[i])
        dmag = sqrt(dx * dx + dy * dy + dz * dz)
        dcap = max_lloyd_frac * ch_h[i]
        if dmag > dcap && dmag > 0.0
            sc = dcap / dmag
            dx *= sc; dy *= sc; dz *= sc
        end
        vx_h[i] = u_h[i] + dx * inv_dt
        vy_h[i] = v_h[i] + dy * inv_dt
        vz_h[i] = w_h[i] + dz * inv_dt
    end
    copyto!(vx, vx_h)
    copyto!(vy, vy_h)
    copyto!(vz, vz_h)
    return (vx, vy, vz)
end

@testset "M6 Self-Growing Active-Set Credibility Gates" begin
    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.0, Pr = 0.72)
    backends = m6c_available_backends()

    for backend in backends
        @testset "Gate 1a: Chained Free-Stream Preservation Across Moving Spawning & Pruning ($(nameof(typeof(backend))))" begin
            ref = ActiveSetReference(1.15, 0.45, -0.20, 0.0, 1.4, eos; L_ref = 0.30)
            dom = unbounded_slab_domain(0.0, 0.04; z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(
                h0 = 0.08, growth_rate = 0.25, h_max = 0.35,
                collar_layers = 3, guard_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, prune_hyst_steps = 2,
                lloyd_sweeps = 1,
            )

            R_cyl = 0.18
            U_body = 0.80
            dt = 0.03
            x_cyl = 0.0
            sdf_cur = CylinderObstacleSDF(x_cyl, 0.0, 0.02, 0.0, 0.0, 1.0, R_cyl)
            active = bootstrap_active_collar(backend, sdf_cur, dom, cfg)
            state = EulerState(backend, length(active))
            initialize_uniform_state!(state, eos, ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base)

            fv_cfg = ExplicitFVConfig(
                eos = eos,
                open_bc = UniformOpenBC(ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base),
                wall_bc = CharacteristicWallBC(ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base),
            )
            imex_cfg = IMEXConfig(fv_cfg; cfl_stiff_lo = 0.1, cfl_stiff_hi = 0.3)

            total_spawned = 0
            total_pruned = 0
            max_fs_err = 0.0
            max_gcl_err = 0.0

            for it in 1:14
                x_next = x_cyl + U_body * dt
                sdf_next = CylinderObstacleSDF(x_next, 0.0, 0.02, 0.0, 0.0, 1.0, R_cyl)
                n = length(active)
                vx = zeros_device(backend, Float64, n)
                vy = zeros_device(backend, Float64, n)
                vz = zeros_device(backend, Float64, n)

                step = build_active_moving_step(
                    active, vx, vy, vz, dt, dom;
                    sdf_start = sdf_cur,
                    sdf_end = sdf_next,
                    wall_margin = 0.25 * cfg.h0,
                )
                gcl = compute_gcl_residuals(step)
                max_gcl_err = max(max_gcl_err, gcl.max_rel)

                state_next = EulerState(backend, n)
                imex_res = advance_imex_step!(state_next, state, step, imex_cfg)
                @test imex_res.pcg_result.converged
                commit_active_motion!(active, step)

                state, astats = adapt_active_set!(
                    active, state_next, eos, ref, dom, sdf_next, cfg;
                    step = step,
                    enable_spawn = true,
                    enable_prune = true,
                    enable_sliver_cull = true,
                    enable_body_refine = true,
                )
                total_spawned += Int(astats.n_spawned)
                total_pruned += Int(astats.n_pruned)
                max_fs_err = max(max_fs_err, m6c_freestream_error(state, eos, ref))

                x_cyl = x_next
                sdf_cur = sdf_next
            end

            @test max_gcl_err < 1.0e-13
            @test max_fs_err < 1.0e-12
            @test total_spawned > 0
            @test total_pruned > 0
        end

        @testset "Gate 1b: Supersonic Ma=2.0 Unbounded Translating Body & Bounded DOF Plateau ($(nameof(typeof(backend))))" begin
            rho_inf = 1.0
            p_inf = 1.0
            c_inf = eos_sound_speed(eos, rho_inf, p_inf)
            ref = ActiveSetReference(rho_inf, 0.0, 0.0, 0.0, p_inf, eos; L_ref = 0.30, U_ref = 2.0 * c_inf)

            dom = unbounded_slab_domain(0.0, 0.05; z_tag = FACE_PERIODIC)
            R_cyl = 0.15
            D_cyl = 2.0 * R_cyl
            cfg = ActiveSetConfig(
                h0 = 0.06, growth_rate = 0.25, h_max = 0.28,
                collar_layers = 3, guard_hops = 2, prune_deadband_hops = 2,
                eps_grow = 3.0e-3, eps_prune = 1.0e-3, prune_hyst_steps = 3,
                far_coarsen_factor = 0.52,
                max_wake_distance = 3.0 * D_cyl,
                lloyd_sweeps = 2,
            )

            x_cyl = 0.0
            sdf_cur = CylinderObstacleSDF(x_cyl, 0.0, 0.025, 0.0, 0.0, 1.0, R_cyl)
            active = bootstrap_active_collar(backend, sdf_cur, dom, cfg)
            n_init = length(active)
            x_max_init = Float64(maximum(active.gen_x))
            x_min_init = Float64(minimum(active.gen_x))

            state = EulerState(backend, n_init)
            initialize_uniform_state!(state, eos, rho_inf, 0.0, 0.0, 0.0, p_inf)

            fv_cfg = ExplicitFVConfig(
                eos = eos,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(rho_inf, 0.0, 0.0, 0.0, p_inf),
                wall_bc = SlipAdiabaticWallBC(),
            )

            U_body = 2.0 * c_inf
            dt = 0.008
            n_steps = 120
            total_spawned = 0
            total_pruned = 0
            total_merged = 0
            dof_history = Int[]
            max_leading_front_err = 0.0

            for it in 1:n_steps
                x_next = x_cyl + U_body * dt
                sdf_next = CylinderObstacleSDF(x_next, 0.0, 0.025, 0.0, 0.0, 1.0, R_cyl)

                step_ref = build_active_static_step(active, dt, dom; sdf = sdf_cur)
                vx, vy, vz = m6c_compute_quasilagrangian_vel(backend, active, state, step_ref, eos, dt; beta_lloyd = 0.20)

                step = build_active_moving_step(
                    active, vx, vy, vz, dt, dom;
                    sdf_start = sdf_cur,
                    sdf_end = sdf_next,
                    wall_margin = 0.25 * cfg.h0,
                )
                state_next = EulerState(backend, length(active))
                advance_explicit_fv_step!(state_next, state, step, fv_cfg)
                commit_active_motion!(active, step)

                state, astats = adapt_active_set!(
                    active, state_next, eos, ref, dom, sdf_next, cfg;
                    step = step,
                    enable_spawn = true,
                    enable_prune = true,
                    enable_sliver_cull = true,
                    enable_body_refine = true,
                    enable_far_coarsen = true,
                )
                total_spawned += Int(astats.n_spawned)
                total_pruned += Int(astats.n_pruned)
                total_merged += Int(astats.n_slivers_merged)

                if it >= 10 && it % 10 == 0
                    s_chk = build_active_static_step(active, dt, dom; sdf = sdf_next)
                    pr_c = PrimitiveState(backend, length(active))
                    conserved_to_primitive!(pr_c, state, eos)
                    p_ch = to_host(pr_c.p)
                    gx_ch = to_host(active.gen_x)
                    tags_c = to_host(s_chk.graph_mid.face_tag)
                    owners_c = to_host(s_chk.graph_mid.face_owner)
                    for f in eachindex(tags_c)
                        if tags_c[f] == FACE_OPEN
                            c = Int(owners_c[f])
                            if gx_ch[c] >= x_next
                                max_leading_front_err = max(max_leading_front_err, abs(p_ch[c] - p_inf) / p_inf)
                            end
                        end
                    end
                end

                push!(dof_history, length(active))
                x_cyl = x_next
                sdf_cur = sdf_next
            end

            synchronize_backend(backend)
            prim_final = PrimitiveState(backend, length(active))
            conserved_to_primitive!(prim_final, state, eos)
            p_final = to_host(prim_final.p)
            rho_final = to_host(prim_final.rho)
            gx_final = to_host(active.gen_x)
            n_mid = dof_history[div(n_steps, 2)]
            n_end = dof_history[end]

            @test x_cyl > x_max_init + 4.0 * D_cyl
            @test minimum(gx_final) > x_min_init + D_cyl
            @test total_spawned > 40
            @test total_pruned > 20
            @test total_merged > 10
            @test maximum(gx_final) > x_cyl + R_cyl
            @test minimum(rho_final) > 0.0
            @test minimum(p_final) > 0.0
            @test maximum(p_final) > 2.5 * p_inf
            @test max_leading_front_err < 1.0e-3
            @test abs(n_end - n_mid) <= max(60, round(Int, 0.35 * n_end))
        end

        @testset "Gate 1c: Subsonic Ma=0.1 IMEX Unbounded Translating Body ($(nameof(typeof(backend))))" begin
            rho_inf = 1.0
            p_inf = 10.0
            c_inf = eos_sound_speed(eos, rho_inf, p_inf)
            U_body = 0.1 * c_inf
            ref = ActiveSetReference(rho_inf, 0.0, 0.0, 0.0, p_inf, eos; L_ref = 0.40, U_ref = U_body)

            dom = unbounded_slab_domain(0.0, 0.05; z_tag = FACE_PERIODIC)
            R_cyl = 0.20
            cfg = ActiveSetConfig(
                h0 = 0.08, growth_rate = 0.25, h_max = 0.40,
                collar_layers = 3, guard_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, prune_hyst_steps = 3,
                lloyd_sweeps = 2,
            )

            x_cyl = 0.0
            sdf_cur = CylinderObstacleSDF(x_cyl, 0.0, 0.025, 0.0, 0.0, 1.0, R_cyl)
            active = bootstrap_active_collar(backend, sdf_cur, dom, cfg)
            n_init = length(active)
            state = EulerState(backend, n_init)
            initialize_uniform_state!(state, eos, rho_inf, 0.0, 0.0, 0.0, p_inf)

            fv_cfg = ExplicitFVConfig(
                eos = eos,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(rho_inf, 0.0, 0.0, 0.0, p_inf),
                wall_bc = SlipAdiabaticWallBC(),
            )
            imex_cfg = IMEXConfig(fv_cfg; cfl_stiff_lo = 0.4, cfl_stiff_hi = 1.2, pcg_rtol = 1.0e-10)

            dt = 0.06
            max_cfl_a_seen = 0.0

            total_spawned = 0
            all_converged = true
            max_front_err = 0.0

            for it in 1:24
                x_next = x_cyl + U_body * dt
                sdf_next = CylinderObstacleSDF(x_next, 0.0, 0.025, 0.0, 0.0, 1.0, R_cyl)

                step_ref = build_active_static_step(active, dt, dom; sdf = sdf_cur)
                vx, vy, vz = m6c_compute_quasilagrangian_vel(backend, active, state, step_ref, eos, dt; beta_lloyd = 0.20)
                step = build_active_moving_step(
                    active, vx, vy, vz, dt, dom;
                    sdf_start = sdf_cur,
                    sdf_end = sdf_next,
                    wall_margin = 0.25 * cfg.h0,
                )

                state_next = EulerState(backend, length(active))
                imex_res = advance_imex_step!(state_next, state, step, imex_cfg)
                all_converged &= imex_res.pcg_result.converged
                max_cfl_a_seen = max(max_cfl_a_seen, imex_res.max_cfl_a)
                commit_active_motion!(active, step)

                state, astats = adapt_active_set!(
                    active, state_next, eos, ref, dom, sdf_next, cfg;
                    step = step,
                    enable_spawn = true,
                    enable_prune = true,
                    enable_sliver_cull = true,
                    enable_body_refine = true,
                )
                total_spawned += Int(astats.n_spawned)
                if it >= 6 && it % 6 == 0
                    s_chk = build_active_static_step(active, dt, dom; sdf = sdf_next)
                    max_front_err = max(max_front_err, m6c_max_frontier_pressure_err(state, s_chk, eos, p_inf))
                end

                x_cyl = x_next
                sdf_cur = sdf_next
            end

            synchronize_backend(backend)
            prim_final = PrimitiveState(backend, length(active))
            conserved_to_primitive!(prim_final, state, eos)
            p_final = to_host(prim_final.p)

            @test all_converged
            @test max_cfl_a_seen > 5.0
            @test total_spawned > 50
            @test minimum(p_final) > 0.0
            @test maximum(p_final) > p_inf
            @test max_front_err < 1.0e-3
        end

        @testset "Gate 2: Unbounded Self-Growing Blast / Acoustic Wave Front ($(nameof(typeof(backend))))" begin
            rho_inf = 1.0
            p_inf = 1.0
            c_inf = eos_sound_speed(eos, rho_inf, p_inf)
            ref = ActiveSetReference(rho_inf, 0.0, 0.0, 0.0, p_inf, eos; L_ref = 0.20)

            dom = unbounded_slab_domain(0.0, 0.05; z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(
                h0 = 0.08, growth_rate = 0.20, h_max = 0.20,
                collar_layers = 3, guard_hops = 3,
                eps_grow = 2.0e-4, eps_prune = 5.0e-5, prune_hyst_steps = 4,
                lloyd_sweeps = 2,
            )

            active = bootstrap_active_region(backend, (0.0, 0.0, 0.025), 0.16, dom, cfg)
            n0 = length(active)
            gx0 = to_host(active.gen_x)
            gy0 = to_host(active.gen_y)
            r_cloud_init = maximum(sqrt.(gx0 .^ 2 .+ gy0 .^ 2))

            state = EulerState(backend, n0)
            rho_h = [rho_inf * (1.0 + 0.15 * exp(-((gx0[i]^2 + gy0[i]^2) / (0.09^2)))) for i in 1:n0]
            p_h = [p_inf * (1.0 + 0.40 * exp(-((gx0[i]^2 + gy0[i]^2) / (0.09^2)))) for i in 1:n0]
            z_h = zeros(Float64, n0)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_h),
                to_device(backend, z_h),
                to_device(backend, z_h),
                to_device(backend, z_h),
                to_device(backend, p_h),
            )

            step0 = build_active_static_step(active, 0.01, dom)
            tot0 = m6c_excess_totals(state, step0.vol_mid, eos, ref)

            fv_cfg = ExplicitFVConfig(
                eos = eos,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(rho_inf, 0.0, 0.0, 0.0, p_inf),
                wall_bc = SlipAdiabaticWallBC(),
            )

            dt = 0.015
            n_steps = 45
            max_front_err = 0.0
            for it in 1:n_steps
                step = build_active_static_step(active, dt, dom)
                state_next = EulerState(backend, length(active))
                advance_explicit_fv_step!(state_next, state, step, fv_cfg)
                state, _ = adapt_active_set!(
                    active, state_next, eos, ref, dom, EmptySDF(), cfg;
                    step = step,
                    enable_spawn = true,
                    enable_prune = false,
                    enable_sliver_cull = true,
                    enable_body_refine = false,
                )
                if it % 5 == 0
                    s_chk = build_active_static_step(active, dt, dom)
                    max_front_err = max(max_front_err, m6c_max_frontier_pressure_err(state, s_chk, eos, p_inf))
                end
            end

            step_f = build_active_static_step(active, dt, dom)
            tot_f = m6c_excess_totals(state, step_f.vol_mid, eos, ref)
            gxf = to_host(active.gen_x)
            gyf = to_host(active.gen_y)
            r_cloud_final = maximum(sqrt.(gxf .^ 2 .+ gyf .^ 2))
            r_wave_est = c_inf * (n_steps * dt)

            @test r_cloud_final > 1.7 * r_cloud_init
            @test r_cloud_final > r_wave_est + 0.15
            @test max_front_err < 1.0e-3
            @test abs(tot_f.mass - tot0.mass) / max(abs(tot0.mass), 1.0e-12) < 1.0e-2
            @test abs(tot_f.energy - tot0.energy) / max(abs(tot0.energy), 1.0e-12) < 1.0e-2
        end

        @testset "Gate 3: Confined Channel Opposing Front Welding ($(nameof(typeof(backend))))" begin
            rho_b = 1.0
            p_b = 5.0
            ref = ActiveSetReference(rho_b, 0.25, 0.0, 0.0, p_b, eos; L_ref = 0.40)
            dom = unbounded_channel_domain(-0.24, 0.24, 0.0, 0.05; y_tag = FACE_SOLID_WALL, z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(
                h0 = 0.08, growth_rate = 0.15, h_max = 0.12,
                collar_layers = 2, guard_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, prune_hyst_steps = 4,
                dedup_factor = 0.55, sliver_min_factor = 0.35, lloyd_sweeps = 0,
            )

            xs = Float64[]
            ys = Float64[]
            zs = Float64[]
            hs = Float64[]
            for ix in 0:2
                for iy in 0:5
                    y = -0.20 + 0.08 * iy
                    push!(xs, -0.36 + 0.08 * ix); push!(ys, y); push!(zs, 0.025); push!(hs, 0.08)
                    push!(xs,  0.20 + 0.08 * ix); push!(ys, y); push!(zs, 0.025); push!(hs, 0.08)
                end
            end
            n0 = length(xs)
            active = ActiveSetState(
                to_device(backend, xs),
                to_device(backend, ys),
                to_device(backend, zs),
                to_device(backend, hs),
                to_device(backend, UInt64.(1:n0)),
                zeros_device(backend, Int32, n0),
                UInt64(n0 + 1),
                zeros_device(backend, Float64, 0),
                zeros_device(backend, Float64, 0),
                zeros_device(backend, Float64, 0),
            )
            update_virtual_ambient_sites!(active, dom, EmptySDF(), cfg)
            state = EulerState(backend, n0)
            initialize_uniform_state!(state, eos, ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base)

            fv_cfg = ExplicitFVConfig(
                eos = eos,
                open_bc = UniformOpenBC(ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base),
                wall_bc = SlipAdiabaticWallBC(),
            )
            imex_cfg = IMEXConfig(fv_cfg; cfl_stiff_lo = 0.2, cfl_stiff_hi = 0.6, pcg_rtol = 1.0e-12)

            step_init = build_active_static_step(active, 0.02, dom)
            n_open_init = Int(step_init.graph_mid.n_open_faces)

            max_fs_err = 0.0
            all_converged = true
            dt = 0.02
            for _ in 1:6
                n = length(active)
                gx_h = to_host(active.gen_x)
                vx_h = [x < 0.0 ? 1.5 : -1.5 for x in gx_h]
                vx = to_device(backend, vx_h)
                vy = zeros_device(backend, Float64, n)
                vz = zeros_device(backend, Float64, n)

                step = build_active_moving_step(active, vx, vy, vz, dt, dom)
                state_next = EulerState(backend, n)
                imex_res = advance_imex_step!(state_next, state, step, imex_cfg)
                all_converged &= imex_res.pcg_result.converged
                commit_active_motion!(active, step)

                state, _ = adapt_active_set!(
                    active, state_next, eos, ref, dom, EmptySDF(), cfg;
                    step = step,
                    enable_spawn = false,
                    enable_prune = false,
                    enable_sliver_cull = true,
                    enable_body_refine = false,
                )
                max_fs_err = max(max_fs_err, m6c_freestream_error(state, eos, ref))
            end

            step_final = build_active_static_step(active, dt, dom)
            n_open_final = Int(step_final.graph_mid.n_open_faces)
            tags_f = to_host(step_final.graph_mid.face_tag)
            owners_f = to_host(step_final.graph_mid.face_owner)
            nbrs_f = to_host(step_final.graph_mid.face_neighbor)
            dists_f = to_host(step_final.face_dist)
            ch_f = to_host(active.cell_h)
            min_spacing_ratio = Inf
            for f in eachindex(tags_f)
                if (tags_f[f] == FACE_INTERIOR || tags_f[f] == FACE_PERIODIC) && owners_f[f] != nbrs_f[f]
                    h_loc = 0.5 * (ch_f[owners_f[f]] + ch_f[nbrs_f[f]])
                    min_spacing_ratio = min(min_spacing_ratio, dists_f[f] / h_loc)
                end
            end

            @test all_converged
            @test n_open_final < n_open_init
            @test max_fs_err < 1.0e-12
            @test min_spacing_ratio >= cfg.sliver_min_factor - 1.0e-9
        end
    end
end
