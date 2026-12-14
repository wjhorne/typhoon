using Test
using CUDA
using KernelAbstractions
using Typhoon

function m13c_available_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function m13c_make_slab_lattice_active(
    backend,
    nx::Int,
    ny::Int,
    dom::AbstractDomain;
    jitter::Float64 = 0.0,
    seed::Int = 17,
)
    lx = dom.xmax - dom.xmin
    ly = dom.ymax - dom.ymin
    lz = dom.zmax - dom.zmin
    dx = lx / nx
    dy = ly / ny
    n = nx * ny
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    ch = Vector{Float64}(undef, n)
    h_base = sqrt(dx * dy)
    idx = 0
    s = UInt64(seed)
    for iy in 0:(ny - 1), ix in 0:(nx - 1)
        idx += 1
        s = s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        rx = (Float64((s >> 33) & UInt64(0x7fffffff)) / Float64(0x7fffffff) - 0.5) * 2.0 * jitter * dx
        s = s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        ry = (Float64((s >> 33) & UInt64(0x7fffffff)) / Float64(0x7fffffff) - 0.5) * 2.0 * jitter * dy
        gx[idx] = mod(dom.xmin + (ix + 0.5) * dx + rx - dom.xmin, lx) + dom.xmin
        gy[idx] = mod(dom.ymin + (iy + 0.5) * dy + ry - dom.ymin, ly) + dom.ymin
        gz[idx] = dom.zmin + 0.5 * lz
        ch[idx] = h_base
    end
    ids = collect(UInt64(1):UInt64(n))
    qs = zeros(Int32, n)
    cd = zeros(Int32, n)
    z0 = zeros_device(backend, Float64, 0)
    return ActiveSetState(
        to_device(backend, gx),
        to_device(backend, gy),
        to_device(backend, gz),
        to_device(backend, ch),
        to_device(backend, ids),
        to_device(backend, qs),
        to_device(backend, cd),
        UInt64(n + 1),
        z0,
        copy(z0),
        copy(z0),
    )
end

function m13c_init_isentropic_vortex!(
    state::EulerState,
    active::ActiveSetState,
    eos::IdealGasEOS,
    x0::Float64,
    y0::Float64,
    r0::Float64,
    u_inf::Float64,
    beta_v::Float64,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    gx = to_host(active.gen_x)
    gy = to_host(active.gen_y)
    n = length(gx)
    gamma = eos.gamma
    rho_h = Vector{Float64}(undef, n)
    u_h = Vector{Float64}(undef, n)
    v_h = Vector{Float64}(undef, n)
    w_h = zeros(Float64, n)
    p_h = Vector{Float64}(undef, n)
    coeff_T = (gamma - 1.0) * beta_v * beta_v / (8.0 * gamma * pi * pi)
    for i in 1:n
        dx = gx[i] - x0
        dy = gy[i] - y0
        r2 = (dx * dx + dy * dy) / (r0 * r0)
        ef = exp(0.5 * (1.0 - r2))
        du = -(beta_v / (2.0 * pi)) * (dy / r0) * ef
        dv = (beta_v / (2.0 * pi)) * (dx / r0) * ef
        T_loc = max(1.0 - coeff_T * exp(1.0 - r2), 0.1)
        rho_loc = T_loc^(1.0 / (gamma - 1.0))
        p_loc = rho_loc^gamma
        rho_h[i] = rho_loc
        u_h[i] = u_inf + du
        v_h[i] = dv
        p_h[i] = p_loc
    end
    set_primitive_state!(
        state, eos,
        to_device(backend, rho_h),
        to_device(backend, u_h),
        to_device(backend, v_h),
        to_device(backend, w_h),
        to_device(backend, p_h),
    )
    return state
end

function m13c_vortex_diagnostics(
    backend,
    state::EulerState,
    step::MovingVoronoiStep,
    eos::IdealGasEOS,
    slab_dz::Float64,
)
    n = length(state)
    prim = PrimitiveState(backend, n)
    conserved_to_primitive!(prim, state, eos)
    grads = PrimitiveGradients(backend, n)
    compute_wlsq_gradients!(
        grads, prim, step.graph_mid,
        step.gen_x_mid, step.gen_y_mid, step.gen_z_mid,
        step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
        step.face_dist,
    )
    synchronize_backend(backend)
    dv_dx = to_host(grads.dv_dx)
    du_dy = to_host(grads.du_dy)
    vol = to_host(step.vol_mid)
    omega_z = dv_dx .- du_dy
    peak_vort = maximum(omega_z)
    peak_idx = argmax(omega_z)
    h_cells = sqrt.(vol ./ slab_dz)
    core_mask = omega_z .> 0.35 * peak_vort
    h_core_min = minimum(h_cells[core_mask])
    h_core_mean = sum(h_cells[core_mask]) / max(count(core_mask), 1)
    peak_x = to_host(step.centroid_x_mid)[peak_idx]
    peak_y = to_host(step.centroid_y_mid)[peak_idx]
    cx = to_host(step.centroid_x_mid)
    cy = to_host(step.centroid_y_mid)
    core_circ = 0.0
    for i in eachindex(omega_z)
        dx = cx[i] - peak_x
        dy = cy[i] - peak_y
        if dx * dx + dy * dy <= (0.28)^2
            core_circ += max(omega_z[i], 0.0) * (vol[i] / slab_dz)
        end
    end
    return (
        peak_vort = peak_vort,
        h_core_min = h_core_min,
        h_core_mean = h_core_mean,
        circ_pos = core_circ,
        peak_x = peak_x,
    )
end

function m13c_run_vortex_case(
    backend,
    eos::IdealGasEOS,
    dom::AbstractDomain,
    sdf::AbstractFluidSDF;
    adapt::Bool,
    wake_decay::Float64 = 0.0,
    feature_cells::Int = 6,
    t_end::Float64 = 0.45,
)
    slab_dz = dom.zmax - dom.zmin
    r0 = 0.18
    u_inf = 0.80
    beta_v = 2.6
    active = m13c_make_slab_lattice_active(backend, 20, 10, dom; jitter = 0.03, seed = 17)
    cfg = ActiveSetConfig(
        h0 = 0.03, growth_rate = 0.20, h_max = 0.14,
        collar_layers = 1, guard_hops = 2, lloyd_sweeps = 0,
    )
    state = EulerState(backend, length(active))
    m13c_init_isentropic_vortex!(state, active, eos, 0.65, 0.50, r0, u_inf, beta_v)

    ref = ActiveSetReference(1.0, u_inf, 0.0, 0.0, 1.0, eos)
    base_flow = BaseFlowState(1.0, u_inf, 0.0, 0.0, 1.0)
    res_cfg = ResolutionConfig(
        :wmles;
        feature_cells = feature_cells,
        wake_decay = wake_decay,
        sgs_model = true,
        wall_model = true,
        shock_capturing = true,
        h_min = 0.024,
        h_max = 0.14,
        max_cells = 3000,
    )
    res_field = ResolutionField(backend, length(active))
    fv_cfg = ExplicitFVConfig(
        eos = eos,
        limiter = VenkatakrishnanLimiter(0.3),
        open_bc = UniformOpenBC(1.0, u_inf, 0.0, 0.0, 1.0),
        wall_bc = SlipAdiabaticWallBC(),
    )

    step0 = build_active_static_step(active, 1.0, dom; sdf = sdf)
    m0 = sum(to_host(step0.vol_mid) .* to_host(state.rho))
    e0 = sum(to_host(step0.vol_mid) .* to_host(state.rhoE))

    if adapt
        for _ in 1:4
            st_pre = build_active_static_step(active, 1.0, dom; sdf = sdf)
            compute_resolution_field!(res_field, state, st_pre, eos, base_flow, dom, sdf, res_cfg)
            state, _ = adapt_active_set!(
                active, state, eos, ref, dom, sdf, cfg;
                step = st_pre,
                res_config = res_cfg,
                res_field = res_field,
                enable_spawn = false,
                enable_prune = false,
                enable_topology_cleanup = false,
                enable_interior_split = true,
                refresh_ambient = false,
                cooldown_steps = 0,
                split_max_passes = 2,
            )
            m13c_init_isentropic_vortex!(state, active, eos, 0.65, 0.50, r0, u_inf, beta_v)
        end
        step0 = build_active_static_step(active, 1.0, dom; sdf = sdf)
        m0 = sum(to_host(step0.vol_mid) .* to_host(state.rho))
        e0 = sum(to_host(step0.vol_mid) .* to_host(state.rhoE))
    end

    t = 0.0
    it = 0
    total_splits = 0
    while t < t_end - 1.0e-12 && it < 60
        it += 1
        step_ref = build_active_static_step(active, 1.0, dom; sdf = sdf)
        dt_cfl = compute_explicit_dt(state, eos, step_ref; cfl = 0.45)
        dt = min(dt_cfl, t_end - t)

        n = length(active)
        prim = PrimitiveState(backend, n)
        conserved_to_primitive!(prim, state, eos)

        vx = allocate_device(backend, Float64, n)
        vy = allocate_device(backend, Float64, n)
        vz = allocate_device(backend, Float64, n)

        if adapt
            compute_resolution_field!(res_field, state, step_ref, eos, base_flow, dom, sdf, res_cfg; prim = prim)
            compute_metric_lloyd_velocity!(
                vx, vy, vz,
                prim.u, prim.v, prim.w,
                active.gen_x, active.gen_y, active.gen_z,
                step_ref, dt;
                h_target = res_field.h_target,
                beta_max = 0.25,
                metric_weight = 0.45,
                max_step_fraction = 0.20,
            )
        else
            copyto!(vx, prim.u)
            copyto!(vy, prim.v)
            copyto!(vz, prim.w)
        end

        step = build_active_moving_step(active, vx, vy, vz, dt, dom; sdf_start = sdf, sdf_end = sdf)
        state_next = EulerState(backend, n)
        advance_explicit_fv_ssprk2!(state_next, state, step, fv_cfg)
        commit_active_motion!(active, step)
        state = state_next

        if adapt && mod(it, 2) == 0
            st_post = build_active_static_step(active, 1.0, dom; sdf = sdf)
            compute_resolution_field!(res_field, state, st_post, eos, base_flow, dom, sdf, res_cfg)
            state, astats = adapt_active_set!(
                active, state, eos, ref, dom, sdf, cfg;
                step = st_post,
                res_config = res_cfg,
                res_field = res_field,
                enable_spawn = false,
                enable_prune = false,
                enable_topology_cleanup = false,
                enable_interior_split = true,
                refresh_ambient = false,
                cooldown_steps = 2,
                split_max_passes = 1,
            )
            total_splits += Int(astats.n_refined)
        end
        t += dt
    end

    step_f = build_active_static_step(active, 1.0, dom; sdf = sdf)
    mf = sum(to_host(step_f.vol_mid) .* to_host(state.rho))
    ef = sum(to_host(step_f.vol_mid) .* to_host(state.rhoE))
    diag = m13c_vortex_diagnostics(backend, state, step_f, eos, slab_dz)
    return (
        n_cells = length(active),
        total_splits = total_splits,
        peak_vort = diag.peak_vort,
        h_core_min = diag.h_core_min,
        h_core_mean = diag.h_core_mean,
        circ_pos = diag.circ_pos,
        mass_err = abs(mf - m0) / m0,
        energy_err = abs(ef - e0) / e0,
    )
end

@testset "M13 Phase 3 Adaptive Physics Meshing Credibility Gates" begin
    backends = m13c_available_backends()

    for backend in backends
        bname = nameof(typeof(backend))

        @testset "Gate 1: Coherent Wake Vortex Auto-Refinement & wake_decay Monotonicity ($bname)" begin
            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.0, Pr = 0.72)
            dom = extruded_slab_domain(0.0, 2.0, 0.0, 1.0, 0.0, 0.05; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            far_body = CylinderObstacleSDF(-1.5, 0.5, 0.025, 0.0, 0.0, 1.0, 0.15)

            res_coarse = m13c_run_vortex_case(backend, eos, dom, far_body; adapt = false, t_end = 0.45)
            res_adapt0 = m13c_run_vortex_case(backend, eos, dom, far_body; adapt = true, wake_decay = 0.0, feature_cells = 6, t_end = 0.45)
            res_decay_mid = m13c_run_vortex_case(backend, eos, dom, far_body; adapt = true, wake_decay = 0.15, feature_cells = 6, t_end = 0.45)
            res_decay_hi = m13c_run_vortex_case(backend, eos, dom, far_body; adapt = true, wake_decay = 0.45, feature_cells = 6, t_end = 0.45)

            @test res_adapt0.mass_err < 1.0e-12
            @test res_adapt0.energy_err < 1.0e-12
            @test res_adapt0.n_cells > res_coarse.n_cells
            @test res_adapt0.h_core_min < 0.055
            @test res_adapt0.h_core_mean < 0.75 * res_coarse.h_core_mean
            @test res_adapt0.peak_vort > 1.20 * res_coarse.peak_vort
            @test res_adapt0.circ_pos > 1.05 * res_coarse.circ_pos

            @test res_adapt0.h_core_mean < res_decay_mid.h_core_mean
            @test res_decay_mid.h_core_mean <= res_decay_hi.h_core_mean + 1.0e-3
            @test res_adapt0.n_cells > res_decay_mid.n_cells
            @test res_decay_mid.n_cells >= res_decay_hi.n_cells
        end

        @testset "Gate 2: Mach 2.5 Blunt-Body Bow-Shock & Entropy-Layer Auto-Refinement ($bname)" begin
            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.0, Pr = 0.72)
            rho_inf = 1.0
            p_inf = 1.0
            c_inf = eos_sound_speed(eos, rho_inf, p_inf)
            u_inf = 2.5 * c_inf
            R_cyl = 0.25
            slab_dz = 0.04

            dom = unbounded_slab_domain(0.0, slab_dz; z_tag = FACE_PERIODIC)
            sdf = CylinderObstacleSDF(0.0, 0.0, 0.5 * slab_dz, 0.0, 0.0, 1.0, R_cyl)
            cfg = ActiveSetConfig(
                h0 = 0.09, growth_rate = 0.15, h_max = 0.18,
                collar_layers = 4, guard_hops = 2, prune_deadband_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, prune_hyst_steps = 3,
                max_wake_distance = 1.4,
                lloyd_sweeps = 1,
            )
            active = bootstrap_active_collar(backend, sdf, dom, cfg)
            state = EulerState(backend, length(active))
            initialize_uniform_state!(state, eos, rho_inf, u_inf, 0.0, 0.0, p_inf)

            ref = ActiveSetReference(rho_inf, u_inf, 0.0, 0.0, p_inf, eos; L_ref = 2.0 * R_cyl, U_ref = u_inf)
            base_flow = BaseFlowState(rho_inf, u_inf, 0.0, 0.0, p_inf)
            res_cfg = ResolutionConfig(
                :wmles;
                feature_cells = 6,
                bl_cells = 10,
                shock_capturing = true,
                wall_model = true,
                sgs_model = true,
                h_min = 0.025,
                h_max = 0.18,
                max_cells = 2500,
            )
            res_field = ResolutionField(backend, length(active))
            fv_cfg = ExplicitFVConfig(
                eos = eos,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf),
                wall_bc = SlipAdiabaticWallBC(),
            )

            total_splits = 0
            t = 0.0
            t_end = 0.35
            it = 0
            while t < t_end - 1.0e-12 && it < 55
                it += 1
                step_cur = build_active_static_step(active, 1.0, dom; sdf = sdf)
                dt = min(compute_explicit_dt(state, eos, step_cur; cfl = 0.40), t_end - t)
                step_dt = with_dt(step_cur, dt)
                state_next = EulerState(backend, length(active))
                advance_explicit_fv_ssprk2!(state_next, state, step_dt, fv_cfg)
                state = state_next

                if mod(it, 3) == 0 || it == 5
                    compute_resolution_field!(res_field, state, step_dt, eos, base_flow, dom, sdf, res_cfg)
                    state, astats = adapt_active_set!(
                        active, state, eos, ref, dom, sdf, cfg;
                        step = step_dt,
                        res_config = res_cfg,
                        res_field = res_field,
                        enable_spawn = true,
                        enable_prune = true,
                        enable_interior_split = true,
                        cooldown_steps = 2,
                        split_max_passes = 2,
                    )
                    total_splits += Int(astats.n_refined)
                end
                t += dt
            end

            step_f = build_active_static_step(active, 1.0, dom; sdf = sdf)
            n_f = length(active)
            prim_f = PrimitiveState(backend, n_f)
            conserved_to_primitive!(prim_f, state, eos)
            compute_resolution_field!(res_field, state, step_f, eos, base_flow, dom, sdf, res_cfg; prim = prim_f)
            synchronize_backend(backend)

            rho_h = to_host(prim_f.rho)
            p_h = to_host(prim_f.p)
            psi_h = to_host(res_field.psi_shock)
            gx_h = to_host(active.gen_x)
            gy_h = to_host(active.gen_y)
            r_wall = sqrt.(gx_h .^ 2 .+ gy_h .^ 2) .- R_cyl
            vol_h = to_host(step_f.vol_mid)
            h_cells = sqrt.(vol_h ./ slab_dz)
            s_pert = abs.((1.0 / eos.gamma) .* log.(max.(p_h, 1.0e-30) ./ p_inf) .- log.(max.(rho_h, 1.0e-30) ./ rho_inf))

            shock_idx = findall(i -> psi_h[i] > 0.25, 1:n_f)
            entropy_idx = findall(i -> s_pert[i] > 0.05 && gx_h[i] < 0.35, 1:n_f)
            outer_idx = findall(i -> psi_h[i] < 0.05 && s_pert[i] < 0.01 && r_wall[i] > 0.45, 1:n_f)

            @test total_splits > 0
            @test maximum(p_h) > 4.5 * p_inf
            @test minimum(rho_h) > 0.0 && minimum(p_h) > 0.0
            @test !any(isnan, p_h)
            @test Float64(maximum(compute_csr_closure_residuals(step_f.graph_mid))) < 1.0e-12
            @test !isempty(shock_idx)
            @test !isempty(entropy_idx)
            @test !isempty(outer_idx)

            h_shock_mean = sum(h_cells[shock_idx]) / length(shock_idx)
            h_ent_mean = sum(h_cells[entropy_idx]) / length(entropy_idx)
            h_outer_mean = sum(h_cells[outer_idx]) / length(outer_idx)
            @test h_shock_mean < 0.78 * h_outer_mean
            @test h_ent_mean < 0.80 * h_outer_mean
        end

        @testset "Gate 3: Developing Channel Dual-BL Growth & Downstream Welding ($bname)" begin
            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.02, Pr = 0.72)
            rho_inf = 1.0
            u_inf = 0.75
            p_inf = 1.0
            slab_dz = 0.05
            dom = unbounded_channel_domain(-0.45, 0.45, 0.0, slab_dz; z_tag = FACE_PERIODIC)
            h0 = 0.09
            cfg = ActiveSetConfig(
                h0 = h0, growth_rate = 0.05, h_max = 0.12,
                collar_layers = 2, guard_hops = 2, prune_deadband_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, prune_hyst_steps = 4,
                dedup_factor = 0.55, sliver_min_factor = 0.30, lloyd_sweeps = 0,
            )

            xs = Float64[]; ys = Float64[]; zs = Float64[]; hs = Float64[]
            for ix in 0:11
                x = 0.05 + ix * h0
                for layer in 0:1
                    push!(xs, x); push!(ys, -0.45 + (0.5 + layer) * h0); push!(zs, 0.5 * slab_dz); push!(hs, h0)
                    push!(xs, x); push!(ys,  0.45 - (0.5 + layer) * h0); push!(zs, 0.5 * slab_dz); push!(hs, h0)
                end
            end
            n0 = length(xs)
            active = ActiveSetState(
                to_device(backend, xs),
                to_device(backend, ys),
                to_device(backend, zs),
                to_device(backend, hs),
                to_device(backend, collect(UInt64(1):UInt64(n0))),
                zeros_device(backend, Int32, n0),
                zeros_device(backend, Int32, n0),
                UInt64(n0 + 1),
                zeros_device(backend, Float64, 0),
                zeros_device(backend, Float64, 0),
                zeros_device(backend, Float64, 0),
            )
            update_virtual_ambient_sites!(active, dom, EmptySDF(), cfg)
            step0 = build_active_static_step(active, 1.0, dom)
            comp0 = allocate_device(backend, Int32, length(active))
            label_connected_components!(comp0, step0.graph_mid)
            @test length(unique(to_host(comp0))) == 2

            state = EulerState(backend, length(active))
            initialize_uniform_state!(state, eos, rho_inf, u_inf, 0.0, 0.0, p_inf)
            ref = ActiveSetReference(rho_inf, u_inf, 0.0, 0.0, p_inf, eos; L_ref = 0.90, U_ref = u_inf)
            base_flow = BaseFlowState(rho_inf, u_inf, 0.0, 0.0, p_inf)
            res_cfg = ResolutionConfig(
                :wmles;
                base_flow_tol = 1.0e-3,
                bl_cells = 8,
                wall_model = true,
                h_min = 0.06,
                h_max = 0.12,
                max_cells = 2500,
            )
            res_field = ResolutionField(backend, length(active))
            fv_cfg = ExplicitFVConfig(
                eos = eos,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf),
                wall_bc = NoSlipAdiabaticWallBC(),
            )

            welded = false
            for it in 1:35
                step_cur = build_active_static_step(active, 1.0, dom)
                dt = compute_explicit_dt(state, eos, step_cur; cfl = 0.35)
                step_dt = with_dt(step_cur, dt)
                state_next = EulerState(backend, length(active))
                advance_explicit_fv_ssprk2!(state_next, state, step_dt, fv_cfg)
                state = state_next

                if mod(it, 2) == 0
                    compute_resolution_field!(res_field, state, step_dt, eos, base_flow, dom, EmptySDF(), res_cfg)
                    state, _ = adapt_active_set!(
                        active, state, eos, ref, dom, EmptySDF(), cfg;
                        step = step_dt,
                        res_config = res_cfg,
                        res_field = res_field,
                        enable_spawn = true,
                        enable_prune = false,
                        enable_interior_split = false,
                        enable_topology_cleanup = true,
                        enable_pinhole_closing = true,
                        cooldown_steps = 2,
                    )
                    step_chk = build_active_static_step(active, 1.0, dom)
                    comp_c = allocate_device(backend, Int32, length(active))
                    label_connected_components!(comp_c, step_chk.graph_mid)
                    if length(unique(to_host(comp_c))) == 1
                        welded = true
                        break
                    end
                end
            end

            step_f = build_active_static_step(active, 1.0, dom)
            prim_f = PrimitiveState(backend, length(active))
            conserved_to_primitive!(prim_f, state, eos)
            synchronize_backend(backend)
            @test welded
            @test minimum(to_host(prim_f.rho)) > 0.0
            @test minimum(to_host(prim_f.p)) > 0.0
            @test !any(isnan, to_host(prim_f.p))
            @test Float64(maximum(compute_csr_closure_residuals(step_f.graph_mid))) < 1.0e-12
            imex_cfg = IMEXConfig(fv_cfg; cfl_stiff_lo = 0.2, cfl_stiff_hi = 0.5)
            st_imex = EulerState(backend, length(active))
            imex_res = advance_imex_step!(st_imex, state, with_dt(step_f, 0.02), imex_cfg)
            @test imex_res.pcg_result.converged
        end
    end
end
