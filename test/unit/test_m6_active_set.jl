using Test
using CUDA
using Typhoon

function m6u_available_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function m6u_check_reciprocity_and_closure(
    backend,
    active::ActiveSetState,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
)
    n_cells = length(active)
    h_max = Float64(maximum(active.cell_h))
    ws = PolyhedronWorkspace(backend, n_cells; max_planes = DEFAULT_MAX_PLANES, max_vertices = 128)
    metrics = PolyhedronMetrics(backend, n_cells; max_planes = DEFAULT_MAX_PLANES)
    status = zeros_device(backend, Int32, n_cells)

    build_voronoi_cells!(
        ws, metrics, status,
        active.gen_x, active.gen_y, active.gen_z, domain;
        sdf = sdf,
        mirror_band = 3.5 * h_max,
        ambient_x = active.amb_x,
        ambient_y = active.amb_y,
        ambient_z = active.amb_z,
        init_radius = max(12.0 * h_max, 1.0),
    )
    synchronize_backend(backend)

    @test Int(maximum(abs.(status))) == 0
    @test Float64(minimum(metrics.volume)) > 0.0
    @test all(isfinite, to_host(metrics.volume))

    rec = check_face_reciprocity(ws, metrics)
    @test rec.unmatched == 0
    @test rec.max_rel_area_err < 1.0e-12
    @test rec.max_normal_err < 1.0e-12
    @test rec.max_centroid_err < 1.0e-12

    graph = extract_face_graph(ws, metrics)
    closure = compute_csr_closure_residuals(graph)
    surf = to_host(metrics.surface_area)
    max_rel_closure = maximum(to_host(closure) ./ max.(surf, 1.0e-30))
    @test max_rel_closure < 1.0e-12

    return (ws = ws, metrics = metrics, graph = graph)
end

function m6u_excess_totals(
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
        momx = sum(v .* (rhou .- rhou_b)),
        momy = sum(v .* (rhov .- rhov_b)),
        momz = sum(v .* (rhow .- rhow_b)),
        energy = sum(v .* (rhoE .- rhoE_b)),
    )
end

function m6u_freestream_max_error(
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

@testset "M6 Self-Growing Active-Set Unit Tests" begin
    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.0, Pr = 0.72)
    ref = ActiveSetReference(1.2, 0.35, -0.15, 0.10, 1.5, eos; L_ref = 1.0)
    backends = m6u_available_backends()

    @testset "Morton Poisson-Disk Filter Determinism & Spacing" begin
        dom = unbounded_domain()
        xs = Float64[]
        ys = Float64[]
        zs = Float64[]
        hs = Float64[]
        for i in 1:400
            ang = 0.37 * i
            rad = 0.05 + 0.002 * i
            push!(xs, rad * cos(ang))
            push!(ys, rad * sin(ang))
            push!(zs, 0.15 * sin(0.19 * i))
            push!(hs, 0.12 + 0.04 * (i % 3))
            if i % 5 == 0
                push!(xs, xs[end] + 1.0e-4)
                push!(ys, ys[end] - 1.0e-4)
                push!(zs, zs[end])
                push!(hs, hs[end])
            end
        end

        ref_pts = nothing
        for backend in backends
            ax, ay, az, ah = morton_poisson_disk_filter(
                to_device(backend, xs),
                to_device(backend, ys),
                to_device(backend, zs),
                to_device(backend, hs),
                dom;
                min_spacing_factor = 0.60,
            )
            synchronize_backend(backend)
            hx = to_host(ax)
            hy = to_host(ay)
            hz = to_host(az)
            hh = to_host(ah)
            @test length(hx) > 20
            @test length(hx) < length(xs)

            min_ratio = Inf
            for i in 1:length(hx)
                for j in (i + 1):length(hx)
                    d = sqrt((hx[i] - hx[j])^2 + (hy[i] - hy[j])^2 + (hz[i] - hz[j])^2)
                    r_lim = 0.60 * 0.5 * (hh[i] + hh[j])
                    min_ratio = min(min_ratio, d / r_lim)
                end
            end
            @test min_ratio >= 1.0 - 1.0e-12

            if ref_pts === nothing
                ref_pts = (hx, hy, hz, hh)
            else
                @test length(hx) == length(ref_pts[1])
                @test maximum(abs.(hx .- ref_pts[1])) == 0.0
                @test maximum(abs.(hy .- ref_pts[2])) == 0.0
                @test maximum(abs.(hz .- ref_pts[3])) == 0.0
                @test maximum(abs.(hh .- ref_pts[4])) == 0.0
            end

            xs_far = vcat(xs, [40.0 + 0.07 * k for k in 1:40])
            ys_far = vcat(ys, [0.05 * sin(k) for k in 1:40])
            zs_far = vcat(zs, zeros(40))
            hs_far = vcat(hs, fill(0.12, 40))
            bx, by, bz, bh = morton_poisson_disk_filter(
                to_device(backend, xs_far),
                to_device(backend, ys_far),
                to_device(backend, zs_far),
                to_device(backend, hs_far),
                dom;
                min_spacing_factor = 0.60,
                world_quantum = 0.005,
            )
            ax_q, ay_q, az_q, _ = morton_poisson_disk_filter(
                to_device(backend, xs),
                to_device(backend, ys),
                to_device(backend, zs),
                to_device(backend, hs),
                dom;
                min_spacing_factor = 0.60,
                world_quantum = 0.005,
            )
            synchronize_backend(backend)
            near_mask = to_host(bx) .< 10.0
            near_x = sort(to_host(bx)[near_mask])
            orig_x = sort(to_host(ax_q))
            @test length(near_x) == length(orig_x)
            @test maximum(abs.(near_x .- orig_x)) == 0.0
        end
    end

    for backend in backends
        @testset "Bootstrap Collar & Virtual-Ambient Reciprocity ($(nameof(typeof(backend))))" begin
            dom3 = unbounded_domain()
            sphere = SphereObstacleSDF(0.25, -0.1, 0.15, 0.25)
            cfg3 = ActiveSetConfig(h0 = 0.12, growth_rate = 0.25, h_max = 0.6, collar_layers = 3, lloyd_sweeps = 2)
            active3 = bootstrap_active_collar(backend, sphere, dom3, cfg3)
            @test length(active3) > 60
            @test length(active3.amb_x) > 40
            res3 = m6u_check_reciprocity_and_closure(backend, active3, dom3, sphere)
            @test res3.graph.n_open_faces > Int32(0)
            @test res3.graph.n_solid_wall_faces > Int32(0)

            dom_slab = unbounded_slab_domain(0.0, 0.04; z_tag = FACE_PERIODIC)
            cyl = CylinderObstacleSDF(0.0, 0.0, 0.02, 0.0, 0.0, 1.0, 0.20)
            cfg_slab = ActiveSetConfig(h0 = 0.08, growth_rate = 0.25, h_max = 0.5, collar_layers = 4, lloyd_sweeps = 2)
            active_slab = bootstrap_active_collar(backend, cyl, dom_slab, cfg_slab)
            @test length(active_slab) > 40
            res_slab = m6u_check_reciprocity_and_closure(backend, active_slab, dom_slab, cyl)
            @test res_slab.graph.n_open_faces > Int32(0)
            @test res_slab.graph.n_solid_wall_faces > Int32(0)
            @test res_slab.graph.n_periodic_faces > Int32(0)
        end

        @testset "Perturbation Sensor S_i Accuracy ($(nameof(typeof(backend))))" begin
            dom = unbounded_slab_domain(0.0, 0.04; z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(h0 = 0.08, growth_rate = 0.20, h_max = 0.4, collar_layers = 3, lloyd_sweeps = 1)
            active = bootstrap_active_region(backend, (0.0, 0.0, 0.02), 0.16, dom, cfg)
            step = build_active_static_step(active, 0.01, dom)
            n = length(active)

            state = EulerState(backend, n)
            initialize_uniform_state!(state, eos, ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base)
            sensor = zeros_device(backend, Float64, n)
            compute_perturbation_sensor!(sensor, state, step, eos, ref)
            synchronize_backend(backend)
            @test Float64(maximum(sensor)) < 1.0e-12

            gx_h = to_host(active.gen_x)
            gy_h = to_host(active.gen_y)
            rho_h = fill(ref.rho_base, n)
            u_h = fill(ref.u_base, n)
            v_h = fill(ref.v_base, n)
            w_h = fill(ref.w_base, n)
            p_h = fill(ref.p_base, n)
            for i in 1:n
                if gx_h[i]^2 + gy_h[i]^2 < 0.01
                    p_h[i] = ref.p_base * 1.10
                end
            end
            set_primitive_state!(
                state,
                eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )
            compute_perturbation_sensor!(sensor, state, step, eos, ref)
            synchronize_backend(backend)
            s_h = to_host(sensor)
            @test maximum(s_h) >= 0.099
            @test minimum(s_h) < 1.0e-12
        end

        @testset "Guard-Band Spawning Conservation & Zero Free-Stream Pulse ($(nameof(typeof(backend))))" begin
            dom = unbounded_slab_domain(0.0, 0.04; z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(
                h0 = 0.08, growth_rate = 0.25, h_max = 0.4,
                collar_layers = 2, guard_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, prune_hyst_steps = 3,
                lloyd_sweeps = 1,
            )
            active = bootstrap_active_region(backend, (0.0, 0.0, 0.02), 0.08, dom, cfg)
            step0 = build_active_static_step(active, 0.01, dom)
            n0 = length(active)

            state = EulerState(backend, n0)
            gx_h = to_host(active.gen_x)
            gy_h = to_host(active.gen_y)
            rho_h = [ref.rho_base * (1.0 + 0.05 * exp(-25.0 * (gx_h[i]^2 + gy_h[i]^2))) for i in 1:n0]
            u_h = fill(ref.u_base, n0)
            v_h = fill(ref.v_base, n0)
            w_h = fill(ref.w_base, n0)
            p_h = [ref.p_base * (1.0 + 0.08 * exp(-25.0 * (gx_h[i]^2 + gy_h[i]^2))) for i in 1:n0]
            set_primitive_state!(
                state,
                eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )
            tot_before = m6u_excess_totals(state, step0.vol_mid, eos, ref)

            state1, stats = adapt_active_set!(
                active, state, eos, ref, dom, EmptySDF(), cfg;
                step = step0, enable_prune = false, enable_sliver_cull = false,
            )
            @test stats.n_spawned > Int32(0)
            @test stats.n_after == stats.n_before + stats.n_spawned

            res1 = m6u_check_reciprocity_and_closure(backend, active, dom, EmptySDF())
            tot_after = m6u_excess_totals(state1, res1.metrics.volume, eos, ref)
            @test abs(tot_after.mass - tot_before.mass) / max(abs(tot_before.mass), 1.0e-12) < 1.0e-12
            @test abs(tot_after.energy - tot_before.energy) / max(abs(tot_before.energy), 1.0e-12) < 1.0e-12

            cyl0 = CylinderObstacleSDF(0.0, 0.0, 0.02, 0.0, 0.0, 1.0, 0.18)
            active_fs = bootstrap_active_collar(backend, cyl0, dom, cfg)
            n_fs = length(active_fs)
            state_fs = EulerState(backend, n_fs)
            initialize_uniform_state!(state_fs, eos, ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base)
            cyl1 = CylinderObstacleSDF(0.08, 0.0, 0.02, 0.0, 0.0, 1.0, 0.18)
            state_fs, stats_fs = adapt_active_set!(
                active_fs, state_fs, eos, ref, dom, cyl1, cfg;
                enable_prune = true, enable_sliver_cull = true,
            )
            @test stats_fs.n_spawned > Int32(0)
            @test m6u_freestream_max_error(state_fs, eos, ref) < 1.0e-13
        end

        @testset "Hysteresis Pruning & Collar Protection ($(nameof(typeof(backend))))" begin
            dom = unbounded_slab_domain(0.0, 0.04; z_tag = FACE_PERIODIC)
            cyl = CylinderObstacleSDF(0.0, 0.0, 0.02, 0.0, 0.0, 1.0, 0.18)
            cfg_big = ActiveSetConfig(
                h0 = 0.08, growth_rate = 0.20, h_max = 0.4,
                collar_layers = 5, guard_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, prune_hyst_steps = 3,
                lloyd_sweeps = 1,
            )
            active = bootstrap_active_collar(backend, cyl, dom, cfg_big)
            cfg_prune = ActiveSetConfig(
                h0 = 0.08, growth_rate = 0.20, h_max = 0.4,
                collar_layers = 2, guard_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, prune_hyst_steps = 3,
                lloyd_sweeps = 0,
            )
            state = EulerState(backend, length(active))
            initialize_uniform_state!(state, eos, ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base)

            state, s1 = adapt_active_set!(active, state, eos, ref, dom, cyl, cfg_prune; enable_spawn = false, enable_sliver_cull = false)
            @test s1.n_pruned == Int32(0)
            state, s2 = adapt_active_set!(active, state, eos, ref, dom, cyl, cfg_prune; enable_spawn = false, enable_sliver_cull = false)
            @test s2.n_pruned == Int32(0)
            state, s3 = adapt_active_set!(active, state, eos, ref, dom, cyl, cfg_prune; enable_spawn = false, enable_sliver_cull = false)
            @test s3.n_pruned > Int32(0)
            @test m6u_freestream_max_error(state, eos, ref) < 1.0e-13

            for _ in 1:6
                state, _ = adapt_active_set!(active, state, eos, ref, dom, cyl, cfg_prune; enable_spawn = false, enable_sliver_cull = false)
            end
            gx_h = to_host(active.gen_x)
            gy_h = to_host(active.gen_y)
            min_r = minimum(sqrt.(gx_h .^ 2 .+ gy_h .^ 2))
            @test min_r > cyl.radius
            @test length(active) >= 24
            @test m6u_freestream_max_error(state, eos, ref) < 1.0e-13

            active_db = bootstrap_active_region(backend, (0.0, 0.0, 0.02), 0.10, dom, cfg_prune)
            n_db = length(active_db)
            gx_db = to_host(active_db.gen_x)
            gy_db = to_host(active_db.gen_y)
            st_db = EulerState(backend, n_db)
            p_db = [gx_db[i]^2 + gy_db[i]^2 < 0.01 ? ref.p_base * 1.15 : ref.p_base for i in 1:n_db]
            set_primitive_state!(
                st_db, eos,
                to_device(backend, fill(ref.rho_base, n_db)),
                to_device(backend, fill(ref.u_base, n_db)),
                to_device(backend, fill(ref.v_base, n_db)),
                to_device(backend, fill(ref.w_base, n_db)),
                to_device(backend, p_db),
            )
            for _ in 1:4
                st_db, _ = adapt_active_set!(active_db, st_db, eos, ref, dom, EmptySDF(), cfg_prune; enable_sliver_cull = false)
            end
            osc_events = 0
            for _ in 1:8
                st_db, s_db = adapt_active_set!(active_db, st_db, eos, ref, dom, EmptySDF(), cfg_prune; enable_sliver_cull = false)
                osc_events += Int(s_db.n_spawned) + Int(s_db.n_pruned)
            end
            @test osc_events == 0
        end

        @testset "Conservative Sliver Merging/Culling ($(nameof(typeof(backend))))" begin
            dom = unbounded_slab_domain(0.0, 0.04; z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(
                h0 = 0.10, growth_rate = 0.20, h_max = 0.4,
                collar_layers = 3, sliver_min_factor = 0.35, lloyd_sweeps = 1,
            )
            active = bootstrap_active_region(backend, (0.0, 0.0, 0.02), 0.20, dom, cfg)
            hx = to_host(active.gen_x)
            hy = to_host(active.gen_y)
            hz = to_host(active.gen_z)
            hh = to_host(active.cell_h)
            hid = to_host(active.gen_id)
            hqs = to_host(active.quiescent_steps)

            push!(hx, hx[1] + 0.008)
            push!(hy, hy[1] + 0.005)
            push!(hz, hz[1])
            push!(hh, hh[1])
            push!(hid, active.next_gen_id)
            push!(hqs, Int32(0))
            active.next_gen_id += UInt64(1)

            active.gen_x = to_device(backend, hx)
            active.gen_y = to_device(backend, hy)
            active.gen_z = to_device(backend, hz)
            active.cell_h = to_device(backend, hh)
            active.gen_id = to_device(backend, hid)
            active.quiescent_steps = to_device(backend, hqs)

            n = length(active)
            step_pre = build_active_static_step(active, 0.01, dom)
            state = EulerState(backend, n)
            rho_h = [1.1 + 0.2 * sin(2.0 * hx[i]) * cos(2.0 * hy[i]) for i in 1:n]
            u_h = [0.3 + 0.1 * hx[i] for i in 1:n]
            v_h = [-0.2 + 0.1 * hy[i] for i in 1:n]
            w_h = fill(0.05, n)
            p_h = [1.4 + 0.15 * cos(3.0 * hx[i]) for i in 1:n]
            set_primitive_state!(
                state,
                eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )
            tot_pre = compute_conserved_totals(state, step_pre.vol_mid)

            state_post, n_merged = cull_sliver_cells!(active, state, dom, EmptySDF(), cfg)
            @test n_merged >= 1
            step_post = build_active_static_step(active, 0.01, dom)
            tot_post = compute_conserved_totals(state_post, step_post.vol_mid)

            @test abs(tot_post.mass - tot_pre.mass) / tot_pre.mass < 1.0e-13
            @test abs(tot_post.mom_x - tot_pre.mom_x) / max(abs(tot_pre.mom_x), tot_pre.mass) < 1.0e-13
            @test abs(tot_post.mom_y - tot_pre.mom_y) / max(abs(tot_pre.mom_y), tot_pre.mass) < 1.0e-13
            @test abs(tot_post.mom_z - tot_pre.mom_z) / max(abs(tot_pre.mom_z), tot_pre.mass) < 1.0e-13
            @test abs(tot_post.energy - tot_pre.energy) / tot_pre.energy < 1.0e-13
            @test Float64(minimum(state_post.rho)) > 0.0
        end

        @testset "Automatic Opposing Front Welding & Non-Singular Helmholtz ($(nameof(typeof(backend))))" begin
            dom = unbounded_channel_domain(-0.24, 0.24, 0.0, 0.04; y_tag = FACE_SOLID_WALL, z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(h0 = 0.08, growth_rate = 0.20, h_max = 0.20, collar_layers = 2, lloyd_sweeps = 0)
            xs = Float64[]
            ys = Float64[]
            zs = Float64[]
            hs = Float64[]
            for ix in 0:2
                for iy in 0:5
                    y = -0.20 + 0.08 * iy
                    push!(xs, -0.36 + 0.08 * ix); push!(ys, y); push!(zs, 0.02); push!(hs, 0.08)
                    push!(xs,  0.20 + 0.08 * ix); push!(ys, y); push!(zs, 0.02); push!(hs, 0.08)
                end
            end
            n = length(xs)
            ids = UInt64.(1:n)
            active = ActiveSetState(
                to_device(backend, xs),
                to_device(backend, ys),
                to_device(backend, zs),
                to_device(backend, hs),
                to_device(backend, ids),
                zeros_device(backend, Int32, n),
                UInt64(n + 1),
                zeros_device(backend, Float64, 0),
                zeros_device(backend, Float64, 0),
                zeros_device(backend, Float64, 0),
            )
            update_virtual_ambient_sites!(active, dom, EmptySDF(), cfg)
            res_sep = m6u_check_reciprocity_and_closure(backend, active, dom, EmptySDF())
            @test res_sep.graph.n_open_faces > Int32(0)

            xs_weld = copy(xs)
            for i in 1:n
                xs_weld[i] += xs_weld[i] < 0.0 ? 0.16 : -0.16
            end
            active.gen_x = to_device(backend, xs_weld)
            update_virtual_ambient_sites!(active, dom, EmptySDF(), cfg)
            res_weld = m6u_check_reciprocity_and_closure(backend, active, dom, EmptySDF())
            @test res_weld.graph.n_open_faces < res_sep.graph.n_open_faces

            step_w = build_active_static_step(active, 0.02, dom)
            state_w = EulerState(backend, n)
            initialize_uniform_state!(state_w, eos, 1.0, 0.1, 0.0, 0.0, 10.0)
            fv_cfg = ExplicitFVConfig(eos = eos, open_bc = UniformOpenBC(1.0, 0.1, 0.0, 0.0, 10.0))
            imex_cfg = IMEXConfig(fv_cfg; cfl_stiff_lo = 0.05, cfl_stiff_hi = 0.2)
            state_next = EulerState(backend, n)
            imex_res = advance_imex_step!(state_next, state_w, step_w, imex_cfg)
            @test imex_res.pcg_result.converged
            @test Float64(maximum(abs.(state_next.rho .- 1.0))) < 1.0e-12
        end

        @testset "Moving Unbounded Active-Set GCL & Free-Stream ($(nameof(typeof(backend))))" begin
            dom = unbounded_domain()
            s0 = SphereObstacleSDF(0.0, 0.0, 0.0, 0.25)
            s1 = SphereObstacleSDF(0.02, -0.01, 0.01, 0.25)
            cfg = ActiveSetConfig(h0 = 0.12, growth_rate = 0.25, h_max = 0.5, collar_layers = 3, lloyd_sweeps = 1)
            active = bootstrap_active_collar(backend, s0, dom, cfg)
            n = length(active)
            vx = allocate_device(backend, Float64, n); fill!(vx, 0.4)
            vy = allocate_device(backend, Float64, n); fill!(vy, -0.2)
            vz = allocate_device(backend, Float64, n); fill!(vz, 0.2)
            dt = 0.05

            step = build_active_moving_step(
                active, vx, vy, vz, dt, dom;
                sdf_start = s0,
                sdf_end = s1,
                ambient_velocity = (0.4, -0.2, 0.2),
            )
            gcl = compute_gcl_residuals(step)
            @test gcl.max_rel < 1.0e-13

            state = EulerState(backend, n)
            state_exp = EulerState(backend, n)
            state_imex = EulerState(backend, n)
            initialize_uniform_state!(state, eos, ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base)

            fv_cfg = ExplicitFVConfig(
                eos = eos,
                open_bc = UniformOpenBC(ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base),
                wall_bc = CharacteristicWallBC(ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base),
            )
            advance_explicit_fv_step!(state_exp, state, step, fv_cfg)
            synchronize_backend(backend)
            @test m6u_freestream_max_error(state_exp, eos, ref) < 1.0e-13

            imex_cfg = IMEXConfig(fv_cfg; cfl_stiff_lo = 0.05, cfl_stiff_hi = 0.2)
            res_imex = advance_imex_step!(state_imex, state, step, imex_cfg)
            synchronize_backend(backend)
            @test res_imex.pcg_result.converged
            @test m6u_freestream_max_error(state_imex, eos, ref) < 1.0e-12
        end

        @testset "Post-Adapt Cached Volume Reuse ($(nameof(typeof(backend))))" begin
            dom = unbounded_domain()
            s0 = SphereObstacleSDF(0.0, 0.0, 0.0, 0.25)
            s1 = SphereObstacleSDF(0.015, -0.01, 0.005, 0.25)
            cfg = ActiveSetConfig(
                h0 = 0.14, growth_rate = 0.25, h_max = 0.5,
                collar_layers = 2, guard_hops = 1,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, lloyd_sweeps = 0,
            )
            active = bootstrap_active_collar(backend, s0, dom, cfg)
            n0 = length(active)
            state = EulerState(backend, n0)
            gx0 = to_host(active.gen_x)
            p_init = [gx0[i] > 0.0 ? ref.p_base * 1.12 : ref.p_base for i in 1:n0]
            set_primitive_state!(
                state, eos,
                to_device(backend, fill(ref.rho_base, n0)),
                to_device(backend, fill(ref.u_base, n0)),
                to_device(backend, fill(ref.v_base, n0)),
                to_device(backend, fill(ref.w_base, n0)),
                to_device(backend, p_init),
            )
            step0 = build_active_static_step(active, 0.02, dom; sdf = s0)
            state1, astats, step_post = adapt_active_set!(
                active, state, eos, ref, dom, s0, cfg;
                step = step0,
                enable_prune = false,
                return_step = true,
            )
            @test astats.n_spawned > Int32(0)
            @test step_post !== nothing
            @test length(step_post.vol_end) == length(active)

            step_fresh = build_active_static_step(active, 0.02, dom; sdf = s0)
            vol_diff = maximum(abs.(to_host(step_post.vol_end) .- to_host(step_fresh.vol_mid)))
            vol_ref = maximum(abs.(to_host(step_fresh.vol_mid)))
            @test vol_diff / max(vol_ref, 1.0e-30) < 1.0e-13

            n1 = length(active)
            vx = allocate_device(backend, Float64, n1); fill!(vx, 0.3)
            vy = allocate_device(backend, Float64, n1); fill!(vy, -0.2)
            vz = allocate_device(backend, Float64, n1); fill!(vz, 0.1)
            step_cached = build_active_moving_step(
                active, vx, vy, vz, 0.05, dom;
                sdf_start = s0,
                sdf_end = s1,
                ambient_velocity = (0.3, -0.2, 0.1),
                vol_start_cached = step_post.vol_end,
                compute_topology_stats = false,
            )
            step_uncached = build_active_moving_step(
                active, vx, vy, vz, 0.05, dom;
                sdf_start = s0,
                sdf_end = s1,
                ambient_velocity = (0.3, -0.2, 0.1),
                compute_topology_stats = false,
            )
            gcl_cached = compute_gcl_residuals(step_cached)
            @test gcl_cached.max_rel < 1.0e-13
            @test maximum(abs.(to_host(step_cached.vol_start) .- to_host(step_uncached.vol_start))) / max(vol_ref, 1.0e-30) < 1.0e-13
            @test maximum(abs.(to_host(step_cached.face_swept_vol) .- to_host(step_uncached.face_swept_vol))) < 1.0e-12
        end
    end
end
