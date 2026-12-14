using Test
using CUDA
using KernelAbstractions
using Typhoon

function m13i_available_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function m13i_make_lattice_active(
    backend,
    nx::Int,
    ny::Int,
    nz::Int,
    dom::AbstractDomain;
    jitter::Float64 = 0.0,
    seed::Int = 42,
)
    lx = dom.xmax - dom.xmin
    ly = dom.ymax - dom.ymin
    lz = dom.zmax - dom.zmin
    dx = lx / nx
    dy = ly / ny
    dz = lz / nz
    n = nx * ny * nz
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    ch = Vector{Float64}(undef, n)
    h_base = nz == 1 ? sqrt(dx * dy) : cbrt(dx * dy * dz)
    idx = 0
    s = UInt64(seed)
    for iz in 0:(nz - 1), iy in 0:(ny - 1), ix in 0:(nx - 1)
        idx += 1
        s = s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        rx = (Float64((s >> 33) & UInt64(0x7fffffff)) / Float64(0x7fffffff) - 0.5) * 2.0 * jitter * dx
        s = s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        ry = (Float64((s >> 33) & UInt64(0x7fffffff)) / Float64(0x7fffffff) - 0.5) * 2.0 * jitter * dy
        s = s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        rz = nz == 1 ? 0.0 : (Float64((s >> 33) & UInt64(0x7fffffff)) / Float64(0x7fffffff) - 0.5) * 2.0 * jitter * dz
        gx[idx] = mod(dom.xmin + (ix + 0.5) * dx + rx - dom.xmin, lx) + dom.xmin
        gy[idx] = mod(dom.ymin + (iy + 0.5) * dy + ry - dom.ymin, ly) + dom.ymin
        gz[idx] = nz == 1 ? (dom.zmin + 0.5 * lz) : (mod(dom.zmin + (iz + 0.5) * dz + rz - dom.zmin, lz) + dom.zmin)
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

function m13i_conserved_totals(state::EulerState, vol::AbstractVector{Float64})
    v = to_host(vol)
    return (
        vol = sum(v),
        mass = sum(v .* to_host(state.rho)),
        mx = sum(v .* to_host(state.rhou)),
        my = sum(v .* to_host(state.rhov)),
        mz = sum(v .* to_host(state.rhow)),
        energy = sum(v .* to_host(state.rhoE)),
    )
end

function m13i_rel_cons_err(t0, t1)
    scale_m = max(abs(t0.mass), 1.0)
    scale_p = max(sqrt(t0.mx^2 + t0.my^2 + t0.mz^2), scale_m)
    scale_e = max(abs(t0.energy), 1.0)
    return max(
        abs(t1.mass - t0.mass) / scale_m,
        abs(t1.mx - t0.mx) / scale_p,
        abs(t1.my - t0.my) / scale_p,
        abs(t1.mz - t0.mz) / scale_p,
        abs(t1.energy - t0.energy) / scale_e,
    )
end

function m13i_min_rho_p(state::EulerState, eos::IdealGasEOS)
    rho = to_host(state.rho)
    ru = to_host(state.rhou)
    rv = to_host(state.rhov)
    rw = to_host(state.rhow)
    re = to_host(state.rhoE)
    p = similar(rho)
    for i in eachindex(rho)
        p[i] = eos_pressure(eos, rho[i], ru[i], rv[i], rw[i], re[i])
    end
    return (min_rho = minimum(rho), min_p = minimum(p), any_nan = any(isnan, rho) || any(isnan, p))
end

@testset "M13 Phase 3 Interior Adaptation & Metric-Weighted Lloyd Unit Gates" begin
    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.0, Pr = 0.72)
    backends = m13i_available_backends()

    cpu_split_x = nothing
    cpu_split_rho = nothing
    cpu_lloyd_vx = nothing

    for backend in backends
        bname = nameof(typeof(backend))

        @testset "1. Conservative 2D-Slab & 3D Interior Splitting + Zero Ambient Mixing ($bname)" begin
            dom2 = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.05; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            active2 = m13i_make_lattice_active(backend, 10, 10, 1, dom2; jitter = 0.08, seed = 11)
            cfg2 = ActiveSetConfig(h0 = 0.04, growth_rate = 0.2, h_max = 0.25, collar_layers = 2, lloyd_sweeps = 0)
            step0 = build_active_static_step(active2, 1.0, dom2)
            n0 = length(active2)

            gx0 = to_host(active2.gen_x)
            gy0 = to_host(active2.gen_y)
            rho_h = [1.0 + 0.35 * sin(2pi * gx0[i]) * cos(2pi * gy0[i]) for i in 1:n0]
            u_h = [0.6 + 0.25 * cos(2pi * gy0[i]) for i in 1:n0]
            v_h = [-0.2 + 0.20 * sin(2pi * gx0[i]) for i in 1:n0]
            w_h = zeros(Float64, n0)
            p_h = [1.2 + 0.40 * exp(-25.0 * ((gx0[i] - 0.5)^2 + (gy0[i] - 0.5)^2)) for i in 1:n0]
            state2 = EulerState(backend, n0)
            set_primitive_state!(
                state2, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )

            ht_h = [((gx0[i] - 0.5)^2 + (gy0[i] - 0.5)^2 < 0.22^2) ? 0.04 : 0.12 for i in 1:n0]
            ht_d = to_device(backend, ht_h)
            tot0 = m13i_conserved_totals(state2, step0.vol_mid)

            state2_new, n_split2, n_rec2 = split_interior_cells!(
                active2, state2, ht_d, eos, dom2, EmptySDF(), cfg2;
                step = step0,
                split_ratio = 1.5,
                max_passes = 2,
                cooldown_steps = 3,
            )
            synchronize_backend(backend)
            step1 = build_active_static_step(active2, 1.0, dom2)
            tot1 = m13i_conserved_totals(state2_new, step1.vol_mid)
            pos1 = m13i_min_rho_p(state2_new, eos)

            @test n_split2 > 0
            @test n_rec2 == 0
            @test length(active2) == n0 + n_split2
            @test abs(tot1.vol - tot0.vol) / tot0.vol < 1.0e-13
            @test m13i_rel_cons_err(tot0, tot1) < 1.0e-13
            @test !pos1.any_nan && pos1.min_rho > 0.0 && pos1.min_p > 0.0
            @test Float64(maximum(compute_csr_closure_residuals(step1.graph_mid))) < 1.0e-12

            if backend isa CPU
                cpu_split_x = to_host(active2.gen_x)
                cpu_split_rho = to_host(state2_new.rho)
            elseif cpu_split_x !== nothing
                @test length(active2) == length(cpu_split_x)
                @test maximum(abs.(to_host(active2.gen_x) .- cpu_split_x)) < 1.0e-12
                @test maximum(abs.(to_host(state2_new.rho) .- cpu_split_rho)) < 1.0e-11
            end

            dom3 = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            active3 = m13i_make_lattice_active(backend, 6, 6, 6, dom3; jitter = 0.06, seed = 23)
            step3_0 = build_active_static_step(active3, 1.0, dom3)
            n3 = length(active3)
            gx3 = to_host(active3.gen_x); gy3 = to_host(active3.gen_y); gz3 = to_host(active3.gen_z)
            state3 = EulerState(backend, n3)
            set_primitive_state!(
                state3, eos,
                to_device(backend, [1.0 + 0.3 * sin(2pi * gx3[i]) for i in 1:n3]),
                to_device(backend, [0.4 * cos(2pi * gy3[i]) for i in 1:n3]),
                to_device(backend, [0.3 * sin(2pi * gz3[i]) for i in 1:n3]),
                to_device(backend, [-0.2 * cos(2pi * gx3[i]) for i in 1:n3]),
                to_device(backend, [1.5 + 0.5 * exp(-20.0 * ((gx3[i] - 0.5)^2 + (gy3[i] - 0.5)^2 + (gz3[i] - 0.5)^2)) for i in 1:n3]),
            )
            ht3 = to_device(backend, [((gx3[i] - 0.5)^2 + (gy3[i] - 0.5)^2 + (gz3[i] - 0.5)^2 < 0.28^2) ? 0.08 : 0.20 for i in 1:n3])
            tot3_0 = m13i_conserved_totals(state3, step3_0.vol_mid)
            state3_new, n_split3, _ = split_interior_cells!(
                active3, state3, ht3, eos, dom3, EmptySDF(), cfg2;
                step = step3_0,
                split_ratio = 1.5,
                max_passes = 1,
            )
            step3_1 = build_active_static_step(active3, 1.0, dom3)
            tot3_1 = m13i_conserved_totals(state3_new, step3_1.vol_mid)
            @test n_split3 > 0
            @test abs(tot3_1.vol - tot3_0.vol) / tot3_0.vol < 1.0e-13
            @test m13i_rel_cons_err(tot3_0, tot3_1) < 1.0e-13
            @test Float64(maximum(compute_csr_closure_residuals(step3_1.graph_mid))) < 1.0e-12

            dom_ub = unbounded_slab_domain(0.0, 0.05; z_tag = FACE_PERIODIC)
            cfg_ub = ActiveSetConfig(h0 = 0.08, growth_rate = 0.15, h_max = 0.25, collar_layers = 2, lloyd_sweeps = 0)
            act_ub = bootstrap_active_region(backend, (0.0, 0.0, 0.025), 0.28, dom_ub, cfg_ub)
            step_ub0 = build_active_static_step(act_ub, 1.0, dom_ub)
            n_ub = length(act_ub)
            st_ub = EulerState(backend, n_ub)
            initialize_uniform_state!(st_ub, eos, 2.75, 1.2, -0.5, 0.0, 4.3)
            ht_ub = to_device(backend, fill(0.03, n_ub))
            tot_ub0 = m13i_conserved_totals(st_ub, step_ub0.vol_mid)
            amb_x_before = copy(to_host(act_ub.amb_x))

            st_ub1, n_sp_ub, _ = split_interior_cells!(
                act_ub, st_ub, ht_ub, eos, dom_ub, EmptySDF(), cfg_ub;
                step = step_ub0,
                split_ratio = 1.5,
                max_passes = 2,
            )
            step_ub1 = build_active_static_step(act_ub, 1.0, dom_ub)
            tot_ub1 = m13i_conserved_totals(st_ub1, step_ub1.vol_mid)
            @test n_sp_ub > 0
            @test to_host(act_ub.amb_x) == amb_x_before
            @test abs(tot_ub1.vol - tot_ub0.vol) / tot_ub0.vol < 1.0e-13
            @test m13i_rel_cons_err(tot_ub0, tot_ub1) < 1.0e-13
            @test maximum(abs.(to_host(st_ub1.rho) .- 2.75)) / 2.75 < 1.0e-13
        end

        @testset "2. Free-Stream Preservation Across Interior Splitting & Coarsening ($bname)" begin
            dom = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.05; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            active = m13i_make_lattice_active(backend, 10, 10, 1, dom; jitter = 0.12, seed = 7)
            cfg = ActiveSetConfig(h0 = 0.03, growth_rate = 0.2, h_max = 0.30, collar_layers = 1, lloyd_sweeps = 0)
            rho0, u0, v0, w0, p0 = 1.37, 0.82, -0.41, 0.0, 2.15
            rhoE0 = eos_total_energy(eos, rho0, u0, v0, w0, p0)
            state = EulerState(backend, length(active))
            initialize_uniform_state!(state, eos, rho0, u0, v0, w0, p0)

            ht_split = to_device(backend, fill(0.04, length(active)))
            state, n_sp, _ = split_interior_cells!(active, state, ht_split, eos, dom, EmptySDF(), cfg; max_passes = 2, cooldown_steps = 0)
            @test n_sp > 0
            fs_err_split = max(
                maximum(abs.(to_host(state.rho) .- rho0)) / rho0,
                maximum(abs.(to_host(state.rhou) .- rho0 * u0)) / (rho0 * 1.5),
                maximum(abs.(to_host(state.rhov) .- rho0 * v0)) / (rho0 * 1.5),
                maximum(abs.(to_host(state.rhoE) .- rhoE0)) / rhoE0,
            )
            @test fs_err_split < 1.0e-13

            ht_coarsen = to_device(backend, fill(0.30, length(active)))
            state, n_mg = cull_sliver_cells!(
                active, state, dom, EmptySDF(), cfg;
                h_target = ht_coarsen,
                coarsen_ratio = 0.6,
                cooldown_steps = 0,
                max_passes = 2,
            )
            @test n_mg > 0
            fs_err_coarsen = max(
                maximum(abs.(to_host(state.rho) .- rho0)) / rho0,
                maximum(abs.(to_host(state.rhou) .- rho0 * u0)) / (rho0 * 1.5),
                maximum(abs.(to_host(state.rhov) .- rho0 * v0)) / (rho0 * 1.5),
                maximum(abs.(to_host(state.rhoE) .- rhoE0)) / rhoE0,
            )
            @test fs_err_coarsen < 1.0e-13
        end

        @testset "3. Extreme Density/Pressure Jump Positivity & Principal Direction Alignment ($bname)" begin
            dom = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.05; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            active = m13i_make_lattice_active(backend, 12, 12, 1, dom; jitter = 0.0, seed = 1)
            cfg = ActiveSetConfig(h0 = 0.03, growth_rate = 0.2, h_max = 0.25, collar_layers = 1, lloyd_sweeps = 0)
            step0 = build_active_static_step(active, 1.0, dom)
            n0 = length(active)
            gx = to_host(active.gen_x)

            rho_h = [gx[i] < 0.5 ? 10.0 : 0.01 for i in 1:n0]
            u_h = [gx[i] < 0.5 ? 3.5 : 0.0 for i in 1:n0]
            v_h = zeros(Float64, n0)
            w_h = zeros(Float64, n0)
            p_h = [gx[i] < 0.5 ? 100.0 : 0.05 for i in 1:n0]
            state = EulerState(backend, n0)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )
            tot0 = m13i_conserved_totals(state, step0.vol_mid)

            psi_h = [abs(gx[i] - 0.5) < 0.12 ? 1.0 : 0.0 for i in 1:n0]
            ht_h = [abs(gx[i] - 0.5) < 0.15 ? 0.03 : 0.15 for i in 1:n0]

            state1, n_sp, _ = split_interior_cells!(
                active, state, to_device(backend, ht_h), eos, dom, EmptySDF(), cfg;
                step = step0,
                psi_shock = to_device(backend, psi_h),
                split_ratio = 1.5,
                max_passes = 1,
                cooldown_steps = 3,
            )
            step1 = build_active_static_step(active, 1.0, dom)
            tot1 = m13i_conserved_totals(state1, step1.vol_mid)
            pos1 = m13i_min_rho_p(state1, eos)

            @test n_sp > 0
            @test m13i_rel_cons_err(tot0, tot1) < 1.0e-13
            @test !pos1.any_nan
            @test pos1.min_rho > 0.005
            @test pos1.min_p > 0.02

            gx1 = to_host(active.gen_x)
            gy1 = to_host(active.gen_y)
            aligned_count = 0
            for idx_new in (n0 + 1):(n0 + n_sp)
                best_dx = 0.0
                best_dy = 0.0
                best_d2 = Inf
                for idx_old in 1:n0
                    ddx = gx1[idx_new] - gx1[idx_old]
                    ddy = gy1[idx_new] - gy1[idx_old]
                    d2 = ddx * ddx + ddy * ddy
                    if d2 < best_d2
                        best_d2 = d2
                        best_dx = abs(ddx)
                        best_dy = abs(ddy)
                    end
                end
                if best_dx > 3.0 * best_dy
                    aligned_count += 1
                end
            end
            @test aligned_count == n_sp

            active_r = m13i_make_lattice_active(backend, 12, 6, 1, dom; jitter = 0.0, seed = 2)
            n_r0 = length(active_r)
            st_r = EulerState(backend, n_r0)
            initialize_uniform_state!(st_r, eos, 1.0, 0.0, 0.0, 0.0, 1.0)
            st_r1, n_sp_r, _ = split_interior_cells!(
                active_r, st_r, to_device(backend, fill(0.05, n_r0)), eos, dom, EmptySDF(), cfg;
                split_ratio = 1.5,
                max_passes = 1,
            )
            @test n_sp_r > 0
            gx_r = to_host(active_r.gen_x)
            gy_r = to_host(active_r.gen_y)
            y_aligned = 0
            for idx_new in (n_r0 + 1):(n_r0 + n_sp_r)
                best_dx = 0.0; best_dy = 0.0; best_d2 = Inf
                for idx_old in 1:n_r0
                    ddx = gx_r[idx_new] - gx_r[idx_old]
                    ddy = gy_r[idx_new] - gy_r[idx_old]
                    d2 = ddx * ddx + ddy * ddy
                    if d2 < best_d2
                        best_d2 = d2
                        best_dx = abs(ddx)
                        best_dy = abs(ddy)
                    end
                end
                if best_dy > 3.0 * best_dx
                    y_aligned += 1
                end
            end
            @test y_aligned == n_sp_r
        end

        @testset "4. h*-Driven Coarsening Conservation & Zero Split/Merge Oscillation ($bname)" begin
            dom = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.05; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            active = m13i_make_lattice_active(backend, 10, 10, 1, dom; jitter = 0.05, seed = 31)
            cfg = ActiveSetConfig(h0 = 0.03, growth_rate = 0.2, h_max = 0.40, collar_layers = 1, lloyd_sweeps = 0)
            step0 = build_active_static_step(active, 1.0, dom)
            n0 = length(active)
            gx0 = to_host(active.gen_x); gy0 = to_host(active.gen_y)
            state = EulerState(backend, n0)
            set_primitive_state!(
                state, eos,
                to_device(backend, [1.0 + 0.25 * cos(2pi * gx0[i]) for i in 1:n0]),
                to_device(backend, [0.5 * sin(2pi * gy0[i]) for i in 1:n0]),
                to_device(backend, [0.2 * cos(2pi * gy0[i]) for i in 1:n0]),
                zeros_device(backend, Float64, n0),
                to_device(backend, [1.5 + 0.3 * sin(2pi * gx0[i]) for i in 1:n0]),
            )
            tot0 = m13i_conserved_totals(state, step0.vol_mid)

            ht_coarse = to_device(backend, fill(0.25, n0))
            state, n_mg = cull_sliver_cells!(
                active, state, dom, EmptySDF(), cfg;
                h_target = ht_coarse,
                coarsen_ratio = 0.6,
                cooldown_steps = 3,
                max_passes = 2,
            )
            step1 = build_active_static_step(active, 1.0, dom)
            tot1 = m13i_conserved_totals(state, step1.vol_mid)
            @test n_mg > 0
            @test length(active) == n0 - n_mg
            @test m13i_rel_cons_err(tot0, tot1) < 1.0e-13

            active_osc = m13i_make_lattice_active(backend, 10, 10, 1, dom; jitter = 0.04, seed = 99)
            st_osc = EulerState(backend, length(active_osc))
            initialize_uniform_state!(st_osc, eos, 1.0, 0.3, 0.0, 0.0, 1.0)
            ref_osc = ActiveSetReference(1.0, 0.3, 0.0, 0.0, 1.0, eos)
            res_cfg_osc = ResolutionConfig(:wmles; h_min = 0.03, h_max = 0.25, max_cells = 2000)

            osc_events = 0
            for it in 1:20
                step_it = build_active_static_step(active_osc, 1.0, dom)
                nc = length(active_osc)
                gxh = to_host(active_osc.gen_x)
                gyh = to_host(active_osc.gen_y)
                ht_it = [0.055 + 0.20 * sqrt((gxh[i] - 0.5)^2 + (gyh[i] - 0.5)^2) for i in 1:nc]
                rf = ResolutionField(backend, nc)
                copyto!(rf.h_target, to_device(backend, ht_it))
                fill!(rf.sensor_S, 0.0)
                st_osc, astats = adapt_active_set!(
                    active_osc, st_osc, eos, ref_osc, dom, EmptySDF(), cfg;
                    step = step_it,
                    res_config = res_cfg_osc,
                    res_field = rf,
                    enable_spawn = false,
                    enable_prune = false,
                    enable_topology_cleanup = false,
                    enable_interior_split = true,
                    refresh_ambient = false,
                    cooldown_steps = 3,
                    split_max_passes = 1,
                )
                if it >= 12 && (astats.n_refined > 0 || astats.n_slivers_merged > 0)
                    osc_events += 1
                end
            end
            @test osc_events == 0
        end

        @testset "5. Budget-Capped Interior Splitting with Conservative Recycling ($bname)" begin
            dom = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.05; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            active = m13i_make_lattice_active(backend, 10, 10, 1, dom; jitter = 0.03, seed = 51)
            cfg = ActiveSetConfig(h0 = 0.02, growth_rate = 0.2, h_max = 0.40, collar_layers = 1, lloyd_sweeps = 0)
            n0 = length(active)
            step0 = build_active_static_step(active, 1.0, dom)
            gx0 = to_host(active.gen_x)
            state = EulerState(backend, n0)
            set_primitive_state!(
                state, eos,
                to_device(backend, [1.0 + 0.2 * sin(2pi * gx0[i]) for i in 1:n0]),
                to_device(backend, fill(0.4, n0)),
                zeros_device(backend, Float64, n0),
                zeros_device(backend, Float64, n0),
                to_device(backend, [1.0 + 0.3 * cos(2pi * gx0[i]) for i in 1:n0]),
            )
            ref = ActiveSetReference(1.0, 0.4, 0.0, 0.0, 1.0, eos)
            tot0 = m13i_conserved_totals(state, step0.vol_mid)

            ht_h = [gx0[i] < 0.35 ? 0.035 : 0.30 for i in 1:n0]
            state1, n_sp, n_rec = split_interior_cells!(
                active, state, to_device(backend, ht_h), eos, dom, EmptySDF(), cfg;
                step = step0,
                max_cells = n0,
                gain_margin = 2.2,
                ref = ref,
                max_passes = 2,
            )
            step1 = build_active_static_step(active, 1.0, dom)
            tot1 = m13i_conserved_totals(state1, step1.vol_mid)
            @test length(active) <= n0
            @test n_sp > 0
            @test n_rec > 0
            @test m13i_rel_cons_err(tot0, tot1) < 1.0e-13
        end

        @testset "6. Metric-Weighted Lloyd Drift & 100x Scale Invariance ($bname)" begin
            dom = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.05; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            active = m13i_make_lattice_active(backend, 10, 10, 1, dom; jitter = 0.0, seed = 1)
            step = build_active_static_step(active, 1.0, dom)
            n = length(active)
            uf = zeros_device(backend, Float64, n)

            vx_u = allocate_device(backend, Float64, n)
            vy_u = allocate_device(backend, Float64, n)
            vz_u = allocate_device(backend, Float64, n)
            compute_metric_lloyd_velocity!(
                vx_u, vy_u, vz_u, uf, uf, uf,
                active.gen_x, active.gen_y, active.gen_z, step, 0.1;
                h_target = to_device(backend, fill(0.1, n)),
                beta_max = 0.5,
                metric_weight = 0.8,
            )
            @test maximum(abs.(to_host(vx_u))) < 1.0e-13
            @test maximum(abs.(to_host(vy_u))) < 1.0e-13
            @test maximum(abs.(to_host(vz_u))) < 1.0e-13

            gx_h = to_host(active.gen_x)
            gy_h = to_host(active.gen_y)
            ht_h = [0.05 + 0.15 * sqrt((gx_h[i] - 0.5)^2 + (gy_h[i] - 0.5)^2) for i in 1:n]
            ht_d = to_device(backend, ht_h)

            vx_m = allocate_device(backend, Float64, n)
            vy_m = allocate_device(backend, Float64, n)
            vz_m = allocate_device(backend, Float64, n)
            compute_metric_lloyd_velocity!(
                vx_m, vy_m, vz_m, uf, uf, uf,
                active.gen_x, active.gen_y, active.gen_z, step, 0.1;
                h_target = ht_d,
                beta_max = 0.5,
                metric_weight = 0.8,
            )
            vxh = to_host(vx_m)
            vyh = to_host(vy_m)
            vzh = to_host(vz_m)
            @test maximum(abs.(vzh)) < 1.0e-13

            inward_dot = 0.0
            for i in 1:n
                rx = 0.5 - gx_h[i]
                ry = 0.5 - gy_h[i]
                if rx * rx + ry * ry < 0.35^2 && rx * rx + ry * ry > 0.06^2
                    inward_dot += rx * vxh[i] + ry * vyh[i]
                end
            end
            @test inward_dot > 0.0

            if backend isa CPU
                cpu_lloyd_vx = vxh
            elseif cpu_lloyd_vx !== nothing
                @test maximum(abs.(vxh .- cpu_lloyd_vx)) < 1.0e-12
            end

            S = 100.0
            dom_s = extruded_slab_domain(0.0, S, 0.0, S, 0.0, 0.05 * S; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            act_s = m13i_make_lattice_active(backend, 10, 10, 1, dom_s; jitter = 0.0, seed = 1)
            step_s = build_active_static_step(act_s, 1.0, dom_s)
            vx_s = allocate_device(backend, Float64, n)
            vy_s = allocate_device(backend, Float64, n)
            vz_s = allocate_device(backend, Float64, n)
            compute_metric_lloyd_velocity!(
                vx_s, vy_s, vz_s, uf, uf, uf,
                act_s.gen_x, act_s.gen_y, act_s.gen_z, step_s, 0.1;
                h_target = to_device(backend, S .* ht_h),
                beta_max = 0.5,
                metric_weight = 0.8,
            )
            @test maximum(abs.(to_host(vx_s) ./ S .- vxh)) < 1.0e-11
            @test maximum(abs.(to_host(vy_s) ./ S .- vyh)) < 1.0e-11
        end
    end
end
