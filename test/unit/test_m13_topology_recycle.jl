using CUDA
using KernelAbstractions
using Test
using Typhoon

function m13t_make_active_from_host(
    backend,
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    dom::AbstractDomain,
    sdf::AbstractFluidSDF,
    cfg::ActiveSetConfig,
)
    n = length(xs)
    active = ActiveSetState(
        to_device(backend, xs),
        to_device(backend, ys),
        to_device(backend, zs),
        to_device(backend, hs),
        to_device(backend, UInt64.(1:n)),
        zeros_device(backend, Int32, n),
        UInt64(n + 1),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
    )
    update_virtual_ambient_sites!(active, dom, sdf, cfg)
    return active
end

function m13t_excess_totals(state::EulerState, vol::AbstractVector{Float64}, eos::IdealGasEOS, ref::ActiveSetReference)
    tot = compute_conserved_totals(state, vol)
    vsum = Float64(sum(vol))
    rho_b = ref.rho_base
    rhou_b = rho_b * ref.u_base
    rhov_b = rho_b * ref.v_base
    rhow_b = rho_b * ref.w_base
    rhoE_b = eos_total_energy(eos, rho_b, ref.u_base, ref.v_base, ref.w_base, ref.p_base)
    return (
        mass = tot.mass - vsum * rho_b,
        mom_x = tot.mom_x - vsum * rhou_b,
        mom_y = tot.mom_y - vsum * rhov_b,
        mom_z = tot.mom_z - vsum * rhow_b,
        energy = tot.energy - vsum * rhoE_b,
        volume = vsum,
    )
end

function m13t_freestream_error(state::EulerState, eos::IdealGasEOS, ref::ActiveSetReference)
    backend = KernelAbstractions.get_backend(state.rho)
    prim = PrimitiveState(backend, length(state))
    conserved_to_primitive!(prim, state, eos)
    er = Float64(maximum(abs.(prim.rho .- ref.rho_base))) / ref.rho_base
    eu = Float64(maximum(abs.(prim.u .- ref.u_base))) / ref.c_ref
    ev = Float64(maximum(abs.(prim.v .- ref.v_base))) / ref.c_ref
    ew = Float64(maximum(abs.(prim.w .- ref.w_base))) / ref.c_ref
    ep = Float64(maximum(abs.(prim.p .- ref.p_base))) / ref.p_base
    return max(er, eu, ev, ew, ep)
end

function m13t_count_components(backend, step::MovingVoronoiStep)
    n = length(step.vol_mid)
    n == 0 && return 0
    comp = allocate_device(backend, Int32, n)
    label_connected_components!(comp, step.graph_mid)
    return length(unique(to_host(comp)))
end

@testset "M13 Phase 2: Coherent Topology & Conservative Generator Recycling" begin
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end

    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0)
    ref = ActiveSetReference(1.0, 0.2, 0.0, 0.0, 1.0, eos; L_ref = 1.0)

    for backend in backends
        bname = nameof(typeof(backend))

        @testset "CSR Morphological Mask Closing & Geometric Pinhole Closing ($bname)" begin
            dom = unbounded_slab_domain(0.0, 0.10; z_tag = FACE_PERIODIC)
            h = 0.10
            cfg = ActiveSetConfig(
                h0 = h, growth_rate = 0.20, h_max = 0.40,
                collar_layers = 2, guard_hops = 2, dedup_factor = 0.55, lloyd_sweeps = 0,
            )

            xs = Float64[]; ys = Float64[]; zs = Float64[]; hs = Float64[]
            for ix in -4:4, iy in -4:4
                push!(xs, ix * h); push!(ys, iy * h); push!(zs, 0.05); push!(hs, h)
            end
            active = m13t_make_active_from_host(backend, xs, ys, zs, hs, dom, EmptySDF(), cfg)
            step = build_active_static_step(active, 0.01, dom)
            n = length(active)

            mask_in_h = Int32[
                (abs(xs[i]) <= 2.5 * h && abs(ys[i]) <= 2.5 * h && !(abs(xs[i]) < 0.5 * h && abs(ys[i]) < 0.5 * h)) ? Int32(1) : Int32(0)
                for i in 1:n
            ]
            idx_center = findfirst(i -> abs(xs[i]) < 0.5 * h && abs(ys[i]) < 0.5 * h, 1:n)
            idx_outer = findfirst(i -> abs(xs[i] - 4.0 * h) < 0.1 * h && abs(ys[i]) < 0.1 * h, 1:n)
            @test mask_in_h[idx_center] == Int32(0)
            @test mask_in_h[idx_outer] == Int32(0)

            mask_in = to_device(backend, mask_in_h)
            mask_out = zeros_device(backend, Int32, n)
            morphological_close_mask!(mask_out, mask_in, step.graph_mid; radius = 1)
            mask_out_h = to_host(mask_out)

            @test mask_out_h[idx_center] == Int32(1)
            @test mask_out_h[idx_outer] == Int32(0)
            @test all(i -> mask_in_h[i] == Int32(0) || mask_out_h[i] == Int32(1), 1:n)

            band_in_h = Int32[(abs(ys[i]) >= 2.5 * h) ? Int32(1) : Int32(0) for i in 1:n]
            band_in = to_device(backend, band_in_h)
            band_out = zeros_device(backend, Int32, n)
            morphological_close_mask!(band_out, band_in, step.graph_mid; radius = 1)
            band_out_h = to_host(band_out)
            mid_indices = findall(i -> abs(ys[i]) < 0.5 * h, 1:n)
            @test all(i -> band_out_h[i] == Int32(0), mid_indices)

            xs_pin = Float64[]; ys_pin = Float64[]; zs_pin = Float64[]; hs_pin = Float64[]
            for ix in -4:4, iy in -4:4
                if abs(ix) <= 1 && abs(iy) <= 1
                    continue
                end
                push!(xs_pin, ix * h); push!(ys_pin, iy * h); push!(zs_pin, 0.05); push!(hs_pin, h)
            end
            active_pin = m13t_make_active_from_host(backend, xs_pin, ys_pin, zs_pin, hs_pin, dom, EmptySDF(), cfg)
            state_pin = EulerState(backend, length(active_pin))
            initialize_uniform_state!(state_pin, eos, ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base)
            @test length(active_pin.amb_x) > 0

            state_pin, n_closed = close_internal_pinholes!(
                active_pin, state_pin, eos, ref, dom, EmptySDF(), cfg;
                close_radius_factor = 2.6, cos_cone = 0.72,
            )
            @test n_closed >= 1
            @test m13t_freestream_error(state_pin, eos, ref) < 1.0e-13
            gx_pin_h = to_host(active_pin.gen_x)
            gy_pin_h = to_host(active_pin.gen_y)
            @test any(i -> abs(gx_pin_h[i]) <= 1.5 * h && abs(gy_pin_h[i]) <= 1.5 * h, eachindex(gx_pin_h))
        end

        @testset "Developing Dual-Wall Channel Gap Preservation & Zero-Sliver Welding ($bname)" begin
            h = 0.08
            dom = unbounded_channel_domain(-0.48, 0.48, 0.0, 0.08; y_tag = FACE_SOLID_WALL, z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(
                h0 = h, growth_rate = 0.05, h_max = 0.09,
                collar_layers = 2, guard_hops = 2, prune_deadband_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, prune_hyst_steps = 3,
                dedup_factor = 0.55, sliver_min_factor = 0.35, lloyd_sweeps = 0,
            )

            xs = Float64[]; ys = Float64[]; zs = Float64[]; hs = Float64[]
            for ix in -3:3
                for ly in 0:1
                    push!(xs, ix * h); push!(ys, -0.44 + ly * h); push!(zs, 0.04); push!(hs, h)
                    push!(xs, ix * h); push!(ys,  0.44 - ly * h); push!(zs, 0.04); push!(hs, h)
                end
            end
            active = m13t_make_active_from_host(backend, xs, ys, zs, hs, dom, EmptySDF(), cfg)
            state = EulerState(backend, length(active))
            initialize_uniform_state!(state, eos, ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base)

            step0 = build_active_static_step(active, 0.01, dom)
            @test m13t_count_components(backend, step0) == 2

            state, stats0 = adapt_active_set!(
                active, state, eos, ref, dom, EmptySDF(), cfg;
                step = step0,
                enable_spawn = false,
                enable_prune = true,
                enable_sliver_cull = false,
                enable_topology_cleanup = true,
                enable_pinhole_closing = true,
            )
            @test stats0.n_debris_culled == Int32(0)
            @test stats0.n_dangling_culled == Int32(0)
            @test stats0.n_pinholes_closed == Int32(0)
            @test stats0.n_after == stats0.n_before

            step_gap = build_active_static_step(active, 0.01, dom)
            @test m13t_count_components(backend, step_gap) == 2
            gy_gap = to_host(active.gen_y)
            @test maximum(filter(y -> y < 0.0, gy_gap)) < -0.30
            @test minimum(filter(y -> y > 0.0, gy_gap)) > 0.30

            welded = false
            saw_separated_growth = false
            for growth_iter in 1:6
                n_cur = length(active)
                gx_h = to_host(active.gen_x)
                gy_h = to_host(active.gen_y)
                delta_bl_cur = 0.16 + 0.075 * growth_iter
                rho_h = fill(ref.rho_base, n_cur)
                u_h = [
                    begin
                        y_wall = min(abs(gy_h[i] - dom.ymin), abs(dom.ymax - gy_h[i]))
                        in_x = abs(gx_h[i]) <= 2.5 * h
                        (in_x && y_wall < delta_bl_cur) ? ref.u_base * 0.5 : ref.u_base
                    end
                    for i in 1:n_cur
                ]
                v_h = zeros(Float64, n_cur)
                w_h = zeros(Float64, n_cur)
                p_h = fill(ref.p_base, n_cur)
                state = EulerState(backend, n_cur)
                set_primitive_state!(
                    state, eos,
                    to_device(backend, rho_h),
                    to_device(backend, u_h),
                    to_device(backend, v_h),
                    to_device(backend, w_h),
                    to_device(backend, p_h),
                )

                state, _ = adapt_active_set!(
                    active, state, eos, ref, dom, EmptySDF(), cfg;
                    enable_spawn = true,
                    enable_prune = false,
                    enable_sliver_cull = true,
                    enable_topology_cleanup = true,
                    enable_pinhole_closing = true,
                )
                step_it = build_active_static_step(active, 0.01, dom)
                n_comp = m13t_count_components(backend, step_it)
                if growth_iter == 1 && n_comp == 2
                    saw_separated_growth = true
                end
                if n_comp == 1
                    welded = true
                    break
                end
            end
            @test saw_separated_growth
            @test welded

            step_w = build_active_static_step(active, 0.01, dom)
            @test m13t_count_components(backend, step_w) == 1
            tags_w = to_host(step_w.graph_mid.face_tag)
            owners_w = to_host(step_w.graph_mid.face_owner)
            nbrs_w = to_host(step_w.graph_mid.face_neighbor)
            dists_w = to_host(step_w.face_dist)
            ch_w = to_host(active.cell_h)
            min_ratio = Inf
            for f in eachindex(tags_w)
                if (tags_w[f] == FACE_INTERIOR || tags_w[f] == FACE_PERIODIC) && owners_w[f] != nbrs_w[f]
                    h_loc = 0.5 * (ch_w[owners_w[f]] + ch_w[nbrs_w[f]])
                    min_ratio = min(min_ratio, dists_w[f] / h_loc)
                end
            end
            @test min_ratio >= cfg.sliver_min_factor

            nw = length(active)
            ws_w = PolyhedronWorkspace(backend, nw)
            met_w = PolyhedronMetrics(backend, nw)
            stat_w = zeros_device(backend, Int32, nw)
            h_max_w = Float64(maximum(active.cell_h))
            build_voronoi_cells!(
                ws_w, met_w, stat_w,
                active.gen_x, active.gen_y, active.gen_z, dom;
                ambient_x = active.amb_x, ambient_y = active.amb_y, ambient_z = active.amb_z,
                init_radius = max(12.0 * h_max_w, 1.0),
            )
            recip = check_face_reciprocity(ws_w, met_w)
            @test recip.unmatched == 0
            @test recip.max_rel_area_err < 1.0e-12
            @test recip.max_normal_err < 1.0e-12
            @test recip.max_centroid_err < 1.0e-12
            closure = compute_csr_closure_residuals(step_w.graph_mid)
            @test Float64(maximum(closure)) < 1.0e-12
        end

        @testset "Detached Vortex Ring Survival & Whisker / Debris Elimination ($bname)" begin
            h = 0.10
            dom = unbounded_slab_domain(0.0, 0.10; z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(
                h0 = h, growth_rate = 0.15, h_max = 0.25,
                collar_layers = 2, guard_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, dedup_factor = 0.55, lloyd_sweeps = 0,
            )

            xs = Float64[]; ys = Float64[]; zs = Float64[]; hs = Float64[]
            is_vortex = Bool[]

            for ix in -2:2, iy in -2:2
                if ix * ix + iy * iy <= 5
                    push!(xs, ix * h); push!(ys, iy * h); push!(zs, 0.05); push!(hs, h)
                    push!(is_vortex, true)
                end
            end
            n_vortex = length(xs)
            @test n_vortex >= 16

            push!(xs, 3.0 * h); push!(ys, 0.0); push!(zs, 0.05); push!(hs, h); push!(is_vortex, false)

            push!(xs, 1.5); push!(ys, 0.0); push!(zs, 0.05); push!(hs, h); push!(is_vortex, false)

            push!(xs, 1.5); push!(ys, 1.2); push!(zs, 0.05); push!(hs, h); push!(is_vortex, false)
            push!(xs, 1.5 + h); push!(ys, 1.2); push!(zs, 0.05); push!(hs, h); push!(is_vortex, false)

            push!(xs, -1.5); push!(ys, 1.2); push!(zs, 0.05); push!(hs, h); push!(is_vortex, false)
            push!(xs, -1.5 + h); push!(ys, 1.2); push!(zs, 0.05); push!(hs, h); push!(is_vortex, false)
            push!(xs, -1.5 + 0.5 * h); push!(ys, 1.2 + 0.866 * h); push!(zs, 0.05); push!(hs, h); push!(is_vortex, false)

            for ix in 0:2, iy in 0:1
                push!(xs, -1.5 + ix * h); push!(ys, -1.4 + iy * h); push!(zs, 0.05); push!(hs, h)
                push!(is_vortex, false)
            end

            active = m13t_make_active_from_host(backend, xs, ys, zs, hs, dom, EmptySDF(), cfg)
            n0 = length(active)
            state = EulerState(backend, n0)

            rho_h = fill(ref.rho_base, n0)
            u_h = fill(ref.u_base, n0)
            v_h = fill(ref.v_base, n0)
            w_h = fill(ref.w_base, n0)
            p_h = fill(ref.p_base, n0)
            rc_v = 0.14
            for i in 1:n0
                if is_vortex[i]
                    r2 = xs[i]^2 + ys[i]^2
                    g_v = 0.25 * exp(-r2 / (rc_v * rc_v))
                    u_h[i] += -g_v * ys[i] / rc_v
                    v_h[i] +=  g_v * xs[i] / rc_v
                    p_h[i] *= (1.0 - 0.04 * exp(-r2 / (rc_v * rc_v)))
                elseif xs[i] < -1.0 && ys[i] > 0.8
                    p_h[i] *= 1.15
                end
            end
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )

            state_clean, stats = adapt_active_set!(
                active, state, eos, ref, dom, EmptySDF(), cfg;
                enable_spawn = false,
                enable_prune = false,
                enable_sliver_cull = false,
                enable_body_refine = false,
                enable_topology_cleanup = true,
                enable_pinhole_closing = false,
                min_cells = 4,
            )

            @test stats.n_dangling_culled >= Int32(4)
            @test stats.n_debris_culled >= Int32(9)
            @test length(active) == n_vortex
            ids_left = sort(to_host(active.gen_id))
            @test ids_left == collect(UInt64(1):UInt64(n_vortex))
            step_clean = build_active_static_step(active, 0.01, dom)
            @test m13t_count_components(backend, step_clean) == 1

            dom3 = unbounded_domain()
            s1 = SphereObstacleSDF(-1.2, 0.0, 0.0, 0.20)
            s2 = SphereObstacleSDF( 1.2, 0.0, 0.0, 0.20)
            sdf_multi = CompositeSDF((s1, s2))
            cfg3 = ActiveSetConfig(h0 = 0.14, growth_rate = 0.20, h_max = 0.30, collar_layers = 2, lloyd_sweeps = 0)
            active3 = bootstrap_active_collar(backend, sdf_multi, dom3, cfg3)
            n_collars = length(active3)

            hx3 = to_host(active3.gen_x)
            hy3 = to_host(active3.gen_y)
            hz3 = to_host(active3.gen_z)
            hh3 = to_host(active3.cell_h)
            hid3 = to_host(active3.gen_id)
            hqs3 = to_host(active3.quiescent_steps)
            for (dx, dy, dz) in ((0.0, 0.0, 0.0), (0.14, 0.0, 0.0), (0.0, 0.14, 0.0), (0.0, 0.0, 0.14), (0.14, 0.14, 0.0))
                push!(hx3, dx); push!(hy3, 1.5 + dy); push!(hz3, dz); push!(hh3, 0.14)
                push!(hid3, active3.next_gen_id); push!(hqs3, Int32(0))
                active3.next_gen_id += UInt64(1)
            end
            active3.gen_x = to_device(backend, hx3)
            active3.gen_y = to_device(backend, hy3)
            active3.gen_z = to_device(backend, hz3)
            active3.cell_h = to_device(backend, hh3)
            active3.gen_id = to_device(backend, hid3)
            active3.quiescent_steps = to_device(backend, hqs3)
            update_virtual_ambient_sites!(active3, dom3, sdf_multi, cfg3)

            n3_tot = length(active3)
            st3 = EulerState(backend, n3_tot)
            p3 = [hy3[i] > 1.0 ? ref.p_base * 1.2 : ref.p_base for i in 1:n3_tot]
            set_primitive_state!(
                st3, eos,
                to_device(backend, fill(ref.rho_base, n3_tot)),
                to_device(backend, fill(ref.u_base, n3_tot)),
                to_device(backend, fill(ref.v_base, n3_tot)),
                to_device(backend, fill(ref.w_base, n3_tot)),
                to_device(backend, p3),
            )
            st3, stats3 = adapt_active_set!(
                active3, st3, eos, ref, dom3, sdf_multi, cfg3;
                enable_spawn = false,
                enable_prune = false,
                enable_sliver_cull = false,
                enable_body_refine = false,
                enable_topology_cleanup = true,
                enable_pinhole_closing = false,
            )
            @test stats3.n_debris_culled + stats3.n_dangling_culled == Int32(5)
            @test length(active3) == n_collars
            step3_post = build_active_static_step(active3, 0.01, dom3; sdf = sdf_multi)
            @test m13t_count_components(backend, step3_post) == 2
        end

        @testset "Bridge Protection, Donor Priority Ranking & Gain Margin ($bname)" begin
            h = 0.10
            dom = unbounded_slab_domain(0.0, 0.10; z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(
                h0 = h, growth_rate = 0.15, h_max = 0.30,
                collar_layers = 2, guard_hops = 2, dedup_factor = 0.55, lloyd_sweeps = 0,
            )

            xs = Float64[]; ys = Float64[]; zs = Float64[]; hs = Float64[]
            for ix in -3:-1, iy in -1:1
                push!(xs, ix * h); push!(ys, iy * h); push!(zs, 0.05); push!(hs, h)
            end
            idx_bridge = length(xs) + 1
            push!(xs, 0.0); push!(ys, 0.0); push!(zs, 0.05); push!(hs, h)
            for ix in 1:3, iy in -1:1
                push!(xs, ix * h); push!(ys, iy * h); push!(zs, 0.05); push!(hs, h)
            end

            active = m13t_make_active_from_host(backend, xs, ys, zs, hs, dom, EmptySDF(), cfg)
            step = build_active_static_step(active, 0.01, dom)
            n = length(active)
            is_bridge = zeros_device(backend, Int32, n)
            mark_bridge_cells!(is_bridge, step.graph_mid)
            is_bridge_h = to_host(is_bridge)
            @test is_bridge_h[idx_bridge] == Int32(1)
            idx_left_mid = findfirst(i -> abs(xs[i] + 2.0 * h) < 0.01 && abs(ys[i]) < 0.01, 1:n)
            @test is_bridge_h[idx_left_mid] == Int32(0)

            state = EulerState(backend, n)
            initialize_uniform_state!(state, eos, ref.rho_base, ref.u_base, ref.v_base, ref.w_base, ref.p_base)
            ht_h = fill(h, n)
            ht_h[idx_bridge] = 100.0 * h
            sensor = zeros_device(backend, Float64, n)
            grow = zeros_device(backend, Int32, n)
            bridge_gid = UInt64(idx_bridge)

            state, _, n_harv = harvest_recycle_donors!(
                active, state, to_device(backend, ht_h), sensor, grow,
                eos, ref, dom, EmptySDF(), cfg;
                max_harvest = 4, step = step,
            )
            @test n_harv >= 1
            @test bridge_gid in to_host(active.gen_id)

            dom_box = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.10;
                x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
            nx_b = 8; ny_b = 8
            dx_b = 1.0 / nx_b; dy_b = 1.0 / ny_b
            xs_b = Float64[]; ys_b = Float64[]; zs_b = Float64[]; hs_b = Float64[]
            for ix in 0:(nx_b - 1), iy in 0:(ny_b - 1)
                push!(xs_b, (ix + 0.5) * dx_b)
                push!(ys_b, (iy + 0.5) * dy_b)
                push!(zs_b, 0.05)
                push!(hs_b, dx_b)
            end
            cfg_b = ActiveSetConfig(h0 = dx_b, growth_rate = 0.2, h_max = 0.5, collar_layers = 1, lloyd_sweeps = 0)
            act_b = m13t_make_active_from_host(backend, xs_b, ys_b, zs_b, hs_b, dom_box, EmptySDF(), cfg_b)
            n_b = length(act_b)
            step_b0 = build_active_static_step(act_b, 0.01, dom_box)

            st_b = EulerState(backend, n_b)
            rho_b_h = [1.0 + 0.25 * sin(2.0 * pi * xs_b[i]) * cos(2.0 * pi * ys_b[i]) for i in 1:n_b]
            u_b_h = [0.3 + 0.15 * cos(2.0 * pi * xs_b[i]) for i in 1:n_b]
            v_b_h = [-0.2 + 0.10 * sin(2.0 * pi * ys_b[i]) for i in 1:n_b]
            w_b_h = fill(0.05, n_b)
            p_b_h = [1.2 + 0.20 * cos(2.0 * pi * (xs_b[i] - ys_b[i])) for i in 1:n_b]
            set_primitive_state!(
                st_b, eos,
                to_device(backend, rho_b_h),
                to_device(backend, u_b_h),
                to_device(backend, v_b_h),
                to_device(backend, w_b_h),
                to_device(backend, p_b_h),
            )
            tot_b0 = compute_conserved_totals(st_b, step_b0.vol_mid)

            ht_b_h = [xs_b[i] < 0.5 ? 2.5 * dx_b : 0.4 * dx_b for i in 1:n_b]
            ht_b = to_device(backend, ht_b_h)
            sens_b = zeros_device(backend, Float64, n_b)
            grow_b = zeros_device(backend, Int32, n_b)

            c_x_lo = to_device(backend, [0.75 + 0.25 * dx_b, 0.875 + 0.25 * dx_b])
            c_y_lo = to_device(backend, [0.50, 0.50])
            c_z_lo = to_device(backend, [0.05, 0.05])
            c_h_lo = to_device(backend, [0.5 * dx_b, 0.5 * dx_b])
            c_rho_lo = to_device(backend, [0.8, 0.7])
            st_b_no, n_ins_lo, n_rec_lo = recycle_and_insert_tier2!(
                act_b, st_b, c_x_lo, c_y_lo, c_z_lo, c_h_lo, c_rho_lo,
                ht_b, sens_b, grow_b, eos, ref, dom_box, EmptySDF(), cfg_b;
                max_cells = n_b, vol_pre = step_b0.vol_mid, step = step_b0,
                gain_margin = 2.2,
            )
            @test n_ins_lo == 0
            @test n_rec_lo == 0
            @test length(act_b) == n_b

            c_rho_hi = to_device(backend, [3.0, 2.8])
            st_b_yes, n_ins_hi, n_rec_hi = recycle_and_insert_tier2!(
                act_b, st_b_no, c_x_lo, c_y_lo, c_z_lo, c_h_lo, c_rho_hi,
                ht_b, sens_b, grow_b, eos, ref, dom_box, EmptySDF(), cfg_b;
                max_cells = n_b, vol_pre = step_b0.vol_mid, step = step_b0,
                gain_margin = 2.2,
            )
            @test n_rec_hi == 2
            @test n_ins_hi == 2
            @test length(act_b) == n_b

            gx_post_b = to_host(act_b.gen_x)
            n_left_post = count(x -> x < 0.5, gx_post_b)
            @test n_left_post == div(n_b, 2) - 2

            step_b1 = build_active_static_step(act_b, 0.01, dom_box)
            tot_b1 = compute_conserved_totals(st_b_yes, step_b1.vol_mid)
            @test abs(tot_b1.mass - tot_b0.mass) / tot_b0.mass < 1.0e-13
            @test abs(tot_b1.mom_x - tot_b0.mom_x) / max(abs(tot_b0.mom_x), tot_b0.mass) < 1.0e-13
            @test abs(tot_b1.mom_y - tot_b0.mom_y) / max(abs(tot_b0.mom_y), tot_b0.mass) < 1.0e-13
            @test abs(tot_b1.mom_z - tot_b0.mom_z) / max(abs(tot_b0.mom_z), tot_b0.mass) < 1.0e-13
            @test abs(tot_b1.energy - tot_b0.energy) / tot_b0.energy < 1.0e-13
            @test Float64(minimum(st_b_yes.rho)) > 0.0
        end

        @testset "Hard-Cap Saturated Recycling Stress Test ($bname)" begin
            h = 0.10
            dom = unbounded_slab_domain(0.0, 0.10; z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(
                h0 = h, growth_rate = 0.05, h_max = 0.12,
                collar_layers = 2, guard_hops = 2, prune_deadband_hops = 2,
                eps_grow = 1.0e-3, eps_prune = 2.0e-4, prune_hyst_steps = 4,
                dedup_factor = 0.55, sliver_min_factor = 0.30, lloyd_sweeps = 0,
            )

            xs = Float64[]; ys = Float64[]; zs = Float64[]; hs = Float64[]
            for ix in -5:3, iy in -4:4
                push!(xs, ix * h); push!(ys, iy * h); push!(zs, 0.05); push!(hs, h)
            end
            active = m13t_make_active_from_host(backend, xs, ys, zs, hs, dom, EmptySDF(), cfg)
            cap = length(active)
            res_cfg = ResolutionConfig(:wmles; max_cells = cap)
            res_field = ResolutionField(backend, cap)
            fill!(res_field.h_target, h)
            res_field.budget_scale = 1.25

            state = EulerState(backend, cap)
            rho_h = [ref.rho_base * (1.0 + 0.08 * exp(-((xs[i] - 0.10)^2 + ys[i]^2) / (0.14^2))) for i in 1:cap]
            u_h = [ref.u_base + 0.10 * exp(-((xs[i] - 0.10)^2 + ys[i]^2) / (0.14^2)) for i in 1:cap]
            v_h = zeros(Float64, cap)
            w_h = zeros(Float64, cap)
            p_h = [ref.p_base * (1.0 + 0.12 * exp(-((xs[i] - 0.10)^2 + ys[i]^2) / (0.14^2))) for i in 1:cap]
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )

            step_init = build_active_static_step(active, 0.01, dom)
            tot_ex_init = m13t_excess_totals(state, step_init.vol_mid, eos, ref)
            x_max_init = Float64(maximum(active.gen_x))

            total_recycled = 0
            total_spawned = 0
            max_mass_err = 0.0
            max_momx_err = 0.0
            max_momy_err = 0.0
            max_eng_err = 0.0
            all_within_cap = true
            reported_scale_ok = true

            for iter in 1:8
                n_now = length(active)
                step_pre = build_active_static_step(active, 0.01, dom)
                tot_pre = m13t_excess_totals(state, step_pre.vol_mid, eos, ref)

                state, stats = adapt_active_set!(
                    active, state, eos, ref, dom, EmptySDF(), cfg;
                    step = step_pre,
                    res_config = res_cfg,
                    res_field = (iter == 1 ? res_field : nothing),
                    max_cells = cap,
                    enable_spawn = true,
                    enable_prune = false,
                    enable_sliver_cull = false,
                    enable_body_refine = false,
                    enable_topology_cleanup = false,
                    cooldown_steps = 3,
                    min_cells = 16,
                )

                all_within_cap &= (length(active) <= cap) && (stats.n_after <= Int32(cap))
                if iter == 1
                    reported_scale_ok &= (stats.budget_scale == 1.25)
                end
                total_recycled += Int(stats.n_recycled)
                total_spawned += Int(stats.n_spawned)

                step_post = build_active_static_step(active, 0.01, dom)
                tot_post = m13t_excess_totals(state, step_post.vol_mid, eos, ref)
                scale_m = max(abs(tot_pre.mass), 1.0)
                scale_p = max(abs(tot_pre.mom_x), abs(tot_pre.mass), 1.0)
                scale_e = max(abs(tot_pre.energy), 1.0)
                max_mass_err = max(max_mass_err, abs(tot_post.mass - tot_pre.mass) / scale_m)
                max_momx_err = max(max_momx_err, abs(tot_post.mom_x - tot_pre.mom_x) / scale_p)
                max_momy_err = max(max_momy_err, abs(tot_post.mom_y - tot_pre.mom_y) / scale_p)
                max_eng_err = max(max_eng_err, abs(tot_post.energy - tot_pre.energy) / scale_e)

                gx_now = to_host(active.gen_x)
                gy_now = to_host(active.gen_y)
                x_pulse = 0.10 + 0.09 * iter
                n_cur2 = length(active)
                if iter < 8
                    rho_n = [ref.rho_base * (1.0 + 0.08 * exp(-((gx_now[i] - x_pulse)^2 + gy_now[i]^2) / (0.14^2))) for i in 1:n_cur2]
                    u_n = [ref.u_base + 0.10 * exp(-((gx_now[i] - x_pulse)^2 + gy_now[i]^2) / (0.14^2)) for i in 1:n_cur2]
                    p_n = [ref.p_base * (1.0 + 0.12 * exp(-((gx_now[i] - x_pulse)^2 + gy_now[i]^2) / (0.14^2))) for i in 1:n_cur2]
                    state = EulerState(backend, n_cur2)
                    set_primitive_state!(
                        state, eos,
                        to_device(backend, rho_n),
                        to_device(backend, u_n),
                        zeros_device(backend, Float64, n_cur2),
                        zeros_device(backend, Float64, n_cur2),
                        to_device(backend, p_n),
                    )
                end
            end

            x_max_final = Float64(maximum(active.gen_x))
            @test all_within_cap
            @test reported_scale_ok
            @test total_recycled > 0
            @test total_spawned > 0
            @test max_mass_err < 1.0e-13
            @test max_momx_err < 1.0e-13
            @test max_momy_err < 1.0e-13
            @test max_eng_err < 1.0e-13
            @test x_max_final > x_max_init + 4.0 * h

            active_st = m13t_make_active_from_host(backend, xs, ys, zs, hs, dom, EmptySDF(), cfg)
            n_st = length(active_st)
            st_stat = EulerState(backend, n_st)
            p_st = [((xs[i] + 0.10)^2 + ys[i]^2) < (0.12^2) ? ref.p_base * 1.15 : ref.p_base for i in 1:n_st]
            set_primitive_state!(
                st_stat, eos,
                to_device(backend, fill(ref.rho_base, n_st)),
                to_device(backend, fill(ref.u_base, n_st)),
                zeros_device(backend, Float64, n_st),
                zeros_device(backend, Float64, n_st),
                to_device(backend, p_st),
            )
            for _ in 1:10
                st_stat, _ = adapt_active_set!(
                    active_st, st_stat, eos, ref, dom, EmptySDF(), cfg;
                    max_cells = n_st,
                    enable_spawn = true,
                    enable_prune = true,
                    enable_sliver_cull = false,
                    enable_body_refine = false,
                    cooldown_steps = 3,
                )
            end
            thrash_events = 0
            for _ in 1:6
                st_stat, s_th = adapt_active_set!(
                    active_st, st_stat, eos, ref, dom, EmptySDF(), cfg;
                    max_cells = n_st,
                    enable_spawn = true,
                    enable_prune = true,
                    enable_sliver_cull = false,
                    enable_body_refine = false,
                    cooldown_steps = 3,
                )
                @test length(active_st) <= n_st
                thrash_events += Int(s_th.n_recycled) + Int(s_th.n_spawned) + Int(s_th.n_pruned)
            end
            @test thrash_events == 0
        end
    end

    if CUDA.functional()
        @testset "CPU vs CUDA Bit-Identical Connected Components & Bridge Detection" begin
            h = 0.10
            dom = unbounded_slab_domain(0.0, 0.10; z_tag = FACE_PERIODIC)
            cfg = ActiveSetConfig(h0 = h, growth_rate = 0.15, h_max = 0.30, collar_layers = 2, lloyd_sweeps = 0)
            xs = Float64[]; ys = Float64[]; zs = Float64[]; hs = Float64[]
            for ix in -3:-1, iy in -1:1
                push!(xs, ix * h); push!(ys, iy * h); push!(zs, 0.05); push!(hs, h)
            end
            push!(xs, 0.0); push!(ys, 0.0); push!(zs, 0.05); push!(hs, h)
            for ix in 1:3, iy in -1:1
                push!(xs, ix * h); push!(ys, iy * h); push!(zs, 0.05); push!(hs, h)
            end
            for ix in 0:1, iy in 0:1
                push!(xs, 1.5 + ix * h); push!(ys, 1.0 + iy * h); push!(zs, 0.05); push!(hs, h)
            end

            act_cpu = m13t_make_active_from_host(CPU(), xs, ys, zs, hs, dom, EmptySDF(), cfg)
            act_gpu = m13t_make_active_from_host(CUDABackend(), xs, ys, zs, hs, dom, EmptySDF(), cfg)
            step_cpu = build_active_static_step(act_cpu, 0.01, dom)
            step_gpu = build_active_static_step(act_gpu, 0.01, dom)

            n = length(xs)
            comp_cpu = allocate_device(CPU(), Int32, n)
            comp_gpu = allocate_device(CUDABackend(), Int32, n)
            label_connected_components!(comp_cpu, step_cpu.graph_mid)
            label_connected_components!(comp_gpu, step_gpu.graph_mid)
            @test comp_cpu == to_host(comp_gpu)

            br_cpu = allocate_device(CPU(), Int32, n)
            br_gpu = allocate_device(CUDABackend(), Int32, n)
            mark_bridge_cells!(br_cpu, step_cpu.graph_mid)
            mark_bridge_cells!(br_gpu, step_gpu.graph_mid)
            @test br_cpu == to_host(br_gpu)
        end
    end
end
