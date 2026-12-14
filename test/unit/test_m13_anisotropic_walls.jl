using Test
using CUDA
using KernelAbstractions
using LinearAlgebra
using Typhoon

struct EllipsoidTestSDF <: AbstractFluidSDF
    cx::Float64
    cy::Float64
    cz::Float64
    rx::Float64
    ry::Float64
    rz::Float64
end

@inline function Typhoon.eval_sdf(s::EllipsoidTestSDF, x::Float64, y::Float64, z::Float64)
    dx = x - s.cx
    dy = y - s.cy
    dz = z - s.cz
    qx = dx / s.rx
    qy = dy / s.ry
    qz = dz / s.rz
    k0 = sqrt(qx * qx + qy * qy + qz * qz)
    if k0 <= 1.0e-15
        rmin = min(s.rx, min(s.ry, s.rz))
        return (-rmin, 1.0, 0.0, 0.0)
    end
    gx = qx / s.rx
    gy = qy / s.ry
    gz = qz / s.rz
    k1 = sqrt(gx * gx + gy * gy + gz * gz)
    phi = k0 * (k0 - 1.0) / max(k1, 1.0e-15)
    inv_k1 = 1.0 / max(k1, 1.0e-15)
    return (phi, gx * inv_k1, gy * inv_k1, gz * inv_k1)
end

@inline Typhoon.is_planar_sdf(::EllipsoidTestSDF) = false
@inline Typhoon.count_curved_components(::EllipsoidTestSDF) = Int32(1)
@inline Typhoon.mirror_cutoff(s::EllipsoidTestSDF, band::Float64) = min(band, 0.75 * min(s.rx, min(s.ry, s.rz)))

function m13_p4_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function m13_p4_clippers()
    return kokkos_clipper_available() ? (:julia, :kokkos) : (:julia,)
end

function set_smooth_nonuniform_state!(
    state::EulerState,
    eos::IdealGasEOS,
    cx_d::AbstractVector{Float64},
    cy_d::AbstractVector{Float64},
    cz_d::AbstractVector{Float64},
)
    backend = KernelAbstractions.get_backend(cx_d)
    cx = to_host(cx_d); cy = to_host(cy_d); cz = to_host(cz_d)
    n = length(cx)
    rho = Vector{Float64}(undef, n)
    u = Vector{Float64}(undef, n)
    v = Vector{Float64}(undef, n)
    w = Vector{Float64}(undef, n)
    p = Vector{Float64}(undef, n)
    for i in 1:n
        rho[i] = 1.15 + 0.30 * sin(2.3 * cx[i] + 1.7 * cy[i]) + 0.10 * cos(1.9 * cz[i])
        u[i] = 1.2 + 0.4 * cy[i] + 0.15 * sin(2.0 * cx[i])
        v[i] = -0.15 + 0.2 * cos(1.5 * cx[i] - 2.1 * cy[i])
        w[i] = 0.08 * sin(1.8 * cz[i] + 0.7 * cx[i])
        p[i] = 2.0 + 0.45 * cos(1.7 * cx[i] + 2.5 * cy[i]) + 0.15 * sin(1.3 * cz[i])
    end
    set_primitive_state!(
        state, eos,
        to_device(backend, rho), to_device(backend, u),
        to_device(backend, v), to_device(backend, w), to_device(backend, p),
    )
    return nothing
end

@testset "M13 Phase 4 Unit: Anisotropic Wall Layers & Geometry-Agnostic Bootstrap" begin
    @testset "1. Geometry-Agnostic SDF Iso-Surface Seeder & Curvature Sagitta Guard" begin
        for backend in m13_p4_backends()
            dom_unb = unbounded_domain()

            plate = RoundedPlateObstacleSDF(0.30, 0.12, 0.035)
            wcfg_plate = WallLayerConfig(
                dn_first = 0.006,
                dt_target = 0.072,
                growth_rate = 0.25,
                ar_max = 12.0,
                outer_isotropic_layers = 1,
                surface_relax_sweeps = 2,
                lloyd_sweeps = 1,
                seed_domain_walls = false,
            )
            surf_p = seed_sdf_isosurface_poisson(backend, plate, dom_unb, wcfg_plate)
            n_surf = length(surf_p.x)
            @test n_surf > 40

            sx_h = to_host(surf_p.x); sy_h = to_host(surf_p.y); sz_h = to_host(surf_p.z)
            rw_h = to_host(surf_p.rw); dt_h = to_host(surf_p.dt)
            max_phi_err = 0.0
            max_ar = 0.0
            max_sagitta_ratio = 0.0
            flat_dts = Float64[]
            edge_dts = Float64[]
            for k in 1:n_surf
                ph, _, _, _ = eval_sdf(plate, sx_h[k], sy_h[k], sz_h[k])
                max_phi_err = max(max_phi_err, abs(ph))
                max_ar = max(max_ar, dt_h[k] / wcfg_plate.dn_first)
                if isfinite(rw_h[k])
                    sag_lim = sqrt(4.0 * rw_h[k] * wcfg_plate.dn_first)
                    max_sagitta_ratio = max(max_sagitta_ratio, dt_h[k] / sag_lim)
                    push!(edge_dts, dt_h[k])
                else
                    push!(flat_dts, dt_h[k])
                end
            end
            @test max_phi_err < 1.0e-7
            @test max_ar <= wcfg_plate.ar_max + 1.0e-12
            @test max_sagitta_ratio <= 1.0 + 1.0e-12
            @test !isempty(flat_dts) && !isempty(edge_dts)
            @test minimum(edge_dts) < maximum(flat_dts)

            act_p, ws_p = bootstrap_anisotropic_wall_layers(backend, plate, dom_unb, wcfg_plate)
            @test length(act_p) > n_surf
            @test Int(sum(ws_p.is_wall_layer)) > 0
            step_p = build_active_static_step(act_p, 1.0e-3, dom_unb; sdf = plate)
            @test Float64(maximum(compute_csr_closure_residuals(step_p.graph_mid))) < 1.0e-11

            rot_plate = RigidBodySDF(plate, 0.25, -0.1, 0.15, quat_from_axis_angle(0.0, 1.0, 0.0, 0.35))
            act_rp, ws_rp = bootstrap_anisotropic_wall_layers(backend, rot_plate, dom_unb, wcfg_plate)
            @test length(act_rp) > 80
            step_rp = build_active_static_step(act_rp, 1.0e-3, dom_unb; sdf = rot_plate)
            @test Float64(maximum(compute_csr_closure_residuals(step_rp.graph_mid))) < 1.0e-11

            cap = RigidBodySDF(CapsuleObstacleSDF(0.25, 0.12), 0.70, 0.0, 0.0, Quaternion64())
            sph = SphereObstacleSDF(-0.60, 0.0, 0.0, 0.18)
            comp = CompositeSDF(sph, cap)
            wcfg_comp = WallLayerConfig(
                dn_first = 0.012,
                dt_target = 0.096,
                growth_rate = 0.25,
                ar_max = 8.0,
                outer_isotropic_layers = 1,
                surface_relax_sweeps = 2,
                lloyd_sweeps = 1,
                seed_domain_walls = false,
            )
            act_c, ws_c = bootstrap_anisotropic_wall_layers(backend, comp, dom_unb, wcfg_comp)
            step_c = build_active_static_step(act_c, 1.0e-3, dom_unb; sdf = comp)
            @test Float64(maximum(compute_csr_closure_residuals(step_c.graph_mid))) < 1.0e-11
            comp_gx = to_host(act_c.gen_x)
            @test count(x -> x < 0.0, comp_gx) > 30
            @test count(x -> x > 0.0, comp_gx) > 30

            ell = EllipsoidTestSDF(0.0, 0.0, 0.0, 0.30, 0.20, 0.18)
            dom_ell = closed_box_domain(-0.8, 0.8, -0.8, 0.8, -0.8, 0.8)
            wcfg_ell = WallLayerConfig(
                dn_first = 0.012,
                dt_target = 0.096,
                growth_rate = 0.25,
                ar_max = 8.0,
                outer_isotropic_layers = 1,
                surface_relax_sweeps = 2,
                lloyd_sweeps = 1,
                seed_domain_walls = false,
            )
            act_e, _ = bootstrap_anisotropic_wall_layers(backend, ell, dom_unb, wcfg_ell; search_bounds = (-0.4, 0.4, -0.3, 0.3, -0.3, 0.3))
            step_e = build_active_static_step(act_e, 1.0e-3, dom_unb; sdf = ell)
            @test length(act_e) > 50
            @test Float64(maximum(compute_csr_closure_residuals(step_e.graph_mid))) < 1.0e-11

            acfg_rp = ActiveSetConfig(h0 = 0.05, growth_rate = 0.25, h_max = 0.15, collar_layers = 2, lloyd_sweeps = 1)
            act_col = bootstrap_active_collar(backend, plate, dom_unb, acfg_rp)
            @test length(act_col) > 30
        end
    end

    @testset "2. AR=8-16 Prismatic Watertightness, WLSQ Linear Recovery & AMG Stability (Julia + Kokkos)" begin
        eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0e-3, Pr = 0.72)
        dom_ch = DomainBounds(
            0.0, 1.2, 0.0, 1.0, 0.0, 0.6;
            tag_xmin = FACE_PERIODIC, tag_xmax = FACE_PERIODIC,
            tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_SOLID_WALL,
            tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC,
        )

        for backend in m13_p4_backends()
            amg_iters_by_ar = Dict{Float64, Int}()
            for ar in (1.0, 8.0, 16.0)
                dt_val = 0.15
                dn_val = dt_val / ar
                wcfg = WallLayerConfig(
                    dn_first = dn_val,
                    dt_target = dt_val,
                    growth_rate = 0.20,
                    ar_max = 16.0,
                    fill_core = true,
                    surface_relax_sweeps = 0,
                    lloyd_sweeps = 0,
                    seed_domain_walls = true,
                )
                act, ws = bootstrap_anisotropic_wall_layers(backend, EmptySDF(), dom_ch, wcfg)
                n = length(act)
                @test n > 64

                vol_ref = nothing
                for clip in m13_p4_clippers()
                    step = build_active_static_step(act, 1.0e-3, dom_ch; clipper_backend = clip)
                    graph = step.graph_mid
                    vol_tot = Float64(sum(step.vol_mid))
                    @test abs(vol_tot - domain_volume(dom_ch)) / domain_volume(dom_ch) < 1.0e-12
                    @test Float64(maximum(compute_csr_closure_residuals(graph))) < 1.0e-12
                    ws_rec = PolyhedronWorkspace(backend, n)
                    met_rec = PolyhedronMetrics(backend, n)
                    st_rec = zeros_device(backend, Int32, n)
                    build_voronoi_cells!(
                        ws_rec, met_rec, st_rec,
                        act.gen_x, act.gen_y, act.gen_z, dom_ch;
                        clipper_backend = clip,
                    )
                    @test Int(maximum(abs.(st_rec))) == 0
                    rec = check_face_reciprocity(ws_rec, met_rec)
                    @test rec.unmatched == 0
                    @test rec.max_rel_area_err < 1.0e-12
                    @test rec.max_normal_err < 1.0e-12
                    if vol_ref === nothing
                        vol_ref = to_host(step.vol_mid)
                    else
                        @test maximum(abs.(to_host(step.vol_mid) .- vol_ref)) / maximum(vol_ref) < 1.0e-12
                    end

                    prim = PrimitiveState(backend, n)
                    cx_h = to_host(step.centroid_x_mid)
                    cy_h = to_host(step.centroid_y_mid)
                    cz_h = to_host(step.centroid_z_mid)
                    a_y = 2.75
                    b_y = -1.35
                    copyto!(prim.rho, to_device(backend, [1.2 + a_y * cy_h[i] for i in 1:n]))
                    copyto!(prim.u, to_device(backend, [0.5 + b_y * cy_h[i] for i in 1:n]))
                    copyto!(prim.v, to_device(backend, [0.3 + 0.9 * cy_h[i] for i in 1:n]))
                    copyto!(prim.w, to_device(backend, [-0.2 + 0.4 * cy_h[i] for i in 1:n]))
                    copyto!(prim.p, to_device(backend, [3.0 - 0.8 * cy_h[i] for i in 1:n]))

                    grads = PrimitiveGradients(backend, n)
                    compute_wlsq_gradients!(
                        grads, prim, graph,
                        step.gen_x_mid, step.gen_y_mid, step.gen_z_mid,
                        step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
                        step.face_dist,
                    )
                    @test maximum(abs.(to_host(grads.drho_dx))) < 1.0e-12
                    @test maximum(abs.(to_host(grads.drho_dy) .- a_y)) < 1.0e-12
                    @test maximum(abs.(to_host(grads.drho_dz))) < 1.0e-12
                    @test maximum(abs.(to_host(grads.du_dy) .- b_y)) < 1.0e-12
                    @test maximum(abs.(to_host(grads.dp_dy) .- (-0.8))) < 1.0e-12

                    if clip === first(m13_p4_clippers())
                        nf = Int(graph.n_faces)
                        w_lap = allocate_device(backend, Float64, nf)
                        Typhoon.compute_remap_laplacian_weights_kernel!(backend)(
                            w_lap, graph.face_tag, graph.face_area, step.face_dist; ndrange = nf
                        )
                        diag_d = allocate_device(backend, Float64, n)
                        Typhoon.compute_remap_laplacian_diag_kernel!(backend)(
                            diag_d, graph.cell_face_offsets, graph.cell_face_ids, graph.face_tag, w_lap; ndrange = n
                        )
                        vol_h = to_host(step.vol_mid)
                        rhs_h = [vol_h[i] * (sin(2π * cx_h[i] / 1.2) * cos(π * cy_h[i]) * cos(2π * cz_h[i] / 0.6)) for i in 1:n]
                        rhs_h .-= sum(rhs_h) / n
                        rhs_d = to_device(backend, rhs_h)
                        sol_d = zeros_device(backend, Float64, n)

                        amg_cfg = AMGConfig(smoother = :chebyshev, aggr_passes = 2)
                        amg_h = build_amg_hierarchy(
                            graph, w_lap, diag_d;
                            config = amg_cfg, zero_mean = true,
                        )
                        pcg_ws = PCGWorkspace(backend, n)
                        matvec! = (y, x) -> Typhoon.apply_remap_laplacian_kernel!(backend)(
                            y, x,
                            graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
                            graph.face_owner, graph.face_neighbor, graph.face_tag, w_lap; ndrange = n
                        )
                        precond! = (z, r) -> apply_amg_preconditioner!(z, r, amg_h)
                        res = solve_pcg!(
                            sol_d, matvec!, rhs_d, diag_d, pcg_ws;
                            preconditioner = precond!, rtol = 1.0e-10, atol = 1.0e-14,
                            max_iters = 100, zero_mean = true, flexible = true,
                        )
                        free_amg_hierarchy!(amg_h)
                        free_pcg_workspace!(pcg_ws)
                        @test res.converged
                        @test res.iterations <= 30
                        amg_iters_by_ar[ar] = Int(res.iterations)
                    end
                end
            end
            @test amg_iters_by_ar[16.0] <= max(30, 2 * amg_iters_by_ar[1.0] + 6)

            dom_cyl = extruded_slab_domain(-1.2, 1.2, -1.2, 1.2, 0.0, 0.04; x_tag = FACE_OPEN, y_tag = FACE_OPEN, z_tag = FACE_PERIODIC)
            cyl = CylinderObstacleSDF(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.35)
            wcfg_cyl = WallLayerConfig(
                dn_first = 0.005,
                dt_target = 0.055,
                growth_rate = 0.20,
                ar_max = 12.0,
                outer_isotropic_layers = 2,
                surface_relax_sweeps = 2,
                lloyd_sweeps = 2,
                seed_domain_walls = false,
            )
            act_cyl, _ = bootstrap_anisotropic_wall_layers(backend, cyl, dom_cyl, wcfg_cyl)
            for clip in m13_p4_clippers()
                step_cyl = build_active_static_step(act_cyl, 1.0e-3, dom_cyl; sdf = cyl, clipper_backend = clip)
                @test Float64(maximum(compute_csr_closure_residuals(step_cyl.graph_mid))) < 1.0e-11
            end
        end
    end

    @testset "3. Tangential-Only Lloyd & Body-Rigid Wall-Layer Moving GCL (< 1e-13)" begin
        dom_unb = unbounded_domain()
        cap_inner = CapsuleObstacleSDF(0.24, 0.22)
        rb0 = RigidBody6DOF(
            mass = 1.0,
            inertia_body = (0.1, 0.1, 0.1),
            pos = (0.0, 0.0, 0.0),
            vel = (0.8, -0.3, 0.2),
            quat = Quaternion64(),
            omega_body = (0.0, 0.0, 1.2),
        )
        dt_step = 0.008
        rb1 = RigidBody6DOF(
            mass = rb0.mass,
            inertia_body = rb0.inertia_body,
            pos = (rb0.pos[1] + rb0.vel[1] * dt_step, rb0.pos[2] + rb0.vel[2] * dt_step, rb0.pos[3] + rb0.vel[3] * dt_step),
            vel = rb0.vel,
            quat = quat_exp_step(rb0.quat, rb0.omega_body[1], rb0.omega_body[2], rb0.omega_body[3], dt_step),
            omega_body = rb0.omega_body,
        )
        sdf0 = rigid_body_sdf(rb0, cap_inner)
        sdf1 = rigid_body_sdf(rb1, cap_inner)

        wcfg = WallLayerConfig(
            dn_first = 0.008,
            dt_target = 0.064,
            growth_rate = 0.25,
            ar_max = 8.0,
            outer_isotropic_layers = 2,
            blend_layers = 2,
            surface_relax_sweeps = 2,
            lloyd_sweeps = 0,
            seed_domain_walls = false,
        )

        for backend in m13_p4_backends()
            act, ws = bootstrap_anisotropic_wall_layers(backend, sdf0, dom_unb, wcfg)
            n = length(act)

            gx0_h = to_host(act.gen_x); gy0_h = to_host(act.gen_y); gz0_h = to_host(act.gen_z)
            iwl_h = to_host(ws.is_wall_layer)
            phi_before = [eval_sdf(sdf0, gx0_h[i], gy0_h[i], gz0_h[i])[1] for i in 1:n]

            ws_poly = PolyhedronWorkspace(backend, n)
            met = PolyhedronMetrics(backend, n)
            st = zeros_device(backend, Int32, n)
            build_voronoi_cells!(
                ws_poly, met, st,
                act.gen_x, act.gen_y, act.gen_z, dom_unb;
                sdf = sdf0,
                mirror_band = 0.08,
                ambient_x = act.amb_x, ambient_y = act.amb_y, ambient_z = act.amb_z,
                init_radius = 1.0,
            )
            @test Int(maximum(abs.(st))) == 0

            tangential_lloyd_relax_step!(
                act.gen_x, act.gen_y, act.gen_z, met, dom_unb, sdf0;
                wall_state = ws, beta = 0.35, max_step_fraction = 0.20, preserve_iso_phi = true,
            )
            gx1_h = to_host(act.gen_x); gy1_h = to_host(act.gen_y); gz1_h = to_host(act.gen_z)
            max_phi_drift = maximum(
                abs(eval_sdf(sdf0, gx1_h[i], gy1_h[i], gz1_h[i])[1] - phi_before[i])
                for i in 1:n if iwl_h[i] == Int32(1)
            )
            @test max_phi_drift < 1.0e-11
            update_virtual_ambient_sites!(
                act, dom_unb, sdf0,
                ActiveSetConfig(h0 = wcfg.dn_first, growth_rate = wcfg.growth_rate, h_max = Float64(maximum(act.cell_h)), lloyd_sweeps = 0),
            )

            step0 = build_active_static_step(act, dt_step, dom_unb; sdf = sdf0)
            ufx = zeros_device(backend, Float64, n); fill!(ufx, 2.0)
            ufy = zeros_device(backend, Float64, n); fill!(ufy, 0.5)
            ufz = zeros_device(backend, Float64, n); fill!(ufz, -0.4)
            ugx = allocate_device(backend, Float64, n)
            ugy = allocate_device(backend, Float64, n)
            ugz = allocate_device(backend, Float64, n)

            compute_wall_layer_generator_velocity!(
                ugx, ugy, ugz,
                ufx, ufy, ufz,
                act.gen_x, act.gen_y, act.gen_z,
                step0, dt_step, dom_unb, sdf0;
                wall_state = ws,
                rigid_body = rb0,
                beta_outer = 0.25,
                beta_wall_tangential = 0.0,
            )

            for clip in m13_p4_clippers()
                mstep = build_active_moving_step(
                    act, ugx, ugy, ugz, dt_step, dom_unb;
                    sdf_start = sdf0, sdf_end = sdf1,
                    ambient_velocity = rb0.vel,
                    clipper_backend = clip,
                )
                gcl = compute_gcl_residuals(mstep)
                @test gcl.max_rel < 1.0e-13
                @test Float64(maximum(compute_csr_closure_residuals(mstep.graph_mid))) < 1.0e-12
                fs = verify_freestream_preservation(mstep, 1.2, 1.5, -0.3, 0.2, 2.5)
                @test fs.max_rel_err < 1.0e-10

                xe_h = to_host(mstep.gen_x_end); ye_h = to_host(mstep.gen_y_end); ze_h = to_host(mstep.gen_z_end)
                phi_end_drift = maximum(
                    abs(eval_sdf(sdf1, xe_h[i], ye_h[i], ze_h[i])[1] - eval_sdf(sdf0, gx1_h[i], gy1_h[i], gz1_h[i])[1])
                    for i in 1:n if iwl_h[i] == Int32(1)
                )
                @test phi_end_drift < 1.0e-11
            end
        end
    end

    @testset "4. Directional Normal Sheet Insert/Merge & Tangential Column Splitting" begin
        eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0e-4, Pr = 0.72)
        dom_ch = DomainBounds(
            0.0, 1.2, 0.0, 1.0, 0.0, 0.6;
            tag_xmin = FACE_PERIODIC, tag_xmax = FACE_PERIODIC,
            tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_SOLID_WALL,
            tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC,
        )
        acfg = ActiveSetConfig(h0 = 0.02, growth_rate = 0.20, h_max = 0.20, lloyd_sweeps = 0)

        for backend in m13_p4_backends()
            wcfg = WallLayerConfig(
                dn_first = 0.025,
                dt_target = 0.20,
                growth_rate = 0.20,
                ar_max = 12.0,
                fill_core = true,
                surface_relax_sweeps = 0,
                lloyd_sweeps = 0,
                seed_domain_walls = true,
            )

            act_fs, ws_fs = bootstrap_anisotropic_wall_layers(backend, EmptySDF(), dom_ch, wcfg)
            n0 = length(act_fs)
            step0 = build_active_static_step(act_fs, 1.0e-3, dom_ch)
            st_fs = EulerState(backend, n0)
            initialize_uniform_state!(st_fs, eos, 1.3, 2.2, -0.4, 0.5, 3.1)
            dn_fine = allocate_device(backend, Float64, n0); fill!(dn_fine, 0.008)

            st_fs1, n_nsplit_fs = refine_wall_layers_normal!(
                act_fs, st_fs, dn_fine, eos, dom_ch, EmptySDF(), acfg;
                wall_state = ws_fs, step = step0, max_passes = 1,
            )
            @test n_nsplit_fs > 0
            @test length(act_fs) == n0 + n_nsplit_fs
            p_fs1 = PrimitiveState(backend, length(act_fs))
            conserved_to_primitive!(p_fs1, st_fs1, eos)
            @test Float64(maximum(abs.(p_fs1.rho .- 1.3))) / 1.3 < 1.0e-13
            @test Float64(maximum(abs.(p_fs1.u .- 2.2))) / 2.2 < 1.0e-13
            @test Float64(maximum(abs.(p_fs1.p .- 3.1))) / 3.1 < 1.0e-13

            act, ws = bootstrap_anisotropic_wall_layers(backend, EmptySDF(), dom_ch, wcfg)
            n0 = length(act)
            step0 = build_active_static_step(act, 1.0e-3, dom_ch)
            st = EulerState(backend, n0)
            set_smooth_nonuniform_state!(st, eos, step0.centroid_x_mid, step0.centroid_y_mid, step0.centroid_z_mid)
            tot0 = compute_conserved_totals(st, step0.vol_mid)

            dn_fine = allocate_device(backend, Float64, n0); fill!(dn_fine, 0.008)
            st1, n_nsplit = refine_wall_layers_normal!(
                act, st, dn_fine, eos, dom_ch, EmptySDF(), acfg;
                wall_state = ws, step = step0, max_passes = 1,
            )
            @test n_nsplit > 0
            step1 = build_active_static_step(act, 1.0e-3, dom_ch)
            tot1 = compute_conserved_totals(st1, step1.vol_mid)
            @test abs(tot1.mass - tot0.mass) / tot0.mass < 1.0e-13
            @test abs(tot1.mom_x - tot0.mom_x) / max(abs(tot0.mom_x), 1.0) < 1.0e-13
            @test abs(tot1.energy - tot0.energy) / tot0.energy < 1.0e-13
            p1 = PrimitiveState(backend, length(act))
            conserved_to_primitive!(p1, st1, eos)
            @test Float64(minimum(p1.rho)) > 0.0
            @test Float64(minimum(p1.p)) > 0.0

            dn_coarse = allocate_device(backend, Float64, length(act)); fill!(dn_coarse, 0.20)
            st2, n_nmerge = coarsen_wall_layers_normal!(
                act, st1, ws, dn_coarse, eos, dom_ch, EmptySDF(), acfg;
                step = step1, max_passes = 1,
            )
            @test n_nmerge > 0
            step2 = build_active_static_step(act, 1.0e-3, dom_ch)
            tot2 = compute_conserved_totals(st2, step2.vol_mid)
            @test abs(tot2.mass - tot0.mass) / tot0.mass < 1.0e-13
            @test abs(tot2.mom_x - tot0.mom_x) / max(abs(tot0.mom_x), 1.0) < 1.0e-13
            @test abs(tot2.energy - tot0.energy) / tot0.energy < 1.0e-13
            p2 = PrimitiveState(backend, length(act))
            conserved_to_primitive!(p2, st2, eos)
            @test Float64(minimum(p2.rho)) > 0.0
            @test Float64(minimum(p2.p)) > 0.0

            dt_fine = allocate_device(backend, Float64, length(act)); fill!(dt_fine, 0.08)
            cols_before = ws.n_columns
            st3, n_tsplit = split_wall_columns_tangential!(
                act, st2, ws, dt_fine, eos, dom_ch, EmptySDF(), acfg;
                step = step2,
            )
            @test n_tsplit > 0
            @test ws.n_columns > cols_before
            step3 = build_active_static_step(act, 1.0e-3, dom_ch)
            tot3 = compute_conserved_totals(st3, step3.vol_mid)
            @test abs(tot3.mass - tot0.mass) / tot0.mass < 1.0e-13
            @test abs(tot3.mom_x - tot0.mom_x) / max(abs(tot0.mom_x), 1.0) < 1.0e-13
            @test abs(tot3.energy - tot0.energy) / tot0.energy < 1.0e-13
            @test Float64(maximum(compute_csr_closure_residuals(step3.graph_mid))) < 1.0e-12
            p3 = PrimitiveState(backend, length(act))
            conserved_to_primitive!(p3, st3, eos)
            @test Float64(minimum(p3.rho)) > 0.0
            @test Float64(minimum(p3.p)) > 0.0
        end
    end
end
