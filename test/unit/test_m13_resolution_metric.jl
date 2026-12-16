using Test
using CUDA
using KernelAbstractions
using LinearAlgebra
using Typhoon

function m13_res_test_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function build_cartesian_slab_cloud(
    nx::Int,
    ny::Int,
    domain::DomainBounds;
    jitter::Float64 = 0.0,
)
    lx, ly, lz = domain_lengths(domain)
    dx, dy = lx / nx, ly / ny
    zmid = 0.5 * (domain.zmin + domain.zmax)
    n = nx * ny
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = fill(zmid, n)
    idx = 0
    for j in 0:(ny - 1), i in 0:(nx - 1)
        idx += 1
        jx = jitter * dx * sin(1.7 * i + 2.3 * j + 0.4)
        jy = jitter * dy * cos(2.1 * i - 1.3 * j + 0.7)
        gx[idx] = clamp(domain.xmin + (i + 0.5) * dx + jx, domain.xmin + 0.05 * dx, domain.xmax - 0.05 * dx)
        gy[idx] = clamp(domain.ymin + (j + 0.5) * dy + jy, domain.ymin + 0.05 * dy, domain.ymax - 0.05 * dy)
    end
    return gx, gy, gz
end

function build_cartesian_3d_cloud(
    nx::Int,
    ny::Int,
    nz::Int,
    domain::DomainBounds;
    jitter::Float64 = 0.0,
)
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

function blasius_profile_table(eta_max::Float64 = 12.0, n_steps::Int = 12000)
    deta = eta_max / n_steps
    etas = Vector{Float64}(undef, n_steps + 1)
    fp = Vector{Float64}(undef, n_steps + 1)
    f = 0.0
    df = 0.0
    ddf = 0.3320573362151963
    etas[1] = 0.0
    fp[1] = 0.0
    for i in 1:n_steps
        k1_f = df
        k1_df = ddf
        k1_ddf = -0.5 * f * ddf

        f2 = f + 0.5 * deta * k1_f
        df2 = df + 0.5 * deta * k1_df
        ddf2 = ddf + 0.5 * deta * k1_ddf
        k2_f = df2
        k2_df = ddf2
        k2_ddf = -0.5 * f2 * ddf2

        f3 = f + 0.5 * deta * k2_f
        df3 = df + 0.5 * deta * k2_df
        ddf3 = ddf + 0.5 * deta * k2_ddf
        k3_f = df3
        k3_df = ddf3
        k3_ddf = -0.5 * f3 * ddf3

        f4 = f + deta * k3_f
        df4 = df + deta * k3_df
        ddf4 = ddf + deta * k3_ddf
        k4_f = df4
        k4_df = ddf4
        k4_ddf = -0.5 * f4 * ddf4

        f += (deta / 6.0) * (k1_f + 2.0 * k2_f + 2.0 * k3_f + k4_f)
        df += (deta / 6.0) * (k1_df + 2.0 * k2_df + 2.0 * k3_df + k4_df)
        ddf += (deta / 6.0) * (k1_ddf + 2.0 * k2_ddf + 2.0 * k3_ddf + k4_ddf)

        etas[i + 1] = i * deta
        fp[i + 1] = min(df, 1.0)
    end
    return etas, fp
end

function eval_blasius_fp(etas::Vector{Float64}, fp::Vector{Float64}, eta::Float64)
    if eta <= 0.0
        return 0.0
    elseif eta >= etas[end]
        return 1.0
    end
    idx = clamp(floor(Int, eta / (etas[2] - etas[1])) + 1, 1, length(etas) - 1)
    t = (eta - etas[idx]) / (etas[idx + 1] - etas[idx])
    return (1.0 - t) * fp[idx] + t * fp[idx + 1]
end

function max_lipschitz_violation(step::MovingVoronoiStep, h_host::Vector{Float64}, gamma::Float64)
    graph = step.graph_mid
    owners = to_host(graph.face_owner)
    nbrs = to_host(graph.face_neighbor)
    tags = to_host(graph.face_tag)
    dists = to_host(step.face_dist)
    max_viol = 0.0
    for f in 1:Int(graph.n_faces)
        tag = tags[f]
        if tag != FACE_INTERIOR && tag != FACE_PERIODIC
            continue
        end
        o = Int(owners[f])
        nb = Int(nbrs[f])
        if nb <= 0 || o == nb
            continue
        end
        ho = h_host[o]
        hn = h_host[nb]
        if isfinite(ho) && isfinite(hn)
            viol = abs(ho - hn) - gamma * dists[f]
            if viol > max_viol
                max_viol = viol
            end
        end
    end
    return max_viol
end

struct CustomEllipsoidTestSDF <: AbstractFluidSDF
    rx::Float64
    ry::Float64
    rz::Float64
end

@inline function Typhoon.eval_sdf(s::CustomEllipsoidTestSDF, x::Float64, y::Float64, z::Float64)
    r = sqrt(x * x + y * y + z * z)
    if r > 1.0e-15
        return (r - s.rx, x / r, y / r, z / r)
    else
        return (-s.rx, 1.0, 0.0, 0.0)
    end
end

@testset "M13 Phase 1 Unit: ResolutionConfig, L_ref-Free Sensors & Gradated Metric Field" begin
    @testset "ResolutionConfig presets, defaults & validation" begin
        cfg_default = ResolutionConfig()
        cfg_wmles = ResolutionConfig(:wmles)
        cfg_dns = ResolutionConfig(:dns)

        @test cfg_default == cfg_wmles
        @test cfg_wmles.base_flow_tol == 1.0e-3
        @test cfg_wmles.wall_model === true
        @test cfg_wmles.bl_cells == Int32(12)
        @test cfg_wmles.shock_capturing === true
        @test cfg_wmles.feature_cells == Int32(8)
        @test cfg_wmles.wake_decay == 0.015
        @test cfg_wmles.sgs_model === true
        @test cfg_wmles.max_cells == Int64(3_000_000)

        @test cfg_dns.base_flow_tol == 1.0e-4
        @test cfg_dns.wall_model === false
        @test cfg_dns.bl_cells == Int32(32)
        @test cfg_dns.shock_capturing === false
        @test cfg_dns.feature_cells == Int32(16)
        @test cfg_dns.wake_decay == 0.0
        @test cfg_dns.sgs_model === false
        @test cfg_dns.max_cells == Int64(3_000_000)

        @test cfg_wmles.gradation_rate == 0.12
        @test cfg_wmles.ar_max == 16.0
        @test cfg_wmles.guard_hops == Int32(2)
        @test cfg_wmles.split_ratio == 1.35
        @test cfg_wmles.coarsen_ratio == 0.6
        @test cfg_wmles.recycle_gain_margin == 2.2

        cfg_custom = ResolutionConfig(:dns; bl_cells = 24, max_cells = 50_000)
        @test cfg_custom.wall_model === false
        @test cfg_custom.bl_cells == Int32(24)
        @test cfg_custom.max_cells == Int64(50_000)

        @test_throws ErrorException ResolutionConfig(:unknown)
        @test_throws ErrorException ResolutionConfig(base_flow_tol = 0.0)
        @test_throws ErrorException ResolutionConfig(bl_cells = 0)
        @test_throws ErrorException ResolutionConfig(feature_cells = 0)
        @test_throws ErrorException ResolutionConfig(wake_decay = -0.1)
        @test_throws ErrorException ResolutionConfig(max_cells = 0)
        @test_throws ErrorException ResolutionConfig(gradation_rate = 0.0)
        @test_throws ErrorException ResolutionConfig(ar_max = 0.5)
    end

    @testset "Analytical SDF & domain wall curvature radii" begin
        @test eval_sdf_with_curvature(EmptySDF(), 1.0, 2.0, 3.0)[5] == Inf
        @test eval_sdf_with_curvature(plane_sdf_from_point_normal(0.0, 0.0, 0.0, 0.0, -1.0, 0.0), 0.0, 1.0, 0.0)[5] == Inf
        @test eval_sdf_with_curvature(SphereObstacleSDF(0.0, 0.0, 0.0, 0.75), 1.0, 0.0, 0.0)[5] == 0.75
        @test eval_sdf_with_curvature(CylinderObstacleSDF(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.4), 1.0, 0.0, 0.0)[5] == 0.4
        @test eval_sdf_with_curvature(CylinderDuctSDF(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.5), 0.0, 1.0, 0.0)[5] == 2.5
        @test eval_sdf_with_curvature(CapsuleObstacleSDF(1.0, 0.3), 0.2, 0.5, 0.0)[5] == 0.3
        @test eval_sdf_with_curvature(StadiumObstacleSDF(1.0, 0.25), 0.2, 0.5, 0.0)[5] == Inf
        @test eval_sdf_with_curvature(StadiumObstacleSDF(1.0, 0.25), 1.5, 0.1, 0.0)[5] == 0.25
        @test eval_sdf_with_curvature(RoundedPlateObstacleSDF(1.0, 0.5, 0.05), 0.2, 0.1, 0.2)[5] == Inf
        @test eval_sdf_with_curvature(RoundedPlateObstacleSDF(1.0, 0.5, 0.05), 1.2, 0.1, 0.05)[5] == 0.05

        rb = RigidBodySDF(SphereObstacleSDF(0.0, 0.0, 0.0, 0.6), 2.0, -1.0, 0.5, quat_from_axis_angle(0.0, 0.0, 1.0, 0.7))
        @test eval_sdf_with_curvature(rb, 3.0, -1.0, 0.5)[5] == 0.6

        comp = CompositeSDF((SphereObstacleSDF(-2.0, 0.0, 0.0, 0.3), SphereObstacleSDF(2.0, 0.0, 0.0, 0.9)))
        @test eval_sdf_with_curvature(comp, -1.5, 0.0, 0.0)[5] == 0.3
        @test eval_sdf_with_curvature(comp, 1.5, 0.0, 0.0)[5] == 0.9

        custom_sdf = CustomEllipsoidTestSDF(0.8, 0.8, 0.8)
        phi_c, _, _, _, rw_c = eval_sdf_with_curvature(custom_sdf, 1.2, 0.3, -0.2, 0.1)
        @test isapprox(rw_c, 0.8; rtol = 1.0e-5)
        @test isapprox(phi_c, sqrt(1.2^2 + 0.3^2 + 0.2^2) - 0.8; atol = 1.0e-12)

        ch_dom = unbounded_channel_domain(0.0, 2.0, 0.0, 0.1; y_tag = FACE_SOLID_WALL, z_tag = FACE_PERIODIC)
        phi_ch, gx_ch, gy_ch, gz_ch, rw_ch = eval_wall_distance_and_curvature(ch_dom, EmptySDF(), 0.5, 0.3, 0.05, 0.1)
        @test isapprox(phi_ch, 0.3; atol = 1.0e-14)
        @test (gx_ch, gy_ch, gz_ch) == (0.0, 1.0, 0.0)
        @test rw_ch == Inf
    end

    @testset "Existence sensor S_i (L_ref-free, quiescent-safe, CPU vs CUDA)" begin
        domain = extruded_slab_domain(-1.0, 1.0, -1.0, 1.0, 0.0, 0.1)
        gx_h, gy_h, gz_h = build_cartesian_slab_cloud(12, 12, domain)
        eos = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = 0.0, Pr = 0.72)
        base_still = BaseFlowState(1.2, 0.0, 0.0, 0.0, 1.0e5)
        base_moving = BaseFlowState(1.2, 50.0, 0.0, 0.0, 1.0e5)
        cfg = ResolutionConfig(:wmles)

        s_cpu_ref = nothing
        for backend in m13_res_test_backends()
            step = build_static_voronoi_step(
                to_device(backend, gx_h),
                to_device(backend, gy_h),
                to_device(backend, gz_h),
                1.0e-3,
                domain;
                sdf = EmptySDF(),
            )
            n = Int(step.graph_mid.n_cells)
            state = EulerState(backend, n)
            field = ResolutionField(backend, n)

            initialize_uniform_state!(state, eos, base_still.rho, base_still.u, base_still.v, base_still.w, base_still.p)
            compute_resolution_field!(field, state, step, eos, base_still, domain, EmptySDF(), cfg)
            @test maximum(to_host(field.sensor_S)) < 1.0e-13

            cx_h = to_host(step.centroid_x_mid)
            cy_h = to_host(step.centroid_y_mid)
            rho_h = [base_moving.rho * (1.0 + 0.05 * exp(-(x^2 + y^2) / 0.15)) for (x, y) in zip(cx_h, cy_h)]
            u_h = [base_moving.u + 5.0 * exp(-(x^2 + y^2) / 0.15) for (x, y) in zip(cx_h, cy_h)]
            v_h = zeros(Float64, n)
            w_h = zeros(Float64, n)
            p_h = [base_moving.p + 200.0 * exp(-(x^2 + y^2) / 0.15) for (x, y) in zip(cx_h, cy_h)]
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )
            reset_resolution_hysteresis!(field)
            compute_resolution_field!(field, state, step, eos, base_moving, domain, EmptySDF(), cfg)
            s_h = to_host(field.sensor_S)
            @test maximum(s_h) > 0.09
            @test minimum(s_h) < 1.0e-3
            if s_cpu_ref === nothing
                s_cpu_ref = s_h
            else
                @test maximum(abs.(s_h .- s_cpu_ref)) < 1.0e-12
            end
        end
    end

    @testset "Analytical Lamb-Oseen vortex r_c & wake_decay (CPU + GPU)" begin
        domain = extruded_slab_domain(-2.0, 2.0, -2.0, 2.0, 0.0, 0.1)
        gx_h, gy_h, gz_h = build_cartesian_slab_cloud(48, 48, domain)
        eos = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = 0.0, Pr = 0.72)
        r0 = 0.35
        gamma_circ = 2.0 * pi * r0 * 25.0
        rho_b = 1.2
        p_b = 1.0e5
        base_flow = BaseFlowState(rho_b, 0.0, 0.0, 0.0, p_b)

        rc_cpu_ref = nothing
        for backend in m13_res_test_backends()
            step = build_static_voronoi_step(
                to_device(backend, gx_h),
                to_device(backend, gy_h),
                to_device(backend, gz_h),
                1.0e-3,
                domain;
                sdf = EmptySDF(),
            )
            n = Int(step.graph_mid.n_cells)
            cx_h = to_host(step.centroid_x_mid)
            cy_h = to_host(step.centroid_y_mid)
            rho_h = fill(rho_b, n)
            u_h = Vector{Float64}(undef, n)
            v_h = Vector{Float64}(undef, n)
            w_h = zeros(Float64, n)
            p_h = Vector{Float64}(undef, n)
            for i in 1:n
                x = cx_h[i]; y = cy_h[i]
                r2 = x * x + y * y
                fac = r2 > 1.0e-20 ? (gamma_circ / (2.0 * pi * r2)) * (1.0 - exp(-r2 / (r0 * r0))) : (gamma_circ / (2.0 * pi * r0 * r0))
                u_h[i] = -y * fac
                v_h[i] = x * fac
                p_h[i] = p_b - 0.5 * rho_b * (u_h[i]^2 + v_h[i]^2)
            end

            state = EulerState(backend, n)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )
            field = ResolutionField(backend, n)
            cfg_no_decay = ResolutionConfig(:wmles; wake_decay = 0.0)
            cfg_decay = ResolutionConfig(:wmles; wake_decay = 0.1)

            compute_resolution_field!(field, state, step, eos, base_flow, domain, EmptySDF(), cfg_no_decay)
            rc_h = to_host(field.r_vortex)
            h_no_decay_empty = copy(to_host(field.h_target))

            center_idx = argmin([cx_h[i]^2 + cy_h[i]^2 for i in 1:n])
            core_ring_idxs = [i for i in 1:n if 0.7 * r0 <= sqrt(cx_h[i]^2 + cy_h[i]^2) <= 1.1 * r0]
            @test isfinite(rc_h[center_idx])
            @test abs(rc_h[center_idx] - r0) / r0 < 0.12
            min_core_rc = minimum(rc_h[core_ring_idxs])
            @test abs(min_core_rc - r0) / r0 < 0.08

            reset_resolution_hysteresis!(field)
            compute_resolution_field!(field, state, step, eos, base_flow, domain, EmptySDF(), cfg_decay)
            h_decay_empty = to_host(field.h_target)
            @test maximum(abs.(h_decay_empty .- h_no_decay_empty)) < 1.0e-13

            wall_plane = plane_sdf_from_point_normal(-3.0, 0.0, 0.0, -1.0, 0.0, 0.0)
            reset_resolution_hysteresis!(field)
            compute_resolution_field!(field, state, step, eos, base_flow, domain, wall_plane, cfg_no_decay)
            h_wall_no_decay = copy(to_host(field.h_raw))
            reset_resolution_hysteresis!(field)
            compute_resolution_field!(field, state, step, eos, base_flow, domain, wall_plane, cfg_decay)
            h_wall_decay = to_host(field.h_raw)
            @test h_wall_decay[center_idx] > 1.5 * h_wall_no_decay[center_idx]

            if rc_cpu_ref === nothing
                rc_cpu_ref = rc_h
            else
                finite_mask = isfinite.(rc_cpu_ref) .& isfinite.(rc_h)
                @test all(isfinite.(rc_cpu_ref) .== isfinite.(rc_h))
                @test maximum(abs.(rc_h[finite_mask] .- rc_cpu_ref[finite_mask])) < 1.0e-11
            end
        end
    end

    @testset "Analytical Log-Law & Blasius BL (delta & l_nu, detached-vortex immunity)" begin
        domain = extruded_slab_domain(0.0, 1.0, 0.0, 2.0, 0.0, 0.1; x_tag = FACE_PERIODIC, y_tag = FACE_SOLID_WALL, z_tag = FACE_PERIODIC)
        gx_h, gy_h, gz_h = build_cartesian_slab_cloud(10, 40, domain)
        rho0 = 1.2
        p0 = 1.0e5
        mu0 = 1.8e-5
        eos = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = mu0, Pr = 0.72)
        nu0 = mu0 / rho0

        delta_log_true = 0.80
        u_tau_true = 0.85
        l_nu_log_true = nu0 / u_tau_true
        yp_edge = delta_log_true / l_nu_log_true
        u_inf_log = u_tau_true * (log(yp_edge) / 0.41 + 5.2)
        base_log = BaseFlowState(rho0, u_inf_log, 0.0, 0.0, p0)

        etas, blas_fp = blasius_profile_table()
        delta_blas_true = 0.60
        u_inf_blas = 2.0
        nu_blas = 1.0e-4
        eos_blas = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = rho0 * nu_blas, Pr = 0.72)
        x_station = (delta_blas_true / 4.91)^2 * (u_inf_blas / nu_blas)
        tau_w_blas = rho0 * nu_blas * 0.3320573362151963 * u_inf_blas * sqrt(u_inf_blas / (nu_blas * x_station))
        u_tau_blas_true = sqrt(tau_w_blas / rho0)
        l_nu_blas_true = nu_blas / u_tau_blas_true
        base_blas = BaseFlowState(rho0, u_inf_blas, 0.0, 0.0, p0)

        for backend in m13_res_test_backends()
            step = build_static_voronoi_step(
                to_device(backend, gx_h),
                to_device(backend, gy_h),
                to_device(backend, gz_h),
                1.0e-3,
                domain;
                sdf = EmptySDF(),
            )
            n = Int(step.graph_mid.n_cells)
            cx_h = to_host(step.centroid_x_mid)
            cy_h = to_host(step.centroid_y_mid)

            u_log = Vector{Float64}(undef, n)
            v_log = zeros(Float64, n)
            for i in 1:n
                y = cy_h[i]
                if y <= delta_log_true
                    yp = y / l_nu_log_true
                    u_log[i] = u_tau_true * (log(yp) / 0.41 + 5.2)
                else
                    u_log[i] = u_inf_log
                end
                rx = cx_h[i] - 0.5
                ry = cy_h[i] - 1.45
                r2 = rx * rx + ry * ry
                rv = 0.12
                fac = 2.0 * (1.0 - exp(-r2 / (rv * rv))) / max(r2, 1.0e-12) * exp(-r2 / (4.0 * rv * rv))
                u_log[i] += -ry * fac
                v_log[i] += rx * fac
            end
            state = EulerState(backend, n)
            set_primitive_state!(
                state, eos,
                to_device(backend, fill(rho0, n)),
                to_device(backend, u_log),
                to_device(backend, v_log),
                to_device(backend, zeros(Float64, n)),
                to_device(backend, fill(p0, n)),
            )
            field = ResolutionField(backend, n)
            cfg_dns = ResolutionConfig(:dns)
            compute_resolution_field!(field, state, step, eos, base_log, domain, EmptySDF(), cfg_dns)

            delta_h = to_host(field.delta_bl)
            lnu_h = to_host(field.l_nu)
            bot_wall_idxs = [i for i in 1:n if cy_h[i] < 0.06]
            mid_freestream_idxs = [i for i in 1:n if 1.0 <= cy_h[i] <= 1.25]

            lnu_bot = [lnu_h[i] for i in bot_wall_idxs]
            @test all(isfinite.(lnu_bot))
            @test maximum(abs.(lnu_bot .- l_nu_log_true)) / l_nu_log_true < 0.02

            delta_bot = [delta_h[i] for i in bot_wall_idxs]
            @test maximum(abs.(delta_bot .- delta_log_true)) / delta_log_true < 0.10
            @test all(delta_h[mid_freestream_idxs] .== 0.0)

            u_blas = [
                cy_h[i] < 1.85 ?
                u_inf_blas * eval_blasius_fp(etas, blas_fp, cy_h[i] * sqrt(u_inf_blas / (nu_blas * x_station))) :
                u_inf_blas
                for i in 1:n
            ]
            set_primitive_state!(
                state, eos_blas,
                to_device(backend, fill(rho0, n)),
                to_device(backend, u_blas),
                to_device(backend, zeros(Float64, n)),
                to_device(backend, zeros(Float64, n)),
                to_device(backend, fill(p0, n)),
            )
            reset_resolution_hysteresis!(field)
            compute_resolution_field!(field, state, step, eos_blas, base_blas, domain, EmptySDF(), cfg_dns)
            delta_b_h = to_host(field.delta_bl)
            lnu_b_h = to_host(field.l_nu)
            @test maximum(abs.(lnu_b_h[bot_wall_idxs] .- l_nu_blas_true)) / l_nu_blas_true < 0.06
            @test maximum(abs.(delta_b_h[bot_wall_idxs] .- delta_blas_true)) / delta_blas_true < 0.12
        end
    end

    @testset "Analytical curved shock R_shock, viscous delta_shock & entropy scale l_s (CPU + GPU)" begin
        domain = extruded_slab_domain(-2.0, 2.0, -2.0, 2.0, 0.0, 0.1)
        gx_h, gy_h, gz_h = build_cartesian_slab_cloud(48, 48, domain)
        mu_s = 0.02
        eos = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = mu_s, Pr = 0.72)
        base_flow = BaseFlowState(1.0, 0.0, 0.0, 0.0, 1.0e5)

        r_sh_true = 1.15
        shock_w = 0.08
        du_jump = 300.0
        rho_mid = 2.0
        delta_sh_true = (mu_s / rho_mid) / du_jump

        l_s_true = 0.75

        for backend in m13_res_test_backends()
            step = build_static_voronoi_step(
                to_device(backend, gx_h),
                to_device(backend, gy_h),
                to_device(backend, gz_h),
                1.0e-3,
                domain;
                sdf = EmptySDF(),
            )
            n = Int(step.graph_mid.n_cells)
            cx_h = to_host(step.centroid_x_mid)
            cy_h = to_host(step.centroid_y_mid)

            rho_h = Vector{Float64}(undef, n)
            u_h = Vector{Float64}(undef, n)
            v_h = Vector{Float64}(undef, n)
            w_h = zeros(Float64, n)
            p_h = Vector{Float64}(undef, n)
            for i in 1:n
                x = cx_h[i]; y = cy_h[i]
                r = max(sqrt(x * x + y * y), 1.0e-12)
                t_sh = 0.5 * (1.0 - tanh((r - r_sh_true) / shock_w))
                ur = -(450.0 - du_jump * t_sh)
                u_h[i] = ur * (x / r)
                v_h[i] = ur * (y / r)
                rho_h[i] = 1.0 + 2.0 * t_sh
                p_h[i] = 1.0e5 * (1.0 + 3.0 * t_sh)
            end

            state = EulerState(backend, n)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )
            field = ResolutionField(backend, n)
            compute_resolution_field!(field, state, step, eos, base_flow, domain, EmptySDF(), ResolutionConfig(:dns))

            psi_h = to_host(field.psi_shock)
            rsh_h = to_host(field.r_shock)
            dsh_h = to_host(field.delta_shock)

            shock_idxs = [i for i in 1:n if abs(sqrt(cx_h[i]^2 + cy_h[i]^2) - r_sh_true) < 0.06]
            @test !isempty(shock_idxs)
            @test all(psi_h[shock_idxs] .> 0.8)
            rsh_vals = [rsh_h[i] for i in shock_idxs if isfinite(rsh_h[i])]
            @test !isempty(rsh_vals)
            median_rsh = sort(rsh_vals)[div(length(rsh_vals) + 1, 2)]
            @test abs(median_rsh - r_sh_true) / r_sh_true < 0.08

            dsh_vals = [dsh_h[i] for i in shock_idxs if isfinite(dsh_h[i])]
            @test !isempty(dsh_vals)
            min_dsh = minimum(dsh_vals)
            @test 0.5 * delta_sh_true <= min_dsh <= 2.5 * delta_sh_true

            rho_ent = [1.2 * exp(-0.5 * sin(2.0 * pi * x / 4.0) * (4.0 / (2.0 * pi * l_s_true))) for x in cx_h]
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_ent),
                to_device(backend, fill(20.0, n)),
                to_device(backend, zeros(Float64, n)),
                to_device(backend, zeros(Float64, n)),
                to_device(backend, fill(1.0e5, n)),
            )
            reset_resolution_hysteresis!(field)
            compute_resolution_field!(field, state, step, eos, BaseFlowState(1.2, 20.0, 0.0, 0.0, 1.0e5), domain, EmptySDF(), ResolutionConfig(:wmles))
            ls_h = to_host(field.l_entropy)
            psi_ent = to_host(field.psi_shock)
            @test maximum(psi_ent) < 1.0e-12
            origin_idxs = [i for i in 1:n if abs(cx_h[i]) < 0.06]
            @test !isempty(origin_idxs)
            @test maximum(abs.(ls_h[origin_idxs] .- (2.0 * l_s_true))) / (2.0 * l_s_true) < 0.02
        end
    end

    @testset "Analytical Kolmogorov scale eta & smooth-wave h_wave (3D CPU + GPU)" begin
        domain = periodic_box_domain(0.0, 2.0 * pi, 0.0, 2.0 * pi, 0.0, 2.0 * pi)
        gx_h, gy_h, gz_h = build_cartesian_3d_cloud(16, 16, 16, domain)
        rho0 = 1.0
        p0 = 1.0e5
        mu0 = 0.01
        nu0 = mu0 / rho0
        eos = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = mu0, Pr = 0.72)
        U0 = 10.0
        base_flow = BaseFlowState(rho0, 0.0, 0.0, 0.0, p0)

        for backend in m13_res_test_backends()
            step = build_static_voronoi_step(
                to_device(backend, gx_h),
                to_device(backend, gy_h),
                to_device(backend, gz_h),
                1.0e-3,
                domain;
                sdf = EmptySDF(),
            )
            n = Int(step.graph_mid.n_cells)
            cx_h = to_host(step.centroid_x_mid)
            cy_h = to_host(step.centroid_y_mid)
            cz_h = to_host(step.centroid_z_mid)

            u_h = [U0 * sin(x) * cos(y) * cos(z) for (x, y, z) in zip(cx_h, cy_h, cz_h)]
            v_h = [-U0 * cos(x) * sin(y) * cos(z) for (x, y, z) in zip(cx_h, cy_h, cz_h)]
            w_h = zeros(Float64, n)
            state = EulerState(backend, n)
            set_primitive_state!(
                state, eos,
                to_device(backend, fill(rho0, n)),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, fill(p0, n)),
            )
            field = ResolutionField(backend, n)
            compute_resolution_field!(field, state, step, eos, base_flow, domain, EmptySDF(), ResolutionConfig(:dns))
            eta_h = to_host(field.eta_kolm)

            max_rel_err = 0.0
            checked = 0
            for i in 1:n
                x = cx_h[i]; y = cy_h[i]; z = cz_h[i]
                dux = U0 * cos(x) * cos(y) * cos(z)
                duy = -U0 * sin(x) * sin(y) * cos(z)
                duz = -U0 * sin(x) * cos(y) * sin(z)
                dvx = U0 * sin(x) * sin(y) * cos(z)
                dvy = -U0 * cos(x) * cos(y) * cos(z)
                dvz = U0 * cos(x) * sin(y) * sin(z)
                s12 = 0.5 * (duy + dvx)
                s13 = 0.5 * duz
                s23 = 0.5 * dvz
                s_sq = dux^2 + dvy^2 + 2.0 * (s12^2 + s13^2 + s23^2)
                if s_sq > 0.25 * U0^2
                    eps_exact = 2.0 * nu0 * s_sq
                    eta_exact = (nu0^3 / eps_exact)^0.25
                    rel = abs(eta_h[i] - eta_exact) / eta_exact
                    if rel > max_rel_err
                        max_rel_err = rel
                    end
                    checked += 1
                end
            end
            @test checked > 100
            @test max_rel_err < 0.03

            mu_t_dev = to_device(backend, fill(3.0 * mu0, n))
            reset_resolution_hysteresis!(field)
            compute_resolution_field!(field, state, step, eos, base_flow, domain, EmptySDF(), ResolutionConfig(:dns); mu_t = mu_t_dev)
            eta_sgs_h = to_host(field.eta_kolm)
            @test maximum(abs.(eta_sgs_h ./ eta_h .- (1.0 / 4.0)^0.25)) < 1.0e-12

            amp_p = 0.05
            p_wave = [p0 * (1.0 + amp_p * sin(x)) for x in cx_h]
            set_primitive_state!(
                state, eos,
                to_device(backend, fill(rho0, n)),
                to_device(backend, zeros(Float64, n)),
                to_device(backend, zeros(Float64, n)),
                to_device(backend, zeros(Float64, n)),
                to_device(backend, p_wave),
            )
            reset_resolution_hysteresis!(field)
            cfg_w = ResolutionConfig(:wmles)
            compute_resolution_field!(field, state, step, eos, base_flow, domain, EmptySDF(), cfg_w)
            hw_h = to_host(field.h_wave)
            peak_idxs = [i for i in 1:n if abs(sin(cx_h[i])) > 0.95]
            hw_exact = sqrt(8.0 * cfg_w.base_flow_tol / amp_p)
            @test abs(minimum(hw_h[peak_idxs]) - hw_exact) / hw_exact < 0.08

            dim3, slab3, _ = detect_mesh_dimension(step.gen_x_mid, step.gen_y_mid, step.gen_z_mid, domain)
            @test dim3 == Int32(3) && slab3 == 1.0
            n_pred_3d = predict_cell_count(step.vol_mid, field.dn_target, field.dt_target, dim3, slab3)
            cap_3d = max(Int(floor(0.2 * n_pred_3d)), 100)
            cfg_3d_cap = ResolutionConfig(:wmles; max_cells = cap_3d)
            reset_resolution_hysteresis!(field)
            compute_resolution_field!(field, state, step, eos, base_flow, domain, EmptySDF(), cfg_3d_cap)
            @test field.budget_scale > 1.0
            n_pred_3d_after = predict_cell_count(step.vol_mid, field.dn_target, field.dt_target, dim3, slab3)
            @test n_pred_3d_after <= Float64(cap_3d) + 1.0e-6
            @test max_lipschitz_violation(step, to_host(field.h_target), cfg_3d_cap.gradation_rate) <= 1.0e-12
        end
    end

    @testset "Strict 100x geometric scale invariance (zero L_ref dependence)" begin
        scale = 100.0
        dom1 = extruded_slab_domain(-2.0, 2.0, -2.0, 2.0, 0.0, 0.1)
        dom100 = extruded_slab_domain(-2.0 * scale, 2.0 * scale, -2.0 * scale, 2.0 * scale, 0.0, 0.1 * scale)
        sdf1 = CylinderObstacleSDF(-0.6, 0.0, 0.0, 0.0, 0.0, 1.0, 0.35)
        sdf100 = CylinderObstacleSDF(-0.6 * scale, 0.0, 0.0, 0.0, 0.0, 1.0, 0.35 * scale)

        gx1_raw, gy1_raw, gz1_raw = build_cartesian_slab_cloud(28, 28, dom1; jitter = 0.1)
        keep = [eval_sdf(sdf1, gx1_raw[i], gy1_raw[i], gz1_raw[i])[1] > 0.03 for i in eachindex(gx1_raw)]
        gx1 = gx1_raw[keep]; gy1 = gy1_raw[keep]; gz1 = gz1_raw[keep]
        gx100 = gx1 .* scale; gy100 = gy1 .* scale; gz100 = gz1 .* scale

        eos1 = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = 1.0e-3, Pr = 0.72)
        eos100 = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = 1.0e-3 * scale, Pr = 0.72)
        base_flow = BaseFlowState(1.2, 40.0, 0.0, 0.0, 1.0e5)

        for backend in m13_res_test_backends()
            step1 = build_static_voronoi_step(to_device(backend, gx1), to_device(backend, gy1), to_device(backend, gz1), 1.0e-3, dom1; sdf = sdf1)
            step100 = build_static_voronoi_step(to_device(backend, gx100), to_device(backend, gy100), to_device(backend, gz100), 1.0e-3, dom100; sdf = sdf100)
            n = Int(step1.graph_mid.n_cells)
            cx1 = to_host(step1.centroid_x_mid)
            cy1 = to_host(step1.centroid_y_mid)

            rho_h = Vector{Float64}(undef, n)
            u_h = Vector{Float64}(undef, n)
            v_h = Vector{Float64}(undef, n)
            w_h = zeros(Float64, n)
            p_h = Vector{Float64}(undef, n)
            for i in 1:n
                x = cx1[i]; y = cy1[i]
                phi_i = eval_sdf(sdf1, x, y, 0.05)[1]
                vx = x - 0.8; vy = y - 0.2
                r2 = vx * vx + vy * vy
                r0 = 0.3
                vf = 15.0 * (1.0 - exp(-r2 / (r0 * r0))) / max(r2, 1.0e-12)
                bl_damp = 1.0 - exp(-max(phi_i, 0.0) / 0.18)
                u_h[i] = 40.0 * bl_damp - vy * vf
                v_h[i] = vx * vf
                rho_h[i] = 1.2 * (1.0 + 0.15 * exp(-((x + 0.1)^2 + y^2) / 0.25))
                p_h[i] = 1.0e5 * (1.0 + 0.4 * 0.5 * (1.0 - tanh((x + 1.1) / 0.15)))
            end

            st1 = EulerState(backend, n)
            st100 = EulerState(backend, n)
            for (st, eos_cur) in ((st1, eos1), (st100, eos100))
                set_primitive_state!(
                    st, eos_cur,
                    to_device(backend, rho_h),
                    to_device(backend, u_h),
                    to_device(backend, v_h),
                    to_device(backend, w_h),
                    to_device(backend, p_h),
                )
            end

            for preset in (:dns, :wmles)
                cfg = ResolutionConfig(preset; max_cells = 1_500)
                f1 = ResolutionField(backend, n)
                f100 = ResolutionField(backend, n)
                compute_resolution_field!(f1, st1, step1, eos1, base_flow, dom1, sdf1, cfg)
                compute_resolution_field!(f100, st100, step100, eos100, base_flow, dom100, sdf100, cfg)

                @test maximum(abs.(to_host(f100.sensor_S) .- to_host(f1.sensor_S))) < 1.0e-10
                @test abs(f100.budget_scale - f1.budget_scale) / max(f1.budget_scale, 1.0) < 1.0e-10

                for fname in (:delta_bl, :l_nu, :wall_rw, :r_vortex, :l_entropy, :eta_kolm, :h_wave, :h_target, :dn_target, :dt_target)
                    a1 = to_host(getfield(f1, fname))
                    a100 = to_host(getfield(f100, fname))
                    fin1 = isfinite.(a1)
                    fin100 = isfinite.(a100)
                    @test all(fin1 .== fin100)
                    if any(fin1)
                        denom = max.(abs.(a1[fin1] .* scale), 1.0e-12 * scale)
                        @test maximum(abs.(a100[fin1] .- a1[fin1] .* scale) ./ denom) < 1.0e-9
                    end
                end
            end
        end
    end

    @testset "Monotonicity (:dns <= :wmles), anisotropic guards, Lipschitz bound, budget scaling & hysteresis" begin
        dom = extruded_slab_domain(-2.0, 2.0, -2.0, 2.0, 0.0, 0.1)
        sdf = CylinderObstacleSDF(-0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.35)
        gx_raw, gy_raw, gz_raw = build_cartesian_slab_cloud(28, 28, dom; jitter = 0.12)
        keep = [eval_sdf(sdf, gx_raw[i], gy_raw[i], gz_raw[i])[1] > 0.03 for i in eachindex(gx_raw)]
        gx_h = gx_raw[keep]; gy_h = gy_raw[keep]; gz_h = gz_raw[keep]

        eos = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = 0.015, Pr = 0.72)
        base_flow = BaseFlowState(1.2, 60.0, 0.0, 0.0, 1.0e5)

        h_dns_cpu = nothing
        for backend in m13_res_test_backends()
            step = build_static_voronoi_step(to_device(backend, gx_h), to_device(backend, gy_h), to_device(backend, gz_h), 1.0e-3, dom; sdf = sdf)
            n = Int(step.graph_mid.n_cells)
            cx_h = to_host(step.centroid_x_mid)
            cy_h = to_host(step.centroid_y_mid)

            rho_h = Vector{Float64}(undef, n)
            u_h = Vector{Float64}(undef, n)
            v_h = Vector{Float64}(undef, n)
            w_h = zeros(Float64, n)
            p_h = Vector{Float64}(undef, n)
            for i in 1:n
                x = cx_h[i]; y = cy_h[i]
                phi_i = eval_sdf(sdf, x, y, 0.05)[1]
                vx = x - 0.7; vy = y - 0.15
                r2 = vx * vx + vy * vy
                vf = 20.0 * (1.0 - exp(-r2 / 0.09)) / max(r2, 1.0e-12)
                u_h[i] = 60.0 * (1.0 - exp(-max(phi_i, 0.0) / 0.15)) - vy * vf
                v_h[i] = vx * vf
                rho_h[i] = 1.2 * (1.0 + 0.1 * exp(-r2 / 0.2))
                p_h[i] = 1.0e5 * (1.0 + 0.6 * 0.5 * (1.0 - tanh((x + 1.0) / 0.12)))
            end

            state = EulerState(backend, n)
            set_primitive_state!(
                state, eos,
                to_device(backend, rho_h),
                to_device(backend, u_h),
                to_device(backend, v_h),
                to_device(backend, w_h),
                to_device(backend, p_h),
            )

            cfg_dns = ResolutionConfig(:dns)
            cfg_wmles = ResolutionConfig(:wmles)
            f_dns = ResolutionField(backend, n)
            f_wmles = ResolutionField(backend, n)
            compute_resolution_field!(f_dns, state, step, eos, base_flow, dom, sdf, cfg_dns)
            compute_resolution_field!(f_wmles, state, step, eos, base_flow, dom, sdf, cfg_wmles)

            h_dns = to_host(f_dns.h_target)
            h_wmles = to_host(f_wmles.h_target)
            dn_dns = to_host(f_dns.dn_target)
            dt_dns = to_host(f_dns.dt_target)
            dn_wmles = to_host(f_wmles.dn_target)
            dt_wmles = to_host(f_wmles.dt_target)
            rw_h = to_host(f_dns.wall_rw)

            @test f_dns.budget_scale == 1.0
            @test f_wmles.budget_scale == 1.0
            @test all(isfinite.(h_dns)) && all(isfinite.(h_wmles))
            @test all(h_dns .<= h_wmles .+ 1.0e-12)
            @test all(dn_dns .<= dn_wmles .+ 1.0e-12)
            @test all(dt_dns .<= dt_wmles .+ 1.0e-12)
            @test minimum(h_dns) < 0.5 * minimum(h_wmles)

            cfg_mid = ResolutionConfig(:dns; wall_model = true, shock_capturing = true, sgs_model = true)
            f_mid = ResolutionField(backend, n)
            compute_resolution_field!(f_mid, state, step, eos, base_flow, dom, sdf, cfg_mid)
            h_mid = to_host(f_mid.h_target)
            @test all(h_dns .<= h_mid .+ 1.0e-12)
            @test all(h_mid .<= h_wmles .+ 1.0e-12)

            eos_high_re = IdealGasEOS(gamma = 1.4, R_gas = 287.058, mu = 2.0e-4, Pr = 0.72)
            f_high_re = ResolutionField(backend, n)
            compute_resolution_field!(f_high_re, state, step, eos_high_re, base_flow, dom, sdf, cfg_dns)
            @test f_high_re.budget_scale > 1.0
            dim_hr, slab_hr, _ = detect_mesh_dimension(step.gen_x_mid, step.gen_y_mid, step.gen_z_mid, dom)
            @test predict_cell_count(step.vol_mid, f_high_re.dn_target, f_high_re.dt_target, dim_hr, slab_hr) <= Float64(cfg_dns.max_cells) + 1.0e-6
            @test max_lipschitz_violation(step, to_host(f_high_re.h_target), cfg_dns.gradation_rate) <= 1.0e-12

            @test all(dt_dns .>= dn_dns .- 1.0e-14)
            @test all(dt_dns .<= cfg_dns.ar_max .* dn_dns .+ 1.0e-12)
            for i in 1:n
                if isfinite(rw_h[i])
                    @test dt_dns[i] <= sqrt(4.0 * rw_h[i] * dn_dns[i]) + 1.0e-12
                end
            end

            @test max_lipschitz_violation(step, h_dns, cfg_dns.gradation_rate) <= 1.0e-12
            @test max_lipschitz_violation(step, h_wmles, cfg_wmles.gradation_rate) <= 1.0e-12

            dim, slab_t, _ = detect_mesh_dimension(step.gen_x_mid, step.gen_y_mid, step.gen_z_mid, dom)
            @test dim == Int32(2) && isapprox(slab_t, 0.1; atol = 1.0e-14)
            n_pred_unscaled = predict_cell_count(step.vol_mid, f_dns.dn_target, f_dns.dt_target, dim, slab_t)
            tight_cap = max(Int(floor(0.25 * n_pred_unscaled)), 100)
            cfg_budget = ResolutionConfig(:dns; max_cells = tight_cap)
            f_budget = ResolutionField(backend, n)
            compute_resolution_field!(f_budget, state, step, eos, base_flow, dom, sdf, cfg_budget)

            @test f_budget.budget_scale > 1.0
            n_pred_scaled = predict_cell_count(step.vol_mid, f_budget.dn_target, f_budget.dt_target, dim, slab_t)
            @test n_pred_scaled <= Float64(tight_cap) + 1.0e-6
            @test max_lipschitz_violation(step, to_host(f_budget.h_target), cfg_budget.gradation_rate) <= 1.0e-12

            f_hyst = ResolutionField(backend, n)
            compute_resolution_field!(f_hyst, state, step, eos, base_flow, dom, sdf, cfg_dns)
            h_step1 = copy(to_host(f_hyst.h_target))
            compute_resolution_field!(f_hyst, state, step, eos, base_flow, dom, sdf, cfg_wmles)
            h_coarsening = copy(to_host(f_hyst.h_target))
            @test all(h_coarsening .>= h_step1 .- 1.0e-12)
            @test maximum(h_coarsening) < maximum(h_wmles)
            @test max_lipschitz_violation(step, h_coarsening, cfg_wmles.gradation_rate) <= 1.0e-12

            compute_resolution_field!(f_hyst, state, step, eos, base_flow, dom, sdf, cfg_dns)
            h_refining = to_host(f_hyst.h_target)
            @test maximum(abs.(h_refining .- h_step1)) < 1.0e-12

            if h_dns_cpu === nothing
                h_dns_cpu = h_dns
            else
                @test maximum(abs.(h_dns .- h_dns_cpu)) < 1.0e-11
            end
        end
    end
end
