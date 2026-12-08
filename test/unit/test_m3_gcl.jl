using CUDA
using KernelAbstractions
using LinearAlgebra
using Test
using Typhoon

function m3_jittered_points(
    nx::Int,
    ny::Int,
    nz::Int,
    xmin::Float64,
    xmax::Float64,
    ymin::Float64,
    ymax::Float64,
    zmin::Float64,
    zmax::Float64;
    jitter::Float64 = 0.25,
    jitter_z::Float64 = jitter,
    seed::UInt64 = UInt64(0x2468ace13579bdf0),
)
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny
    dz = (zmax - zmin) / nz
    n = nx * ny * nz
    xs = Vector{Float64}(undef, n)
    ys = Vector{Float64}(undef, n)
    zs = Vector{Float64}(undef, n)
    state = seed
    idx = 0
    for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
        idx += 1
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        rx = Float64((state >> 11) & UInt64(0x1fffffffffffff)) / Float64(UInt64(1) << 53) - 0.5
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        ry = Float64((state >> 11) & UInt64(0x1fffffffffffff)) / Float64(UInt64(1) << 53) - 0.5
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        rz = Float64((state >> 11) & UInt64(0x1fffffffffffff)) / Float64(UInt64(1) << 53) - 0.5

        xs[idx] = xmin + (i + 0.5 + jitter * rx) * dx
        ys[idx] = ymin + (j + 0.5 + jitter * ry) * dy
        zs[idx] = zmin + (k + 0.5 + jitter_z * rz) * dz
    end
    return xs, ys, zs
end

function m3_random_velocities(n::Int, scale::Float64; seed::UInt64 = UInt64(0x9e3779b97f4a7c15))
    vx = Vector{Float64}(undef, n)
    vy = Vector{Float64}(undef, n)
    vz = Vector{Float64}(undef, n)
    state = seed
    for i in 1:n
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        rx = 2.0 * Float64((state >> 11) & UInt64(0x1fffffffffffff)) / Float64(UInt64(1) << 53) - 1.0
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        ry = 2.0 * Float64((state >> 11) & UInt64(0x1fffffffffffff)) / Float64(UInt64(1) << 53) - 1.0
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        rz = 2.0 * Float64((state >> 11) & UInt64(0x1fffffffffffff)) / Float64(UInt64(1) << 53) - 1.0
        vx[i] = scale * rx
        vy[i] = scale * ry
        vz[i] = scale * rz
    end
    return vx, vy, vz
end

@kernel function test_ring_laplacian_kernel!(y, @Const(x), n::Int32, diag_shift::Float64)
    i = Int32(@index(Global))
    @inbounds begin
        im1 = i == Int32(1) ? n : (i - Int32(1))
        ip1 = i == n ? Int32(1) : (i + Int32(1))
        y[i] = (2.0 + diag_shift) * x[i] - x[im1] - x[ip1]
    end
end

function run_m3_unit_suite(backend)
    @testset "On-device PCG solver (SPD and singular zero-mean)" begin
        n = 32
        b_h = [sin(2.0 * pi * (i - 0.5) / n) + 0.3 * cos(4.0 * pi * (i - 0.5) / n) for i in 1:n]
        b_h .-= sum(b_h) / n
        b_d = to_device(backend, b_h)
        x_d = zeros_device(backend, Float64, n)
        ws_pcg = PCGWorkspace(backend, n)

        diag_spd = allocate_device(backend, Float64, n)
        fill!(diag_spd, 2.5)
        apply_spd! = (y, v) -> test_ring_laplacian_kernel!(backend)(y, v, Int32(n), 0.5; ndrange = n)
        res_spd = solve_pcg!(x_d, apply_spd!, b_d, diag_spd, ws_pcg; rtol = 1.0e-14, zero_mean = false)
        synchronize_backend(backend)
        @test res_spd.converged
        @test res_spd.relative_residual < 1.0e-13

        y_check = zeros_device(backend, Float64, n)
        apply_spd!(y_check, x_d)
        synchronize_backend(backend)
        @test norm(to_host(y_check) .- b_h) / norm(b_h) < 1.0e-13

        diag_sing = allocate_device(backend, Float64, n)
        fill!(diag_sing, 2.0)
        apply_sing! = (y, v) -> test_ring_laplacian_kernel!(backend)(y, v, Int32(n), 0.0; ndrange = n)
        res_sing = solve_pcg!(x_d, apply_sing!, b_d, diag_sing, ws_pcg; rtol = 1.0e-14, zero_mean = true)
        synchronize_backend(backend)
        @test res_sing.converged
        @test res_sing.relative_residual < 1.0e-13

        apply_sing!(y_check, x_d)
        synchronize_backend(backend)
        @test norm(to_host(y_check) .- b_h) / norm(b_h) < 1.0e-13
        @test abs(sum(to_host(x_d)) / n) < 1.0e-13
    end

    @testset "SDF interpolation" begin
        @test interpolate_sdf(EmptySDF(), EmptySDF(), 0.5) === EmptySDF()

        p0 = plane_sdf_from_point_normal(0.2, 0.0, 0.0, -1.0, 0.0, 0.0)
        p1 = plane_sdf_from_point_normal(0.4, 0.0, 0.0, -1.0, 0.0, 0.0)
        pm = interpolate_sdf(p0, p1, 0.5)
        @test abs(eval_sdf(pm, 0.3, 0.0, 0.0)[1]) < 1.0e-15

        s0 = SphereObstacleSDF(0.3, 0.4, 0.5, 0.15)
        s1 = SphereObstacleSDF(0.7, 0.4, 0.5, 0.25)
        sm = interpolate_sdf(s0, s1, 0.5)
        @test sm.cx ≈ 0.5
        @test sm.cy ≈ 0.4
        @test sm.cz ≈ 0.5
        @test sm.radius ≈ 0.20

        comp = interpolate_sdf(CompositeSDF(p0, s0), CompositeSDF(p1, s1), 0.5)
        @test comp.components[2].cx ≈ 0.5
    end

    @testset "Rigid-body translation with periodic wrap-around" begin
        domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        xs_h, ys_h, zs_h = m3_jittered_points(4, 4, 4, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.25)
        n = length(xs_h)
        u_rigid = (2.7, -1.9, 3.1)
        dt = 0.25

        step = build_moving_voronoi_step(
            to_device(backend, xs_h),
            to_device(backend, ys_h),
            to_device(backend, zs_h),
            to_device(backend, fill(u_rigid[1], n)),
            to_device(backend, fill(u_rigid[2], n)),
            to_device(backend, fill(u_rigid[3], n)),
            dt,
            domain,
        )
        gcl = compute_gcl_residuals(step)
        fs = verify_freestream_preservation(step, 1.25, 1.4, -0.8, 0.6, 2.0)

        @test step.pcg_result.converged
        @test step.pcg_result.initial_residual < 1.0e-13
        @test step.topology_stats.n_flipped_faces == Int32(0)
        @test Float64(maximum(abs.(step.vol_end .- step.vol_start))) < 1.0e-13
        @test gcl.max_rel < 1.0e-13
        @test fs.max_rel_err < 1.0e-13

        wn_h = to_host(step.face_wn)
        nx_h = to_host(step.graph_mid.face_nx)
        ny_h = to_host(step.graph_mid.face_ny)
        nz_h = to_host(step.graph_mid.face_nz)
        max_wn_err = maximum(abs.(wn_h .- (u_rigid[1] .* nx_h .+ u_rigid[2] .* ny_h .+ u_rigid[3] .* nz_h)))
        @test max_wn_err < 1.0e-13
    end

    @testset "Non-uniform dilation in closed box" begin
        domain = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        xs_h, ys_h, zs_h = m3_jittered_points(4, 4, 4, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.2)
        n = length(xs_h)
        vx_h = [0.6 * (x - 0.5) for x in xs_h]
        vy_h = [-0.45 * (y - 0.5) for y in ys_h]
        vz_h = [0.35 * (z - 0.5) for z in zs_h]
        dt = 0.2

        step = build_moving_voronoi_step(
            to_device(backend, xs_h),
            to_device(backend, ys_h),
            to_device(backend, zs_h),
            to_device(backend, vx_h),
            to_device(backend, vy_h),
            to_device(backend, vz_h),
            dt,
            domain,
        )
        gcl = compute_gcl_residuals(step)
        fs = verify_freestream_preservation(step, 1.1, 0.9, -0.4, 0.7, 1.8)

        @test step.pcg_result.converged
        @test Float64(maximum(abs.(step.vol_end .- step.vol_start))) > 1.0e-3
        @test gcl.max_rel < 1.0e-13
        @test fs.max_rel_err < 1.0e-13

        tags_h = to_host(step.graph_mid.face_tag)
        wn_h = to_host(step.face_wn)
        wall_indices = findall(==(FACE_SOLID_WALL), tags_h)
        @test !isempty(wall_indices)
        @test maximum(abs.(wn_h[wall_indices])) < 1.0e-14
    end

    @testset "Intentional 3D topological face flips" begin
        domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        xs_h, ys_h, zs_h = m3_jittered_points(4, 4, 4, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.32)
        n = length(xs_h)
        vx_h, vy_h, vz_h = m3_random_velocities(n, 1.2)
        dt = 0.14

        step = build_moving_voronoi_step(
            to_device(backend, xs_h),
            to_device(backend, ys_h),
            to_device(backend, zs_h),
            to_device(backend, vx_h),
            to_device(backend, vy_h),
            to_device(backend, vz_h),
            dt,
            domain,
        )
        gcl = compute_gcl_residuals(step)
        fs = verify_freestream_preservation(step, 1.3, 2.1, -1.5, 0.9, 2.2)

        @test step.pcg_result.converged
        @test step.topology_stats.n_flipped_faces > Int32(0)
        @test step.topology_stats.n_appeared_faces > Int32(0)
        @test step.topology_stats.n_vanished_faces > Int32(0)
        @test gcl.max_rel < 1.0e-13
        @test fs.max_rel_err < 1.0e-13
    end

    @testset "Moving planar piston wall (PlaneSDF)" begin
        domain = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        x_wall_start = 0.85
        v_wall = -0.5
        dt = 0.1
        x_wall_end = x_wall_start + v_wall * dt

        sdf_start = plane_sdf_from_point_normal(x_wall_start, 0.0, 0.0, 1.0, 0.0, 0.0)
        sdf_end = plane_sdf_from_point_normal(x_wall_end, 0.0, 0.0, 1.0, 0.0, 0.0)

        xs_h, ys_h, zs_h = m3_jittered_points(4, 3, 3, 0.0, x_wall_start, 0.0, 1.0, 0.0, 1.0; jitter = 0.25)
        n = length(xs_h)
        vx_h = [v_wall * (x / x_wall_start) for x in xs_h]
        vy_h = zeros(n)
        vz_h = zeros(n)

        step = build_moving_voronoi_step(
            to_device(backend, xs_h),
            to_device(backend, ys_h),
            to_device(backend, zs_h),
            to_device(backend, vx_h),
            to_device(backend, vy_h),
            to_device(backend, vz_h),
            dt,
            domain;
            sdf_start = sdf_start,
            sdf_end = sdf_end,
        )
        gcl = compute_gcl_residuals(step)
        fs = verify_freestream_preservation(step, 1.2, -0.5, 0.3, -0.2, 1.6)

        exact_dV = (x_wall_end - x_wall_start) * 1.0 * 1.0
        actual_dV = Float64(sum(step.vol_end)) - Float64(sum(step.vol_start))

        @test step.pcg_result.converged
        @test abs(actual_dV - exact_dV) < 1.0e-13
        @test abs(step.boundary_vol_correction) < 1.0e-13
        @test gcl.max_rel < 1.0e-13
        @test fs.max_rel_err < 1.0e-13

        tags_h = to_host(step.graph_mid.face_tag)
        nx_h = to_host(step.graph_mid.face_nx)
        cx_h = to_host(step.graph_mid.face_cx)
        wn_h = to_host(step.face_wn)
        x_wall_mid = 0.5 * (x_wall_start + x_wall_end)

        piston_faces = [f for f in eachindex(tags_h) if tags_h[f] == FACE_SOLID_WALL && nx_h[f] > 0.9 && abs(cx_h[f] - x_wall_mid) < 1.0e-8]
        static_wall_faces = [f for f in eachindex(tags_h) if tags_h[f] == FACE_SOLID_WALL && !(f in piston_faces)]

        @test !isempty(piston_faces)
        @test !isempty(static_wall_faces)
        @test maximum(abs.(wn_h[piston_faces] .- v_wall)) < 1.0e-13
        @test maximum(abs.(wn_h[static_wall_faces])) < 1.0e-14
    end

    @testset "Moving and expanding SphereObstacleSDF" begin
        domain = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        sdf_start = SphereObstacleSDF(0.45, 0.50, 0.50, 0.18)
        sdf_end = SphereObstacleSDF(0.51, 0.52, 0.49, 0.20)
        dt = 0.1

        raw_x, raw_y, raw_z = m3_jittered_points(5, 5, 5, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.22)
        keep = [eval_sdf(sdf_start, raw_x[i], raw_y[i], raw_z[i])[1] > 0.03 for i in eachindex(raw_x)]
        xs_h = raw_x[keep]
        ys_h = raw_y[keep]
        zs_h = raw_z[keep]
        n = length(xs_h)
        vx_h, vy_h, vz_h = m3_random_velocities(n, 0.35; seed = UInt64(0x55aa55aa12345678))

        step = build_moving_voronoi_step(
            to_device(backend, xs_h),
            to_device(backend, ys_h),
            to_device(backend, zs_h),
            to_device(backend, vx_h),
            to_device(backend, vy_h),
            to_device(backend, vz_h),
            dt,
            domain;
            sdf_start = sdf_start,
            sdf_end = sdf_end,
        )
        gcl = compute_gcl_residuals(step)
        fs = verify_freestream_preservation(step, 1.4, 0.6, 0.2, -0.1, 2.5)

        @test step.pcg_result.converged
        @test Float64(minimum(step.vol_start)) > 0.0
        @test Float64(minimum(step.vol_end)) > 0.0
        @test gcl.max_rel < 1.0e-13
        @test fs.max_rel_err < 1.0e-13

        tags_h = to_host(step.graph_mid.face_tag)
        cx_h = to_host(step.graph_mid.face_cx)
        cy_h = to_host(step.graph_mid.face_cy)
        cz_h = to_host(step.graph_mid.face_cz)
        wn_h = to_host(step.face_wn)
        outer_box_faces = [
            f for f in eachindex(tags_h) if tags_h[f] == FACE_SOLID_WALL && (
                cx_h[f] < 1.0e-8 || cx_h[f] > 1.0 - 1.0e-8 ||
                cy_h[f] < 1.0e-8 || cy_h[f] > 1.0 - 1.0e-8 ||
                cz_h[f] < 1.0e-8 || cz_h[f] > 1.0 - 1.0e-8
            )
        ]
        @test !isempty(outer_box_faces)
        @test maximum(abs.(wn_h[outer_box_faces])) < 1.0e-14
    end
end

@testset "M3 moving 3D Voronoi and GCL unit tests" begin
    @testset "CPU backend" begin
        run_m3_unit_suite(CPU())
    end

    if CUDA.functional()
        CUDA.allowscalar(false)
        @testset "CUDA backend" begin
            run_m3_unit_suite(CUDABackend())
        end

        @testset "CPU vs CUDA parity" begin
            domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            xs_h, ys_h, zs_h = m3_jittered_points(4, 4, 4, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.28)
            vx_h, vy_h, vz_h = m3_random_velocities(length(xs_h), 0.9)
            dt = 0.12

            step_cpu = build_moving_voronoi_step(xs_h, ys_h, zs_h, vx_h, vy_h, vz_h, dt, domain)
            step_gpu = build_moving_voronoi_step(
                to_device(CUDABackend(), xs_h),
                to_device(CUDABackend(), ys_h),
                to_device(CUDABackend(), zs_h),
                to_device(CUDABackend(), vx_h),
                to_device(CUDABackend(), vy_h),
                to_device(CUDABackend(), vz_h),
                dt,
                domain,
            )
            synchronize_backend(CUDABackend())

            @test step_cpu.topology_stats == step_gpu.topology_stats
            @test maximum(abs.(step_cpu.vol_end .- to_host(step_gpu.vol_end))) < 1.0e-13
            @test maximum(abs.(step_cpu.face_swept_vol .- to_host(step_gpu.face_swept_vol))) < 1.0e-13
            @test maximum(abs.(step_cpu.face_wn .- to_host(step_gpu.face_wn))) < 1.0e-12
        end
    end
end
