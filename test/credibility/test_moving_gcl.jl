using CUDA
using KernelAbstractions
using LinearAlgebra
using Test
using Typhoon

function cred_m3_points(
    nx::Int,
    ny::Int,
    nz::Int,
    xmin::Float64,
    xmax::Float64,
    ymin::Float64,
    ymax::Float64,
    zmin::Float64,
    zmax::Float64;
    jitter::Float64 = 0.28,
    jitter_z::Float64 = jitter,
    seed::UInt64 = UInt64(0xfeedfacecafebeef),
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

function cred_m3_vortex_shear_velocities(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    step_idx::Int;
    amp_vortex::Float64 = 0.85,
    amp_noise::Float64 = 0.55,
    include_z::Bool = true,
)
    n = length(xs)
    vx = Vector{Float64}(undef, n)
    vy = Vector{Float64}(undef, n)
    vz = Vector{Float64}(undef, n)
    state = UInt64(0x13579bdf2468ace0) + UInt64(step_idx) * UInt64(0x9e3779b97f4a7c15)
    phase = 0.7 * Float64(step_idx)
    for i in 1:n
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        rx = 2.0 * Float64((state >> 11) & UInt64(0x1fffffffffffff)) / Float64(UInt64(1) << 53) - 1.0
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        ry = 2.0 * Float64((state >> 11) & UInt64(0x1fffffffffffff)) / Float64(UInt64(1) << 53) - 1.0
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        rz = 2.0 * Float64((state >> 11) & UInt64(0x1fffffffffffff)) / Float64(UInt64(1) << 53) - 1.0

        x = xs[i]
        y = ys[i]
        z = zs[i]
        vx[i] = amp_vortex * sin(2.0 * pi * y + phase) * cos(2.0 * pi * x) + amp_noise * rx
        vy[i] = -amp_vortex * cos(2.0 * pi * x + phase) * sin(2.0 * pi * y) + amp_noise * ry
        vz[i] = include_z ? (amp_vortex * sin(2.0 * pi * (x - y) + phase) * cos(2.0 * pi * z) + amp_noise * rz) : (0.15 * amp_noise * rz)
    end
    return vx, vy, vz
end

function run_chained_freestream_check!(
    rho,
    rhou,
    rhov,
    rhow,
    rhoE,
    step::MovingVoronoiStep,
    rho0::Float64,
    u0::Float64,
    v0::Float64,
    w0::Float64,
    p0::Float64;
    gamma::Float64 = 1.4,
)
    backend = KernelAbstractions.get_backend(rho)
    n = length(rho)
    rho_n = allocate_device(backend, Float64, n)
    rhou_n = allocate_device(backend, Float64, n)
    rhov_n = allocate_device(backend, Float64, n)
    rhow_n = allocate_device(backend, Float64, n)
    rhoE_n = allocate_device(backend, Float64, n)

    advance_freestream_euler_step!(
        rho_n, rhou_n, rhov_n, rhow_n, rhoE_n,
        rho, rhou, rhov, rhow, rhoE,
        step, rho0, u0, v0, w0, p0;
        gamma = gamma,
    )
    synchronize_backend(backend)

    copyto!(rho, rho_n)
    copyto!(rhou, rhou_n)
    copyto!(rhov, rhov_n)
    copyto!(rhow, rhow_n)
    copyto!(rhoE, rhoE_n)

    rhou0 = rho0 * u0
    rhov0 = rho0 * v0
    rhow0 = rho0 * w0
    rhoE0 = p0 / (gamma - 1.0) + 0.5 * rho0 * (u0 * u0 + v0 * v0 + w0 * w0)
    mom_scale = max(sqrt(rhou0 * rhou0 + rhov0 * rhov0 + rhow0 * rhow0), rho0 * sqrt(gamma * p0 / rho0))

    err_rho = Float64(maximum(abs.(rho .- rho0))) / rho0
    err_rhou = Float64(maximum(abs.(rhou .- rhou0))) / mom_scale
    err_rhov = Float64(maximum(abs.(rhov .- rhov0))) / mom_scale
    err_rhow = Float64(maximum(abs.(rhow .- rhow0))) / mom_scale
    err_rhoE = Float64(maximum(abs.(rhoE .- rhoE0))) / rhoE0
    return max(err_rho, max(err_rhou, max(err_rhov, max(err_rhow, err_rhoE))))
end

function run_m3_credibility_suite(backend)
    rho0 = 1.225
    u0 = 1.6
    v0 = -0.95
    w0 = 0.55
    p0 = 2.0
    gamma = 1.4
    rhou0 = rho0 * u0
    rhov0 = rho0 * v0
    rhow0 = rho0 * w0
    rhoE0 = p0 / (gamma - 1.0) + 0.5 * rho0 * (u0 * u0 + v0 * v0 + w0 * w0)

    @testset "Gate 1: Multi-step arbitrary 3D chaotic motion in tri-periodic box" begin
        domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        xs_h, ys_h, zs_h = cred_m3_points(6, 6, 6, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.28)
        n = length(xs_h)
        gx = to_device(backend, xs_h)
        gy = to_device(backend, ys_h)
        gz = to_device(backend, zs_h)

        rho = allocate_device(backend, Float64, n); fill!(rho, rho0)
        rhou = allocate_device(backend, Float64, n); fill!(rhou, rhou0)
        rhov = allocate_device(backend, Float64, n); fill!(rhov, rhov0)
        rhow = allocate_device(backend, Float64, n); fill!(rhow, rhow0)
        rhoE = allocate_device(backend, Float64, n); fill!(rhoE, rhoE0)

        dt = 0.08
        total_flips = 0
        max_gcl_rel = 0.0
        max_fs_err = 0.0
        max_closure = 0.0

        for s in 1:5
            vx_h, vy_h, vz_h = cred_m3_vortex_shear_velocities(to_host(gx), to_host(gy), to_host(gz), s)
            step = build_moving_voronoi_step(
                gx, gy, gz,
                to_device(backend, vx_h),
                to_device(backend, vy_h),
                to_device(backend, vz_h),
                dt,
                domain,
            )
            gcl = compute_gcl_residuals(step)
            closure = compute_csr_closure_residuals(step.graph_mid)
            fs_err = run_chained_freestream_check!(rho, rhou, rhov, rhow, rhoE, step, rho0, u0, v0, w0, p0; gamma = gamma)

            @test step.pcg_result.converged
            @test abs(Float64(sum(step.vol_end)) - 1.0) < 1.0e-13
            total_flips += Int(step.topology_stats.n_flipped_faces)
            max_gcl_rel = max(max_gcl_rel, gcl.max_rel)
            max_fs_err = max(max_fs_err, fs_err)
            max_closure = max(max_closure, Float64(maximum(closure)))

            gx = step.gen_x_end
            gy = step.gen_y_end
            gz = step.gen_z_end
        end

        @test total_flips > 20
        @test max_closure < 1.0e-13
        @test max_gcl_rel < 1.0e-13
        @test max_fs_err < 1.0e-13
    end

    @testset "Gate 2: Multi-step thin extruded 3D periodic slab" begin
        lz = 0.02
        domain = extruded_slab_domain(0.0, 1.0, 0.0, 0.6, 0.0, lz; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC, z_tag = FACE_PERIODIC)
        xs_h, ys_h, zs_h = cred_m3_points(10, 6, 1, 0.0, 1.0, 0.0, 0.6, 0.0, lz; jitter = 0.28, jitter_z = 0.0)
        n = length(xs_h)
        gx = to_device(backend, xs_h)
        gy = to_device(backend, ys_h)
        gz = to_device(backend, zs_h)

        rho = allocate_device(backend, Float64, n); fill!(rho, rho0)
        rhou = allocate_device(backend, Float64, n); fill!(rhou, rhou0)
        rhov = allocate_device(backend, Float64, n); fill!(rhov, rhov0)
        rhow = allocate_device(backend, Float64, n); fill!(rhow, rhow0)
        rhoE = allocate_device(backend, Float64, n); fill!(rhoE, rhoE0)

        dt = 0.07
        total_flips = 0
        max_gcl_rel = 0.0
        max_fs_err = 0.0

        for s in 1:4
            vx_h, vy_h, vz_h = cred_m3_vortex_shear_velocities(
                to_host(gx), to_host(gy), to_host(gz), s;
                amp_vortex = 0.6, amp_noise = 0.4, include_z = false,
            )
            step = build_moving_voronoi_step(
                gx, gy, gz,
                to_device(backend, vx_h),
                to_device(backend, vy_h),
                to_device(backend, vz_h),
                dt,
                domain,
            )
            gcl = compute_gcl_residuals(step)
            fs_err = run_chained_freestream_check!(rho, rhou, rhov, rhow, rhoE, step, rho0, u0, v0, w0, p0; gamma = gamma)

            @test step.pcg_result.converged
            @test abs(Float64(sum(step.vol_end)) - domain_volume(domain)) / domain_volume(domain) < 1.0e-13
            total_flips += Int(step.topology_stats.n_flipped_faces)
            max_gcl_rel = max(max_gcl_rel, gcl.max_rel)
            max_fs_err = max(max_fs_err, fs_err)

            gx = step.gen_x_end
            gy = step.gen_y_end
            gz = step.gen_z_end
        end

        @test total_flips > 0
        @test max_gcl_rel < 1.0e-13
        @test max_fs_err < 1.0e-13
    end

    @testset "Gate 3: Multi-step moving and deforming 3D SphereObstacleSDF" begin
        domain = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        sphere_at(t) = SphereObstacleSDF(0.36 + 0.55 * t, 0.48 + 0.12 * t, 0.50 - 0.08 * t, 0.17 + 0.04 * sin(3.0 * t))

        sdf0 = sphere_at(0.0)
        raw_x, raw_y, raw_z = cred_m3_points(6, 6, 6, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.22)
        keep = [eval_sdf(sdf0, raw_x[i], raw_y[i], raw_z[i])[1] > 0.025 for i in eachindex(raw_x)]
        xs_h = raw_x[keep]
        ys_h = raw_y[keep]
        zs_h = raw_z[keep]
        n = length(xs_h)

        gx = to_device(backend, xs_h)
        gy = to_device(backend, ys_h)
        gz = to_device(backend, zs_h)

        rho = allocate_device(backend, Float64, n); fill!(rho, rho0)
        rhou = allocate_device(backend, Float64, n); fill!(rhou, rhou0)
        rhov = allocate_device(backend, Float64, n); fill!(rhov, rhov0)
        rhow = allocate_device(backend, Float64, n); fill!(rhow, rhow0)
        rhoE = allocate_device(backend, Float64, n); fill!(rhoE, rhoE0)

        dt = 0.08
        total_flips = 0
        max_gcl_rel = 0.0
        max_fs_err = 0.0
        max_closure = 0.0
        max_outer_wall_wn = 0.0

        for s in 1:5
            t0 = Float64(s - 1) * dt
            tm = (Float64(s) - 0.5) * dt
            t1 = Float64(s) * dt
            sdf_s = sphere_at(t0)
            sdf_m = sphere_at(tm)
            sdf_e = sphere_at(t1)

            vx_h, vy_h, vz_h = cred_m3_vortex_shear_velocities(
                to_host(gx), to_host(gy), to_host(gz), s;
                amp_vortex = 0.35, amp_noise = 0.25, include_z = true,
            )
            step = build_moving_voronoi_step(
                gx, gy, gz,
                to_device(backend, vx_h),
                to_device(backend, vy_h),
                to_device(backend, vz_h),
                dt,
                domain;
                sdf_start = sdf_s,
                sdf_mid = sdf_m,
                sdf_end = sdf_e,
                wall_margin = 0.015,
            )
            gcl = compute_gcl_residuals(step)
            closure = compute_csr_closure_residuals(step.graph_mid)
            fs_err = run_chained_freestream_check!(rho, rhou, rhov, rhow, rhoE, step, rho0, u0, v0, w0, p0; gamma = gamma)

            @test step.pcg_result.converged
            @test Float64(minimum(step.vol_start)) > 0.0
            @test Float64(minimum(step.vol_end)) > 0.0
            total_flips += Int(step.topology_stats.n_flipped_faces)
            max_gcl_rel = max(max_gcl_rel, gcl.max_rel)
            max_fs_err = max(max_fs_err, fs_err)
            max_closure = max(max_closure, Float64(maximum(closure)))

            tags_h = to_host(step.graph_mid.face_tag)
            cx_h = to_host(step.graph_mid.face_cx)
            cy_h = to_host(step.graph_mid.face_cy)
            cz_h = to_host(step.graph_mid.face_cz)
            wn_h = to_host(step.face_wn)
            outer_faces = [
                f for f in eachindex(tags_h) if tags_h[f] == FACE_SOLID_WALL && (
                    cx_h[f] < 1.0e-8 || cx_h[f] > 1.0 - 1.0e-8 ||
                    cy_h[f] < 1.0e-8 || cy_h[f] > 1.0 - 1.0e-8 ||
                    cz_h[f] < 1.0e-8 || cz_h[f] > 1.0 - 1.0e-8
                )
            ]
            if !isempty(outer_faces)
                max_outer_wall_wn = max(max_outer_wall_wn, maximum(abs.(wn_h[outer_faces])))
            end

            gx = step.gen_x_end
            gy = step.gen_y_end
            gz = step.gen_z_end
        end

        @test total_flips > 10
        @test max_closure < 1.0e-13
        @test max_gcl_rel < 1.0e-13
        @test max_fs_err < 1.0e-13
        @test max_outer_wall_wn < 1.0e-14
    end
end

@testset "M3 moving 3D Voronoi GCL credibility gates" begin
    @testset "CPU backend" begin
        run_m3_credibility_suite(CPU())
    end

    if CUDA.functional()
        CUDA.allowscalar(false)
        @testset "CUDA backend" begin
            run_m3_credibility_suite(CUDABackend())
        end

        @testset "Gate 4: CPU vs CUDA exact parity on moving sphere" begin
            domain = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            sdf_s = SphereObstacleSDF(0.44, 0.50, 0.50, 0.18)
            sdf_e = SphereObstacleSDF(0.52, 0.52, 0.48, 0.19)
            raw_x, raw_y, raw_z = cred_m3_points(5, 5, 5, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.24)
            keep = [eval_sdf(sdf_s, raw_x[i], raw_y[i], raw_z[i])[1] > 0.03 for i in eachindex(raw_x)]
            xs_h = raw_x[keep]
            ys_h = raw_y[keep]
            zs_h = raw_z[keep]
            vx_h, vy_h, vz_h = cred_m3_vortex_shear_velocities(xs_h, ys_h, zs_h, 1; amp_vortex = 0.4, amp_noise = 0.25)
            dt = 0.09

            step_cpu = build_moving_voronoi_step(
                xs_h, ys_h, zs_h, vx_h, vy_h, vz_h, dt, domain;
                sdf_start = sdf_s, sdf_end = sdf_e, wall_margin = 0.015,
            )
            step_gpu = build_moving_voronoi_step(
                to_device(CUDABackend(), xs_h),
                to_device(CUDABackend(), ys_h),
                to_device(CUDABackend(), zs_h),
                to_device(CUDABackend(), vx_h),
                to_device(CUDABackend(), vy_h),
                to_device(CUDABackend(), vz_h),
                dt,
                domain;
                sdf_start = sdf_s, sdf_end = sdf_e, wall_margin = 0.015,
            )
            synchronize_backend(CUDABackend())

            @test step_cpu.topology_stats == step_gpu.topology_stats
            @test maximum(abs.(step_cpu.vol_end .- to_host(step_gpu.vol_end))) < 1.0e-13
            @test maximum(abs.(step_cpu.face_swept_vol .- to_host(step_gpu.face_swept_vol))) < 1.0e-13
            @test maximum(abs.(step_cpu.face_wn .- to_host(step_gpu.face_wn))) < 1.0e-12
        end
    end
end
