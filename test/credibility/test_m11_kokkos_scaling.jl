using Test
using Random
using CUDA
using KernelAbstractions
using Printf
using Typhoon

function m11_cred_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function m11_make_periodic_cloud(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.10)
    lx, ly, lz = domain_lengths(domain)
    dx, dy, dz = lx / nx, ly / ny, lz / nz
    n = nx * ny * nz
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    idx = 0
    @inbounds for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
        idx += 1
        gx[idx] = domain.xmin + (i + 0.5) * dx + jitter * dx * sin(1.3 * i + 2.1 * j + 0.7 * k)
        gy[idx] = domain.ymin + (j + 0.5) * dy + jitter * dy * cos(1.7 * i - 1.1 * j + 1.9 * k)
        gz[idx] = domain.zmin + (k + 0.5) * dz + jitter * dz * sin(0.9 * i + 2.3 * j - 1.5 * k)
    end
    return gx, gy, gz
end

function m11_build_50_to_1_sphere_cloud(
    backend;
    h0::Float64 = 0.008,
    h_max::Float64 = 0.40,
    radius::Float64 = 0.04,
    growth::Float64 = 1.32,
    r_max::Float64 = 4.5,
)
    rng = MersenneTwister(115050)
    xs = Float64[]
    ys = Float64[]
    zs = Float64[]
    hs = Float64[]

    h = h0
    r = radius + 0.5 * h
    r_last = r
    h_last = h
    while r <= r_max
        n_shell = max(24, round(Int, 4.0 * pi * r * r / (h * h)))
        ga = pi * (3.0 - sqrt(5.0))
        for k in 0:(n_shell - 1)
            z_u = 1.0 - 2.0 * (k + 0.5) / n_shell
            rad_xy = sqrt(max(0.0, 1.0 - z_u * z_u))
            th = ga * k + 0.04 * (rand(rng) - 0.5)
            rj = r + 0.04 * h * (rand(rng) - 0.5)
            push!(xs, rj * rad_xy * cos(th))
            push!(ys, rj * rad_xy * sin(th))
            push!(zs, rj * z_u)
            push!(hs, h)
        end
        r_last = r
        h_last = h
        r += h
        h = min(h * growth, h_max)
    end

    amb_x = Float64[]
    amb_y = Float64[]
    amb_z = Float64[]
    r_amb = r_last + 1.2 * h_last
    n_amb = max(48, round(Int, 4.0 * pi * r_amb * r_amb / (h_last * h_last)))
    ga = pi * (3.0 - sqrt(5.0))
    for k in 0:(n_amb - 1)
        z_u = 1.0 - 2.0 * (k + 0.5) / n_amb
        rad_xy = sqrt(max(0.0, 1.0 - z_u * z_u))
        th = ga * k
        push!(amb_x, r_amb * rad_xy * cos(th))
        push!(amb_y, r_amb * rad_xy * sin(th))
        push!(amb_z, r_amb * z_u)
    end

    return (
        gen_x = to_device(backend, xs),
        gen_y = to_device(backend, ys),
        gen_z = to_device(backend, zs),
        amb_x = to_device(backend, amb_x),
        amb_y = to_device(backend, amb_y),
        amb_z = to_device(backend, amb_z),
        r_amb = r_amb,
        ratio = maximum(hs) / minimum(hs),
    )
end

@testset "M11 C++/Kokkos 3D Clipper Credibility & Throughput Gates" begin
    if CUDA.functional()
        CUDA.allowscalar(false)
        backend = CUDABackend()

        @testset "Gate 1: 1,000,000-cell GPU throughput, closure & moving-Voronoi GCL" begin
            dom = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            nx = 100
            n_cells = nx^3
            gx_h, gy_h, gz_h = m11_make_periodic_cloud(nx, nx, nx, dom; jitter = 0.10)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)

            mesh_warm = build_voronoi_compact(backend, gx, gy, gz, dom; clipper_backend = :kokkos)
            synchronize_backend(backend)
            mesh_warm = nothing
            CUDA.reclaim()

            best_compact = Inf
            mesh_final = nothing
            for _ in 1:3
                t_c = CUDA.@elapsed begin
                    mesh_final = build_voronoi_compact(backend, gx, gy, gz, dom; clipper_backend = :kokkos)
                end
                best_compact = min(best_compact, t_c)
            end

            mcells_per_sec = (n_cells / 1.0e6) / best_compact
            vol_h = to_host(mesh_final.volume)
            csr_res = to_host(compute_csr_closure_residuals(mesh_final.graph))
            @info "M11 Gate 1 (1M-cell GPU compact Voronoi)" n_cells = n_cells t_ms = round(1000.0 * best_compact; digits = 1) mcells_per_sec = round(mcells_per_sec; digits = 2) n_faces = Int(mesh_final.graph.n_faces) vol_err = abs(sum(vol_h) - 1.0) max_csr_res = maximum(csr_res)

            @test minimum(vol_h) > 0.0
            @test abs(sum(vol_h) - 1.0) < 1.0e-11
            @test maximum(csr_res) < 1.0e-11
            @test mcells_per_sec >= 2.2

            mesh_final = nothing
            CUDA.reclaim()

            wx_h, wy_h, wz_h = m11_make_periodic_cloud(8, 8, 8, dom; jitter = 0.10)
            wx = to_device(backend, wx_h); wy = to_device(backend, wy_h); wz = to_device(backend, wz_h)
            wvx = zeros_device(backend, Float64, length(wx_h))
            build_moving_voronoi_step(wx, wy, wz, wvx, wvx, wvx, 0.002, dom; pcg_rtol = 1.0e-14, clipper_backend = :kokkos)
            synchronize_backend(backend)

            vx = to_device(backend, [0.25 * sin(2π * gy_h[i]) for i in 1:n_cells])
            vy = to_device(backend, [-0.25 * sin(2π * gx_h[i]) for i in 1:n_cells])
            vz = to_device(backend, [0.15 * cos(2π * gz_h[i]) for i in 1:n_cells])

            local step
            t_mov = CUDA.@elapsed begin
                step = build_moving_voronoi_step(
                    gx, gy, gz, vx, vy, vz, 0.002, dom;
                    pcg_rtol = 1.0e-14,
                    clipper_backend = :kokkos,
                )
            end
            gcl = compute_gcl_residuals(step)
            fs = verify_freestream_preservation(step, 1.4, 0.35, -0.2, 0.1, 1.0; gamma = 1.4)
            @test step.pcg_result.converged
            @test gcl.max_rel < 1.0e-12
            @test fs.max_rel_err < 1.0e-11
            @info "M11 Gate 1 (1M-cell GPU moving-Voronoi step)" t_moving_step_s = round(t_mov; digits = 3) pcg_iters = step.pcg_result.iterations gcl_rel = gcl.max_rel fs_err = fs.max_rel_err
            @test t_mov < 2.8
        end

        @testset "Gate 2: 50:1 graded 3D sphere active-set parity & speedup vs pure-Julia LBVH" begin
            dom = unbounded_domain()
            sphere = SphereObstacleSDF(0.0, 0.0, 0.0, 0.04)
            cloud = m11_build_50_to_1_sphere_cloud(
                backend;
                h0 = 0.008, h_max = 0.40, radius = 0.04, growth = 1.32, r_max = 4.5,
            )
            n_cells = length(cloud.gen_x)
            @test cloud.ratio >= 49.0

            m_k0 = build_voronoi_compact(
                backend, cloud.gen_x, cloud.gen_y, cloud.gen_z, dom;
                sdf = sphere, mirror_band = 1.8 * 0.008,
                ambient_x = cloud.amb_x, ambient_y = cloud.amb_y, ambient_z = cloud.amb_z,
                init_radius = 2.0 * cloud.r_amb, spatial_index = :lbvh, clipper_backend = :kokkos,
            )
            m_j0 = build_voronoi_compact(
                backend, cloud.gen_x, cloud.gen_y, cloud.gen_z, dom;
                sdf = sphere, mirror_band = 1.8 * 0.008,
                ambient_x = cloud.amb_x, ambient_y = cloud.amb_y, ambient_z = cloud.amb_z,
                init_radius = 2.0 * cloud.r_amb, spatial_index = :lbvh, clipper_backend = :julia,
            )
            synchronize_backend(backend)

            vol_k = to_host(m_k0.volume)
            vol_j = to_host(m_j0.volume)
            @test minimum(vol_k) > 0.0
            @test maximum(abs.(vol_k .- vol_j)) / maximum(vol_j) < 1.0e-13
            @test maximum(abs.(to_host(m_k0.centroid_x) .- to_host(m_j0.centroid_x))) < 1.0e-13
            @test maximum(abs.(to_host(m_k0.centroid_y) .- to_host(m_j0.centroid_y))) < 1.0e-13
            @test maximum(abs.(to_host(m_k0.centroid_z) .- to_host(m_j0.centroid_z))) < 1.0e-13
            @test m_k0.graph.n_faces == m_j0.graph.n_faces
            @test m_k0.graph.n_interior_faces == m_j0.graph.n_interior_faces
            @test m_k0.graph.n_solid_wall_faces == m_j0.graph.n_solid_wall_faces
            @test m_k0.graph.n_open_faces == m_j0.graph.n_open_faces
            @test maximum(to_host(compute_csr_closure_residuals(m_k0.graph))) < 1.0e-11

            best_k = Inf
            best_j = Inf
            for _ in 1:3
                tk = CUDA.@elapsed begin
                    build_voronoi_compact(
                        backend, cloud.gen_x, cloud.gen_y, cloud.gen_z, dom;
                        sdf = sphere, mirror_band = 1.8 * 0.008,
                        ambient_x = cloud.amb_x, ambient_y = cloud.amb_y, ambient_z = cloud.amb_z,
                        init_radius = 2.0 * cloud.r_amb, spatial_index = :lbvh, clipper_backend = :kokkos,
                    )
                end
                best_k = min(best_k, tk)
                tj = CUDA.@elapsed begin
                    build_voronoi_compact(
                        backend, cloud.gen_x, cloud.gen_y, cloud.gen_z, dom;
                        sdf = sphere, mirror_band = 1.8 * 0.008,
                        ambient_x = cloud.amb_x, ambient_y = cloud.amb_y, ambient_z = cloud.amb_z,
                        init_radius = 2.0 * cloud.r_amb, spatial_index = :lbvh, clipper_backend = :julia,
                    )
                end
                best_j = min(best_j, tj)
            end
            speedup = best_j / best_k
            @info "M11 Gate 2 (50:1 Graded 3D Sphere Kokkos vs Julia LBVH)" n_cells = n_cells t_kokkos_ms = round(1000.0 * best_k; digits = 2) t_julia_ms = round(1000.0 * best_j; digits = 2) speedup = round(speedup; digits = 2)
            @test speedup >= 1.5
        end
    end

    @testset "Gate 3: Curved moving 6-DOF RigidBody capsule GCL & parity ($(nameof(typeof(backend))))" for backend in m11_cred_backends()
        dom = closed_box_domain(-1.2, 1.2, -1.2, 1.2, -1.2, 1.2)
        cap_inner = CapsuleObstacleSDF(0.18, 0.14)
        q0 = quat_normalize(Quaternion64(0.95, 0.15, -0.20, 0.18))
        dt = 0.005
        q1 = quat_exp_step(q0, 1.2, -0.8, 0.6, dt)
        sdf_start = RigidBodySDF(cap_inner, 0.0, 0.0, 0.0, q0)
        sdf_end = RigidBodySDF(cap_inner, 0.002, -0.001, 0.0005, q1)

        rng = MersenneTwister(11606)
        xs = Float64[]; ys = Float64[]; zs = Float64[]
        n_side = 8
        h = 2.4 / n_side
        for k in 0:(n_side - 1), j in 0:(n_side - 1), i in 0:(n_side - 1)
            x = -1.2 + (i + 0.5 + 0.12 * (rand(rng) - 0.5)) * h
            y = -1.2 + (j + 0.5 + 0.12 * (rand(rng) - 0.5)) * h
            z = -1.2 + (k + 0.5 + 0.12 * (rand(rng) - 0.5)) * h
            if eval_sdf(sdf_start, x, y, z)[1] > 0.08 && eval_sdf(sdf_end, x, y, z)[1] > 0.08
                push!(xs, x); push!(ys, y); push!(zs, z)
            end
        end
        n = length(xs)
        gx = to_device(backend, xs)
        gy = to_device(backend, ys)
        gz = to_device(backend, zs)
        vx = to_device(backend, [0.05 * (1.2 - abs(xs[i])) for i in 1:n])
        vy = to_device(backend, [-0.04 * (1.2 - abs(ys[i])) for i in 1:n])
        vz = to_device(backend, [0.03 * (1.2 - abs(zs[i])) for i in 1:n])

        step_k = build_moving_voronoi_step(
            gx, gy, gz, vx, vy, vz, dt, dom;
            sdf_start = sdf_start,
            sdf_end = sdf_end,
            mirror_band = 0.45,
            pcg_rtol = 1.0e-14,
            spatial_index = :lbvh,
            clipper_backend = :kokkos,
        )
        step_j = build_moving_voronoi_step(
            gx, gy, gz, vx, vy, vz, dt, dom;
            sdf_start = sdf_start,
            sdf_end = sdf_end,
            mirror_band = 0.45,
            pcg_rtol = 1.0e-14,
            spatial_index = :lbvh,
            clipper_backend = :julia,
        )

        @test step_k.pcg_result.converged
        vref = maximum(to_host(step_j.vol_mid))
        @test maximum(abs.(to_host(step_k.vol_start) .- to_host(step_j.vol_start))) / vref < 1.0e-12
        @test maximum(abs.(to_host(step_k.vol_mid) .- to_host(step_j.vol_mid))) / vref < 1.0e-12
        @test maximum(abs.(to_host(step_k.vol_end) .- to_host(step_j.vol_end))) / vref < 1.0e-12
        @test step_k.graph_mid.n_faces == step_j.graph_mid.n_faces
        @test abs(step_k.boundary_vol_correction - step_j.boundary_vol_correction) < 1.0e-13

        gcl = compute_gcl_residuals(step_k)
        @test gcl.max_rel < 1.0e-12

        fs = verify_freestream_preservation(step_k, 1.25, 0.3, -0.15, 0.08, 1.0; gamma = 1.4)
        @test fs.max_rel_err < 1.0e-11
    end
end
