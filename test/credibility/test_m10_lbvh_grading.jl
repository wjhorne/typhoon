using Test
using Random
using CUDA
using Typhoon

function m10_cred_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function build_50_to_1_sphere_active_cloud(
    backend;
    h0::Float64 = 0.008,
    h_max::Float64 = 0.40,
    radius::Float64 = 0.04,
    growth::Float64 = 1.32,
    r_max::Float64 = 4.5,
)
    rng = MersenneTwister(5050)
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

function build_100_to_1_moving_cloud(backend; h0::Float64 = 0.005, h_max::Float64 = 0.50, radius::Float64 = 0.025)
    rng = MersenneTwister(100100)
    xs = Float64[]
    ys = Float64[]
    zs = Float64[]
    hs = Float64[]

    h = h0
    r = radius + 0.5 * h
    r_last = r
    h_last = h
    while r <= 2.5
        n_shell = max(16, round(Int, 4.0 * pi * r * r / (h * h)))
        ga = pi * (3.0 - sqrt(5.0))
        for k in 0:(n_shell - 1)
            z_u = 1.0 - 2.0 * (k + 0.5) / n_shell
            rad_xy = sqrt(max(0.0, 1.0 - z_u * z_u))
            th = ga * k + 0.03 * (rand(rng) - 0.5)
            rj = r + 0.03 * h * (rand(rng) - 0.5)
            push!(xs, rj * rad_xy * cos(th))
            push!(ys, rj * rad_xy * sin(th))
            push!(zs, rj * z_u)
            push!(hs, h)
        end
        r_last = r
        h_last = h
        r += h
        h = min(h * 1.35, h_max)
    end

    amb_x = Float64[]
    amb_y = Float64[]
    amb_z = Float64[]
    r_amb = r_last + 1.2 * h_last
    n_amb = max(32, round(Int, 4.0 * pi * r_amb * r_amb / (h_last * h_last)))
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
        ratio = maximum(hs) / minimum(hs),
    )
end

@testset "M10 GPU Morton LBVH Multi-Scale Credibility & Speedup" begin
    @testset "Gate 1: 50:1 graded 3D sphere active-set parity & GPU speedup" begin
        dom = unbounded_domain()
        sphere = SphereObstacleSDF(0.0, 0.0, 0.0, 0.04)

        if CUDA.functional()
            CUDA.allowscalar(false)
            backend = CUDABackend()
            cloud = build_50_to_1_sphere_active_cloud(
                backend;
                h0 = 0.008, h_max = 0.40, radius = 0.04, growth = 1.32, r_max = 4.5,
            )
            n_cells = length(cloud.gen_x)
            @test cloud.ratio >= 49.0

            mesh_lbvh = build_voronoi_compact(
                backend, cloud.gen_x, cloud.gen_y, cloud.gen_z, dom;
                sdf = sphere, mirror_band = 1.8 * 0.008,
                ambient_x = cloud.amb_x, ambient_y = cloud.amb_y, ambient_z = cloud.amb_z,
                init_radius = 2.0 * cloud.r_amb, chunk_size = 65536, spatial_index = :lbvh,
            )
            mesh_grid = build_voronoi_compact(
                backend, cloud.gen_x, cloud.gen_y, cloud.gen_z, dom;
                sdf = sphere, mirror_band = 1.8 * 0.008,
                ambient_x = cloud.amb_x, ambient_y = cloud.amb_y, ambient_z = cloud.amb_z,
                init_radius = 2.0 * cloud.r_amb, chunk_size = 65536, spatial_index = :grid,
            )
            synchronize_backend(backend)

            vol_l = to_host(mesh_lbvh.volume)
            vol_g = to_host(mesh_grid.volume)
            @test minimum(vol_l) > 0.0
            @test maximum(abs.(vol_l .- vol_g)) / maximum(vol_g) < 1.0e-13
            @test maximum(abs.(to_host(mesh_lbvh.centroid_x) .- to_host(mesh_grid.centroid_x))) < 1.0e-13
            @test maximum(abs.(to_host(mesh_lbvh.centroid_y) .- to_host(mesh_grid.centroid_y))) < 1.0e-13
            @test maximum(abs.(to_host(mesh_lbvh.centroid_z) .- to_host(mesh_grid.centroid_z))) < 1.0e-13
            @test mesh_lbvh.graph.n_faces == mesh_grid.graph.n_faces
            @test mesh_lbvh.graph.n_interior_faces == mesh_grid.graph.n_interior_faces
            @test mesh_lbvh.graph.n_solid_wall_faces == mesh_grid.graph.n_solid_wall_faces
            @test mesh_lbvh.graph.n_open_faces == mesh_grid.graph.n_open_faces

            csr_res = to_host(compute_csr_closure_residuals(mesh_lbvh.graph))
            @test maximum(csr_res) < 1.0e-11

            synchronize_backend(backend)
            t0_l = time()
            mesh_lbvh_bench = build_voronoi_compact(
                backend, cloud.gen_x, cloud.gen_y, cloud.gen_z, dom;
                sdf = sphere, mirror_band = 1.8 * 0.008,
                ambient_x = cloud.amb_x, ambient_y = cloud.amb_y, ambient_z = cloud.amb_z,
                init_radius = 2.0 * cloud.r_amb, chunk_size = 65536, spatial_index = :lbvh,
            )
            synchronize_backend(backend)
            t_lbvh = time() - t0_l

            t0_g = time()
            mesh_grid_bench = build_voronoi_compact(
                backend, cloud.gen_x, cloud.gen_y, cloud.gen_z, dom;
                sdf = sphere, mirror_band = 1.8 * 0.008,
                ambient_x = cloud.amb_x, ambient_y = cloud.amb_y, ambient_z = cloud.amb_z,
                init_radius = 2.0 * cloud.r_amb, chunk_size = 65536, spatial_index = :grid,
            )
            synchronize_backend(backend)
            t_grid = time() - t0_g

            speedup = t_grid / t_lbvh
            @info "M10 50:1 Graded 3D Sphere GPU Gate" n_cells = n_cells grading_ratio = round(cloud.ratio; digits = 1) t_lbvh_ms = round(1000.0 * t_lbvh; digits = 2) t_grid_ms = round(1000.0 * t_grid; digits = 2) speedup = round(speedup; digits = 2) n_faces = Int(mesh_lbvh_bench.graph.n_faces)
            @test mesh_lbvh_bench.graph.n_faces == mesh_grid_bench.graph.n_faces
            @test speedup >= 3.0

            sphere_hi = SphereObstacleSDF(0.0, 0.0, 0.0, 0.5)
            cloud_hi = build_50_to_1_sphere_active_cloud(
                backend;
                h0 = 0.02, h_max = 1.0, radius = 0.5, growth = 1.28, r_max = 9.0,
            )
            mesh_hi = build_voronoi_compact(
                backend, cloud_hi.gen_x, cloud_hi.gen_y, cloud_hi.gen_z, dom;
                sdf = sphere_hi, mirror_band = 1.8 * 0.02,
                ambient_x = cloud_hi.amb_x, ambient_y = cloud_hi.amb_y, ambient_z = cloud_hi.amb_z,
                init_radius = 2.0 * cloud_hi.r_amb, chunk_size = 65536, spatial_index = :lbvh,
            )
            @test minimum(to_host(mesh_hi.volume)) > 0.0
            @test maximum(to_host(compute_csr_closure_residuals(mesh_hi.graph))) < 1.0e-11
        end
    end

    @testset "Gate 2: 100:1 graded 3D moving-Voronoi GCL & free-stream ($(nameof(typeof(backend))))" for backend in m10_cred_backends()
        dom = unbounded_domain()
        sphere_start = SphereObstacleSDF(0.0, 0.0, 0.0, 0.025)
        sphere_end = SphereObstacleSDF(0.001, 0.0, 0.0, 0.025)
        cloud = build_100_to_1_moving_cloud(backend; h0 = 0.005, h_max = 0.50, radius = 0.025)
        @test cloud.ratio >= 95.0

        mesh_l = build_voronoi_compact(
            backend, cloud.gen_x, cloud.gen_y, cloud.gen_z, dom;
            sdf = sphere_start, mirror_band = 0.02,
            ambient_x = cloud.amb_x, ambient_y = cloud.amb_y, ambient_z = cloud.amb_z,
            init_radius = 6.0, chunk_size = 512, spatial_index = :lbvh,
        )
        mesh_g = build_voronoi_compact(
            backend, cloud.gen_x, cloud.gen_y, cloud.gen_z, dom;
            sdf = sphere_start, mirror_band = 0.02,
            ambient_x = cloud.amb_x, ambient_y = cloud.amb_y, ambient_z = cloud.amb_z,
            init_radius = 6.0, chunk_size = 512, spatial_index = :grid,
        )
        vol_l = to_host(mesh_l.volume)
        vol_g = to_host(mesh_g.volume)
        @test minimum(vol_l) > 0.0
        @test maximum(abs.(vol_l .- vol_g)) / maximum(vol_g) < 1.0e-13
        @test mesh_l.graph.n_faces == mesh_g.graph.n_faces

        n = length(cloud.gen_x)
        vx = to_device(backend, fill(0.1, n))
        vy = zeros_device(backend, Float64, n)
        vz = zeros_device(backend, Float64, n)
        dt = 0.01
        step = build_moving_voronoi_step(
            cloud.gen_x, cloud.gen_y, cloud.gen_z,
            vx, vy, vz, dt, dom;
            sdf_start = sphere_start,
            sdf_end = sphere_end,
            mirror_band = 0.02,
            ambient_x = cloud.amb_x,
            ambient_y = cloud.amb_y,
            ambient_z = cloud.amb_z,
            ambient_velocity = (0.1, 0.0, 0.0),
            init_radius = 6.0,
            pcg_rtol = 1.0e-15,
            chunk_size = 512,
            spatial_index = :lbvh,
        )
        @test step.pcg_result.converged
        gcl = compute_gcl_residuals(step)
        @test gcl.max_rel < 1.0e-10
        @test gcl.max_abs / maximum(to_host(step.vol_mid)) < 1.0e-13

        fs = verify_freestream_preservation(step, 1.3, 0.4, -0.1, 0.05, 1.0; gamma = 1.4)
        @test fs.max_rel_err < 1.0e-10
    end

    if CUDA.functional()
        @testset "Gate 3: Uniform 262k-cell tri-periodic GPU throughput check" begin
            CUDA.allowscalar(false)
            backend = CUDABackend()
            nx = 64
            n = nx^3
            dom = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            rng = MersenneTwister(6464)
            h = 1.0 / nx
            xs = Vector{Float64}(undef, n)
            ys = Vector{Float64}(undef, n)
            zs = Vector{Float64}(undef, n)
            idx = 0
            for k in 0:(nx - 1), j in 0:(nx - 1), i in 0:(nx - 1)
                idx += 1
                xs[idx] = mod((i + 0.5 + 0.2 * (rand(rng) - 0.5)) * h, 1.0)
                ys[idx] = mod((j + 0.5 + 0.2 * (rand(rng) - 0.5)) * h, 1.0)
                zs[idx] = mod((k + 0.5 + 0.2 * (rand(rng) - 0.5)) * h, 1.0)
            end
            gx = to_device(backend, xs)
            gy = to_device(backend, ys)
            gz = to_device(backend, zs)

            m_l0 = build_voronoi_compact(backend, gx, gy, gz, dom; chunk_size = 65536, spatial_index = :lbvh)
            m_g0 = build_voronoi_compact(backend, gx, gy, gz, dom; chunk_size = 65536, spatial_index = :grid)
            synchronize_backend(backend)
            @test m_l0.graph.n_faces == m_g0.graph.n_faces
            @test maximum(abs.(to_host(m_l0.volume) .- to_host(m_g0.volume))) / maximum(to_host(m_g0.volume)) < 1.0e-13

            t0_l = time()
            m_l = build_voronoi_compact(backend, gx, gy, gz, dom; chunk_size = 65536, spatial_index = :lbvh)
            synchronize_backend(backend)
            t_l = time() - t0_l

            t0_g = time()
            m_g = build_voronoi_compact(backend, gx, gy, gz, dom; chunk_size = 65536, spatial_index = :grid)
            synchronize_backend(backend)
            t_g = time() - t0_g

            @info "M10 Uniform 262k-Cell GPU Throughput Check" n_cells = n t_lbvh_ms = round(1000.0 * t_l; digits = 2) t_grid_ms = round(1000.0 * t_g; digits = 2) ratio_grid_over_lbvh = round(t_g / t_l; digits = 2)
            @test m_l.graph.n_faces == m_g.graph.n_faces
        end
    end
end
