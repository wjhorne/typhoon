using CUDA
using KernelAbstractions
using LinearAlgebra
using Test
using Typhoon

function deterministic_jittered_grid(
    nx::Int,
    ny::Int,
    nz::Int,
    xmin::Float64,
    xmax::Float64,
    ymin::Float64,
    ymax::Float64,
    zmin::Float64,
    zmax::Float64;
    jitter::Float64 = 0.35,
    jitter_z::Float64 = jitter,
    seed::UInt64 = UInt64(0x9e3779b97f4a7c15),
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

function filter_points_inside(xs, ys, zs, domain::DomainBounds, sdf::AbstractFluidSDF; margin::Float64 = 0.0)
    out_x = Float64[]
    out_y = Float64[]
    out_z = Float64[]
    for i in eachindex(xs)
        if point_inside_domain_and_sdf(domain, sdf, xs[i], ys[i], zs[i])
            phi, _, _, _ = eval_sdf(sdf, xs[i], ys[i], zs[i])
            if phi > margin
                push!(out_x, xs[i])
                push!(out_y, ys[i])
                push!(out_z, zs[i])
            end
        end
    end
    return out_x, out_y, out_z
end

function boundary_divergence_volume(graph::FaceGraph)
    tags = to_host(graph.face_tag)
    area = to_host(graph.face_area)
    nx = to_host(graph.face_nx)
    ny = to_host(graph.face_ny)
    nz = to_host(graph.face_nz)
    cx = to_host(graph.face_cx)
    cy = to_host(graph.face_cy)
    cz = to_host(graph.face_cz)
    vol = 0.0
    for f in eachindex(tags)
        if tags[f] == FACE_SOLID_WALL || tags[f] == FACE_OPEN
            vol += (cx[f] * nx[f] + cy[f] * ny[f] + cz[f] * nz[f]) * area[f]
        end
    end
    return vol / 3.0
end

function max_polyhedron_closure(metrics::PolyhedronMetrics)
    ex = to_host(metrics.closure_err_x)
    ey = to_host(metrics.closure_err_y)
    ez = to_host(metrics.closure_err_z)
    return maximum(sqrt.(ex.^2 .+ ey.^2 .+ ez.^2))
end

function run_m2_credibility_suite(backend)
    results = Dict{String, Any}()

    @testset "Gate 1: Tri-periodic 3D jittered box + Lloyd relaxation" begin
        dom = periodic_box_domain(0.0, 2.0, 0.0, 2.0, 0.0, 2.0)
        xs_h, ys_h, zs_h = deterministic_jittered_grid(8, 8, 8, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0; jitter = 0.4)
        n = length(xs_h)
        gx = to_device(backend, xs_h)
        gy = to_device(backend, ys_h)
        gz = to_device(backend, zs_h)
        ws = PolyhedronWorkspace(backend, n)
        metrics = PolyhedronMetrics(backend, n)
        status = zeros_device(backend, Int32, n)

        build_voronoi_cells!(ws, metrics, status, gx, gy, gz, dom)
        graph = extract_face_graph(ws, metrics)
        rec = check_face_reciprocity(ws, metrics)
        csr_cerr = compute_csr_closure_residuals(graph)
        synchronize_backend(backend)

        vols = to_host(metrics.volume)
        @test all(==(Int32(0)), to_host(status))
        @test all(>(0.0), vols)
        @test abs(sum(vols) - 8.0) / 8.0 < 1e-13
        @test max_polyhedron_closure(metrics) < 1e-13
        @test maximum(to_host(csr_cerr)) < 1e-13
        @test rec.unmatched == 0
        @test rec.max_rel_area_err < 1e-13
        @test rec.max_normal_err < 1e-13
        @test rec.max_centroid_err < 1e-13
        @test graph.n_solid_wall_faces == Int32(0)
        @test graph.n_open_faces == Int32(0)

        results["periodic_vols"] = copy(vols)
        results["periodic_faces"] = graph.n_faces

        for _ in 1:4
            lloyd_relax_step!(gx, gy, gz, metrics, dom; beta = 0.7)
            build_voronoi_cells!(ws, metrics, status, gx, gy, gz, dom)
        end
        graph_relaxed = extract_face_graph(ws, metrics)
        csr_cerr_relaxed = compute_csr_closure_residuals(graph_relaxed)
        synchronize_backend(backend)
        @test abs(sum(to_host(metrics.volume)) - 8.0) / 8.0 < 1e-13
        @test maximum(to_host(csr_cerr_relaxed)) < 1e-13
    end

    @testset "Gate 2: Thin extruded 3D periodic slab" begin
        dom = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.02)
        xs_h, ys_h, zs_h = deterministic_jittered_grid(12, 12, 1, 0.0, 1.0, 0.0, 1.0, 0.0, 0.02; jitter = 0.4, jitter_z = 0.0)
        n = length(xs_h)
        ws = PolyhedronWorkspace(backend, n)
        metrics = PolyhedronMetrics(backend, n)
        status = zeros_device(backend, Int32, n)

        build_voronoi_cells!(ws, metrics, status, to_device(backend, xs_h), to_device(backend, ys_h), to_device(backend, zs_h), dom)
        graph = extract_face_graph(ws, metrics)
        rec = check_face_reciprocity(ws, metrics)
        csr_cerr = compute_csr_closure_residuals(graph)
        synchronize_backend(backend)

        vols = to_host(metrics.volume)
        @test all(==(Int32(0)), to_host(status))
        @test abs(sum(vols) - 0.02) / 0.02 < 1e-13
        @test max_polyhedron_closure(metrics) < 1e-13
        @test maximum(to_host(csr_cerr)) < 1e-13
        @test rec.unmatched == 0
        @test rec.max_rel_area_err < 1e-13
        @test rec.max_normal_err < 1e-13
    end

    @testset "Gate 3: Rectangular duct with open portals + oblique planar wall SDF" begin
        dom = duct_domain(0.0, 3.0, 0.0, 1.0, 0.0, 1.0; flow_axis = :x, inlet_tag = FACE_OPEN, outlet_tag = FACE_OPEN, wall_tag = FACE_SOLID_WALL)
        ramp = plane_sdf_from_point_normal(2.0, 0.0, 0.0, 1.0, -1.0, 0.0)
        xs_raw, ys_raw, zs_raw = deterministic_jittered_grid(12, 5, 5, 0.0, 3.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.3)
        xs_h, ys_h, zs_h = filter_points_inside(xs_raw, ys_raw, zs_raw, dom, ramp; margin = 1e-6)
        n = length(xs_h)
        ws = PolyhedronWorkspace(backend, n)
        metrics = PolyhedronMetrics(backend, n)
        status = zeros_device(backend, Int32, n)

        build_voronoi_cells!(ws, metrics, status, to_device(backend, xs_h), to_device(backend, ys_h), to_device(backend, zs_h), dom; sdf = ramp)
        graph = extract_face_graph(ws, metrics)
        rec = check_face_reciprocity(ws, metrics)
        csr_cerr = compute_csr_closure_residuals(graph)
        synchronize_backend(backend)

        exact_vol = 3.0 - 0.5
        vols = to_host(metrics.volume)
        @test all(==(Int32(0)), to_host(status))
        @test abs(sum(vols) - exact_vol) / exact_vol < 1e-13
        @test max_polyhedron_closure(metrics) < 1e-13
        @test maximum(to_host(csr_cerr)) < 1e-13
        @test rec.unmatched == 0
        @test rec.max_rel_area_err < 1e-13
        @test rec.max_normal_err < 1e-13
        @test graph.n_open_faces > Int32(0)
        @test graph.n_solid_wall_faces > Int32(0)
        @test graph.n_interior_faces > Int32(0)
    end

    @testset "Gate 4: Sphere obstacle inside box (CompositeSDF curved wall)" begin
        dom = closed_box_domain(0.0, 2.0, 0.0, 2.0, 0.0, 2.0)
        radius = 0.45
        sdf = SphereObstacleSDF(1.0, 1.0, 1.0, radius)
        exact_smooth_vol = 8.0 - (4.0 / 3.0) * pi * radius^3

        vol_errs = Float64[]
        for nside in (8, 12)
            xs_raw, ys_raw, zs_raw = deterministic_jittered_grid(nside, nside, nside, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0; jitter = 0.25)
            h_nom = 2.0 / nside
            xs_h, ys_h, zs_h = filter_points_inside(xs_raw, ys_raw, zs_raw, dom, sdf; margin = 0.15 * h_nom)
            n = length(xs_h)
            ws = PolyhedronWorkspace(backend, n)
            metrics = PolyhedronMetrics(backend, n)
            status = zeros_device(backend, Int32, n)

            build_voronoi_cells!(ws, metrics, status, to_device(backend, xs_h), to_device(backend, ys_h), to_device(backend, zs_h), dom; sdf = sdf)
            graph = extract_face_graph(ws, metrics)
            rec = check_face_reciprocity(ws, metrics)
            csr_cerr = compute_csr_closure_residuals(graph)
            synchronize_backend(backend)

            vols = to_host(metrics.volume)
            sum_vol = sum(vols)
            div_vol = boundary_divergence_volume(graph)

            @test all(==(Int32(0)), to_host(status))
            @test all(>(0.0), vols)
            @test abs(sum_vol - div_vol) / sum_vol < 1e-13
            @test max_polyhedron_closure(metrics) < 1e-13
            @test maximum(to_host(csr_cerr)) < 1e-13
            @test rec.unmatched == 0
            @test rec.max_rel_area_err < 1e-13
            @test rec.max_normal_err < 1e-13
            @test rec.max_centroid_err < 1e-13
            push!(vol_errs, abs(sum_vol - exact_smooth_vol) / exact_smooth_vol)

            if nside == 8
                results["sphere_vols"] = copy(vols)
                results["sphere_faces"] = graph.n_faces
            end
        end
        @test vol_errs[2] < vol_errs[1]
        @test vol_errs[2] < 0.02
    end

    @testset "Gate 5: Circular duct (CylinderDuctSDF + open portals)" begin
        radius = 0.5
        dom = duct_domain(0.0, 2.0, -0.6, 0.6, -0.6, 0.6; flow_axis = :x, inlet_tag = FACE_OPEN, outlet_tag = FACE_OPEN, wall_tag = FACE_SOLID_WALL)
        sdf = CylinderDuctSDF(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, radius)
        exact_smooth_vol = 2.0 * pi * radius^2

        vol_errs = Float64[]
        for (nx, nyz) in ((8, 6), (12, 10))
            xs_raw, ys_raw, zs_raw = deterministic_jittered_grid(nx, nyz, nyz, 0.0, 2.0, -radius, radius, -radius, radius; jitter = 0.2)
            h_nom = (2.0 * radius) / nyz
            xs_h, ys_h, zs_h = filter_points_inside(xs_raw, ys_raw, zs_raw, dom, sdf; margin = 0.15 * h_nom)
            n = length(xs_h)
            ws = PolyhedronWorkspace(backend, n)
            metrics = PolyhedronMetrics(backend, n)
            status = zeros_device(backend, Int32, n)

            build_voronoi_cells!(ws, metrics, status, to_device(backend, xs_h), to_device(backend, ys_h), to_device(backend, zs_h), dom; sdf = sdf)
            graph = extract_face_graph(ws, metrics)
            rec = check_face_reciprocity(ws, metrics)
            csr_cerr = compute_csr_closure_residuals(graph)
            synchronize_backend(backend)

            vols = to_host(metrics.volume)
            sum_vol = sum(vols)
            div_vol = boundary_divergence_volume(graph)

            @test all(==(Int32(0)), to_host(status))
            @test all(>(0.0), vols)
            @test abs(sum_vol - div_vol) / sum_vol < 1e-13
            @test max_polyhedron_closure(metrics) < 1e-13
            @test maximum(to_host(csr_cerr)) < 1e-13
            @test rec.unmatched == 0
            @test rec.max_rel_area_err < 1e-13
            @test rec.max_normal_err < 1e-13
            @test rec.max_centroid_err < 1e-13
            @test graph.n_open_faces > Int32(0)
            @test graph.n_solid_wall_faces > Int32(0)
            push!(vol_errs, abs(sum_vol - exact_smooth_vol) / exact_smooth_vol)
        end
        @test vol_errs[2] < vol_errs[1]
        @test vol_errs[2] < 0.03
    end

    return results
end

@testset "M2 Credibility Gates: 3D Clipped Voronoi Geometry" begin
    local cpu_res
    @testset "CPU()" begin
        cpu_res = run_m2_credibility_suite(CPU())
    end

    if CUDA.functional()
        CUDA.allowscalar(false)
        local gpu_res
        @testset "CUDABackend()" begin
            gpu_res = run_m2_credibility_suite(CUDABackend())
        end
        @testset "Gate 6: CPU vs CUDA Exact Parity" begin
            @test cpu_res["periodic_faces"] == gpu_res["periodic_faces"]
            @test maximum(abs.(cpu_res["periodic_vols"] .- gpu_res["periodic_vols"])) < 1e-13
            @test cpu_res["sphere_faces"] == gpu_res["sphere_faces"]
            @test maximum(abs.(cpu_res["sphere_vols"] .- gpu_res["sphere_vols"])) < 1e-13
        end
    end
end
