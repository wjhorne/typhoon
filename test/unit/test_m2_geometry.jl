using CUDA
using KernelAbstractions
using LinearAlgebra
using Test
using Typhoon

function jittered_lattice_points(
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
    seed::UInt64 = UInt64(0x123456789abcdef0),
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

function run_m2_unit_suite(backend)
    domain_unit = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)

    @testset "Morton 3D encoding" begin
        @test morton_encode_3d(UInt32(0), UInt32(0), UInt32(0)) == UInt64(0)
        @test morton_encode_3d(UInt32(1), UInt32(0), UInt32(0)) == UInt64(1)
        @test morton_encode_3d(UInt32(0), UInt32(1), UInt32(0)) == UInt64(2)
        @test morton_encode_3d(UInt32(0), UInt32(0), UInt32(1)) == UInt64(4)
        @test morton_encode_3d(UInt32(1), UInt32(1), UInt32(1)) == UInt64(7)

        xs_h, ys_h, zs_h = jittered_lattice_points(4, 4, 4, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.0)
        keys_d = allocate_device(backend, UInt64, length(xs_h))
        compute_morton_keys!(keys_d, to_device(backend, xs_h), to_device(backend, ys_h), to_device(backend, zs_h), domain_unit)
        synchronize_backend(backend)
        keys_h = to_host(keys_d)
        @test length(unique(keys_h)) == length(keys_h)
    end

    @testset "SDF & DomainBounds primitives" begin
        @test_throws ErrorException DomainBounds(0, 1, 0, 1, 0, 1; tag_xmin = FACE_PERIODIC, tag_xmax = FACE_OPEN)

        plane = plane_sdf_from_point_normal(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        phi_p, gx, gy, gz = eval_sdf(plane, 0.25, 3.0, -2.0)
        @test isapprox(phi_p, 0.75; atol = 1e-15)
        @test isapprox(gx, -1.0; atol = 1e-15) && gy == 0.0 && gz == 0.0

        sph = SphereObstacleSDF(0.0, 0.0, 0.0, 0.5)
        phi_s, sx, sy, sz = eval_sdf(sph, 0.0, 1.5, 0.0)
        @test isapprox(phi_s, 1.0; atol = 1e-15)
        @test isapprox(sy, 1.0; atol = 1e-15)
        phi_in, _, _, _ = eval_sdf(sph, 0.1, 0.0, 0.0)
        @test phi_in < 0.0

        duct = CylinderDuctSDF(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0)
        phi_d, dx, dy, dz = eval_sdf(duct, 5.0, 0.0, 1.25)
        @test isapprox(phi_d, 0.75; atol = 1e-15)
        @test isapprox(dx, 0.0; atol = 1e-15) && isapprox(dy, 0.0; atol = 1e-15) && isapprox(dz, -1.0; atol = 1e-15)

        plate = RoundedPlateObstacleSDF(0.4, 0.1, 0.02)
        phi_face, fgx, fgy, fgz = eval_sdf(plate, 0.2, -0.05, 0.12)
        @test isapprox(phi_face, 0.10; atol = 1e-15)
        @test fgx == 0.0 && fgy == 0.0 && isapprox(fgz, 1.0; atol = 1e-15)
        phi_corner, cgx, cgy, cgz = eval_sdf(plate, 0.43, 0.14, 0.0)
        @test isapprox(phi_corner, 0.03; atol = 1e-14)
        @test isapprox(cgx, 0.6; atol = 1e-14) && isapprox(cgy, 0.8; atol = 1e-14) && cgz == 0.0
        @test eval_sdf(plate, 0.0, 0.0, 0.0)[1] == -0.02
        @test count_curved_components(plate) == Int32(1)
        @test Typhoon.mirror_cutoff(plate, 1.0) == 0.75 * 0.02
        plate_mid = Typhoon.interpolate_sdf(plate, RoundedPlateObstacleSDF(0.6, 0.3, 0.04), 0.5)
        @test plate_mid.half_length == 0.5 && plate_mid.half_width == 0.2 && plate_mid.radius == 0.03

        comp = CompositeSDF(plane, sph)
        @test count_curved_components(comp) == Int32(1)
        phi_c, _, _, _ = eval_sdf(comp, 0.7, 0.0, 0.0)
        @test isapprox(phi_c, 0.2; atol = 1e-15)
    end

    @testset "SpatialGrid exact point partitioning" begin
        xs_h, ys_h, zs_h = jittered_lattice_points(5, 5, 5, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.4)
        grid = build_spatial_grid(backend, to_device(backend, xs_h), to_device(backend, ys_h), to_device(backend, zs_h), domain_unit)
        synchronize_backend(backend)
        sorted_h = to_host(grid.sorted_indices)
        starts_h = to_host(grid.bucket_start)
        ends_h = to_host(grid.bucket_end)
        @test sort(sorted_h) == collect(Int32(1):Int32(length(xs_h)))
        total_listed = sum(starts_h[b] > 0 ? (ends_h[b] - starts_h[b] + 1) : 0 for b in eachindex(starts_h))
        @test total_listed == length(xs_h)
    end

    @testset "Exact Cartesian lattice (closed and periodic)" begin
        xs_h, ys_h, zs_h = jittered_lattice_points(3, 3, 3, 0.0, 3.0, 0.0, 3.0, 0.0, 3.0; jitter = 0.0)
        n = length(xs_h)
        gx_d = to_device(backend, xs_h)
        gy_d = to_device(backend, ys_h)
        gz_d = to_device(backend, zs_h)

        for (dom, expected_wall) in (
            (closed_box_domain(0.0, 3.0, 0.0, 3.0, 0.0, 3.0), 54),
            (periodic_box_domain(0.0, 3.0, 0.0, 3.0, 0.0, 3.0), 0),
        )
            ws = PolyhedronWorkspace(backend, n)
            metrics = PolyhedronMetrics(backend, n)
            status = zeros_device(backend, Int32, n)
            build_voronoi_cells!(ws, metrics, status, gx_d, gy_d, gz_d, dom)
            graph = extract_face_graph(ws, metrics)
            rec = check_face_reciprocity(ws, metrics)
            csr_cerr = compute_csr_closure_residuals(graph)
            synchronize_backend(backend)

            @test all(==(Int32(0)), to_host(status))
            vols = to_host(metrics.volume)
            @test all(v -> isapprox(v, 1.0; atol = 1e-13), vols)
            @test all(==(Int32(6)), to_host(metrics.n_active_faces))
            @test rec.unmatched == 0
            @test rec.max_rel_area_err < 1e-13
            @test rec.max_normal_err < 1e-13
            @test maximum(to_host(csr_cerr)) < 1e-13
            @test graph.n_solid_wall_faces == Int32(expected_wall)
            if expected_wall == 0
                @test graph.n_faces == Int32(3 * n)
                @test graph.n_interior_faces + graph.n_periodic_faces == Int32(3 * n)
            end
        end
    end

    @testset "BCC lattice truncated octahedra in periodic box" begin
        nx, ny, nz = 2, 2, 2
        xs_h = Float64[]
        ys_h = Float64[]
        zs_h = Float64[]
        for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
            push!(xs_h, i + 0.25); push!(ys_h, j + 0.25); push!(zs_h, k + 0.25)
            push!(xs_h, i + 0.75); push!(ys_h, j + 0.75); push!(zs_h, k + 0.75)
        end
        n = length(xs_h)
        dom = periodic_box_domain(0.0, Float64(nx), 0.0, Float64(ny), 0.0, Float64(nz))
        ws = PolyhedronWorkspace(backend, n)
        metrics = PolyhedronMetrics(backend, n)
        status = zeros_device(backend, Int32, n)
        build_voronoi_cells!(ws, metrics, status, to_device(backend, xs_h), to_device(backend, ys_h), to_device(backend, zs_h), dom)
        graph = extract_face_graph(ws, metrics)
        rec = check_face_reciprocity(ws, metrics)
        synchronize_backend(backend)

        @test all(==(Int32(0)), to_host(status))
        @test all(v -> isapprox(v, 0.5; atol = 1e-13), to_host(metrics.volume))
        @test all(==(Int32(14)), to_host(metrics.n_active_faces))
        @test graph.n_faces == Int32(7 * n)
        @test rec.unmatched == 0
        @test rec.max_rel_area_err < 1e-13
    end

    @testset "Single-layer thin extruded 3D periodic slab" begin
        dom = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.02)
        xs_h, ys_h, zs_h = jittered_lattice_points(6, 6, 1, 0.0, 1.0, 0.0, 1.0, 0.0, 0.02; jitter = 0.35, jitter_z = 0.0)
        n = length(xs_h)
        ws = PolyhedronWorkspace(backend, n)
        metrics = PolyhedronMetrics(backend, n)
        status = zeros_device(backend, Int32, n)
        build_voronoi_cells!(ws, metrics, status, to_device(backend, xs_h), to_device(backend, ys_h), to_device(backend, zs_h), dom)
        graph = extract_face_graph(ws, metrics)
        rec = check_face_reciprocity(ws, metrics)
        csr_cerr = compute_csr_closure_residuals(graph)
        synchronize_backend(backend)

        @test all(==(Int32(0)), to_host(status))
        @test abs(sum(to_host(metrics.volume)) - 0.02) / 0.02 < 1e-13
        @test rec.unmatched == 0
        @test rec.max_rel_area_err < 1e-13
        @test maximum(to_host(csr_cerr)) < 1e-13
        @test graph.n_periodic_faces >= Int32(n)
    end

    @testset "Oblique planar SDF and extra PortalPlane exact cut volume" begin
        dom = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        ramp = plane_sdf_from_point_normal(0.5, 0.5, 0.5, 1.0, 1.0, 0.0)
        xs_raw, ys_raw, zs_raw = jittered_lattice_points(5, 5, 5, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.2)
        keep = [eval_sdf(ramp, xs_raw[i], ys_raw[i], zs_raw[i])[1] > 0.0 for i in eachindex(xs_raw)]
        xs_h = xs_raw[keep]
        ys_h = ys_raw[keep]
        zs_h = zs_raw[keep]
        n = length(xs_h)
        ws = PolyhedronWorkspace(backend, n)
        metrics = PolyhedronMetrics(backend, n)
        status = zeros_device(backend, Int32, n)
        build_voronoi_cells!(ws, metrics, status, to_device(backend, xs_h), to_device(backend, ys_h), to_device(backend, zs_h), dom; sdf = ramp)
        graph = extract_face_graph(ws, metrics)
        rec = check_face_reciprocity(ws, metrics)
        synchronize_backend(backend)

        @test all(==(Int32(0)), to_host(status))
        @test abs(sum(to_host(metrics.volume)) - 0.5) / 0.5 < 1e-13
        @test rec.unmatched == 0
        @test rec.max_rel_area_err < 1e-13
        @test graph.n_solid_wall_faces > Int32(0)
    end

    @testset "Lloyd velocity damping and centroidal relaxation energy decay" begin
        dom = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        xs_h, ys_h, zs_h = jittered_lattice_points(4, 4, 4, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0; jitter = 0.45)
        n = length(xs_h)
        gx_d = to_device(backend, xs_h)
        gy_d = to_device(backend, ys_h)
        gz_d = to_device(backend, zs_h)
        ws = PolyhedronWorkspace(backend, n)
        metrics = PolyhedronMetrics(backend, n)
        status = zeros_device(backend, Int32, n)

        build_voronoi_cells!(ws, metrics, status, gx_d, gy_d, gz_d, dom)
        synchronize_backend(backend)

        ufx = zeros_device(backend, Float64, n)
        ufy = zeros_device(backend, Float64, n)
        ufz = zeros_device(backend, Float64, n)
        ugx_free = allocate_device(backend, Float64, n)
        ugy_free = allocate_device(backend, Float64, n)
        ugz_free = allocate_device(backend, Float64, n)
        ugx_damp = allocate_device(backend, Float64, n)
        ugy_damp = allocate_device(backend, Float64, n)
        ugz_damp = allocate_device(backend, Float64, n)
        shear = to_device(backend, fill(10.0, n))

        dt = 0.2
        compute_lloyd_velocity!(ugx_free, ugy_free, ugz_free, ufx, ufy, ufz, gx_d, gy_d, gz_d, metrics, dt; beta_max = 0.5)
        compute_lloyd_velocity!(ugx_damp, ugy_damp, ugz_damp, ufx, ufy, ufz, gx_d, gy_d, gz_d, metrics, dt; beta_max = 0.5, shear_rate = shear)
        synchronize_backend(backend)

        mag_free = sqrt.(to_host(ugx_free).^2 .+ to_host(ugy_free).^2 .+ to_host(ugz_free).^2)
        mag_damp = sqrt.(to_host(ugx_damp).^2 .+ to_host(ugy_damp).^2 .+ to_host(ugz_damp).^2)
        @test maximum(mag_free) > 0.0
        @test all(mag_damp .<= mag_free .+ 1e-15)
        @test maximum(mag_damp) < 0.3 * maximum(mag_free)

        energy = function ()
            v = to_host(metrics.volume)
            dx = to_host(metrics.centroid_x) .- to_host(gx_d)
            dy = to_host(metrics.centroid_y) .- to_host(gy_d)
            dz = to_host(metrics.centroid_z) .- to_host(gz_d)
            return sum(v .* (dx.^2 .+ dy.^2 .+ dz.^2))
        end

        e0 = energy()
        for _ in 1:6
            lloyd_relax_step!(gx_d, gy_d, gz_d, metrics, dom; beta = 0.8)
            build_voronoi_cells!(ws, metrics, status, gx_d, gy_d, gz_d, dom)
        end
        synchronize_backend(backend)
        e6 = energy()
        @test e6 < 0.25 * e0
        @test abs(sum(to_host(metrics.volume)) - 1.0) < 1e-13
        return (volumes = to_host(metrics.volume), e0 = e0, e6 = e6)
    end
end

@testset "M2 Geometry Unit Tests" begin
    local cpu_res
    @testset "CPU()" begin
        cpu_res = run_m2_unit_suite(CPU())
    end

    if CUDA.functional()
        CUDA.allowscalar(false)
        local gpu_res
        @testset "CUDABackend()" begin
            gpu_res = run_m2_unit_suite(CUDABackend())
        end
        @testset "CPU vs GPU Parity" begin
            @test maximum(abs.(cpu_res.volumes .- gpu_res.volumes)) < 1e-13
            @test isapprox(cpu_res.e0, gpu_res.e0; rtol = 1e-13, atol = 1e-14)
            @test isapprox(cpu_res.e6, gpu_res.e6; rtol = 1e-13, atol = 1e-14)
        end
    end
end
