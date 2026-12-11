using Test
using Logging
using Random
using CUDA
using Typhoon

function m10_test_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function verify_lbvh_structure(
    lbvh::MortonLBVH,
    px_h::Vector{Float64},
    py_h::Vector{Float64},
    pz_h::Vector{Float64},
    n_fluid::Int,
    n_fluid_and_wall::Int,
)
    n = length(px_h)
    @test Int(lbvh.n_points) == n
    @test Int(lbvh.n_internal) == max(0, n - 1)
    if n == 0
        return nothing
    end

    si = to_host(lbvh.sorted_indices)
    sx = to_host(lbvh.sorted_x)
    sy = to_host(lbvh.sorted_y)
    sz = to_host(lbvh.sorted_z)

    seen = falses(n)
    max_coord_err = 0.0
    for l in 1:n
        orig = Int(si[l])
        @assert 1 <= orig <= n
        seen[orig] = true
        max_coord_err = max(max_coord_err, abs(sx[l] - px_h[orig]), abs(sy[l] - py_h[orig]), abs(sz[l] - pz_h[orig]))
    end
    @test all(seen)
    @test max_coord_err == 0.0

    if n == 1
        return nothing
    end

    lc = to_host(lbvh.left_child)
    rc = to_host(lbvh.right_child)
    par = to_host(lbvh.parent)
    lpar = to_host(lbvh.leaf_parent)
    bx0 = to_host(lbvh.bbox_xmin)
    bx1 = to_host(lbvh.bbox_xmax)
    by0 = to_host(lbvh.bbox_ymin)
    by1 = to_host(lbvh.bbox_ymax)
    bz0 = to_host(lbvh.bbox_zmin)
    bz1 = to_host(lbvh.bbox_zmax)
    nmask = to_host(lbvh.node_mask)

    @test par[1] == Int32(0)

    n_int = n - 1
    parent_mismatch = 0
    bbox_err = 0.0
    mask_mismatch = 0

    @inbounds for u in 1:n_int
        c1 = Int(lc[u])
        c2 = Int(rc[u])

        if c1 < 0
            ll = -c1
            if Int(lpar[ll]) != u
                parent_mismatch += 1
            end
            lx0 = sx[ll]; lx1 = lx0
            ly0 = sy[ll]; ly1 = ly0
            lz0 = sz[ll]; lz1 = lz0
            k1 = Int(si[ll])
            m1 = (k1 > n_fluid && k1 <= n_fluid_and_wall) ? UInt8(0x02) : UInt8(0x01)
        else
            if Int(par[c1]) != u
                parent_mismatch += 1
            end
            lx0 = bx0[c1]; lx1 = bx1[c1]
            ly0 = by0[c1]; ly1 = by1[c1]
            lz0 = bz0[c1]; lz1 = bz1[c1]
            m1 = nmask[c1]
        end

        if c2 < 0
            rl = -c2
            if Int(lpar[rl]) != u
                parent_mismatch += 1
            end
            rx0 = sx[rl]; rx1 = rx0
            ry0 = sy[rl]; ry1 = ry0
            rz0 = sz[rl]; rz1 = rz0
            k2 = Int(si[rl])
            m2 = (k2 > n_fluid && k2 <= n_fluid_and_wall) ? UInt8(0x02) : UInt8(0x01)
        else
            if Int(par[c2]) != u
                parent_mismatch += 1
            end
            rx0 = bx0[c2]; rx1 = bx1[c2]
            ry0 = by0[c2]; ry1 = by1[c2]
            rz0 = bz0[c2]; rz1 = bz1[c2]
            m2 = nmask[c2]
        end

        bbox_err = max(
            bbox_err,
            abs(bx0[u] - min(lx0, rx0)),
            abs(bx1[u] - max(lx1, rx1)),
            abs(by0[u] - min(ly0, ry0)),
            abs(by1[u] - max(ly1, ry1)),
            abs(bz0[u] - min(lz0, rz0)),
            abs(bz1[u] - max(lz1, rz1)),
        )
        if nmask[u] != (m1 | m2)
            mask_mismatch += 1
        end
    end

    @test parent_mismatch == 0
    @test bbox_err == 0.0
    @test mask_mismatch == 0
    @test bx0[1] == minimum(px_h)
    @test bx1[1] == maximum(px_h)
    @test by0[1] == minimum(py_h)
    @test by1[1] == maximum(py_h)
    @test bz0[1] == minimum(pz_h)
    @test bz1[1] == maximum(pz_h)
    return nothing
end

function compare_voronoi_parity(
    backend,
    gx_h::Vector{Float64},
    gy_h::Vector{Float64},
    gz_h::Vector{Float64},
    domain::AbstractDomain;
    sdf::AbstractFluidSDF = EmptySDF(),
    mirror_band::Float64 = 0.0,
    ambient_x_h::Union{Nothing, Vector{Float64}} = nothing,
    ambient_y_h::Union{Nothing, Vector{Float64}} = nothing,
    ambient_z_h::Union{Nothing, Vector{Float64}} = nothing,
    init_radius::Float64 = 0.0,
    chunk_size::Int = 64,
)
    n = length(gx_h)
    gx = to_device(backend, gx_h)
    gy = to_device(backend, gy_h)
    gz = to_device(backend, gz_h)
    ax = ambient_x_h === nothing ? nothing : to_device(backend, ambient_x_h)
    ay = ambient_y_h === nothing ? nothing : to_device(backend, ambient_y_h)
    az = ambient_z_h === nothing ? nothing : to_device(backend, ambient_z_h)

    ws_g = PolyhedronWorkspace(backend, n)
    met_g = PolyhedronMetrics(backend, n)
    st_g = zeros_device(backend, Int32, n)
    idx_g = build_voronoi_cells!(
        ws_g, met_g, st_g, gx, gy, gz, domain;
        sdf = sdf, mirror_band = mirror_band,
        ambient_x = ax, ambient_y = ay, ambient_z = az,
        init_radius = init_radius, spatial_index = :grid,
    )
    @test idx_g isa SpatialGrid
    @test Int(maximum(abs.(st_g))) == 0
    graph_g = extract_face_graph(ws_g, met_g)

    ws_l = PolyhedronWorkspace(backend, n)
    met_l = PolyhedronMetrics(backend, n)
    st_l = zeros_device(backend, Int32, n)
    idx_l = build_voronoi_cells!(
        ws_l, met_l, st_l, gx, gy, gz, domain;
        sdf = sdf, mirror_band = mirror_band,
        ambient_x = ax, ambient_y = ay, ambient_z = az,
        init_radius = init_radius, spatial_index = :lbvh,
    )
    @test idx_l isa MortonLBVH
    @test Int(maximum(abs.(st_l))) == 0
    graph_l = extract_face_graph(ws_l, met_l)

    rec = check_face_reciprocity(ws_l, met_l)
    @test rec.unmatched == 0
    @test rec.max_rel_area_err < 1.0e-12
    @test rec.max_normal_err < 1.0e-12
    @test rec.max_centroid_err < 1.0e-12

    csr_res = to_host(compute_csr_closure_residuals(graph_l))
    surf_l = to_host(met_l.surface_area)
    max_rel_csr = maximum(csr_res ./ max.(surf_l, 1.0e-30))
    @test max_rel_csr < 1.0e-12

    vol_g = to_host(met_g.volume)
    vol_l = to_host(met_l.volume)
    cx_g = to_host(met_g.centroid_x); cx_l = to_host(met_l.centroid_x)
    cy_g = to_host(met_g.centroid_y); cy_l = to_host(met_l.centroid_y)
    cz_g = to_host(met_g.centroid_z); cz_l = to_host(met_l.centroid_z)

    scale_v = max(maximum(vol_g), 1.0e-30)
    @test maximum(abs.(vol_l .- vol_g)) / scale_v < 1.0e-13
    @test maximum(abs.(cx_l .- cx_g)) < 1.0e-13
    @test maximum(abs.(cy_l .- cy_g)) < 1.0e-13
    @test maximum(abs.(cz_l .- cz_g)) < 1.0e-13

    @test graph_l.n_faces == graph_g.n_faces
    @test graph_l.n_interior_faces == graph_g.n_interior_faces
    @test graph_l.n_periodic_faces == graph_g.n_periodic_faces
    @test graph_l.n_solid_wall_faces == graph_g.n_solid_wall_faces
    @test graph_l.n_open_faces == graph_g.n_open_faces

    area_sum_g = sum(to_host(graph_g.face_area))
    area_sum_l = sum(to_host(graph_l.face_area))
    @test abs(area_sum_l - area_sum_g) / max(area_sum_g, 1.0e-30) < 1.0e-13

    compact_l = build_voronoi_compact(
        backend, gx, gy, gz, domain;
        sdf = sdf, mirror_band = mirror_band,
        ambient_x = ax, ambient_y = ay, ambient_z = az,
        init_radius = init_radius, chunk_size = chunk_size,
        spatial_index = :lbvh,
    )
    @test maximum(abs.(to_host(compact_l.volume) .- vol_g)) / scale_v < 1.0e-13
    @test maximum(abs.(to_host(compact_l.centroid_x) .- cx_g)) < 1.0e-13
    @test maximum(abs.(to_host(compact_l.centroid_y) .- cy_g)) < 1.0e-13
    @test maximum(abs.(to_host(compact_l.centroid_z) .- cz_g)) < 1.0e-13
    @test compact_l.graph.n_faces == graph_g.n_faces

    free_lbvh!(idx_l)
    return (vol = vol_l, cx = cx_l, cy = cy_l, cz = cz_l, n_faces = Int(graph_l.n_faces))
end

"""
    build_thin_plate_cloud(; h=0.025, plate_radius=0.008, wall_margin=0.6, seed=7)

Jittered lattice around a rounded plate thinner than one cell spacing `h`, with
generators kept at least `wall_margin * h` off the surface so most near-wall
cells sit beyond the plate's mirror-ghost cutoff (`0.75 * plate_radius`).
"""
function build_thin_plate_cloud(; h = 0.025, plate_radius = 0.008, wall_margin = 0.6, seed = 7)
    rng = MersenneTwister(seed)
    plate = RoundedPlateObstacleSDF(0.30, 0.07, plate_radius)
    xs = Float64[]
    ys = Float64[]
    zs = Float64[]
    for x in -0.42:h:0.42, y in -0.20:h:0.20, z in -0.15:h:0.15
        px = x + 0.35 * h * (rand(rng) - 0.5)
        py = y + 0.35 * h * (rand(rng) - 0.5)
        pz = z + 0.35 * h * (rand(rng) - 0.5)
        phi, _, _, _ = eval_sdf(plate, px, py, pz)
        phi > wall_margin * h || continue
        push!(xs, px)
        push!(ys, py)
        push!(zs, pz)
    end
    return plate, xs, ys, zs
end

function build_graded_100_to_1_cloud()
    xs = Float64[]
    ys = Float64[]
    zs = Float64[]
    rng = MersenneTwister(1010)
    r_sphere = 0.025
    h = 0.01
    r = r_sphere + 0.5 * h
    while r < 4.5
        n_shell = max(16, round(Int, 4.0 * pi * r * r / (h * h)))
        ga = pi * (3.0 - sqrt(5.0))
        for k in 0:(n_shell - 1)
            z_u = 1.0 - 2.0 * (k + 0.5) / n_shell
            rad_xy = sqrt(max(0.0, 1.0 - z_u * z_u))
            th = ga * k + 0.05 * (rand(rng) - 0.5)
            rj = r + 0.05 * h * (rand(rng) - 0.5)
            push!(xs, rj * rad_xy * cos(th))
            push!(ys, rj * rad_xy * sin(th))
            push!(zs, rj * z_u)
        end
        r += h
        h = min(h * 1.35, 1.0)
    end
    return xs, ys, zs
end

@testset "M10 GPU Morton LBVH Unit Tests" begin
    dom_box = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)

    @testset "LBVH topology, tie-breaking, and AABB/mask invariants ($(nameof(typeof(backend))))" for backend in m10_test_backends()
        lbvh_0 = build_morton_lbvh(
            backend,
            zeros_device(backend, Float64, 0),
            zeros_device(backend, Float64, 0),
            zeros_device(backend, Float64, 0),
            dom_box,
        )
        verify_lbvh_structure(lbvh_0, Float64[], Float64[], Float64[], 0, 0)
        free_lbvh!(lbvh_0)

        p1x = [0.42]; p1y = [0.31]; p1z = [0.77]
        lbvh_1 = build_morton_lbvh(backend, to_device(backend, p1x), to_device(backend, p1y), to_device(backend, p1z), dom_box)
        verify_lbvh_structure(lbvh_1, p1x, p1y, p1z, 1, 1)
        free_lbvh!(lbvh_1)

        p2x = [0.1, 0.9]; p2y = [0.2, 0.8]; p2z = [0.3, 0.7]
        lbvh_2 = build_morton_lbvh(backend, to_device(backend, p2x), to_device(backend, p2y), to_device(backend, p2z), dom_box; n_fluid = 1, n_fluid_and_wall = 2)
        verify_lbvh_structure(lbvh_2, p2x, p2y, p2z, 1, 2)
        @test to_host(lbvh_2.node_mask)[1] == UInt8(0x03)
        free_lbvh!(lbvh_2)

        rng = MersenneTwister(1042)
        n_rand = 512
        rx = rand(rng, n_rand)
        ry = rand(rng, n_rand)
        rz = rand(rng, n_rand)
        lbvh_r = build_morton_lbvh(
            backend, to_device(backend, rx), to_device(backend, ry), to_device(backend, rz), dom_box;
            n_fluid = 350, n_fluid_and_wall = 440,
        )
        verify_lbvh_structure(lbvh_r, rx, ry, rz, 350, 440)
        free_lbvh!(lbvh_r)

        n_dup = 256
        dx = vcat(fill(0.25, 64), fill(0.75, 64), 0.5 .+ 1.0e-10 .* randn(rng, 64), rand(rng, 64))
        dy = vcat(fill(0.25, 64), fill(0.75, 64), 0.5 .+ 1.0e-10 .* randn(rng, 64), rand(rng, 64))
        dz = vcat(fill(0.25, 64), fill(0.75, 64), 0.5 .+ 1.0e-10 .* randn(rng, 64), rand(rng, 64))
        lbvh_d = build_morton_lbvh(
            backend, to_device(backend, dx), to_device(backend, dy), to_device(backend, dz), dom_box;
            n_fluid = 200, n_fluid_and_wall = 230,
        )
        verify_lbvh_structure(lbvh_d, dx, dy, dz, 200, 230)
        free_lbvh!(lbvh_d)

        sx = rand(rng, 128)
        sy = rand(rng, 128)
        sz = fill(0.01, 128)
        dom_slab = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.02)
        lbvh_s = build_morton_lbvh(backend, to_device(backend, sx), to_device(backend, sy), to_device(backend, sz), dom_slab)
        verify_lbvh_structure(lbvh_s, sx, sy, sz, 128, 128)
        free_lbvh!(lbvh_s)
    end

    if CUDA.functional()
        @testset "GPU 262k-node concurrent bottom-up AABB stress test" begin
            rng = MersenneTwister(262144)
            n_big = 262_144
            bx = vcat(rand(rng, n_big - 2048), 0.5 .+ 1.0e-8 .* randn(rng, 2048))
            by = vcat(rand(rng, n_big - 2048), 0.5 .+ 1.0e-8 .* randn(rng, 2048))
            bz = vcat(rand(rng, n_big - 2048), 0.5 .+ 1.0e-8 .* randn(rng, 2048))
            lbvh_big = build_morton_lbvh(
                CUDABackend(),
                to_device(CUDABackend(), bx),
                to_device(CUDABackend(), by),
                to_device(CUDABackend(), bz),
                dom_box;
                n_fluid = 240_000,
                n_fluid_and_wall = 250_000,
            )
            verify_lbvh_structure(lbvh_big, bx, by, bz, 240_000, 250_000)
            free_lbvh!(lbvh_big)
        end
    end

    cpu_results = Dict{String, Any}()

    @testset "Exact Voronoi parity (:lbvh vs :grid) ($(nameof(typeof(backend))))" for backend in m10_test_backends()
        rng = MersenneTwister(1099)

        dom_per = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        xs_p = Float64[]; ys_p = Float64[]; zs_p = Float64[]
        nx = 6
        h = 1.0 / nx
        for k in 0:(nx - 1), j in 0:(nx - 1), i in 0:(nx - 1)
            push!(xs_p, mod((i + 0.5 + 0.25 * (rand(rng) - 0.5)) * h, 1.0))
            push!(ys_p, mod((j + 0.5 + 0.25 * (rand(rng) - 0.5)) * h, 1.0))
            push!(zs_p, mod((k + 0.5 + 0.25 * (rand(rng) - 0.5)) * h, 1.0))
        end
        res_per = compare_voronoi_parity(backend, xs_p, ys_p, zs_p, dom_per; chunk_size = 53)
        @test abs(sum(res_per.vol) - 1.0) < 1.0e-13

        dom_slab = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.02; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC)
        xs_sl = Float64[]; ys_sl = Float64[]; zs_sl = Float64[]
        nsl = 8
        hsl = 1.0 / nsl
        for j in 0:(nsl - 1), i in 0:(nsl - 1)
            push!(xs_sl, mod((i + 0.5 + 0.2 * (rand(rng) - 0.5)) * hsl, 1.0))
            push!(ys_sl, mod((j + 0.5 + 0.2 * (rand(rng) - 0.5)) * hsl, 1.0))
            push!(zs_sl, 0.01)
        end
        res_slab = compare_voronoi_parity(backend, xs_sl, ys_sl, zs_sl, dom_slab; chunk_size = 25)
        @test abs(sum(res_slab.vol) - 0.02) < 1.0e-13

        dom_sph = closed_box_domain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        sphere = SphereObstacleSDF(0.0, 0.0, 0.0, 0.35)
        xs_s = Float64[]; ys_s = Float64[]; zs_s = Float64[]
        ns = 7
        hs = 2.0 / ns
        for k in 0:(ns - 1), j in 0:(ns - 1), i in 0:(ns - 1)
            x = -1.0 + (i + 0.5 + 0.15 * (rand(rng) - 0.5)) * hs
            y = -1.0 + (j + 0.5 + 0.15 * (rand(rng) - 0.5)) * hs
            z = -1.0 + (k + 0.5 + 0.15 * (rand(rng) - 0.5)) * hs
            if point_inside_domain_and_sdf(dom_sph, sphere, x, y, z)
                push!(xs_s, x); push!(ys_s, y); push!(zs_s, z)
            end
        end
        res_sph = compare_voronoi_parity(backend, xs_s, ys_s, zs_s, dom_sph; sdf = sphere, mirror_band = 0.45, chunk_size = 71)

        ramp = plane_sdf_from_point_normal(-0.5, -0.5, 0.0, -1.0, -1.0, 0.0)
        comp_sdf = CompositeSDF((sphere, ramp))
        xs_c = Float64[]; ys_c = Float64[]; zs_c = Float64[]
        for idx in eachindex(xs_s)
            if point_inside_domain_and_sdf(dom_sph, comp_sdf, xs_s[idx], ys_s[idx], zs_s[idx])
                push!(xs_c, xs_s[idx]); push!(ys_c, ys_s[idx]); push!(zs_c, zs_s[idx])
            end
        end
        compare_voronoi_parity(backend, xs_c, ys_c, zs_c, dom_sph; sdf = comp_sdf, mirror_band = 0.45, chunk_size = 64)

        dom_ub = unbounded_domain()
        sphere_ub = SphereObstacleSDF(0.0, 0.0, 0.0, 0.4)
        cfg_ub = ActiveSetConfig(h0 = 0.12, growth_rate = 0.25, h_max = 0.4, collar_layers = 3)
        active_ub = bootstrap_active_collar(backend, sphere_ub, dom_ub, cfg_ub)
        update_virtual_ambient_sites!(active_ub, dom_ub, sphere_ub, cfg_ub)
        res_ub = compare_voronoi_parity(
            backend,
            to_host(active_ub.gen_x), to_host(active_ub.gen_y), to_host(active_ub.gen_z),
            dom_ub;
            sdf = sphere_ub,
            ambient_x_h = to_host(active_ub.amb_x),
            ambient_y_h = to_host(active_ub.amb_y),
            ambient_z_h = to_host(active_ub.amb_z),
            init_radius = 4.0,
            chunk_size = 80,
        )

        gx100, gy100, gz100 = build_graded_100_to_1_cloud()
        dom_100 = closed_box_domain(-5.0, 5.0, -5.0, 5.0, -5.0, 5.0)
        sphere_100 = SphereObstacleSDF(0.0, 0.0, 0.0, 0.025)
        res_100 = compare_voronoi_parity(
            backend, gx100, gy100, gz100, dom_100;
            sdf = sphere_100, mirror_band = 0.035, chunk_size = 128,
        )

        plate_thin, gxp, gyp, gzp = build_thin_plate_cloud()
        dom_plate = closed_box_domain(-0.45, 0.45, -0.225, 0.225, -0.165, 0.165)
        res_plate = compare_voronoi_parity(
            backend, gxp, gyp, gzp, dom_plate;
            sdf = plate_thin, mirror_band = 3.5 * 0.025, chunk_size = 2048,
        )

        if backend isa CPU
            cpu_results["plate"] = res_plate
            cpu_results["per"] = res_per
            cpu_results["slab"] = res_slab
            cpu_results["sph"] = res_sph
            cpu_results["ub"] = res_ub
            cpu_results["g100"] = res_100
        else
            for (label, gpu_res) in (("per", res_per), ("slab", res_slab), ("sph", res_sph), ("ub", res_ub), ("g100", res_100), ("plate", res_plate))
                ref = cpu_results[label]
                @test gpu_res.n_faces == ref.n_faces
                @test maximum(abs.(gpu_res.vol .- ref.vol)) / max(maximum(ref.vol), 1.0e-30) < 1.0e-13
                @test maximum(abs.(gpu_res.cx .- ref.cx)) < 1.0e-13
                @test maximum(abs.(gpu_res.cy .- ref.cy)) < 1.0e-13
                @test maximum(abs.(gpu_res.cz .- ref.cz)) < 1.0e-13
            end
        end
    end

    @testset "Thin curved body keeps the LBVH clipping plane budget near the final face count ($(nameof(typeof(backend))))" for backend in m10_test_backends()
        plate_thin, gxp, gyp, gzp = build_thin_plate_cloud()
        dom_plate = closed_box_domain(-0.45, 0.45, -0.225, 0.225, -0.165, 0.165)
        clipper_backends = kokkos_clipper_available(backend) ? (:julia, :kokkos) : (:julia,)
        for clipper in clipper_backends
            mesh = @test_logs min_level = Logging.Info build_voronoi_compact(
                backend, to_device(backend, gxp), to_device(backend, gyp), to_device(backend, gzp), dom_plate;
                sdf = plate_thin, mirror_band = 3.5 * 0.025,
                max_planes = 32, max_vertices = 192,
                extract_graph = true, spatial_index = :lbvh, clipper_backend = clipper,
            )
            face_counts = diff(to_host(mesh.graph.cell_face_offsets))
            @test maximum(face_counts) <= 27
            @test sum(to_host(mesh.volume)) > 0.0
        end
    end
end
