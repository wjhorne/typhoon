using Test
using Random
using CUDA
using KernelAbstractions
using Typhoon

function m11_unit_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function verify_kokkos_vs_julia_parity(
    backend,
    xs_h::Vector{Float64},
    ys_h::Vector{Float64},
    zs_h::Vector{Float64},
    domain::AbstractDomain;
    sdf::AbstractFluidSDF = EmptySDF(),
    mirror_band::Float64 = 0.0,
    ambient_x_h::Union{Nothing, Vector{Float64}} = nothing,
    ambient_y_h::Union{Nothing, Vector{Float64}} = nothing,
    ambient_z_h::Union{Nothing, Vector{Float64}} = nothing,
    init_radius::Float64 = 0.0,
    check_workspace::Bool = true,
    face_capacity_override::Integer = 0,
)
    gx = to_device(backend, xs_h)
    gy = to_device(backend, ys_h)
    gz = to_device(backend, zs_h)
    ax = ambient_x_h === nothing ? nothing : to_device(backend, ambient_x_h)
    ay = ambient_y_h === nothing ? nothing : to_device(backend, ambient_y_h)
    az = ambient_z_h === nothing ? nothing : to_device(backend, ambient_z_h)

    mesh_k = build_voronoi_compact(
        backend, gx, gy, gz, domain;
        sdf = sdf,
        mirror_band = mirror_band,
        ambient_x = ax,
        ambient_y = ay,
        ambient_z = az,
        init_radius = init_radius,
        spatial_index = :lbvh,
        clipper_backend = :kokkos,
        face_capacity_override = face_capacity_override,
    )
    mesh_j = build_voronoi_compact(
        backend, gx, gy, gz, domain;
        sdf = sdf,
        mirror_band = mirror_band,
        ambient_x = ax,
        ambient_y = ay,
        ambient_z = az,
        init_radius = init_radius,
        spatial_index = :lbvh,
        clipper_backend = :julia,
    )

    vol_k = to_host(mesh_k.volume)
    vol_j = to_host(mesh_j.volume)
    cx_k = to_host(mesh_k.centroid_x)
    cy_k = to_host(mesh_k.centroid_y)
    cz_k = to_host(mesh_k.centroid_z)
    cx_j = to_host(mesh_j.centroid_x)
    cy_j = to_host(mesh_j.centroid_y)
    cz_j = to_host(mesh_j.centroid_z)
    cs_k = to_host(mesh_k.cell_scale)
    cs_j = to_host(mesh_j.cell_scale)
    rm_k = to_host(mesh_k.max_radius_sq)
    rm_j = to_host(mesh_j.max_radius_sq)

    vscale = max(maximum(vol_j), 1.0e-30)
    @test maximum(abs.(vol_k .- vol_j)) / vscale < 1.0e-13
    @test maximum(abs.(cx_k .- cx_j)) < 1.0e-13
    @test maximum(abs.(cy_k .- cy_j)) < 1.0e-13
    @test maximum(abs.(cz_k .- cz_j)) < 1.0e-13
    @test maximum(abs.(cs_k .- cs_j)) / max(maximum(cs_j), 1.0e-30) < 1.0e-13
    @test maximum(abs.(rm_k .- rm_j)) / max(maximum(rm_j), 1.0e-30) < 1.0e-13

    @test mesh_k.graph.n_faces == mesh_j.graph.n_faces
    @test mesh_k.graph.n_interior_faces == mesh_j.graph.n_interior_faces
    @test mesh_k.graph.n_solid_wall_faces == mesh_j.graph.n_solid_wall_faces
    @test mesh_k.graph.n_periodic_faces == mesh_j.graph.n_periodic_faces
    @test mesh_k.graph.n_open_faces == mesh_j.graph.n_open_faces

    csr_res = to_host(compute_csr_closure_residuals(mesh_k.graph))
    @test maximum(csr_res) < 1.0e-12

    if check_workspace
        n = length(xs_h)
        ws_k = PolyhedronWorkspace(backend, n)
        met_k = PolyhedronMetrics(backend, n)
        st_k = zeros_device(backend, Int32, n)
        build_voronoi_cells!(
            ws_k, met_k, st_k, gx, gy, gz, domain;
            sdf = sdf,
            mirror_band = mirror_band,
            ambient_x = ax,
            ambient_y = ay,
            ambient_z = az,
            init_radius = init_radius,
            spatial_index = :lbvh,
            clipper_backend = :kokkos,
        )
        ws_j = PolyhedronWorkspace(backend, n)
        met_j = PolyhedronMetrics(backend, n)
        st_j = zeros_device(backend, Int32, n)
        build_voronoi_cells!(
            ws_j, met_j, st_j, gx, gy, gz, domain;
            sdf = sdf,
            mirror_band = mirror_band,
            ambient_x = ax,
            ambient_y = ay,
            ambient_z = az,
            init_radius = init_radius,
            spatial_index = :lbvh,
            clipper_backend = :julia,
        )
        @test all(==(Int32(0)), to_host(st_k))
        @test all(==(Int32(0)), to_host(st_j))
        @test maximum(abs.(to_host(met_k.volume) .- to_host(met_j.volume))) / vscale < 1.0e-13
        @test maximum(abs.(to_host(met_k.centroid_x) .- to_host(met_j.centroid_x))) < 1.0e-13
        @test maximum(abs.(to_host(met_k.centroid_y) .- to_host(met_j.centroid_y))) < 1.0e-13
        @test maximum(abs.(to_host(met_k.centroid_z) .- to_host(met_j.centroid_z))) < 1.0e-13
        @test maximum(abs.(to_host(met_k.surface_area) .- to_host(met_j.surface_area))) / max(maximum(to_host(met_j.surface_area)), 1.0e-30) < 1.0e-13
        @test to_host(met_k.n_active_faces) == to_host(met_j.n_active_faces)

        recip = check_face_reciprocity(ws_k, met_k)
        @test recip.unmatched == 0
        @test recip.max_rel_area_err < 1.0e-13
        @test recip.max_normal_err < 1.0e-13
    end

    return (
        vol = vol_k,
        cx = cx_k,
        cy = cy_k,
        cz = cz_k,
        n_faces = Int(mesh_k.graph.n_faces),
    )
end

@testset "M11 C++/Kokkos 3D Polyhedron Clipper Shim Unit Tests" begin
    @testset "Runtime availability, ABI struct sizes, and backend resolution" begin
        @test kokkos_clipper_available(CPU())
        if CUDA.functional()
            @test kokkos_clipper_available(CUDABackend())
        end

        @test sizeof(Typhoon.KokkosSDFPrimitive) == 120
        @test sizeof(Typhoon.KokkosPortalPlane) == 40
        @test sizeof(Typhoon.KokkosDomainDesc) == 104
        @test sizeof(Typhoon.KokkosLBVHView) == 152
        @test sizeof(Typhoon.KokkosCompactOut) == 216
        @test sizeof(Typhoon.KokkosWorkspaceOut) == 304

        for backend in m11_unit_backends()
            @test Typhoon.resolve_voronoi_clipper_backend(:auto, :lbvh, 64, 192, backend) === :kokkos
            @test Typhoon.resolve_voronoi_clipper_backend(:kokkos, :lbvh, 64, 192, backend) === :kokkos
            @test Typhoon.resolve_voronoi_clipper_backend(:julia, :lbvh, 64, 192, backend) === :julia
            @test Typhoon.resolve_voronoi_clipper_backend(:auto, :grid, 64, 192, backend) === :julia
            @test Typhoon.resolve_voronoi_clipper_backend(:auto, :lbvh, 80, 192, backend) === :julia
            @test Typhoon.resolve_voronoi_clipper_backend(:auto, :lbvh, 64, 256, backend) === :julia
            @test_throws ErrorException Typhoon.resolve_voronoi_clipper_backend(:kokkos, :grid, 64, 192, backend)
            @test_throws ErrorException Typhoon.resolve_voronoi_clipper_backend(:kokkos, :lbvh, 80, 192, backend)
            @test_throws ErrorException Typhoon.resolve_voronoi_clipper_backend(:kokkos, :lbvh, 64, 256, backend)
            @test_throws ErrorException Typhoon.resolve_voronoi_clipper_backend(:unknown, :lbvh, 64, 192, backend)
        end
    end

    cpu_ref = Dict{String, Any}()

    @testset "Exact parity across all domain/SDF/overflow paths ($(nameof(typeof(backend))))" for backend in m11_unit_backends()
        rng = MersenneTwister(11011)

        dom_per = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        xs_p = Float64[]; ys_p = Float64[]; zs_p = Float64[]
        nx = 6
        h = 1.0 / nx
        for k in 0:(nx - 1), j in 0:(nx - 1), i in 0:(nx - 1)
            push!(xs_p, mod((i + 0.5 + 0.25 * (rand(rng) - 0.5)) * h, 1.0))
            push!(ys_p, mod((j + 0.5 + 0.25 * (rand(rng) - 0.5)) * h, 1.0))
            push!(zs_p, mod((k + 0.5 + 0.25 * (rand(rng) - 0.5)) * h, 1.0))
        end
        res_per = verify_kokkos_vs_julia_parity(backend, xs_p, ys_p, zs_p, dom_per; face_capacity_override = 16)
        @test abs(sum(res_per.vol) - 1.0) < 1.0e-13

        mesh_ng_k = build_voronoi_compact(
            backend, to_device(backend, xs_p), to_device(backend, ys_p), to_device(backend, zs_p), dom_per;
            extract_graph = false, spatial_index = :lbvh, clipper_backend = :kokkos,
        )
        @test mesh_ng_k.graph.n_faces == 0
        @test maximum(abs.(to_host(mesh_ng_k.volume) .- res_per.vol)) < 1.0e-14

        gx_dev, gy_dev, gz_dev = to_device(backend, xs_p), to_device(backend, ys_p), to_device(backend, zs_p)
        @test_throws VoronoiCellCapacityError Typhoon.throw_voronoi_status_error(1, "test")
        @test_throws ErrorException Typhoon.throw_voronoi_status_error(3, "test")
        status_with_overflow = to_device(backend, Int32[0, 1, 0, 0, 2, 2, 0])
        reported = try
            Typhoon.check_voronoi_status_codes(status_with_overflow, "test"; cell_offset = 100)
            nothing
        catch err
            err
        end
        @test reported isa VoronoiCellCapacityError
        @test reported.status == 2
        @test reported.cell == 105
        @test occursin("Voronoi cell 105", sprint(showerror, reported))
        @test Typhoon.check_voronoi_status_codes(to_device(backend, zeros(Int32, 4)), "test") === nothing
        for extract in (false, true)
            mesh_overflow_retry = build_voronoi_compact(
                backend, gx_dev, gy_dev, gz_dev, dom_per;
                extract_graph = extract, spatial_index = :lbvh, clipper_backend = :kokkos,
                max_planes = 12, max_vertices = 40,
            )
            @test maximum(abs.(to_host(mesh_overflow_retry.volume) .- res_per.vol)) < 1.0e-13
            if extract
                @test mesh_overflow_retry.graph.n_faces == res_per.n_faces
            end
        end

        dom_box = closed_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        xs_reg = Float64[]; ys_reg = Float64[]; zs_reg = Float64[]
        for k in 0:3, j in 0:3, i in 0:3
            push!(xs_reg, (i + 0.5) / 4.0)
            push!(ys_reg, (j + 0.5) / 4.0)
            push!(zs_reg, (k + 0.5) / 4.0)
        end
        res_reg = verify_kokkos_vs_julia_parity(backend, xs_reg, ys_reg, zs_reg, dom_box)
        @test maximum(abs.(res_reg.vol .- (1.0 / 64.0))) < 1.0e-14

        dom_slab = extruded_slab_domain(0.0, 1.0, 0.0, 1.0, 0.0, 0.02; x_tag = FACE_PERIODIC, y_tag = FACE_PERIODIC)
        xs_sl = Float64[]; ys_sl = Float64[]; zs_sl = Float64[]
        for j in 0:7, i in 0:7
            push!(xs_sl, mod((i + 0.5 + 0.2 * (rand(rng) - 0.5)) / 8.0, 1.0))
            push!(ys_sl, mod((j + 0.5 + 0.2 * (rand(rng) - 0.5)) / 8.0, 1.0))
            push!(zs_sl, 0.01)
        end
        res_slab = verify_kokkos_vs_julia_parity(backend, xs_sl, ys_sl, zs_sl, dom_slab)
        @test abs(sum(res_slab.vol) - 0.02) < 1.0e-13

        portal = portal_plane_from_point_normal(0.75, 0.75, 0.0, 1.0, 1.0, 0.0, FACE_OPEN)
        dom_portal = DomainBounds(
            0.0, 1.0, 0.0, 1.0, 0.0, 1.0;
            tag_xmin = FACE_SOLID_WALL, tag_xmax = FACE_OPEN,
            tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_OPEN,
            tag_zmin = FACE_SOLID_WALL, tag_zmax = FACE_SOLID_WALL,
            extra_portals = (portal,),
        )
        ramp = plane_sdf_from_point_normal(0.25, 0.25, 0.0, -1.0, -1.0, 0.0)
        xs_pr = Float64[]; ys_pr = Float64[]; zs_pr = Float64[]
        for k in 0:5, j in 0:5, i in 0:5
            x = (i + 0.5 + 0.15 * (rand(rng) - 0.5)) / 6.0
            y = (j + 0.5 + 0.15 * (rand(rng) - 0.5)) / 6.0
            z = (k + 0.5 + 0.15 * (rand(rng) - 0.5)) / 6.0
            if point_inside_domain_and_sdf(dom_portal, ramp, x, y, z)
                push!(xs_pr, x); push!(ys_pr, y); push!(zs_pr, z)
            end
        end
        res_portal = verify_kokkos_vs_julia_parity(backend, xs_pr, ys_pr, zs_pr, dom_portal; sdf = ramp)

        dom_c = closed_box_domain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        sphere = SphereObstacleSDF(0.0, 0.0, 0.0, 0.35)
        xs_sph = Float64[]; ys_sph = Float64[]; zs_sph = Float64[]
        for k in 0:6, j in 0:6, i in 0:6
            x = -1.0 + (i + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 7.0)
            y = -1.0 + (j + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 7.0)
            z = -1.0 + (k + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 7.0)
            if point_inside_domain_and_sdf(dom_c, sphere, x, y, z)
                push!(xs_sph, x); push!(ys_sph, y); push!(zs_sph, z)
            end
        end
        res_sph = verify_kokkos_vs_julia_parity(backend, xs_sph, ys_sph, zs_sph, dom_c; sdf = sphere, mirror_band = 0.45)

        duct_sdf = CylinderDuctSDF(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.85)
        xs_d = Float64[]; ys_d = Float64[]; zs_d = Float64[]
        for k in 0:5, j in 0:5, i in 0:5
            x = -1.0 + (i + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 6.0)
            y = -1.0 + (j + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 6.0)
            z = -1.0 + (k + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 6.0)
            if point_inside_domain_and_sdf(dom_c, duct_sdf, x, y, z)
                push!(xs_d, x); push!(ys_d, y); push!(zs_d, z)
            end
        end
        res_duct = verify_kokkos_vs_julia_parity(backend, xs_d, ys_d, zs_d, dom_c; sdf = duct_sdf, mirror_band = 0.45)

        cyl_obs = CylinderObstacleSDF(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.30)
        xs_co = Float64[]; ys_co = Float64[]; zs_co = Float64[]
        for k in 0:5, j in 0:5, i in 0:5
            x = -1.0 + (i + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 6.0)
            y = -1.0 + (j + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 6.0)
            z = -1.0 + (k + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 6.0)
            if point_inside_domain_and_sdf(dom_c, cyl_obs, x, y, z)
                push!(xs_co, x); push!(ys_co, y); push!(zs_co, z)
            end
        end
        res_cyl = verify_kokkos_vs_julia_parity(backend, xs_co, ys_co, zs_co, dom_c; sdf = cyl_obs, mirror_band = 0.40)

        q_rot = quat_normalize(Quaternion64(0.85, 0.25, -0.35, 0.30))
        rb_cap = RigidBodySDF(CapsuleObstacleSDF(0.22, 0.18), 0.12, -0.08, 0.05, q_rot)
        comp_sdf = CompositeSDF((rb_cap, plane_sdf_from_point_normal(-0.85, -0.85, 0.0, -1.0, -1.0, 0.0)))
        xs_rb = Float64[]; ys_rb = Float64[]; zs_rb = Float64[]
        for k in 0:6, j in 0:6, i in 0:6
            x = -1.0 + (i + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 7.0)
            y = -1.0 + (j + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 7.0)
            z = -1.0 + (k + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 7.0)
            if point_inside_domain_and_sdf(dom_c, comp_sdf, x, y, z)
                push!(xs_rb, x); push!(ys_rb, y); push!(zs_rb, z)
            end
        end
        res_rb = verify_kokkos_vs_julia_parity(backend, xs_rb, ys_rb, zs_rb, dom_c; sdf = comp_sdf, mirror_band = 0.40)

        dom_st = extruded_slab_domain(-1.0, 1.0, -1.0, 1.0, 0.0, 0.04; x_tag = FACE_SOLID_WALL, y_tag = FACE_SOLID_WALL)
        stad = RigidBodySDF(StadiumObstacleSDF(0.20, 0.16), 0.05, -0.04, 0.0, quat_normalize(Quaternion64(cos(0.3), 0.0, 0.0, sin(0.3))))
        xs_st = Float64[]; ys_st = Float64[]; zs_st = Float64[]
        for j in 0:9, i in 0:9
            x = -1.0 + (i + 0.5 + 0.12 * (rand(rng) - 0.5)) * 0.2
            y = -1.0 + (j + 0.5 + 0.12 * (rand(rng) - 0.5)) * 0.2
            if point_inside_domain_and_sdf(dom_st, stad, x, y, 0.02)
                push!(xs_st, x); push!(ys_st, y); push!(zs_st, 0.02)
            end
        end
        res_st = verify_kokkos_vs_julia_parity(backend, xs_st, ys_st, zs_st, dom_st; sdf = stad, mirror_band = 0.35)

        q_plate = quat_normalize(Quaternion64(0.92, 0.18, 0.30, -0.16))
        rb_plate = RigidBodySDF(RoundedPlateObstacleSDF(0.30, 0.12, 0.06), -0.05, 0.07, -0.03, q_plate)
        xs_pl = Float64[]; ys_pl = Float64[]; zs_pl = Float64[]
        for k in 0:6, j in 0:6, i in 0:6
            x = -1.0 + (i + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 7.0)
            y = -1.0 + (j + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 7.0)
            z = -1.0 + (k + 0.5 + 0.15 * (rand(rng) - 0.5)) * (2.0 / 7.0)
            if point_inside_domain_and_sdf(dom_c, rb_plate, x, y, z)
                push!(xs_pl, x); push!(ys_pl, y); push!(zs_pl, z)
            end
        end
        res_pl = verify_kokkos_vs_julia_parity(backend, xs_pl, ys_pl, zs_pl, dom_c; sdf = rb_plate, mirror_band = 0.30)

        dom_ub = unbounded_domain()
        sphere_ub = SphereObstacleSDF(0.0, 0.0, 0.0, 0.4)
        cfg_ub = ActiveSetConfig(h0 = 0.12, growth_rate = 0.25, h_max = 0.4, collar_layers = 3)
        active_ub = bootstrap_active_collar(backend, sphere_ub, dom_ub, cfg_ub)
        update_virtual_ambient_sites!(active_ub, dom_ub, sphere_ub, cfg_ub)
        res_ub = verify_kokkos_vs_julia_parity(
            backend,
            to_host(active_ub.gen_x),
            to_host(active_ub.gen_y),
            to_host(active_ub.gen_z),
            dom_ub;
            sdf = sphere_ub,
            ambient_x_h = to_host(active_ub.amb_x),
            ambient_y_h = to_host(active_ub.amb_y),
            ambient_z_h = to_host(active_ub.amb_z),
            init_radius = 4.0,
        )

        if backend isa CPU
            cpu_ref["per"] = res_per
            cpu_ref["reg"] = res_reg
            cpu_ref["slab"] = res_slab
            cpu_ref["portal"] = res_portal
            cpu_ref["sph"] = res_sph
            cpu_ref["duct"] = res_duct
            cpu_ref["cyl"] = res_cyl
            cpu_ref["rb"] = res_rb
            cpu_ref["st"] = res_st
            cpu_ref["pl"] = res_pl
            cpu_ref["ub"] = res_ub
        else
            for (k, gres) in (
                ("per", res_per),
                ("reg", res_reg),
                ("slab", res_slab),
                ("portal", res_portal),
                ("sph", res_sph),
                ("duct", res_duct),
                ("cyl", res_cyl),
                ("rb", res_rb),
                ("st", res_st),
                ("pl", res_pl),
                ("ub", res_ub),
            )
                cref = cpu_ref[k]
                @test gres.n_faces == cref.n_faces
                @test maximum(abs.(gres.vol .- cref.vol)) / max(maximum(cref.vol), 1.0e-30) < 1.0e-13
                @test maximum(abs.(gres.cx .- cref.cx)) < 1.0e-13
                @test maximum(abs.(gres.cy .- cref.cy)) < 1.0e-13
                @test maximum(abs.(gres.cz .- cref.cz)) < 1.0e-13
            end
        end
    end
end
