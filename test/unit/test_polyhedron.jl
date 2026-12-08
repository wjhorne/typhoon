using Test
using CUDA
using Typhoon

struct PlaneCut
    nx::Float64
    ny::Float64
    nz::Float64
    d::Float64
    neighbor::Int32
    tag::UInt8
end

PlaneCut(nx, ny, nz, d; neighbor = Int32(0), tag = FACE_INTERIOR) =
    PlaneCut(Float64(nx), Float64(ny), Float64(nz), Float64(d), Int32(neighbor), UInt8(tag))

function run_polyhedron_batch(
    backend,
    half_extents::Vector{NTuple{3, Float64}},
    origins::Vector{NTuple{3, Float64}},
    cuts_per_cell::Vector{Vector{PlaneCut}},
)
    n_cells = length(half_extents)
    ws = PolyhedronWorkspace(backend, n_cells)
    metrics = PolyhedronMetrics(backend, n_cells)

    hx = to_device(backend, [e[1] for e in half_extents])
    hy = to_device(backend, [e[2] for e in half_extents])
    hz = to_device(backend, [e[3] for e in half_extents])
    gx = to_device(backend, [o[1] for o in origins])
    gy = to_device(backend, [o[2] for o in origins])
    gz = to_device(backend, [o[3] for o in origins])

    offsets = Vector{Int32}(undef, n_cells + 1)
    offsets[1] = Int32(1)
    total_cuts = 0
    for i in 1:n_cells
        total_cuts += length(cuts_per_cell[i])
        offsets[i + 1] = Int32(total_cuts + 1)
    end

    cut_nx = Vector{Float64}(undef, total_cuts)
    cut_ny = Vector{Float64}(undef, total_cuts)
    cut_nz = Vector{Float64}(undef, total_cuts)
    cut_d = Vector{Float64}(undef, total_cuts)
    cut_neighbor = Vector{Int32}(undef, total_cuts)
    cut_tag = Vector{UInt8}(undef, total_cuts)

    idx = 0
    for i in 1:n_cells
        for cut in cuts_per_cell[i]
            idx += 1
            cut_nx[idx] = cut.nx
            cut_ny[idx] = cut.ny
            cut_nz[idx] = cut.nz
            cut_d[idx] = cut.d
            cut_neighbor[idx] = cut.neighbor
            cut_tag[idx] = cut.tag
        end
    end

    status_codes = zeros_device(backend, Int32, n_cells)

    init_bounding_boxes!(ws, hx, hy, hz)
    clip_batch_planes!(
        ws,
        status_codes,
        to_device(backend, offsets),
        to_device(backend, cut_nx),
        to_device(backend, cut_ny),
        to_device(backend, cut_nz),
        to_device(backend, cut_d),
        to_device(backend, cut_neighbor),
        to_device(backend, cut_tag),
    )
    compute_polyhedron_metrics!(metrics, ws, gx, gy, gz)
    synchronize_backend(backend)

    return (
        status = to_host(status_codes),
        is_empty = to_host(ws.is_empty),
        n_planes = to_host(ws.n_planes),
        n_vertices = to_host(ws.n_vertices),
        volume = to_host(metrics.volume),
        cx = to_host(metrics.centroid_x),
        cy = to_host(metrics.centroid_y),
        cz = to_host(metrics.centroid_z),
        area = to_host(metrics.surface_area),
        err_x = to_host(metrics.closure_err_x),
        err_y = to_host(metrics.closure_err_y),
        err_z = to_host(metrics.closure_err_z),
        max_r2 = to_host(metrics.max_radius_sq),
        n_faces = to_host(metrics.n_active_faces),
        face_area = to_host(metrics.face_area),
        face_nx = to_host(metrics.face_nx),
        face_ny = to_host(metrics.face_ny),
        face_nz = to_host(metrics.face_nz),
        face_cx = to_host(metrics.face_cx),
        face_cy = to_host(metrics.face_cy),
        face_cz = to_host(metrics.face_cz),
        face_active = to_host(metrics.face_active),
    )
end

function build_canonical_test_cases()
    half_extents = NTuple{3, Float64}[]
    origins = NTuple{3, Float64}[]
    cuts = Vector{PlaneCut}[]

    push!(half_extents, (3.0, 3.0, 3.0))
    push!(origins, (0.0, 0.0, 0.0))
    push!(cuts, [
        PlaneCut(-1.0,  0.0,  0.0, -1.0),
        PlaneCut( 1.0,  0.0,  0.0, -2.0),
        PlaneCut( 0.0, -1.0,  0.0, -0.5),
        PlaneCut( 0.0,  1.0,  0.0, -1.5),
        PlaneCut( 0.0,  0.0, -1.0, -2.0),
        PlaneCut( 0.0,  0.0,  1.0, -1.0),
    ])

    push!(half_extents, (1.0, 1.0, 1.0))
    push!(origins, (0.0, 0.0, 0.0))
    push!(cuts, [
        PlaneCut( 1.0,  1.0,  1.0, -1.0),
        PlaneCut( 1.0, -1.0, -1.0, -1.0),
        PlaneCut(-1.0,  1.0, -1.0, -1.0),
        PlaneCut(-1.0, -1.0,  1.0, -1.0),
    ])

    push!(half_extents, (1.0, 1.0, 1.0))
    push!(origins, (0.0, 0.0, 0.0))
    octa_cuts = PlaneCut[]
    for sx in (-1.0, 1.0), sy in (-1.0, 1.0), sz in (-1.0, 1.0)
        push!(octa_cuts, PlaneCut(sx, sy, sz, -1.0))
    end
    push!(cuts, octa_cuts)

    push!(half_extents, (1.0, 1.0, 1.0))
    push!(origins, (0.0, 0.0, 0.0))
    bcc_cuts = PlaneCut[]
    for sx in (-1.0, 1.0), sy in (-1.0, 1.0), sz in (-1.0, 1.0)
        push!(bcc_cuts, PlaneCut(sx, sy, sz, -1.5))
    end
    push!(cuts, bcc_cuts)

    push!(half_extents, (1.0, 1.0, 1.0))
    push!(origins, (1.0e6, -2.0e6, 3.0e6))
    push!(cuts, [
        PlaneCut(-1.0,  0.0, 0.0, 0.25),
        PlaneCut( 0.0, -1.0, 0.0, 0.50),
    ])

    push!(half_extents, (2.0, 2.0, 2.0))
    push!(origins, (0.0, 0.0, 0.0))
    shrink_cuts = PlaneCut[]
    for step in 1:14
        bound = 2.0 - 1.5 * (step / 14.0)
        push!(shrink_cuts, PlaneCut(-1.0,  0.0,  0.0, -bound))
        push!(shrink_cuts, PlaneCut( 1.0,  0.0,  0.0, -bound))
        push!(shrink_cuts, PlaneCut( 0.0, -1.0,  0.0, -bound))
        push!(shrink_cuts, PlaneCut( 0.0,  1.0,  0.0, -bound))
        push!(shrink_cuts, PlaneCut( 0.0,  0.0, -1.0, -bound))
        push!(shrink_cuts, PlaneCut( 0.0,  0.0,  1.0, -bound))
    end
    push!(cuts, shrink_cuts)

    push!(half_extents, (1.0, 1.0, 1.0))
    push!(origins, (0.0, 0.0, 0.0))
    push!(cuts, [
        PlaneCut( 1.0, 0.0, 0.0, 0.5),
        PlaneCut(-1.0, 0.0, 0.0, 0.5),
    ])

    oblique_planes = [
        ( 0.37,  0.81, -0.45,  0.12),
        (-0.62,  0.29,  0.73, -0.18),
        ( 0.55, -0.68,  0.48,  0.09),
        (-0.24, -0.51, -0.82, -0.07),
    ]
    for mask in 0:15
        push!(half_extents, (1.0, 1.0, 1.0))
        push!(origins, (0.0, 0.0, 0.0))
        sub_cuts = PlaneCut[]
        for bit in 0:3
            nx, ny, nz, d = oblique_planes[bit + 1]
            sign = ((mask >> bit) & 1) == 0 ? 1.0 : -1.0
            push!(sub_cuts, PlaneCut(sign * nx, sign * ny, sign * nz, sign * d))
        end
        push!(cuts, sub_cuts)
    end

    return half_extents, origins, cuts
end

function verify_polyhedron_suite(backend)
    half_extents, origins, cuts = build_canonical_test_cases()
    res = run_polyhedron_batch(backend, half_extents, origins, cuts)

    @test all(res.status .== Int32(0))

    @testset "Off-center rectangular box" begin
        @test !res.is_empty[1]
        @test res.n_faces[1] == Int32(6)
        @test isapprox(res.volume[1], 18.0; atol = 1.0e-13, rtol = 1.0e-14)
        @test isapprox(res.area[1], 42.0; atol = 1.0e-13, rtol = 1.0e-14)
        @test isapprox(res.cx[1], 0.5; atol = 1.0e-14)
        @test isapprox(res.cy[1], 0.5; atol = 1.0e-14)
        @test isapprox(res.cz[1], -0.5; atol = 1.0e-14)
    end

    @testset "Regular tetrahedron" begin
        @test !res.is_empty[2]
        @test res.n_faces[2] == Int32(4)
        @test isapprox(res.volume[2], 8.0 / 3.0; atol = 1.0e-14, rtol = 1.0e-14)
        @test isapprox(res.area[2], 8.0 * sqrt(3.0); atol = 1.0e-14, rtol = 1.0e-14)
        @test isapprox(res.cx[2], 0.0; atol = 1.0e-14)
        @test isapprox(res.cy[2], 0.0; atol = 1.0e-14)
        @test isapprox(res.cz[2], 0.0; atol = 1.0e-14)
    end

    @testset "Regular octahedron with degree-4 vertices" begin
        @test !res.is_empty[3]
        @test res.n_faces[3] == Int32(8)
        @test isapprox(res.volume[3], 4.0 / 3.0; atol = 1.0e-14, rtol = 1.0e-14)
        @test isapprox(res.area[3], 4.0 * sqrt(3.0); atol = 1.0e-14, rtol = 1.0e-14)
        @test isapprox(res.cx[3], 0.0; atol = 1.0e-14)
        @test isapprox(res.cy[3], 0.0; atol = 1.0e-14)
        @test isapprox(res.cz[3], 0.0; atol = 1.0e-14)
    end

    @testset "Truncated octahedron BCC Voronoi cell" begin
        @test !res.is_empty[4]
        @test res.n_faces[4] == Int32(14)
        @test isapprox(res.volume[4], 4.0; atol = 1.0e-14, rtol = 1.0e-14)
        @test isapprox(res.area[4], 3.0 + 6.0 * sqrt(3.0); atol = 1.0e-14, rtol = 1.0e-14)
        @test isapprox(res.max_r2[4], 1.25; atol = 1.0e-14)
        @test isapprox(res.cx[4], 0.0; atol = 1.0e-14)
        @test isapprox(res.cy[4], 0.0; atol = 1.0e-14)
        @test isapprox(res.cz[4], 0.0; atol = 1.0e-14)
    end

    @testset "Shifted origin outside surviving cell" begin
        @test !res.is_empty[5]
        @test res.n_faces[5] == Int32(6)
        @test isapprox(res.volume[5], 0.75; atol = 1.0e-14, rtol = 1.0e-14)
        @test isapprox(res.area[5], 5.75; atol = 1.0e-14, rtol = 1.0e-14)
        @test isapprox(res.cx[5], 1.0e6 + 0.625; atol = 1.0e-9)
        @test isapprox(res.cy[5], -2.0e6 + 0.75; atol = 1.0e-9)
        @test isapprox(res.cz[5], 3.0e6; atol = 1.0e-9)
    end

    @testset "Plane compaction across >64 sequential cuts" begin
        @test !res.is_empty[6]
        @test res.n_faces[6] == Int32(6)
        @test isapprox(res.volume[6], 1.0; atol = 1.0e-14, rtol = 1.0e-14)
        @test isapprox(res.area[6], 6.0; atol = 1.0e-14, rtol = 1.0e-14)
    end

    @testset "Empty cell from contradictory half-spaces" begin
        @test res.is_empty[7]
        @test res.n_faces[7] == Int32(0)
        @test res.volume[7] == 0.0
        @test res.area[7] == 0.0
    end

    @testset "16-way oblique partition of unity and centroid" begin
        part_vol = sum(res.volume[8:23])
        part_mx = sum(res.volume[i] * res.cx[i] for i in 8:23)
        part_my = sum(res.volume[i] * res.cy[i] for i in 8:23)
        part_mz = sum(res.volume[i] * res.cz[i] for i in 8:23)
        @test isapprox(part_vol, 8.0; atol = 1.0e-13, rtol = 1.0e-14)
        @test abs(part_mx) < 1.0e-13
        @test abs(part_my) < 1.0e-13
        @test abs(part_mz) < 1.0e-13
    end

    @testset "Watertight face-area closure identity" begin
        for i in 1:length(half_extents)
            closure_norm = sqrt(res.err_x[i]^2 + res.err_y[i]^2 + res.err_z[i]^2)
            @test closure_norm <= 1.0e-13 * max(res.area[i], 1.0)
        end
    end

    return res
end

@testset "3D Convex Polyhedron Clipper & Exact Metrics" begin
    local cpu_res
    @testset "CPU backend" begin
        cpu_res = verify_polyhedron_suite(CPU())
    end

    active_backend = default_backend()
    if !(active_backend isa CPU)
        CUDA.allowscalar(false)
        local gpu_res
        @testset "GPU backend ($(typeof(active_backend)))" begin
            gpu_res = verify_polyhedron_suite(active_backend)
        end

        @testset "CPU vs GPU consistency" begin
            @test gpu_res.status == cpu_res.status
            @test gpu_res.is_empty == cpu_res.is_empty
            @test gpu_res.n_faces == cpu_res.n_faces
            @test maximum(abs.(gpu_res.volume .- cpu_res.volume)) < 1.0e-14
            @test maximum(abs.(gpu_res.area .- cpu_res.area)) < 1.0e-14
            @test maximum(abs.(gpu_res.cx .- cpu_res.cx)) < 1.0e-14
            @test maximum(abs.(gpu_res.cy .- cpu_res.cy)) < 1.0e-14
            @test maximum(abs.(gpu_res.cz .- cpu_res.cz)) < 1.0e-14
        end
    end
end
