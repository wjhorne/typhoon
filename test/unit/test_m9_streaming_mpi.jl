using Test
using CUDA
using HDF5
using KernelAbstractions
using LinearAlgebra
using MPI
using Typhoon

if !MPI.Initialized()
    MPI.Init()
end

function m9_unit_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function m9_make_jittered_box(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.14)
    lx, ly, lz = domain_lengths(domain)
    dx, dy, dz = lx / nx, ly / ny, lz / nz
    n = nx * ny * nz
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    idx = 0
    for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
        idx += 1
        gx[idx] = domain.xmin + (i + 0.5) * dx + jitter * dx * sin(1.3 * i + 2.1 * j + 0.9 * k + 0.2)
        gy[idx] = domain.ymin + (j + 0.5) * dy + jitter * dy * cos(1.9 * i - 1.1 * j + 1.7 * k + 0.5)
        gz[idx] = domain.zmin + (k + 0.5) * dz + jitter * dz * sin(0.7 * i + 2.5 * j - 1.3 * k + 0.8)
    end
    return gx, gy, gz
end

@testset "M9 Unit: Chunked Voronoi-to-CSR, Packed MPI Halos, Sub-Box Discovery & Distributed Init" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)

    dev_id = bind_mpi_gpu_device!(comm)
    if CUDA.functional()
        @test dev_id >= 0 && dev_id < CUDA.ndevices()
    else
        @test dev_id == -1
    end

    @test detect_cuda_aware_mpi() isa Bool

    for backend in m9_unit_backends()
        @testset "Chunked CompactVoronoiMesh exact parity on $(typeof(backend))" begin
            dom_p = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            gx_h, gy_h, gz_h = m9_make_jittered_box(6, 6, 6, dom_p; jitter = 0.14)
            n = length(gx_h)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)

            ws_ref = PolyhedronWorkspace(backend, n)
            m_ref = PolyhedronMetrics(backend, n)
            st_ref = zeros_device(backend, Int32, n)
            build_voronoi_cells!(ws_ref, m_ref, st_ref, gx, gy, gz, dom_p)
            g_ref = extract_face_graph(ws_ref, m_ref)

            compact = build_voronoi_compact(backend, gx, gy, gz, dom_p; chunk_size = 37)
            @test compact.n_cells == Int32(n)
            @test compact.graph.n_faces == g_ref.n_faces
            @test compact.graph.n_interior_faces == g_ref.n_interior_faces
            @test compact.graph.n_periodic_faces == g_ref.n_periodic_faces
            @test maximum(abs.(to_host(compact.volume) .- to_host(m_ref.volume))) < 1.0e-13
            @test maximum(abs.(to_host(compact.centroid_x) .- to_host(m_ref.centroid_x))) < 1.0e-13
            @test maximum(abs.(to_host(compact.centroid_y) .- to_host(m_ref.centroid_y))) < 1.0e-13
            @test maximum(abs.(to_host(compact.centroid_z) .- to_host(m_ref.centroid_z))) < 1.0e-13
            @test maximum(abs.(to_host(compact.graph.face_area) .- to_host(g_ref.face_area))) < 1.0e-13
            @test maximum(to_host(compute_csr_closure_residuals(compact.graph))) < 1.0e-12

            dom_s = closed_box_domain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            sphere = SphereObstacleSDF(0.0, 0.0, 0.0, 0.35)
            sx_h, sy_h, sz_h = m9_make_jittered_box(7, 7, 7, dom_s; jitter = 0.08)
            keep = [eval_sdf(sphere, sx_h[i], sy_h[i], sz_h[i])[1] > 0.06 for i in eachindex(sx_h)]
            sx = to_device(backend, sx_h[keep])
            sy = to_device(backend, sy_h[keep])
            sz = to_device(backend, sz_h[keep])
            ns = length(sx)

            ws_s = PolyhedronWorkspace(backend, ns)
            m_s = PolyhedronMetrics(backend, ns)
            st_s = zeros_device(backend, Int32, ns)
            build_voronoi_cells!(ws_s, m_s, st_s, sx, sy, sz, dom_s; sdf = sphere, mirror_band = 0.45)
            g_s = extract_face_graph(ws_s, m_s)

            compact_s = build_voronoi_compact(backend, sx, sy, sz, dom_s; sdf = sphere, mirror_band = 0.45, chunk_size = 53)
            @test compact_s.graph.n_faces == g_s.n_faces
            @test compact_s.graph.n_solid_wall_faces == g_s.n_solid_wall_faces
            @test maximum(abs.(to_host(compact_s.volume) .- to_host(m_s.volume))) < 1.0e-13
            @test maximum(to_host(compute_csr_closure_residuals(compact_s.graph))) < 1.0e-12
        end

        @testset "Moving Voronoi start_mesh caching exact parity on $(typeof(backend))" begin
            dom_p = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            gx_h, gy_h, gz_h = m9_make_jittered_box(6, 6, 6, dom_p; jitter = 0.12)
            n = length(gx_h)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)
            vx = to_device(backend, [0.4 * sin(2π * gy_h[i]) for i in 1:n])
            vy = to_device(backend, [-0.4 * sin(2π * gx_h[i]) for i in 1:n])
            vz = to_device(backend, [0.2 * cos(2π * gz_h[i]) for i in 1:n])

            step1 = build_moving_voronoi_step(gx, gy, gz, vx, vy, vz, 0.025, dom_p; chunk_size = 41)
            @test compute_gcl_residuals(step1).max_abs < 1.0e-13

            step2_full = build_moving_voronoi_step(
                step1.gen_x_end, step1.gen_y_end, step1.gen_z_end,
                vx, vy, vz, 0.025, dom_p;
                chunk_size = 41,
                compute_topology_stats = false,
            )
            step2_cached = build_moving_voronoi_step(
                step1.gen_x_end, step1.gen_y_end, step1.gen_z_end,
                vx, vy, vz, 0.025, dom_p;
                chunk_size = 41,
                vol_start_cached = step1.vol_end,
                compute_topology_stats = false,
            )
            @test compute_gcl_residuals(step2_cached).max_abs < 1.0e-13
            @test maximum(abs.(to_host(step2_cached.face_wn) .- to_host(step2_full.face_wn))) < 1.0e-13
            @test maximum(abs.(to_host(step2_cached.vol_end) .- to_host(step2_full.vol_end))) < 1.0e-14
        end

        @testset "Packed MPI Halos, Sub-Box Discovery, Compact Distributed Mesh & Init on $(typeof(backend))" begin
            dom = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            mesh_spec = MeshInitSpec(nx = 6, ny = 6, nz = 6, jitter = 0.12, seed = 77)
            sphere_none = EmptySDF()
            dpart = generate_bounded_lattice_points_distributed(dom, sphere_none, mesh_spec, comm)
            @test dpart.global_n_cells == Int64(216)
            @test MPI.Allreduce(length(dpart.x), MPI.SUM, comm) == 216
            if length(dpart.global_ids) > 0
                @test dpart.global_ids[1] == UInt64(dpart.owned_offset + 1)
                @test dpart.global_ids[end] == UInt64(dpart.owned_offset + length(dpart.global_ids))
            end

            dom_c = closed_box_domain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            sph = SphereObstacleSDF(0.0, 0.0, 0.0, 0.35)
            ms_c = MeshInitSpec(nx = 7, ny = 7, nz = 7, jitter = 0.0, seed = 11)
            xs_s, _, _ = Typhoon.generate_bounded_lattice_points(dom_c, sph, ms_c)
            dpart_c = generate_bounded_lattice_points_distributed(dom_c, sph, ms_c, comm)
            @test dpart_c.global_n_cells == Int64(length(xs_s))

            dmesh_compact = build_distributed_voronoi(
                backend, dpart.x, dpart.y, dpart.z, dpart.global_ids, dom, comm;
                chunk_size = 31,
                keep_polyhedra = false,
            )
            @test dmesh_compact.ws === nothing
            @test dmesh_compact.metrics === nothing
            @test abs(MPI.Allreduce(sum(to_host(dmesh_compact.volume)[1:Int(dmesh_compact.halo.n_owned)]), MPI.SUM, comm) - 1.0) < 1.0e-12

            dmesh_full = build_distributed_voronoi(
                backend, dpart.x, dpart.y, dpart.z, dpart.global_ids, dom, comm;
                keep_polyhedra = true,
            )
            no = Int(dmesh_compact.halo.n_owned)
            nt = Int(dmesh_compact.halo.n_total)
            @test dmesh_compact.graph.n_faces == dmesh_full.graph.n_faces
            if no > 0
                @test maximum(abs.(to_host(dmesh_compact.volume)[1:no] .- to_host(dmesh_full.volume)[1:no])) < 1.0e-13
                @test maximum(abs.(to_host(dmesh_compact.face_dist) .- to_host(dmesh_full.face_dist))) < 1.0e-13
            end

            halo = dmesh_compact.halo
            grads = PrimitiveGradients(backend, nt)
            for (k, field_arr) in enumerate((
                grads.drho_dx, grads.drho_dy, grads.drho_dz,
                grads.du_dx, grads.du_dy, grads.du_dz,
                grads.dv_dx, grads.dv_dy, grads.dv_dz,
                grads.dw_dx, grads.dw_dy, grads.dw_dz,
                grads.dp_dx, grads.dp_dy, grads.dp_dz,
                grads.dT_dx, grads.dT_dy, grads.dT_dz,
            ))
                if no > 0
                    copyto!(view(field_arr, 1:no), Float64.(halo.global_ids[1:no]) .+ 0.01 * k)
                end
            end

            exch_before = halo.buffers.n_exchanges
            exchange_gradient_halo!(grads, halo)
            if n_ranks > 1 && (!isempty(halo.send_ranks) || !isempty(halo.recv_ranks))
                @test halo.buffers.n_exchanges == exch_before + 1
            end
            reallocs_after_warmup = halo.buffers.n_reallocs
            exchange_gradient_halo!(grads, halo)
            @test halo.buffers.n_reallocs == reallocs_after_warmup

            for (k, field_arr) in enumerate((
                grads.drho_dx, grads.drho_dy, grads.drho_dz,
                grads.du_dx, grads.du_dy, grads.du_dz,
                grads.dv_dx, grads.dv_dy, grads.dv_dz,
                grads.dw_dx, grads.dw_dy, grads.dw_dz,
                grads.dp_dx, grads.dp_dy, grads.dp_dz,
                grads.dT_dx, grads.dT_dy, grads.dT_dz,
            ))
                expected = Float64.(halo.global_ids) .+ 0.01 * k
                @test maximum(abs.(to_host(field_arr) .- expected)) < 1.0e-12
            end

            ovx = [0.3 * sin(2π * dpart.y[i]) for i in 1:no]
            ovy = [-0.3 * sin(2π * dpart.x[i]) for i in 1:no]
            ovz = [0.15 * cos(2π * dpart.z[i]) for i in 1:no]
            m1 = build_distributed_moving_voronoi_step(
                backend, dpart.x, dpart.y, dpart.z, ovx, ovy, ovz, dpart.global_ids, 0.02, dom, comm;
                chunk_size = 31, keep_polyhedra = false, mesh_start_cached = dmesh_compact,
            )
            @test m1.pcg_result.converged
            @test m1.max_gcl_residual < 1.0e-12
            @test m1.mesh_mid.ws === nothing
            @test m1.mesh_end.ws === nothing

            if backend isa CPU
                eos = IdealGasEOS()
                st_vtk = EulerState(backend, Int(m1.mesh_end.halo.n_total))
                initialize_uniform_state!(st_vtk, eos, 1.0, 0.2, 0.0, 0.0, 1.0)
                vtk_path = joinpath("/tmp", "typhoon_m9_compact_nr$(n_ranks).vtkhdf")
                summary = write_vtkhdf_polyhedra_parallel(vtk_path, m1.mesh_end, st_vtk, eos, dom; time = 0.02)
                @test summary.n_cells == Int64(216)
                if rank == 0
                    HDF5.h5open(vtk_path, "r") do f
                        @test sum(read(f["VTKHDF/NumberOfCells"])) == 216
                    end
                    rm(vtk_path; force = true)
                end
                MPI.Barrier(comm)
            end
        end
    end
end
