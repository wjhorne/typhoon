using Test
using CUDA
using KernelAbstractions
using LinearAlgebra
using MPI
using Printf
using Typhoon

if !MPI.Initialized()
    MPI.Init()
end

function m9_cred_make_cloud(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.10)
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

@testset "M9 Credibility: 1M-Cell Moving 3D Voronoi GPU VRAM Gate & Multi-Rank Streaming" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)

    if n_ranks == 1 && CUDA.functional()
        CUDA.allowscalar(false)
        backend = CUDABackend()

        @testset "Gate 1: 1,000,000 Moving 3D Voronoi Cells on Single 16 GB GPU (< 8 GB VRAM, GCL < 1e-12)" begin
            domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            nx = 100
            n_cells = nx * nx * nx
            @test n_cells == 1_000_000

            gx_h, gy_h, gz_h = m9_cred_make_cloud(nx, nx, nx, domain; jitter = 0.10)
            vx_h = [0.25 * sin(2π * gy_h[i]) for i in 1:n_cells]
            vy_h = [-0.25 * sin(2π * gx_h[i]) for i in 1:n_cells]
            vz_h = [0.15 * cos(2π * gz_h[i]) for i in 1:n_cells]

            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)
            vx = to_device(backend, vx_h)
            vy = to_device(backend, vy_h)
            vz = to_device(backend, vz_h)

            GC.gc(true)
            CUDA.reclaim()
            free0, total_mem = CUDA.memory_info()
            used_before_gb = (total_mem - free0) / 1024^3

            t0 = time()
            step1 = build_moving_voronoi_step(
                gx, gy, gz, vx, vy, vz, 0.005, domain;
                chunk_size = 65536,
                compute_topology_stats = false,
                pcg_rtol = 1.0e-12,
                pcg_max_iters = 600,
            )
            CUDA.synchronize()
            t1 = time() - t0

            free1, _ = CUDA.memory_info()
            used_after_step1_gb = (total_mem - free1) / 1024^3
            gcl1 = compute_gcl_residuals(step1)
            vol_sum1 = Float64(sum(step1.vol_end))

            @test step1.pcg_result.converged
            @test abs(vol_sum1 - 1.0) < 1.0e-11
            @test gcl1.max_abs < 1.0e-12
            @test gcl1.max_rel < 1.0e-10
            @test used_after_step1_gb - used_before_gb < 8.0

            t2_start = time()
            step2 = build_moving_voronoi_step(
                step1.gen_x_end, step1.gen_y_end, step1.gen_z_end,
                vx, vy, vz, 0.005, domain;
                chunk_size = 65536,
                vol_start_cached = step1.vol_end,
                compute_topology_stats = false,
                pcg_rtol = 1.0e-12,
                pcg_max_iters = 600,
            )
            CUDA.synchronize()
            t2 = time() - t2_start

            free2, _ = CUDA.memory_info()
            used_after_step2_gb = (total_mem - free2) / 1024^3
            gcl2 = compute_gcl_residuals(step2)
            fs2 = verify_freestream_preservation(step2, 1.2, 0.5, -0.3, 0.2, 1.5)

            @test step2.pcg_result.converged
            @test gcl2.max_abs < 1.0e-12
            @test fs2.max_rel_err < 1.0e-11
            @test used_after_step2_gb - used_before_gb < 8.0

            @printf(
                "[M9 1M-cell GPU Gate] N=%d | step1(3 builds)=%.2fs | step2(2 builds cached)=%.2fs | PCG=%d it | GCL=%.2e | FS=%.2e | GPU mem: %.2f -> %.2f / %.2f GB (solver footprint %.2f GB)\n",
                n_cells, t1, t2, Int(step2.pcg_result.iterations), gcl2.max_abs, fs2.max_rel_err,
                used_before_gb, max(used_after_step1_gb, used_after_step2_gb), total_mem / 1024^3,
                max(used_after_step1_gb, used_after_step2_gb) - used_before_gb,
            )
        end
    end

    @testset "Gate 2: Distributed Chunked Streaming + Packed Halos + Cached Moving Chain (n_ranks=$n_ranks)" begin
        backends = Any[CPU()]
        if CUDA.functional()
            CUDA.allowscalar(false)
            push!(backends, CUDABackend())
        end

        for backend in backends
            if backend isa CUDABackend
                bind_mpi_gpu_device!(comm)
            end
            domain = periodic_box_domain(0.0, 2π, 0.0, 2π, 0.0, 2π)
            ms = MeshInitSpec(nx = 8, ny = 8, nz = 8, jitter = 0.08, seed = 42)
            dpart = generate_bounded_lattice_points_distributed(domain, EmptySDF(), ms, comm)
            no = length(dpart.x)

            mesh0 = build_distributed_voronoi(
                backend, dpart.x, dpart.y, dpart.z, dpart.global_ids, domain, comm;
                chunk_size = 64, keep_polyhedra = false,
            )
            @test mesh0.ws === nothing
            @test abs(MPI.Allreduce(sum(to_host(mesh0.volume)[1:no]), MPI.SUM, comm) - (2π)^3) / (2π)^3 < 1.0e-12

            ovx = [0.25 * sin(dpart.y[i]) for i in 1:no]
            ovy = [-0.25 * sin(dpart.x[i]) for i in 1:no]
            ovz = [0.15 * cos(dpart.z[i]) for i in 1:no]

            s1 = build_distributed_moving_voronoi_step(
                backend, dpart.x, dpart.y, dpart.z, ovx, ovy, ovz, dpart.global_ids, 0.05, domain, comm;
                chunk_size = 64, keep_polyhedra = false, mesh_start_cached = mesh0,
            )
            @test s1.pcg_result.converged
            @test s1.max_gcl_residual < 1.0e-12

            s2 = build_distributed_moving_voronoi_step(
                backend, s1.owned_x_end, s1.owned_y_end, s1.owned_z_end,
                ovx, ovy, ovz, dpart.global_ids, 0.05, domain, comm;
                chunk_size = 64, keep_polyhedra = false, mesh_start_cached = s1.mesh_end,
            )
            @test s2.pcg_result.converged
            @test s2.max_gcl_residual < 1.0e-12

            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0 / 400.0, Pr = 0.72)
            fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter(), turbulence = WALESGSModel())
            imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-11, pcg_atol = 1.0e-14, pcg_max_iters = 250)

            nt = Int(s2.mesh_mid.halo.n_total)
            st0 = EulerState(backend, nt)
            st1 = EulerState(backend, nt)
            initialize_uniform_state!(st0, eos, 1.1, 0.6, -0.4, 0.2, 2.5)

            res = advance_distributed_imex_step!(
                st1, st0, s2.mesh_mid, 0.05, imex_cfg;
                face_wn = s2.face_wn, vol_start = s2.vol_start, vol_end = s2.vol_end,
            )
            synchronize_backend(backend)
            @test res.pcg_result.converged
            rho_err = no > 0 ? maximum(abs.(to_host(st1.rho)[1:no] .- 1.1)) : 0.0
            @test MPI.Allreduce(rho_err, MPI.MAX, comm) < 1.0e-11
        end
    end
end
