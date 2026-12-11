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

function m12_cred_make_cloud(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.10)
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

@testset "M12 Credibility: Distributed GPU Aggregation AMG Scaling & Mesh-Independent Convergence" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)

    if n_ranks == 1 && CUDA.functional()
        CUDA.allowscalar(false)
        backend = CUDABackend()

        @testset "Gate 1: Mesh-Independent 3D Moving GCL Scaling (16^3 -> 100^3 = 1M Cells on GPU)" begin
            domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            iters_by_n = Tuple{Int, Int, Float64}[]

            for nx in (16, 32, 64, 100)
                n_cells = nx * nx * nx
                gx_h, gy_h, gz_h = m12_cred_make_cloud(nx, nx, nx, domain; jitter = 0.10)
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
                    pcg_max_iters = 100,
                    preconditioner = :amg,
                )
                CUDA.synchronize()
                t1 = time() - t0

                gcl1 = compute_gcl_residuals(step1)
                @test step1.pcg_result.converged
                @test step1.pcg_result.iterations <= 20
                @test gcl1.max_abs < 1.0e-12

                t2_start = time()
                step2 = build_moving_voronoi_step(
                    step1.gen_x_end, step1.gen_y_end, step1.gen_z_end,
                    vx, vy, vz, 0.005, domain;
                    chunk_size = 65536,
                    vol_start_cached = step1.vol_end,
                    compute_topology_stats = false,
                    pcg_rtol = 1.0e-12,
                    pcg_max_iters = 100,
                    preconditioner = :amg,
                )
                CUDA.synchronize()
                t2 = time() - t2_start

                free2, _ = CUDA.memory_info()
                used_after_gb = (total_mem - free2) / 1024^3
                gcl2 = compute_gcl_residuals(step2)
                fs2 = verify_freestream_preservation(step2, 1.2, 0.5, -0.3, 0.2, 1.5)

                @test step2.pcg_result.converged
                @test step2.pcg_result.iterations <= 20
                @test gcl2.max_abs < 1.0e-12
                @test fs2.max_rel_err < 1.0e-11
                @test used_after_gb - used_before_gb < 8.0

                push!(iters_by_n, (n_cells, Int(step2.pcg_result.iterations), t2))
                @printf(
                    "[M12 Gate 1 GCL AMG] N=%7d | step1=%.2fs | step2(cached)=%.2fs | AMG-PCG=%2d it | GCL=%.2e | FS=%.2e | VRAM=%.2f/%.2f GB\n",
                    n_cells, t1, t2, Int(step2.pcg_result.iterations), gcl2.max_abs, fs2.max_rel_err,
                    max(used_before_gb, used_after_gb), total_mem / 1024^3,
                )
            end

            @test iters_by_n[end][2] <= 20
        end

        @testset "Gate 2: Stiff Low-Mach (Ma=0.01, CFL_a>100) 3D TGV & 50:1 Graded 3D Sphere IMEX" begin
            domain = periodic_box_domain(0.0, 2π, 0.0, 2π, 0.0, 2π)
            nx = 32
            n_cells = nx^3
            gx_h, gy_h, gz_h = m12_cred_make_cloud(nx, nx, nx, domain; jitter = 0.08)
            gx = to_device(backend, gx_h)
            gy = to_device(backend, gy_h)
            gz = to_device(backend, gz_h)

            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0 / 1600.0, Pr = 0.72)
            fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter(), turbulence = WALESGSModel())

            ma = 0.01
            p_inf = 1.0 / (eos.gamma * ma * ma)
            rho0 = ones(Float64, n_cells)
            u0 = [sin(gx_h[i]) * cos(gy_h[i]) * cos(gz_h[i]) for i in 1:n_cells]
            v0 = [-cos(gx_h[i]) * sin(gy_h[i]) * cos(gz_h[i]) for i in 1:n_cells]
            w0 = zeros(Float64, n_cells)
            p0 = [p_inf + (1.0 / 16.0) * (cos(2.0 * gx_h[i]) + cos(2.0 * gy_h[i])) * (cos(2.0 * gz_h[i]) + 2.0) for i in 1:n_cells]

            st0 = EulerState(backend, n_cells)
            set_primitive_state!(
                st0, eos,
                to_device(backend, rho0), to_device(backend, u0),
                to_device(backend, v0), to_device(backend, w0), to_device(backend, p0),
            )
            dt_stiff = 0.25
            step_tgv = build_static_voronoi_step(gx, gy, gz, dt_stiff, domain)

            st_jac = EulerState(backend, n_cells)
            st_amg = EulerState(backend, n_cells)
            cfg_jac = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-11, pcg_atol = 1.0e-14, pcg_max_iters = 2000, preconditioner = :jacobi)
            cfg_amg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-11, pcg_atol = 1.0e-14, pcg_max_iters = 100, preconditioner = :amg)

            t_j0 = time()
            res_jac = advance_imex_step!(st_jac, st0, step_tgv, cfg_jac)
            CUDA.synchronize()
            t_jac = time() - t_j0

            t_a0 = time()
            res_amg = advance_imex_step!(st_amg, st0, step_tgv, cfg_amg)
            CUDA.synchronize()
            t_amg = time() - t_a0

            @test res_jac.pcg_result.converged
            @test res_amg.pcg_result.converged
            @test res_amg.max_cfl_a > 100.0
            @test res_amg.total_pcg_iters <= 20
            @test res_amg.total_pcg_iters < div(res_jac.total_pcg_iters, 3)

            tot0 = compute_conserved_totals(st0, step_tgv.vol_start)
            tot1 = compute_conserved_totals(st_amg, step_tgv.vol_end)
            @test abs(tot1.mass - tot0.mass) / abs(tot0.mass) < 1.0e-13
            @test abs(tot1.energy - tot0.energy) / abs(tot0.energy) < 1.0e-13
            @test maximum(abs.(to_host(st_amg.rho) .- to_host(st_jac.rho))) < 1.0e-10

            @printf(
                "[M12 Gate 2a TGV Ma=0.01] N=%d | CFL_a=%.1f | Jacobi=%d it (%.3fs) | AMG=%d it (%.3fs)\n",
                n_cells, res_amg.max_cfl_a, Int(res_jac.total_pcg_iters), t_jac, Int(res_amg.total_pcg_iters), t_amg,
            )

            sph = SphereObstacleSDF(0.0, 0.0, 0.0, 0.25)
            udom = unbounded_domain()
            acfg = ActiveSetConfig(
                h0 = 0.035,
                growth_rate = 1.35,
                h_max = 1.75,
                collar_layers = 8,
                far_coarsen_factor = 4.0,
            )
            active = bootstrap_active_collar(backend, sph, udom, acfg)
            n_act = length(active.gen_x)
            st_act = EulerState(backend, n_act)
            initialize_uniform_state!(st_act, eos, 1.0, 0.05, 0.0, 0.0, p_inf)
            vx_a = zeros_device(backend, Float64, n_act)
            vy_a = zeros_device(backend, Float64, n_act)
            vz_a = zeros_device(backend, Float64, n_act)
            sph_end = SphereObstacleSDF(0.005, 0.0, 0.0, 0.25)

            step_act = build_active_moving_step(
                active, vx_a, vy_a, vz_a, 0.1, udom;
                sdf_start = sph, sdf_end = sph_end,
                pcg_rtol = 1.0e-12, pcg_max_iters = 100, preconditioner = :amg,
            )
            @test step_act.pcg_result.converged
            @test step_act.pcg_result.iterations <= 22
            @test compute_gcl_residuals(step_act).max_abs < 1.0e-12

            st_act_next = EulerState(backend, n_act)
            fv_open = ExplicitFVConfig(
                eos = eos,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(1.0, 0.05, 0.0, 0.0, p_inf),
                wall_bc = SlipAdiabaticWallBC(),
            )
            imex_open = IMEXConfig(fv_open; pcg_rtol = 1.0e-10, pcg_max_iters = 100, preconditioner = :amg)
            res_act = advance_imex_step!(st_act_next, st_act, step_act, imex_open)
            @test res_act.pcg_result.converged
            @test res_act.max_cfl_a > 20.0
            @test res_act.total_pcg_iters <= 22

            @printf(
                "[M12 Gate 2b 50:1 Graded Sphere Active-Set] N=%d | GCL-AMG=%d it | IMEX-AMG=%d it (CFL_a=%.1f)\n",
                n_act, Int(step_act.pcg_result.iterations), Int(res_act.total_pcg_iters), res_act.max_cfl_a,
            )
        end
    end

    @testset "Gate 3: Distributed MPI AMG Moving GCL & Stiff IMEX Parity (n_ranks=$n_ranks)" begin
        backends = Any[CPU()]
        if CUDA.functional()
            CUDA.allowscalar(false)
            push!(backends, CUDABackend())
        end

        domain = periodic_box_domain(0.0, 2π, 0.0, 2π, 0.0, 2π)
        ms = MeshInitSpec(nx = 16, ny = 16, nz = 16, jitter = 0.08, seed = 42)
        dpart = generate_bounded_lattice_points_distributed(domain, EmptySDF(), ms, comm)
        no = length(dpart.x)

        for backend in backends
            if backend isa CUDABackend
                bind_mpi_gpu_device!(comm)
            end
            ovx = [0.25 * sin(dpart.y[i]) for i in 1:no]
            ovy = [-0.25 * sin(dpart.x[i]) for i in 1:no]
            ovz = [0.15 * cos(dpart.z[i]) for i in 1:no]

            amg_dist_cfg = AMGConfig(agglomerate_threshold = 256, coarse_direct_threshold = 64)

            dstep_jac = build_distributed_moving_voronoi_step(
                backend, dpart.x, dpart.y, dpart.z, ovx, ovy, ovz, dpart.global_ids, 0.04, domain, comm;
                pcg_rtol = 1.0e-12, preconditioner = :jacobi,
            )
            dstep_amg = build_distributed_moving_voronoi_step(
                backend, dpart.x, dpart.y, dpart.z, ovx, ovy, ovz, dpart.global_ids, 0.04, domain, comm;
                pcg_rtol = 1.0e-12, preconditioner = :amg, amg_config = amg_dist_cfg,
            )
            @test dstep_jac.pcg_result.converged
            @test dstep_amg.pcg_result.converged
            @test dstep_amg.pcg_result.iterations <= 20
            @test dstep_amg.max_gcl_residual < 1.0e-12

            sv_err = maximum(abs.(to_host(dstep_amg.face_swept_vol) .- to_host(dstep_jac.face_swept_vol)))
            @test MPI.Allreduce(sv_err, MPI.MAX, comm) < 1.0e-10

            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0 / 800.0, Pr = 0.72)
            fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter(), turbulence = WALESGSModel())
            ma = 0.02
            p_inf = 1.0 / (eos.gamma * ma * ma)

            mesh = dstep_amg.mesh_mid
            nt = Int(mesh.halo.n_total)
            gx_h = to_host(mesh.gen_x)
            gy_h = to_host(mesh.gen_y)
            gz_h = to_host(mesh.gen_z)

            st0 = EulerState(backend, nt)
            rho0 = ones(Float64, nt)
            u0 = [sin(gx_h[i]) * cos(gy_h[i]) * cos(gz_h[i]) for i in 1:nt]
            v0 = [-cos(gx_h[i]) * sin(gy_h[i]) * cos(gz_h[i]) for i in 1:nt]
            w0 = zeros(Float64, nt)
            p0 = [p_inf + 0.05 * (cos(2.0 * gx_h[i]) + cos(2.0 * gy_h[i])) for i in 1:nt]
            set_primitive_state!(
                st0, eos,
                to_device(backend, rho0), to_device(backend, u0),
                to_device(backend, v0), to_device(backend, w0), to_device(backend, p0),
            )
            exchange_state_halo!(st0, mesh.halo)

            dt_stiff = 0.25
            st_jac = EulerState(backend, nt)
            st_amg = EulerState(backend, nt)
            cfg_jac = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-11, pcg_atol = 1.0e-14, pcg_max_iters = 1000, preconditioner = :jacobi)
            cfg_amg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-11, pcg_atol = 1.0e-14, pcg_max_iters = 100, preconditioner = :amg, amg_config = amg_dist_cfg)

            res_j = advance_distributed_imex_step!(
                st_jac, st0, mesh, dt_stiff, cfg_jac;
                face_wn = dstep_amg.face_wn, vol_start = dstep_amg.vol_start, vol_end = dstep_amg.vol_end,
            )
            res_a = advance_distributed_imex_step!(
                st_amg, st0, mesh, dt_stiff, cfg_amg;
                face_wn = dstep_amg.face_wn, vol_start = dstep_amg.vol_start, vol_end = dstep_amg.vol_end,
            )
            @test res_j.pcg_result.converged
            @test res_a.pcg_result.converged
            @test res_a.max_cfl_a > 30.0
            @test res_a.total_pcg_iters <= 20

            rho_diff = no > 0 ? maximum(abs.(to_host(st_amg.rho)[1:no] .- to_host(st_jac.rho)[1:no])) : 0.0
            @test MPI.Allreduce(rho_diff, MPI.MAX, comm) < 1.0e-10

            tot0 = compute_distributed_conserved_totals(st0, dstep_amg.vol_start, no, comm)
            tot1 = compute_distributed_conserved_totals(st_amg, dstep_amg.vol_end, no, comm)
            @test abs(tot1.mass - tot0.mass) / abs(tot0.mass) < 1.0e-13
            @test abs(tot1.energy - tot0.energy) / abs(tot0.energy) < 1.0e-13
        end
    end
end
