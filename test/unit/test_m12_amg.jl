using Test
using CUDA
using KernelAbstractions
using LinearAlgebra
using MPI
using Typhoon

if !MPI.Initialized()
    MPI.Init()
end

function m12_make_jittered_box(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.12)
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

function m12_build_graph_laplacian_weights(graph::FaceGraph; open_diag_weight::Float64 = 0.0)
    nf = Int(graph.n_faces)
    nc = Int(graph.n_cells)
    fo = to_host(graph.face_owner)
    fn = to_host(graph.face_neighbor)
    ft = to_host(graph.face_tag)
    fa = to_host(graph.face_area)

    w_h = zeros(Float64, nf)
    diag_h = zeros(Float64, nc)
    @inbounds for f in 1:nf
        tag = ft[f]
        if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && fn[f] > 0 && fo[f] != fn[f] && fa[f] > 0.0
            wf = fa[f] * (1.0 + 0.15 * sin(0.37 * f))
            w_h[f] = wf
            diag_h[fo[f]] += wf
            diag_h[fn[f]] += wf
        elseif tag == FACE_OPEN && open_diag_weight > 0.0 && fa[f] > 0.0
            wf = open_diag_weight * fa[f]
            w_h[f] = wf
            diag_h[fo[f]] += wf
        end
    end
    return w_h, diag_h
end

@testset "M12 Unit: Pure-Julia GPU Aggregation AMG & Fused Flexible PCG" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)

    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end

    if n_ranks == 1
        @testset "1. AMGConfig & TOML solver.preconditioner validation" begin
            cfg = AMGConfig()
            @test cfg.cycle == :kcycle
            @test cfg.smoother == :chebyshev
            @test cfg.aggr_passes == Int32(2)
            @test_throws ArgumentError AMGConfig(cycle = :invalid)
            @test_throws ArgumentError AMGConfig(smoother = :gauss_seidel)
            @test_throws ArgumentError AMGConfig(aggr_passes = 4)

            @test resolve_preconditioner_choice(:jacobi, 1_000_000) == :jacobi
            @test resolve_preconditioner_choice(:amg, 64) == :amg
            @test resolve_preconditioner_choice(:auto, 512; is_imex = false) == :jacobi
            @test resolve_preconditioner_choice(:auto, 4096; is_imex = false) == :amg
            @test resolve_preconditioner_choice(:auto, 8192; is_imex = true, max_theta = 0.0, max_cfl_a = 50.0) == :jacobi
            @test resolve_preconditioner_choice(:auto, 4096; is_imex = true, max_theta = 0.8, max_cfl_a = 1.5) == :jacobi
            @test resolve_preconditioner_choice(:auto, 4096; is_imex = true, max_theta = 0.8, max_cfl_a = 10.0) == :amg
            @test_throws ArgumentError resolve_preconditioner_choice(:hypre, 100)

            toml_amg = """
            [simulation]
            name = "m12_prec_test"
            max_steps = 1
            [domain]
            type = "periodic_box"
            [solver]
            scheme = "imex"
            preconditioner = "amg"
            """
            c_amg = parse_case_toml(toml_amg)
            @test c_amg.solver.preconditioner == :amg

            toml_jac = replace(toml_amg, "preconditioner = \"amg\"" => "preconditioner = \"jacobi\"")
            @test parse_case_toml(toml_jac).solver.preconditioner == :jacobi

            toml_bad = replace(toml_amg, "preconditioner = \"amg\"" => "preconditioner = \"boomeramg\"")
            @test_throws ArgumentError parse_case_toml(toml_bad)
        end

        @testset "2. Galerkin P^T A P exactness, M-matrix, nullspace & CPU==GPU determinism" begin
            domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            gx_h, gy_h, gz_h = m12_make_jittered_box(8, 8, 8, domain)
            mesh_cpu = build_voronoi_compact(CPU(), gx_h, gy_h, gz_h, domain)
            w_h, diag_h = m12_build_graph_laplacian_weights(mesh_cpu.graph)
            nc = Int(mesh_cpu.graph.n_cells)

            cpu_agg_ids = nothing
            for backend in backends
                mesh = backend isa CPU ? mesh_cpu : build_voronoi_compact(
                    backend, to_device(backend, gx_h), to_device(backend, gy_h), to_device(backend, gz_h), domain
                )
                w_d = to_device(backend, w_h)
                diag_d = to_device(backend, diag_h)
                cfg = AMGConfig(aggr_passes = 2, coarse_direct_threshold = 32)

                mat0 = build_amg_level0_from_graph(mesh.graph, w_d, diag_d; config = cfg)
                amg = build_amg_hierarchy(mat0; config = cfg, zero_mean = true)

                @test length(amg.levels) >= 2
                @test (amg.coarse_direct !== nothing) || (amg.cpu_tail !== nothing && amg.cpu_tail.local_amg.coarse_direct !== nothing)

                lvl1 = amg.levels[1]
                lvl2 = amg.levels[2]
                prolong = lvl1.prolong
                @test prolong !== nothing

                agg_h = to_host(prolong.agg_id)
                if cpu_agg_ids === nothing
                    cpu_agg_ids = agg_h
                else
                    @test agg_h == cpu_agg_ids
                end

                n_c = Int(prolong.n_coarse_owned)
                @test n_c < div(nc, 2)
                @test n_c > 0

                xc_h = [sin(0.7 * I) + 0.3 * cos(1.9 * I) for I in 1:n_c]
                xf_h = [agg_h[i] > 0 ? xc_h[agg_h[i]] : 0.0 for i in 1:nc]
                xc_d = to_device(backend, xc_h)
                xf_d = to_device(backend, xf_h)

                yf_d = zeros_device(backend, Float64, nc)
                yc_d = zeros_device(backend, Float64, n_c)
                apply_amg_matrix!(yf_d, xf_d, lvl1.mat)
                apply_amg_matrix!(yc_d, xc_d, lvl2.mat)

                yf_h = to_host(yf_d)
                yc_h = to_host(yc_d)
                pt_a_p_x = zeros(Float64, n_c)
                for i in 1:nc
                    a = agg_h[i]
                    if a > 0
                        pt_a_p_x[a] += yf_h[i]
                    end
                end
                @test maximum(abs.(yc_h .- pt_a_p_x)) < 1.0e-12 * max(1.0, maximum(abs.(yc_h)))

                ones_c = to_device(backend, ones(Float64, n_c))
                null_c = zeros_device(backend, Float64, n_c)
                apply_amg_matrix!(null_c, ones_c, lvl2.mat)
                @test maximum(abs.(to_host(null_c))) < 1.0e-12
                @test all(>=(0.0), to_host(lvl2.mat.edge_weight))
                @test all(<=(1.0e-13), to_host(lvl2.mat.diag_excess))

                for ap in (1, 3)
                    cfg_p = AMGConfig(aggr_passes = ap, coarse_direct_threshold = 32)
                    amg_p = build_amg_hierarchy(mesh.graph, w_d, diag_d; config = cfg_p, zero_mean = true)
                    @test length(amg_p.levels) >= 2
                    free_amg_hierarchy!(amg_p)
                end

                free_amg_hierarchy!(amg)
            end
        end

        @testset "3. Singular zero-mean & SPD Helmholtz AMG-PCG parity (K-cycle, V-cycle, shock-mask, disconnected)" begin
            domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            gx_h, gy_h, gz_h = m12_make_jittered_box(16, 16, 16, domain)
            nc = length(gx_h)

            for backend in backends
                mesh = build_voronoi_compact(
                    backend, to_device(backend, gx_h), to_device(backend, gy_h), to_device(backend, gz_h), domain
                )
                w_h, diag_h = m12_build_graph_laplacian_weights(mesh.graph)
                w_d = to_device(backend, w_h)
                diag_d = to_device(backend, diag_h)

                b_h = [sin(2π * gx_h[i]) * cos(2π * gy_h[i]) + 0.5 * sin(4π * gz_h[i]) for i in 1:nc]
                b_h .-= sum(b_h) / nc
                b_d = to_device(backend, b_h)

                mat_sing = build_amg_level0_from_graph(mesh.graph, w_d, diag_d)
                apply_sing! = (y, v) -> apply_amg_matrix!(y, v, mat_sing)

                x_jac = zeros_device(backend, Float64, nc)
                ws = PCGWorkspace(backend, nc)
                res_jac = solve_pcg!(x_jac, apply_sing!, b_d, diag_d, ws; rtol = 1.0e-12, zero_mean = true, max_iters = 500)
                @test res_jac.converged

                for (cyc, sm) in ((:kcycle, :chebyshev), (:kcycle, :jacobi), (:vcycle, :chebyshev))
                    cfg = AMGConfig(cycle = cyc, smoother = sm)
                    amg = build_amg_hierarchy(mesh.graph, w_d, diag_d; config = cfg, zero_mean = true)
                    x_amg = zeros_device(backend, Float64, nc)
                    res_amg = solve_pcg!(
                        x_amg,
                        apply_sing!,
                        b_d,
                        diag_d,
                        ws;
                        rtol = 1.0e-12,
                        zero_mean = true,
                        max_iters = 100,
                        preconditioner = amg,
                        flexible = (cyc == :kcycle),
                    )
                    @test res_amg.converged
                    if cyc == :kcycle && sm == :chebyshev
                        @test res_amg.iterations <= 20
                        @test res_amg.iterations < res_jac.iterations
                    end
                    err = maximum(abs.(to_host(x_amg) .- to_host(x_jac))) / max(1.0, maximum(abs.(to_host(x_jac))))
                    @test err < 1.0e-10
                    free_amg_hierarchy!(amg)
                end

                mass_shift = 1.0e-4 .* ones(Float64, nc)
                w_shock_h = copy(w_h)
                fo = to_host(mesh.graph.face_owner)
                for f in eachindex(w_shock_h)
                    if gx_h[fo[f]] > 0.75
                        w_shock_h[f] = 0.0
                    end
                end
                diag_spd_h = copy(mass_shift)
                fn = to_host(mesh.graph.face_neighbor)
                ft = to_host(mesh.graph.face_tag)
                for f in eachindex(w_shock_h)
                    if (ft[f] == FACE_INTERIOR || ft[f] == FACE_PERIODIC) && fn[f] > 0 && fo[f] != fn[f] && w_shock_h[f] > 0.0
                        diag_spd_h[fo[f]] += w_shock_h[f]
                        diag_spd_h[fn[f]] += w_shock_h[f]
                    end
                end
                w_spd_d = to_device(backend, w_shock_h)
                diag_spd_d = to_device(backend, diag_spd_h)
                mat_spd = build_amg_level0_from_graph(mesh.graph, w_spd_d, diag_spd_d)
                apply_spd! = (y, v) -> apply_amg_matrix!(y, v, mat_spd)

                amg_spd = build_amg_hierarchy(mesh.graph, w_spd_d, diag_spd_d; zero_mean = false)
                x_spd_jac = zeros_device(backend, Float64, nc)
                x_spd_amg = zeros_device(backend, Float64, nc)
                r_j = solve_pcg!(x_spd_jac, apply_spd!, b_d, diag_spd_d, ws; rtol = 1.0e-12, zero_mean = false, max_iters = 500)
                r_a = solve_pcg!(
                    x_spd_amg, apply_spd!, b_d, diag_spd_d, ws;
                    rtol = 1.0e-12, zero_mean = false, max_iters = 100,
                    preconditioner = amg_spd, flexible = true,
                )
                @test r_j.converged
                @test r_a.converged
                @test r_a.iterations <= 20
                err_spd = maximum(abs.(to_host(x_spd_amg) .- to_host(x_spd_jac))) / max(1.0, maximum(abs.(to_host(x_spd_jac))))
                @test err_spd < 1.0e-10

                free_amg_hierarchy!(amg_spd)

                w_diag_h = fill(1.0e-6, length(w_h))
                diag_dom_h = ones(Float64, nc)
                for f in eachindex(w_diag_h)
                    if (ft[f] == FACE_INTERIOR || ft[f] == FACE_PERIODIC) && fn[f] > 0 && fo[f] != fn[f]
                        diag_dom_h[fo[f]] += w_diag_h[f]
                        diag_dom_h[fn[f]] += w_diag_h[f]
                    end
                end
                w_diag_d = to_device(backend, w_diag_h)
                diag_dom_d = to_device(backend, diag_dom_h)
                mat_diag = build_amg_level0_from_graph(mesh.graph, w_diag_d, diag_dom_d)
                apply_diag! = (y, v) -> apply_amg_matrix!(y, v, mat_diag)
                amg_diag_cfg = AMGConfig(coarse_direct_threshold = 64, cpu_coarse_threshold = 128)
                amg_diag = build_amg_hierarchy(mesh.graph, w_diag_d, diag_dom_d; zero_mean = false, config = amg_diag_cfg)
                @test length(amg_diag.levels) == 1
                @test amg_diag.coarse_direct === nothing
                @test amg_diag.cpu_tail === nothing
                x_diag_amg = zeros_device(backend, Float64, nc)
                r_diag = solve_pcg!(
                    x_diag_amg, apply_diag!, b_d, diag_dom_d, ws;
                    rtol = 1.0e-12, zero_mean = false, max_iters = 20,
                    preconditioner = amg_diag, flexible = true,
                )
                @test r_diag.converged
                @test r_diag.iterations <= 3
                err_diag = maximum(abs.(to_host(x_diag_amg) .- to_host(b_d))) / max(1.0, maximum(abs.(to_host(b_d))))
                @test err_diag < 1.0e-4
                free_amg_hierarchy!(amg_diag)

                free_pcg_workspace!(ws)
            end
        end

        @testset "4. Moving-Voronoi GCL & Stiff IMEX preconditioner=:amg vs :jacobi parity" begin
            domain = periodic_box_domain(0.0, 2π, 0.0, 2π, 0.0, 2π)
            gx_h, gy_h, gz_h = m12_make_jittered_box(12, 12, 12, domain; jitter = 0.10)
            nc = length(gx_h)
            vx_h = [0.25 * sin(gy_h[i]) for i in 1:nc]
            vy_h = [-0.25 * sin(gx_h[i]) for i in 1:nc]
            vz_h = [0.15 * cos(gz_h[i]) for i in 1:nc]

            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0e-3, Pr = 0.72)
            fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter())

            for backend in backends
                gx = to_device(backend, gx_h)
                gy = to_device(backend, gy_h)
                gz = to_device(backend, gz_h)
                vx = to_device(backend, vx_h)
                vy = to_device(backend, vy_h)
                vz = to_device(backend, vz_h)

                step_jac = build_moving_voronoi_step(
                    gx, gy, gz, vx, vy, vz, 0.04, domain;
                    pcg_rtol = 1.0e-13, preconditioner = :jacobi,
                )
                step_amg = build_moving_voronoi_step(
                    gx, gy, gz, vx, vy, vz, 0.04, domain;
                    pcg_rtol = 1.0e-13, preconditioner = :amg,
                )
                @test step_jac.pcg_result.converged
                @test step_amg.pcg_result.converged
                @test step_amg.pcg_result.iterations <= 16
                @test step_amg.pcg_result.iterations < step_jac.pcg_result.iterations
                @test compute_gcl_residuals(step_amg).max_abs < 1.0e-12
                @test maximum(abs.(to_host(step_amg.face_swept_vol) .- to_host(step_jac.face_swept_vol))) < 1.0e-11

                st0 = EulerState(backend, nc)
                rho0 = [1.0 + 0.02 * sin(gx_h[i]) * cos(gy_h[i]) for i in 1:nc]
                u0 = [0.1 * sin(gx_h[i]) * cos(gy_h[i]) * cos(gz_h[i]) for i in 1:nc]
                v0 = [-0.1 * cos(gx_h[i]) * sin(gy_h[i]) * cos(gz_h[i]) for i in 1:nc]
                w0 = zeros(Float64, nc)
                p0 = [100.0 + 0.05 * (cos(2.0 * gx_h[i]) + cos(2.0 * gy_h[i])) for i in 1:nc]
                set_primitive_state!(
                    st0, eos,
                    to_device(backend, rho0), to_device(backend, u0),
                    to_device(backend, v0), to_device(backend, w0), to_device(backend, p0),
                )

                st_jac = EulerState(backend, nc)
                st_amg = EulerState(backend, nc)
                dt_stiff = 0.5
                step_static = build_static_voronoi_step(gx, gy, gz, dt_stiff, domain)

                cfg_jac = IMEXConfig(fv_cfg; picard_iters = 1, pcg_rtol = 1.0e-12, pcg_max_iters = 500, preconditioner = :jacobi)
                cfg_amg = IMEXConfig(fv_cfg; picard_iters = 1, pcg_rtol = 1.0e-12, pcg_max_iters = 200, preconditioner = :amg)

                res_j = advance_imex_step!(st_jac, st0, step_static, cfg_jac)
                res_a = advance_imex_step!(st_amg, st0, step_static, cfg_amg)
                @test res_j.pcg_result.converged
                @test res_a.pcg_result.converged
                @test res_a.max_cfl_a > 10.0
                @test res_a.total_pcg_iters < res_j.total_pcg_iters
                @test maximum(abs.(to_host(st_amg.rho) .- to_host(st_jac.rho))) < 1.0e-10
                @test maximum(abs.(to_host(st_amg.rhoE) .- to_host(st_jac.rhoE))) < 1.0e-9
            end
        end
    end

    @testset "5. Distributed MPI AMG multi-level coarse halos & agglomeration (n_ranks=$n_ranks)" begin
        domain = periodic_box_domain(0.0, 2π, 0.0, 2π, 0.0, 2π)
        ms = MeshInitSpec(nx = 12, ny = 12, nz = 12, jitter = 0.08, seed = 42)
        dpart = generate_bounded_lattice_points_distributed(domain, EmptySDF(), ms, comm)
        no = length(dpart.x)

        for backend in backends
            if backend isa CUDABackend
                bind_mpi_gpu_device!(comm)
            end
            ovx = [0.2 * sin(dpart.y[i]) for i in 1:no]
            ovy = [-0.2 * sin(dpart.x[i]) for i in 1:no]
            ovz = [0.1 * cos(dpart.z[i]) for i in 1:no]

            amg_cfg_dist = AMGConfig(agglomerate_threshold = 128, coarse_direct_threshold = 64)

            dstep_jac = build_distributed_moving_voronoi_step(
                backend, dpart.x, dpart.y, dpart.z, ovx, ovy, ovz, dpart.global_ids, 0.04, domain, comm;
                pcg_rtol = 1.0e-12, preconditioner = :jacobi,
            )
            dstep_amg = build_distributed_moving_voronoi_step(
                backend, dpart.x, dpart.y, dpart.z, ovx, ovy, ovz, dpart.global_ids, 0.04, domain, comm;
                pcg_rtol = 1.0e-12, preconditioner = :amg, amg_config = amg_cfg_dist,
            )
            @test dstep_jac.pcg_result.converged
            @test dstep_amg.pcg_result.converged
            @test dstep_amg.pcg_result.iterations <= 16
            @test dstep_amg.max_gcl_residual < 1.0e-12

            sv_diff = maximum(abs.(to_host(dstep_amg.face_swept_vol) .- to_host(dstep_jac.face_swept_vol)))
            @test MPI.Allreduce(sv_diff, MPI.MAX, comm) < 1.0e-10
        end
    end
end
