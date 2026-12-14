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

function mpi_test_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function make_deterministic_box_cloud(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.14)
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

@testset "M7 Unit: Julia-Side MPI.jl Distribution, Distributed Solvers & Parallel VTKHDF" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)

    for backend in mpi_test_backends()
        @testset "Backend $(typeof(backend)) (n_ranks=$n_ranks)" begin
            domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            gx_all, gy_all, gz_all = make_deterministic_box_cloud(6, 6, 6, domain; jitter = 0.12)
            n_all = length(gx_all)
            gids_all = UInt64.(1:n_all)

            part = partition_generators_morton(gx_all, gy_all, gz_all, domain, comm; global_ids = gids_all)
            @test part.global_n_cells == Int64(n_all)
            @test MPI.Allreduce(length(part.x), MPI.SUM, comm) == n_all

            dmesh = build_distributed_voronoi(
                backend, part.x, part.y, part.z, part.global_ids, domain, comm,
            )
            n_owned = Int(dmesh.halo.n_owned)
            n_total = Int(dmesh.halo.n_total)

            ws_ref = PolyhedronWorkspace(backend, n_all)
            m_ref = PolyhedronMetrics(backend, n_all)
            st_ref = zeros_device(backend, Int32, n_all)
            gx_ref_d = to_device(backend, gx_all)
            gy_ref_d = to_device(backend, gy_all)
            gz_ref_d = to_device(backend, gz_all)
            build_voronoi_cells!(ws_ref, m_ref, st_ref, gx_ref_d, gy_ref_d, gz_ref_d, domain)
            vol_ref_h = to_host(m_ref.volume)
            area_ref_h = to_host(m_ref.surface_area)
            cx_ref_h = to_host(m_ref.centroid_x)

            vol_dist_h = to_host(dmesh.metrics.volume)
            area_dist_h = to_host(dmesh.metrics.surface_area)
            cx_dist_h = to_host(dmesh.metrics.centroid_x)

            max_vol_err = 0.0
            max_area_err = 0.0
            max_cx_err = 0.0
            for i in 1:n_owned
                gid = Int(dmesh.halo.global_ids[i])
                max_vol_err = max(max_vol_err, abs(vol_dist_h[i] - vol_ref_h[gid]))
                max_area_err = max(max_area_err, abs(area_dist_h[i] - area_ref_h[gid]))
                max_cx_err = max(max_cx_err, abs(cx_dist_h[i] - cx_ref_h[gid]))
            end
            @test MPI.Allreduce(max_vol_err, MPI.MAX, comm) < 1.0e-13
            @test MPI.Allreduce(max_area_err, MPI.MAX, comm) < 1.0e-13
            @test MPI.Allreduce(max_cx_err, MPI.MAX, comm) < 1.0e-13
            @test abs(MPI.Allreduce(sum(vol_dist_h), MPI.SUM, comm) - 1.0) < 1.0e-12

            test_arr = zeros_device(backend, Float64, n_total)
            if n_owned > 0
                copyto!(view(test_arr, 1:n_owned), Float64.(dmesh.halo.global_ids[1:n_owned]))
            end
            exchange_halo!(test_arr, dmesh.halo)
            @test maximum(abs.(to_host(test_arr) .- Float64.(dmesh.halo.global_ids))) == 0.0

            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 2.0e-3, Pr = 0.72)
            wale = WALESGSModel()
            fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter(), turbulence = wale)
            dt = 0.004

            step_ref = build_static_voronoi_step(gx_ref_d, gy_ref_d, gz_ref_d, dt, domain)
            cx_r = to_host(step_ref.centroid_x_mid)
            cy_r = to_host(step_ref.centroid_y_mid)
            cz_r = to_host(step_ref.centroid_z_mid)
            rho0_r = [1.0 + 0.1 * sin(2π * cx_r[i]) * cos(2π * cy_r[i]) for i in 1:n_all]
            u0_r = [0.2 * sin(2π * cx_r[i]) * cos(2π * cy_r[i]) * cos(2π * cz_r[i]) for i in 1:n_all]
            v0_r = [-0.2 * cos(2π * cx_r[i]) * sin(2π * cy_r[i]) * cos(2π * cz_r[i]) for i in 1:n_all]
            w0_r = [0.1 * sin(2π * cz_r[i]) for i in 1:n_all]
            p0_r = [2.0 + 0.05 * cos(2π * cx_r[i]) + 0.04 * sin(2π * cy_r[i]) for i in 1:n_all]

            st_ref_u = EulerState(backend, n_all)
            st_ref_exp = EulerState(backend, n_all)
            st_ref_imex = EulerState(backend, n_all)
            set_primitive_state!(
                st_ref_u, eos,
                to_device(backend, rho0_r), to_device(backend, u0_r), to_device(backend, v0_r),
                to_device(backend, w0_r), to_device(backend, p0_r),
            )
            advance_explicit_fv_step!(st_ref_exp, st_ref_u, step_ref, fv_cfg)

            imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-12, pcg_atol = 1.0e-15)
            res_ref_imex = advance_imex_step!(st_ref_imex, st_ref_u, step_ref, imex_cfg)
            synchronize_backend(backend)

            st_d_u = EulerState(backend, n_total)
            st_d_exp = EulerState(backend, n_total)
            st_d_imex = EulerState(backend, n_total)
            owned_gids_int = Int.(dmesh.halo.global_ids[1:n_owned])
            if n_owned > 0
                set_primitive_state!(
                    EulerState(
                        view(st_d_u.rho, 1:n_owned), view(st_d_u.rhou, 1:n_owned),
                        view(st_d_u.rhov, 1:n_owned), view(st_d_u.rhow, 1:n_owned),
                        view(st_d_u.rhoE, 1:n_owned),
                    ),
                    eos,
                    to_device(backend, rho0_r[owned_gids_int]),
                    to_device(backend, u0_r[owned_gids_int]),
                    to_device(backend, v0_r[owned_gids_int]),
                    to_device(backend, w0_r[owned_gids_int]),
                    to_device(backend, p0_r[owned_gids_int]),
                )
            end
            exchange_state_halo!(st_d_u, dmesh.halo)

            tot0 = compute_distributed_conserved_totals(st_d_u, dmesh.volume, n_owned, comm)
            advance_distributed_explicit_fv_step!(st_d_exp, st_d_u, dmesh, dt, fv_cfg)
            synchronize_backend(backend)
            tot_exp = compute_distributed_conserved_totals(st_d_exp, dmesh.volume, n_owned, comm)

            @test abs(tot_exp.mass - tot0.mass) / tot0.mass < 1.0e-13
            @test abs(tot_exp.energy - tot0.energy) / tot0.energy < 1.0e-13

            rho_exp_d = to_host(st_d_exp.rho)[1:n_owned]
            rhoE_exp_d = to_host(st_d_exp.rhoE)[1:n_owned]
            rho_exp_r = to_host(st_ref_exp.rho)[owned_gids_int]
            rhoE_exp_r = to_host(st_ref_exp.rhoE)[owned_gids_int]
            @test MPI.Allreduce(maximum(abs.(rho_exp_d .- rho_exp_r)), MPI.MAX, comm) < 1.0e-12
            @test MPI.Allreduce(maximum(abs.(rhoE_exp_d .- rhoE_exp_r)), MPI.MAX, comm) < 1.0e-12

            res_d_imex = advance_distributed_imex_step!(st_d_imex, st_d_u, dmesh, dt, imex_cfg)
            synchronize_backend(backend)
            tot_imex = compute_distributed_conserved_totals(st_d_imex, dmesh.volume, n_owned, comm)
            @test res_d_imex.pcg_result.converged
            @test abs(tot_imex.mass - tot0.mass) / tot0.mass < 1.0e-13
            @test abs(tot_imex.energy - tot0.energy) / tot0.energy < 1.0e-13

            rho_im_d = to_host(st_d_imex.rho)[1:n_owned]
            rhoE_im_d = to_host(st_d_imex.rhoE)[1:n_owned]
            rho_im_r = to_host(st_ref_imex.rho)[owned_gids_int]
            rhoE_im_r = to_host(st_ref_imex.rhoE)[owned_gids_int]
            @test MPI.Allreduce(maximum(abs.(rho_im_d .- rho_im_r)), MPI.MAX, comm) < 1.0e-11
            @test MPI.Allreduce(maximum(abs.(rhoE_im_d .- rhoE_im_r)), MPI.MAX, comm) < 1.0e-11

            ovx = [0.4 * sin(2π * part.y[i]) for i in 1:n_owned]
            ovy = [-0.4 * sin(2π * part.x[i]) for i in 1:n_owned]
            ovz = [0.2 * cos(2π * part.z[i]) for i in 1:n_owned]
            mstep = build_distributed_moving_voronoi_step(
                backend, part.x, part.y, part.z, ovx, ovy, ovz, part.global_ids, 0.02, domain, comm,
            )
            @test mstep.pcg_result.converged
            @test mstep.max_gcl_residual < 1.0e-12

            domain_s = closed_box_domain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            sphere = SphereObstacleSDF(0.0, 0.0, 0.0, 0.35)
            sx_all, sy_all, sz_all = make_deterministic_box_cloud(7, 7, 7, domain_s; jitter = 0.08)
            keep_s = [eval_sdf(sphere, sx_all[i], sy_all[i], sz_all[i])[1] > 0.05 for i in eachindex(sx_all)]
            sx_f = sx_all[keep_s]; sy_f = sy_all[keep_s]; sz_f = sz_all[keep_s]
            n_s = length(sx_f)
            part_s = partition_generators_morton(sx_f, sy_f, sz_f, domain_s, comm)
            dmesh_s = build_distributed_voronoi(
                backend, part_s.x, part_s.y, part_s.z, part_s.global_ids, domain_s, comm;
                sdf = sphere, mirror_band = 0.45,
            )
            ws_sr = PolyhedronWorkspace(backend, n_s)
            m_sr = PolyhedronMetrics(backend, n_s)
            st_sr = zeros_device(backend, Int32, n_s)
            build_voronoi_cells!(
                ws_sr, m_sr, st_sr,
                to_device(backend, sx_f), to_device(backend, sy_f), to_device(backend, sz_f), domain_s;
                sdf = sphere, mirror_band = 0.45,
            )
            vol_sr = to_host(m_sr.volume)
            vol_sd = to_host(dmesh_s.metrics.volume)
            err_s = 0.0
            for i in 1:Int(dmesh_s.halo.n_owned)
                err_s = max(err_s, abs(vol_sd[i] - vol_sr[Int(dmesh_s.halo.global_ids[i])]))
            end
            @test MPI.Allreduce(err_s, MPI.MAX, comm) < 1.0e-12

            @testset "Distributed Resolution Metric, Global N_pred / s_budget & Recycle Budget" begin
                base_flow = BaseFlowState(1.0, 0.0, 0.0, 0.0, 2.0)
                res_cfg_free = ResolutionConfig(:wmles; base_flow_tol = 1.0e-3, sgs_model = false, max_cells = 1_000_000)

                f_ref_free = ResolutionField(backend, n_all)
                compute_resolution_field!(
                    f_ref_free, st_ref_u, step_ref, eos, base_flow, domain, EmptySDF(), res_cfg_free;
                    update_hysteresis = false,
                )
                dim_ref, slab_ref, _ = detect_mesh_dimension(gx_ref_d, gy_ref_d, gz_ref_d, domain)
                n_pred_ref = predict_cell_count(
                    step_ref.vol_mid, f_ref_free.dn_target, f_ref_free.dt_target, dim_ref, slab_ref,
                )

                f_dist_free = ResolutionField(backend, n_total)
                compute_resolution_field!(
                    f_dist_free, st_d_u, dmesh, eos, base_flow, domain, EmptySDF(), res_cfg_free;
                    update_hysteresis = false,
                )
                dim_d, slab_d, _ = detect_mesh_dimension(
                    dmesh.gen_x, dmesh.gen_y, dmesh.gen_z, domain;
                    n_owned = n_owned, comm = comm,
                )
                @test dim_d == dim_ref
                @test isapprox(slab_d, slab_ref; atol = 1.0e-14)

                n_pred_dist = predict_cell_count(
                    dmesh.volume, f_dist_free.dn_target, f_dist_free.dt_target, dim_d, slab_d;
                    n_owned = n_owned, comm = comm,
                )
                @test abs(n_pred_dist - n_pred_ref) / max(n_pred_ref, 1.0) < 1.0e-11

                s_ref_h = to_host(f_ref_free.sensor_S)[owned_gids_int]
                ht_ref_h = to_host(f_ref_free.h_target)[owned_gids_int]
                dn_ref_h = to_host(f_ref_free.dn_target)[owned_gids_int]
                dt_ref_h = to_host(f_ref_free.dt_target)[owned_gids_int]

                s_dist_h = to_host(f_dist_free.sensor_S)[1:n_owned]
                ht_dist_h = to_host(f_dist_free.h_target)[1:n_owned]
                dn_dist_h = to_host(f_dist_free.dn_target)[1:n_owned]
                dt_dist_h = to_host(f_dist_free.dt_target)[1:n_owned]

                @test MPI.Allreduce(maximum(abs.(s_dist_h .- s_ref_h)), MPI.MAX, comm) < 1.0e-11
                @test MPI.Allreduce(maximum(abs.(ht_dist_h .- ht_ref_h)), MPI.MAX, comm) < 1.0e-11
                @test MPI.Allreduce(maximum(abs.(dn_dist_h .- dn_ref_h)), MPI.MAX, comm) < 1.0e-11
                @test MPI.Allreduce(maximum(abs.(dt_dist_h .- dt_ref_h)), MPI.MAX, comm) < 1.0e-11

                tight_global_cap = max(16.0, 0.25 * n_pred_ref)
                res_cfg_tight = ResolutionConfig(:wmles; base_flow_tol = 1.0e-3, sgs_model = false, max_cells = round(Int64, tight_global_cap))

                f_ref_tight = ResolutionField(backend, n_all)
                compute_resolution_field!(
                    f_ref_tight, st_ref_u, step_ref, eos, base_flow, domain, EmptySDF(), res_cfg_tight;
                    update_hysteresis = false,
                    global_max_cells = tight_global_cap,
                )

                f_dist_tight = ResolutionField(backend, n_total)
                compute_resolution_field!(
                    f_dist_tight, st_d_u, dmesh, eos, base_flow, domain, EmptySDF(), res_cfg_tight;
                    update_hysteresis = false,
                    global_max_cells = tight_global_cap,
                )

                @test f_dist_tight.budget_scale > 1.0
                @test abs(f_dist_tight.budget_scale - f_ref_tight.budget_scale) / f_ref_tight.budget_scale < 1.0e-11
                bs_min = MPI.Allreduce(f_dist_tight.budget_scale, MPI.MIN, comm)
                bs_max = MPI.Allreduce(f_dist_tight.budget_scale, MPI.MAX, comm)
                @test abs(bs_max - bs_min) <= 1.0e-14 * max(bs_max, 1.0)

                n_pred_tight_dist = predict_cell_count(
                    dmesh.volume, f_dist_tight.dn_target, f_dist_tight.dt_target, dim_d, slab_d;
                    n_owned = n_owned, comm = comm,
                )
                @test n_pred_tight_dist <= tight_global_cap * (1.0 + 1.0e-9)

                ht_tight_ref = to_host(f_ref_tight.h_target)[owned_gids_int]
                ht_tight_dist = to_host(f_dist_tight.h_target)[1:n_owned]
                @test MPI.Allreduce(maximum(abs.(ht_tight_dist .- ht_tight_ref)), MPI.MAX, comm) < 1.0e-10

                n_pred_loc = predict_cell_count(
                    dmesh.volume, f_dist_free.dn_target, f_dist_free.dt_target, dim_d, slab_d;
                    n_owned = n_owned,
                )
                rbudget = compute_distributed_recycle_budget(n_owned, n_pred_loc, 1000, comm)
                @test rbudget.n_owned_global == Int64(n_all)
                @test abs(rbudget.n_pred_global - n_pred_dist) / max(n_pred_dist, 1.0) < 1.0e-12
                @test rbudget.max_cells_global == Int64(1000) * Int64(n_ranks)
                @test rbudget.per_rank_cap == Int64(1000)
                @test rbudget.local_deficit == Int64(0)
                @test rbudget.global_headroom == Int64(1000) * Int64(n_ranks) - Int64(n_all)
                @test rbudget.imbalance_ratio >= 1.0

                skew_owned = rank == 0 ? 120 : 20
                rb_skew = compute_distributed_recycle_budget(skew_owned, Float64(skew_owned), 100, comm)
                @test rb_skew.local_deficit == (rank == 0 ? Int64(20) : Int64(0))
                if n_ranks > 1
                    @test rb_skew.needs_rebalance
                    @test rb_skew.imbalance_ratio > 1.15
                end

                deck_mpi_res = """
                [simulation]
                name = "phase5_mpi_resolution"
                max_steps = 2
                cfl = 0.35

                [fluid]
                gamma = 1.4
                R_gas = 1.0
                mu = 1.0e-3

                [ambient]
                rho = 1.0
                p = 1.0
                u = 0.1

                [ambient.perturbation]
                type = "gaussian_pressure"
                center = [0.5, 0.5, 0.5]
                radius = 0.2
                amplitude = 0.2

                [domain]
                type = "periodic_box"
                xmin = 0.0
                xmax = 1.0
                ymin = 0.0
                ymax = 1.0
                zmin = 0.0
                zmax = 1.0

                [domain.mesh]
                nx = 4
                ny = 4
                nz = 4
                jitter = 0.08
                seed = 5

                [active_set]
                enabled = false

                [resolution]
                preset = "wmles"
                max_cells = 8

                [solver]
                scheme = "explicit"

                [output]
                log_every = 0
                """
                res_mpi = run_simulation!(parse_case_toml(deck_mpi_res); backend = backend, comm = comm, verbose = false)
                @test res_mpi.steps_completed == 2
                @test res_mpi.n_cells == 64
                @test res_mpi.budget_scale > 1.0
                bs_mpi_min = MPI.Allreduce(res_mpi.budget_scale, MPI.MIN, comm)
                bs_mpi_max = MPI.Allreduce(res_mpi.budget_scale, MPI.MAX, comm)
                @test abs(bs_mpi_max - bs_mpi_min) <= 1.0e-14 * max(bs_mpi_max, 1.0)
            end

            if backend isa CPU
                vtk_path = joinpath("/tmp", "typhoon_m7_parallel_nr$(n_ranks).vtkhdf")
                summary = write_vtkhdf_polyhedra_parallel(
                    vtk_path, dmesh.ws, dmesh.metrics,
                    dmesh.gen_x, dmesh.gen_y, dmesh.gen_z,
                    st_d_imex, eos, comm;
                    time = dt,
                )
                @test summary.n_cells == Int64(n_all)
                @test summary.n_ranks == Int64(n_ranks)
                if rank == 0
                    HDF5.h5open(vtk_path, "r") do f
                        root = f["VTKHDF"]
                        @test sum(read(root["NumberOfCells"])) == n_all
                        @test length(read(root["NumberOfCells"])) == n_ranks
                        @test length(read(root["CellData/rho"])) == n_all
                        @test size(read(root["CellData/velocity"])) == (3, n_all)
                        @test read(root["FieldData/Time"])[1] == dt
                    end
                    rm(vtk_path; force = true)
                end
                MPI.Barrier(comm)
            end
        end
    end
end
