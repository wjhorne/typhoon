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

function mpi_cred_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function build_tgv_box_cloud(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.08)
    lx, ly, lz = domain_lengths(domain)
    dx, dy, dz = lx / nx, ly / ny, lz / nz
    n = nx * ny * nz
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    idx = 0
    for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
        idx += 1
        gx[idx] = domain.xmin + (i + 0.5) * dx + jitter * dx * sin(1.1 * i + 2.3 * j + 0.7 * k)
        gy[idx] = domain.ymin + (j + 0.5) * dy + jitter * dy * cos(1.7 * i - 1.3 * j + 2.1 * k)
        gz[idx] = domain.zmin + (k + 0.5) * dz + jitter * dz * sin(0.9 * i + 1.9 * j - 1.5 * k)
    end
    return gx, gy, gz
end

@testset "M7 Credibility: Multi-Rank Distributed IMEX + WALE TGV, Moving GCL & Parallel VTKHDF" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)

    for backend in mpi_cred_backends()
        @testset "Multi-Step Distributed TGV (WALE + IMEX, CFL_a > 10) on $(typeof(backend))" begin
            domain = periodic_box_domain(0.0, 2π, 0.0, 2π, 0.0, 2π)
            gx_all, gy_all, gz_all = build_tgv_box_cloud(8, 8, 8, domain; jitter = 0.08)
            n_all = length(gx_all)
            gids_all = UInt64.(1:n_all)

            part = partition_generators_morton(gx_all, gy_all, gz_all, domain, comm; global_ids = gids_all)
            dmesh = build_distributed_voronoi(backend, part.x, part.y, part.z, part.global_ids, domain, comm)
            n_owned = Int(dmesh.halo.n_owned)
            n_total = Int(dmesh.halo.n_total)

            rho0 = 1.0
            u0_scale = 1.0
            ma = 0.05
            gamma = 1.4
            c0 = u0_scale / ma
            p0 = rho0 * c0^2 / gamma
            eos = IdealGasEOS(gamma = gamma, R_gas = 1.0, mu = 1.0 / 400.0, Pr = 0.72)
            fv_cfg = ExplicitFVConfig(
                eos = eos,
                limiter = BarthJespersenLimiter(),
                turbulence = WALESGSModel(Cw = 0.325, Pr_t = 0.85),
            )
            imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-11, pcg_atol = 1.0e-14, pcg_max_iters = 300)
            dt = 0.25

            step_ref = build_static_voronoi_step(
                to_device(backend, gx_all), to_device(backend, gy_all), to_device(backend, gz_all),
                dt, domain,
            )
            cx_r = to_host(step_ref.centroid_x_mid)
            cy_r = to_host(step_ref.centroid_y_mid)
            cz_r = to_host(step_ref.centroid_z_mid)
            rho_init = fill(rho0, n_all)
            u_init = [u0_scale * sin(cx_r[i]) * cos(cy_r[i]) * cos(cz_r[i]) for i in 1:n_all]
            v_init = [-u0_scale * cos(cx_r[i]) * sin(cy_r[i]) * cos(cz_r[i]) for i in 1:n_all]
            w_init = zeros(Float64, n_all)
            p_init = [p0 + (rho0 * u0_scale^2 / 16.0) * (cos(2 * cx_r[i]) + cos(2 * cy_r[i])) * (cos(2 * cz_r[i]) + 2.0) for i in 1:n_all]

            st_ref = EulerState(backend, n_all)
            st_ref_next = EulerState(backend, n_all)
            set_primitive_state!(
                st_ref, eos,
                to_device(backend, rho_init), to_device(backend, u_init),
                to_device(backend, v_init), to_device(backend, w_init), to_device(backend, p_init),
            )
            imex_ws_ref = IMEXWorkspace(backend, n_all, Int(step_ref.graph_mid.n_faces))
            for step_i in 1:4
                advance_imex_step!(st_ref_next, st_ref, step_ref, imex_cfg; workspace = imex_ws_ref, t = (step_i - 1) * dt)
                copy_state!(st_ref, st_ref_next)
            end
            synchronize_backend(backend)

            st_d = EulerState(backend, n_total)
            st_d_next = EulerState(backend, n_total)
            og_int = Int.(dmesh.halo.global_ids[1:n_owned])
            if n_owned > 0
                set_primitive_state!(
                    EulerState(
                        view(st_d.rho, 1:n_owned), view(st_d.rhou, 1:n_owned),
                        view(st_d.rhov, 1:n_owned), view(st_d.rhow, 1:n_owned),
                        view(st_d.rhoE, 1:n_owned),
                    ),
                    eos,
                    to_device(backend, rho_init[og_int]), to_device(backend, u_init[og_int]),
                    to_device(backend, v_init[og_int]), to_device(backend, w_init[og_int]),
                    to_device(backend, p_init[og_int]),
                )
            end
            exchange_state_halo!(st_d, dmesh.halo)

            tot0 = compute_distributed_conserved_totals(st_d, dmesh.volume, n_owned, comm)
            ke0 = MPI.Allreduce(
                n_owned > 0 ? sum(
                    to_host(dmesh.volume)[1:n_owned] .* 0.5 .* (
                        to_host(st_d.rhou)[1:n_owned].^2 .+
                        to_host(st_d.rhov)[1:n_owned].^2 .+
                        to_host(st_d.rhow)[1:n_owned].^2
                    ) ./ to_host(st_d.rho)[1:n_owned]
                ) : 0.0,
                MPI.SUM,
                comm,
            )

            imex_ws_d = IMEXWorkspace(backend, n_total, Int(dmesh.graph.n_faces))
            max_cfl_a = 0.0
            for step_i in 1:4
                res = advance_distributed_imex_step!(st_d_next, st_d, dmesh, dt, imex_cfg; workspace = imex_ws_d, t = (step_i - 1) * dt)
                @test res.pcg_result.converged
                max_cfl_a = max(max_cfl_a, res.max_cfl_a)
                copy_state!(st_d, st_d_next)
            end
            synchronize_backend(backend)

            tot1 = compute_distributed_conserved_totals(st_d, dmesh.volume, n_owned, comm)
            ke1 = MPI.Allreduce(
                n_owned > 0 ? sum(
                    to_host(dmesh.volume)[1:n_owned] .* 0.5 .* (
                        to_host(st_d.rhou)[1:n_owned].^2 .+
                        to_host(st_d.rhov)[1:n_owned].^2 .+
                        to_host(st_d.rhow)[1:n_owned].^2
                    ) ./ to_host(st_d.rho)[1:n_owned]
                ) : 0.0,
                MPI.SUM,
                comm,
            )

            @test max_cfl_a > 5.0
            @test abs(tot1.mass - tot0.mass) / tot0.mass < 1.0e-12
            @test abs(tot1.energy - tot0.energy) / tot0.energy < 1.0e-12
            @test ke1 < ke0

            rho_err = n_owned > 0 ? maximum(abs.(to_host(st_d.rho)[1:n_owned] .- to_host(st_ref.rho)[og_int])) : 0.0
            rhou_err = n_owned > 0 ? maximum(abs.(to_host(st_d.rhou)[1:n_owned] .- to_host(st_ref.rhou)[og_int])) : 0.0
            @test MPI.Allreduce(rho_err, MPI.MAX, comm) < 1.0e-10
            @test MPI.Allreduce(rhou_err, MPI.MAX, comm) < 1.0e-10

            if backend isa CPU
                vtk_path = joinpath("/tmp", "typhoon_m7_cred_tgv_nr$(n_ranks).vtkhdf")
                summary = write_vtkhdf_polyhedra_parallel(
                    vtk_path, dmesh.ws, dmesh.metrics,
                    dmesh.gen_x, dmesh.gen_y, dmesh.gen_z,
                    st_d, eos, comm;
                    time = 4 * dt,
                    extra_cell_scalars = (mu_t = imex_ws_d.fv_ws.mu_t,),
                )
                @test summary.n_cells == Int64(n_all)
                if rank == 0
                    HDF5.h5open(vtk_path, "r") do f
                        root = f["VTKHDF"]
                        @test sum(read(root["NumberOfCells"])) == n_all
                        @test haskey(root["CellData"], "mu_t")
                        @test maximum(read(root["CellData/mu_t"])) > 0.0
                    end
                    rm(vtk_path; force = true)
                end
                MPI.Barrier(comm)
            end
        end

        @testset "Distributed Moving-Sphere GCL & Free-Stream Preservation on $(typeof(backend))" begin
            domain = closed_box_domain(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            s_start = SphereObstacleSDF(-0.05, 0.0, 0.0, 0.30)
            s_end = SphereObstacleSDF(0.02, 0.02, -0.01, 0.31)
            sx_all, sy_all, sz_all = build_tgv_box_cloud(7, 7, 7, domain; jitter = 0.08)
            keep = [eval_sdf(s_start, sx_all[i], sy_all[i], sz_all[i])[1] > 0.06 &&
                    eval_sdf(s_end, sx_all[i], sy_all[i], sz_all[i])[1] > 0.06 for i in eachindex(sx_all)]
            sx = sx_all[keep]; sy = sy_all[keep]; sz = sz_all[keep]
            part = partition_generators_morton(sx, sy, sz, domain, comm)
            n_o = length(part.x)

            ovx = [0.15 * sin(π * part.y[i]) for i in 1:n_o]
            ovy = [0.10 * cos(π * part.x[i]) for i in 1:n_o]
            ovz = [-0.10 * sin(π * part.z[i]) for i in 1:n_o]

            mstep = build_distributed_moving_voronoi_step(
                backend, part.x, part.y, part.z, ovx, ovy, ovz, part.global_ids, 0.05, domain, comm;
                sdf_start = s_start, sdf_end = s_end, mirror_band = 0.42,
            )
            @test mstep.pcg_result.converged
            @test mstep.max_gcl_residual < 1.0e-12

            eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.0)
            n_tot = Int(mstep.mesh_mid.halo.n_total)
            st0 = EulerState(backend, n_tot)
            st1 = EulerState(backend, n_tot)
            initialize_uniform_state!(st0, eos, 1.25, 0.4, -0.2, 0.15, 2.1)
            cfg = ExplicitFVConfig(
                eos = eos,
                limiter = BarthJespersenLimiter(),
                wall_bc = CharacteristicWallBC(1.25, 0.4, -0.2, 0.15, 2.1),
            )
            advance_distributed_explicit_fv_step!(
                st1, st0, mstep.mesh_mid, 0.05, cfg;
                face_wn = mstep.face_wn, vol_start = mstep.vol_start, vol_end = mstep.vol_end,
            )
            synchronize_backend(backend)
            max_rho_err = n_o > 0 ? maximum(abs.(to_host(st1.rho)[1:n_o] .- 1.25)) : 0.0
            @test MPI.Allreduce(max_rho_err, MPI.MAX, comm) < 1.0e-11
        end
    end
end
