using KernelAbstractions
using MPI
using Printf
using Typhoon

MPI.Init()
const COMM = MPI.COMM_WORLD
const RANK = MPI.Comm_rank(COMM)
const NRANKS = MPI.Comm_size(COMM)
const BACKEND = CPU()

function build_global_cloud(nside::Int, domain::DomainBounds)
    dx = 2π / nside
    n = nside^3
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    idx = 0
    @inbounds for k in 0:(nside - 1), j in 0:(nside - 1), i in 0:(nside - 1)
        idx += 1
        gx[idx] = (i + 0.5) * dx + 0.12 * dx * sin(1.3 * i + 2.1 * j + 0.7 * k)
        gy[idx] = (j + 0.5) * dx + 0.12 * dx * cos(1.7 * i - 1.1 * j + 1.9 * k)
        gz[idx] = (k + 0.5) * dx + 0.12 * dx * sin(0.9 * i + 2.3 * j - 1.5 * k)
    end
    return gx, gy, gz
end

function run_mpi_scaling_benchmark()
    nside = parse(Int, get(ENV, "MPI_PROF_NSIDE", "32"))
    n_reps = parse(Int, get(ENV, "MPI_PROF_REPS", "2"))
    domain = periodic_box_domain(0.0, 2π, 0.0, 2π, 0.0, 2π)
    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0 / 1600.0, Pr = 0.72)
    cyc = Symbol(get(ENV, "MPI_PROF_CYCLE", "kcycle"))
    amg_cfg = AMGConfig(cycle = cyc)
    fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter(), turbulence = WALESGSModel())
    imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-8, pcg_atol = 1.0e-12, pcg_max_iters = 200, preconditioner = :amg, amg_config = amg_cfg)
    res_cfg = ResolutionConfig(:wmles; max_cells = 100_000, h_min = 0.05, h_max = 0.4)

    gx_all, gy_all, gz_all = build_global_cloud(nside, domain)
    part = partition_generators_morton(gx_all, gy_all, gz_all, domain, COMM)
    ox = part.x
    oy = part.y
    oz = part.z
    og = part.global_ids
    n_owned = length(ox)

    vx = [0.3 * sin(oy[i]) for i in 1:n_owned]
    vy = [-0.3 * sin(ox[i]) for i in 1:n_owned]
    vz = [0.15 * cos(oz[i]) for i in 1:n_owned]

    dx = 2π / nside
    c0 = 1.0 / 0.05
    p0 = c0^2 / 1.4
    dt = 20.0 * dx / c0
    base_flow = BaseFlowState(1.0, 0.0, 0.0, 0.0, p0; max_body_speed = 1.0)

    # Warmup
    mstep = build_distributed_moving_voronoi_step(
        BACKEND, ox, oy, oz, vx, vy, vz, og, dt, domain, COMM;
        pcg_rtol = 1.0e-12, pcg_max_iters = 100, preconditioner = :amg,
    )
    mesh_start_cached = mstep.mesh_start
    mesh_mid = mstep.mesh_mid
    n_total = Int(mesh_mid.halo.n_total)
    n_faces = Int(mesh_mid.graph.n_faces)

    state = EulerState(BACKEND, n_total)
    state_next = EulerState(BACKEND, n_total)
    set_primitive_state!(
        state, eos,
        fill(1.0, n_total),
        [sin(mesh_mid.centroid_x[i]) * cos(mesh_mid.centroid_y[i]) * cos(mesh_mid.centroid_z[i]) for i in 1:n_total],
        [-cos(mesh_mid.centroid_x[i]) * sin(mesh_mid.centroid_y[i]) * cos(mesh_mid.centroid_z[i]) for i in 1:n_total],
        zeros(Float64, n_total),
        [p0 + (cos(2 * mesh_mid.centroid_x[i]) + cos(2 * mesh_mid.centroid_y[i])) * (cos(2 * mesh_mid.centroid_z[i]) + 2.0) / 16.0 for i in 1:n_total],
    )
    exchange_state_halo!(state, mesh_mid.halo)
    imex_ws = IMEXWorkspace(BACKEND, n_total, n_faces)
    res_field = ResolutionField(BACKEND, n_owned)

    advance_distributed_imex_step!(state_next, state, mesh_mid, dt, imex_cfg;
        vol_start = mstep.vol_start, vol_end = mstep.vol_end, face_wn = mstep.face_wn, workspace = imex_ws)
    amg_warm = build_amg_hierarchy(
        mesh_mid.graph, imex_ws.face_weight, imex_ws.helmholtz_diag;
        n_owned = n_owned, n_total = n_total, config = imex_cfg.amg_config,
        zero_mean = false, halo = mesh_mid.halo, comm = COMM,
    )
    exch_warm! = v -> exchange_halo!(v, mesh_mid.halo)
    apply_warm! = (y, v) -> apply_amg_matrix!(y, v, amg_warm.levels[1].mat)
    solve_distributed_pcg!(
        imex_ws.delta_p, apply_warm!, exch_warm!, imex_ws.b_lin, imex_ws.helmholtz_diag,
        imex_ws.pcg_ws, n_owned, COMM;
        rtol = imex_cfg.pcg_rtol, atol = imex_cfg.pcg_atol, max_iters = imex_cfg.pcg_max_iters,
        zero_mean = false, warm_start = false, preconditioner = amg_warm,
        flexible = (imex_cfg.amg_config.cycle == :kcycle),
    )
    free_amg_hierarchy!(amg_warm)
    compute_resolution_field!(res_field, state, mesh_mid, eos, base_flow, domain, EmptySDF(), res_cfg;
        face_wn = mstep.face_wn)

    MPI.Barrier(COMM)
    t_geom = 0.0; t_vor1 = 0.0; t_imex = 0.0; t_amg_setup = 0.0; t_amg_pcg = 0.0; t_res = 0.0
    local gcl_it, imex_it, pcg_it_only, n_halo_mid, n_amg_lvls

    for _ in 1:n_reps
        MPI.Barrier(COMM)
        t0 = MPI.Wtime()
        v1 = build_distributed_voronoi(BACKEND, ox, oy, oz, og, domain, COMM; keep_polyhedra = false)
        MPI.Barrier(COMM)
        t_vor1 += (MPI.Wtime() - t0) * 1.0e3
        n_halo_mid = Int(v1.halo.n_halo)

        MPI.Barrier(COMM)
        t0 = MPI.Wtime()
        ms = build_distributed_moving_voronoi_step(
            BACKEND, ox, oy, oz, vx, vy, vz, og, dt, domain, COMM;
            mesh_start_cached = mesh_start_cached,
            pcg_rtol = 1.0e-12, pcg_max_iters = 100, preconditioner = :amg, amg_config = amg_cfg,
        )
        MPI.Barrier(COMM)
        t_geom += (MPI.Wtime() - t0) * 1.0e3
        gcl_it = Int(ms.pcg_result.iterations)

        MPI.Barrier(COMM)
        t0 = MPI.Wtime()
        ires = advance_distributed_imex_step!(state_next, state, ms.mesh_mid, dt, imex_cfg;
            vol_start = ms.vol_start, vol_end = ms.vol_end, face_wn = ms.face_wn, workspace = imex_ws)
        MPI.Barrier(COMM)
        t_imex += (MPI.Wtime() - t0) * 1.0e3
        imex_it = Int(ires.total_pcg_iters)

        # Isolate distributed AMG setup and AMG-PCG solve
        MPI.Barrier(COMM)
        t0 = MPI.Wtime()
        amg_p = build_amg_hierarchy(
            ms.mesh_mid.graph, imex_ws.face_weight, imex_ws.helmholtz_diag;
            n_owned = n_owned, n_total = n_total, config = imex_cfg.amg_config,
            zero_mean = false, halo = ms.mesh_mid.halo, comm = COMM,
        )
        MPI.Barrier(COMM)
        t_amg_setup += (MPI.Wtime() - t0) * 1.0e3
        n_amg_lvls = length(amg_p.levels)

        exch! = v -> exchange_halo!(v, ms.mesh_mid.halo)
        apply_H! = (y, v) -> apply_amg_matrix!(y, v, amg_p.levels[1].mat)
        # Warm up exact closure types once on rep 1
        solve_distributed_pcg!(
            imex_ws.delta_p, apply_H!, exch!, imex_ws.b_lin, imex_ws.helmholtz_diag,
            imex_ws.pcg_ws, n_owned, COMM;
            rtol = imex_cfg.pcg_rtol, atol = imex_cfg.pcg_atol, max_iters = imex_cfg.pcg_max_iters,
            zero_mean = false, warm_start = false, preconditioner = amg_p,
            flexible = (imex_cfg.amg_config.cycle == :kcycle),
        )
        MPI.Barrier(COMM)
        t0 = MPI.Wtime()
        pr = solve_distributed_pcg!(
            imex_ws.delta_p, apply_H!, exch!, imex_ws.b_lin, imex_ws.helmholtz_diag,
            imex_ws.pcg_ws, n_owned, COMM;
            rtol = imex_cfg.pcg_rtol, atol = imex_cfg.pcg_atol, max_iters = imex_cfg.pcg_max_iters,
            zero_mean = false, warm_start = false, preconditioner = amg_p,
            flexible = (imex_cfg.amg_config.cycle == :kcycle),
        )
        MPI.Barrier(COMM)
        t_amg_pcg += (MPI.Wtime() - t0) * 1.0e3
        pcg_it_only = Int(pr.iterations)
        free_amg_hierarchy!(amg_p)

        MPI.Barrier(COMM)
        t0 = MPI.Wtime()
        compute_resolution_field!(res_field, state, ms.mesh_mid, eos, base_flow, domain, EmptySDF(), res_cfg;
            face_wn = ms.face_wn)
        MPI.Barrier(COMM)
        t_res += (MPI.Wtime() - t0) * 1.0e3
    end

    t_vor1 /= n_reps; t_geom /= n_reps; t_imex /= n_reps
    t_amg_setup /= n_reps; t_amg_pcg /= n_reps; t_res /= n_reps
    halo_ratio = n_halo_mid / max(n_owned, 1)
    max_halo_ratio = MPI.Allreduce(halo_ratio, MPI.MAX, COMM)
    t_tot = t_geom + t_imex

    if RANK == 0
        @printf("MPI np=%2d | N=%d (owned/r~%d, halo/own=%.2f) | 1xVor=%7.1fms | MovStep=%7.1fms (GCL %2dit) | IMEX=%7.1fms (%2dit) | AMGsetup=%6.1fms (%dlvl) | AMG-PCG=%6.1fms (%2dit) | Res=%6.1fms | Total=%7.1fms\n",
                NRANKS, nside^3, n_owned, max_halo_ratio, t_vor1, t_geom, gcl_it, t_imex, imex_it, t_amg_setup, n_amg_lvls, t_amg_pcg, pcg_it_only, t_res, t_tot)
        flush(stdout)
    end
end

run_mpi_scaling_benchmark()
MPI.Finalize()
