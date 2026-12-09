using CUDA
using HDF5
using Test
using Typhoon

function m8_test_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

@testset "M8 High-Level Case Driver & TOML End-to-End Credibility" begin
    for backend in m8_test_backends()
        bname = backend isa CPU ? "CPU" : "CUDA"
        @testset "Backend: $bname" begin
            @testset "Gate 1: Bounded Periodic Conservation (Explicit SSPRK2 & IMEX-RK2 + VTKHDF)" begin
                mktempdir() do tmpdir
                    deck_exp = """
                    [simulation]
                    name = "bounded_ssprk2"
                    max_steps = 4
                    cfl = 0.35

                    [fluid]
                    gamma = 1.4
                    R_gas = 1.0
                    mu = 1.0e-3
                    Pr = 0.72

                    [ambient]
                    rho = 1.0
                    p = 1.0
                    u = 0.2
                    v = -0.1
                    w = 0.05

                    [ambient.perturbation]
                    type = "gaussian_pressure"
                    center = [0.5, 0.5, 0.5]
                    radius = 0.2
                    amplitude = 0.25

                    [domain]
                    type = "periodic_box"
                    xmin = 0.0
                    xmax = 1.0
                    ymin = 0.0
                    ymax = 1.0
                    zmin = 0.0
                    zmax = 1.0

                    [domain.mesh]
                    nx = 5
                    ny = 5
                    nz = 5
                    jitter = 0.12
                    seed = 7

                    [active_set]
                    enabled = false

                    [solver]
                    scheme = "ssprk2"
                    limiter = "barth_jespersen"

                    [output]
                    directory = $(repr(tmpdir))
                    write_final_vtkhdf = true
                    log_every = 0
                    """
                    res_exp = run_simulation!(parse_case_toml(deck_exp); backend = backend, verbose = false)
                    @test res_exp.steps_completed == 4
                    @test res_exp.n_cells == 125
                    @test res_exp.final_time > 0.0
                    @test abs(res_exp.final_totals[1] - res_exp.initial_totals[1]) / abs(res_exp.initial_totals[1]) < 1.0e-12
                    @test abs(res_exp.final_totals[2] - res_exp.initial_totals[2]) < 1.0e-12
                    @test abs(res_exp.final_totals[5] - res_exp.initial_totals[5]) / abs(res_exp.initial_totals[5]) < 1.0e-12
                    @test length(res_exp.written_files) == 1
                    @test isfile(res_exp.written_files[1])
                    HDF5.h5open(res_exp.written_files[1], "r") do f
                        @test read(f["VTKHDF/NumberOfCells"])[1] == 125
                        @test isapprox(read(f["VTKHDF/FieldData/Time"])[1], res_exp.final_time; atol = 1.0e-12)
                    end

                    deck_imex = replace(deck_exp, "scheme = \"ssprk2\"" => "scheme = \"imex_rk2\"", "name = \"bounded_ssprk2\"" => "name = \"bounded_imex_rk2\"", "write_final_vtkhdf = true" => "write_final_vtkhdf = false")
                    res_imex = run_simulation!(parse_case_toml(deck_imex); backend = backend, verbose = false)
                    @test res_imex.steps_completed == 4
                    @test abs(res_imex.final_totals[1] - res_imex.initial_totals[1]) / abs(res_imex.initial_totals[1]) < 1.0e-12
                    @test abs(res_imex.final_totals[5] - res_imex.initial_totals[5]) / abs(res_imex.initial_totals[5]) < 1.0e-12
                end
            end

            @testset "Gate 2: Unbounded Active-Set Mach 2.0 Sphere" begin
                mktempdir() do tmpdir
                    deck_sph = """
                    [simulation]
                    name = "unbounded_sphere_gate"
                    max_steps = 6
                    cfl = 0.4
                    max_planes = 64
                    max_vertices = 256

                    [fluid]
                    gamma = 1.4
                    R_gas = 1.0
                    mu = 0.0

                    [ambient]
                    rho = 1.0
                    p = 1.0
                    mach = 2.0

                    [domain]
                    type = "unbounded"

                    [[bodies]]
                    name = "sphere"
                    type = "sphere"
                    center = [0.0, 0.0, 0.0]
                    radius = 0.20
                    motion = "static"
                    wall_bc = "slip"

                    [active_set]
                    enabled = true
                    h0 = 0.07
                    growth_rate = 0.25
                    h_max = 0.30
                    collar_layers = 4
                    guard_hops = 2
                    prune_deadband_hops = 3
                    eps_grow = 5.0e-3
                    eps_prune = 1.0e-3
                    max_wake_distance = 1.0
                    lloyd_sweeps = 2
                    adapt_every = 2

                    [solver]
                    scheme = "imex"
                    limiter = "barth_jespersen"
                    pcg_rtol = 1.0e-8
                    pcg_max_iters = 200

                    [output]
                    directory = $(repr(tmpdir))
                    write_final_vtkhdf = true
                    log_every = 0
                    """
                    res = run_simulation!(parse_case_toml(deck_sph); backend = backend, verbose = false)
                    @test res.steps_completed == 6
                    @test res.n_cells > 100
                    @test res.active_set isa ActiveSetState
                    @test res.peak_pressure > 2.2
                    @test isfinite(res.final_totals[1]) && res.final_totals[1] > 0.0
                    @test length(res.written_files) == 1 && isfile(res.written_files[1])
                end
            end

            @testset "Gate 3: Unbounded 6-DOF Pitching Capsule (WALE + WMLES + IMEX)" begin
                mktempdir() do tmpdir
                    deck_cap = """
                    [simulation]
                    name = "capsule_6dof_gate"
                    max_steps = 5
                    dt_fixed = 0.005
                    max_planes = 64
                    max_vertices = 256

                    [fluid]
                    gamma = 1.4
                    R_gas = 1.0
                    mu = 2.0e-4
                    Pr = 0.72

                    [ambient]
                    rho = 1.0
                    p = 1.0
                    mach = 2.0

                    [domain]
                    type = "unbounded"

                    [[bodies]]
                    name = "capsule"
                    type = "capsule"
                    center = [0.0, 0.0, 0.0]
                    half_length = 0.13
                    radius = 0.08
                    pitch_deg = 25.0
                    motion = "6dof"
                    mass = 1.2
                    inertia_body = [0.007, 0.009, 0.009]
                    omega_body = [0.0, 0.0, -0.4]
                    lock_translation = [false, false, true]
                    lock_rotation = [true, true, false]
                    wall_bc = "wmles"

                    [active_set]
                    enabled = true
                    h0 = 0.06
                    growth_rate = 0.25
                    h_max = 0.28
                    collar_layers = 3
                    guard_hops = 2
                    prune_deadband_hops = 3
                    max_wake_distance = 0.9
                    lloyd_sweeps = 1
                    adapt_every = 3
                    mesh_motion = "body_blended"
                    body_blend_radius = 0.30

                    [solver]
                    scheme = "imex"
                    limiter = "barth_jespersen"
                    pcg_rtol = 1.0e-8
                    pcg_max_iters = 200

                    [turbulence]
                    model = "wale"
                    Cw = 0.325
                    Pr_t = 0.85
                    wmles_T_filter = 0.02

                    [output]
                    directory = $(repr(tmpdir))
                    write_final_vtkhdf = true
                    log_every = 0
                    include_mu_t = true
                    """
                    res = run_simulation!(parse_case_toml(deck_cap); backend = backend, verbose = false)
                    @test res.steps_completed == 5
                    @test res.max_gcl_residual < 1.0e-11
                    @test length(res.body_states) == 1
                    @test abs(res.body_forces[1][1]) > 1.0e-4
                    @test abs(res.body_torques[1][3]) > 1.0e-6
                    @test res.body_states[1].pos[1] != 0.0
                    @test res.peak_mu_t > 0.0
                    @test length(res.written_files) == 1 && isfile(res.written_files[1])
                    HDF5.h5open(res.written_files[1], "r") do f
                        @test haskey(f["VTKHDF/CellData"], "mu_t")
                    end
                end
            end

            @testset "Gate 4: Coarse-Wall WALE + WMLES Turbulent Channel (Body Force + IMEX)" begin
                repo_root = normpath(joinpath(@__DIR__, "..", ".."))
                case_chan = load_case_toml(joinpath(repo_root, "examples", "turbulent_channel_wmles.toml"))
                short_case = SimulationCase(
                    name = case_chan.name,
                    backend_name = case_chan.backend_name,
                    t_end = 0.0,
                    max_steps = 5,
                    dt_fixed = case_chan.dt_fixed,
                    dt_max = case_chan.dt_max,
                    cfl = case_chan.cfl,
                    eos = case_chan.eos,
                    ambient_state = case_chan.ambient_state,
                    open_bc = case_chan.open_bc,
                    wall_bc = case_chan.wall_bc,
                    perturbation = case_chan.perturbation,
                    domain = case_chan.domain,
                    mesh = case_chan.mesh,
                    bodies = case_chan.bodies,
                    active_set = case_chan.active_set,
                    solver = case_chan.solver,
                    turbulence = case_chan.turbulence,
                    wmles_T_filter = case_chan.wmles_T_filter,
                    body_force = case_chan.body_force,
                    output = OutputSpec(write_final_vtkhdf = false, log_every = 0),
                )
                res = run_simulation!(short_case; backend = backend, verbose = false)
                @test res.steps_completed == 5
                @test res.n_cells == 384
                @test res.max_cfl_a > 2.0
                @test res.peak_mu_t > 0.0
                @test abs(res.final_totals[1] - res.initial_totals[1]) / abs(res.initial_totals[1]) < 1.0e-12
            end
        end
    end
end
