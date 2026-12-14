using CUDA
using MPI
using Typhoon

"""
    parse_cli_args(args::Vector{String}) -> NamedTuple

Parse command-line arguments for `scripts/run_case.jl`:
`<case.toml> [--max-steps N] [--t-end T] [--backend auto|cpu|cuda] [--output-dir DIR] [--quiet]`.
"""
function parse_cli_args(args::Vector{String})
    isempty(args) && error("Usage: julia --project=/workspace scripts/run_case.jl <case.toml> [--max-steps N] [--t-end T] [--backend auto|cpu|cuda] [--output-dir DIR] [--quiet]")
    case_path = ""
    max_steps_override = nothing
    t_end_override = nothing
    backend_override = nothing
    output_dir_override = nothing
    verbose = true

    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--max-steps"
            i += 1
            i <= length(args) || error("--max-steps requires an integer argument.")
            max_steps_override = parse(Int, args[i])
        elseif arg == "--t-end"
            i += 1
            i <= length(args) || error("--t-end requires a numeric argument.")
            t_end_override = parse(Float64, args[i])
        elseif arg == "--backend"
            i += 1
            i <= length(args) || error("--backend requires one of: auto, cpu, cuda.")
            backend_override = lowercase(strip(args[i]))
        elseif arg == "--output-dir"
            i += 1
            i <= length(args) || error("--output-dir requires a directory path.")
            output_dir_override = args[i]
        elseif arg == "--quiet"
            verbose = false
        elseif startswith(arg, "-")
            error("Unknown option: $arg")
        else
            isempty(case_path) || error("Multiple case paths supplied: $case_path and $arg")
            case_path = arg
        end
        i += 1
    end

    isempty(case_path) && error("Missing required <case.toml> path.")
    return (
        case_path = case_path,
        max_steps = max_steps_override,
        t_end = t_end_override,
        backend = backend_override,
        output_dir = output_dir_override,
        verbose = verbose,
    )
end

function apply_cli_overrides(case::SimulationCase, cli)
    out = case.output
    if cli.output_dir !== nothing
        out = OutputSpec(
            directory = cli.output_dir,
            prefix = out.prefix,
            vtkhdf_every = out.vtkhdf_every,
            write_final_vtkhdf = out.write_final_vtkhdf,
            log_every = out.log_every,
            include_mu_t = out.include_mu_t,
        )
    end
    return SimulationCase(
        name = case.name,
        backend_name = cli.backend === nothing ? case.backend_name : cli.backend,
        use_mpi = case.use_mpi,
        t_end = cli.t_end === nothing ? case.t_end : cli.t_end,
        max_steps = cli.max_steps === nothing ? case.max_steps : cli.max_steps,
        dt_fixed = case.dt_fixed,
        dt_max = case.dt_max,
        cfl = case.cfl,
        max_planes = case.max_planes,
        max_vertices = case.max_vertices,
        eos = case.eos,
        ambient_state = case.ambient_state,
        open_bc = case.open_bc,
        wall_bc = case.wall_bc,
        perturbation = case.perturbation,
        domain = case.domain,
        mesh = case.mesh,
        bodies = case.bodies,
        active_set = case.active_set,
        resolution = case.resolution,
        solver = case.solver,
        turbulence = case.turbulence,
        wmles_T_filter = case.wmles_T_filter,
        body_force = case.body_force,
        output = out,
    )
end

function main()
    cli = parse_cli_args(ARGS)
    if CUDA.functional()
        CUDA.allowscalar(false)
    end

    launched_under_mpi = haskey(ENV, "OMPI_COMM_WORLD_SIZE") ||
        haskey(ENV, "PMI_SIZE") ||
        haskey(ENV, "PMIX_SIZE")

    comm = nothing
    if launched_under_mpi
        MPI.Initialized() || MPI.Init()
        comm = MPI.COMM_WORLD
        bind_mpi_gpu_device!(comm)
    end

    case = apply_cli_overrides(load_case_toml(cli.case_path), cli)
    result = run_simulation!(case; comm = comm, verbose = cli.verbose)

    if comm !== nothing
        if MPI.Comm_rank(comm) == 0 && cli.verbose
            println("[typhoon] Written files: $(length(result.written_files))")
        end
        MPI.Barrier(comm)
        MPI.Finalize()
    elseif cli.verbose
        println("[typhoon] Written files: $(length(result.written_files))")
    end
    return nothing
end

main()
