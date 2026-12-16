const ALLOWED_TOP_LEVEL_KEYS = Set([
    "simulation",
    "parallel",
    "fluid",
    "ambient",
    "domain",
    "wall",
    "bodies",
    "active_set",
    "resolution",
    "solver",
    "turbulence",
    "output",
])

const ALLOWED_SIMULATION_KEYS = Set([
    "name",
    "t_end",
    "max_steps",
    "dt_fixed",
    "dt_max",
    "cfl",
    "max_planes",
    "max_vertices",
])

const ALLOWED_PARALLEL_KEYS = Set([
    "backend",
    "use_mpi",
])

const ALLOWED_FLUID_KEYS = Set([
    "gamma",
    "R_gas",
    "mu",
    "Pr",
])

const ALLOWED_AMBIENT_KEYS = Set([
    "rho",
    "p",
    "u",
    "v",
    "w",
    "mach",
    "alpha_deg",
    "beta_deg",
    "open_bc",
    "perturbation",
])

const ALLOWED_PERTURBATION_KEYS = Set([
    "type",
    "center",
    "radius",
    "amplitude",
    "rho_amplitude",
    "u0",
    "L",
    "u_bulk",
    "perturbation_amp",
])

const ALLOWED_DOMAIN_KEYS = Set([
    "type",
    "xmin",
    "xmax",
    "ymin",
    "ymax",
    "zmin",
    "zmax",
    "tag_xmin",
    "tag_xmax",
    "tag_ymin",
    "tag_ymax",
    "tag_zmin",
    "tag_zmax",
    "x_tag",
    "y_tag",
    "z_tag",
    "flow_axis",
    "inlet_tag",
    "outlet_tag",
    "wall_tag",
    "extra_portals",
    "mesh",
])

const ALLOWED_PORTAL_KEYS = Set([
    "point",
    "normal",
    "tag",
])

const ALLOWED_MESH_KEYS = Set([
    "nx",
    "ny",
    "nz",
    "jitter",
    "seed",
    "lloyd_sweeps",
    "mesh_motion",
])

const ALLOWED_WALL_KEYS = Set([
    "type",
    "velocity",
    "is_isothermal",
    "wall_temperature",
    "kappa_vk",
    "B_log",
    "Pr_t",
    "tol",
    "max_iters",
])

const ALLOWED_BODY_KEYS = Set([
    "name",
    "type",
    "center",
    "radius",
    "axis",
    "half_length",
    "point",
    "normal",
    "pitch_deg",
    "axis_angle",
    "quat",
    "motion",
    "velocity",
    "omega_body",
    "mass",
    "inertia_body",
    "gravity",
    "lock_translation",
    "lock_rotation",
    "wall_bc",
])

const ALLOWED_ACTIVE_SET_KEYS = Set([
    "enabled",
    "h0",
    "growth_rate",
    "h_max",
    "collar_layers",
    "guard_hops",
    "prune_deadband_hops",
    "eps_grow",
    "eps_prune",
    "prune_hyst_steps",
    "ambient_clip_factor",
    "ambient_clear_factor",
    "dedup_factor",
    "sliver_min_factor",
    "far_coarsen_factor",
    "max_wake_distance",
    "lloyd_sweeps",
    "lloyd_beta",
    "adapt_every",
    "enable_spawn",
    "enable_prune",
    "enable_sliver_cull",
    "enable_body_refine",
    "enable_far_coarsen",
    "mesh_motion",
    "body_blend_radius",
    "bootstrap_region_center",
    "bootstrap_region_radius",
    "L_ref",
    "U_ref",
])

const ALLOWED_RESOLUTION_KEYS = Set([
    "preset",
    "base_flow_tol",
    "wall_model",
    "bl_cells",
    "shock_capturing",
    "feature_cells",
    "wake_decay",
    "sgs_model",
    "max_cells",
    "h_min",
    "h_max",
])

const ALLOWED_SOLVER_KEYS = Set([
    "scheme",
    "limiter",
    "venkatakrishnan_k",
    "ma_limit",
    "cfl_stiff_lo",
    "cfl_stiff_hi",
    "sigma_p_lo",
    "sigma_p_hi",
    "eps_omega",
    "shock_dilation_rings",
    "picard_iters",
    "pcg_rtol",
    "pcg_atol",
    "pcg_max_iters",
    "preconditioner",
    "cfl_conv",
    "cfl_exp",
])

const ALLOWED_TURBULENCE_KEYS = Set([
    "model",
    "Cw",
    "Pr_t",
    "eps_wale",
    "wmles_T_filter",
    "body_force",
])

const ALLOWED_OUTPUT_KEYS = Set([
    "directory",
    "prefix",
    "vtkhdf_every",
    "write_final_vtkhdf",
    "log_every",
    "include_mu_t",
])

"""
    PerturbationSpec

Initial-condition perturbation applied on top of the uniform ambient flow state
at `t = 0`.
"""
struct PerturbationSpec
    kind::Symbol
    center::NTuple{3, Float64}
    radius::Float64
    amplitude::Float64
    rho_amplitude::Float64
    u0::Float64
    length_scale::Float64
end

function PerturbationSpec(;
    kind::Symbol = :none,
    center::NTuple{3, Real} = (0.0, 0.0, 0.0),
    radius::Real = 0.25,
    amplitude::Real = 0.0,
    rho_amplitude::Real = 0.0,
    u0::Real = 0.0,
    length_scale::Real = 1.0,
)
    kind in (:none, :gaussian_pressure, :taylor_green, :channel_poiseuille) ||
        throw(ArgumentError("Unsupported perturbation kind=$(repr(kind))."))
    Float64(radius) > 0.0 || throw(ArgumentError("PerturbationSpec requires radius > 0."))
    Float64(length_scale) > 0.0 || throw(ArgumentError("PerturbationSpec requires length_scale > 0."))
    return PerturbationSpec(
        kind,
        (Float64(center[1]), Float64(center[2]), Float64(center[3])),
        Float64(radius),
        Float64(amplitude),
        Float64(rho_amplitude),
        Float64(u0),
        Float64(length_scale),
    )
end

"""
    MeshInitSpec

Initial generator cloud parameters for bounded `DomainBounds` simulations when
active-set bootstrap is disabled.
"""
struct MeshInitSpec
    nx::Int
    ny::Int
    nz::Int
    jitter::Float64
    seed::Int
    lloyd_sweeps::Int
    mesh_motion::Symbol
end

function MeshInitSpec(;
    nx::Integer = 8,
    ny::Integer = 8,
    nz::Integer = 8,
    jitter::Real = 0.0,
    seed::Integer = 42,
    lloyd_sweeps::Integer = 0,
    mesh_motion::Symbol = :auto,
)
    nx >= 1 && ny >= 1 && nz >= 1 || throw(ArgumentError("MeshInitSpec requires nx, ny, nz >= 1."))
    jf = Float64(jitter)
    0.0 <= jf <= 0.35 || throw(ArgumentError("MeshInitSpec requires 0.0 <= jitter <= 0.35."))
    lloyd_sweeps >= 0 || throw(ArgumentError("MeshInitSpec requires lloyd_sweeps >= 0."))
    mesh_motion in (:auto, :static, :lagrangian, :body_blended) ||
        throw(ArgumentError("Unsupported mesh_motion=$(repr(mesh_motion))."))
    return MeshInitSpec(Int(nx), Int(ny), Int(nz), jf, Int(seed), Int(lloyd_sweeps), mesh_motion)
end

"""
    BodySpec

High-level solid body descriptor pairing geometry (`inner_sdf`), motion model
(`:static`, `:prescribed`, or `:dof6`), rigid-body state (`RigidBody6DOF`), and
optional solid-wall boundary-condition override.
"""
struct BodySpec
    name::String
    inner_sdf::AbstractFluidSDF
    use_rigid_wrapper::Bool
    motion::Symbol
    rigid_body::RigidBody6DOF
    wall_bc::Union{Nothing, AbstractWallBC}
end

function BodySpec(;
    name::AbstractString = "body",
    inner_sdf::AbstractFluidSDF,
    use_rigid_wrapper::Bool = false,
    motion::Symbol = :static,
    rigid_body::RigidBody6DOF = RigidBody6DOF(),
    wall_bc::Union{Nothing, AbstractWallBC} = nothing,
)
    motion in (:static, :prescribed, :dof6) ||
        throw(ArgumentError("Unsupported body motion=$(repr(motion)). Expected :static, :prescribed, or :dof6."))
    return BodySpec(String(name), inner_sdf, use_rigid_wrapper, motion, rigid_body, wall_bc)
end

"""
    ActiveSetRunSpec

Runtime configuration for zero-outer-box self-growing active-set simulations,
combining `ActiveSetConfig` with adaptation cadence, mesh motion strategy, and
bootstrap region parameters.
"""
struct ActiveSetRunSpec
    enabled::Bool
    config::ActiveSetConfig
    adapt_every::Int
    enable_spawn::Bool
    enable_prune::Bool
    enable_sliver_cull::Bool
    enable_body_refine::Bool
    enable_far_coarsen::Bool
    mesh_motion::Symbol
    body_blend_radius::Float64
    bootstrap_region_center::NTuple{3, Float64}
    bootstrap_region_radius::Float64
    L_ref::Float64
    U_ref::Float64
end

function ActiveSetRunSpec(;
    enabled::Bool = true,
    config::ActiveSetConfig = ActiveSetConfig(),
    adapt_every::Integer = 1,
    enable_spawn::Bool = true,
    enable_prune::Bool = true,
    enable_sliver_cull::Bool = true,
    enable_body_refine::Bool = true,
    enable_far_coarsen::Bool = true,
    mesh_motion::Symbol = :auto,
    body_blend_radius::Real = 0.0,
    bootstrap_region_center::NTuple{3, Real} = (0.0, 0.0, 0.0),
    bootstrap_region_radius::Real = 0.0,
    L_ref::Real = 1.0,
    U_ref::Real = 0.0,
)
    adapt_every >= 0 || throw(ArgumentError("ActiveSetRunSpec requires adapt_every >= 0."))
    mesh_motion in (:auto, :static, :lagrangian, :body_blended) ||
        throw(ArgumentError("Unsupported active_set mesh_motion=$(repr(mesh_motion))."))
    Float64(body_blend_radius) >= 0.0 || throw(ArgumentError("ActiveSetRunSpec requires body_blend_radius >= 0."))
    Float64(bootstrap_region_radius) >= 0.0 || throw(ArgumentError("ActiveSetRunSpec requires bootstrap_region_radius >= 0."))
    Float64(L_ref) > 0.0 || throw(ArgumentError("ActiveSetRunSpec requires L_ref > 0."))
    Float64(U_ref) >= 0.0 || throw(ArgumentError("ActiveSetRunSpec requires U_ref >= 0."))
    return ActiveSetRunSpec(
        enabled,
        config,
        Int(adapt_every),
        enable_spawn,
        enable_prune,
        enable_sliver_cull,
        enable_body_refine,
        enable_far_coarsen,
        mesh_motion,
        Float64(body_blend_radius),
        (
            Float64(bootstrap_region_center[1]),
            Float64(bootstrap_region_center[2]),
            Float64(bootstrap_region_center[3]),
        ),
        Float64(bootstrap_region_radius),
        Float64(L_ref),
        Float64(U_ref),
    )
end

"""
    SolverSpec

Numerical integration and flux-reconstruction parameters controlling explicit
(`:explicit`, `:ssprk2`) and unified IMEX (`:imex`, `:imex_rk2`) time stepping.
"""
struct SolverSpec
    scheme::Symbol
    limiter::AbstractSlopeLimiter
    ma_limit::Float64
    cfl_stiff_lo::Float64
    cfl_stiff_hi::Float64
    sigma_p_lo::Float64
    sigma_p_hi::Float64
    eps_omega::Float64
    shock_dilation_rings::Int
    picard_iters::Int
    pcg_rtol::Float64
    pcg_atol::Float64
    pcg_max_iters::Int
    cfl_conv::Float64
    cfl_exp::Float64
    preconditioner::Symbol
end

function SolverSpec(;
    scheme::Symbol = :imex,
    limiter::AbstractSlopeLimiter = BarthJespersenLimiter(),
    ma_limit::Real = 0.3,
    cfl_stiff_lo::Real = 0.5,
    cfl_stiff_hi::Real = 1.0,
    sigma_p_lo::Real = 0.05,
    sigma_p_hi::Real = 0.25,
    eps_omega::Real = 1.0e-12,
    shock_dilation_rings::Integer = 1,
    picard_iters::Integer = 0,
    pcg_rtol::Real = 1.0e-10,
    pcg_atol::Real = 1.0e-14,
    pcg_max_iters::Integer = 500,
    cfl_conv::Real = 0.4,
    cfl_exp::Real = 0.4,
    preconditioner::Symbol = :auto,
)
    scheme in (:explicit, :ssprk2, :imex, :imex_rk2) ||
        throw(ArgumentError("Unsupported solver scheme=$(repr(scheme)). Expected :explicit, :ssprk2, :imex, or :imex_rk2."))
    preconditioner in (:auto, :amg, :jacobi) ||
        throw(ArgumentError("Unsupported solver preconditioner=$(repr(preconditioner)). Expected :auto, :amg, or :jacobi."))
    Float64(ma_limit) >= 0.0 || throw(ArgumentError("SolverSpec requires ma_limit >= 0."))
    Float64(cfl_stiff_hi) > Float64(cfl_stiff_lo) || throw(ArgumentError("SolverSpec requires cfl_stiff_hi > cfl_stiff_lo."))
    Float64(sigma_p_hi) > Float64(sigma_p_lo) || throw(ArgumentError("SolverSpec requires sigma_p_hi > sigma_p_lo."))
    Float64(eps_omega) > 0.0 || throw(ArgumentError("SolverSpec requires eps_omega > 0."))
    shock_dilation_rings >= 0 || throw(ArgumentError("SolverSpec requires shock_dilation_rings >= 0."))
    picard_iters >= 0 || throw(ArgumentError("SolverSpec requires picard_iters >= 0."))
    pcg_max_iters > 0 || throw(ArgumentError("SolverSpec requires pcg_max_iters > 0."))
    Float64(cfl_conv) > 0.0 || throw(ArgumentError("SolverSpec requires cfl_conv > 0."))
    Float64(cfl_exp) > 0.0 || throw(ArgumentError("SolverSpec requires cfl_exp > 0."))
    return SolverSpec(
        scheme,
        limiter,
        Float64(ma_limit),
        Float64(cfl_stiff_lo),
        Float64(cfl_stiff_hi),
        Float64(sigma_p_lo),
        Float64(sigma_p_hi),
        Float64(eps_omega),
        Int(shock_dilation_rings),
        Int(picard_iters),
        Float64(pcg_rtol),
        Float64(pcg_atol),
        Int(pcg_max_iters),
        Float64(cfl_conv),
        Float64(cfl_exp),
        preconditioner,
    )
end

"""
    OutputSpec

Output cadence and destination configuration for VTKHDF snapshots and progress
telemetry logging.
"""
struct OutputSpec
    directory::String
    prefix::String
    vtkhdf_every::Int
    write_final_vtkhdf::Bool
    log_every::Int
    include_mu_t::Bool
end

function OutputSpec(;
    directory::AbstractString = "outputs",
    prefix::AbstractString = "",
    vtkhdf_every::Integer = 0,
    write_final_vtkhdf::Bool = false,
    log_every::Integer = 10,
    include_mu_t::Bool = true,
)
    vtkhdf_every >= 0 || throw(ArgumentError("OutputSpec requires vtkhdf_every >= 0."))
    log_every >= 0 || throw(ArgumentError("OutputSpec requires log_every >= 0."))
    return OutputSpec(
        String(directory),
        String(prefix),
        Int(vtkhdf_every),
        write_final_vtkhdf,
        Int(log_every),
        include_mu_t,
    )
end

"""
    SimulationCase

Complete, validated high-level `typhoon` case description constructible either
directly in Julia or from a TOML input deck via `load_case_toml` /
`parse_case_toml`.
"""
struct SimulationCase
    name::String
    backend_name::String
    use_mpi::Bool
    t_end::Float64
    max_steps::Int
    dt_fixed::Float64
    dt_max::Float64
    cfl::Float64
    max_planes::Int
    max_vertices::Int
    eos::IdealGasEOS
    ambient_state::NTuple{5, Float64}
    open_bc::AbstractOpenBC
    wall_bc::AbstractWallBC
    perturbation::PerturbationSpec
    domain::AbstractDomain
    mesh::MeshInitSpec
    bodies::Vector{BodySpec}
    active_set::ActiveSetRunSpec
    resolution::Union{Nothing, ResolutionConfig}
    solver::SolverSpec
    turbulence::AbstractTurbulenceModel
    wmles_T_filter::Float64
    body_force::NTuple{3, Float64}
    output::OutputSpec
end

function SimulationCase(;
    name::AbstractString = "typhoon_case",
    backend_name::AbstractString = "auto",
    use_mpi::Bool = false,
    t_end::Real = 0.0,
    max_steps::Integer = 100,
    dt_fixed::Real = 0.0,
    dt_max::Real = Inf,
    cfl::Real = 0.4,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
    eos::IdealGasEOS = IdealGasEOS(),
    ambient_state::NTuple{5, Real} = (1.0, 0.0, 0.0, 0.0, 1.0),
    open_bc::Union{Nothing, AbstractOpenBC} = nothing,
    wall_bc::AbstractWallBC = SlipAdiabaticWallBC(),
    perturbation::PerturbationSpec = PerturbationSpec(),
    domain::AbstractDomain = unbounded_domain(),
    mesh::MeshInitSpec = MeshInitSpec(),
    bodies::AbstractVector{BodySpec} = BodySpec[],
    active_set::Union{Nothing, ActiveSetRunSpec} = nothing,
    resolution::Union{Nothing, ResolutionConfig} = nothing,
    solver::SolverSpec = SolverSpec(),
    turbulence::AbstractTurbulenceModel = NoTurbulenceModel(),
    wmles_T_filter::Real = 0.0,
    body_force::NTuple{3, Real} = (0.0, 0.0, 0.0),
    output::OutputSpec = OutputSpec(),
)
    bname = lowercase(String(backend_name))
    bname in ("auto", "cpu", "cuda") ||
        throw(ArgumentError("Unsupported backend=$(repr(backend_name)). Expected \"auto\", \"cpu\", or \"cuda\"."))
    Float64(t_end) >= 0.0 || throw(ArgumentError("SimulationCase requires t_end >= 0."))
    max_steps >= 0 || throw(ArgumentError("SimulationCase requires max_steps >= 0."))
    Float64(dt_fixed) >= 0.0 || throw(ArgumentError("SimulationCase requires dt_fixed >= 0."))
    Float64(dt_max) > 0.0 || throw(ArgumentError("SimulationCase requires dt_max > 0."))
    Float64(cfl) > 0.0 || throw(ArgumentError("SimulationCase requires cfl > 0."))
    max_planes >= 16 || throw(ArgumentError("SimulationCase requires max_planes >= 16."))
    max_vertices >= 32 || throw(ArgumentError("SimulationCase requires max_vertices >= 32."))
    Float64(wmles_T_filter) >= 0.0 || throw(ArgumentError("SimulationCase requires wmles_T_filter >= 0."))

    amb = (
        Float64(ambient_state[1]),
        Float64(ambient_state[2]),
        Float64(ambient_state[3]),
        Float64(ambient_state[4]),
        Float64(ambient_state[5]),
    )
    amb[1] > 0.0 || throw(ArgumentError("SimulationCase requires ambient rho > 0."))
    amb[5] > 0.0 || throw(ArgumentError("SimulationCase requires ambient p > 0."))

    resolved_open_bc = open_bc === nothing ? UniformOpenBC(amb[1], amb[2], amb[3], amb[4], amb[5]) : open_bc
    resolved_as = active_set === nothing ? ActiveSetRunSpec(; enabled = has_unbounded_axis(domain)) : active_set

    if has_unbounded_axis(domain) && !resolved_as.enabled
        throw(ArgumentError("Unbounded domains require active_set.enabled = true."))
    end

    resolved_prefix = isempty(output.prefix) ? String(name) : output.prefix
    resolved_output = OutputSpec(
        directory = output.directory,
        prefix = resolved_prefix,
        vtkhdf_every = output.vtkhdf_every,
        write_final_vtkhdf = output.write_final_vtkhdf,
        log_every = output.log_every,
        include_mu_t = output.include_mu_t,
    )

    return SimulationCase(
        String(name),
        bname,
        use_mpi,
        Float64(t_end),
        Int(max_steps),
        Float64(dt_fixed),
        Float64(dt_max),
        Float64(cfl),
        Int(max_planes),
        Int(max_vertices),
        eos,
        amb,
        resolved_open_bc,
        wall_bc,
        perturbation,
        domain,
        mesh,
        collect(BodySpec, bodies),
        resolved_as,
        resolution,
        solver,
        turbulence,
        Float64(wmles_T_filter),
        (Float64(body_force[1]), Float64(body_force[2]), Float64(body_force[3])),
        resolved_output,
    )
end

"""
    SimulationResult

Summary telemetry and final state returned by `run_simulation!`.
"""
struct SimulationResult{ES <: EulerState}
    name::String
    steps_completed::Int
    final_time::Float64
    n_cells::Int
    max_gcl_residual::Float64
    max_cfl_a::Float64
    max_pcg_iters::Int
    peak_pressure::Float64
    peak_mu_t::Float64
    initial_totals::NTuple{5, Float64}
    final_totals::NTuple{5, Float64}
    body_states::Vector{RigidBody6DOF}
    body_forces::Vector{NTuple{3, Float64}}
    body_torques::Vector{NTuple{3, Float64}}
    written_files::Vector{String}
    wall_seconds::Float64
    state::ES
    active_set::Union{Nothing, ActiveSetState}
    budget_scale::Float64
end

function validate_allowed_keys(tbl::AbstractDict, allowed::Set{String}, section::AbstractString)
    for key in keys(tbl)
        ks = String(key)
        if !(ks in allowed)
            throw(ArgumentError("Unknown key $(repr(ks)) in section [$section]."))
        end
    end
    return nothing
end

function parse_float_value(val, field::AbstractString)
    if val isa Real
        return Float64(val)
    elseif val isa AbstractString
        s = lowercase(strip(val))
        if s == "inf" || s == "+inf"
            return Inf
        elseif s == "-inf"
            return -Inf
        end
    end
    throw(ArgumentError("Expected numeric value for $field, got $(typeof(val))."))
end

function parse_int_value(val, field::AbstractString)
    if val isa Integer && !(val isa Bool)
        return Int(val)
    end
    throw(ArgumentError("Expected integer value for $field, got $(typeof(val))."))
end

function parse_bool_value(val, field::AbstractString)
    val isa Bool || throw(ArgumentError("Expected boolean value for $field, got $(typeof(val))."))
    return val
end

function parse_vec3_float(val, field::AbstractString)
    val isa AbstractVector && length(val) == 3 ||
        throw(ArgumentError("Expected 3-element numeric array for $field."))
    return (
        parse_float_value(val[1], "$field[1]"),
        parse_float_value(val[2], "$field[2]"),
        parse_float_value(val[3], "$field[3]"),
    )
end

function parse_vec3_bool(val, field::AbstractString)
    val isa AbstractVector && length(val) == 3 ||
        throw(ArgumentError("Expected 3-element boolean array for $field."))
    return (
        parse_bool_value(val[1], "$field[1]"),
        parse_bool_value(val[2], "$field[2]"),
        parse_bool_value(val[3], "$field[3]"),
    )
end

function parse_face_tag(val, field::AbstractString)
    val isa AbstractString || throw(ArgumentError("Expected string face tag for $field."))
    s = lowercase(strip(val))
    if s == "solid_wall" || s == "wall"
        return FACE_SOLID_WALL
    elseif s == "periodic"
        return FACE_PERIODIC
    elseif s == "open"
        return FACE_OPEN
    else
        throw(ArgumentError("Unsupported face tag $(repr(val)) for $field. Expected \"solid_wall\", \"periodic\", or \"open\"."))
    end
end

function parse_portal_planes(raw_list)
    raw_list isa AbstractVector || throw(ArgumentError("domain.extra_portals must be an array of tables."))
    portals = PortalPlane[]
    for (idx, item) in enumerate(raw_list)
        item isa AbstractDict || throw(ArgumentError("domain.extra_portals[$idx] must be a table."))
        validate_allowed_keys(item, ALLOWED_PORTAL_KEYS, "domain.extra_portals[$idx]")
        haskey(item, "point") || throw(ArgumentError("domain.extra_portals[$idx] requires 'point'."))
        haskey(item, "normal") || throw(ArgumentError("domain.extra_portals[$idx] requires 'normal'."))
        pt = parse_vec3_float(item["point"], "domain.extra_portals[$idx].point")
        nrm = parse_vec3_float(item["normal"], "domain.extra_portals[$idx].normal")
        tag = parse_face_tag(get(item, "tag", "open"), "domain.extra_portals[$idx].tag")
        tag == FACE_PERIODIC && throw(ArgumentError("extra_portals[$idx].tag cannot be \"periodic\"."))
        push!(portals, portal_plane_from_point_normal(pt[1], pt[2], pt[3], nrm[1], nrm[2], nrm[3], tag))
    end
    return Tuple(portals)
end

function parse_wall_bc_spec(raw, section::AbstractString)
    if raw isa AbstractString
        kind = lowercase(strip(raw))
        if kind == "slip"
            return SlipAdiabaticWallBC()
        elseif kind == "noslip_adiabatic"
            return NoSlipAdiabaticWallBC()
        elseif kind == "wmles"
            return AlgebraicWMLESWallBC()
        elseif kind == "noslip_isothermal"
            throw(ArgumentError("Section [$section] with type=\"noslip_isothermal\" must be a table specifying wall_temperature."))
        else
            throw(ArgumentError("Unsupported wall BC $(repr(raw)) in [$section]. Expected \"slip\", \"noslip_adiabatic\", \"noslip_isothermal\", or \"wmles\"."))
        end
    elseif raw isa AbstractDict
        validate_allowed_keys(raw, ALLOWED_WALL_KEYS, section)
        kind = lowercase(strip(String(get(raw, "type", "slip"))))
        vel = haskey(raw, "velocity") ? parse_vec3_float(raw["velocity"], "$section.velocity") : (0.0, 0.0, 0.0)
        if kind == "slip"
            return SlipAdiabaticWallBC()
        elseif kind == "noslip_adiabatic"
            return NoSlipAdiabaticWallBC(vel[1], vel[2], vel[3])
        elseif kind == "noslip_isothermal"
            haskey(raw, "wall_temperature") ||
                throw(ArgumentError("Isothermal wall in [$section] requires wall_temperature > 0."))
            tw = parse_float_value(raw["wall_temperature"], "$section.wall_temperature")
            tw > 0.0 || throw(ArgumentError("$section.wall_temperature must be > 0."))
            return NoSlipIsothermalWallBC(vel[1], vel[2], vel[3], tw)
        elseif kind == "wmles"
            is_iso = parse_bool_value(get(raw, "is_isothermal", haskey(raw, "wall_temperature")), "$section.is_isothermal")
            tw = haskey(raw, "wall_temperature") ? parse_float_value(raw["wall_temperature"], "$section.wall_temperature") : 0.0
            return AlgebraicWMLESWallBC(
                ux = vel[1],
                uy = vel[2],
                uz = vel[3],
                is_isothermal = is_iso,
                T_wall = tw,
                kappa_vk = parse_float_value(get(raw, "kappa_vk", 0.41), "$section.kappa_vk"),
                B_log = parse_float_value(get(raw, "B_log", 5.2), "$section.B_log"),
                Pr_t = parse_float_value(get(raw, "Pr_t", 0.85), "$section.Pr_t"),
                tol = parse_float_value(get(raw, "tol", 1.0e-10), "$section.tol"),
                max_iters = parse_int_value(get(raw, "max_iters", 40), "$section.max_iters"),
            )
        else
            throw(ArgumentError("Unsupported wall BC type $(repr(kind)) in [$section]."))
        end
    else
        throw(ArgumentError("Section [$section] must be a string or table."))
    end
end

function parse_domain_section(dom_tbl::AbstractDict)
    validate_allowed_keys(dom_tbl, ALLOWED_DOMAIN_KEYS, "domain")
    dtype = lowercase(strip(String(get(dom_tbl, "type", "unbounded"))))
    extra_portals = haskey(dom_tbl, "extra_portals") ? parse_portal_planes(dom_tbl["extra_portals"]) : ()

    domain = if dtype == "unbounded"
        unbounded_domain(; extra_portals = extra_portals)
    elseif dtype == "unbounded_slab"
        zmin = parse_float_value(get(dom_tbl, "zmin", 0.0), "domain.zmin")
        zmax = parse_float_value(get(dom_tbl, "zmax", 0.02), "domain.zmax")
        z_tag = parse_face_tag(get(dom_tbl, "z_tag", "periodic"), "domain.z_tag")
        unbounded_slab_domain(zmin, zmax; z_tag = z_tag, extra_portals = extra_portals)
    elseif dtype == "unbounded_channel"
        ymin = parse_float_value(get(dom_tbl, "ymin", -1.0), "domain.ymin")
        ymax = parse_float_value(get(dom_tbl, "ymax", 1.0), "domain.ymax")
        zmin = parse_float_value(get(dom_tbl, "zmin", 0.0), "domain.zmin")
        zmax = parse_float_value(get(dom_tbl, "zmax", 0.05), "domain.zmax")
        y_tag = parse_face_tag(get(dom_tbl, "y_tag", "solid_wall"), "domain.y_tag")
        z_tag = parse_face_tag(get(dom_tbl, "z_tag", "periodic"), "domain.z_tag")
        unbounded_channel_domain(ymin, ymax, zmin, zmax; y_tag = y_tag, z_tag = z_tag, extra_portals = extra_portals)
    else
        xmin = parse_float_value(get(dom_tbl, "xmin", 0.0), "domain.xmin")
        xmax = parse_float_value(get(dom_tbl, "xmax", 1.0), "domain.xmax")
        ymin = parse_float_value(get(dom_tbl, "ymin", 0.0), "domain.ymin")
        ymax = parse_float_value(get(dom_tbl, "ymax", 1.0), "domain.ymax")
        zmin = parse_float_value(get(dom_tbl, "zmin", 0.0), "domain.zmin")
        zmax = parse_float_value(get(dom_tbl, "zmax", 1.0), "domain.zmax")

        if dtype == "periodic_box"
            DomainBounds(
                xmin, xmax, ymin, ymax, zmin, zmax;
                tag_xmin = FACE_PERIODIC, tag_xmax = FACE_PERIODIC,
                tag_ymin = FACE_PERIODIC, tag_ymax = FACE_PERIODIC,
                tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC,
                extra_portals = extra_portals,
            )
        elseif dtype == "closed_box"
            DomainBounds(
                xmin, xmax, ymin, ymax, zmin, zmax;
                tag_xmin = FACE_SOLID_WALL, tag_xmax = FACE_SOLID_WALL,
                tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_SOLID_WALL,
                tag_zmin = FACE_SOLID_WALL, tag_zmax = FACE_SOLID_WALL,
                extra_portals = extra_portals,
            )
        elseif dtype == "extruded_slab"
            xt = parse_face_tag(get(dom_tbl, "x_tag", "periodic"), "domain.x_tag")
            yt = parse_face_tag(get(dom_tbl, "y_tag", "periodic"), "domain.y_tag")
            zt = parse_face_tag(get(dom_tbl, "z_tag", "periodic"), "domain.z_tag")
            DomainBounds(
                xmin, xmax, ymin, ymax, zmin, zmax;
                tag_xmin = xt, tag_xmax = xt,
                tag_ymin = yt, tag_ymax = yt,
                tag_zmin = zt, tag_zmax = zt,
                extra_portals = extra_portals,
            )
        elseif dtype == "duct"
            axis_str = lowercase(strip(String(get(dom_tbl, "flow_axis", "x"))))
            flow_axis = axis_str == "x" ? :x : axis_str == "y" ? :y : axis_str == "z" ? :z :
                throw(ArgumentError("Unsupported domain.flow_axis=$(repr(axis_str)). Expected \"x\", \"y\", or \"z\"."))
            inlet_tag = parse_face_tag(get(dom_tbl, "inlet_tag", "open"), "domain.inlet_tag")
            outlet_tag = parse_face_tag(get(dom_tbl, "outlet_tag", "open"), "domain.outlet_tag")
            wall_tag = parse_face_tag(get(dom_tbl, "wall_tag", "solid_wall"), "domain.wall_tag")
            base_duct = duct_domain(
                xmin, xmax, ymin, ymax, zmin, zmax;
                flow_axis = flow_axis,
                inlet_tag = inlet_tag,
                outlet_tag = outlet_tag,
                wall_tag = wall_tag,
            )
            DomainBounds(
                xmin, xmax, ymin, ymax, zmin, zmax;
                tag_xmin = base_duct.tag_xmin, tag_xmax = base_duct.tag_xmax,
                tag_ymin = base_duct.tag_ymin, tag_ymax = base_duct.tag_ymax,
                tag_zmin = base_duct.tag_zmin, tag_zmax = base_duct.tag_zmax,
                extra_portals = extra_portals,
            )
        elseif dtype == "box"
            DomainBounds(
                xmin, xmax, ymin, ymax, zmin, zmax;
                tag_xmin = parse_face_tag(get(dom_tbl, "tag_xmin", "solid_wall"), "domain.tag_xmin"),
                tag_xmax = parse_face_tag(get(dom_tbl, "tag_xmax", "solid_wall"), "domain.tag_xmax"),
                tag_ymin = parse_face_tag(get(dom_tbl, "tag_ymin", "solid_wall"), "domain.tag_ymin"),
                tag_ymax = parse_face_tag(get(dom_tbl, "tag_ymax", "solid_wall"), "domain.tag_ymax"),
                tag_zmin = parse_face_tag(get(dom_tbl, "tag_zmin", "solid_wall"), "domain.tag_zmin"),
                tag_zmax = parse_face_tag(get(dom_tbl, "tag_zmax", "solid_wall"), "domain.tag_zmax"),
                extra_portals = extra_portals,
            )
        else
            throw(ArgumentError("Unsupported domain.type=$(repr(dtype))."))
        end
    end

    mesh_spec = if haskey(dom_tbl, "mesh")
        mt = dom_tbl["mesh"]
        mt isa AbstractDict || throw(ArgumentError("domain.mesh must be a table."))
        validate_allowed_keys(mt, ALLOWED_MESH_KEYS, "domain.mesh")
        mm_str = lowercase(strip(String(get(mt, "mesh_motion", "auto"))))
        mm_sym = mm_str == "auto" ? :auto : mm_str == "static" ? :static :
            mm_str == "lagrangian" ? :lagrangian : mm_str == "body_blended" ? :body_blended :
            throw(ArgumentError("Unsupported domain.mesh.mesh_motion=$(repr(mm_str))."))
        MeshInitSpec(
            nx = parse_int_value(get(mt, "nx", 8), "domain.mesh.nx"),
            ny = parse_int_value(get(mt, "ny", 8), "domain.mesh.ny"),
            nz = parse_int_value(get(mt, "nz", 8), "domain.mesh.nz"),
            jitter = parse_float_value(get(mt, "jitter", 0.0), "domain.mesh.jitter"),
            seed = parse_int_value(get(mt, "seed", 42), "domain.mesh.seed"),
            lloyd_sweeps = parse_int_value(get(mt, "lloyd_sweeps", 0), "domain.mesh.lloyd_sweeps"),
            mesh_motion = mm_sym,
        )
    else
        MeshInitSpec()
    end

    return (domain, mesh_spec)
end

function parse_body_orientation(body_tbl::AbstractDict, idx::Int)
    has_pitch = haskey(body_tbl, "pitch_deg")
    has_aa = haskey(body_tbl, "axis_angle")
    has_q = haskey(body_tbl, "quat")
    if (Int(has_pitch) + Int(has_aa) + Int(has_q)) > 1
        throw(ArgumentError("bodies[$idx] may specify at most one of pitch_deg, axis_angle, or quat."))
    end
    if has_pitch
        ang = deg2rad(parse_float_value(body_tbl["pitch_deg"], "bodies[$idx].pitch_deg"))
        return quat_from_axis_angle(0.0, 0.0, 1.0, ang)
    elseif has_aa
        aa = body_tbl["axis_angle"]
        aa isa AbstractVector && length(aa) == 4 ||
            throw(ArgumentError("bodies[$idx].axis_angle must be [ax, ay, az, angle_deg]."))
        return quat_from_axis_angle(
            parse_float_value(aa[1], "bodies[$idx].axis_angle[1]"),
            parse_float_value(aa[2], "bodies[$idx].axis_angle[2]"),
            parse_float_value(aa[3], "bodies[$idx].axis_angle[3]"),
            deg2rad(parse_float_value(aa[4], "bodies[$idx].axis_angle[4]")),
        )
    elseif has_q
        qv = body_tbl["quat"]
        qv isa AbstractVector && length(qv) == 4 ||
            throw(ArgumentError("bodies[$idx].quat must be [w, x, y, z]."))
        return quat_normalize(Quaternion64(
            parse_float_value(qv[1], "bodies[$idx].quat[1]"),
            parse_float_value(qv[2], "bodies[$idx].quat[2]"),
            parse_float_value(qv[3], "bodies[$idx].quat[3]"),
            parse_float_value(qv[4], "bodies[$idx].quat[4]"),
        ))
    else
        return Quaternion64()
    end
end

function parse_body_spec(body_tbl::AbstractDict, idx::Int)
    validate_allowed_keys(body_tbl, ALLOWED_BODY_KEYS, "bodies[$idx]")
    bname = String(get(body_tbl, "name", "body_$idx"))
    btype = lowercase(strip(String(get(body_tbl, "type", ""))))
    isempty(btype) && throw(ArgumentError("bodies[$idx] requires 'type'."))

    motion_str = lowercase(strip(String(get(body_tbl, "motion", "static"))))
    motion = if motion_str == "static"
        :static
    elseif motion_str == "prescribed"
        :prescribed
    elseif motion_str == "6dof"
        :dof6
    else
        throw(ArgumentError("Unsupported bodies[$idx].motion=$(repr(motion_str)). Expected \"static\", \"prescribed\", or \"6dof\"."))
    end

    center = haskey(body_tbl, "center") ? parse_vec3_float(body_tbl["center"], "bodies[$idx].center") : (0.0, 0.0, 0.0)
    quat = parse_body_orientation(body_tbl, idx)
    vel = haskey(body_tbl, "velocity") ? parse_vec3_float(body_tbl["velocity"], "bodies[$idx].velocity") : (0.0, 0.0, 0.0)
    omega = haskey(body_tbl, "omega_body") ? parse_vec3_float(body_tbl["omega_body"], "bodies[$idx].omega_body") : (0.0, 0.0, 0.0)
    mass = parse_float_value(get(body_tbl, "mass", 1.0), "bodies[$idx].mass")
    inertia = haskey(body_tbl, "inertia_body") ? parse_vec3_float(body_tbl["inertia_body"], "bodies[$idx].inertia_body") : (1.0, 1.0, 1.0)
    gravity = haskey(body_tbl, "gravity") ? parse_vec3_float(body_tbl["gravity"], "bodies[$idx].gravity") : (0.0, 0.0, 0.0)
    lock_t = haskey(body_tbl, "lock_translation") ? parse_vec3_bool(body_tbl["lock_translation"], "bodies[$idx].lock_translation") : (false, false, false)
    lock_r = haskey(body_tbl, "lock_rotation") ? parse_vec3_bool(body_tbl["lock_rotation"], "bodies[$idx].lock_rotation") : (false, false, false)

    rb = RigidBody6DOF(
        mass = mass,
        inertia_body = inertia,
        pos = center,
        vel = vel,
        quat = quat,
        omega_body = omega,
        gravity = gravity,
        lock_translation = lock_t,
        lock_rotation = lock_r,
    )

    wall_bc = haskey(body_tbl, "wall_bc") ? parse_wall_bc_spec(body_tbl["wall_bc"], "bodies[$idx].wall_bc") : nothing

    if btype == "sphere"
        haskey(body_tbl, "radius") || throw(ArgumentError("bodies[$idx] (sphere) requires 'radius'."))
        r = parse_float_value(body_tbl["radius"], "bodies[$idx].radius")
        r > 0.0 || throw(ArgumentError("bodies[$idx].radius must be > 0."))
        if motion === :static
            return BodySpec(name = bname, inner_sdf = SphereObstacleSDF(center[1], center[2], center[3], r), use_rigid_wrapper = false, motion = motion, rigid_body = rb, wall_bc = wall_bc)
        else
            return BodySpec(name = bname, inner_sdf = SphereObstacleSDF(0.0, 0.0, 0.0, r), use_rigid_wrapper = true, motion = motion, rigid_body = rb, wall_bc = wall_bc)
        end
    elseif btype == "cylinder" || btype == "cylinder_duct"
        haskey(body_tbl, "radius") || throw(ArgumentError("bodies[$idx] ($btype) requires 'radius'."))
        r = parse_float_value(body_tbl["radius"], "bodies[$idx].radius")
        r > 0.0 || throw(ArgumentError("bodies[$idx].radius must be > 0."))
        ax = haskey(body_tbl, "axis") ? parse_vec3_float(body_tbl["axis"], "bodies[$idx].axis") : (0.0, 0.0, 1.0)
        if motion === :static
            sdf_obj = btype == "cylinder" ?
                CylinderObstacleSDF(center[1], center[2], center[3], ax[1], ax[2], ax[3], r) :
                CylinderDuctSDF(center[1], center[2], center[3], ax[1], ax[2], ax[3], r)
            return BodySpec(name = bname, inner_sdf = sdf_obj, use_rigid_wrapper = false, motion = motion, rigid_body = rb, wall_bc = wall_bc)
        else
            sdf_obj = btype == "cylinder" ?
                CylinderObstacleSDF(0.0, 0.0, 0.0, ax[1], ax[2], ax[3], r) :
                CylinderDuctSDF(0.0, 0.0, 0.0, ax[1], ax[2], ax[3], r)
            return BodySpec(name = bname, inner_sdf = sdf_obj, use_rigid_wrapper = true, motion = motion, rigid_body = rb, wall_bc = wall_bc)
        end
    elseif btype == "capsule" || btype == "stadium"
        haskey(body_tbl, "half_length") || throw(ArgumentError("bodies[$idx] ($btype) requires 'half_length'."))
        haskey(body_tbl, "radius") || throw(ArgumentError("bodies[$idx] ($btype) requires 'radius'."))
        hl = parse_float_value(body_tbl["half_length"], "bodies[$idx].half_length")
        r = parse_float_value(body_tbl["radius"], "bodies[$idx].radius")
        sdf_obj = btype == "capsule" ? CapsuleObstacleSDF(hl, r) : StadiumObstacleSDF(hl, r)
        return BodySpec(name = bname, inner_sdf = sdf_obj, use_rigid_wrapper = true, motion = motion, rigid_body = rb, wall_bc = wall_bc)
    elseif btype == "plane"
        haskey(body_tbl, "point") || throw(ArgumentError("bodies[$idx] (plane) requires 'point'."))
        haskey(body_tbl, "normal") || throw(ArgumentError("bodies[$idx] (plane) requires 'normal'."))
        pt = parse_vec3_float(body_tbl["point"], "bodies[$idx].point")
        nrm = parse_vec3_float(body_tbl["normal"], "bodies[$idx].normal")
        motion === :dof6 && throw(ArgumentError("Plane bodies do not support 6dof motion; use static or prescribed."))
        if motion === :static
            return BodySpec(
                name = bname,
                inner_sdf = plane_sdf_from_point_normal(pt[1], pt[2], pt[3], nrm[1], nrm[2], nrm[3]),
                use_rigid_wrapper = false,
                motion = motion,
                rigid_body = rb,
                wall_bc = wall_bc,
            )
        else
            rb_plane = RigidBody6DOF(
                mass = mass, inertia_body = inertia,
                pos = pt, vel = vel, quat = Quaternion64(), omega_body = (0.0, 0.0, 0.0),
            )
            return BodySpec(
                name = bname,
                inner_sdf = plane_sdf_from_point_normal(0.0, 0.0, 0.0, nrm[1], nrm[2], nrm[3]),
                use_rigid_wrapper = true,
                motion = motion,
                rigid_body = rb_plane,
                wall_bc = wall_bc,
            )
        end
    else
        throw(ArgumentError("Unsupported bodies[$idx].type=$(repr(btype)). Expected \"sphere\", \"cylinder\", \"cylinder_duct\", \"capsule\", \"stadium\", or \"plane\"."))
    end
end

function parse_resolution_section(res_tbl::AbstractDict)
    validate_allowed_keys(res_tbl, ALLOWED_RESOLUTION_KEYS, "resolution")
    preset_raw = get(res_tbl, "preset", "wmles")
    preset_raw isa AbstractString ||
        throw(ArgumentError("Expected string value for resolution.preset, got $(typeof(preset_raw))."))
    preset_str = lowercase(strip(preset_raw))
    preset = if preset_str == "wmles"
        :wmles
    elseif preset_str == "dns"
        :dns
    else
        throw(ArgumentError("Unsupported resolution.preset=$(repr(preset_str)). Expected \"wmles\" or \"dns\"."))
    end

    base_flow_tol = haskey(res_tbl, "base_flow_tol") ?
        parse_float_value(res_tbl["base_flow_tol"], "resolution.base_flow_tol") : nothing
    wall_model = haskey(res_tbl, "wall_model") ?
        parse_bool_value(res_tbl["wall_model"], "resolution.wall_model") : nothing
    bl_cells = haskey(res_tbl, "bl_cells") ?
        parse_int_value(res_tbl["bl_cells"], "resolution.bl_cells") : nothing
    shock_capturing = haskey(res_tbl, "shock_capturing") ?
        parse_bool_value(res_tbl["shock_capturing"], "resolution.shock_capturing") : nothing
    feature_cells = haskey(res_tbl, "feature_cells") ?
        parse_int_value(res_tbl["feature_cells"], "resolution.feature_cells") : nothing
    wake_decay = haskey(res_tbl, "wake_decay") ?
        parse_float_value(res_tbl["wake_decay"], "resolution.wake_decay") : nothing
    sgs_model = haskey(res_tbl, "sgs_model") ?
        parse_bool_value(res_tbl["sgs_model"], "resolution.sgs_model") : nothing
    max_cells = parse_int_value(get(res_tbl, "max_cells", 3_000_000), "resolution.max_cells")
    h_min = parse_float_value(get(res_tbl, "h_min", 0.0), "resolution.h_min")
    h_max = parse_float_value(get(res_tbl, "h_max", Inf), "resolution.h_max")

    base_flow_tol === nothing || base_flow_tol > 0.0 ||
        throw(ArgumentError("resolution.base_flow_tol must be > 0."))
    bl_cells === nothing || bl_cells >= 1 ||
        throw(ArgumentError("resolution.bl_cells must be >= 1."))
    feature_cells === nothing || feature_cells >= 1 ||
        throw(ArgumentError("resolution.feature_cells must be >= 1."))
    wake_decay === nothing || wake_decay >= 0.0 ||
        throw(ArgumentError("resolution.wake_decay must be >= 0."))
    max_cells >= 1 || throw(ArgumentError("resolution.max_cells must be >= 1."))
    h_min >= 0.0 || throw(ArgumentError("resolution.h_min must be >= 0."))
    (h_max > 0.0 && h_max >= h_min) ||
        throw(ArgumentError("resolution.h_max must be > 0 and >= resolution.h_min."))

    return ResolutionConfig(
        preset;
        base_flow_tol = base_flow_tol,
        wall_model = wall_model,
        bl_cells = bl_cells,
        shock_capturing = shock_capturing,
        feature_cells = feature_cells,
        wake_decay = wake_decay,
        sgs_model = sgs_model,
        max_cells = max_cells,
        h_min = h_min,
        h_max = h_max,
    )
end

"""
    parse_case_toml(toml_str::AbstractString) -> SimulationCase

Parse and strictly validate a `typhoon` TOML input deck string into a
`SimulationCase`. Throws `ArgumentError` on unknown sections, unknown keys, or
invalid parameter values.
"""
function parse_case_toml(toml_str::AbstractString)
    raw = TOML.parse(String(toml_str))
    validate_allowed_keys(raw, ALLOWED_TOP_LEVEL_KEYS, "root")

    sim_tbl = get(raw, "simulation", Dict{String, Any}())
    sim_tbl isa AbstractDict || throw(ArgumentError("[simulation] must be a table."))
    validate_allowed_keys(sim_tbl, ALLOWED_SIMULATION_KEYS, "simulation")

    par_tbl = get(raw, "parallel", Dict{String, Any}())
    par_tbl isa AbstractDict || throw(ArgumentError("[parallel] must be a table."))
    validate_allowed_keys(par_tbl, ALLOWED_PARALLEL_KEYS, "parallel")

    fluid_tbl = get(raw, "fluid", Dict{String, Any}())
    fluid_tbl isa AbstractDict || throw(ArgumentError("[fluid] must be a table."))
    validate_allowed_keys(fluid_tbl, ALLOWED_FLUID_KEYS, "fluid")

    eos = IdealGasEOS(
        gamma = parse_float_value(get(fluid_tbl, "gamma", 1.4), "fluid.gamma"),
        R_gas = parse_float_value(get(fluid_tbl, "R_gas", 287.058), "fluid.R_gas"),
        mu = parse_float_value(get(fluid_tbl, "mu", 0.0), "fluid.mu"),
        Pr = parse_float_value(get(fluid_tbl, "Pr", 0.72), "fluid.Pr"),
    )

    amb_tbl = get(raw, "ambient", Dict{String, Any}())
    amb_tbl isa AbstractDict || throw(ArgumentError("[ambient] must be a table."))
    validate_allowed_keys(amb_tbl, ALLOWED_AMBIENT_KEYS, "ambient")

    rho_inf = parse_float_value(get(amb_tbl, "rho", 1.0), "ambient.rho")
    p_inf = parse_float_value(get(amb_tbl, "p", 1.0), "ambient.p")
    rho_inf > 0.0 || throw(ArgumentError("ambient.rho must be > 0."))
    p_inf > 0.0 || throw(ArgumentError("ambient.p must be > 0."))

    has_mach = haskey(amb_tbl, "mach")
    has_uvw = haskey(amb_tbl, "u") || haskey(amb_tbl, "v") || haskey(amb_tbl, "w")
    if has_mach && has_uvw
        throw(ArgumentError("[ambient] cannot specify both 'mach' and explicit velocity components ('u', 'v', 'w')."))
    end

    u_inf, v_inf, w_inf = if has_mach
        ma = parse_float_value(amb_tbl["mach"], "ambient.mach")
        ma >= 0.0 || throw(ArgumentError("ambient.mach must be >= 0."))
        alpha = deg2rad(parse_float_value(get(amb_tbl, "alpha_deg", 0.0), "ambient.alpha_deg"))
        beta = deg2rad(parse_float_value(get(amb_tbl, "beta_deg", 0.0), "ambient.beta_deg"))
        speed = ma * eos_sound_speed(eos, rho_inf, p_inf)
        (speed * cos(alpha) * cos(beta), speed * sin(alpha) * cos(beta), speed * sin(beta))
    else
        (
            parse_float_value(get(amb_tbl, "u", 0.0), "ambient.u"),
            parse_float_value(get(amb_tbl, "v", 0.0), "ambient.v"),
            parse_float_value(get(amb_tbl, "w", 0.0), "ambient.w"),
        )
    end

    open_bc_str = lowercase(strip(String(get(amb_tbl, "open_bc", "uniform"))))
    open_bc = if open_bc_str == "uniform"
        UniformOpenBC(rho_inf, u_inf, v_inf, w_inf, p_inf)
    elseif open_bc_str == "zero_gradient"
        ZeroGradientOpenBC()
    else
        throw(ArgumentError("Unsupported ambient.open_bc=$(repr(open_bc_str)). Expected \"uniform\" or \"zero_gradient\"."))
    end

    pert_spec = if haskey(amb_tbl, "perturbation")
        pt = amb_tbl["perturbation"]
        pt isa AbstractDict || throw(ArgumentError("ambient.perturbation must be a table."))
        validate_allowed_keys(pt, ALLOWED_PERTURBATION_KEYS, "ambient.perturbation")
        pkind_str = lowercase(strip(String(get(pt, "type", "none"))))
        pkind = pkind_str == "none" ? :none :
            pkind_str == "gaussian_pressure" ? :gaussian_pressure :
            pkind_str == "taylor_green" ? :taylor_green :
            pkind_str == "channel_poiseuille" ? :channel_poiseuille :
            throw(ArgumentError("Unsupported ambient.perturbation.type=$(repr(pkind_str))."))
        PerturbationSpec(
            kind = pkind,
            center = haskey(pt, "center") ? parse_vec3_float(pt["center"], "ambient.perturbation.center") : (0.0, 0.0, 0.0),
            radius = parse_float_value(get(pt, "radius", 0.25), "ambient.perturbation.radius"),
            amplitude = parse_float_value(get(pt, "amplitude", get(pt, "perturbation_amp", 0.0)), "ambient.perturbation.amplitude"),
            rho_amplitude = parse_float_value(get(pt, "rho_amplitude", 0.0), "ambient.perturbation.rho_amplitude"),
            u0 = parse_float_value(get(pt, "u0", get(pt, "u_bulk", 0.0)), "ambient.perturbation.u0"),
            length_scale = parse_float_value(get(pt, "L", 1.0), "ambient.perturbation.L"),
        )
    else
        PerturbationSpec()
    end

    dom_tbl = get(raw, "domain", Dict{String, Any}())
    dom_tbl isa AbstractDict || throw(ArgumentError("[domain] must be a table."))
    domain, mesh_spec = parse_domain_section(dom_tbl)

    resolution_cfg = if haskey(raw, "resolution")
        res_tbl = raw["resolution"]
        res_tbl isa AbstractDict || throw(ArgumentError("[resolution] must be a table."))
        parse_resolution_section(res_tbl)
    else
        nothing
    end

    wall_bc = if haskey(raw, "wall")
        parse_wall_bc_spec(raw["wall"], "wall")
    elseif resolution_cfg !== nothing && eos.mu > 0.0
        resolution_cfg.wall_model ? AlgebraicWMLESWallBC() : NoSlipAdiabaticWallBC()
    else
        SlipAdiabaticWallBC()
    end

    bodies = BodySpec[]
    if haskey(raw, "bodies")
        raw_bodies = raw["bodies"]
        raw_bodies isa AbstractVector || throw(ArgumentError("[[bodies]] must be an array of tables."))
        for (idx, item) in enumerate(raw_bodies)
            item isa AbstractDict || throw(ArgumentError("bodies[$idx] must be a table."))
            push!(bodies, parse_body_spec(item, idx))
        end
    end

    as_tbl = get(raw, "active_set", Dict{String, Any}())
    as_tbl isa AbstractDict || throw(ArgumentError("[active_set] must be a table."))
    validate_allowed_keys(as_tbl, ALLOWED_ACTIVE_SET_KEYS, "active_set")

    default_as_growth = resolution_cfg === nothing ? 0.25 : resolution_cfg.gradation_rate
    default_as_hmax = (resolution_cfg !== nothing && isfinite(resolution_cfg.h_max)) ? resolution_cfg.h_max : 1.0
    default_as_guard = resolution_cfg === nothing ? 2 : Int(resolution_cfg.guard_hops)
    default_as_eps_grow = resolution_cfg === nothing ? 1.0e-3 : resolution_cfg.base_flow_tol
    default_as_eps_prune = resolution_cfg === nothing ? 2.0e-4 : 0.2 * resolution_cfg.base_flow_tol

    as_enabled = parse_bool_value(get(as_tbl, "enabled", has_unbounded_axis(domain)), "active_set.enabled")
    as_cfg = ActiveSetConfig(
        h0 = parse_float_value(get(as_tbl, "h0", 0.05), "active_set.h0"),
        growth_rate = parse_float_value(get(as_tbl, "growth_rate", default_as_growth), "active_set.growth_rate"),
        h_max = parse_float_value(get(as_tbl, "h_max", default_as_hmax), "active_set.h_max"),
        collar_layers = parse_int_value(get(as_tbl, "collar_layers", 4), "active_set.collar_layers"),
        guard_hops = parse_int_value(get(as_tbl, "guard_hops", default_as_guard), "active_set.guard_hops"),
        prune_deadband_hops = parse_int_value(get(as_tbl, "prune_deadband_hops", 2), "active_set.prune_deadband_hops"),
        eps_grow = parse_float_value(get(as_tbl, "eps_grow", default_as_eps_grow), "active_set.eps_grow"),
        eps_prune = parse_float_value(get(as_tbl, "eps_prune", default_as_eps_prune), "active_set.eps_prune"),
        prune_hyst_steps = parse_int_value(get(as_tbl, "prune_hyst_steps", 3), "active_set.prune_hyst_steps"),
        ambient_clip_factor = parse_float_value(get(as_tbl, "ambient_clip_factor", 1.35), "active_set.ambient_clip_factor"),
        ambient_clear_factor = parse_float_value(get(as_tbl, "ambient_clear_factor", 0.80), "active_set.ambient_clear_factor"),
        dedup_factor = parse_float_value(get(as_tbl, "dedup_factor", 0.55), "active_set.dedup_factor"),
        sliver_min_factor = parse_float_value(get(as_tbl, "sliver_min_factor", 0.35), "active_set.sliver_min_factor"),
        far_coarsen_factor = parse_float_value(get(as_tbl, "far_coarsen_factor", 0.52), "active_set.far_coarsen_factor"),
        max_wake_distance = parse_float_value(get(as_tbl, "max_wake_distance", Inf), "active_set.max_wake_distance"),
        lloyd_sweeps = parse_int_value(get(as_tbl, "lloyd_sweeps", 2), "active_set.lloyd_sweeps"),
        lloyd_beta = parse_float_value(get(as_tbl, "lloyd_beta", 0.35), "active_set.lloyd_beta"),
    )
    as_mm_str = lowercase(strip(String(get(as_tbl, "mesh_motion", "auto"))))
    as_mm = as_mm_str == "auto" ? :auto : as_mm_str == "static" ? :static :
        as_mm_str == "lagrangian" ? :lagrangian : as_mm_str == "body_blended" ? :body_blended :
        throw(ArgumentError("Unsupported active_set.mesh_motion=$(repr(as_mm_str))."))

    active_set_spec = ActiveSetRunSpec(
        enabled = as_enabled,
        config = as_cfg,
        adapt_every = parse_int_value(get(as_tbl, "adapt_every", 1), "active_set.adapt_every"),
        enable_spawn = parse_bool_value(get(as_tbl, "enable_spawn", true), "active_set.enable_spawn"),
        enable_prune = parse_bool_value(get(as_tbl, "enable_prune", true), "active_set.enable_prune"),
        enable_sliver_cull = parse_bool_value(get(as_tbl, "enable_sliver_cull", true), "active_set.enable_sliver_cull"),
        enable_body_refine = parse_bool_value(get(as_tbl, "enable_body_refine", true), "active_set.enable_body_refine"),
        enable_far_coarsen = parse_bool_value(get(as_tbl, "enable_far_coarsen", true), "active_set.enable_far_coarsen"),
        mesh_motion = as_mm,
        body_blend_radius = parse_float_value(get(as_tbl, "body_blend_radius", 0.0), "active_set.body_blend_radius"),
        bootstrap_region_center = haskey(as_tbl, "bootstrap_region_center") ?
            parse_vec3_float(as_tbl["bootstrap_region_center"], "active_set.bootstrap_region_center") : (0.0, 0.0, 0.0),
        bootstrap_region_radius = parse_float_value(get(as_tbl, "bootstrap_region_radius", 0.0), "active_set.bootstrap_region_radius"),
        L_ref = parse_float_value(get(as_tbl, "L_ref", 1.0), "active_set.L_ref"),
        U_ref = parse_float_value(get(as_tbl, "U_ref", 0.0), "active_set.U_ref"),
    )

    sol_tbl = get(raw, "solver", Dict{String, Any}())
    sol_tbl isa AbstractDict || throw(ArgumentError("[solver] must be a table."))
    validate_allowed_keys(sol_tbl, ALLOWED_SOLVER_KEYS, "solver")

    scheme_str = lowercase(strip(String(get(sol_tbl, "scheme", "imex"))))
    scheme_sym = scheme_str == "explicit" ? :explicit :
        scheme_str == "ssprk2" ? :ssprk2 :
        scheme_str == "imex" ? :imex :
        scheme_str == "imex_rk2" ? :imex_rk2 :
        throw(ArgumentError("Unsupported solver.scheme=$(repr(scheme_str)). Expected \"explicit\", \"ssprk2\", \"imex\", or \"imex_rk2\"."))

    lim_str = lowercase(strip(String(get(sol_tbl, "limiter", "barth_jespersen"))))
    limiter = if lim_str == "first_order"
        FirstOrderLimiter()
    elseif lim_str == "barth_jespersen"
        BarthJespersenLimiter()
    elseif lim_str == "venkatakrishnan"
        vk = parse_float_value(get(sol_tbl, "venkatakrishnan_k", 5.0), "solver.venkatakrishnan_k")
        VenkatakrishnanLimiter(vk)
    elseif lim_str == "unlimited"
        UnlimitedLimiter()
    else
        throw(ArgumentError("Unsupported solver.limiter=$(repr(lim_str)). Expected \"first_order\", \"barth_jespersen\", \"venkatakrishnan\", or \"unlimited\"."))
    end

    prec_str = lowercase(strip(String(get(sol_tbl, "preconditioner", "auto"))))
    prec_sym = if prec_str == "auto"
        :auto
    elseif prec_str == "amg"
        :amg
    elseif prec_str == "jacobi"
        :jacobi
    else
        throw(ArgumentError("Unsupported solver.preconditioner=$(repr(prec_str)). Expected \"auto\", \"amg\", or \"jacobi\"."))
    end

    cfl_base = parse_float_value(get(sim_tbl, "cfl", 0.4), "simulation.cfl")
    solver_spec = SolverSpec(
        scheme = scheme_sym,
        limiter = limiter,
        ma_limit = parse_float_value(get(sol_tbl, "ma_limit", 0.3), "solver.ma_limit"),
        cfl_stiff_lo = parse_float_value(get(sol_tbl, "cfl_stiff_lo", 0.5), "solver.cfl_stiff_lo"),
        cfl_stiff_hi = parse_float_value(get(sol_tbl, "cfl_stiff_hi", 1.0), "solver.cfl_stiff_hi"),
        sigma_p_lo = parse_float_value(get(sol_tbl, "sigma_p_lo", 0.05), "solver.sigma_p_lo"),
        sigma_p_hi = parse_float_value(get(sol_tbl, "sigma_p_hi", 0.25), "solver.sigma_p_hi"),
        eps_omega = parse_float_value(get(sol_tbl, "eps_omega", 1.0e-12), "solver.eps_omega"),
        shock_dilation_rings = parse_int_value(get(sol_tbl, "shock_dilation_rings", 1), "solver.shock_dilation_rings"),
        picard_iters = parse_int_value(get(sol_tbl, "picard_iters", 0), "solver.picard_iters"),
        pcg_rtol = parse_float_value(get(sol_tbl, "pcg_rtol", 1.0e-10), "solver.pcg_rtol"),
        pcg_atol = parse_float_value(get(sol_tbl, "pcg_atol", 1.0e-14), "solver.pcg_atol"),
        pcg_max_iters = parse_int_value(get(sol_tbl, "pcg_max_iters", 500), "solver.pcg_max_iters"),
        cfl_conv = parse_float_value(get(sol_tbl, "cfl_conv", cfl_base), "solver.cfl_conv"),
        cfl_exp = parse_float_value(get(sol_tbl, "cfl_exp", cfl_base), "solver.cfl_exp"),
        preconditioner = prec_sym,
    )

    turb_tbl = get(raw, "turbulence", Dict{String, Any}())
    turb_tbl isa AbstractDict || throw(ArgumentError("[turbulence] must be a table."))
    validate_allowed_keys(turb_tbl, ALLOWED_TURBULENCE_KEYS, "turbulence")

    default_tmodel = resolution_cfg === nothing ? "none" : (resolution_cfg.sgs_model ? "wale" : "none")
    tmodel_str = lowercase(strip(String(get(turb_tbl, "model", default_tmodel))))
    turb_model = if tmodel_str == "none"
        NoTurbulenceModel()
    elseif tmodel_str == "wale"
        WALESGSModel(
            Cw = parse_float_value(get(turb_tbl, "Cw", 0.325), "turbulence.Cw"),
            Pr_t = parse_float_value(get(turb_tbl, "Pr_t", 0.85), "turbulence.Pr_t"),
            eps_wale = parse_float_value(get(turb_tbl, "eps_wale", 1.0e-30), "turbulence.eps_wale"),
        )
    else
        throw(ArgumentError("Unsupported turbulence.model=$(repr(tmodel_str)). Expected \"none\" or \"wale\"."))
    end
    wmles_tf = parse_float_value(get(turb_tbl, "wmles_T_filter", 0.0), "turbulence.wmles_T_filter")
    body_force = haskey(turb_tbl, "body_force") ? parse_vec3_float(turb_tbl["body_force"], "turbulence.body_force") : (0.0, 0.0, 0.0)

    out_tbl = get(raw, "output", Dict{String, Any}())
    out_tbl isa AbstractDict || throw(ArgumentError("[output] must be a table."))
    validate_allowed_keys(out_tbl, ALLOWED_OUTPUT_KEYS, "output")

    out_spec = OutputSpec(
        directory = String(get(out_tbl, "directory", "outputs")),
        prefix = String(get(out_tbl, "prefix", "")),
        vtkhdf_every = parse_int_value(get(out_tbl, "vtkhdf_every", 0), "output.vtkhdf_every"),
        write_final_vtkhdf = parse_bool_value(get(out_tbl, "write_final_vtkhdf", false), "output.write_final_vtkhdf"),
        log_every = parse_int_value(get(out_tbl, "log_every", 10), "output.log_every"),
        include_mu_t = parse_bool_value(get(out_tbl, "include_mu_t", true), "output.include_mu_t"),
    )

    return SimulationCase(
        name = String(get(sim_tbl, "name", "typhoon_case")),
        backend_name = String(get(par_tbl, "backend", "auto")),
        use_mpi = parse_bool_value(get(par_tbl, "use_mpi", false), "parallel.use_mpi"),
        t_end = parse_float_value(get(sim_tbl, "t_end", 0.0), "simulation.t_end"),
        max_steps = parse_int_value(get(sim_tbl, "max_steps", 100), "simulation.max_steps"),
        dt_fixed = parse_float_value(get(sim_tbl, "dt_fixed", 0.0), "simulation.dt_fixed"),
        dt_max = parse_float_value(get(sim_tbl, "dt_max", Inf), "simulation.dt_max"),
        cfl = cfl_base,
        max_planes = parse_int_value(get(sim_tbl, "max_planes", DEFAULT_MAX_PLANES), "simulation.max_planes"),
        max_vertices = parse_int_value(get(sim_tbl, "max_vertices", DEFAULT_MAX_VERTICES), "simulation.max_vertices"),
        eos = eos,
        ambient_state = (rho_inf, u_inf, v_inf, w_inf, p_inf),
        open_bc = open_bc,
        wall_bc = wall_bc,
        perturbation = pert_spec,
        domain = domain,
        mesh = mesh_spec,
        bodies = bodies,
        active_set = active_set_spec,
        resolution = resolution_cfg,
        solver = solver_spec,
        turbulence = turb_model,
        wmles_T_filter = wmles_tf,
        body_force = body_force,
        output = out_spec,
    )
end

"""
    load_case_toml(path::AbstractString) -> SimulationCase

Read a `.toml` input deck file from `path` and parse it into a validated
`SimulationCase`.
"""
function load_case_toml(path::AbstractString)
    isfile(path) || throw(ArgumentError("Input deck file not found: $path"))
    return parse_case_toml(read(path, String))
end

function resolve_case_backend(backend_name::AbstractString, override_backend)
    if override_backend !== nothing
        return override_backend
    end
    requested = lowercase(String(backend_name))
    if requested == "cpu"
        return CPU()
    elseif requested == "cuda"
        CUDA.functional() || error("Case requested backend=\"cuda\", but no functional CUDA device is available.")
        return CUDABackend()
    else
        return default_backend()
    end
end

function build_body_sdf_at_state(spec::BodySpec, rb::RigidBody6DOF)
    if spec.use_rigid_wrapper
        return rigid_body_sdf(rb, spec.inner_sdf)
    else
        return spec.inner_sdf
    end
end

function build_composite_sdf(bodies::Vector{BodySpec}, rb_states::Vector{RigidBody6DOF})
    nb = length(bodies)
    if nb == 0
        return EmptySDF()
    elseif nb == 1
        return build_body_sdf_at_state(bodies[1], rb_states[1])
    else
        comps = Tuple(build_body_sdf_at_state(bodies[i], rb_states[i]) for i in 1:nb)
        return CompositeSDF(comps)
    end
end

function advance_prescribed_body(rb::RigidBody6DOF, dt::Float64)
    new_pos = (
        rb.pos[1] + rb.vel[1] * dt,
        rb.pos[2] + rb.vel[2] * dt,
        rb.pos[3] + rb.vel[3] * dt,
    )
    new_quat = quat_exp_step(rb.quat, rb.omega_body[1], rb.omega_body[2], rb.omega_body[3], dt)
    return RigidBody6DOF(
        mass = rb.mass,
        inertia_body = rb.inertia_body,
        pos = new_pos,
        vel = rb.vel,
        quat = new_quat,
        omega_body = rb.omega_body,
        gravity = rb.gravity,
        lock_translation = rb.lock_translation,
        lock_rotation = rb.lock_rotation,
    )
end

function midpoint_rigid_body(rb0::RigidBody6DOF, rb1::RigidBody6DOF)
    return RigidBody6DOF(
        mass = rb0.mass,
        inertia_body = rb0.inertia_body,
        pos = (0.5 * (rb0.pos[1] + rb1.pos[1]), 0.5 * (rb0.pos[2] + rb1.pos[2]), 0.5 * (rb0.pos[3] + rb1.pos[3])),
        vel = (0.5 * (rb0.vel[1] + rb1.vel[1]), 0.5 * (rb0.vel[2] + rb1.vel[2]), 0.5 * (rb0.vel[3] + rb1.vel[3])),
        quat = quat_slerp(rb0.quat, rb1.quat, 0.5),
        omega_body = (
            0.5 * (rb0.omega_body[1] + rb1.omega_body[1]),
            0.5 * (rb0.omega_body[2] + rb1.omega_body[2]),
            0.5 * (rb0.omega_body[3] + rb1.omega_body[3]),
        ),
        gravity = rb0.gravity,
        lock_translation = rb0.lock_translation,
        lock_rotation = rb0.lock_rotation,
    )
end

function resolve_effective_wall_bc(case::SimulationCase, rb_mid::Vector{RigidBody6DOF})
    base_bc = case.wall_bc
    moving_idx = 0
    for i in eachindex(case.bodies)
        if case.bodies[i].wall_bc !== nothing
            base_bc = case.bodies[i].wall_bc
        end
        if case.bodies[i].motion !== :static && moving_idx == 0
            moving_idx = i
        end
    end
    if moving_idx > 0
        body_bc = case.bodies[moving_idx].wall_bc === nothing ? base_bc : case.bodies[moving_idx].wall_bc
        return RigidBodyWallBC(rb_mid[moving_idx], body_bc)
    end
    return base_bc
end

function build_fv_config(case::SimulationCase, wall_bc::AbstractWallBC)
    return ExplicitFVConfig(
        eos = case.eos,
        ma_limit = case.solver.ma_limit,
        limiter = case.solver.limiter,
        open_bc = case.open_bc,
        wall_bc = wall_bc,
        turbulence = case.turbulence,
    )
end

function build_imex_config(case::SimulationCase, fv_cfg::ExplicitFVConfig)
    return IMEXConfig(
        fv_cfg;
        cfl_stiff_lo = case.solver.cfl_stiff_lo,
        cfl_stiff_hi = case.solver.cfl_stiff_hi,
        sigma_p_lo = case.solver.sigma_p_lo,
        sigma_p_hi = case.solver.sigma_p_hi,
        eps_omega = case.solver.eps_omega,
        shock_dilation_rings = case.solver.shock_dilation_rings,
        picard_iters = case.solver.picard_iters,
        pcg_rtol = case.solver.pcg_rtol,
        pcg_atol = case.solver.pcg_atol,
        pcg_max_iters = case.solver.pcg_max_iters,
        cfl_conv = case.solver.cfl_conv,
        cfl_exp = case.solver.cfl_exp,
        preconditioner = case.solver.preconditioner,
    )
end

function deterministic_unit_rand(seed_state::UInt64)
    z = seed_state + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    z = z ⊻ (z >> 31)
    u = Float64(z >> 11) * (1.0 / 9007199254740992.0)
    return (z, u)
end

function generate_bounded_lattice_points(domain::DomainBounds, sdf::AbstractFluidSDF, mesh::MeshInitSpec)
    lx, ly, lz = domain_lengths(domain)
    dx = lx / Float64(mesh.nx)
    dy = ly / Float64(mesh.ny)
    dz = lz / Float64(mesh.nz)
    h_clear = 0.25 * min(dx, dy, dz)

    xs = Float64[]
    ys = Float64[]
    zs = Float64[]
    sizehint!(xs, mesh.nx * mesh.ny * mesh.nz)
    sizehint!(ys, mesh.nx * mesh.ny * mesh.nz)
    sizehint!(zs, mesh.nx * mesh.ny * mesh.nz)

    rng = UInt64(max(mesh.seed, 1))
    for k in 0:(mesh.nz - 1), j in 0:(mesh.ny - 1), i in 0:(mesh.nx - 1)
        jx = 0.0
        jy = 0.0
        jz = 0.0
        if mesh.jitter > 0.0
            rng, rx = deterministic_unit_rand(rng)
            rng, ry = deterministic_unit_rand(rng)
            rng, rz = deterministic_unit_rand(rng)
            jx = (2.0 * rx - 1.0) * mesh.jitter * dx
            jy = (2.0 * ry - 1.0) * mesh.jitter * dy
            jz = (2.0 * rz - 1.0) * mesh.jitter * dz
        end
        x = clamp(domain.xmin + (Float64(i) + 0.5) * dx + jx, domain.xmin + 1.0e-9 * lx, domain.xmax - 1.0e-9 * lx)
        y = clamp(domain.ymin + (Float64(j) + 0.5) * dy + jy, domain.ymin + 1.0e-9 * ly, domain.ymax - 1.0e-9 * ly)
        z = clamp(domain.zmin + (Float64(k) + 0.5) * dz + jz, domain.zmin + 1.0e-9 * lz, domain.zmax - 1.0e-9 * lz)
        if point_inside_domain_and_sdf(domain, sdf, x, y, z)
            phi, _, _, _ = eval_sdf(sdf, x, y, z)
            if !isfinite(phi) || phi >= h_clear
                push!(xs, x)
                push!(ys, y)
                push!(zs, z)
            end
        end
    end
    !isempty(xs) || error("Bounded mesh generation produced zero valid fluid generators.")
    return (xs, ys, zs)
end

function choose_rank_grid_3d(n_ranks::Int, nx::Int, ny::Int, nz::Int)
    best_p = (1, 1, n_ranks)
    best_cost = Inf
    for px in 1:n_ranks
        mod(n_ranks, px) == 0 || continue
        rem_yz = div(n_ranks, px)
        for py in 1:rem_yz
            mod(rem_yz, py) == 0 || continue
            pz = div(rem_yz, py)
            sx = Float64(nx) / Float64(px)
            sy = Float64(ny) / Float64(py)
            sz = Float64(nz) / Float64(pz)
            surface = (px > 1 ? sy * sz : 0.0) + (py > 1 ? sx * sz : 0.0) + (pz > 1 ? sx * sy : 0.0)
            aspect = max(sx, sy, sz) / max(min(sx, sy, sz), 1.0e-6)
            cost = surface + 1.0e-3 * aspect
            if cost < best_cost
                best_cost = cost
                best_p = (px, py, pz)
            end
        end
    end
    return best_p
end

function split_axis_range(n_axis::Int, n_parts::Int, coord::Int)
    base = div(n_axis, n_parts)
    rem = mod(n_axis, n_parts)
    start_idx = coord * base + min(coord, rem)
    len = base + (coord < rem ? 1 : 0)
    return (start_idx, start_idx + len - 1)
end

@inline function lattice_point_hash_seed(seed::UInt64, i::Int, j::Int, k::Int)
    h = seed ⊻ (UInt64(i + 1) * 0x9e3779b97f4a7c15) ⊻
        (UInt64(j + 1) * 0xbf58476d1ce4e5b9) ⊻
        (UInt64(k + 1) * 0x94d049bb133111eb)
    return h
end

"""
    generate_bounded_lattice_points_distributed(domain::DomainBounds, sdf::AbstractFluidSDF, mesh::MeshInitSpec, comm::MPI.Comm) -> NamedTuple

Generate only this MPI rank's owned slice of a bounded 3D lattice (with
optional SDF exclusion and deterministic per-cell jitter) using a balanced 3D
Cartesian rank decomposition `(px, py, pz)` so startup memory and work scale as
`O(N_global / n_ranks)` instead of replicating the global cloud on every rank.
"""
function generate_bounded_lattice_points_distributed(
    domain::DomainBounds,
    sdf::AbstractFluidSDF,
    mesh::MeshInitSpec,
    comm::MPI.Comm,
)
    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)
    px, py, pz = choose_rank_grid_3d(n_ranks, mesh.nx, mesh.ny, mesh.nz)

    rx = mod(rank, px)
    ry = mod(div(rank, px), py)
    rz = div(rank, px * py)

    ix0, ix1 = split_axis_range(mesh.nx, px, rx)
    iy0, iy1 = split_axis_range(mesh.ny, py, ry)
    iz0, iz1 = split_axis_range(mesh.nz, pz, rz)

    lx, ly, lz = domain_lengths(domain)
    dx = lx / Float64(mesh.nx)
    dy = ly / Float64(mesh.ny)
    dz = lz / Float64(mesh.nz)
    h_clear = 0.25 * min(dx, dy, dz)

    cap = max(0, (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1))
    xs = Float64[]; sizehint!(xs, cap)
    ys = Float64[]; sizehint!(ys, cap)
    zs = Float64[]; sizehint!(zs, cap)

    seed_u64 = UInt64(max(mesh.seed, 1))
    for k in iz0:iz1, j in iy0:iy1, i in ix0:ix1
        jx = 0.0
        jy = 0.0
        jz = 0.0
        if mesh.jitter > 0.0
            rng = lattice_point_hash_seed(seed_u64, i, j, k)
            rng, rx_u = deterministic_unit_rand(rng)
            rng, ry_u = deterministic_unit_rand(rng)
            rng, rz_u = deterministic_unit_rand(rng)
            jx = (2.0 * rx_u - 1.0) * mesh.jitter * dx
            jy = (2.0 * ry_u - 1.0) * mesh.jitter * dy
            jz = (2.0 * rz_u - 1.0) * mesh.jitter * dz
        end
        x = clamp(domain.xmin + (Float64(i) + 0.5) * dx + jx, domain.xmin + 1.0e-9 * lx, domain.xmax - 1.0e-9 * lx)
        y = clamp(domain.ymin + (Float64(j) + 0.5) * dy + jy, domain.ymin + 1.0e-9 * ly, domain.ymax - 1.0e-9 * ly)
        z = clamp(domain.zmin + (Float64(k) + 0.5) * dz + jz, domain.zmin + 1.0e-9 * lz, domain.zmax - 1.0e-9 * lz)
        if point_inside_domain_and_sdf(domain, sdf, x, y, z)
            phi, _, _, _ = eval_sdf(sdf, x, y, z)
            if !isfinite(phi) || phi >= h_clear
                push!(xs, x)
                push!(ys, y)
                push!(zs, z)
            end
        end
    end

    n_owned = Int64(length(xs))
    all_counts = MPI.Allgather(n_owned, comm)
    global_n_cells = sum(all_counts)
    global_n_cells > 0 || error("Distributed bounded mesh generation produced zero valid fluid generators.")
    owned_offset = rank == 0 ? Int64(0) : sum(all_counts[1:rank])
    gids = n_owned > 0 ? UInt64.((owned_offset + 1):(owned_offset + n_owned)) : UInt64[]

    return (
        x = xs,
        y = ys,
        z = zs,
        global_ids = gids,
        owned_offset = owned_offset,
        global_n_cells = global_n_cells,
        rank_grid = (px, py, pz),
    )
end

function initialize_case_state!(
    state::EulerState,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    case::SimulationCase,
)
    rho0, u0, v0, w0, p0 = case.ambient_state
    pert = case.perturbation
    if pert.kind === :none
        initialize_uniform_state!(state, case.eos, rho0, u0, v0, w0, p0)
        return state
    end

    backend = KernelAbstractions.get_backend(state.rho)
    n = length(state)
    gx_h = to_host(gen_x)
    gy_h = to_host(gen_y)
    gz_h = to_host(gen_z)

    rho_h = fill(rho0, n)
    u_h = fill(u0, n)
    v_h = fill(v0, n)
    w_h = fill(w0, n)
    p_h = fill(p0, n)

    if pert.kind === :gaussian_pressure
        inv_r2 = 1.0 / (pert.radius * pert.radius)
        @inbounds for i in 1:n
            dx = gx_h[i] - pert.center[1]
            dy = gy_h[i] - pert.center[2]
            dz = gz_h[i] - pert.center[3]
            g = exp(-(dx * dx + dy * dy + dz * dz) * inv_r2)
            p_h[i] = max(p0 + pert.amplitude * g, 1.0e-12)
            rho_h[i] = max(rho0 + pert.rho_amplitude * g, 1.0e-12)
        end
    elseif pert.kind === :taylor_green
        k = 1.0 / pert.length_scale
        utg = pert.u0
        @inbounds for i in 1:n
            xk = k * gx_h[i]
            yk = k * gy_h[i]
            zk = k * gz_h[i]
            u_h[i] = u0 + utg * sin(xk) * cos(yk) * cos(zk)
            v_h[i] = v0 - utg * cos(xk) * sin(yk) * cos(zk)
            w_h[i] = w0
            p_h[i] = max(p0 + (rho0 * utg * utg / 16.0) * (cos(2.0 * xk) + cos(2.0 * yk)) * (cos(2.0 * zk) + 2.0), 1.0e-12)
        end
    elseif pert.kind === :channel_poiseuille
        ymin = isfinite(case.domain.ymin) ? case.domain.ymin : -1.0
        ymax = isfinite(case.domain.ymax) ? case.domain.ymax : 1.0
        y_mid = 0.5 * (ymin + ymax)
        h_half = max(0.5 * (ymax - ymin), 1.0e-6)
        lx = isfinite(case.domain.xmax - case.domain.xmin) ? max(case.domain.xmax - case.domain.xmin, 1.0e-6) : 2.0 * π
        lz = isfinite(case.domain.zmax - case.domain.zmin) ? max(case.domain.zmax - case.domain.zmin, 1.0e-6) : π
        ub = pert.u0
        amp = pert.amplitude
        @inbounds for i in 1:n
            eta = clamp((gy_h[i] - y_mid) / h_half, -1.0, 1.0)
            prof = max(1.0 - eta * eta, 0.0)
            phase_x = 2.0 * π * (gx_h[i] - (isfinite(case.domain.xmin) ? case.domain.xmin : 0.0)) / lx
            phase_z = 2.0 * π * (gz_h[i] - (isfinite(case.domain.zmin) ? case.domain.zmin : 0.0)) / lz
            u_h[i] = u0 + 1.5 * ub * prof + amp * ub * sin(phase_z) * cos(0.5 * π * eta)
            v_h[i] = v0 + 0.5 * amp * ub * sin(phase_x) * sin(π * eta)
            w_h[i] = w0 + 0.5 * amp * ub * cos(phase_x) * cos(0.5 * π * eta)
        end
    end

    set_primitive_state!(
        state,
        case.eos,
        to_device(backend, rho_h),
        to_device(backend, u_h),
        to_device(backend, v_h),
        to_device(backend, w_h),
        to_device(backend, p_h),
    )
    return state
end

@kernel function compute_body_blended_velocity_kernel!(
    vel_x,
    vel_y,
    vel_z,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    cx::Float64,
    cy::Float64,
    cz::Float64,
    vx::Float64,
    vy::Float64,
    vz::Float64,
    wx::Float64,
    wy::Float64,
    wz::Float64,
    inv_r2::Float64,
    far_factor::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        rx = gen_x[i] - cx
        ry = gen_y[i] - cy
        rz = gen_z[i] - cz
        r2 = rx * rx + ry * ry + rz * rz
        blend = exp(-r2 * inv_r2)
        ux_rig = vx + (wy * rz - wz * ry)
        uy_rig = vy + (wz * rx - wx * rz)
        uz_rig = vz + (wx * ry - wy * rx)
        vel_x[i] = blend * ux_rig + (1.0 - blend) * (far_factor * vx)
        vel_y[i] = blend * uy_rig + (1.0 - blend) * (far_factor * vy)
        vel_z[i] = blend * uz_rig + (1.0 - blend) * (far_factor * vz)
    end
end

function compute_generator_velocities!(
    vel_x::AbstractVector{Float64},
    vel_y::AbstractVector{Float64},
    vel_z::AbstractVector{Float64},
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    prim::PrimitiveState,
    motion_mode::Symbol,
    case::SimulationCase,
    rb_states::Vector{RigidBody6DOF},
    blend_radius::Float64,
)
    n = length(gen_x)
    n == 0 && return nothing
    if motion_mode === :static
        fill!(vel_x, 0.0)
        fill!(vel_y, 0.0)
        fill!(vel_z, 0.0)
        return nothing
    elseif motion_mode === :lagrangian
        copyto!(vel_x, view(prim.u, 1:n))
        copyto!(vel_y, view(prim.v, 1:n))
        copyto!(vel_z, view(prim.w, 1:n))
        return nothing
    elseif motion_mode === :body_blended
        moving_idx = findfirst(b -> b.motion !== :static, case.bodies)
        if moving_idx === nothing
            fill!(vel_x, 0.0)
            fill!(vel_y, 0.0)
            fill!(vel_z, 0.0)
            return nothing
        end
        rb = rb_states[moving_idx]
        wx, wy, wz = rigid_body_omega_world(rb)
        r_eff = max(blend_radius, 1.0e-3)
        backend = KernelAbstractions.get_backend(gen_x)
        compute_body_blended_velocity_kernel!(backend)(
            vel_x, vel_y, vel_z,
            gen_x, gen_y, gen_z,
            rb.pos[1], rb.pos[2], rb.pos[3],
            rb.vel[1], rb.vel[2], rb.vel[3],
            wx, wy, wz,
            1.0 / (r_eff * r_eff),
            0.4;
            ndrange = n,
        )
        return nothing
    end
    fill!(vel_x, 0.0)
    fill!(vel_y, 0.0)
    fill!(vel_z, 0.0)
    return nothing
end

function write_case_vtkhdf_snapshot(
    filepath::AbstractString,
    backend,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    state::EulerState,
    eos::IdealGasEOS,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    case::SimulationCase;
    time::Float64 = 0.0,
    active::Union{Nothing, ActiveSetState} = nothing,
    mu_t::Union{Nothing, AbstractVector{Float64}} = nothing,
)
    n = length(gen_x)
    ws = PolyhedronWorkspace(backend, n; max_planes = case.max_planes, max_vertices = case.max_vertices)
    metrics = PolyhedronMetrics(backend, n; max_planes = case.max_planes)
    status = zeros_device(backend, Int32, n)

    if active !== nothing
        h_max_cur = length(active.cell_h) > 0 ? Float64(maximum(active.cell_h)) : 1.0
        h_min_cur = length(active.cell_h) > 0 ? Float64(minimum(active.cell_h)) : 1.0
        mband = min(3.5 * h_max_cur, 5.0 * h_min_cur)
        r_init = max(12.0 * h_max_cur, 1.0)
        build_voronoi_cells!(
            ws, metrics, status,
            gen_x, gen_y, gen_z, domain;
            sdf = sdf,
            mirror_band = mband,
            ambient_x = active.amb_x,
            ambient_y = active.amb_y,
            ambient_z = active.amb_z,
            init_radius = r_init,
        )
    else
        build_voronoi_cells!(
            ws, metrics, status,
            gen_x, gen_y, gen_z, domain;
            sdf = sdf,
        )
    end
    Int(maximum(abs.(status))) == 0 || error("VTKHDF snapshot Voronoi build failed with non-zero status.")

    extra = if case.output.include_mu_t && mu_t !== nothing && length(mu_t) >= n
        (mu_t = view(mu_t, 1:n),)
    else
        NamedTuple()
    end

    write_vtkhdf_polyhedra(
        filepath, ws, metrics, gen_x, gen_y, gen_z, state, eos;
        time = time,
        extra_cell_scalars = extra,
    )
    return String(filepath)
end

function domain_has_solid_wall(domain::AbstractDomain)
    return domain.tag_xmin == FACE_SOLID_WALL ||
        domain.tag_xmax == FACE_SOLID_WALL ||
        domain.tag_ymin == FACE_SOLID_WALL ||
        domain.tag_ymax == FACE_SOLID_WALL ||
        domain.tag_zmin == FACE_SOLID_WALL ||
        domain.tag_zmax == FACE_SOLID_WALL
end

function build_case_base_flow(case::SimulationCase, rb_states::Vector{RigidBody6DOF})
    max_body_speed = 0.0
    for rb in rb_states
        spd = sqrt(rb.vel[1]^2 + rb.vel[2]^2 + rb.vel[3]^2)
        if spd > max_body_speed
            max_body_speed = spd
        end
    end
    amb = case.ambient_state
    return BaseFlowState(amb[1], amb[2], amb[3], amb[4], amb[5]; max_body_speed = max_body_speed)
end

function format_step_number(step::Int)
    s = string(step)
    return length(s) >= 6 ? s : ("0"^(6 - length(s)) * s)
end

function run_simulation_single_rank!(
    case::SimulationCase,
    backend;
    verbose::Bool = true,
)
    t_wall0 = time()
    rb_states = [b.rigid_body for b in case.bodies]
    n_bodies = length(case.bodies)
    last_forces = [(0.0, 0.0, 0.0) for _ in 1:n_bodies]
    last_torques = [(0.0, 0.0, 0.0) for _ in 1:n_bodies]
    has_moving_body = any(b -> b.motion !== :static, case.bodies)
    has_body_force = any(x -> x != 0.0, case.body_force)

    sdf_cur = build_composite_sdf(case.bodies, rb_states)
    use_active = case.active_set.enabled

    active = nothing
    gen_x = zeros_device(backend, Float64, 0)
    gen_y = zeros_device(backend, Float64, 0)
    gen_z = zeros_device(backend, Float64, 0)

    if use_active
        if n_bodies > 0
            active = bootstrap_active_collar(
                backend, sdf_cur, case.domain, case.active_set.config;
                max_planes = case.max_planes,
                max_vertices = case.max_vertices,
            )
        else
            r_init = case.active_set.bootstrap_region_radius > 0.0 ?
                case.active_set.bootstrap_region_radius :
                max(2.0 * case.active_set.config.h0, case.perturbation.radius)
            c_init = case.active_set.bootstrap_region_radius > 0.0 ?
                case.active_set.bootstrap_region_center :
                case.perturbation.center
            active = bootstrap_active_region(
                backend, c_init, r_init, case.domain, case.active_set.config;
                sdf = sdf_cur,
                max_planes = case.max_planes,
                max_vertices = case.max_vertices,
            )
        end
        gen_x = active.gen_x
        gen_y = active.gen_y
        gen_z = active.gen_z
    else
        case.domain isa DomainBounds || error("Bounded mode requires DomainBounds.")
        xs_h, ys_h, zs_h = generate_bounded_lattice_points(case.domain, sdf_cur, case.mesh)
        gen_x = to_device(backend, xs_h)
        gen_y = to_device(backend, ys_h)
        gen_z = to_device(backend, zs_h)
        if case.mesh.lloyd_sweeps > 0
            n_init = length(gen_x)
            ws_l = PolyhedronWorkspace(backend, n_init; max_planes = case.max_planes, max_vertices = case.max_vertices)
            met_l = PolyhedronMetrics(backend, n_init; max_planes = case.max_planes)
            st_l = zeros_device(backend, Int32, n_init)
            for _ in 1:case.mesh.lloyd_sweeps
                build_voronoi_cells!(ws_l, met_l, st_l, gen_x, gen_y, gen_z, case.domain; sdf = sdf_cur)
                lloyd_relax_step!(gen_x, gen_y, gen_z, met_l, case.domain; sdf = sdf_cur, beta = 0.35, max_step_fraction = 0.25)
            end
        end
    end

    n_cells = length(gen_x)
    state = EulerState(backend, n_cells)
    initialize_case_state!(state, gen_x, gen_y, gen_z, case)

    step0 = use_active ?
        build_active_static_step(active, 1.0, case.domain; sdf = sdf_cur, max_planes = case.max_planes, max_vertices = case.max_vertices) :
        build_static_voronoi_step(gen_x, gen_y, gen_z, 1.0, case.domain; sdf = sdf_cur, max_planes = case.max_planes, max_vertices = case.max_vertices)
    tot0 = compute_conserved_totals(state, step0.vol_mid)
    initial_totals = (tot0.mass, tot0.mom_x, tot0.mom_y, tot0.mom_z, tot0.energy)

    ref_as = ActiveSetReference(
        case.ambient_state[1], case.ambient_state[2], case.ambient_state[3], case.ambient_state[4], case.ambient_state[5],
        case.eos;
        L_ref = case.active_set.L_ref,
        U_ref = case.active_set.U_ref,
    )

    eff_motion = if use_active
        case.active_set.mesh_motion === :auto ? (has_moving_body ? :body_blended : :static) : case.active_set.mesh_motion
    else
        case.mesh.mesh_motion === :auto ? (has_moving_body ? :body_blended : :static) : case.mesh.mesh_motion
    end
    blend_radius = if use_active
        case.active_set.body_blend_radius > 0.0 ? case.active_set.body_blend_radius : 3.0 * active_collar_radius(case.active_set.config)
    else
        lx, ly, lz = domain_lengths(case.domain)
        0.25 * min(lx, ly, lz)
    end

    use_imex = case.solver.scheme in (:imex, :imex_rk2)
    written_files = String[]

    wmles_filter = if case.wmles_T_filter > 0.0
        wf = WMLESFilterState(backend, n_cells; T_filter = case.wmles_T_filter)
        p_init = PrimitiveState(backend, n_cells)
        conserved_to_primitive!(p_init, state, case.eos)
        initialize_wmles_filter!(wf, p_init)
        wf
    else
        nothing
    end

    t_cur = 0.0
    steps_done = 0
    max_gcl = 0.0
    max_cfl_a = 0.0
    max_pcg = 0
    peak_p = case.ambient_state[5]
    peak_mut = 0.0
    last_mu_t = nothing
    res_field = case.resolution === nothing ? nothing : ResolutionField(backend, n_cells)
    last_budget_scale = 1.0
    evaluated_resolution = false

    has_dof6_body = any(b -> b.motion === :dof6, case.bodies)
    static_step_cache = (!use_active && eff_motion === :static && !has_moving_body) ? step0 : nothing
    cached_probe_step = step0
    vol_start_cached = step0.vol_end
    fv_ws = ExplicitFVWorkspace(backend, n_cells, Int(step0.graph_mid.n_faces))
    imex_ws = use_imex ? IMEXWorkspace(backend, n_cells, Int(step0.graph_mid.n_faces)) : nothing
    state_next = EulerState(backend, n_cells)

    if verbose && case.output.log_every > 0
        println("[typhoon] Starting case $(case.name) on $(typeof(backend)) (N=$n_cells, scheme=$(case.solver.scheme), active_set=$use_active)")
    end

    for step_idx in 1:case.max_steps
        if case.t_end > 0.0 && t_cur >= case.t_end - 1.0e-14
            break
        end

        n_cells = use_active ? length(active.gen_x) : length(gen_x)
        if use_active
            gen_x = active.gen_x
            gen_y = active.gen_y
            gen_z = active.gen_z
        end

        if length(state_next) != n_cells
            state_next = EulerState(backend, n_cells)
        end
        if wmles_filter !== nothing && length(wmles_filter.rho) != n_cells
            wmles_filter = WMLESFilterState(backend, n_cells; T_filter = case.wmles_T_filter)
            p_re = PrimitiveState(backend, n_cells)
            conserved_to_primitive!(p_re, state, case.eos)
            initialize_wmles_filter!(wmles_filter, p_re)
        end

        sdf_start = build_composite_sdf(case.bodies, rb_states)
        wall_bc_cur = resolve_effective_wall_bc(case, rb_states)
        fv_cfg_cur = build_fv_config(case, wall_bc_cur)
        imex_cfg_cur = use_imex ? build_imex_config(case, fv_cfg_cur) : nothing

        dt = if case.dt_fixed > 0.0
            case.dt_fixed
        else
            probe_step = if static_step_cache !== nothing
                static_step_cache
            elseif cached_probe_step !== nothing && length(cached_probe_step.vol_end) == n_cells
                cached_probe_step
            elseif use_active
                build_active_static_step(active, 1.0, case.domain; sdf = sdf_start, max_planes = case.max_planes, max_vertices = case.max_vertices)
            else
                build_static_voronoi_step(gen_x, gen_y, gen_z, 1.0, case.domain; sdf = sdf_start, max_planes = case.max_planes, max_vertices = case.max_vertices)
            end
            if vol_start_cached === nothing && length(probe_step.vol_end) == n_cells
                vol_start_cached = probe_step.vol_end
            end
            if use_imex
                ensure_imex_workspace!(imex_ws, n_cells, Int(probe_step.graph_mid.n_faces))
                compute_imex_dt(state, probe_step, imex_cfg_cur; workspace = imex_ws, t = t_cur, dt_max = case.dt_max)
            else
                ensure_explicit_workspace!(fv_ws, n_cells, Int(probe_step.graph_mid.n_faces))
                conserved_to_primitive!(fv_ws.prim, state, case.eos)
                mut_probe = nothing
                if is_turbulence_active(case.turbulence)
                    compute_wlsq_gradients!(
                        fv_ws.grads, fv_ws.prim, probe_step.graph_mid,
                        probe_step.gen_x_mid, probe_step.gen_y_mid, probe_step.gen_z_mid,
                        probe_step.centroid_x_mid, probe_step.centroid_y_mid, probe_step.centroid_z_mid,
                        probe_step.face_dist,
                    )
                    compute_wale_eddy_viscosity!(fv_ws.mu_t, fv_ws.prim, fv_ws.grads, probe_step.vol_mid, case.turbulence)
                    mut_probe = fv_ws.mu_t
                end
                min(
                    compute_explicit_dt(
                        fv_ws.prim, case.eos, probe_step.graph_mid, probe_step.vol_mid, probe_step.face_dist;
                        mu_t = mut_probe,
                        Pr_t = turbulence_prandtl(case.turbulence),
                        cfl = case.cfl,
                    ),
                    case.dt_max,
                )
            end
        end

        if case.t_end > 0.0
            dt = min(dt, case.t_end - t_cur)
        end
        (isfinite(dt) && dt > 0.0) || error("Non-positive or non-finite time step dt=$dt at step $step_idx.")

        rb_pred = Vector{RigidBody6DOF}(undef, n_bodies)
        rb_mid = Vector{RigidBody6DOF}(undef, n_bodies)
        for bi in 1:n_bodies
            if case.bodies[bi].motion === :static
                rb_pred[bi] = rb_states[bi]
                rb_mid[bi] = rb_states[bi]
            elseif case.bodies[bi].motion === :prescribed
                rb_pred[bi] = advance_prescribed_body(rb_states[bi], dt)
                rb_mid[bi] = midpoint_rigid_body(rb_states[bi], rb_pred[bi])
            else
                rb_pred[bi] = advance_rigid_body_6dof(rb_states[bi], last_forces[bi], last_torques[bi], dt)
                rb_mid[bi] = midpoint_rigid_body(rb_states[bi], rb_pred[bi])
            end
        end

        sdf_end = build_composite_sdf(case.bodies, rb_pred)
        sdf_mid = has_moving_body ? interpolate_sdf(sdf_start, sdf_end, 0.5) : sdf_start

        step_geom = if eff_motion === :static && !has_moving_body
            if static_step_cache !== nothing
                with_dt(static_step_cache, dt)
            elseif cached_probe_step !== nothing && length(cached_probe_step.vol_end) == n_cells
                with_dt(cached_probe_step, dt)
            elseif use_active
                build_active_static_step(active, dt, case.domain; sdf = sdf_start, max_planes = case.max_planes, max_vertices = case.max_vertices)
            else
                build_static_voronoi_step(gen_x, gen_y, gen_z, dt, case.domain; sdf = sdf_start, max_planes = case.max_planes, max_vertices = case.max_vertices)
            end
        else
            vel_x = zeros_device(backend, Float64, n_cells)
            vel_y = zeros_device(backend, Float64, n_cells)
            vel_z = zeros_device(backend, Float64, n_cells)
            prim_vel = use_imex ? imex_ws.fv_ws.prim : fv_ws.prim
            if length(prim_vel) != n_cells
                prim_vel = PrimitiveState(backend, n_cells)
            end
            if eff_motion === :lagrangian
                conserved_to_primitive!(prim_vel, state, case.eos)
            end
            compute_generator_velocities!(vel_x, vel_y, vel_z, gen_x, gen_y, gen_z, prim_vel, eff_motion, case, rb_states, blend_radius)
            vol_cache_arg = (vol_start_cached !== nothing && length(vol_start_cached) == n_cells) ? vol_start_cached : nothing
            if use_active
                amb_vel = (case.ambient_state[2], case.ambient_state[3], case.ambient_state[4])
                build_active_moving_step(
                    active, vel_x, vel_y, vel_z, dt, case.domain;
                    sdf_start = sdf_start,
                    sdf_end = sdf_end,
                    sdf_mid = sdf_mid,
                    ambient_velocity = amb_vel,
                    vol_start_cached = vol_cache_arg,
                    compute_topology_stats = false,
                    max_planes = case.max_planes,
                    max_vertices = case.max_vertices,
                    preconditioner = case.solver.preconditioner,
                )
            else
                build_moving_voronoi_step(
                    gen_x, gen_y, gen_z, vel_x, vel_y, vel_z, dt, case.domain;
                    sdf_start = sdf_start,
                    sdf_end = sdf_end,
                    sdf_mid = sdf_mid,
                    vol_start_cached = vol_cache_arg,
                    compute_topology_stats = false,
                    max_planes = case.max_planes,
                    max_vertices = case.max_vertices,
                    preconditioner = case.solver.preconditioner,
                )
            end
        end

        if eff_motion !== :static || has_moving_body
            gcl = compute_gcl_residuals(step_geom)
            max_gcl = max(max_gcl, gcl.max_abs)
        end

        wall_bc_step = resolve_effective_wall_bc(case, rb_mid)
        fv_cfg_step = build_fv_config(case, wall_bc_step)
        n_faces = Int(step_geom.graph_mid.n_faces)

        if use_imex
            imex_cfg_step = build_imex_config(case, fv_cfg_step)
            ensure_imex_workspace!(imex_ws, n_cells, n_faces)
            res_imex = if case.solver.scheme === :imex_rk2
                advance_imex_rk2!(state_next, state, step_geom, imex_cfg_step; workspace = imex_ws, t = t_cur, wmles_filter = wmles_filter)
            else
                advance_imex_step!(state_next, state, step_geom, imex_cfg_step; workspace = imex_ws, t = t_cur, wmles_filter = wmles_filter)
            end
            max_cfl_a = max(max_cfl_a, res_imex.max_cfl_a)
            max_pcg = max(max_pcg, Int(res_imex.total_pcg_iters))
            last_mu_t = imex_ws.fv_ws.mu_t
        else
            ensure_explicit_workspace!(fv_ws, n_cells, n_faces)
            if case.solver.scheme === :ssprk2
                advance_explicit_fv_ssprk2!(state_next, state, step_geom, fv_cfg_step; workspace = fv_ws, t = t_cur, wmles_filter = wmles_filter)
            else
                advance_explicit_fv_step!(state_next, state, step_geom, fv_cfg_step; workspace = fv_ws, t = t_cur, wmles_filter = wmles_filter)
            end
            last_mu_t = fv_ws.mu_t
        end

        if has_body_force
            apply_volumetric_body_force!(state_next, case.body_force[1], case.body_force[2], case.body_force[3], dt)
        end

        if n_bodies > 0
            need_filter = (n_bodies > 1) || domain_has_solid_wall(case.domain)
            h_char = use_active ? case.active_set.config.h0 : estimate_cloud_spacing(gen_x, gen_y, gen_z, case.domain)
            tol_b = need_filter ? max(0.75 * h_char, 1.0e-3) : Inf
            for bi in 1:n_bodies
                bsdf_mid = build_body_sdf_at_state(case.bodies[bi], rb_mid[bi])
                tr = if use_imex
                    integrate_wall_forces_and_torques(step_geom.graph_mid, imex_ws, rb_mid[bi].pos; body_sdf = bsdf_mid, sdf_tol = tol_b)
                else
                    integrate_wall_forces_and_torques(step_geom.graph_mid, fv_ws, rb_mid[bi].pos; body_sdf = bsdf_mid, sdf_tol = tol_b)
                end
                last_forces[bi] = tr.force
                last_torques[bi] = tr.torque
                if case.bodies[bi].motion === :prescribed
                    rb_states[bi] = rb_pred[bi]
                elseif case.bodies[bi].motion === :dof6
                    rb_states[bi] = advance_rigid_body_6dof(rb_states[bi], tr.force, tr.torque, dt)
                end
            end
        end

        copy_state!(state, state_next)
        if use_active && (eff_motion !== :static || has_moving_body)
            commit_active_motion!(active, step_geom; ambient_velocity = (case.ambient_state[2], case.ambient_state[3], case.ambient_state[4]))
        elseif !use_active && (eff_motion !== :static || has_moving_body)
            copyto!(gen_x, step_geom.gen_x_end)
            copyto!(gen_y, step_geom.gen_y_end)
            copyto!(gen_z, step_geom.gen_z_end)
        end

        prim_cur = use_imex ? imex_ws.fv_ws.prim : fv_ws.prim
        conserved_to_primitive!(prim_cur, state, case.eos)
        if wmles_filter !== nothing
            update_wmles_filter!(wmles_filter, prim_cur, dt)
        end

        if n_cells > 0
            peak_p = max(peak_p, Float64(maximum(prim_cur.p)))
            if last_mu_t !== nothing && length(last_mu_t) >= n_cells
                peak_mut = max(peak_mut, Float64(maximum(view(last_mu_t, 1:n_cells))))
            end
        end

        t_cur += dt
        steps_done = step_idx
        sdf_cur = build_composite_sdf(case.bodies, rb_states)
        if eff_motion === :static && !has_moving_body
            cached_probe_step = step_geom
            vol_start_cached = step_geom.vol_end
        elseif !has_dof6_body
            cached_probe_step = nothing
            vol_start_cached = step_geom.vol_end
        else
            cached_probe_step = nothing
            vol_start_cached = nothing
        end

        if use_active && case.active_set.adapt_every > 0 && (step_idx % case.active_set.adapt_every == 0)
            adapt_step = if case.resolution !== nothing
                step_adapt = (eff_motion === :static && !has_moving_body) ?
                    step_geom :
                    build_active_static_step(active, 1.0, case.domain; sdf = sdf_cur, max_planes = case.max_planes, max_vertices = case.max_vertices)
                base_flow_cur = build_case_base_flow(case, rb_states)
                compute_resolution_field!(
                    res_field, state, step_adapt, case.eos, base_flow_cur, case.domain, sdf_cur, case.resolution;
                    mu_t = last_mu_t,
                    wall_bc = wall_bc_step,
                )
                last_budget_scale = res_field.budget_scale
                evaluated_resolution = true
                state, _, post_step = adapt_active_set!(
                    active, state, case.eos, ref_as, case.domain, sdf_cur, case.active_set.config;
                    step = step_adapt,
                    res_config = case.resolution,
                    res_field = res_field,
                    max_cells = case.resolution.max_cells,
                    enable_spawn = case.active_set.enable_spawn,
                    enable_prune = case.active_set.enable_prune,
                    enable_sliver_cull = case.active_set.enable_sliver_cull,
                    enable_body_refine = false,
                    enable_interior_split = true,
                    enable_far_coarsen = case.active_set.enable_far_coarsen,
                    return_step = true,
                    max_planes = case.max_planes,
                    max_vertices = case.max_vertices,
                )
                post_step
            else
                state, _, post_step = adapt_active_set!(
                    active, state, case.eos, ref_as, case.domain, sdf_cur, case.active_set.config;
                    enable_spawn = case.active_set.enable_spawn,
                    enable_prune = case.active_set.enable_prune,
                    enable_sliver_cull = case.active_set.enable_sliver_cull,
                    enable_body_refine = case.active_set.enable_body_refine,
                    enable_far_coarsen = case.active_set.enable_far_coarsen,
                    return_step = true,
                    max_planes = case.max_planes,
                    max_vertices = case.max_vertices,
                )
                post_step
            end
            gen_x = active.gen_x
            gen_y = active.gen_y
            gen_z = active.gen_z
            n_cells = length(gen_x)
            if adapt_step !== nothing && length(adapt_step.vol_end) == n_cells
                cached_probe_step = adapt_step
                vol_start_cached = adapt_step.vol_end
            else
                cached_probe_step = nothing
                vol_start_cached = nothing
            end
        end

        if case.output.vtkhdf_every > 0 && (step_idx % case.output.vtkhdf_every == 0)
            fname = joinpath(case.output.directory, "$(case.output.prefix)_step$(format_step_number(step_idx)).vtkhdf")
            push!(written_files, write_case_vtkhdf_snapshot(
                fname, backend, gen_x, gen_y, gen_z, state, case.eos, case.domain, sdf_cur, case;
                time = t_cur,
                active = active,
                mu_t = last_mu_t,
            ))
        end

        if verbose && case.output.log_every > 0 && (step_idx % case.output.log_every == 0 || step_idx == 1)
            println("[typhoon] step=$step_idx t=$(round(t_cur; sigdigits=5)) dt=$(round(dt; sigdigits=4)) N=$n_cells p_max=$(round(peak_p; sigdigits=5))")
        end
    end

    n_final = use_active ? length(active.gen_x) : length(gen_x)
    if use_active
        gen_x = active.gen_x
        gen_y = active.gen_y
        gen_z = active.gen_z
    end
    step_final = use_active ?
        build_active_static_step(active, 1.0, case.domain; sdf = sdf_cur, max_planes = case.max_planes, max_vertices = case.max_vertices) :
        build_static_voronoi_step(gen_x, gen_y, gen_z, 1.0, case.domain; sdf = sdf_cur, max_planes = case.max_planes, max_vertices = case.max_vertices)
    totf = compute_conserved_totals(state, step_final.vol_mid)
    final_totals = (totf.mass, totf.mom_x, totf.mom_y, totf.mom_z, totf.energy)

    if case.resolution !== nothing && (!evaluated_resolution || !use_active) && n_final > 0
        base_flow_final = build_case_base_flow(case, rb_states)
        compute_resolution_field!(
            res_field, state, step_final, case.eos, base_flow_final, case.domain, sdf_cur, case.resolution;
            mu_t = last_mu_t,
            wall_bc = resolve_effective_wall_bc(case, rb_states),
        )
        last_budget_scale = res_field.budget_scale
    end

    if case.output.write_final_vtkhdf
        fname = joinpath(case.output.directory, "$(case.output.prefix)_final.vtkhdf")
        push!(written_files, write_case_vtkhdf_snapshot(
            fname, backend, gen_x, gen_y, gen_z, state, case.eos, case.domain, sdf_cur, case;
            time = t_cur,
            active = active,
            mu_t = last_mu_t,
        ))
    end

    wall_s = time() - t_wall0
    if verbose && case.output.log_every > 0
        println("[typhoon] Completed $(case.name): $steps_done steps, t=$(round(t_cur; sigdigits=5)), N=$n_final in $(round(wall_s; digits=2)) s")
    end

    return SimulationResult(
        case.name,
        steps_done,
        t_cur,
        n_final,
        max_gcl,
        max_cfl_a,
        max_pcg,
        peak_p,
        peak_mut,
        initial_totals,
        final_totals,
        rb_states,
        last_forces,
        last_torques,
        written_files,
        wall_s,
        state,
        active,
        last_budget_scale,
    )
end

function run_simulation_distributed!(
    case::SimulationCase,
    backend,
    comm::MPI.Comm;
    verbose::Bool = true,
)
    !case.active_set.enabled ||
        throw(ArgumentError("Multi-rank MPI run_simulation! currently supports bounded DomainBounds cases (active_set.enabled = false)."))
    case.domain isa DomainBounds ||
        throw(ArgumentError("Multi-rank MPI run_simulation! requires a bounded DomainBounds."))

    if backend isa CUDABackend
        bind_mpi_gpu_device!(comm)
    end

    rank = MPI.Comm_rank(comm)
    t_wall0 = time()
    rb_states = [b.rigid_body for b in case.bodies]
    n_bodies = length(case.bodies)
    last_forces = [(0.0, 0.0, 0.0) for _ in 1:n_bodies]
    last_torques = [(0.0, 0.0, 0.0) for _ in 1:n_bodies]
    has_moving_body = any(b -> b.motion !== :static, case.bodies)
    has_body_force = any(x -> x != 0.0, case.body_force)

    sdf_cur = build_composite_sdf(case.bodies, rb_states)
    part = generate_bounded_lattice_points_distributed(case.domain, sdf_cur, case.mesh, comm)

    owned_x = to_device(backend, part.x)
    owned_y = to_device(backend, part.y)
    owned_z = to_device(backend, part.z)
    owned_gids = part.global_ids

    mesh_cur = build_distributed_voronoi(
        backend, owned_x, owned_y, owned_z, owned_gids, case.domain, comm;
        sdf = sdf_cur,
        max_planes = case.max_planes,
        max_vertices = case.max_vertices,
    )
    halo = mesh_cur.halo
    n_owned = Int(halo.n_owned)
    n_total = Int(halo.n_total)

    state = EulerState(backend, n_total)
    initialize_case_state!(state, mesh_cur.gen_x, mesh_cur.gen_y, mesh_cur.gen_z, case)
    exchange_state_halo!(state, halo)

    tot0 = compute_distributed_conserved_totals(state, mesh_cur.volume, n_owned, comm)
    initial_totals = (tot0.mass, tot0.mom_x, tot0.mom_y, tot0.mom_z, tot0.energy)

    use_imex = case.solver.scheme in (:imex, :imex_rk2)
    eff_motion = case.mesh.mesh_motion === :auto ? (has_moving_body ? :body_blended : :static) : case.mesh.mesh_motion
    lx, ly, lz = domain_lengths(case.domain)
    blend_radius = 0.25 * min(lx, ly, lz)

    wmles_filter = if case.wmles_T_filter > 0.0
        wf = WMLESFilterState(backend, n_total; T_filter = case.wmles_T_filter)
        p_init = PrimitiveState(backend, n_total)
        conserved_to_primitive!(p_init, state, case.eos)
        initialize_wmles_filter!(wf, p_init)
        wf
    else
        nothing
    end

    t_cur = 0.0
    steps_done = 0
    max_gcl = 0.0
    max_cfl_a = 0.0
    max_pcg = 0
    peak_p = case.ambient_state[5]
    peak_mut = 0.0
    last_mu_t = nothing
    written_files = String[]

    fv_ws = ExplicitFVWorkspace(backend, n_total, Int(mesh_cur.graph.n_faces))
    imex_ws = use_imex ? IMEXWorkspace(backend, n_total, Int(mesh_cur.graph.n_faces)) : nothing
    state_next = EulerState(backend, n_total)

    if verbose && rank == 0 && case.output.log_every > 0
        println("[typhoon] Starting distributed case $(case.name) on $(MPI.Comm_size(comm)) MPI ranks (N_global=$(halo.global_n_cells))")
    end

    for step_idx in 1:case.max_steps
        if case.t_end > 0.0 && t_cur >= case.t_end - 1.0e-14
            break
        end

        n_owned = Int(mesh_cur.halo.n_owned)
        n_total = Int(mesh_cur.halo.n_total)
        n_faces = Int(mesh_cur.graph.n_faces)

        dt = if case.dt_fixed > 0.0
            case.dt_fixed
        else
            p_tmp = PrimitiveState(backend, n_total)
            conserved_to_primitive!(p_tmp, state, case.eos)
            loc_dt = compute_explicit_dt(
                p_tmp, case.eos, mesh_cur.graph, mesh_cur.volume, mesh_cur.face_dist;
                cfl = use_imex ? case.solver.cfl_conv : case.cfl,
            )
            min(Float64(MPI.Allreduce(loc_dt, MPI.MIN, comm)), case.dt_max)
        end
        if case.t_end > 0.0
            dt = min(dt, case.t_end - t_cur)
        end
        (isfinite(dt) && dt > 0.0) || error("Non-positive or non-finite distributed dt=$dt at step $step_idx.")

        sdf_start = build_composite_sdf(case.bodies, rb_states)
        rb_pred = Vector{RigidBody6DOF}(undef, n_bodies)
        rb_mid = Vector{RigidBody6DOF}(undef, n_bodies)
        for bi in 1:n_bodies
            if case.bodies[bi].motion === :static
                rb_pred[bi] = rb_states[bi]
                rb_mid[bi] = rb_states[bi]
            elseif case.bodies[bi].motion === :prescribed
                rb_pred[bi] = advance_prescribed_body(rb_states[bi], dt)
                rb_mid[bi] = midpoint_rigid_body(rb_states[bi], rb_pred[bi])
            else
                rb_pred[bi] = advance_rigid_body_6dof(rb_states[bi], last_forces[bi], last_torques[bi], dt)
                rb_mid[bi] = midpoint_rigid_body(rb_states[bi], rb_pred[bi])
            end
        end
        sdf_end = build_composite_sdf(case.bodies, rb_pred)

        wall_bc_step = resolve_effective_wall_bc(case, rb_mid)
        fv_cfg_step = build_fv_config(case, wall_bc_step)

        step_mesh = mesh_cur
        face_wn = nothing
        vol_start = nothing
        vol_end = nothing

        if eff_motion !== :static || has_moving_body
            vel_x = zeros_device(backend, Float64, n_owned)
            vel_y = zeros_device(backend, Float64, n_owned)
            vel_z = zeros_device(backend, Float64, n_owned)
            p_vel = PrimitiveState(backend, n_total)
            if eff_motion === :lagrangian
                conserved_to_primitive!(p_vel, state, case.eos)
            end
            compute_generator_velocities!(vel_x, vel_y, vel_z, owned_x, owned_y, owned_z, p_vel, eff_motion, case, rb_states, blend_radius)
            dstep = build_distributed_moving_voronoi_step(
                backend, owned_x, owned_y, owned_z, vel_x, vel_y, vel_z, owned_gids, dt, case.domain, comm;
                sdf_start = sdf_start,
                sdf_end = sdf_end,
                max_planes = case.max_planes,
                max_vertices = case.max_vertices,
                mesh_start_cached = mesh_cur,
                preconditioner = case.solver.preconditioner,
            )
            max_gcl = max(max_gcl, dstep.max_gcl_residual)
            step_mesh = dstep.mesh_mid
            face_wn = dstep.face_wn
            vol_start = dstep.vol_start
            vol_end = dstep.vol_end
            mesh_cur = dstep.mesh_end
            owned_x = dstep.owned_x_end
            owned_y = dstep.owned_y_end
            owned_z = dstep.owned_z_end

            n_tot_mid = Int(step_mesh.halo.n_total)
            if length(state) != n_tot_mid
                st_new = EulerState(backend, n_tot_mid)
                if n_owned > 0
                    copyto!(view(st_new.rho, 1:n_owned), view(state.rho, 1:n_owned))
                    copyto!(view(st_new.rhou, 1:n_owned), view(state.rhou, 1:n_owned))
                    copyto!(view(st_new.rhov, 1:n_owned), view(state.rhov, 1:n_owned))
                    copyto!(view(st_new.rhow, 1:n_owned), view(state.rhow, 1:n_owned))
                    copyto!(view(st_new.rhoE, 1:n_owned), view(state.rhoE, 1:n_owned))
                end
                state = st_new
                state_next = EulerState(backend, n_tot_mid)
            end
            exchange_state_halo!(state, step_mesh.halo)
            n_total = n_tot_mid
            n_faces = Int(step_mesh.graph.n_faces)
        end

        if use_imex
            imex_cfg_step = build_imex_config(case, fv_cfg_step)
            ensure_imex_workspace!(imex_ws, n_total, n_faces)
            res_imex = advance_distributed_imex_step!(
                state_next, state, step_mesh, dt, imex_cfg_step;
                workspace = imex_ws,
                face_wn = face_wn,
                vol_start = vol_start,
                vol_end = vol_end,
                t = t_cur,
                wmles_filter = wmles_filter,
            )
            max_cfl_a = max(max_cfl_a, res_imex.max_cfl_a)
            max_pcg = max(max_pcg, Int(res_imex.total_pcg_iters))
            last_mu_t = imex_ws.fv_ws.mu_t
        else
            ensure_explicit_workspace!(fv_ws, n_total, n_faces)
            advance_distributed_explicit_fv_step!(
                state_next, state, step_mesh, dt, fv_cfg_step;
                workspace = fv_ws,
                face_wn = face_wn,
                vol_start = vol_start,
                vol_end = vol_end,
                t = t_cur,
                wmles_filter = wmles_filter,
            )
            last_mu_t = fv_ws.mu_t
        end

        if has_body_force
            apply_volumetric_body_force!(state_next, case.body_force[1], case.body_force[2], case.body_force[3], dt)
            exchange_state_halo!(state_next, step_mesh.halo)
        end

        if n_bodies > 0
            need_filter = (n_bodies > 1) || domain_has_solid_wall(case.domain)
            h_char = estimate_cloud_spacing(mesh_cur.gen_x, mesh_cur.gen_y, mesh_cur.gen_z, case.domain)
            tol_b = need_filter ? max(0.75 * h_char, 1.0e-3) : Inf
            for bi in 1:n_bodies
                bsdf_mid = build_body_sdf_at_state(case.bodies[bi], rb_mid[bi])
                tr = if use_imex
                    integrate_wall_forces_and_torques(step_mesh.graph, imex_ws, rb_mid[bi].pos; body_sdf = bsdf_mid, sdf_tol = tol_b, comm = comm)
                else
                    integrate_wall_forces_and_torques(step_mesh.graph, fv_ws, rb_mid[bi].pos; body_sdf = bsdf_mid, sdf_tol = tol_b, comm = comm)
                end
                last_forces[bi] = tr.force
                last_torques[bi] = tr.torque
                if case.bodies[bi].motion === :prescribed
                    rb_states[bi] = rb_pred[bi]
                elseif case.bodies[bi].motion === :dof6
                    rb_states[bi] = advance_rigid_body_6dof(rb_states[bi], tr.force, tr.torque, dt)
                end
            end
        end

        if length(state) != Int(mesh_cur.halo.n_total)
            n_tot_end = Int(mesh_cur.halo.n_total)
            st_end = EulerState(backend, n_tot_end)
            if n_owned > 0
                copyto!(view(st_end.rho, 1:n_owned), view(state_next.rho, 1:n_owned))
                copyto!(view(st_end.rhou, 1:n_owned), view(state_next.rhou, 1:n_owned))
                copyto!(view(st_end.rhov, 1:n_owned), view(state_next.rhov, 1:n_owned))
                copyto!(view(st_end.rhow, 1:n_owned), view(state_next.rhow, 1:n_owned))
                copyto!(view(st_end.rhoE, 1:n_owned), view(state_next.rhoE, 1:n_owned))
            end
            state = st_end
            state_next = EulerState(backend, n_tot_end)
            exchange_state_halo!(state, mesh_cur.halo)
        else
            copy_state!(state, state_next)
        end

        prim_loc = PrimitiveState(backend, Int(mesh_cur.halo.n_total))
        conserved_to_primitive!(prim_loc, state, case.eos)
        if wmles_filter !== nothing && length(wmles_filter.rho) == length(prim_loc)
            update_wmles_filter!(wmles_filter, prim_loc, dt)
        end

        loc_pmax = n_owned > 0 ? Float64(maximum(view(prim_loc.p, 1:n_owned))) : 0.0
        peak_p = max(peak_p, Float64(MPI.Allreduce(loc_pmax, MPI.MAX, comm)))
        if last_mu_t !== nothing && n_owned > 0
            loc_mmax = Float64(maximum(view(last_mu_t, 1:n_owned)))
            peak_mut = max(peak_mut, Float64(MPI.Allreduce(loc_mmax, MPI.MAX, comm)))
        end

        t_cur += dt
        steps_done = step_idx
        sdf_cur = build_composite_sdf(case.bodies, rb_states)

        if case.output.vtkhdf_every > 0 && (step_idx % case.output.vtkhdf_every == 0)
            fname = joinpath(case.output.directory, "$(case.output.prefix)_step$(format_step_number(step_idx)).vtkhdf")
            extra = (case.output.include_mu_t && last_mu_t !== nothing) ? (mu_t = last_mu_t,) : NamedTuple()
            write_vtkhdf_polyhedra_parallel(
                fname, mesh_cur, state, case.eos, case.domain;
                sdf = sdf_cur,
                time = t_cur,
                extra_cell_scalars = extra,
                max_planes = case.max_planes,
                max_vertices = case.max_vertices,
            )
            push!(written_files, fname)
        end
    end

    totf = compute_distributed_conserved_totals(state, mesh_cur.volume, Int(mesh_cur.halo.n_owned), comm)
    final_totals = (totf.mass, totf.mom_x, totf.mom_y, totf.mom_z, totf.energy)

    last_budget_scale = 1.0
    if case.resolution !== nothing
        res_field_dist = ResolutionField(backend, Int(mesh_cur.halo.n_total))
        base_flow_final = build_case_base_flow(case, rb_states)
        compute_resolution_field!(
            res_field_dist, state, mesh_cur, case.eos, base_flow_final, case.domain, sdf_cur, case.resolution;
            mu_t = last_mu_t,
            wall_bc = resolve_effective_wall_bc(case, rb_states),
        )
        last_budget_scale = res_field_dist.budget_scale
    end

    if case.output.write_final_vtkhdf
        fname = joinpath(case.output.directory, "$(case.output.prefix)_final.vtkhdf")
        extra = (case.output.include_mu_t && last_mu_t !== nothing) ? (mu_t = last_mu_t,) : NamedTuple()
        write_vtkhdf_polyhedra_parallel(
            fname, mesh_cur, state, case.eos, case.domain;
            sdf = sdf_cur,
            time = t_cur,
            extra_cell_scalars = extra,
            max_planes = case.max_planes,
            max_vertices = case.max_vertices,
        )
        push!(written_files, fname)
    end

    wall_s = time() - t_wall0
    if verbose && rank == 0 && case.output.log_every > 0
        println("[typhoon] Completed distributed $(case.name): $steps_done steps, t=$(round(t_cur; sigdigits=5)) in $(round(wall_s; digits=2)) s")
    end

    return SimulationResult(
        case.name,
        steps_done,
        t_cur,
        Int(mesh_cur.halo.global_n_cells),
        max_gcl,
        max_cfl_a,
        max_pcg,
        peak_p,
        peak_mut,
        initial_totals,
        final_totals,
        rb_states,
        last_forces,
        last_torques,
        written_files,
        wall_s,
        state,
        nothing,
        last_budget_scale,
    )
end

"""
    run_simulation!(case::SimulationCase; backend=nothing, comm=nothing, verbose=true) -> SimulationResult

Execute a complete `typhoon` simulation defined by `case`, dispatching to
single-rank CPU/CUDA execution (supporting both zero-outer-box active-set and
bounded domains, explicit/IMEX schemes, WALE/WMLES turbulence, and 6-DOF rigid
bodies) or Julia-side `MPI.jl` distributed execution when `comm` has multiple
ranks (or `case.use_mpi == true` under `mpiexec`).
"""
function run_simulation!(
    case::SimulationCase;
    backend = nothing,
    comm::Union{Nothing, MPI.Comm} = nothing,
    verbose::Bool = true,
)
    resolved_backend = resolve_case_backend(case.backend_name, backend)
    active_comm = comm
    if active_comm === nothing && case.use_mpi && MPI.Initialized() && MPI.Comm_size(MPI.COMM_WORLD) > 1
        active_comm = MPI.COMM_WORLD
    end

    if active_comm !== nothing && MPI.Comm_size(active_comm) > 1
        return run_simulation_distributed!(case, resolved_backend, active_comm; verbose = verbose)
    else
        return run_simulation_single_rank!(case, resolved_backend; verbose = verbose)
    end
end
