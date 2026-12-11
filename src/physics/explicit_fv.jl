"""
    ExplicitFVConfig{L, O, W, T}

Configuration for the moving-frame explicit all-speed finite-volume solver.

Fields:
- `eos::IdealGasEOS`: ideal-gas thermodynamic and viscous properties
- `ma_limit::Float64`: HLLC-LM low-Mach transition threshold (default `0.3`)
- `limiter::L`: polyhedral slope limiter (default `BarthJespersenLimiter()`)
- `open_bc::O`: open boundary reference state provider (`FACE_OPEN`)
- `wall_bc::W`: solid wall boundary condition (`FACE_SOLID_WALL`)
- `turbulence::T`: subfilter-scale turbulence closure (default `NoTurbulenceModel()`)
"""
struct ExplicitFVConfig{
    L <: AbstractSlopeLimiter,
    O <: AbstractOpenBC,
    W <: AbstractWallBC,
    T <: AbstractTurbulenceModel,
}
    eos::IdealGasEOS
    ma_limit::Float64
    limiter::L
    open_bc::O
    wall_bc::W
    turbulence::T
end

function ExplicitFVConfig(;
    eos::IdealGasEOS = IdealGasEOS(),
    ma_limit::Float64 = 0.3,
    limiter::AbstractSlopeLimiter = BarthJespersenLimiter(),
    open_bc::AbstractOpenBC = UniformOpenBC(1.0, 0.0, 0.0, 0.0, 1.0),
    wall_bc::AbstractWallBC = SlipAdiabaticWallBC(),
    turbulence::AbstractTurbulenceModel = NoTurbulenceModel(),
)
    ma_limit >= 0.0 || error("ExplicitFVConfig requires ma_limit >= 0.0.")
    return ExplicitFVConfig(eos, ma_limit, limiter, open_bc, wall_bc, turbulence)
end

"""
    ExplicitFVWorkspace{VF}

Reusable device workspace holding primitive variables, cell gradients, slope
limiters, subfilter eddy viscosity `mu_t`, canonical face fluxes, and fast star
pressures for explicit FV steps (and Stage A predictor outputs consumed by M5 IMEX).
"""
mutable struct ExplicitFVWorkspace{VF <: AbstractVector{Float64}}
    prim::PrimitiveState{VF}
    grads::PrimitiveGradients{VF}
    lims::PrimitiveLimiters{VF}
    mu_t::VF
    flux_rho::VF
    flux_rhou::VF
    flux_rhov::VF
    flux_rhow::VF
    flux_rhoE::VF
    face_p_fast::VF
    face_pstar_dissipation::VF
    face_ma_loc::VF
    face_energy_pstar_factor::VF
    stage_state::EulerState{VF}
end

function ExplicitFVWorkspace(backend, n_cells::Integer, n_faces::Integer)
    nf = max(Int(n_faces), 1)
    fr = zeros_device(backend, Float64, nf)
    return ExplicitFVWorkspace{typeof(fr)}(
        PrimitiveState(backend, n_cells),
        PrimitiveGradients(backend, n_cells),
        PrimitiveLimiters(backend, n_cells),
        zeros_device(backend, Float64, n_cells),
        fr,
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        zeros_device(backend, Float64, nf),
        EulerState(backend, n_cells),
    )
end

function ensure_explicit_workspace!(
    ws::ExplicitFVWorkspace,
    n_cells::Integer,
    n_faces::Integer,
)
    backend = KernelAbstractions.get_backend(ws.flux_rho)
    if length(ws.prim) != Int(n_cells)
        ws.prim = PrimitiveState(backend, n_cells)
        ws.grads = PrimitiveGradients(backend, n_cells)
        ws.lims = PrimitiveLimiters(backend, n_cells)
        ws.mu_t = zeros_device(backend, Float64, n_cells)
        ws.stage_state = EulerState(backend, n_cells)
    end
    if length(ws.flux_rho) < Int(n_faces)
        nf = max(Int(n_faces), 1)
        ws.flux_rho = zeros_device(backend, Float64, nf)
        ws.flux_rhou = zeros_device(backend, Float64, nf)
        ws.flux_rhov = zeros_device(backend, Float64, nf)
        ws.flux_rhow = zeros_device(backend, Float64, nf)
        ws.flux_rhoE = zeros_device(backend, Float64, nf)
        ws.face_p_fast = zeros_device(backend, Float64, nf)
        ws.face_pstar_dissipation = zeros_device(backend, Float64, nf)
        ws.face_ma_loc = zeros_device(backend, Float64, nf)
        ws.face_energy_pstar_factor = zeros_device(backend, Float64, nf)
    end
    return ws
end

"""
    compute_explicit_face_fluxes!(ws, state, step, config; t=0.0, wmles_filter=nothing)

Decode primitives, evaluate WLSQ gradients, subfilter eddy viscosity `mu_t`,
and slope limiters (unless first-order, inviscid, and non-turbulent), and
compute canonical area-integrated face fluxes on `step.graph_mid` on-device.
"""
function compute_explicit_face_fluxes!(
    ws::ExplicitFVWorkspace,
    state::EulerState,
    step::MovingVoronoiStep,
    config::ExplicitFVConfig;
    t::Float64 = 0.0,
    wmles_filter::Union{Nothing, WMLESFilterState} = nothing,
)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_faces = Int(graph.n_faces)
    ensure_explicit_workspace!(ws, n_cells, n_faces)
    n_cells == 0 && return ws

    backend = KernelAbstractions.get_backend(state.rho)
    conserved_to_primitive!(ws.prim, state, config.eos)

    has_turb = is_turbulence_active(config.turbulence)
    need_grads = !(config.limiter isa FirstOrderLimiter) || (config.eos.mu > 0.0) || has_turb
    if need_grads
        compute_wlsq_gradients!(
            ws.grads,
            ws.prim,
            graph,
            step.gen_x_mid,
            step.gen_y_mid,
            step.gen_z_mid,
            step.centroid_x_mid,
            step.centroid_y_mid,
            step.centroid_z_mid,
            step.face_dist,
        )
    end

    compute_wale_eddy_viscosity!(ws.mu_t, ws.prim, ws.grads, step.vol_mid, config.turbulence)

    if config.limiter isa FirstOrderLimiter
        fill!(ws.lims.rho, 0.0)
        fill!(ws.lims.u, 0.0)
        fill!(ws.lims.v, 0.0)
        fill!(ws.lims.w, 0.0)
        fill!(ws.lims.p, 0.0)
    else
        compute_slope_limiters!(
            ws.lims,
            ws.prim,
            ws.grads,
            graph,
            step.vol_mid,
            step.gen_x_mid,
            step.gen_y_mid,
            step.gen_z_mid,
            step.centroid_x_mid,
            step.centroid_y_mid,
            step.centroid_z_mid,
            step.face_dist,
            config.limiter,
        )
    end

    use_filt = (wmles_filter !== nothing) && wmles_filter.initialized && (length(wmles_filter.rho) == n_cells)
    filt_rho = use_filt ? wmles_filter.rho : ws.prim.rho
    filt_u = use_filt ? wmles_filter.u : ws.prim.u
    filt_v = use_filt ? wmles_filter.v : ws.prim.v
    filt_w = use_filt ? wmles_filter.w : ws.prim.w
    filt_T = use_filt ? wmles_filter.T : ws.prim.T

    if n_faces > 0
        compute_explicit_face_fluxes_kernel!(backend)(
            ws.flux_rho,
            ws.flux_rhou,
            ws.flux_rhov,
            ws.flux_rhow,
            ws.flux_rhoE,
            ws.face_p_fast,
            ws.face_pstar_dissipation,
            ws.face_ma_loc,
            ws.face_energy_pstar_factor,
            ws.prim.rho,
            ws.prim.u,
            ws.prim.v,
            ws.prim.w,
            ws.prim.p,
            ws.prim.T,
            ws.grads.drho_dx, ws.grads.drho_dy, ws.grads.drho_dz,
            ws.grads.du_dx, ws.grads.du_dy, ws.grads.du_dz,
            ws.grads.dv_dx, ws.grads.dv_dy, ws.grads.dv_dz,
            ws.grads.dw_dx, ws.grads.dw_dy, ws.grads.dw_dz,
            ws.grads.dp_dx, ws.grads.dp_dy, ws.grads.dp_dz,
            ws.grads.dT_dx, ws.grads.dT_dy, ws.grads.dT_dz,
            ws.lims.rho,
            ws.lims.u,
            ws.lims.v,
            ws.lims.w,
            ws.lims.p,
            step.gen_x_mid,
            step.gen_y_mid,
            step.gen_z_mid,
            step.centroid_x_mid,
            step.centroid_y_mid,
            step.centroid_z_mid,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            graph.face_area,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            graph.face_cx,
            graph.face_cy,
            graph.face_cz,
            step.face_wn,
            step.face_dist,
            ws.mu_t,
            filt_rho,
            filt_u,
            filt_v,
            filt_w,
            filt_T,
            config.eos,
            config.ma_limit,
            config.open_bc,
            config.wall_bc,
            has_turb,
            turbulence_prandtl(config.turbulence),
            t;
            ndrange = n_faces,
        )
    end

    return ws
end

"""
    advance_explicit_fv_step!(state_next, state, step, config; workspace=nothing, t=0.0, wmles_filter=nothing) -> ExplicitFVWorkspace

Execute Stage A explicit moving-frame finite-volume predictor update on-device:
`V_i^{n+1} U_i^* = V_i^n U_i^n - dt * sum_{f in dV_i} s_{i,f} F^*_{U,f} A_f`.

Returns the populated `ExplicitFVWorkspace` containing face fluxes and fast
pressures (directly reusable by M5 Stage B IMEX).
"""
function advance_explicit_fv_step!(
    state_next::EulerState,
    state::EulerState,
    step::MovingVoronoiStep,
    config::ExplicitFVConfig;
    workspace::Union{Nothing, ExplicitFVWorkspace} = nothing,
    t::Float64 = 0.0,
    wmles_filter::Union{Nothing, WMLESFilterState} = nothing,
)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_faces = Int(graph.n_faces)
    backend = KernelAbstractions.get_backend(state.rho)
    ws = workspace === nothing ? ExplicitFVWorkspace(backend, n_cells, n_faces) : workspace

    compute_explicit_face_fluxes!(ws, state, step, config; t = t, wmles_filter = wmles_filter)

    if n_cells > 0
        apply_fv_update_kernel!(backend)(
            state_next.rho,
            state_next.rhou,
            state_next.rhov,
            state_next.rhow,
            state_next.rhoE,
            state.rho,
            state.rhou,
            state.rhov,
            state.rhow,
            state.rhoE,
            step.vol_start,
            step.vol_end,
            graph.cell_face_offsets,
            graph.cell_face_ids,
            graph.cell_face_sign,
            ws.flux_rho,
            ws.flux_rhou,
            ws.flux_rhov,
            ws.flux_rhow,
            ws.flux_rhoE,
            step.dt;
            ndrange = n_cells,
        )
    end
    return ws
end

@kernel function apply_ssprk2_stage2_kernel!(
    rho_next,
    rhou_next,
    rhov_next,
    rhow_next,
    rhoE_next,
    @Const(rho0),
    @Const(rhou0),
    @Const(rhov0),
    @Const(rhow0),
    @Const(rhoE0),
    @Const(rho1),
    @Const(rhou1),
    @Const(rhov1),
    @Const(rhow1),
    @Const(rhoE1),
    @Const(vol_start),
    @Const(vol_end),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(flux_rho),
    @Const(flux_rhou),
    @Const(flux_rhov),
    @Const(flux_rhow),
    @Const(flux_rhoE),
    dt::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        fr = 0.0
        fu = 0.0
        fv = 0.0
        fw = 0.0
        fe = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            sgn = Float64(cell_face_sign[idx])
            fr += sgn * flux_rho[f]
            fu += sgn * flux_rhou[f]
            fv += sgn * flux_rhov[f]
            fw += sgn * flux_rhow[f]
            fe += sgn * flux_rhoE[f]
        end
        v0 = vol_start[c]
        v1 = vol_end[c]
        inv_v1 = 1.0 / v1
        half_dt = 0.5 * dt
        rho_next[c] = (0.5 * (v0 * rho0[c] + v1 * rho1[c]) - half_dt * fr) * inv_v1
        rhou_next[c] = (0.5 * (v0 * rhou0[c] + v1 * rhou1[c]) - half_dt * fu) * inv_v1
        rhov_next[c] = (0.5 * (v0 * rhov0[c] + v1 * rhov1[c]) - half_dt * fv) * inv_v1
        rhow_next[c] = (0.5 * (v0 * rhow0[c] + v1 * rhow1[c]) - half_dt * fw) * inv_v1
        rhoE_next[c] = (0.5 * (v0 * rhoE0[c] + v1 * rhoE1[c]) - half_dt * fe) * inv_v1
    end
end

"""
    advance_explicit_fv_ssprk2!(state_next, state, step, config; workspace=nothing, t=0.0) -> ExplicitFVWorkspace

Advance conserved state across `step` using strong-stability-preserving
two-stage Runge-Kutta (SSP-RK2 / Heun) on-device:
- Stage 1: `V^{n+1} U^{(1)} = V^n U^n - dt * R(U^n, step)`
- Stage 2: `V^{n+1} U^{n+1} = 0.5 * V^n U^n + 0.5 * V^{n+1} U^{(1)} - 0.5 * dt * R(U^{(1)}, step)`

Preserves exact 3D discrete GCL, strict global telescoping conservation, and
SSP positivity/TVD stability on moving Voronoi tessellations.
"""
function advance_explicit_fv_ssprk2!(
    state_next::EulerState,
    state::EulerState,
    step::MovingVoronoiStep,
    config::ExplicitFVConfig;
    workspace::Union{Nothing, ExplicitFVWorkspace} = nothing,
    t::Float64 = 0.0,
    wmles_filter::Union{Nothing, WMLESFilterState} = nothing,
)
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_faces = Int(graph.n_faces)
    backend = KernelAbstractions.get_backend(state.rho)
    ws = workspace === nothing ? ExplicitFVWorkspace(backend, n_cells, n_faces) : workspace
    ensure_explicit_workspace!(ws, n_cells, n_faces)
    n_cells == 0 && return ws

    advance_explicit_fv_step!(ws.stage_state, state, step, config; workspace = ws, t = t, wmles_filter = wmles_filter)
    compute_explicit_face_fluxes!(ws, ws.stage_state, step, config; t = t + step.dt, wmles_filter = wmles_filter)

    apply_ssprk2_stage2_kernel!(backend)(
        state_next.rho,
        state_next.rhou,
        state_next.rhov,
        state_next.rhow,
        state_next.rhoE,
        state.rho,
        state.rhou,
        state.rhov,
        state.rhow,
        state.rhoE,
        ws.stage_state.rho,
        ws.stage_state.rhou,
        ws.stage_state.rhov,
        ws.stage_state.rhow,
        ws.stage_state.rhoE,
        step.vol_start,
        step.vol_end,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.cell_face_sign,
        ws.flux_rho,
        ws.flux_rhou,
        ws.flux_rhov,
        ws.flux_rhow,
        ws.flux_rhoE,
        step.dt;
        ndrange = n_cells,
    )
    return ws
end

"""
    build_static_voronoi_step(gen_x, gen_y, gen_z, dt, domain; sdf=EmptySDF(), mirror_band=0.0, target_per_cell=4.0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> MovingVoronoiStep

Construct a zero-motion `MovingVoronoiStep` (static Voronoi tessellation with
`face_wn == 0` and `vol_start == vol_mid == vol_end`) for stationary-grid
explicit FV runs without solving PCG or building three separate tessellations.
"""
function build_static_voronoi_step(
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    dt::Float64,
    domain::AbstractDomain;
    sdf::AbstractFluidSDF = EmptySDF(),
    mirror_band::Float64 = 0.0,
    target_per_cell::Float64 = 4.0,
    ambient_x::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_y::Union{Nothing, AbstractVector{Float64}} = nothing,
    ambient_z::Union{Nothing, AbstractVector{Float64}} = nothing,
    init_radius::Float64 = 0.0,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
    chunk_size::Integer = DEFAULT_VORONOI_CHUNK_SIZE,
    spatial_index::Symbol = :auto,
    clipper_backend::Symbol = :auto,
)
    backend = KernelAbstractions.get_backend(gen_x)
    n_cells = length(gen_x)
    mesh = build_voronoi_compact(
        backend,
        gen_x,
        gen_y,
        gen_z,
        domain;
        sdf = sdf,
        mirror_band = mirror_band,
        target_per_cell = target_per_cell,
        ambient_x = ambient_x,
        ambient_y = ambient_y,
        ambient_z = ambient_z,
        init_radius = init_radius,
        max_planes = max_planes,
        max_vertices = max_vertices,
        chunk_size = chunk_size,
        extract_graph = true,
        spatial_index = spatial_index,
        clipper_backend = clipper_backend,
    )
    graph = mesh.graph
    n_faces = Int(graph.n_faces)

    face_dist = zeros_device(backend, Float64, n_faces)
    if n_faces > 0
        compute_static_face_dist_compact_kernel!(backend)(
            face_dist,
            graph.face_tag,
            mesh.face_plane_d;
            ndrange = n_faces,
        )
    end

    gx = copy(gen_x)
    gy = copy(gen_y)
    gz = copy(gen_z)
    vol = mesh.volume
    zero_c = zeros_device(backend, Float64, n_cells)
    zero_f = zeros_device(backend, Float64, n_faces)

    return MovingVoronoiStep{typeof(graph), typeof(vol)}(
        dt,
        gx, gy, gz,
        gx, gy, gz,
        gx, gy, gz,
        zero_c, zero_c, zero_c,
        vol, vol, vol,
        mesh.centroid_x,
        mesh.centroid_y,
        mesh.centroid_z,
        graph,
        zero_f,
        zero_f,
        face_dist,
        0.0,
        PCGResult(true, Int32(0), 0.0, 0.0, 0.0),
        FaceTopologyStats(
            graph.n_faces, graph.n_faces, graph.n_faces,
            graph.n_faces, Int32(0), Int32(0), Int32(0), Int32(0),
        ),
    )
end

@kernel function compute_static_face_dist_kernel!(
    face_dist,
    @Const(face_owner),
    @Const(face_owner_plane),
    @Const(face_tag),
    @Const(plane_d),
)
    f = Int32(@index(Global))
    @inbounds begin
        o = face_owner[f]
        p = face_owner_plane[f]
        tag = face_tag[f]
        d_loc = plane_d[o, p]
        if tag == FACE_INTERIOR || tag == FACE_PERIODIC
            face_dist[f] = max(-2.0 * d_loc, 1.0e-15)
        else
            face_dist[f] = max(-d_loc, 1.0e-15)
        end
    end
end

@kernel function compute_static_face_dist_compact_kernel!(
    face_dist,
    @Const(face_tag),
    @Const(face_plane_d),
)
    f = Int32(@index(Global))
    @inbounds begin
        tag = face_tag[f]
        d_loc = face_plane_d[f]
        if tag == FACE_INTERIOR || tag == FACE_PERIODIC
            face_dist[f] = max(-2.0 * d_loc, 1.0e-15)
        else
            face_dist[f] = max(-d_loc, 1.0e-15)
        end
    end
end

"""
    with_dt(step::MovingVoronoiStep, dt::Float64) -> MovingVoronoiStep

Return a shallow copy of a static `MovingVoronoiStep` updated with a new time
step `dt` (requiring zero Voronoi reconstruction between steps on a stationary
grid).
"""
function with_dt(step::MovingVoronoiStep, dt::Float64)
    return MovingVoronoiStep{typeof(step.graph_mid), typeof(step.vol_start)}(
        dt,
        step.gen_x_start, step.gen_y_start, step.gen_z_start,
        step.gen_x_mid, step.gen_y_mid, step.gen_z_mid,
        step.gen_x_end, step.gen_y_end, step.gen_z_end,
        step.disp_x, step.disp_y, step.disp_z,
        step.vol_start, step.vol_mid, step.vol_end,
        step.centroid_x_mid, step.centroid_y_mid, step.centroid_z_mid,
        step.graph_mid,
        step.face_swept_vol,
        step.face_wn,
        step.face_dist,
        step.boundary_vol_correction,
        step.pcg_result,
        step.topology_stats,
    )
end
