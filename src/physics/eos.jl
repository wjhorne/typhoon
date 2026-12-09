"""
    smoothstep01(z::Float64) -> Float64

Evaluate the cubic Hermite smoothstep `3t^2 - 2t^3` with `t = clamp(z, 0, 1)`.
"""
@inline function smoothstep01(z::Float64)
    t = clamp(z, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
end

"""
    IdealGasEOS

Calorically perfect ideal gas thermodynamic and transport properties.

Fields:
- `gamma`: ratio of specific heats `cp / cv` (default `1.4`)
- `R_gas`: specific gas constant (default `287.058`)
- `mu`: dynamic viscosity (default `0.0`, inviscid)
- `Pr`: Prandtl number (default `0.72`)
"""
struct IdealGasEOS
    gamma::Float64
    R_gas::Float64
    mu::Float64
    Pr::Float64
end

function IdealGasEOS(;
    gamma::Float64 = 1.4,
    R_gas::Float64 = 287.058,
    mu::Float64 = 0.0,
    Pr::Float64 = 0.72,
)
    gamma > 1.0 || error("IdealGasEOS requires gamma > 1.0.")
    R_gas > 0.0 || error("IdealGasEOS requires R_gas > 0.0.")
    mu >= 0.0 || error("IdealGasEOS requires mu >= 0.0.")
    Pr > 0.0 || error("IdealGasEOS requires Pr > 0.0.")
    return IdealGasEOS(gamma, R_gas, mu, Pr)
end

@inline eos_cv(eos::IdealGasEOS) = eos.R_gas / (eos.gamma - 1.0)
@inline eos_cp(eos::IdealGasEOS) = eos.gamma * eos.R_gas / (eos.gamma - 1.0)
@inline eos_kappa(eos::IdealGasEOS) = eos.mu * eos_cp(eos) / eos.Pr

@inline function eos_pressure(
    eos::IdealGasEOS,
    rho::Float64,
    rhou::Float64,
    rhov::Float64,
    rhow::Float64,
    rhoE::Float64,
)
    inv_rho = 1.0 / rho
    ke = 0.5 * (rhou * rhou + rhov * rhov + rhow * rhow) * inv_rho
    return (eos.gamma - 1.0) * (rhoE - ke)
end

@inline function eos_total_energy(
    eos::IdealGasEOS,
    rho::Float64,
    u::Float64,
    v::Float64,
    w::Float64,
    p::Float64,
)
    return p / (eos.gamma - 1.0) + 0.5 * rho * (u * u + v * v + w * w)
end

@inline function eos_sound_speed(eos::IdealGasEOS, rho::Float64, p::Float64)
    return sqrt(max(eos.gamma * p / rho, 1.0e-30))
end

@inline function eos_temperature(eos::IdealGasEOS, rho::Float64, p::Float64)
    return p / (rho * eos.R_gas)
end

@inline function eos_specific_enthalpy(eos::IdealGasEOS, rho::Float64, p::Float64)
    return (eos.gamma / (eos.gamma - 1.0)) * (p / rho)
end

@inline function eos_total_enthalpy(
    eos::IdealGasEOS,
    rho::Float64,
    u::Float64,
    v::Float64,
    w::Float64,
    p::Float64,
)
    return eos_specific_enthalpy(eos, rho, p) + 0.5 * (u * u + v * v + w * w)
end

"""
    EulerState{VF}

Structure-of-Arrays device container storing 3D conserved Euler variables
`U = [rho, rhou, rhov, rhow, rhoE]` per Voronoi cell.
"""
struct EulerState{VF <: AbstractVector{Float64}}
    rho::VF
    rhou::VF
    rhov::VF
    rhow::VF
    rhoE::VF
end

"""
    EulerState(backend, n_cells)

Allocate a zero-initialized `EulerState` for `n_cells` cells on `backend`.
"""
function EulerState(backend, n_cells::Integer)
    nc = Int(n_cells)
    rho = zeros_device(backend, Float64, nc)
    return EulerState{typeof(rho)}(
        rho,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
    )
end

Base.length(state::EulerState) = length(state.rho)

"""
    PrimitiveState{VF}

Structure-of-Arrays device container storing decoded cell-centered primitive and
thermodynamic variables `(rho, u, v, w, p, T, c)`.
"""
struct PrimitiveState{VF <: AbstractVector{Float64}}
    rho::VF
    u::VF
    v::VF
    w::VF
    p::VF
    T::VF
    c::VF
end

"""
    PrimitiveState(backend, n_cells)

Allocate a zero-initialized `PrimitiveState` for `n_cells` cells on `backend`.
"""
function PrimitiveState(backend, n_cells::Integer)
    nc = Int(n_cells)
    rho = zeros_device(backend, Float64, nc)
    return PrimitiveState{typeof(rho)}(
        rho,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
    )
end

Base.length(prim::PrimitiveState) = length(prim.rho)

"""
    copy_state!(dst::EulerState, src::EulerState)

Copy all five conserved fields from `src` to `dst` on-device.
"""
function copy_state!(dst::EulerState, src::EulerState)
    copyto!(dst.rho, src.rho)
    copyto!(dst.rhou, src.rhou)
    copyto!(dst.rhov, src.rhov)
    copyto!(dst.rhow, src.rhow)
    copyto!(dst.rhoE, src.rhoE)
    return dst
end

"""
    initialize_uniform_state!(state::EulerState, eos::IdealGasEOS, rho0, u0, v0, w0, p0)

Fill every cell of `state` on-device with the uniform conserved state
corresponding to `(rho0, u0, v0, w0, p0)`.
"""
function initialize_uniform_state!(
    state::EulerState,
    eos::IdealGasEOS,
    rho0::Float64,
    u0::Float64,
    v0::Float64,
    w0::Float64,
    p0::Float64,
)
    rhoE0 = eos_total_energy(eos, rho0, u0, v0, w0, p0)
    fill!(state.rho, rho0)
    fill!(state.rhou, rho0 * u0)
    fill!(state.rhov, rho0 * v0)
    fill!(state.rhow, rho0 * w0)
    fill!(state.rhoE, rhoE0)
    return state
end

@kernel function primitive_to_conserved_kernel!(
    out_rho,
    out_rhou,
    out_rhov,
    out_rhow,
    out_rhoE,
    @Const(in_rho),
    @Const(in_u),
    @Const(in_v),
    @Const(in_w),
    @Const(in_p),
    eos::IdealGasEOS,
)
    c = Int32(@index(Global))
    @inbounds begin
        r = in_rho[c]
        u = in_u[c]
        v = in_v[c]
        w = in_w[c]
        p = in_p[c]
        out_rho[c] = r
        out_rhou[c] = r * u
        out_rhov[c] = r * v
        out_rhow[c] = r * w
        out_rhoE[c] = eos_total_energy(eos, r, u, v, w, p)
    end
end

"""
    set_primitive_state!(state::EulerState, eos::IdealGasEOS, rho, u, v, w, p)

Populate conserved variables in `state` on-device from primitive device arrays
`(rho, u, v, w, p)`.
"""
function set_primitive_state!(
    state::EulerState,
    eos::IdealGasEOS,
    rho::AbstractVector{Float64},
    u::AbstractVector{Float64},
    v::AbstractVector{Float64},
    w::AbstractVector{Float64},
    p::AbstractVector{Float64},
)
    n_cells = length(state)
    n_cells == 0 && return state
    backend = KernelAbstractions.get_backend(state.rho)
    primitive_to_conserved_kernel!(backend)(
        state.rho,
        state.rhou,
        state.rhov,
        state.rhow,
        state.rhoE,
        rho,
        u,
        v,
        w,
        p,
        eos;
        ndrange = n_cells,
    )
    return state
end

@kernel function conserved_to_primitive_kernel!(
    out_rho,
    out_u,
    out_v,
    out_w,
    out_p,
    out_T,
    out_c,
    @Const(in_rho),
    @Const(in_rhou),
    @Const(in_rhov),
    @Const(in_rhow),
    @Const(in_rhoE),
    eos::IdealGasEOS,
)
    c = Int32(@index(Global))
    @inbounds begin
        r = in_rho[c]
        inv_r = 1.0 / r
        u = in_rhou[c] * inv_r
        v = in_rhov[c] * inv_r
        w = in_rhow[c] * inv_r
        p = (eos.gamma - 1.0) * (in_rhoE[c] - 0.5 * r * (u * u + v * v + w * w))
        out_rho[c] = r
        out_u[c] = u
        out_v[c] = v
        out_w[c] = w
        out_p[c] = p
        out_T[c] = eos_temperature(eos, r, p)
        out_c[c] = eos_sound_speed(eos, r, p)
    end
end

"""
    conserved_to_primitive!(prim::PrimitiveState, state::EulerState, eos::IdealGasEOS)

Decode conserved `EulerState` into primitive variables `(rho, u, v, w, p, T, c)`
on-device.
"""
function conserved_to_primitive!(
    prim::PrimitiveState,
    state::EulerState,
    eos::IdealGasEOS,
)
    n_cells = length(state)
    n_cells == 0 && return prim
    backend = KernelAbstractions.get_backend(state.rho)
    conserved_to_primitive_kernel!(backend)(
        prim.rho,
        prim.u,
        prim.v,
        prim.w,
        prim.p,
        prim.T,
        prim.c,
        state.rho,
        state.rhou,
        state.rhov,
        state.rhow,
        state.rhoE,
        eos;
        ndrange = n_cells,
    )
    return prim
end

"""
    compute_conserved_totals(state::EulerState, volume::AbstractVector{Float64}) -> NamedTuple

Compute exact global integrated mass, linear momentum components, and total
energy `(mass, mom_x, mom_y, mom_z, energy)` on-device.
"""
function compute_conserved_totals(
    state::EulerState,
    volume::AbstractVector{Float64},
)
    return (
        mass = Float64(sum(volume .* state.rho)),
        mom_x = Float64(sum(volume .* state.rhou)),
        mom_y = Float64(sum(volume .* state.rhov)),
        mom_z = Float64(sum(volume .* state.rhow)),
        energy = Float64(sum(volume .* state.rhoE)),
    )
end

@kernel function compute_cell_inverse_dt_kernel!(
    inv_dt,
    @Const(rho),
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(c_sound),
    @Const(volume),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_wn),
    @Const(face_dist),
    @Const(mu_t),
    mu_eff_lam::Float64,
    turbulent_cfl_factor::Float64,
    has_face_wn::Bool,
    has_mu_t::Bool,
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        rc = rho[c]
        uc = u[c]
        vc = v[c]
        wc = w[c]
        cc = c_sound[c]
        vol = max(volume[c], 1.0e-30)
        mu_eff = mu_eff_lam + (has_mu_t ? (mu_t[c] * turbulent_cfl_factor) : 0.0)

        conv_sum = 0.0
        visc_sum = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_PERIODIC && face_owner[f] == face_neighbor[f]
                continue
            end
            sgn = Float64(cell_face_sign[idx])
            nx = sgn * face_nx[f]
            ny = sgn * face_ny[f]
            nz = sgn * face_nz[f]
            wn = has_face_wn ? (sgn * face_wn[f]) : 0.0
            area = face_area[f]
            un_rel = abs((uc * nx + vc * ny + wc * nz) - wn) + cc
            conv_sum += un_rel * area
            if mu_eff > 0.0
                df = max(face_dist[f], 1.0e-15)
                visc_sum += area / df
            end
        end

        rate = 0.5 * conv_sum / vol
        if mu_eff > 0.0
            rate += (2.0 * mu_eff / (rc * vol)) * visc_sum
        end
        inv_dt[c] = rate
    end
end

"""
    compute_explicit_dt(prim, eos, graph, volume, face_dist; face_wn=nothing, mu_t=nothing, Pr_t=0.85, cfl=0.4) -> Float64

Compute the global explicit acoustic-convective-viscous CFL time step from cell
primitives, optional subfilter eddy viscosity `mu_t`, and the 3D polyhedral
face graph on-device. Self-periodic 1-layer extrusion faces (`owner == neighbor`)
are skipped so thin extruded 3D slabs are not artificially throttled along the
invariant axis.
"""
function compute_explicit_dt(
    prim::PrimitiveState,
    eos::IdealGasEOS,
    graph::FaceGraph,
    volume::AbstractVector{Float64},
    face_dist::AbstractVector{Float64};
    face_wn::Union{Nothing, AbstractVector{Float64}} = nothing,
    mu_t::Union{Nothing, AbstractVector{Float64}} = nothing,
    Pr_t::Float64 = 0.85,
    cfl::Float64 = 0.4,
)
    n_cells = Int(graph.n_cells)
    n_cells == 0 && return Inf
    backend = KernelAbstractions.get_backend(prim.rho)
    inv_dt = zeros_device(backend, Float64, n_cells)
    mu_eff_lam = eos.mu > 0.0 ? eos.mu * max(4.0 / 3.0, eos.gamma / eos.Pr) : 0.0
    turb_factor = max(4.0 / 3.0, eos.gamma / Pr_t)
    wn_arr = face_wn === nothing ? face_dist : face_wn
    has_wn = face_wn !== nothing
    mut_arr = mu_t === nothing ? volume : mu_t
    has_mut = mu_t !== nothing

    compute_cell_inverse_dt_kernel!(backend)(
        inv_dt,
        prim.rho,
        prim.u,
        prim.v,
        prim.w,
        prim.c,
        volume,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.cell_face_sign,
        graph.face_owner,
        graph.face_neighbor,
        graph.face_tag,
        graph.face_area,
        graph.face_nx,
        graph.face_ny,
        graph.face_nz,
        wn_arr,
        face_dist,
        mut_arr,
        mu_eff_lam,
        turb_factor,
        has_wn,
        has_mut;
        ndrange = n_cells,
    )
    synchronize_backend(backend)
    max_rate = Float64(maximum(inv_dt))
    return max_rate > 0.0 ? (cfl / max_rate) : Inf
end

"""
    compute_explicit_dt(state, eos, step; cfl=0.4) -> Float64

Convenience overload evaluating the explicit CFL time step directly from an
`EulerState` and a `MovingVoronoiStep`.
"""
function compute_explicit_dt(
    state::EulerState,
    eos::IdealGasEOS,
    step::MovingVoronoiStep;
    cfl::Float64 = 0.4,
)
    backend = KernelAbstractions.get_backend(state.rho)
    prim = PrimitiveState(backend, length(state))
    conserved_to_primitive!(prim, state, eos)
    return compute_explicit_dt(
        prim,
        eos,
        step.graph_mid,
        step.vol_mid,
        step.face_dist;
        face_wn = step.face_wn,
        cfl = cfl,
    )
end
