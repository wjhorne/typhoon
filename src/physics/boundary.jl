"""
    AbstractOpenBC

Abstract supertype for `isbits` GPU-callable open-boundary (`FACE_OPEN`)
reference state providers.
"""
abstract type AbstractOpenBC end

"""
    UniformOpenBC(rho, u, v, w, p)

Constant ambient / far-field reference state evaluated on every `FACE_OPEN`
face via the moving-frame all-speed Riemann solver.
"""
struct UniformOpenBC <: AbstractOpenBC
    rho::Float64
    u::Float64
    v::Float64
    w::Float64
    p::Float64
end

"""
    ZeroGradientOpenBC()

Zero-gradient (extrapolated interior state) open boundary condition.
"""
struct ZeroGradientOpenBC <: AbstractOpenBC end

@inline function eval_open_bc(
    bc::UniformOpenBC,
    cx::Float64,
    cy::Float64,
    cz::Float64,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    t::Float64,
    rhoL::Float64,
    uL::Float64,
    vL::Float64,
    wL::Float64,
    pL::Float64,
)
    return (bc.rho, bc.u, bc.v, bc.w, bc.p)
end

@inline function eval_open_bc(
    ::ZeroGradientOpenBC,
    cx::Float64,
    cy::Float64,
    cz::Float64,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    t::Float64,
    rhoL::Float64,
    uL::Float64,
    vL::Float64,
    wL::Float64,
    pL::Float64,
)
    return (rhoL, uL, vL, wL, pL)
end

"""
    AbstractWallBC

Abstract supertype for `isbits` GPU-callable solid-wall (`FACE_SOLID_WALL`)
boundary conditions.
"""
abstract type AbstractWallBC end

"""
    SlipAdiabaticWallBC()

Impermeable moving inviscid slip wall (`(u - w_f) . n_f = 0`) with zero
viscous shear stress and zero wall heat flux.
"""
struct SlipAdiabaticWallBC <: AbstractWallBC end

"""
    NoSlipAdiabaticWallBC(ux=0.0, uy=0.0, uz=0.0)

Impermeable moving no-slip adiabatic wall whose tangential velocity matches the
tangential projection of `(ux, uy, uz)` and whose normal velocity matches the
exact GCL face velocity `w_n`.
"""
struct NoSlipAdiabaticWallBC <: AbstractWallBC
    ux::Float64
    uy::Float64
    uz::Float64
end
NoSlipAdiabaticWallBC() = NoSlipAdiabaticWallBC(0.0, 0.0, 0.0)

"""
    NoSlipIsothermalWallBC(ux, uy, uz, T_wall)

Impermeable moving no-slip isothermal wall with specified tangential velocity
`(ux, uy, uz)` and fixed wall temperature `T_wall`.
"""
struct NoSlipIsothermalWallBC <: AbstractWallBC
    ux::Float64
    uy::Float64
    uz::Float64
    T_wall::Float64
end

"""
    CharacteristicWallBC(rho, u, v, w, p)

Transmissive characteristic boundary override on `FACE_SOLID_WALL` faces using
a prescribed reference state `(rho, u, v, w, p)`. Used to verify exact moving-
frame GCL free-stream preservation across arbitrarily deforming curved SDFs.
"""
struct CharacteristicWallBC <: AbstractWallBC
    rho::Float64
    u::Float64
    v::Float64
    w::Float64
    p::Float64
end

@inline is_characteristic_wall(::AbstractWallBC) = false
@inline is_characteristic_wall(::CharacteristicWallBC) = true

@inline is_noslip_wall(::AbstractWallBC) = false
@inline is_noslip_wall(::NoSlipAdiabaticWallBC) = true
@inline is_noslip_wall(::NoSlipIsothermalWallBC) = true

@inline is_isothermal_wall(::AbstractWallBC) = false
@inline is_isothermal_wall(::NoSlipIsothermalWallBC) = true

@inline function eval_wall_tangential_velocity(
    bc::NoSlipAdiabaticWallBC,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    wn::Float64,
)
    un_spec = bc.ux * nx + bc.uy * ny + bc.uz * nz
    return (
        bc.ux + (wn - un_spec) * nx,
        bc.uy + (wn - un_spec) * ny,
        bc.uz + (wn - un_spec) * nz,
    )
end

@inline function eval_wall_tangential_velocity(
    bc::NoSlipIsothermalWallBC,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    wn::Float64,
)
    un_spec = bc.ux * nx + bc.uy * ny + bc.uz * nz
    return (
        bc.ux + (wn - un_spec) * nx,
        bc.uy + (wn - un_spec) * ny,
        bc.uz + (wn - un_spec) * nz,
    )
end

@inline function eval_wall_tangential_velocity(
    ::AbstractWallBC,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    wn::Float64,
)
    return (wn * nx, wn * ny, wn * nz)
end

@inline function eval_wall_velocity(
    bc::AbstractWallBC,
    cx::Float64,
    cy::Float64,
    cz::Float64,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    wn::Float64,
)
    return eval_wall_tangential_velocity(bc, nx, ny, nz, wn)
end

@inline eval_wall_temperature(bc::NoSlipIsothermalWallBC) = bc.T_wall
@inline eval_wall_temperature(::AbstractWallBC) = 0.0

@inline function eval_characteristic_wall_state(bc::CharacteristicWallBC)
    return (bc.rho, bc.u, bc.v, bc.w, bc.p)
end

@inline function eval_characteristic_wall_state(::AbstractWallBC)
    return (1.0, 0.0, 0.0, 0.0, 1.0)
end
