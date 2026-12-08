"""
    AbstractFluidSDF

Abstract supertype for GPU-compatible (`isbits`) 3D signed distance fields
defining the fluid region `phi(x, y, z) > 0` and solid walls `phi(x, y, z) <= 0`.
"""
abstract type AbstractFluidSDF end

"""
    EmptySDF()

Trivial unbounded fluid SDF with `phi = +Inf` everywhere (no solid walls).
"""
struct EmptySDF <: AbstractFluidSDF end

"""
    PlaneSDF(nx, ny, nz, d)

Planar solid wall bounding the fluid half-space `nx*x + ny*y + nz*z + d <= 0`,
where `(nx, ny, nz)` is the outward unit normal pointing from fluid into solid.
Fluid signed distance is `phi(x) = -(nx*x + ny*y + nz*z + d) > 0`.
"""
struct PlaneSDF <: AbstractFluidSDF
    nx::Float64
    ny::Float64
    nz::Float64
    d::Float64
end

"""
    plane_sdf_from_point_normal(px, py, pz, nx, ny, nz)

Construct a normalized `PlaneSDF` passing through `(px, py, pz)` with outward
wall normal `(nx, ny, nz)` pointing from fluid into solid.
"""
function plane_sdf_from_point_normal(
    px::Real,
    py::Real,
    pz::Real,
    nx::Real,
    ny::Real,
    nz::Real,
)
    norm_n = sqrt(Float64(nx)^2 + Float64(ny)^2 + Float64(nz)^2)
    inv_n = 1.0 / norm_n
    unx = Float64(nx) * inv_n
    uny = Float64(ny) * inv_n
    unz = Float64(nz) * inv_n
    d = -(unx * Float64(px) + uny * Float64(py) + unz * Float64(pz))
    return PlaneSDF(unx, uny, unz, d)
end

"""
    SphereObstacleSDF(cx, cy, cz, radius)

Curved solid obstacle SDF with fluid strictly outside the sphere of center
`(cx, cy, cz)` and radius `radius`: `phi(x) = ||x - c|| - radius > 0`.
"""
struct SphereObstacleSDF <: AbstractFluidSDF
    cx::Float64
    cy::Float64
    cz::Float64
    radius::Float64
end

"""
    CylinderDuctSDF(cx, cy, cz, ax, ay, az, radius)

Curved interior duct wall SDF with fluid strictly inside the infinite circular
cylinder passing through `(cx, cy, cz)` along unit axis `(ax, ay, az)` with
radius `radius`: `phi(x) = radius - r_perp > 0`.
"""
struct CylinderDuctSDF <: AbstractFluidSDF
    cx::Float64
    cy::Float64
    cz::Float64
    ax::Float64
    ay::Float64
    az::Float64
    radius::Float64
    function CylinderDuctSDF(
        cx::Real,
        cy::Real,
        cz::Real,
        ax::Real,
        ay::Real,
        az::Real,
        radius::Real,
    )
        inv_a = 1.0 / sqrt(Float64(ax)^2 + Float64(ay)^2 + Float64(az)^2)
        return new(
            Float64(cx),
            Float64(cy),
            Float64(cz),
            Float64(ax) * inv_a,
            Float64(ay) * inv_a,
            Float64(az) * inv_a,
            Float64(radius),
        )
    end
end

"""
    CylinderObstacleSDF(cx, cy, cz, ax, ay, az, radius)

Curved solid cylinder obstacle SDF with fluid strictly outside the infinite
circular cylinder passing through `(cx, cy, cz)` along unit axis `(ax, ay, az)`
with radius `radius`: `phi(x) = r_perp - radius > 0`.
"""
struct CylinderObstacleSDF <: AbstractFluidSDF
    cx::Float64
    cy::Float64
    cz::Float64
    ax::Float64
    ay::Float64
    az::Float64
    radius::Float64
    function CylinderObstacleSDF(
        cx::Real,
        cy::Real,
        cz::Real,
        ax::Real,
        ay::Real,
        az::Real,
        radius::Real,
    )
        inv_a = 1.0 / sqrt(Float64(ax)^2 + Float64(ay)^2 + Float64(az)^2)
        return new(
            Float64(cx),
            Float64(cy),
            Float64(cz),
            Float64(ax) * inv_a,
            Float64(ay) * inv_a,
            Float64(az) * inv_a,
            Float64(radius),
        )
    end
end

"""
    CompositeSDF(components...)

Composite fluid SDF defined as the fluid intersection
`phi_fluid(x) = min_k phi_k(x) > 0` over an immutable tuple of `AbstractFluidSDF`
components. Fully `isbits` for zero-overhead on-device kernel evaluation.
"""
struct CompositeSDF{T <: Tuple} <: AbstractFluidSDF
    components::T
end

CompositeSDF(components::AbstractFluidSDF...) = CompositeSDF(components)

"""
    PortalPlane(nx, ny, nz, d, tag)

Analytical planar domain portal `nx*x + ny*y + nz*z + d <= 0` with outward unit
normal `(nx, ny, nz)` and boundary tag (`FACE_SOLID_WALL` or `FACE_OPEN`).
"""
struct PortalPlane
    nx::Float64
    ny::Float64
    nz::Float64
    d::Float64
    tag::UInt8
end

"""
    portal_plane_from_point_normal(px, py, pz, nx, ny, nz, tag)

Construct a normalized `PortalPlane` passing through `(px, py, pz)` with outward
normal `(nx, ny, nz)` and boundary tag `tag`.
"""
function portal_plane_from_point_normal(
    px::Real,
    py::Real,
    pz::Real,
    nx::Real,
    ny::Real,
    nz::Real,
    tag::UInt8,
)
    inv_n = 1.0 / sqrt(Float64(nx)^2 + Float64(ny)^2 + Float64(nz)^2)
    unx = Float64(nx) * inv_n
    uny = Float64(ny) * inv_n
    unz = Float64(nz) * inv_n
    d = -(unx * Float64(px) + uny * Float64(py) + unz * Float64(pz))
    return PortalPlane(unx, uny, unz, d, tag)
end

"""
    DomainBounds{P <: Tuple}

Axis-aligned 3D computational domain `[xmin, xmax] x [ymin, ymax] x [zmin, zmax]`
with per-face boundary tags (`FACE_SOLID_WALL`, `FACE_PERIODIC`, or `FACE_OPEN`)
and an optional tuple of additional planar `PortalPlane` boundaries.
"""
struct DomainBounds{P <: Tuple}
    xmin::Float64
    xmax::Float64
    ymin::Float64
    ymax::Float64
    zmin::Float64
    zmax::Float64
    tag_xmin::UInt8
    tag_xmax::UInt8
    tag_ymin::UInt8
    tag_ymax::UInt8
    tag_zmin::UInt8
    tag_zmax::UInt8
    periodic_x::Bool
    periodic_y::Bool
    periodic_z::Bool
    extra_portals::P
end

"""
    DomainBounds(xmin, xmax, ymin, ymax, zmin, zmax; tag_xmin, tag_xmax, tag_ymin, tag_ymax, tag_zmin, tag_zmax, extra_portals=())

Construct a validated 3D `DomainBounds`. Periodic tags must be paired on opposite
faces of the same axis.
"""
function DomainBounds(
    xmin::Real,
    xmax::Real,
    ymin::Real,
    ymax::Real,
    zmin::Real,
    zmax::Real;
    tag_xmin::UInt8 = FACE_SOLID_WALL,
    tag_xmax::UInt8 = FACE_SOLID_WALL,
    tag_ymin::UInt8 = FACE_SOLID_WALL,
    tag_ymax::UInt8 = FACE_SOLID_WALL,
    tag_zmin::UInt8 = FACE_SOLID_WALL,
    tag_zmax::UInt8 = FACE_SOLID_WALL,
    extra_portals::Tuple = (),
)
    Float64(xmax) > Float64(xmin) || error("DomainBounds requires xmax > xmin.")
    Float64(ymax) > Float64(ymin) || error("DomainBounds requires ymax > ymin.")
    Float64(zmax) > Float64(zmin) || error("DomainBounds requires zmax > zmin.")

    px = tag_xmin == FACE_PERIODIC
    py = tag_ymin == FACE_PERIODIC
    pz = tag_zmin == FACE_PERIODIC
    px == (tag_xmax == FACE_PERIODIC) || error("Periodic tag must match on xmin and xmax.")
    py == (tag_ymax == FACE_PERIODIC) || error("Periodic tag must match on ymin and ymax.")
    pz == (tag_zmax == FACE_PERIODIC) || error("Periodic tag must match on zmin and zmax.")

    return DomainBounds{typeof(extra_portals)}(
        Float64(xmin),
        Float64(xmax),
        Float64(ymin),
        Float64(ymax),
        Float64(zmin),
        Float64(zmax),
        tag_xmin,
        tag_xmax,
        tag_ymin,
        tag_ymax,
        tag_zmin,
        tag_zmax,
        px,
        py,
        pz,
        extra_portals,
    )
end

"""
    periodic_box_domain(xmin, xmax, ymin, ymax, zmin, zmax)

Create a fully tri-periodic 3D box `DomainBounds`.
"""
function periodic_box_domain(xmin::Real, xmax::Real, ymin::Real, ymax::Real, zmin::Real, zmax::Real)
    return DomainBounds(
        xmin,
        xmax,
        ymin,
        ymax,
        zmin,
        zmax;
        tag_xmin = FACE_PERIODIC,
        tag_xmax = FACE_PERIODIC,
        tag_ymin = FACE_PERIODIC,
        tag_ymax = FACE_PERIODIC,
        tag_zmin = FACE_PERIODIC,
        tag_zmax = FACE_PERIODIC,
    )
end

"""
    closed_box_domain(xmin, xmax, ymin, ymax, zmin, zmax)

Create a closed 3D solid-wall box `DomainBounds`.
"""
function closed_box_domain(xmin::Real, xmax::Real, ymin::Real, ymax::Real, zmin::Real, zmax::Real)
    return DomainBounds(
        xmin,
        xmax,
        ymin,
        ymax,
        zmin,
        zmax;
        tag_xmin = FACE_SOLID_WALL,
        tag_xmax = FACE_SOLID_WALL,
        tag_ymin = FACE_SOLID_WALL,
        tag_ymax = FACE_SOLID_WALL,
        tag_zmin = FACE_SOLID_WALL,
        tag_zmax = FACE_SOLID_WALL,
    )
end

"""
    extruded_slab_domain(xmin, xmax, ymin, ymax, zmin, zmax; x_tag=FACE_PERIODIC, y_tag=FACE_PERIODIC, z_tag=FACE_PERIODIC)

Create a thin extruded 3D slab `DomainBounds` for 1D/2D benchmark configurations
without introducing a separate 2D solver code path.
"""
function extruded_slab_domain(
    xmin::Real,
    xmax::Real,
    ymin::Real,
    ymax::Real,
    zmin::Real,
    zmax::Real;
    x_tag::UInt8 = FACE_PERIODIC,
    y_tag::UInt8 = FACE_PERIODIC,
    z_tag::UInt8 = FACE_PERIODIC,
)
    return DomainBounds(
        xmin,
        xmax,
        ymin,
        ymax,
        zmin,
        zmax;
        tag_xmin = x_tag,
        tag_xmax = x_tag,
        tag_ymin = y_tag,
        tag_ymax = y_tag,
        tag_zmin = z_tag,
        tag_zmax = z_tag,
    )
end

"""
    duct_domain(xmin, xmax, ymin, ymax, zmin, zmax; flow_axis=:x, inlet_tag=FACE_OPEN, outlet_tag=FACE_OPEN, wall_tag=FACE_SOLID_WALL)

Create a 3D duct `DomainBounds` with open/periodic flow portals along
`flow_axis` (`:x`, `:y`, or `:z`) and `wall_tag` on transverse faces.
"""
function duct_domain(
    xmin::Real,
    xmax::Real,
    ymin::Real,
    ymax::Real,
    zmin::Real,
    zmax::Real;
    flow_axis::Symbol = :x,
    inlet_tag::UInt8 = FACE_OPEN,
    outlet_tag::UInt8 = FACE_OPEN,
    wall_tag::UInt8 = FACE_SOLID_WALL,
)
    if flow_axis === :x
        return DomainBounds(
            xmin, xmax, ymin, ymax, zmin, zmax;
            tag_xmin = inlet_tag, tag_xmax = outlet_tag,
            tag_ymin = wall_tag, tag_ymax = wall_tag,
            tag_zmin = wall_tag, tag_zmax = wall_tag,
        )
    elseif flow_axis === :y
        return DomainBounds(
            xmin, xmax, ymin, ymax, zmin, zmax;
            tag_xmin = wall_tag, tag_xmax = wall_tag,
            tag_ymin = inlet_tag, tag_ymax = outlet_tag,
            tag_zmin = wall_tag, tag_zmax = wall_tag,
        )
    elseif flow_axis === :z
        return DomainBounds(
            xmin, xmax, ymin, ymax, zmin, zmax;
            tag_xmin = wall_tag, tag_xmax = wall_tag,
            tag_ymin = wall_tag, tag_ymax = wall_tag,
            tag_zmin = inlet_tag, tag_zmax = outlet_tag,
        )
    else
        error("Unsupported flow_axis=$(repr(flow_axis)). Expected :x, :y, or :z.")
    end
end

@inline domain_lengths(d::DomainBounds) = (d.xmax - d.xmin, d.ymax - d.ymin, d.zmax - d.zmin)
@inline domain_volume(d::DomainBounds) = (d.xmax - d.xmin) * (d.ymax - d.ymin) * (d.zmax - d.zmin)

@inline is_planar_sdf(::EmptySDF) = true
@inline is_planar_sdf(::PlaneSDF) = true
@inline is_planar_sdf(::SphereObstacleSDF) = false
@inline is_planar_sdf(::CylinderDuctSDF) = false
@inline is_planar_sdf(::CylinderObstacleSDF) = false

@inline count_curved_components(::EmptySDF) = Int32(0)
@inline count_curved_components(::PlaneSDF) = Int32(0)
@inline count_curved_components(::SphereObstacleSDF) = Int32(1)
@inline count_curved_components(::CylinderDuctSDF) = Int32(1)
@inline count_curved_components(::CylinderObstacleSDF) = Int32(1)
@inline count_curved_components(c::CompositeSDF) = _count_curved_tuple(c.components)

@inline _count_curved_tuple(::Tuple{}) = Int32(0)
@inline _count_curved_tuple(t::Tuple) = count_curved_components(first(t)) + _count_curved_tuple(Base.tail(t))

"""
    eval_sdf(sdf, x, y, z) -> (phi, gx, gy, gz)

Evaluate the fluid signed distance `phi` (`> 0` in fluid, `<= 0` in solid) and
its unit inward fluid gradient `(gx, gy, gz) = grad(phi)` at `(x, y, z)`.
"""
@inline eval_sdf(::EmptySDF, x::Float64, y::Float64, z::Float64) = (Inf, 0.0, 0.0, 0.0)

@inline function eval_sdf(s::PlaneSDF, x::Float64, y::Float64, z::Float64)
    phi = -(s.nx * x + s.ny * y + s.nz * z + s.d)
    return (phi, -s.nx, -s.ny, -s.nz)
end

@inline function eval_sdf(s::SphereObstacleSDF, x::Float64, y::Float64, z::Float64)
    dx = x - s.cx
    dy = y - s.cy
    dz = z - s.cz
    r = sqrt(dx * dx + dy * dy + dz * dz)
    if r > 1.0e-15
        inv_r = 1.0 / r
        return (r - s.radius, dx * inv_r, dy * inv_r, dz * inv_r)
    else
        return (-s.radius, 1.0, 0.0, 0.0)
    end
end

@inline function eval_sdf(s::CylinderDuctSDF, x::Float64, y::Float64, z::Float64)
    vx = x - s.cx
    vy = y - s.cy
    vz = z - s.cz
    proj = vx * s.ax + vy * s.ay + vz * s.az
    px = vx - proj * s.ax
    py = vy - proj * s.ay
    pz = vz - proj * s.az
    r = sqrt(px * px + py * py + pz * pz)
    if r > 1.0e-15
        inv_r = 1.0 / r
        return (s.radius - r, -px * inv_r, -py * inv_r, -pz * inv_r)
    else
        return (s.radius, 0.0, 0.0, 0.0)
    end
end

@inline function eval_sdf(s::CylinderObstacleSDF, x::Float64, y::Float64, z::Float64)
    vx = x - s.cx
    vy = y - s.cy
    vz = z - s.cz
    proj = vx * s.ax + vy * s.ay + vz * s.az
    px = vx - proj * s.ax
    py = vy - proj * s.ay
    pz = vz - proj * s.az
    r = sqrt(px * px + py * py + pz * pz)
    if r > 1.0e-15
        inv_r = 1.0 / r
        return (r - s.radius, px * inv_r, py * inv_r, pz * inv_r)
    else
        return (-s.radius, 1.0, 0.0, 0.0)
    end
end

@inline function _eval_composite_tuple(t::Tuple{}, x::Float64, y::Float64, z::Float64)
    return (Inf, 0.0, 0.0, 0.0)
end

@inline function _eval_composite_tuple(t::Tuple, x::Float64, y::Float64, z::Float64)
    phi1, gx1, gy1, gz1 = eval_sdf(first(t), x, y, z)
    phi2, gx2, gy2, gz2 = _eval_composite_tuple(Base.tail(t), x, y, z)
    if phi1 <= phi2
        return (phi1, gx1, gy1, gz1)
    else
        return (phi2, gx2, gy2, gz2)
    end
end

@inline eval_sdf(c::CompositeSDF, x::Float64, y::Float64, z::Float64) = _eval_composite_tuple(c.components, x, y, z)

@inline function mirror_cutoff(s::SphereObstacleSDF, band::Float64)
    return min(band, 0.75 * s.radius)
end
@inline function mirror_cutoff(s::CylinderObstacleSDF, band::Float64)
    return min(band, 0.75 * s.radius)
end
@inline function mirror_cutoff(s::CylinderDuctSDF, band::Float64)
    return min(band, 0.95 * s.radius)
end
@inline mirror_cutoff(::AbstractFluidSDF, band::Float64) = 0.0

@inline function try_mirror_ghost(
    comp::AbstractFluidSDF,
    full_sdf::AbstractFluidSDF,
    x::Float64,
    y::Float64,
    z::Float64,
    band::Float64,
)
    if is_planar_sdf(comp)
        return (false, 0.0, 0.0, 0.0)
    end
    phi, gx, gy, gz = eval_sdf(comp, x, y, z)
    cutoff = mirror_cutoff(comp, band)
    if phi > 0.0 && phi <= cutoff
        mx = x - 2.0 * phi * gx
        my = y - 2.0 * phi * gy
        mz = z - 2.0 * phi * gz
        phi_mirror, _, _, _ = eval_sdf(full_sdf, mx, my, mz)
        if phi_mirror < -1.0e-12 * max(band, 1.0)
            return (true, mx, my, mz)
        end
    end
    return (false, 0.0, 0.0, 0.0)
end

@inline function wrap_periodic_coord(val::Float64, lo::Float64, hi::Float64, is_periodic::Bool)
    if !is_periodic
        return val
    end
    len = hi - lo
    rel = val - lo
    wrapped = rel - floor(rel / len) * len
    if wrapped >= len
        wrapped -= len
    elseif wrapped < 0.0
        wrapped += len
    end
    return lo + wrapped
end

@inline function point_inside_domain_and_sdf(
    domain::DomainBounds,
    sdf::AbstractFluidSDF,
    x::Float64,
    y::Float64,
    z::Float64,
)
    if !domain.periodic_x && (x <= domain.xmin || x >= domain.xmax)
        return false
    end
    if !domain.periodic_y && (y <= domain.ymin || y >= domain.ymax)
        return false
    end
    if !domain.periodic_z && (z <= domain.zmin || z >= domain.zmax)
        return false
    end
    if !_point_inside_extra_portals(domain.extra_portals, x, y, z)
        return false
    end
    phi, _, _, _ = eval_sdf(sdf, x, y, z)
    return phi > 0.0
end

@inline _point_inside_extra_portals(::Tuple{}, x::Float64, y::Float64, z::Float64) = true
@inline function _point_inside_extra_portals(portals::Tuple, x::Float64, y::Float64, z::Float64)
    p = first(portals)
    if p.nx * x + p.ny * y + p.nz * z + p.d >= 0.0
        return false
    end
    return _point_inside_extra_portals(Base.tail(portals), x, y, z)
end
