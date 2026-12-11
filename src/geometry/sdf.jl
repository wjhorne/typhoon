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
    Quaternion64(w, x, y, z)

Unit quaternion representing a 3D rigid-body rotation from body-fixed
coordinates into world coordinates (`w` scalar part, `(x, y, z)` vector part).
"""
struct Quaternion64
    w::Float64
    x::Float64
    y::Float64
    z::Float64
end

Quaternion64() = Quaternion64(1.0, 0.0, 0.0, 0.0)

"""
    quat_normalize(q::Quaternion64) -> Quaternion64

Normalize quaternion `q` to unit length, returning identity if degenerate.
"""
@inline function quat_normalize(q::Quaternion64)
    n2 = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z
    if n2 <= 1.0e-30
        return Quaternion64(1.0, 0.0, 0.0, 0.0)
    end
    inv_n = 1.0 / sqrt(n2)
    return Quaternion64(q.w * inv_n, q.x * inv_n, q.y * inv_n, q.z * inv_n)
end

"""
    quat_from_axis_angle(ax, ay, az, angle) -> Quaternion64

Construct a unit `Quaternion64` representing rotation by `angle` radians about
the axis `(ax, ay, az)`.
"""
@inline function quat_from_axis_angle(ax::Real, ay::Real, az::Real, angle::Real)
    axf = Float64(ax)
    ayf = Float64(ay)
    azf = Float64(az)
    ang = Float64(angle)
    n = sqrt(axf * axf + ayf * ayf + azf * azf)
    if n <= 1.0e-15 || abs(ang) <= 1.0e-15
        return Quaternion64(1.0, 0.0, 0.0, 0.0)
    end
    half = 0.5 * ang
    s = sin(half) / n
    return quat_normalize(Quaternion64(cos(half), axf * s, ayf * s, azf * s))
end

@inline quat_conj(q::Quaternion64) = Quaternion64(q.w, -q.x, -q.y, -q.z)

@inline function quat_mul(a::Quaternion64, b::Quaternion64)
    return Quaternion64(
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    )
end

"""
    quat_rotate_vec(q::Quaternion64, vx, vy, vz) -> (rx, ry, rz)

Rotate 3D vector `(vx, vy, vz)` from body frame into world frame using unit
quaternion `q`.
"""
@inline function quat_rotate_vec(q::Quaternion64, vx::Float64, vy::Float64, vz::Float64)
    tx = 2.0 * (q.y * vz - q.z * vy)
    ty = 2.0 * (q.z * vx - q.x * vz)
    tz = 2.0 * (q.x * vy - q.y * vx)
    return (
        vx + q.w * tx + (q.y * tz - q.z * ty),
        vy + q.w * ty + (q.z * tx - q.x * tz),
        vz + q.w * tz + (q.x * ty - q.y * tx),
    )
end

"""
    quat_inv_rotate_vec(q::Quaternion64, vx, vy, vz) -> (rx, ry, rz)

Rotate 3D vector `(vx, vy, vz)` from world frame into body frame using `conj(q)`.
"""
@inline function quat_inv_rotate_vec(q::Quaternion64, vx::Float64, vy::Float64, vz::Float64)
    return quat_rotate_vec(quat_conj(q), vx, vy, vz)
end

"""
    quat_slerp(q0::Quaternion64, q1::Quaternion64, theta::Float64) -> Quaternion64

Shortest-arc spherical linear interpolation between unit quaternions `q0` and
`q1` at fraction `theta in [0, 1]`.
"""
@inline function quat_slerp(q0::Quaternion64, q1::Quaternion64, theta::Float64)
    dot_q = q0.w * q1.w + q0.x * q1.x + q0.y * q1.y + q0.z * q1.z
    q1w = q1.w
    q1x = q1.x
    q1y = q1.y
    q1z = q1.z
    if dot_q < 0.0
        dot_q = -dot_q
        q1w = -q1w
        q1x = -q1x
        q1y = -q1y
        q1z = -q1z
    end
    if dot_q > 0.99999995
        w0 = 1.0 - theta
        return quat_normalize(Quaternion64(
            w0 * q0.w + theta * q1w,
            w0 * q0.x + theta * q1x,
            w0 * q0.y + theta * q1y,
            w0 * q0.z + theta * q1z,
        ))
    end
    ang = acos(clamp(dot_q, -1.0, 1.0))
    inv_sin = 1.0 / sin(ang)
    w0 = sin((1.0 - theta) * ang) * inv_sin
    w1 = sin(theta * ang) * inv_sin
    return quat_normalize(Quaternion64(
        w0 * q0.w + w1 * q1w,
        w0 * q0.x + w1 * q1x,
        w0 * q0.y + w1 * q1y,
        w0 * q0.z + w1 * q1z,
    ))
end

"""
    quat_exp_step(q::Quaternion64, wx, wy, wz, dt) -> Quaternion64

Advance unit quaternion `q` by body-frame angular velocity `(wx, wy, wz)` over
time interval `dt` via the exact SO(3) exponential map.
"""
@inline function quat_exp_step(
    q::Quaternion64,
    wx::Float64,
    wy::Float64,
    wz::Float64,
    dt::Float64,
)
    ox = wx * dt
    oy = wy * dt
    oz = wz * dt
    theta = sqrt(ox * ox + oy * oy + oz * oz)
    half = 0.5 * theta
    if half < 1.0e-6
        c = 1.0 - 0.5 * half * half
        sinc_half = 0.5 * (1.0 - (half * half) / 6.0)
        dq = Quaternion64(c, ox * sinc_half, oy * sinc_half, oz * sinc_half)
    else
        s = sin(half) / theta
        dq = Quaternion64(cos(half), ox * s, oy * s, oz * s)
    end
    return quat_normalize(quat_mul(q, dq))
end

"""
    CapsuleObstacleSDF(half_length, radius)

Smooth curved 3D capsule obstacle centered at the origin along the local `x`
axis (`x in [-half_length, +half_length]`) with spherical endcaps of `radius`:
`phi(x) = dist_to_segment(x) - radius > 0` in fluid.
"""
struct CapsuleObstacleSDF <: AbstractFluidSDF
    half_length::Float64
    radius::Float64
    function CapsuleObstacleSDF(half_length::Real, radius::Real)
        hl = Float64(half_length)
        r = Float64(radius)
        hl >= 0.0 || error("CapsuleObstacleSDF requires half_length >= 0.0.")
        r > 0.0 || error("CapsuleObstacleSDF requires radius > 0.0.")
        return new(hl, r)
    end
end

"""
    StadiumObstacleSDF(half_length, radius)

Smooth `z`-invariant 2D extruded capsule (stadium) obstacle centered at the
origin along the local `x` axis (`x in [-half_length, +half_length]`) with
cylindrical endcaps of `radius` for thin extruded 3D slab simulations:
`phi(x, y, z) = dist_to_segment_xy(x, y) - radius > 0` in fluid.
"""
struct StadiumObstacleSDF <: AbstractFluidSDF
    half_length::Float64
    radius::Float64
    function StadiumObstacleSDF(half_length::Real, radius::Real)
        hl = Float64(half_length)
        r = Float64(radius)
        hl >= 0.0 || error("StadiumObstacleSDF requires half_length >= 0.0.")
        r > 0.0 || error("StadiumObstacleSDF requires radius > 0.0.")
        return new(hl, r)
    end
end

"""
    RoundedPlateObstacleSDF(half_length, half_width, radius)

Smooth 3D flat-plate obstacle centered at the origin: the zero-thickness
rectangle `|x| <= half_length`, `|y| <= half_width` in the local `z = 0` plane,
inflated by `radius` (thickness `2 * radius`, fully rounded edges and corners):
`phi(x) = dist_to_rectangle(x) - radius > 0` in fluid. Used for thin lifting
surfaces such as rotor blades (local `x` = span, `y` = chord, `z` = thickness).
"""
struct RoundedPlateObstacleSDF <: AbstractFluidSDF
    half_length::Float64
    half_width::Float64
    radius::Float64
    function RoundedPlateObstacleSDF(half_length::Real, half_width::Real, radius::Real)
        hl = Float64(half_length)
        hw = Float64(half_width)
        r = Float64(radius)
        hl >= 0.0 || error("RoundedPlateObstacleSDF requires half_length >= 0.0.")
        hw >= 0.0 || error("RoundedPlateObstacleSDF requires half_width >= 0.0.")
        r > 0.0 || error("RoundedPlateObstacleSDF requires radius > 0.0.")
        return new(hl, hw, r)
    end
end

"""
    RigidBodySDF(inner, cx, cy, cz, quat)

Rigid-body transformed `AbstractFluidSDF` placing local obstacle `inner` at
world center `(cx, cy, cz)` with unit orientation quaternion `quat`.
Fully `isbits` for on-device Voronoi mirror-ghost clipping and SDF queries.
"""
struct RigidBodySDF{S <: AbstractFluidSDF} <: AbstractFluidSDF
    inner::S
    cx::Float64
    cy::Float64
    cz::Float64
    quat::Quaternion64
end

function RigidBodySDF(
    inner::S,
    cx::Real,
    cy::Real,
    cz::Real,
    quat::Quaternion64 = Quaternion64(),
) where {S <: AbstractFluidSDF}
    return RigidBodySDF{S}(inner, Float64(cx), Float64(cy), Float64(cz), quat_normalize(quat))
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
    AbstractDomain

Abstract supertype for GPU-compatible (`isbits`) 3D computational domain
descriptors, supporting bounded (`DomainBounds`) and zero-outer-box unbounded
(`UnboundedDomain`) geometries.
"""
abstract type AbstractDomain end

"""
    DomainBounds{P <: Tuple} <: AbstractDomain

Axis-aligned 3D computational domain `[xmin, xmax] x [ymin, ymax] x [zmin, zmax]`
with per-face boundary tags (`FACE_SOLID_WALL`, `FACE_PERIODIC`, or `FACE_OPEN`)
and an optional tuple of additional planar `PortalPlane` boundaries.
"""
struct DomainBounds{P <: Tuple} <: AbstractDomain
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

"""
    UnboundedDomain{P <: Tuple} <: AbstractDomain

Zero-outer-box 3D domain descriptor where one or more coordinate axes are
strictly unbounded (`unbounded_x`, `unbounded_y`, `unbounded_z`). Non-unbounded
axes may be periodic (e.g., thin extruded 3D slabs) or bounded by planar
portals/walls, and optional `extra_portals` may clip additional global
half-spaces.
"""
struct UnboundedDomain{P <: Tuple} <: AbstractDomain
    unbounded_x::Bool
    unbounded_y::Bool
    unbounded_z::Bool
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
    unbounded_domain(; extra_portals=())

Create a fully unbounded 3D domain with zero outer bounding box.
"""
function unbounded_domain(; extra_portals::Tuple = ())
    return UnboundedDomain{typeof(extra_portals)}(
        true, true, true,
        -Inf, Inf, -Inf, Inf, -Inf, Inf,
        FACE_OPEN, FACE_OPEN, FACE_OPEN, FACE_OPEN, FACE_OPEN, FACE_OPEN,
        false, false, false,
        extra_portals,
    )
end

"""
    unbounded_slab_domain(zmin, zmax; z_tag=FACE_PERIODIC, extra_portals=())

Create an extruded 3D slab domain that is strictly unbounded in `x` and `y` and
bounded (typically `FACE_PERIODIC` or `FACE_SOLID_WALL`) on `z in [zmin, zmax]`.
"""
function unbounded_slab_domain(
    zmin::Real,
    zmax::Real;
    z_tag::UInt8 = FACE_PERIODIC,
    extra_portals::Tuple = (),
)
    Float64(zmax) > Float64(zmin) || error("unbounded_slab_domain requires zmax > zmin.")
    pz = z_tag == FACE_PERIODIC
    return UnboundedDomain{typeof(extra_portals)}(
        true, true, false,
        -Inf, Inf, -Inf, Inf, Float64(zmin), Float64(zmax),
        FACE_OPEN, FACE_OPEN, FACE_OPEN, FACE_OPEN, z_tag, z_tag,
        false, false, pz,
        extra_portals,
    )
end

"""
    unbounded_channel_domain(ymin, ymax, zmin, zmax; y_tag=FACE_SOLID_WALL, z_tag=FACE_PERIODIC, extra_portals=())

Create a 3D channel domain that is strictly unbounded along `x` and bounded
along `y in [ymin, ymax]` and `z in [zmin, zmax]`.
"""
function unbounded_channel_domain(
    ymin::Real,
    ymax::Real,
    zmin::Real,
    zmax::Real;
    y_tag::UInt8 = FACE_SOLID_WALL,
    z_tag::UInt8 = FACE_PERIODIC,
    extra_portals::Tuple = (),
)
    Float64(ymax) > Float64(ymin) || error("unbounded_channel_domain requires ymax > ymin.")
    Float64(zmax) > Float64(zmin) || error("unbounded_channel_domain requires zmax > zmin.")
    py = y_tag == FACE_PERIODIC
    pz = z_tag == FACE_PERIODIC
    return UnboundedDomain{typeof(extra_portals)}(
        true, false, false,
        -Inf, Inf, Float64(ymin), Float64(ymax), Float64(zmin), Float64(zmax),
        FACE_OPEN, FACE_OPEN, y_tag, y_tag, z_tag, z_tag,
        false, py, pz,
        extra_portals,
    )
end

@inline is_unbounded_x(::DomainBounds) = false
@inline is_unbounded_y(::DomainBounds) = false
@inline is_unbounded_z(::DomainBounds) = false
@inline is_unbounded_x(d::UnboundedDomain) = d.unbounded_x
@inline is_unbounded_y(d::UnboundedDomain) = d.unbounded_y
@inline is_unbounded_z(d::UnboundedDomain) = d.unbounded_z
@inline has_unbounded_axis(d::AbstractDomain) = is_unbounded_x(d) || is_unbounded_y(d) || is_unbounded_z(d)

@inline domain_lengths(d::AbstractDomain) = (d.xmax - d.xmin, d.ymax - d.ymin, d.zmax - d.zmin)
@inline domain_volume(d::AbstractDomain) = (d.xmax - d.xmin) * (d.ymax - d.ymin) * (d.zmax - d.zmin)

"""
    estimate_cloud_spacing(gen_x, gen_y, gen_z, domain) -> Float64

Estimate a finite characteristic generator spacing `h_est` from `domain` when
bounded, or from the active point cloud bounding box when `domain` has any
unbounded axes.
"""
function estimate_cloud_spacing(
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    domain::AbstractDomain,
)
    n = max(1, length(gen_x))
    if !has_unbounded_axis(domain)
        return cbrt(domain_volume(domain) / Float64(n))
    end
    lx = is_unbounded_x(domain) ? max(Float64(maximum(gen_x)) - Float64(minimum(gen_x)), 1.0e-3) : (domain.xmax - domain.xmin)
    ly = is_unbounded_y(domain) ? max(Float64(maximum(gen_y)) - Float64(minimum(gen_y)), 1.0e-3) : (domain.ymax - domain.ymin)
    lz = is_unbounded_z(domain) ? max(Float64(maximum(gen_z)) - Float64(minimum(gen_z)), 1.0e-3) : (domain.zmax - domain.zmin)
    return cbrt((lx * ly * lz) / Float64(n))
end

@inline is_planar_sdf(::EmptySDF) = true
@inline is_planar_sdf(::PlaneSDF) = true
@inline is_planar_sdf(::SphereObstacleSDF) = false
@inline is_planar_sdf(::CylinderDuctSDF) = false
@inline is_planar_sdf(::CylinderObstacleSDF) = false
@inline is_planar_sdf(::CapsuleObstacleSDF) = false
@inline is_planar_sdf(::StadiumObstacleSDF) = false
@inline is_planar_sdf(::RoundedPlateObstacleSDF) = false
@inline is_planar_sdf(rb::RigidBodySDF) = is_planar_sdf(rb.inner)

@inline count_curved_components(::EmptySDF) = Int32(0)
@inline count_curved_components(::PlaneSDF) = Int32(0)
@inline count_curved_components(::SphereObstacleSDF) = Int32(1)
@inline count_curved_components(::CylinderDuctSDF) = Int32(1)
@inline count_curved_components(::CylinderObstacleSDF) = Int32(1)
@inline count_curved_components(::CapsuleObstacleSDF) = Int32(1)
@inline count_curved_components(::StadiumObstacleSDF) = Int32(1)
@inline count_curved_components(::RoundedPlateObstacleSDF) = Int32(1)
@inline count_curved_components(rb::RigidBodySDF) = count_curved_components(rb.inner)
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

@inline function eval_sdf(s::CapsuleObstacleSDF, x::Float64, y::Float64, z::Float64)
    px = clamp(x, -s.half_length, s.half_length)
    dx = x - px
    r = sqrt(dx * dx + y * y + z * z)
    if r > 1.0e-15
        inv_r = 1.0 / r
        return (r - s.radius, dx * inv_r, y * inv_r, z * inv_r)
    else
        return (-s.radius, 0.0, 1.0, 0.0)
    end
end

@inline function eval_sdf(s::StadiumObstacleSDF, x::Float64, y::Float64, z::Float64)
    px = clamp(x, -s.half_length, s.half_length)
    dx = x - px
    r = sqrt(dx * dx + y * y)
    if r > 1.0e-15
        inv_r = 1.0 / r
        return (r - s.radius, dx * inv_r, y * inv_r, 0.0)
    else
        return (-s.radius, 0.0, 1.0, 0.0)
    end
end

@inline function eval_sdf(s::RoundedPlateObstacleSDF, x::Float64, y::Float64, z::Float64)
    dx = x - clamp(x, -s.half_length, s.half_length)
    dy = y - clamp(y, -s.half_width, s.half_width)
    r = sqrt(dx * dx + dy * dy + z * z)
    if r > 1.0e-15
        inv_r = 1.0 / r
        return (r - s.radius, dx * inv_r, dy * inv_r, z * inv_r)
    else
        return (-s.radius, 0.0, 0.0, 1.0)
    end
end

@inline function eval_sdf(rb::RigidBodySDF, x::Float64, y::Float64, z::Float64)
    lx, ly, lz = quat_inv_rotate_vec(rb.quat, x - rb.cx, y - rb.cy, z - rb.cz)
    phi, lgx, lgy, lgz = eval_sdf(rb.inner, lx, ly, lz)
    gx, gy, gz = quat_rotate_vec(rb.quat, lgx, lgy, lgz)
    return (phi, gx, gy, gz)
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
@inline function mirror_cutoff(s::CapsuleObstacleSDF, band::Float64)
    return min(band, 0.75 * s.radius)
end
@inline function mirror_cutoff(s::StadiumObstacleSDF, band::Float64)
    return min(band, 0.75 * s.radius)
end
@inline function mirror_cutoff(s::RoundedPlateObstacleSDF, band::Float64)
    return min(band, 0.75 * s.radius)
end
@inline function mirror_cutoff(rb::RigidBodySDF, band::Float64)
    return mirror_cutoff(rb.inner, band)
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
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    x::Float64,
    y::Float64,
    z::Float64,
)
    if !is_unbounded_x(domain) && !domain.periodic_x && (x <= domain.xmin || x >= domain.xmax)
        return false
    end
    if !is_unbounded_y(domain) && !domain.periodic_y && (y <= domain.ymin || y >= domain.ymax)
        return false
    end
    if !is_unbounded_z(domain) && !domain.periodic_z && (z <= domain.zmin || z >= domain.zmax)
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
