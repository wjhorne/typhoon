"""
    RigidBody6DOF

6-DOF rigid-body mechanical state and inertial parameters using a unit
quaternion orientation (`body -> world`) and body-frame angular velocity.

Fields:
- `mass`: rigid-body mass `m > 0`
- `inertia_body`: principal moments of inertia `(Ix, Iy, Iz)` in body frame
- `pos`: world-frame center-of-mass position `(cx, cy, cz)`
- `vel`: world-frame center-of-mass linear velocity `(vx, vy, vz)`
- `quat`: unit orientation `Quaternion64` (`body -> world`)
- `omega_body`: body-frame angular velocity `(wx, wy, wz)`
- `gravity`: world-frame external acceleration `(gx, gy, gz)`
- `lock_translation`: per-axis `(lx, ly, lz)` translational DOF locks
- `lock_rotation`: per-axis `(rx, ry, rz)` body-frame rotational DOF locks
"""
struct RigidBody6DOF
    mass::Float64
    inertia_body::NTuple{3, Float64}
    pos::NTuple{3, Float64}
    vel::NTuple{3, Float64}
    quat::Quaternion64
    omega_body::NTuple{3, Float64}
    gravity::NTuple{3, Float64}
    lock_translation::NTuple{3, Bool}
    lock_rotation::NTuple{3, Bool}
end

function RigidBody6DOF(;
    mass::Real = 1.0,
    inertia_body::NTuple{3, Real} = (1.0, 1.0, 1.0),
    pos::NTuple{3, Real} = (0.0, 0.0, 0.0),
    vel::NTuple{3, Real} = (0.0, 0.0, 0.0),
    quat::Quaternion64 = Quaternion64(),
    omega_body::NTuple{3, Real} = (0.0, 0.0, 0.0),
    gravity::NTuple{3, Real} = (0.0, 0.0, 0.0),
    lock_translation::NTuple{3, Bool} = (false, false, false),
    lock_rotation::NTuple{3, Bool} = (false, false, false),
)
    m = Float64(mass)
    m > 0.0 || error("RigidBody6DOF requires mass > 0.")
    ib = (Float64(inertia_body[1]), Float64(inertia_body[2]), Float64(inertia_body[3]))
    (ib[1] > 0.0 && ib[2] > 0.0 && ib[3] > 0.0) || error("RigidBody6DOF requires positive principal moments of inertia.")
    return RigidBody6DOF(
        m,
        ib,
        (Float64(pos[1]), Float64(pos[2]), Float64(pos[3])),
        (Float64(vel[1]), Float64(vel[2]), Float64(vel[3])),
        quat_normalize(quat),
        (Float64(omega_body[1]), Float64(omega_body[2]), Float64(omega_body[3])),
        (Float64(gravity[1]), Float64(gravity[2]), Float64(gravity[3])),
        lock_translation,
        lock_rotation,
    )
end

"""
    rigid_body_omega_world(rb::RigidBody6DOF) -> NTuple{3, Float64}

Return the rigid body's instantaneous angular velocity in world coordinates.
"""
@inline function rigid_body_omega_world(rb::RigidBody6DOF)
    return quat_rotate_vec(rb.quat, rb.omega_body[1], rb.omega_body[2], rb.omega_body[3])
end

"""
    rigid_body_angular_momentum_world(rb::RigidBody6DOF) -> NTuple{3, Float64}

Return the rigid body's angular momentum vector `L_world = R (I_body * omega_body)`
about its center of mass in world coordinates.
"""
@inline function rigid_body_angular_momentum_world(rb::RigidBody6DOF)
    lx = rb.inertia_body[1] * rb.omega_body[1]
    ly = rb.inertia_body[2] * rb.omega_body[2]
    lz = rb.inertia_body[3] * rb.omega_body[3]
    return quat_rotate_vec(rb.quat, lx, ly, lz)
end

"""
    rigid_body_kinetic_energy(rb::RigidBody6DOF) -> Float64

Compute total translational plus rotational kinetic energy of `rb`.
"""
@inline function rigid_body_kinetic_energy(rb::RigidBody6DOF)
    ke_t = 0.5 * rb.mass * (rb.vel[1]^2 + rb.vel[2]^2 + rb.vel[3]^2)
    ke_r = 0.5 * (
        rb.inertia_body[1] * rb.omega_body[1]^2 +
        rb.inertia_body[2] * rb.omega_body[2]^2 +
        rb.inertia_body[3] * rb.omega_body[3]^2
    )
    return ke_t + ke_r
end

"""
    rigid_body_sdf(rb::RigidBody6DOF, inner::AbstractFluidSDF) -> RigidBodySDF

Construct the world-space `RigidBodySDF` corresponding to rigid-body pose `rb`
and local body-frame geometry `inner`.
"""
@inline function rigid_body_sdf(rb::RigidBody6DOF, inner::AbstractFluidSDF)
    return RigidBodySDF(inner, rb.pos[1], rb.pos[2], rb.pos[3], rb.quat)
end

"""
    RigidBodyWallBC{W <: AbstractWallBC}

Moving and rotating solid-wall boundary condition wrapping an inner wall model
(`SlipAdiabaticWallBC`, `NoSlipAdiabaticWallBC`, `NoSlipIsothermalWallBC`, or
`AlgebraicWMLESWallBC`) with spatially varying rigid-body surface velocity
`u_wall(x) = v_cg + omega_world x (x - x_cg)`.
"""
struct RigidBodyWallBC{W <: AbstractWallBC} <: AbstractWallBC
    inner::W
    cx::Float64
    cy::Float64
    cz::Float64
    vx::Float64
    vy::Float64
    vz::Float64
    wx::Float64
    wy::Float64
    wz::Float64
end

function RigidBodyWallBC(rb::RigidBody6DOF, inner::W = SlipAdiabaticWallBC()) where {W <: AbstractWallBC}
    wx, wy, wz = rigid_body_omega_world(rb)
    return RigidBodyWallBC{W}(
        inner,
        rb.pos[1], rb.pos[2], rb.pos[3],
        rb.vel[1], rb.vel[2], rb.vel[3],
        wx, wy, wz,
    )
end

@inline is_characteristic_wall(bc::RigidBodyWallBC) = is_characteristic_wall(bc.inner)
@inline is_noslip_wall(bc::RigidBodyWallBC) = is_noslip_wall(bc.inner)
@inline is_isothermal_wall(bc::RigidBodyWallBC) = is_isothermal_wall(bc.inner)
@inline is_wmles_wall(bc::RigidBodyWallBC) = is_wmles_wall(bc.inner)
@inline wmles_model_bc(bc::RigidBodyWallBC) = wmles_model_bc(bc.inner)
@inline eval_wall_temperature(bc::RigidBodyWallBC) = eval_wall_temperature(bc.inner)
@inline eval_characteristic_wall_state(bc::RigidBodyWallBC) = eval_characteristic_wall_state(bc.inner)

@inline function eval_wall_velocity(
    bc::RigidBodyWallBC,
    x::Float64,
    y::Float64,
    z::Float64,
    nx::Float64,
    ny::Float64,
    nz::Float64,
    wn::Float64,
)
    rx = x - bc.cx
    ry = y - bc.cy
    rz = z - bc.cz
    ux = bc.vx + (bc.wy * rz - bc.wz * ry)
    uy = bc.vy + (bc.wz * rx - bc.wx * rz)
    uz = bc.vz + (bc.wx * ry - bc.wy * rx)
    un_spec = ux * nx + uy * ny + uz * nz
    return (
        ux + (wn - un_spec) * nx,
        uy + (wn - un_spec) * ny,
        uz + (wn - un_spec) * nz,
    )
end

@inline function euler_omega_rhs(
    ib::NTuple{3, Float64},
    w::NTuple{3, Float64},
    tau_b::NTuple{3, Float64},
    lock_rot::NTuple{3, Bool},
)
    lx = ib[1] * w[1]
    ly = ib[2] * w[2]
    lz = ib[3] * w[3]
    cx = w[2] * lz - w[3] * ly
    cy = w[3] * lx - w[1] * lz
    cz = w[1] * ly - w[2] * lx
    dwx = lock_rot[1] ? 0.0 : (tau_b[1] - cx) / ib[1]
    dwy = lock_rot[2] ? 0.0 : (tau_b[2] - cy) / ib[2]
    dwz = lock_rot[3] ? 0.0 : (tau_b[3] - cz) / ib[3]
    return (dwx, dwy, dwz)
end

@inline function quat_derivative(q::Quaternion64, w::NTuple{3, Float64})
    dq = quat_mul(q, Quaternion64(0.0, w[1], w[2], w[3]))
    return Quaternion64(0.5 * dq.w, 0.5 * dq.x, 0.5 * dq.y, 0.5 * dq.z)
end

@inline function quat_add_scaled(q::Quaternion64, dq::Quaternion64, s::Float64)
    return Quaternion64(q.w + s * dq.w, q.x + s * dq.x, q.y + s * dq.y, q.z + s * dq.z)
end

"""
    advance_rigid_body_6dof(rb::RigidBody6DOF, force_world, torque_world, dt; substeps=4) -> RigidBody6DOF

Advance a 6-DOF rigid body over time step `dt` under world-frame aerodynamic
force `force_world` and world-frame aerodynamic torque `torque_world` about
`rb.pos`, plus external gravity `rb.gravity`.

Uses exact constant-acceleration kinematics for translation and RK4 on Euler's
rigid-body rotational equations paired with exact SO(3) quaternion exponential
maps (preserving `||q|| == 1` to `< 1e-15` and torque-free angular momentum to
high precision).
"""
function advance_rigid_body_6dof(
    rb::RigidBody6DOF,
    force_world::NTuple{3, Real},
    torque_world::NTuple{3, Real},
    dt::Float64;
    substeps::Integer = 4,
)
    dt == 0.0 && return rb
    n_sub = max(Int(substeps), 1)
    h = dt / Float64(n_sub)

    ax = rb.lock_translation[1] ? 0.0 : (Float64(force_world[1]) / rb.mass + rb.gravity[1])
    ay = rb.lock_translation[2] ? 0.0 : (Float64(force_world[2]) / rb.mass + rb.gravity[2])
    az = rb.lock_translation[3] ? 0.0 : (Float64(force_world[3]) / rb.mass + rb.gravity[3])

    vx0 = rb.lock_translation[1] ? 0.0 : rb.vel[1]
    vy0 = rb.lock_translation[2] ? 0.0 : rb.vel[2]
    vz0 = rb.lock_translation[3] ? 0.0 : rb.vel[3]

    pos_next = (
        rb.pos[1] + vx0 * dt + 0.5 * ax * dt * dt,
        rb.pos[2] + vy0 * dt + 0.5 * ay * dt * dt,
        rb.pos[3] + vz0 * dt + 0.5 * az * dt * dt,
    )
    vel_next = (
        vx0 + ax * dt,
        vy0 + ay * dt,
        vz0 + az * dt,
    )

    twx = Float64(torque_world[1])
    twy = Float64(torque_world[2])
    twz = Float64(torque_world[3])

    q = rb.quat
    w = (
        rb.lock_rotation[1] ? 0.0 : rb.omega_body[1],
        rb.lock_rotation[2] ? 0.0 : rb.omega_body[2],
        rb.lock_rotation[3] ? 0.0 : rb.omega_body[3],
    )

    for _ in 1:n_sub
        tau_1 = quat_inv_rotate_vec(q, twx, twy, twz)
        kw1 = euler_omega_rhs(rb.inertia_body, w, tau_1, rb.lock_rotation)
        kq1 = quat_derivative(q, w)

        q2 = quat_add_scaled(q, kq1, 0.5 * h)
        w2 = (w[1] + 0.5 * h * kw1[1], w[2] + 0.5 * h * kw1[2], w[3] + 0.5 * h * kw1[3])
        tau_2 = quat_inv_rotate_vec(quat_normalize(q2), twx, twy, twz)
        kw2 = euler_omega_rhs(rb.inertia_body, w2, tau_2, rb.lock_rotation)
        kq2 = quat_derivative(q2, w2)

        q3 = quat_add_scaled(q, kq2, 0.5 * h)
        w3 = (w[1] + 0.5 * h * kw2[1], w[2] + 0.5 * h * kw2[2], w[3] + 0.5 * h * kw2[3])
        tau_3 = quat_inv_rotate_vec(quat_normalize(q3), twx, twy, twz)
        kw3 = euler_omega_rhs(rb.inertia_body, w3, tau_3, rb.lock_rotation)
        kq3 = quat_derivative(q3, w3)

        q4 = quat_add_scaled(q, kq3, h)
        w4 = (w[1] + h * kw3[1], w[2] + h * kw3[2], w[3] + h * kw3[3])
        tau_4 = quat_inv_rotate_vec(quat_normalize(q4), twx, twy, twz)
        kw4 = euler_omega_rhs(rb.inertia_body, w4, tau_4, rb.lock_rotation)
        kq4 = quat_derivative(q4, w4)

        q = quat_normalize(Quaternion64(
            q.w + (h / 6.0) * (kq1.w + 2.0 * kq2.w + 2.0 * kq3.w + kq4.w),
            q.x + (h / 6.0) * (kq1.x + 2.0 * kq2.x + 2.0 * kq3.x + kq4.x),
            q.y + (h / 6.0) * (kq1.y + 2.0 * kq2.y + 2.0 * kq3.y + kq4.y),
            q.z + (h / 6.0) * (kq1.z + 2.0 * kq2.z + 2.0 * kq3.z + kq4.z),
        ))
        w = (
            rb.lock_rotation[1] ? 0.0 : (w[1] + (h / 6.0) * (kw1[1] + 2.0 * kw2[1] + 2.0 * kw3[1] + kw4[1])),
            rb.lock_rotation[2] ? 0.0 : (w[2] + (h / 6.0) * (kw1[2] + 2.0 * kw2[2] + 2.0 * kw3[2] + kw4[2])),
            rb.lock_rotation[3] ? 0.0 : (w[3] + (h / 6.0) * (kw1[3] + 2.0 * kw2[3] + 2.0 * kw3[3] + kw4[3])),
        )
    end

    return RigidBody6DOF(
        rb.mass,
        rb.inertia_body,
        pos_next,
        vel_next,
        quat_normalize(q),
        w,
        rb.gravity,
        rb.lock_translation,
        rb.lock_rotation,
    )
end

@kernel function wall_traction_face_kernel!(
    out_fx, out_fy, out_fz,
    out_tx, out_ty, out_tz,
    out_area,
    @Const(face_tag),
    @Const(face_area),
    @Const(face_cx),
    @Const(face_cy),
    @Const(face_cz),
    @Const(flux_rhou),
    @Const(flux_rhov),
    @Const(flux_rhow),
    @Const(corr_rhou),
    @Const(corr_rhov),
    @Const(corr_rhow),
    has_corr::Bool,
    cgx::Float64,
    cgy::Float64,
    cgz::Float64,
    body_sdf::AbstractFluidSDF,
    use_sdf_filter::Bool,
    sdf_tol::Float64,
)
    f = Int32(@index(Global))
    @inbounds begin
        if face_tag[f] != FACE_SOLID_WALL
            out_fx[f] = 0.0
            out_fy[f] = 0.0
            out_fz[f] = 0.0
            out_tx[f] = 0.0
            out_ty[f] = 0.0
            out_tz[f] = 0.0
            out_area[f] = 0.0
            return
        end

        cx = face_cx[f]
        cy = face_cy[f]
        cz = face_cz[f]
        if use_sdf_filter
            phi, _, _, _ = eval_sdf(body_sdf, cx, cy, cz)
            if abs(phi) > sdf_tol
                out_fx[f] = 0.0
                out_fy[f] = 0.0
                out_fz[f] = 0.0
                out_tx[f] = 0.0
                out_ty[f] = 0.0
                out_tz[f] = 0.0
                out_area[f] = 0.0
                return
            end
        end

        fx = flux_rhou[f] + (has_corr ? corr_rhou[f] : 0.0)
        fy = flux_rhov[f] + (has_corr ? corr_rhov[f] : 0.0)
        fz = flux_rhow[f] + (has_corr ? corr_rhow[f] : 0.0)
        rx = cx - cgx
        ry = cy - cgy
        rz = cz - cgz

        out_fx[f] = fx
        out_fy[f] = fy
        out_fz[f] = fz
        out_tx[f] = ry * fz - rz * fy
        out_ty[f] = rz * fx - rx * fz
        out_tz[f] = rx * fy - ry * fx
        out_area[f] = face_area[f]
    end
end

"""
    integrate_wall_forces_and_torques(graph, flux_rhou, flux_rhov, flux_rhow, cg; corr_rhou=nothing, corr_rhov=nothing, corr_rhow=nothing, body_sdf=EmptySDF(), sdf_tol=Inf, comm=nothing) -> NamedTuple

Integrate exact pressure and viscous/WMLES aerodynamic force `force`, moment
`torque` about `cg`, and wetted `wall_area` over `FACE_SOLID_WALL` faces
on-device.

Because wall momentum fluxes in `typhoon` equal `(p_f n_f + tau_w_f) A_f`
leaving the fluid across each solid face, integrating them directly satisfies
exact discrete fluid-body linear momentum conservation. When `isfinite(sdf_tol)`
and `body_sdf` is provided, only wall faces within `|phi(x_f)| <= sdf_tol` of
that body are included, enabling exact per-body force/torque attribution in
multi-body configurations. When `comm` is an `MPI.Comm`, results are summed
globally across all ranks via `MPI.Allreduce`.
"""
function integrate_wall_forces_and_torques(
    graph::FaceGraph,
    flux_rhou::AbstractVector{Float64},
    flux_rhov::AbstractVector{Float64},
    flux_rhow::AbstractVector{Float64},
    cg::NTuple{3, Real};
    corr_rhou::Union{Nothing, AbstractVector{Float64}} = nothing,
    corr_rhov::Union{Nothing, AbstractVector{Float64}} = nothing,
    corr_rhow::Union{Nothing, AbstractVector{Float64}} = nothing,
    body_sdf::AbstractFluidSDF = EmptySDF(),
    sdf_tol::Float64 = Inf,
    comm = nothing,
)
    n_faces = Int(graph.n_faces)
    fx_tot = 0.0
    fy_tot = 0.0
    fz_tot = 0.0
    tx_tot = 0.0
    ty_tot = 0.0
    tz_tot = 0.0
    area_tot = 0.0

    if n_faces > 0
        backend = KernelAbstractions.get_backend(flux_rhou)
        out_fx = zeros_device(backend, Float64, n_faces)
        out_fy = zeros_device(backend, Float64, n_faces)
        out_fz = zeros_device(backend, Float64, n_faces)
        out_tx = zeros_device(backend, Float64, n_faces)
        out_ty = zeros_device(backend, Float64, n_faces)
        out_tz = zeros_device(backend, Float64, n_faces)
        out_area = zeros_device(backend, Float64, n_faces)

        has_corr = (corr_rhou !== nothing) && (corr_rhov !== nothing) && (corr_rhow !== nothing)
        cu = has_corr ? corr_rhou : flux_rhou
        cv = has_corr ? corr_rhov : flux_rhov
        cw = has_corr ? corr_rhow : flux_rhow
        use_filter = isfinite(sdf_tol) && !(body_sdf isa EmptySDF)

        wall_traction_face_kernel!(backend)(
            out_fx, out_fy, out_fz,
            out_tx, out_ty, out_tz,
            out_area,
            graph.face_tag,
            graph.face_area,
            graph.face_cx,
            graph.face_cy,
            graph.face_cz,
            flux_rhou,
            flux_rhov,
            flux_rhow,
            cu, cv, cw,
            has_corr,
            Float64(cg[1]), Float64(cg[2]), Float64(cg[3]),
            body_sdf,
            use_filter,
            sdf_tol;
            ndrange = n_faces,
        )
        synchronize_backend(backend)
        fx_tot = Float64(sum(out_fx))
        fy_tot = Float64(sum(out_fy))
        fz_tot = Float64(sum(out_fz))
        tx_tot = Float64(sum(out_tx))
        ty_tot = Float64(sum(out_ty))
        tz_tot = Float64(sum(out_tz))
        area_tot = Float64(sum(out_area))
    end

    if comm !== nothing
        local_buf = Float64[fx_tot, fy_tot, fz_tot, tx_tot, ty_tot, tz_tot, area_tot]
        global_buf = MPI.Allreduce(local_buf, MPI.SUM, comm)
        fx_tot, fy_tot, fz_tot, tx_tot, ty_tot, tz_tot, area_tot =
            global_buf[1], global_buf[2], global_buf[3], global_buf[4], global_buf[5], global_buf[6], global_buf[7]
    end

    return (
        force = (fx_tot, fy_tot, fz_tot),
        torque = (tx_tot, ty_tot, tz_tot),
        wall_area = area_tot,
    )
end

"""
    integrate_wall_forces_and_torques(graph, ws::ExplicitFVWorkspace, cg; kwargs...) -> NamedTuple

Convenience overload integrating wall forces and torques from an `ExplicitFVWorkspace`.
"""
function integrate_wall_forces_and_torques(
    graph::FaceGraph,
    ws::ExplicitFVWorkspace,
    cg::NTuple{3, Real};
    body_sdf::AbstractFluidSDF = EmptySDF(),
    sdf_tol::Float64 = Inf,
    comm = nothing,
)
    return integrate_wall_forces_and_torques(
        graph,
        ws.flux_rhou,
        ws.flux_rhov,
        ws.flux_rhow,
        cg;
        body_sdf = body_sdf,
        sdf_tol = sdf_tol,
        comm = comm,
    )
end

"""
    integrate_wall_forces_and_torques(graph, ws::IMEXWorkspace, cg; kwargs...) -> NamedTuple

Convenience overload integrating total Stage A + Stage B wall forces and
torques from an `IMEXWorkspace`.
"""
function integrate_wall_forces_and_torques(
    graph::FaceGraph,
    ws::IMEXWorkspace,
    cg::NTuple{3, Real};
    body_sdf::AbstractFluidSDF = EmptySDF(),
    sdf_tol::Float64 = Inf,
    comm = nothing,
)
    return integrate_wall_forces_and_torques(
        graph,
        ws.fv_ws.flux_rhou,
        ws.fv_ws.flux_rhov,
        ws.fv_ws.flux_rhow,
        cg;
        corr_rhou = ws.corr_rhou,
        corr_rhov = ws.corr_rhov,
        corr_rhow = ws.corr_rhow,
        body_sdf = body_sdf,
        sdf_tol = sdf_tol,
        comm = comm,
    )
end
