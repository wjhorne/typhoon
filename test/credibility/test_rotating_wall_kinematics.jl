using CUDA
using KernelAbstractions
using LinearAlgebra
using Test
using Typhoon

function rotating_rotor_sdf(theta::Float64)
    hub = CylinderObstacleSDF(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.075)
    blade_radius = 0.35
    blade_half_length = 0.155
    blade_thickness_radius = 0.020
    pitch = 0.46
    blades = ntuple(3) do b
        a = theta + 2.0 * pi * (b - 1) / 3.0
        RigidBodySDF(
            StadiumObstacleSDF(blade_half_length, blade_thickness_radius),
            blade_radius * cos(a), blade_radius * sin(a), 0.0,
            quat_from_axis_angle(0.0, 0.0, 1.0, a + 0.5 * pi + pitch),
        )
    end
    return CompositeSDF(hub, blades...)
end

function polar_ring_generators(sdf, z_mid::Float64; r_start = 0.09, r_max = 0.9, h = 0.017, min_wall_clear = 0.5 * 0.017)
    gx = Float64[]
    gy = Float64[]
    gz = Float64[]
    r = r_start
    ring = 0
    while r <= r_max
        ring += 1
        n_ring = 3 * max(4, round(Int, 2.0 * pi * r / h / 3))
        dphi = 2.0 * pi / n_ring
        phi0 = isodd(ring) ? 0.0 : 0.5 * dphi
        for k in 0:(n_ring - 1)
            x = r * cos(phi0 + k * dphi)
            y = r * sin(phi0 + k * dphi)
            phi, _, _, _ = eval_sdf(sdf, x, y, z_mid)
            if phi >= min_wall_clear
                push!(gx, x)
                push!(gy, y)
                push!(gz, z_mid)
            end
        end
        r += h
    end
    return gx, gy, gz
end

"""
    rigid_rotor_wall_kinematics(backend; clipper_backend)

Rigidly rotate a thin-bladed three-blade rotor together with every Voronoi generator
for one moving step and compare the reconciled face normal velocities against the
exact rigid-body value `(omega x c_f) . n_f`. Thin blades (thickness ~2.4 cells) with
end caps of radius ~1 cell exercise mirror ghosts reflected across the far side of a
blade and wall faces strongly misaligned with the SDF tangent plane.

Interior faces are only probed inside `r < 0.7`: the generator cloud ends at `r = 0.9`
against the static initial box of the unbounded slab, whose open faces do not rotate,
so the GCL potential correction legitimately departs from rigid motion near that edge.
"""
function rigid_rotor_wall_kinematics(backend; clipper_backend::Symbol = :auto)
    lz = 0.04
    h = 0.017
    domain = unbounded_slab_domain(0.0, lz)
    omega = 1.45
    dt = 0.004
    dtheta = omega * dt
    sdf0 = rotating_rotor_sdf(0.0)
    gx, gy, gz = polar_ring_generators(sdf0, 0.5 * lz; h = h)
    n = length(gx)
    vx = zeros(n)
    vy = zeros(n)
    for i in 1:n
        vx[i] = (gx[i] * (cos(dtheta) - 1.0) - gy[i] * sin(dtheta)) / dt
        vy[i] = (gx[i] * sin(dtheta) + gy[i] * (cos(dtheta) - 1.0)) / dt
    end
    step = build_moving_voronoi_step(
        to_device(backend, gx), to_device(backend, gy), to_device(backend, gz),
        to_device(backend, vx), to_device(backend, vy), zeros_device(backend, Float64, n),
        dt, domain;
        sdf_start = rotating_rotor_sdf(0.0),
        sdf_mid = rotating_rotor_sdf(0.5 * dtheta),
        sdf_end = rotating_rotor_sdf(dtheta),
        mirror_band = 5.0 * h,
        init_radius = 1.0,
        compute_topology_stats = false,
        pcg_rtol = 1.0e-12,
        pcg_max_iters = 200,
        clipper_backend = clipper_backend,
    )
    g = step.graph_mid
    tag = to_host(g.face_tag)
    nx = to_host(g.face_nx)
    ny = to_host(g.face_ny)
    cx = to_host(g.face_cx)
    cy = to_host(g.face_cy)
    wn = to_host(step.face_wn)
    omega_chord = sin(dtheta) / dt
    interior_probe_radius = 0.7
    max_wall_err = 0.0
    max_interior_err = 0.0
    max_interior_err_r = 0.0
    n_wall = 0
    for f in eachindex(tag)
        exact_wn = omega_chord * (-cy[f] * nx[f] + cx[f] * ny[f])
        err = abs(wn[f] - exact_wn)
        if tag[f] == FACE_SOLID_WALL
            n_wall += 1
            max_wall_err = max(max_wall_err, err)
        elseif tag[f] == FACE_INTERIOR && hypot(cx[f], cy[f]) < interior_probe_radius && err > max_interior_err
            max_interior_err = err
            max_interior_err_r = hypot(cx[f], cy[f])
        end
    end
    u_ref = omega * 0.52
    return (
        n_wall = n_wall,
        max_wall_err_rel = max_wall_err / u_ref,
        max_interior_err_rel = max_interior_err / u_ref,
        max_interior_err_radius = max_interior_err_r,
        gcl = compute_gcl_residuals(step),
    )
end

@testset "Credibility: Rigidly Rotating Thin-Blade Rotor Wall Kinematics" begin
    targets = Any[(CPU(), :julia, "CPU julia clipper")]
    if CUDA.functional()
        push!(targets, (CUDABackend(), :auto, "CUDA auto clipper"))
    end
    for (backend, clipper, label) in targets
        @testset "$label" begin
            res = rigid_rotor_wall_kinematics(backend; clipper_backend = clipper)
            @test res.n_wall > 100
            @test res.max_wall_err_rel < 1.0e-2
            @test res.max_interior_err_rel < 1.0e-2
            @test res.gcl.max_abs < 1.0e-12
        end
    end
end
