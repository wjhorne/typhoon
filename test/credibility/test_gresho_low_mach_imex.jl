using Test
using Random
using Printf
using CUDA
using KernelAbstractions
using Typhoon

function gresho_cred_backend()
    if CUDA.functional()
        CUDA.allowscalar(false)
        return CUDABackend()
    end
    return CPU()
end

function gresho_cred_exact(x::Float64, y::Float64, p0::Float64)
    dx, dy = x - 0.5, y - 0.5
    r = hypot(dx, dy)
    if r < 0.2
        u_phi = 5.0 * r
        p = p0 + 12.5 * r^2
    elseif r < 0.4
        u_phi = 2.0 - 5.0 * r
        p = p0 + 12.5 * r^2 + 4.0 - 20.0 * r + 4.0 * log(5.0 * r)
    else
        u_phi = 0.0
        p = p0 - 2.0 + 4.0 * log(2.0)
    end
    r_safe = max(r, 1.0e-14)
    return -u_phi * dy / r_safe, u_phi * dx / r_safe, p
end

function gresho_cred_jittered_slab(nxy::Int, nz::Int, lz::Float64; jitter::Float64 = 0.3, seed::Int = 11)
    rng = MersenneTwister(seed)
    h = 1.0 / nxy
    hz = lz / nz
    gx, gy, gz = Float64[], Float64[], Float64[]
    for k in 1:nz, j in 1:nxy, i in 1:nxy
        push!(gx, mod((i - 0.5 + jitter * (2rand(rng) - 1)) * h, 1.0))
        push!(gy, mod((j - 0.5 + jitter * (2rand(rng) - 1)) * h, 1.0))
        push!(gz, mod((k - 0.5 + jitter * (2rand(rng) - 1)) * hz, lz))
    end
    return gx, gy, gz
end

function gresho_cred_pressure_noise(own, nbr, tag, area, vol, p)
    n = length(p)
    acc = zeros(n)
    wsum = zeros(n)
    for f in eachindex(area)
        ((tag[f] == FACE_INTERIOR || tag[f] == FACE_PERIODIC) && nbr[f] > 0 && own[f] != nbr[f]) || continue
        o, b = own[f], nbr[f]
        acc[o] += area[f] * p[b]; wsum[o] += area[f]
        acc[b] += area[f] * p[o]; wsum[b] += area[f]
    end
    return sqrt(sum(wsum[i] > 0 ? (p[i] - acc[i] / wsum[i])^2 * vol[i] : 0.0 for i in 1:n) / sum(vol))
end

"""
    run_gresho_cred_case(backend; ma, cfl_a, rhie_chow, ma_limit_implicit, t_end, max_steps, max_face_cfl_a)

Inviscid Gresho vortex (U_max = 1) on a 48x48x6 jittered periodic Voronoi slab
advanced with `advance_imex_rk2!` at a fixed acoustic CFL `cfl_a` based on the
mean spacing `h`. On the jittered mesh some generator pairs are much closer than
`h`, so the per-face acoustic CFL `c dt / d_face` that drives the IMEX blend is
larger; `max_face_cfl_a` additionally caps `dt` so that its initial maximum over
all faces stays below the given value. Returns velocity error, kinetic-energy
ratio, grid-scale pressure noise, the initial maximum face CFL and the final state.
"""
function run_gresho_cred_case(
    backend;
    ma::Float64,
    cfl_a::Float64,
    rhie_chow::Bool = true,
    ma_limit_implicit::Float64 = 1.0,
    t_end::Float64 = 1.0,
    max_steps::Int = typemax(Int),
    max_face_cfl_a::Float64 = Inf,
)
    nxy, nz = 48, 6
    h = 1.0 / nxy
    lz = nz * h
    domain = periodic_box_domain(0.0, 1.0, 0.0, 1.0, 0.0, lz)
    gx, gy, gz = gresho_cred_jittered_slab(nxy, nz, lz)
    n = length(gx)
    step0 = build_static_voronoi_step(to_device(backend, gx), to_device(backend, gy), to_device(backend, gz), 1.0e-3, domain)
    graph = step0.graph_mid
    vol = to_host(step0.vol_mid)
    cx, cy = to_host(step0.centroid_x_mid), to_host(step0.centroid_y_mid)
    gamma = 1.4
    rho0 = 1.0
    p0 = rho0 / (gamma * ma^2)
    c0 = sqrt(gamma * p0 / rho0)
    exact = [gresho_cred_exact(cx[i], cy[i], p0) for i in 1:n]
    u0 = [e[1] for e in exact]
    v0 = [e[2] for e in exact]
    p_exact = [e[3] for e in exact]

    eos = IdealGasEOS(gamma = gamma, mu = 0.0)
    fv = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter())
    cfg = IMEXConfig(
        fv;
        pcg_rtol = 1.0e-10, pcg_atol = 1.0e-14, pcg_max_iters = 300, preconditioner = :amg,
        rhie_chow_coeff = rhie_chow ? 1.0 : 0.0,
        rhie_chow_time_scale = :acoustic,
        ma_limit_implicit = ma_limit_implicit,
    )
    state = EulerState(backend, n)
    next_state = EulerState(backend, n)
    set_primitive_state!(
        state, eos,
        to_device(backend, fill(rho0, n)), to_device(backend, u0), to_device(backend, v0),
        zeros_device(backend, Float64, n), to_device(backend, p_exact),
    )
    ws = IMEXWorkspace(backend, n, Int(graph.n_faces))
    n_steps = min(round(Int, t_end / (cfl_a * h / c0)), max_steps)
    dt = min(t_end / round(Int, t_end / (cfl_a * h / c0)), t_end)
    min_face_dist = minimum(to_host(step0.face_dist))
    c_max_initial = maximum(sqrt.(gamma .* p_exact ./ rho0))
    dt = min(dt, max_face_cfl_a * min_face_dist / c_max_initial)
    max_face_cfl_initial = c_max_initial * dt / min_face_dist
    step = with_dt(step0, dt)
    for k in 1:n_steps
        advance_imex_rk2!(next_state, state, step, cfg; workspace = ws, t = (k - 1) * dt)
        state, next_state = next_state, state
    end
    prim = PrimitiveState(backend, n)
    conserved_to_primitive!(prim, state, eos)
    u, v, w, p = to_host(prim.u), to_host(prim.v), to_host(prim.w), to_host(prim.p)
    finite = all(isfinite, u) && all(isfinite, p)
    vol_total = sum(vol)
    u_err = finite ? sum(hypot(u[i] - u0[i], v[i] - v0[i]) * vol[i] for i in 1:n) / vol_total : Inf
    ke_ratio = finite ? sum((u[i]^2 + v[i]^2 + w[i]^2) * vol[i] for i in 1:n) / sum((u0[i]^2 + v0[i]^2) * vol[i] for i in 1:n) : NaN
    p_noise = finite ? gresho_cred_pressure_noise(
        to_host(graph.face_owner), to_host(graph.face_neighbor), Int32.(to_host(graph.face_tag)), to_host(graph.face_area), vol, p,
    ) : Inf
    return (finite = finite, n_steps = n_steps, u_err = u_err, ke_ratio = ke_ratio, p_noise = p_noise, max_face_cfl_a = max_face_cfl_initial,
        rho = to_host(state.rho), rhou = to_host(state.rhou), rhoE = to_host(state.rhoE))
end

@testset "Credibility: Low-Mach Gresho Vortex IMEX (implicit-face HLLC-LM blend + Rhie-Chow)" begin
    backend = gresho_cred_backend()

    @testset "Explicit regime (every face CFL_a < cfl_stiff_lo, theta = 0) reproduces the original HLLC-LM scheme exactly" begin
        blended = run_gresho_cred_case(backend; ma = 0.1, cfl_a = 0.3, max_steps = 40, max_face_cfl_a = 0.4)
        original = run_gresho_cred_case(backend; ma = 0.1, cfl_a = 0.3, max_steps = 40, max_face_cfl_a = 0.4, ma_limit_implicit = 0.3)
        @test blended.finite && original.finite
        @test blended.max_face_cfl_a < IMEXConfig().cfl_stiff_lo
        @test maximum(abs.(blended.rho .- original.rho)) == 0.0
        @test maximum(abs.(blended.rhou .- original.rhou)) == 0.0
        @test maximum(abs.(blended.rhoE .- original.rhoE)) == 0.0
    end

    @testset "Ma = 0.1: stable and dt-independent well past the old CFL_a ~ 1.7 blow-up" begin
        r2 = run_gresho_cred_case(backend; ma = 0.1, cfl_a = 2.0)
        r45 = run_gresho_cred_case(backend; ma = 0.1, cfl_a = 4.5)
        r2_no_rc = run_gresho_cred_case(backend; ma = 0.1, cfl_a = 2.0, rhie_chow = false)
        @printf("[Gresho Ma=0.1] CFL_a=2.0: |du|=%.4f KE=%.4f p_noise=%.4f | CFL_a=4.5: |du|=%.4f KE=%.4f p_noise=%.4f | no RC: p_noise=%.4f\n",
            r2.u_err, r2.ke_ratio, r2.p_noise, r45.u_err, r45.ke_ratio, r45.p_noise, r2_no_rc.p_noise)
        for r in (r2, r45, r2_no_rc)
            @test r.finite
            @test r.u_err < 0.017
            @test r.ke_ratio > 0.955
        end
        @test abs(r2.ke_ratio - r45.ke_ratio) < 2.0e-3
        @test r2.p_noise < 0.012
        @test r45.p_noise < 0.012
        @test r2.p_noise < 0.6 * r2_no_rc.p_noise
    end

    @testset "Ma = 0.01: stable and dt-independent to CFL_a = 45" begin
        r10 = run_gresho_cred_case(backend; ma = 0.01, cfl_a = 10.0)
        r45 = run_gresho_cred_case(backend; ma = 0.01, cfl_a = 45.0)
        @printf("[Gresho Ma=0.01] CFL_a=10: |du|=%.4f KE=%.4f p_noise=%.4f | CFL_a=45: |du|=%.4f KE=%.4f p_noise=%.4f\n",
            r10.u_err, r10.ke_ratio, r10.p_noise, r45.u_err, r45.ke_ratio, r45.p_noise)
        for r in (r10, r45)
            @test r.finite
            @test r.u_err < 0.017
            @test r.ke_ratio > 0.955
            @test r.p_noise < 0.025
        end
        @test abs(r10.ke_ratio - r45.ke_ratio) < 3.0e-3
    end
end
