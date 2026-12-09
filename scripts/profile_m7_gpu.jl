using CUDA
using KernelAbstractions
using Printf
using Typhoon

CUDA.functional() || error("GPU profiling gate requires a functional CUDA GPU.")
CUDA.allowscalar(false)
const BACKEND = CUDABackend()

function timed_gpu(f::Function, n_reps::Int)
    f()
    CUDA.synchronize()
    t0 = time_ns()
    local out
    for _ in 1:n_reps
        out = f()
    end
    CUDA.synchronize()
    ms = (time_ns() - t0) / 1.0e6 / n_reps
    return ms, out
end

function build_cloud_3d(nx::Int, ny::Int, nz::Int, domain::DomainBounds; jitter::Float64 = 0.12)
    lx, ly, lz = domain_lengths(domain)
    dx, dy, dz = lx / nx, ly / ny, lz / nz
    n = nx * ny * nz
    gx = Vector{Float64}(undef, n)
    gy = Vector{Float64}(undef, n)
    gz = Vector{Float64}(undef, n)
    idx = 0
    for k in 0:(nz - 1), j in 0:(ny - 1), i in 0:(nx - 1)
        idx += 1
        gx[idx] = domain.xmin + (i + 0.5) * dx + jitter * dx * sin(1.3 * i + 2.1 * j + 0.7 * k)
        gy[idx] = domain.ymin + (j + 0.5) * dy + jitter * dy * cos(1.7 * i - 1.1 * j + 1.9 * k)
        gz[idx] = domain.zmin + (k + 0.5) * dz + jitter * dz * sin(0.9 * i + 2.3 * j - 1.5 * k)
    end
    return to_device(BACKEND, gx), to_device(BACKEND, gy), to_device(BACKEND, gz)
end

println("=== typhoon M7 GPU Profiling Gate (Device: $(CUDA.name(CUDA.device()))) ===")
println()

println("[Workload A] 3D Periodic Scaling: Voronoi, FaceGraph, WALE+Explicit FV, IMEX TGV (Ma=0.05, CFL_a > 20)")
@printf("%-8s | %-10s | %-10s | %-10s | %-10s | %-10s | %-8s | %-8s | %-10s\n",
        "N_cells", "Voronoi(ms)", "Graph(ms)", "ExpFV(ms)", "IMEX(ms)", "PCG_it", "CFL_a", "PCG%", "Vor(kcell/s)")
println(repeat("-", 108))

domain_p = periodic_box_domain(0.0, 2π, 0.0, 2π, 0.0, 2π)
eos_tgv = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0 / 1600.0, Pr = 0.72)
fv_cfg = ExplicitFVConfig(eos = eos_tgv, limiter = BarthJespersenLimiter(), turbulence = WALESGSModel())
imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-8, pcg_atol = 1.0e-12, pcg_max_iters = 300)

for nside in (20, 30, 40)
    gx, gy, gz = build_cloud_3d(nside, nside, nside, domain_p)
    n = length(gx)
    ws = PolyhedronWorkspace(BACKEND, n)
    metrics = PolyhedronMetrics(BACKEND, n)
    status = zeros_device(BACKEND, Int32, n)

    t_vor, _ = timed_gpu(() -> build_voronoi_cells!(ws, metrics, status, gx, gy, gz, domain_p), 3)
    t_gr, graph = timed_gpu(() -> extract_face_graph(ws, metrics), 3)

    c0 = 1.0 / 0.05
    p0 = 1.0 * c0^2 / 1.4
    dx = 2π / nside
    dt = 22.0 * dx / c0
    step = build_static_voronoi_step(gx, gy, gz, dt, domain_p)

    cx_h = to_host(step.centroid_x_mid)
    cy_h = to_host(step.centroid_y_mid)
    cz_h = to_host(step.centroid_z_mid)
    state = EulerState(BACKEND, n)
    state_next = EulerState(BACKEND, n)
    set_primitive_state!(
        state, eos_tgv,
        to_device(BACKEND, fill(1.0, n)),
        to_device(BACKEND, [sin(cx_h[i]) * cos(cy_h[i]) * cos(cz_h[i]) for i in 1:n]),
        to_device(BACKEND, [-cos(cx_h[i]) * sin(cy_h[i]) * cos(cz_h[i]) for i in 1:n]),
        to_device(BACKEND, zeros(Float64, n)),
        to_device(BACKEND, [p0 + (cos(2 * cx_h[i]) + cos(2 * cy_h[i])) * (cos(2 * cz_h[i]) + 2.0) / 16.0 for i in 1:n]),
    )

    fv_ws = ExplicitFVWorkspace(BACKEND, n, Int(step.graph_mid.n_faces))
    t_fv, _ = timed_gpu(() -> advance_explicit_fv_step!(state_next, state, step, fv_cfg; workspace = fv_ws), 5)

    imex_ws = IMEXWorkspace(BACKEND, n, Int(step.graph_mid.n_faces))
    t_imex, res = timed_gpu(() -> advance_imex_step!(state_next, state, step, imex_cfg; workspace = imex_ws), 3)

    pcg_ms = max(t_imex - t_fv, 0.0)
    pcg_pct = 100.0 * pcg_ms / max(t_vor + t_gr + t_imex, 1.0e-6)
    vor_kcs = n / t_vor

    @printf("%-8d | %10.2f | %10.2f | %10.2f | %10.2f | %10d | %8.1f | %7.1f%% | %10.1f\n",
            n, t_vor, t_gr, t_fv, t_imex, Int(res.total_pcg_iters), res.max_cfl_a, pcg_pct, vor_kcs)
end

println()
println("[Workload B] Moving 3D Voronoi + Exact GCL Step Breakdown (N = 27,000 cells, 30^3)")
gx_m, gy_m, gz_m = build_cloud_3d(30, 30, 30, domain_p)
nm = length(gx_m)
vx_m = to_device(BACKEND, [0.3 * sin(to_host(gy_m)[i]) for i in 1:nm])
vy_m = to_device(BACKEND, [-0.3 * sin(to_host(gx_m)[i]) for i in 1:nm])
vz_m = to_device(BACKEND, [0.15 * cos(to_host(gz_m)[i]) for i in 1:nm])
t_mstep, mstep = timed_gpu(() -> build_moving_voronoi_step(gx_m, gy_m, gz_m, vx_m, vy_m, vz_m, 0.02, domain_p), 2)
@printf("  build_moving_voronoi_step (3 Voronoi builds + GCL PCG %d iters): %.2f ms (GCL max_abs = %.2e)\n",
        Int(mstep.pcg_result.iterations), t_mstep, compute_gcl_residuals(mstep).max_abs)

println()
println("[Workload C] Unbounded 3D Active-Set Sphere (WALE + WMLES + IMEX) Step Breakdown")
dom_u = unbounded_domain()
sphere = SphereObstacleSDF(0.0, 0.0, 0.0, 0.12)
eos_sp = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 2.0e-4, Pr = 0.72)
rho_inf = 1.0; p_inf = 1.0
c_inf = eos_sound_speed(eos_sp, rho_inf, p_inf)
u_inf = 2.2 * c_inf
ref_sp = ActiveSetReference(rho_inf, u_inf, 0.0, 0.0, p_inf, eos_sp)
cfg_as = ActiveSetConfig(
    h0 = 0.028, growth_rate = 0.25, h_max = 0.28, collar_layers = 4,
    eps_grow = 5.0e-3, eps_prune = 1.0e-3,
    far_coarsen_factor = 4.0, max_wake_distance = 1.2,
)
active = bootstrap_active_collar(BACKEND, sphere, dom_u, cfg_as)
n_sp = length(active.gen_x)
state_sp = EulerState(BACKEND, n_sp)
initialize_uniform_state!(state_sp, eos_sp, rho_inf, u_inf, 0.0, 0.0, p_inf)
dt_sp = 0.0025
vel_zero = zeros_device(BACKEND, Float64, n_sp)
t_as_step, step_sp = timed_gpu(() -> build_active_moving_step(
    active, vel_zero, vel_zero, vel_zero, dt_sp, dom_u;
    sdf_start = sphere, sdf_end = sphere, ambient_velocity = (u_inf, 0.0, 0.0),
), 2)
fv_sp = ExplicitFVConfig(
    eos = eos_sp, limiter = BarthJespersenLimiter(),
    open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf),
    wall_bc = AlgebraicWMLESWallBC(),
    turbulence = WALESGSModel(),
)
imex_sp = IMEXConfig(fv_sp; pcg_rtol = 1.0e-8)
state_sp_next = EulerState(BACKEND, n_sp)
ws_sp = IMEXWorkspace(BACKEND, n_sp, Int(step_sp.graph_mid.n_faces))
t_as_imex, res_sp = timed_gpu(() -> advance_imex_step!(state_sp_next, state_sp, step_sp, imex_sp; workspace = ws_sp), 3)
@printf("  N_active = %d (N_amb = %d): build_active_moving_step = %.2f ms | IMEX(WALE+WMLES) = %.2f ms (PCG %d iters) | Geometry share = %.1f%%\n",
        n_sp, length(active.amb_x), t_as_step, t_as_imex, Int(res_sp.total_pcg_iters),
        100.0 * t_as_step / (t_as_step + t_as_imex))
