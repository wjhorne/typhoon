using Test
using CUDA
using KernelAbstractions
using LinearAlgebra
using Typhoon

function m13_p4_cred_backends()
    backends = Any[CPU()]
    if CUDA.functional()
        CUDA.allowscalar(false)
        push!(backends, CUDABackend())
    end
    return backends
end

function spalding_uplus_profile(yp::Float64; kappa::Float64 = 0.41, B::Float64 = 5.2)
    yp <= 0.0 && return 0.0
    lo = 0.0
    hi = max(yp, log(max(yp, 1.0)) / kappa + B + 5.0)
    while spalding_yplus(hi, kappa, B) < yp
        hi *= 1.5
    end
    for _ in 1:64
        mid = 0.5 * (lo + hi)
        if spalding_yplus(mid, kappa, B) < yp
            lo = mid
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

function run_anisotropic_channel_comparison(backend, res_cfg::ResolutionConfig, re_tau_target::Float64)
    delta = 1.0
    lx = 1.2 * delta
    ly = 2.0 * delta
    lz = 0.6 * delta
    domain = DomainBounds(
        0.0, lx, 0.0, ly, 0.0, lz;
        tag_xmin = FACE_PERIODIC, tag_xmax = FACE_PERIODIC,
        tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_SOLID_WALL,
        tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC,
    )

    rho0 = 1.0
    u_tau_target = 1.0
    mu = rho0 * u_tau_target * delta / re_tau_target
    l_nu = mu / (rho0 * u_tau_target)
    kappa_vk = 0.41
    B_log = 5.2

    u_center_theory = spalding_uplus_profile(re_tau_target; kappa = kappa_vk, B = B_log) * u_tau_target
    c_target = u_center_theory / 0.05
    gamma = 1.4
    p0 = rho0 * c_target^2 / gamma
    eos = IdealGasEOS(gamma = gamma, R_gas = 1.0, mu = mu, Pr = 0.72)

    dt_des = res_cfg.wall_model ? (0.30 * delta) : (12.0 * 2.0 * l_nu)
    wcfg = wall_layer_config_from_resolution(
        res_cfg;
        l_nu = l_nu,
        delta_bl = delta,
        r_w = Inf,
        dt_desired = dt_des,
        fill_core = true,
        seed_domain_walls = true,
        surface_relax_sweeps = 0,
        lloyd_sweeps = 0,
    )

    act, ws = bootstrap_anisotropic_wall_layers(backend, EmptySDF(), domain, wcfg)
    n = length(act)
    step0 = build_active_static_step(act, 1.0e-3, domain)
    graph = step0.graph_mid
    @test Float64(maximum(compute_csr_closure_residuals(graph))) < 1.0e-12

    cx_h = to_host(step0.centroid_x_mid)
    cy_h = to_host(step0.centroid_y_mid)
    cz_h = to_host(step0.centroid_z_mid)
    vol_h = to_host(step0.vol_mid)
    lidx_h = to_host(ws.layer_index)
    wdn_h = to_host(ws.wall_dn)
    wdt_h = to_host(ws.wall_dt)

    first_cells = [i for i in 1:n if lidx_h[i] == Int32(1)]
    yw_first_mean = sum(min(cy_h[i], ly - cy_h[i]) for i in first_cells) / length(first_cells)
    dn_first_mean = sum(wdn_h[i] for i in first_cells) / length(first_cells)
    ar_first_mean = sum(wdt_h[i] / wdn_h[i] for i in first_cells) / length(first_cells)

    rho_init = fill(rho0, n)
    u_init = Vector{Float64}(undef, n)
    v_init = zeros(Float64, n)
    w_init = zeros(Float64, n)
    p_init = fill(p0, n)
    for i in 1:n
        yw = max(min(cy_h[i], ly - cy_h[i]), 1.0e-9)
        yp = rho0 * u_tau_target * yw / mu
        u_mean = u_tau_target * spalding_uplus_profile(yp; kappa = kappa_vk, B = B_log)
        if res_cfg.sgs_model
            pert = 0.02 * u_tau_target * sin(2π * cx_h[i] / lx) * sin(π * cy_h[i] / delta) * cos(2π * cz_h[i] / lz)
            u_init[i] = max(u_mean + pert, 0.1 * u_tau_target)
            v_init[i] = 0.01 * u_tau_target * sin(2π * cx_h[i] / lx) * sin(π * cy_h[i] / ly) * sin(2π * cz_h[i] / lz)
            w_init[i] = 0.01 * u_tau_target * cos(2π * cx_h[i] / lx) * sin(π * cy_h[i] / ly) * cos(2π * cz_h[i] / lz)
        else
            u_init[i] = u_mean
        end
    end

    state = EulerState(backend, n)
    state_next = EulerState(backend, n)
    set_primitive_state!(
        state, eos,
        to_device(backend, rho_init), to_device(backend, u_init),
        to_device(backend, v_init), to_device(backend, w_init), to_device(backend, p_init),
    )

    base_flow = BaseFlowState(rho0, u_center_theory, 0.0, 0.0, p0)
    wall_bc = res_cfg.wall_model ?
        AlgebraicWMLESWallBC(kappa_vk = kappa_vk, B_log = B_log, Pr_t = 0.85, tol = 1.0e-10) :
        NoSlipAdiabaticWallBC()
    turb = res_cfg.sgs_model ? WALESGSModel(Cw = 0.325, Pr_t = 0.85) : NoTurbulenceModel()

    res_field = ResolutionField(backend, n)
    compute_resolution_field!(
        res_field, state, step0, eos, base_flow, domain, EmptySDF(), res_cfg;
        wall_bc = wall_bc, update_hysteresis = false,
    )
    dn_raw_h = to_host(res_field.dn_raw)
    l_nu_h = to_host(res_field.l_nu)
    dn_raw_first = sum(dn_raw_h[i] for i in first_cells) / length(first_cells)
    l_nu_first = sum(l_nu_h[i] for i in first_cells) / length(first_cells)

    fv_cfg = ExplicitFVConfig(
        eos = eos,
        limiter = VenkatakrishnanLimiter(),
        wall_bc = wall_bc,
        turbulence = turb,
    )
    imex_cfg = IMEXConfig(
        fv_cfg;
        pcg_rtol = 1.0e-10,
        pcg_atol = 1.0e-13,
        pcg_max_iters = 200,
        cfl_conv = 0.25,
        preconditioner = :amg,
    )
    imex_ws = IMEXWorkspace(backend, n, Int(graph.n_faces))

    dt_imex = compute_imex_dt(state, step0, imex_cfg; workspace = imex_ws)
    dt_visc = 0.20 * rho0 * dn_first_mean^2 / max(mu, 1.0e-12)
    dt_use = res_cfg.wall_model ? dt_imex : min(dt_imex, dt_visc)
    step = with_dt(step0, dt_use)

    wmles_filter = res_cfg.wall_model ? WMLESFilterState(backend, n; T_filter = 5.0 * dt_use) : nothing
    if wmles_filter !== nothing
        conserved_to_primitive!(imex_ws.fv_ws.prim, state, eos)
        initialize_wmles_filter!(wmles_filter, imex_ws.fv_ws.prim)
    end

    fx_drive = rho0 * u_tau_target^2 / delta
    tot0 = compute_conserved_totals(state, step.vol_mid)
    max_pcg_iters = 0
    n_steps = (res_cfg.wall_model && re_tau_target >= 500.0) ? 15 : (res_cfg.wall_model ? 6 : 12)

    for _ in 1:n_steps
        res = advance_imex_step!(
            state_next, state, step, imex_cfg;
            workspace = imex_ws, wmles_filter = wmles_filter,
        )
        max_pcg_iters = max(max_pcg_iters, Int(res.pcg_result.iterations))
        apply_volumetric_body_force!(state_next, fx_drive, 0.0, 0.0, dt_use)
        if wmles_filter !== nothing
            conserved_to_primitive!(imex_ws.fv_ws.prim, state_next, eos)
            update_wmles_filter!(wmles_filter, imex_ws.fv_ws.prim, dt_use)
        end
        copy_state!(state, state_next)
    end
    synchronize_backend(backend)

    tot1 = compute_conserved_totals(state, step.vol_mid)
    tr = integrate_wall_forces_and_torques(graph, imex_ws, (0.5 * lx, delta, 0.5 * lz))
    tau_w_meas = tr.force[1] / tr.wall_area
    u_tau_meas = sqrt(max(tau_w_meas / rho0, 0.0))

    conserved_to_primitive!(imex_ws.fv_ws.prim, state, eos)
    synchronize_backend(backend)
    u_h = to_host(imex_ws.fv_ws.prim.u)
    u_bulk_meas = sum(vol_h .* u_h) / sum(vol_h)

    u_bulk_theory = sum(vol_h .* u_init) / sum(vol_h)
    cf_theory = 2.0 * (u_tau_target / u_bulk_theory)^2
    cf_meas = 2.0 * (u_tau_meas / u_bulk_meas)^2

    y_plus_first = rho0 * u_tau_meas * yw_first_mean / mu

    return (
        n_cells = n,
        y_plus_first = y_plus_first,
        dn_first = dn_first_mean,
        dn_raw_first = dn_raw_first,
        l_nu_first = l_nu_first,
        ar_first = ar_first_mean,
        tau_w_rel_err = abs(tau_w_meas - rho0 * u_tau_target^2) / (rho0 * u_tau_target^2),
        cf_meas = cf_meas,
        cf_theory = cf_theory,
        cf_rel_err = abs(cf_meas - cf_theory) / cf_theory,
        mass_rel_err = abs(tot1.mass - tot0.mass) / tot0.mass,
        max_pcg_iters = max_pcg_iters,
    )
end

function run_curved_body_anisotropic_bl_check(backend, res_cfg::ResolutionConfig)
    dom_slab = unbounded_slab_domain(0.0, 0.04; z_tag = FACE_PERIODIC)
    r_cyl = 0.5
    cyl0 = CylinderObstacleSDF(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, r_cyl)
    v_body = (0.4, 0.0, 0.0)
    dt_step = 5.0e-4
    cyl1 = CylinderObstacleSDF(v_body[1] * dt_step, 0.0, 0.0, 0.0, 0.0, 1.0, r_cyl)

    rho0 = 1.0
    u_inf = 1.0
    delta_est = 0.12
    re_tau_local = 120.0
    u_tau_est = 0.05 * u_inf
    mu = rho0 * u_tau_est * delta_est / re_tau_local
    l_nu = mu / (rho0 * u_tau_est)
    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = mu, Pr = 0.72)

    dt_des = res_cfg.wall_model ? (r_cyl / Float64(res_cfg.bl_cells)) : (10.0 * 2.0 * l_nu)
    wcfg = wall_layer_config_from_resolution(
        res_cfg;
        l_nu = l_nu,
        delta_bl = delta_est,
        r_w = r_cyl,
        dt_desired = dt_des,
        outer_isotropic_layers = 2,
        surface_relax_sweeps = 2,
        lloyd_sweeps = 1,
        seed_domain_walls = false,
    )

    act, ws = bootstrap_anisotropic_wall_layers(backend, cyl0, dom_slab, wcfg)
    n = length(act)
    step0 = build_active_static_step(act, dt_step, dom_slab; sdf = cyl0)
    closure0 = Float64(maximum(compute_csr_closure_residuals(step0.graph_mid)))

    lidx_h = to_host(ws.layer_index)
    wdn_h = to_host(ws.wall_dn)
    wdt_h = to_host(ws.wall_dt)
    gx_h = to_host(act.gen_x); gy_h = to_host(act.gen_y); gz_h = to_host(act.gen_z)
    first_cells = [i for i in 1:n if lidx_h[i] == Int32(1)]
    phi_first = sum(eval_sdf(cyl0, gx_h[i], gy_h[i], gz_h[i])[1] for i in first_cells) / length(first_cells)
    ar_first = sum(wdt_h[i] / wdn_h[i] for i in first_cells) / length(first_cells)
    max_sag_ratio = maximum(wdt_h[i] / sqrt(4.0 * r_cyl * wdn_h[i]) for i in first_cells)

    ufx = zeros_device(backend, Float64, n); fill!(ufx, 0.0)
    ufy = zeros_device(backend, Float64, n); fill!(ufy, 0.0)
    ufz = zeros_device(backend, Float64, n); fill!(ufz, 0.0)
    ugx = allocate_device(backend, Float64, n)
    ugy = allocate_device(backend, Float64, n)
    ugz = allocate_device(backend, Float64, n)

    compute_wall_layer_generator_velocity!(
        ugx, ugy, ugz, ufx, ufy, ufz,
        act.gen_x, act.gen_y, act.gen_z,
        step0, dt_step, dom_slab, cyl0;
        wall_state = ws,
        body_vel = v_body,
        beta_outer = 0.20,
        beta_wall_tangential = 0.0,
    )
    mstep = build_active_moving_step(
        act, ugx, ugy, ugz, dt_step, dom_slab;
        sdf_start = cyl0, sdf_end = cyl1,
        ambient_velocity = v_body,
    )
    gcl = compute_gcl_residuals(mstep)
    fs = verify_freestream_preservation(mstep, 1.0, 0.0, 0.0, 0.0, 2.0)

    return (
        n_cells = n,
        y_plus_first = rho0 * u_tau_est * phi_first / mu,
        dn_first_over_delta = (sum(wdn_h[i] for i in first_cells) / length(first_cells)) / delta_est,
        ar_first = ar_first,
        max_sag_ratio = max_sag_ratio,
        closure_err = closure0,
        gcl_rel = gcl.max_rel,
        fs_err = fs.max_rel_err,
    )
end

@testset "M13 Phase 4 Credibility: Anisotropic Wall Layers DNS vs WMLES" begin
    @testset "Gate 1: Turbulent Channel DNS (y1+ <= 1) vs WMLES (delta/12) Skin Friction Parity" begin
        re_tau = 180.0
        res_dns = ResolutionConfig(:dns)
        res_wmles = ResolutionConfig()

        for backend in m13_p4_cred_backends()
            dns = run_anisotropic_channel_comparison(backend, res_dns, re_tau)
            wmles = run_anisotropic_channel_comparison(backend, res_wmles, re_tau)

            @test dns.y_plus_first <= 1.05
            @test dns.ar_first >= 4.0
            @test abs(dns.l_nu_first - 1.0 / re_tau) / (1.0 / re_tau) < 0.02
            @test dns.dn_raw_first <= 2.1 * (1.0 / re_tau)
            @test dns.mass_rel_err < 1.0e-12
            @test dns.tau_w_rel_err < 0.06
            @test dns.cf_rel_err < 0.08
            @test dns.max_pcg_iters <= 45

            @test wmles.dn_first <= 1.0 / Float64(res_wmles.bl_cells) * 1.15
            @test wmles.y_plus_first > 5.0
            @test wmles.n_cells < dns.n_cells
            @test wmles.mass_rel_err < 1.0e-12
            @test wmles.tau_w_rel_err < 0.06
            @test wmles.cf_rel_err < 0.08
            @test wmles.max_pcg_iters <= 45

            cf_diff_dns_wmles = abs(wmles.cf_meas - dns.cf_meas) / dns.cf_meas
            @test cf_diff_dns_wmles < 0.08

            wmles_hi = run_anisotropic_channel_comparison(backend, res_wmles, 1000.0)
            @test wmles_hi.dn_first <= 1.0 / Float64(res_wmles.bl_cells) * 1.15
            @test wmles_hi.y_plus_first > 35.0
            @test wmles_hi.mass_rel_err < 1.0e-12
            @test wmles_hi.tau_w_rel_err < 0.06
            @test wmles_hi.cf_rel_err < 0.06
            @test wmles_hi.max_pcg_iters <= 45
        end
    end

    @testset "Gate 2: Curved-Body Anisotropic BL (DNS vs WMLES) & Moving-Body GCL" begin
        res_dns = ResolutionConfig(:dns)
        res_wmles = ResolutionConfig()

        for backend in m13_p4_cred_backends()
            dns_c = run_curved_body_anisotropic_bl_check(backend, res_dns)
            wmles_c = run_curved_body_anisotropic_bl_check(backend, res_wmles)

            @test dns_c.y_plus_first <= 1.05
            @test dns_c.ar_first >= 4.0
            @test dns_c.max_sag_ratio <= 1.0 + 1.0e-12
            @test dns_c.closure_err < 1.0e-11
            @test dns_c.gcl_rel < 1.0e-13
            @test dns_c.fs_err < 1.0e-12

            @test wmles_c.dn_first_over_delta <= 1.15 / Float64(res_wmles.bl_cells)
            @test wmles_c.y_plus_first > 3.0
            @test wmles_c.n_cells < dns_c.n_cells
            @test wmles_c.max_sag_ratio <= 1.0 + 1.0e-12
            @test wmles_c.closure_err < 1.0e-11
            @test wmles_c.gcl_rel < 1.0e-13
            @test wmles_c.fs_err < 1.0e-12
        end
    end
end
