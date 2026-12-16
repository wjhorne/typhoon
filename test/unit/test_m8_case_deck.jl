using CUDA
using Test
using Typhoon

@testset "M8 TOML Input Deck & Case Schema" begin
    @testset "Minimal Defaults" begin
        c = parse_case_toml("")
        @test c.name == "typhoon_case"
        @test c.backend_name == "auto"
        @test !c.use_mpi
        @test c.max_steps == 100
        @test c.eos.gamma == 1.4
        @test c.domain isa UnboundedDomain
        @test c.active_set.enabled
        @test c.solver.scheme === :imex
        @test c.solver.limiter isa BarthJespersenLimiter
        @test c.turbulence isa NoTurbulenceModel
        @test c.wall_bc isa SlipAdiabaticWallBC
        @test c.open_bc isa UniformOpenBC
        @test c.resolution === nothing
        @test isempty(c.bodies)
    end

    @testset "Mach & Angle Velocity Derivation" begin
        toml_str = """
        [fluid]
        gamma = 1.4
        R_gas = 1.0

        [ambient]
        rho = 1.0
        p = 1.0
        mach = 2.0
        alpha_deg = 30.0
        beta_deg = 0.0
        """
        c = parse_case_toml(toml_str)
        c_inf = sqrt(1.4)
        speed = 2.0 * c_inf
        @test isapprox(c.ambient_state[2], speed * cosd(30.0); atol = 1.0e-12)
        @test isapprox(c.ambient_state[3], speed * sind(30.0); atol = 1.0e-12)
        @test abs(c.ambient_state[4]) < 1.0e-14
        @test c.open_bc isa UniformOpenBC
        @test isapprox(c.open_bc.u, speed * cosd(30.0); atol = 1.0e-12)
    end

    @testset "All Domain Types & Extra Portals" begin
        c_slab = parse_case_toml("""
        [domain]
        type = "unbounded_slab"
        zmin = 0.0
        zmax = 0.04
        z_tag = "periodic"
        """)
        @test c_slab.domain isa UnboundedDomain
        @test is_unbounded_x(c_slab.domain) && is_unbounded_y(c_slab.domain) && !is_unbounded_z(c_slab.domain)
        @test c_slab.active_set.enabled

        c_chan = parse_case_toml("""
        [domain]
        type = "unbounded_channel"
        ymin = -0.5
        ymax = 0.5
        zmin = 0.0
        zmax = 0.1
        y_tag = "solid_wall"
        z_tag = "periodic"
        """)
        @test c_chan.domain isa UnboundedDomain
        @test is_unbounded_x(c_chan.domain) && !is_unbounded_y(c_chan.domain) && !is_unbounded_z(c_chan.domain)

        c_pbox = parse_case_toml("""
        [domain]
        type = "periodic_box"
        xmin = 0.0
        xmax = 2.0
        ymin = 0.0
        ymax = 2.0
        zmin = 0.0
        zmax = 2.0

        [domain.mesh]
        nx = 6
        ny = 7
        nz = 8
        jitter = 0.15
        seed = 99
        lloyd_sweeps = 1
        mesh_motion = "lagrangian"
        """)
        @test c_pbox.domain isa DomainBounds
        @test c_pbox.domain.periodic_x && c_pbox.domain.periodic_y && c_pbox.domain.periodic_z
        @test !c_pbox.active_set.enabled
        @test c_pbox.mesh.nx == 6 && c_pbox.mesh.ny == 7 && c_pbox.mesh.nz == 8
        @test c_pbox.mesh.mesh_motion === :lagrangian

        c_duct = parse_case_toml("""
        [domain]
        type = "duct"
        xmin = 0.0
        xmax = 4.0
        ymin = -1.0
        ymax = 1.0
        zmin = -1.0
        zmax = 1.0
        flow_axis = "x"
        inlet_tag = "open"
        outlet_tag = "open"
        wall_tag = "solid_wall"

        [[domain.extra_portals]]
        point = [3.5, 0.0, 0.0]
        normal = [1.0, 0.0, 0.0]
        tag = "open"
        """)
        @test c_duct.domain isa DomainBounds
        @test c_duct.domain.tag_xmin == FACE_OPEN && c_duct.domain.tag_ymin == FACE_SOLID_WALL
        @test length(c_duct.domain.extra_portals) == 1
        @test c_duct.domain.extra_portals[1].tag == FACE_OPEN

        c_cbox = parse_case_toml("[domain]\ntype = \"closed_box\"\n")
        @test c_cbox.domain.tag_xmin == FACE_SOLID_WALL && c_cbox.domain.tag_zmax == FACE_SOLID_WALL

        c_eslab = parse_case_toml("[domain]\ntype = \"extruded_slab\"\nx_tag = \"open\"\ny_tag = \"solid_wall\"\nz_tag = \"periodic\"\n")
        @test c_eslab.domain.tag_xmin == FACE_OPEN && c_eslab.domain.tag_ymin == FACE_SOLID_WALL && c_eslab.domain.periodic_z
    end

    @testset "All Body Primitives, Motions, Wall BCs, Limiters & Turbulence" begin
        toml_str = """
        [simulation]
        name = "multi_feature_deck"
        t_end = 1.5
        max_steps = 50
        dt_fixed = 0.01
        dt_max = 0.05
        cfl = 0.35

        [parallel]
        backend = "cpu"
        use_mpi = true

        [fluid]
        gamma = 1.667
        R_gas = 208.0
        mu = 1.5e-5
        Pr = 0.71

        [ambient]
        rho = 1.2
        p = 101325.0
        u = 10.0
        v = 0.0
        w = 0.0
        open_bc = "zero_gradient"

        [ambient.perturbation]
        type = "gaussian_pressure"
        center = [0.5, 0.0, 0.0]
        radius = 0.2
        amplitude = 500.0
        rho_amplitude = 0.05

        [domain]
        type = "unbounded"

        [wall]
        type = "noslip_isothermal"
        velocity = [1.0, 0.0, 0.0]
        wall_temperature = 310.0

        [[bodies]]
        name = "cap"
        type = "capsule"
        center = [0.0, 0.0, 0.0]
        half_length = 0.2
        radius = 0.1
        pitch_deg = 15.0
        motion = "6dof"
        mass = 2.0
        inertia_body = [0.1, 0.2, 0.2]
        gravity = [0.0, -9.81, 0.0]
        lock_translation = [false, false, true]
        lock_rotation = [true, true, false]
        wall_bc = { type = "wmles", is_isothermal = true, wall_temperature = 300.0, kappa_vk = 0.40 }

        [[bodies]]
        name = "sph"
        type = "sphere"
        center = [1.0, 0.0, 0.0]
        radius = 0.15
        motion = "prescribed"
        velocity = [-1.0, 0.0, 0.0]
        wall_bc = "noslip_adiabatic"

        [[bodies]]
        name = "cyl"
        type = "cylinder"
        center = [2.0, 0.0, 0.0]
        axis = [0.0, 0.0, 1.0]
        radius = 0.1
        motion = "static"

        [[bodies]]
        name = "stad"
        type = "stadium"
        center = [3.0, 0.0, 0.0]
        half_length = 0.1
        radius = 0.05
        axis_angle = [0.0, 0.0, 1.0, 20.0]

        [[bodies]]
        name = "wall_plane"
        type = "plane"
        point = [0.0, -2.0, 0.0]
        normal = [0.0, -1.0, 0.0]

        [active_set]
        enabled = true
        h0 = 0.04
        growth_rate = 0.2
        h_max = 0.5
        max_wake_distance = 3.0
        adapt_every = 3
        mesh_motion = "body_blended"
        body_blend_radius = 0.6

        [solver]
        scheme = "imex_rk2"
        limiter = "venkatakrishnan"
        venkatakrishnan_k = 12.0
        ma_limit = 0.25
        picard_iters = 1
        pcg_rtol = 1.0e-9
        pcg_max_iters = 250

        [turbulence]
        model = "wale"
        Cw = 0.25
        Pr_t = 0.90
        wmles_T_filter = 0.04
        body_force = [0.1, 0.0, 0.0]

        [output]
        directory = "tmp_out"
        prefix = "custom"
        vtkhdf_every = 10
        write_final_vtkhdf = true
        log_every = 5
        include_mu_t = true
        """
        c = parse_case_toml(toml_str)
        @test c.name == "multi_feature_deck"
        @test c.backend_name == "cpu"
        @test c.use_mpi
        @test c.open_bc isa ZeroGradientOpenBC
        @test c.wall_bc isa NoSlipIsothermalWallBC && c.wall_bc.T_wall == 310.0
        @test c.perturbation.kind === :gaussian_pressure && c.perturbation.amplitude == 500.0
        @test length(c.bodies) == 5
        @test c.bodies[1].motion === :dof6 && c.bodies[1].inner_sdf isa CapsuleObstacleSDF
        @test c.bodies[1].wall_bc isa AlgebraicWMLESWallBC && c.bodies[1].wall_bc.is_isothermal && c.bodies[1].wall_bc.T_wall == 300.0
        @test c.bodies[2].motion === :prescribed && c.bodies[2].use_rigid_wrapper && c.bodies[2].wall_bc isa NoSlipAdiabaticWallBC
        @test c.bodies[3].motion === :static && c.bodies[3].inner_sdf isa CylinderObstacleSDF
        @test c.bodies[4].inner_sdf isa StadiumObstacleSDF
        @test c.bodies[5].inner_sdf isa PlaneSDF
        @test c.active_set.config.max_wake_distance == 3.0
        @test c.solver.scheme === :imex_rk2
        @test c.solver.limiter isa VenkatakrishnanLimiter && c.solver.limiter.k == 12.0
        @test c.turbulence isa WALESGSModel && c.turbulence.Cw == 0.25
        @test c.wmles_T_filter == 0.04
        @test c.body_force == (0.1, 0.0, 0.0)
        @test c.output.prefix == "custom" && c.output.vtkhdf_every == 10
    end

    @testset "Strict Schema Rejection" begin
        @test_throws ArgumentError parse_case_toml("[unknown_section]\nx = 1\n")
        @test_throws ArgumentError parse_case_toml("[simulation]\nbad_key = 1\n")
        @test_throws ArgumentError parse_case_toml("[active_set]\nmax_wake_dist = 1.0\n")
        @test_throws ArgumentError parse_case_toml("[solver]\nscheme = \"crank_nicolson\"\n")
        @test_throws ArgumentError parse_case_toml("[solver]\nlimiter = \"minmod\"\n")
        @test_throws ArgumentError parse_case_toml("[ambient]\nmach = 1.5\nu = 1.0\n")
        @test_throws ArgumentError parse_case_toml("[ambient]\nrho = -1.0\n")
        @test_throws ArgumentError parse_case_toml("[parallel]\nbackend = \"rocm\"\n")
        @test_throws ArgumentError parse_case_toml("[domain]\ntype = \"unbounded\"\n[active_set]\nenabled = false\n")
        @test_throws ArgumentError parse_case_toml("[wall]\ntype = \"noslip_isothermal\"\n")
        @test_throws ArgumentError parse_case_toml("[[bodies]]\ntype = \"sphere\"\nradius = -0.1\n")
        @test_throws ArgumentError parse_case_toml("[[bodies]]\ntype = \"plane\"\npoint = [0,0,0]\nnormal = [0,1,0]\nmotion = \"6dof\"\n")
        @test_throws ArgumentError parse_case_toml("[turbulence]\nmodel = \"smagorinsky\"\n")
        @test_throws ArgumentError parse_case_toml("[resolution]\npreset = \"rans\"\n")
        @test_throws ArgumentError parse_case_toml("[resolution]\nunknown_knob = 1\n")
        @test_throws ArgumentError parse_case_toml("[resolution]\nbase_flow_tol = 0.0\n")
        @test_throws ArgumentError parse_case_toml("[resolution]\nbl_cells = 0\n")
        @test_throws ArgumentError parse_case_toml("[resolution]\nfeature_cells = -2\n")
        @test_throws ArgumentError parse_case_toml("[resolution]\nwake_decay = -0.01\n")
        @test_throws ArgumentError parse_case_toml("[resolution]\nmax_cells = 0\n")
        @test_throws ArgumentError parse_case_toml("[resolution]\nh_min = -1.0\n")
        @test_throws ArgumentError parse_case_toml("[resolution]\nh_min = 0.2\nh_max = 0.1\n")
        @test_throws ArgumentError parse_case_toml("[resolution]\nwall_model = \"yes\"\n")
        @test_throws ArgumentError load_case_toml("/nonexistent/path/missing_case.toml")
    end

    @testset "Phase 5 [resolution] TOML Block & Driver Integration" begin
        c_wmles_visc = parse_case_toml("""
        [fluid]
        mu = 1.0e-4

        [resolution]
        preset = "wmles"
        """)
        @test c_wmles_visc.resolution isa ResolutionConfig
        @test c_wmles_visc.resolution.base_flow_tol == 1.0e-3
        @test c_wmles_visc.resolution.wall_model == true
        @test c_wmles_visc.resolution.bl_cells == Int32(12)
        @test c_wmles_visc.resolution.shock_capturing == true
        @test c_wmles_visc.resolution.feature_cells == Int32(8)
        @test c_wmles_visc.resolution.wake_decay == 0.015
        @test c_wmles_visc.resolution.sgs_model == true
        @test c_wmles_visc.resolution.max_cells == Int64(3_000_000)
        @test c_wmles_visc.turbulence isa WALESGSModel
        @test c_wmles_visc.wall_bc isa AlgebraicWMLESWallBC
        @test c_wmles_visc.active_set.config.eps_grow == 1.0e-3
        @test c_wmles_visc.active_set.config.growth_rate == 0.12

        c_wmles_inviscid = parse_case_toml("""
        [fluid]
        mu = 0.0

        [resolution]
        preset = "wmles"
        """)
        @test c_wmles_inviscid.wall_bc isa SlipAdiabaticWallBC
        @test c_wmles_inviscid.turbulence isa WALESGSModel

        c_dns_visc = parse_case_toml("""
        [fluid]
        mu = 1.0e-4

        [resolution]
        preset = "dns"
        """)
        @test c_dns_visc.resolution isa ResolutionConfig
        @test c_dns_visc.resolution.base_flow_tol == 1.0e-4
        @test c_dns_visc.resolution.wall_model == false
        @test c_dns_visc.resolution.bl_cells == Int32(32)
        @test c_dns_visc.resolution.shock_capturing == false
        @test c_dns_visc.resolution.feature_cells == Int32(16)
        @test c_dns_visc.resolution.wake_decay == 0.0
        @test c_dns_visc.resolution.sgs_model == false
        @test c_dns_visc.resolution.max_cells == Int64(3_000_000)
        @test c_dns_visc.turbulence isa NoTurbulenceModel
        @test c_dns_visc.wall_bc isa NoSlipAdiabaticWallBC
        @test c_dns_visc.active_set.config.eps_grow == 1.0e-4

        c_override = parse_case_toml("""
        [fluid]
        mu = 2.0e-4

        [wall]
        type = "slip"

        [turbulence]
        model = "none"

        [active_set]
        h0 = 0.04
        growth_rate = 0.28
        eps_grow = 2.5e-3

        [resolution]
        preset = "wmles"
        base_flow_tol = 5.0e-4
        wall_model = false
        bl_cells = 20
        shock_capturing = false
        feature_cells = 10
        wake_decay = 0.015
        sgs_model = true
        max_cells = 120000
        h_min = 0.005
        h_max = 0.5
        """)
        @test c_override.resolution.base_flow_tol == 5.0e-4
        @test c_override.resolution.wall_model == false
        @test c_override.resolution.bl_cells == Int32(20)
        @test c_override.resolution.shock_capturing == false
        @test c_override.resolution.feature_cells == Int32(10)
        @test c_override.resolution.wake_decay == 0.015
        @test c_override.resolution.sgs_model == true
        @test c_override.resolution.max_cells == Int64(120_000)
        @test c_override.resolution.h_min == 0.005
        @test c_override.resolution.h_max == 0.5
        @test c_override.wall_bc isa SlipAdiabaticWallBC
        @test c_override.turbulence isa NoTurbulenceModel
        @test c_override.active_set.config.growth_rate == 0.28
        @test c_override.active_set.config.eps_grow == 2.5e-3

        backends = Any[CPU()]
        if CUDA.functional()
            CUDA.allowscalar(false)
            push!(backends, CUDABackend())
        end
        for backend in backends
            deck_res_active = """
            [simulation]
            name = "phase5_resolution_active"
            max_steps = 3
            cfl = 0.35
            max_planes = 64
            max_vertices = 256

            [fluid]
            gamma = 1.4
            R_gas = 1.0
            mu = 0.0

            [ambient]
            rho = 1.0
            p = 1.0
            mach = 2.0

            [domain]
            type = "unbounded_slab"
            zmin = 0.0
            zmax = 0.06
            z_tag = "periodic"

            [[bodies]]
            name = "cyl"
            type = "cylinder"
            center = [0.0, 0.0, 0.03]
            axis = [0.0, 0.0, 1.0]
            radius = 0.16
            motion = "static"
            wall_bc = "slip"

            [active_set]
            enabled = true
            h0 = 0.06
            h_max = 0.25
            collar_layers = 3
            adapt_every = 1

            [resolution]
            preset = "wmles"
            base_flow_tol = 1.0e-3
            feature_cells = 6
            wake_decay = 0.03
            sgs_model = false
            max_cells = 220
            h_min = 0.02
            h_max = 0.25

            [solver]
            scheme = "imex"
            pcg_rtol = 1.0e-8
            pcg_max_iters = 200

            [output]
            log_every = 0
            """
            res_act = run_simulation!(parse_case_toml(deck_res_active); backend = backend, verbose = false)
            @test res_act.steps_completed == 3
            @test res_act.n_cells <= 220
            @test res_act.budget_scale >= 1.0
            @test isfinite(res_act.peak_pressure) && res_act.peak_pressure > 1.0

            deck_res_bounded = """
            [simulation]
            name = "phase5_resolution_bounded"
            max_steps = 2
            cfl = 0.35

            [fluid]
            gamma = 1.4
            R_gas = 1.0
            mu = 1.0e-3

            [ambient]
            rho = 1.0
            p = 1.0
            u = 0.1

            [ambient.perturbation]
            type = "gaussian_pressure"
            center = [0.5, 0.5, 0.5]
            radius = 0.2
            amplitude = 0.25

            [domain]
            type = "periodic_box"
            xmin = 0.0
            xmax = 1.0
            ymin = 0.0
            ymax = 1.0
            zmin = 0.0
            zmax = 1.0

            [domain.mesh]
            nx = 4
            ny = 4
            nz = 4
            jitter = 0.1
            seed = 11

            [active_set]
            enabled = false

            [resolution]
            preset = "wmles"
            max_cells = 20

            [solver]
            scheme = "explicit"

            [output]
            log_every = 0
            """
            res_bnd = run_simulation!(parse_case_toml(deck_res_bounded); backend = backend, verbose = false)
            @test res_bnd.steps_completed == 2
            @test res_bnd.n_cells == 64
            @test res_bnd.budget_scale > 1.0
        end
    end

    @testset "Shipped Example Decks Validate Cleanly" begin
        repo_root = normpath(joinpath(@__DIR__, "..", ".."))
        for fname in (
            "supersonic_sphere_unbounded.toml",
            "turbulent_channel_wmles.toml",
            "capsule_6dof_unbounded.toml",
        )
            c = load_case_toml(joinpath(repo_root, "examples", fname))
            @test c isa SimulationCase
            @test c.max_steps > 0
        end
    end
end
