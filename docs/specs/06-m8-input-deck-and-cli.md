# 06 — M8 Specification: Optional TOML Input Deck, High-Level Case Driver & CLI

Final milestone specification for `typhoon`, providing an optional standard-library `TOML` input deck, a composable pure-Julia `SimulationCase` / `run_simulation!` case driver, and a `./scripts/typhoon run <case.toml>` CLI entrypoint without compromising the lower-level programmatic Julia API.

## 1. Design Principles
- **Pure Julia stdlib only:** Uses Julia's built-in `TOML` standard library (`Project.toml` `[deps]`) with zero third-party parser dependencies.
- **Optional & lossless:** Power users can still construct `SimulationCase` directly in Julia or call low-level kernels directly; TOML files deserialize cleanly into `SimulationCase` and validate strictly before allocating device memory.
- **Strict schema validation:** Unknown top-level sections, unknown section keys, invalid enum strings, out-of-range parameters, and inconsistent domain/body/solver combinations fail fast with descriptive `ArgumentError` messages.
- **Backend & MPI portable:** The same TOML deck runs unchanged on `CPU()`, `CUDABackend()` (`CUDA.allowscalar(false)`), and multi-rank `MPI.jl` (for distributed bounded-domain cases) via `[parallel]` or CLI/environment overrides.

## 2. TOML Input Deck Schema

### `[simulation]`
- `name` (`String`, default `"typhoon_case"`): Case identifier used in logs and output filenames.
- `t_end` (`Float64`, default `0.0`): Target physical end time (`>= 0.0`). When `> 0.0`, the driver terminates at `t >= t_end` (clamping the final `dt` to hit `t_end` cleanly) or at `max_steps`, whichever comes first.
- `max_steps` (`Int`, default `100`): Maximum number of time steps (`>= 0`).
- `dt_fixed` (`Float64`, default `0.0`): Positive fixed time step; `0.0` enables dynamic CFL time stepping (`compute_explicit_dt` or `compute_imex_dt`).
- `dt_max` (`Float64`, default `Inf`): Optional upper bound on dynamic time step size.
- `cfl` (`Float64`, default `0.4`): Acoustic CFL number for explicit schemes (`explicit`, `ssprk2`).
- `max_planes` (`Int`, default `64`), `max_vertices` (`Int`, default `192`): Polyhedron clipper capacity budgets.

### `[parallel]`
- `backend` (`String`, default `"auto"`): `"auto"`, `"cpu"`, or `"cuda"`.
- `use_mpi` (`Bool`, default `false`): Enables `MPI.jl` distributed execution when running under `mpiexec` (or when an `MPI.Comm` is passed to `run_simulation!`).

### `[fluid]`
- `gamma` (`Float64`, default `1.4`), `R_gas` (`Float64`, default `287.058`), `mu` (`Float64`, default `0.0`), `Pr` (`Float64`, default `0.72`). Maps directly to `IdealGasEOS`.

### `[ambient]`
- `rho` (`Float64`, default `1.0`), `p` (`Float64`, default `1.0`).
- Free-stream velocity specified either directly via `u`, `v`, `w` (default `0.0`) OR via `mach` (`>= 0.0`) with optional `alpha_deg` (xy pitch angle, default `0.0`) and `beta_deg` (xz sideslip angle, default `0.0`). Specifying `mach` simultaneously with explicit `u`/`v`/`w` is rejected as ambiguous.
- `open_bc` (`String`, default `"uniform"`): `"uniform"` (`UniformOpenBC`) or `"zero_gradient"` (`ZeroGradientOpenBC`).
- Optional `[ambient.perturbation]`:
  - `type` (`String`, default `"none"`): `"none"`, `"gaussian_pressure"`, `"taylor_green"`, or `"channel_poiseuille"`.
  - Parameters by type:
    - `"gaussian_pressure"`: `center = [x, y, z]`, `radius`, `amplitude`, optional `rho_amplitude`.
    - `"taylor_green"`: `u0`, `L` (wavelength scale, default `1.0`).
    - `"channel_poiseuille"`: `u_bulk`, `perturbation_amp` (default `0.0`).

### `[domain]`
- `type` (`String`, default `"unbounded"`):
  - `"unbounded"` -> `unbounded_domain`
  - `"unbounded_slab"` -> `unbounded_slab_domain(zmin, zmax; z_tag)`
  - `"unbounded_channel"` -> `unbounded_channel_domain(ymin, ymax, zmin, zmax; y_tag, z_tag)`
  - `"box"` -> `DomainBounds(xmin, xmax, ymin, ymax, zmin, zmax; tag_xmin, ..., tag_zmax)`
  - `"periodic_box"` -> `periodic_box_domain`
  - `"closed_box"` -> `closed_box_domain`
  - `"extruded_slab"` -> `extruded_slab_domain`
  - `"duct"` -> `duct_domain`
- Boundary tag strings: `"solid_wall"`, `"periodic"`, `"open"`.
- Optional `[[domain.extra_portals]]`: `point = [px, py, pz]`, `normal = [nx, ny, nz]`, `tag = "solid_wall" | "open"`.
- Optional `[domain.mesh]` (for bounded domains when `active_set.enabled == false`):
  - `nx`, `ny`, `nz` (`Int`, lattice counts), `jitter` (`Float64`, default `0.0`), `seed` (`Int`, default `42`), `lloyd_sweeps` (`Int`, default `0`), `mesh_motion` (`"static" | "lagrangian" | "body_blended"`).

### `[wall]` (default wall BC for domain solid-wall faces)
- `type` (`String`, default `"slip"`): `"slip"`, `"noslip_adiabatic"`, `"noslip_isothermal"`, or `"wmles"`.
- `velocity` (`[ux, uy, uz]`, default `[0.0, 0.0, 0.0]`), `is_isothermal` (`Bool`, default `false`), `wall_temperature` (`Float64`, required `> 0` when isothermal), `kappa_vk` (`0.41`), `B_log` (`5.2`), `Pr_t` (`0.85`).

### `[[bodies]]` (zero, one, or multiple rigid/static bodies)
- `name` (`String`, optional).
- `type` (`String`): `"sphere"`, `"cylinder"`, `"cylinder_duct"`, `"capsule"`, `"stadium"`, or `"plane"`.
- Geometry keys by type:
  - `"sphere"`: `center`, `radius`.
  - `"cylinder"` / `"cylinder_duct"`: `center`, `axis`, `radius`.
  - `"capsule"` / `"stadium"`: `center`, `half_length`, `radius`, plus optional `pitch_deg`, `axis_angle = [ax, ay, az, deg]`, or `quat = [w, x, y, z]`.
  - `"plane"`: `point`, `normal`.
- `motion` (`String`, default `"static"`): `"static"`, `"prescribed"`, or `"6dof"`.
  - `"prescribed"`: `velocity = [vx, vy, vz]`, optional `omega_body = [wx, wy, wz]`.
  - `"6dof"`: `mass`, `inertia_body = [Ix, Iy, Iz]`, `velocity`, `omega_body`, `gravity`, `lock_translation`, `lock_rotation`.
- Optional `wall_bc` (`String` or sub-table): `"slip"`, `"noslip_adiabatic"`, `"noslip_isothermal"`, or `"wmles"` (with optional `wall_temperature`, `is_isothermal`, `kappa_vk`, `B_log`, `Pr_t`).

### `[active_set]`
- `enabled` (`Bool`): defaults to `true` when `domain` has any unbounded axis, `false` otherwise.
- Maps directly to every `ActiveSetConfig` knob (`h0`, `growth_rate`, `h_max`, `collar_layers`, `guard_hops`, `prune_deadband_hops`, `eps_grow`, `eps_prune`, `prune_hyst_steps`, `ambient_clip_factor`, `ambient_clear_factor`, `dedup_factor`, `sliver_min_factor`, `far_coarsen_factor`, `max_wake_distance`, `lloyd_sweeps`, `lloyd_beta`).
- Lifecycle controls: `adapt_every` (`Int`, default `1`), `enable_spawn`, `enable_prune`, `enable_sliver_cull`, `enable_body_refine`, `enable_far_coarsen`, `mesh_motion` (`"auto" | "static" | "lagrangian" | "body_blended"`), `body_blend_radius` (`Float64`, default `0.0` -> `3 * collar_radius`), `bootstrap_region_center`, `bootstrap_region_radius`, `L_ref`, `U_ref`.

### `[solver]`
- `scheme` (`String`, default `"imex"`): `"explicit"`, `"ssprk2"`, `"imex"`, or `"imex_rk2"`.
- `limiter` (`String`, default `"barth_jespersen"`): `"first_order"`, `"barth_jespersen"`, `"venkatakrishnan"`, `"unlimited"`.
- `venkatakrishnan_k` (`Float64`, default `5.0`), `ma_limit` (`Float64`, default `0.3`).
- IMEX knobs: `cfl_stiff_lo`, `cfl_stiff_hi`, `sigma_p_lo`, `sigma_p_hi`, `eps_omega`, `shock_dilation_rings`, `picard_iters`, `pcg_rtol`, `pcg_atol`, `pcg_max_iters`, `cfl_conv`, `cfl_exp`.

### `[turbulence]`
- `model` (`String`, default `"none"`): `"none"` or `"wale"`.
- `Cw` (`0.325`), `Pr_t` (`0.85`), `eps_wale` (`1.0e-30`).
- `wmles_T_filter` (`Float64`, default `0.0`): cell-local Yang exponential temporal filter timescale.
- `body_force` (`[fx, fy, fz]`, default `[0.0, 0.0, 0.0]`): volumetric momentum source applied via `apply_volumetric_body_force!`.

### `[output]`
- `directory` (`String`, default `"outputs"`).
- `prefix` (`String`, default `""` -> `simulation.name`).
- `vtkhdf_every` (`Int`, default `0`).
- `write_final_vtkhdf` (`Bool`, default `false`).
- `log_every` (`Int`, default `10`).
- `include_mu_t` (`Bool`, default `true`).

## 3. High-Level Julia Driver & CLI
- **Core module file:** `src/io/case_deck.jl`, exported from `src/Typhoon.jl`:
  - `BodySpec`, `MeshInitSpec`, `PerturbationSpec`, `ActiveSetRunSpec`, `OutputSpec`, `SimulationCase`, `SimulationResult`
  - `parse_case_toml(toml_str::AbstractString) -> SimulationCase`
  - `load_case_toml(path::AbstractString) -> SimulationCase`
  - `run_simulation!(case::SimulationCase; backend=nothing, comm=nothing, verbose=true) -> SimulationResult`
- **CLI Entrypoint:** `scripts/run_case.jl` invoked via:
  - `./scripts/typhoon run <case.toml> [--max-steps N] [--t-end T] [--backend auto|cpu|cuda] [--output-dir DIR]`
  - `./scripts/typhoon run-mpi <np> <case.toml> [args...]`
  - `make run CASE=examples/supersonic_sphere_unbounded.toml`
- **Example Decks (`examples/`):**
  1. `examples/supersonic_sphere_unbounded.toml`: Zero-outer-box 3D Mach 2.0 sphere with active-set resolution & wake-truncation knobs and IMEX solver.
  2. `examples/turbulent_channel_wmles.toml`: Coarse-wall 3D turbulent channel flow with WALE SGS, Spalding algebraic WMLES, volumetric pressure-gradient forcing, and IMEX.
  3. `examples/capsule_6dof_unbounded.toml`: Zero-outer-box 3D freely pitching 6-DOF capsule in supersonic flow with WALE + WMLES + IMEX.

## 4. Verification Exit Criteria
- **Unit tests (`test/unit/test_m8_case_deck.jl`, CPU + CUDA with `CUDA.allowscalar(false)`):**
  - Default parsing, full-section parsing (`[simulation]`, `[parallel]`, `[fluid]`, `[ambient]`, `[domain]`, `[wall]`, `[[bodies]]`, `[active_set]`, `[solver]`, `[turbulence]`, `[output]`), Mach + angle velocity derivation, all domain/body/limiter/wall-BC/turbulence variants.
  - Strict schema rejection tests: unknown top-level section, unknown key in section, conflicting `mach` + `u`, invalid enum names, invalid numeric bounds, invalid body dimensions.
  - Loading and validating every shipped example deck under `examples/`.
- **Credibility / end-to-end driver tests (`test/credibility/test_case_driver.jl`, CPU + CUDA with `CUDA.allowscalar(false)`):**
  - End-to-end `run_simulation!` on bounded moving/static explicit & IMEX cases verifying exact `< 1e-12` free-stream & conservation and VTKHDF readback.
  - End-to-end `run_simulation!` on unbounded active-set Mach 2.0 sphere verifying bow-shock pressure rise, bounded active-set growth, and VTKHDF output.
  - End-to-end `run_simulation!` on unbounded 6-DOF pitching capsule with WALE + WMLES verifying `< 1e-11` GCL, non-zero aerodynamic torque & pitch response, and finite positive `mu_t`.
  - End-to-end `run_simulation!` on coarse-wall WALE + WMLES turbulent channel verifying finite shear & conservation.
  - CLI smoke test: `./scripts/typhoon run examples/supersonic_sphere_unbounded.toml --max-steps 3`.
