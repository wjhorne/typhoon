using CUDA
using KernelAbstractions
using LinearAlgebra
using Printf
using Typhoon

CUDA.functional() || error("Deep GPU profiler requires a functional CUDA GPU.")
CUDA.allowscalar(false)
const BACKEND = CUDABackend()

function run_cuda_profile(f::Function)
    CUDA.synchronize()
    res = CUDA.@profile begin
        out = f()
        CUDA.synchronize()
        out
    end
    show(IOContext(stdout, :displaysize => (80, 140)), MIME("text/plain"), res)
    println()
    flush(stdout)
    return res
end

function timed_sync(f::Function)
    CUDA.synchronize()
    t0 = time_ns()
    out = f()
    CUDA.synchronize()
    ms = (time_ns() - t0) / 1.0e6
    return ms, out
end

function timed_sync_avg(f::Function, n_reps::Int)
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

function blade_orientation_quat(azimuth::Float64, pitch::Float64)
    permute_axes = quat_from_axis_angle(1.0, 1.0, 1.0, 2.0 * pi / 3.0)
    pitch_about_span = quat_from_axis_angle(0.0, 1.0, 0.0, -pitch)
    spin = quat_from_axis_angle(1.0, 0.0, 0.0, azimuth)
    return quat_normalize(quat_mul(spin, quat_mul(pitch_about_span, permute_axes)))
end

Base.@kwdef struct ProfRotorGeometry
    n_blades::Int = 3
    hub_radius::Float64 = 0.16
    root_radius::Float64 = 0.16
    tip_radius::Float64 = 1.0
    chord_half_width::Float64 = 0.075
    half_thickness::Float64 = 0.018
    pitch::Float64 = deg2rad(15.5)
end

function build_rotor_sdf(g::ProfRotorGeometry, azimuth::Float64)
    span_half = 0.5 * (g.tip_radius - g.half_thickness - g.root_radius)
    r_center = g.root_radius + span_half
    blade(a) = RigidBodySDF(
        RoundedPlateObstacleSDF(span_half, g.chord_half_width, g.half_thickness),
        0.0, r_center * cos(a), r_center * sin(a),
        blade_orientation_quat(a, g.pitch),
    )
    hub = SphereObstacleSDF(0.0, 0.0, 0.0, g.hub_radius)
    da = 2.0 * pi / g.n_blades
    return CompositeSDF(hub, blade(azimuth), blade(azimuth + da), blade(azimuth + 2.0 * da))
end

@inline function smoothstep_f64(t::Float64)
    x = clamp(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)
end

@kernel function compute_rotor_mesh_velocity_kernel!(
    vx, vy, vz,
    @Const(gx), @Const(gy), @Const(gz),
    @Const(u), @Const(v), @Const(w),
    @Const(lloyd_dx), @Const(lloyd_dy), @Const(lloyd_dz),
    @Const(cell_h),
    u_inf::Float64,
    omega::Float64,
    dt::Float64,
    r_inner::Float64,
    r_outer::Float64,
    a_inner::Float64,
    a_outer::Float64,
    lloyd_gain::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        ax = gx[i]
        ry = gy[i]
        rz = gz[i]
        r = sqrt(ry * ry + rz * rz)
        wr = 1.0 - smoothstep_f64((r - r_inner) / max(r_outer - r_inner, 1.0e-6))
        wa = 1.0 - smoothstep_f64((abs(ax) - a_inner) / max(a_outer - a_inner, 1.0e-6))
        alpha_rigid = wr * wa

        inv_dt = 1.0 / dt
        dtheta = omega * dt
        c_m1 = cos(dtheta) - 1.0
        s_th = sin(dtheta)
        vx_rig = 0.0
        vy_rig = (c_m1 * ry - s_th * rz) * inv_dt
        vz_rig = (s_th * ry + c_m1 * rz) * inv_dt

        if alpha_rigid >= 1.0 - 1.0e-12
            vx[i] = vx_rig
            vy[i] = vy_rig
            vz[i] = vz_rig
        else
            drift_x = lloyd_gain * lloyd_dx[i]
            drift_y = lloyd_gain * lloyd_dy[i]
            drift_z = lloyd_gain * lloyd_dz[i]
            drift_mag = sqrt(drift_x * drift_x + drift_y * drift_y + drift_z * drift_z)
            drift_cap = 0.18 * cell_h[i]
            if drift_mag > drift_cap && drift_mag > 1.0e-30
                sc = drift_cap / drift_mag
                drift_x *= sc; drift_y *= sc; drift_z *= sc
            end
            vx_out = (u[i] - u_inf) + drift_x * inv_dt
            vy_out = v[i] + drift_y * inv_dt
            vz_out = w[i] + drift_z * inv_dt
            w_out = 1.0 - alpha_rigid
            vx[i] = alpha_rigid * vx_rig + w_out * vx_out
            vy[i] = alpha_rigid * vy_rig + w_out * vy_out
            vz[i] = alpha_rigid * vz_rig + w_out * vz_out
        end
    end
end

function profile_lbvh_substeps(px, py, pz, domain::AbstractDomain, n_fluid::Integer, n_fluid_and_wall::Integer)
    n_points = length(px)
    t_bbox, (xmin, xmax, ymin, ymax, zmin, zmax) = timed_sync() do
        (Float64(minimum(px)), Float64(maximum(px)),
         Float64(minimum(py)), Float64(maximum(py)),
         Float64(minimum(pz)), Float64(maximum(pz)))
    end
    lx = max(xmax - xmin, 1.0e-12)
    ly = max(ymax - ymin, 1.0e-12)
    lz = max(zmax - zmin, 1.0e-12)

    morton_keys = allocate_device(BACKEND, UInt64, n_points)
    t_morton, _ = timed_sync() do
        Typhoon.compute_morton_keys_bounds!(morton_keys, px, py, pz, xmin, ymin, zmin, lx, ly, lz)
    end
    t_sort, perm_raw = timed_sync() do
        sortperm(morton_keys)
    end
    sorted_indices = allocate_device(BACKEND, Int32, n_points)
    inv_leaf = allocate_device(BACKEND, Int32, n_points)
    sorted_keys = allocate_device(BACKEND, UInt64, n_points)
    sorted_x = allocate_device(BACKEND, Float64, n_points)
    sorted_y = allocate_device(BACKEND, Float64, n_points)
    sorted_z = allocate_device(BACKEND, Float64, n_points)
    t_gather, _ = timed_sync() do
        Typhoon.gather_lbvh_sorted_sites_kernel!(BACKEND)(
            sorted_indices, inv_leaf, sorted_keys, sorted_x, sorted_y, sorted_z,
            morton_keys, px, py, pz, perm_raw; ndrange = n_points,
        )
    end
    free_device_array!(morton_keys); free_device_array!(perm_raw)

    n_internal = n_points - 1
    left_child = allocate_device(BACKEND, Int32, n_internal)
    right_child = allocate_device(BACKEND, Int32, n_internal)
    parent = allocate_device(BACKEND, Int32, n_internal)
    leaf_parent = allocate_device(BACKEND, Int32, n_points)
    t_radix, _ = timed_sync() do
        Typhoon.build_lbvh_radix_tree_kernel!(BACKEND)(
            left_child, right_child, parent, leaf_parent, sorted_keys, Int32(n_points);
            ndrange = n_internal,
        )
    end
    free_device_array!(sorted_keys)

    bbox_xmin = allocate_device(BACKEND, Float64, n_internal)
    bbox_xmax = allocate_device(BACKEND, Float64, n_internal)
    bbox_ymin = allocate_device(BACKEND, Float64, n_internal)
    bbox_ymax = allocate_device(BACKEND, Float64, n_internal)
    bbox_zmin = allocate_device(BACKEND, Float64, n_internal)
    bbox_zmax = allocate_device(BACKEND, Float64, n_internal)
    node_mask = allocate_device(BACKEND, UInt8, n_internal)
    t_aabb, _ = timed_sync() do
        Typhoon.propagate_lbvh_aabbs!(
            BACKEND, bbox_xmin, bbox_xmax, bbox_ymin, bbox_ymax, bbox_zmin, bbox_zmax,
            node_mask, left_child, right_child, parent, leaf_parent,
            sorted_indices, sorted_x, sorted_y, sorted_z,
            Int32(n_points), Int32(n_internal),
            Int32(n_fluid), Int32(n_fluid_and_wall),
        )
    end
    for arr in (sorted_indices, inv_leaf, sorted_x, sorted_y, sorted_z,
                left_child, right_child, parent, leaf_parent,
                bbox_xmin, bbox_xmax, bbox_ymin, bbox_ymax, bbox_zmin, bbox_zmax, node_mask)
        free_device_array!(arr)
    end
    return (; t_bbox, t_morton, t_sort, t_gather, t_radix, t_aabb,
              total = t_bbox + t_morton + t_sort + t_gather + t_radix + t_aabb)
end

function profile_compact_voronoi_substeps(gen_x, gen_y, gen_z, domain, sdf, amb_x, amb_y, amb_z, mirror_band, init_radius; extract_graph::Bool = true)
    nb = length(gen_x)
    t_prep, prep = timed_sync() do
        Typhoon.prepare_voronoi_sites_and_index(
            BACKEND, gen_x, gen_y, gen_z, domain;
            sdf = sdf, mirror_band = mirror_band,
            ambient_x = amb_x, ambient_y = amb_y, ambient_z = amb_z,
            init_radius = init_radius, spatial_index = :lbvh,
        )
    end
    lbvh_sub = profile_lbvh_substeps(prep.all_x, prep.all_y, prep.all_z, domain, prep.n_fluid, prep.n_fluid_and_wall)

    rt = Typhoon.ensure_kokkos_initialized!()
    stream_ptr = Typhoon.active_cuda_stream_ptr(BACKEND)
    vol = zeros_device(BACKEND, Float64, nb)
    cx = zeros_device(BACKEND, Float64, nb)
    cy = zeros_device(BACKEND, Float64, nb)
    cz = zeros_device(BACKEND, Float64, nb)
    cscale = zeros_device(BACKEND, Float64, nb)
    rmax2 = zeros_device(BACKEND, Float64, nb)
    status = zeros_device(BACKEND, Int32, nb)
    geom_bufs = Typhoon.prepare_kokkos_geometry_buffers(BACKEND, domain, sdf)
    dom_desc = Ref(Typhoon.make_kokkos_domain_desc(domain, prep.r_init, prep.band, geom_bufs))
    lbvh = prep.index::Typhoon.MortonLBVH
    lbvh_view = Ref(Typhoon.make_kokkos_lbvh_view(
        prep.all_x, prep.all_y, prep.all_z, lbvh, prep.n_fluid, prep.n_fluid_and_wall,
    ))

    if !extract_graph
        out_desc = Ref(Typhoon.KokkosCompactOut(
            Int32(nb), Int32(0), Int32(nb), Int32(64), Int32(128), Int32(0), Int64(0),
            Typhoon.raw_buffer_ptr(status), Typhoon.raw_buffer_ptr(vol),
            Typhoon.raw_buffer_ptr(cx), Typhoon.raw_buffer_ptr(cy), Typhoon.raw_buffer_ptr(cz),
            Typhoon.raw_buffer_ptr(cscale), Typhoon.raw_buffer_ptr(rmax2),
            C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL,
            C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL,
        ))
        t_kokkos, _ = timed_sync() do
            GC.@preserve prep lbvh geom_bufs dom_desc lbvh_view out_desc status vol cx cy cz cscale rmax2 begin
                ccall(rt.sym_clip_compact, Int32,
                    (Int32, Ptr{Cvoid}, Ref{Typhoon.KokkosLBVHView}, Ref{Typhoon.KokkosDomainDesc}, Ref{Typhoon.KokkosCompactOut}),
                    Int32(1), stream_ptr, lbvh_view, dom_desc, out_desc)
            end
        end
        t_status, _ = timed_sync() do
            Typhoon.check_voronoi_status_codes(status, "profile")
        end
        for a in (vol, cx, cy, cz, cscale, rmax2, status); free_device_array!(a); end
        geom_bufs.portals_dev !== nothing && free_device_array!(geom_bufs.portals_dev)
        geom_bufs.sdf_dev !== nothing && free_device_array!(geom_bufs.sdf_dev)
        Typhoon.free_voronoi_search_index!(prep.index)
        if prep.owned_all_sites
            free_device_array!(prep.all_x); free_device_array!(prep.all_y); free_device_array!(prep.all_z)
        end
        return (; t_prep, lbvh_sub, t_kokkos, t_status, n_total_sites = length(prep.all_x))
    end

    face_cap = Int64(nb) * Int64(10)
    face_cursor = zeros_device(BACKEND, Int64, 1)
    cell_face_raw_base = zeros_device(BACKEND, Int64, nb)
    cell_face_count = zeros_device(BACKEND, Int32, nb)
    t_alloc_raw, raw_bufs = timed_sync() do
        (allocate_device(BACKEND, Int32, Int(face_cap)),
         allocate_device(BACKEND, Int32, Int(face_cap)),
         allocate_device(BACKEND, Int32, Int(face_cap)),
         allocate_device(BACKEND, UInt8, Int(face_cap)),
         allocate_device(BACKEND, Float64, Int(face_cap)),
         allocate_device(BACKEND, Float64, Int(face_cap)),
         allocate_device(BACKEND, Float64, Int(face_cap)),
         allocate_device(BACKEND, Float64, Int(face_cap)),
         allocate_device(BACKEND, Float64, Int(face_cap)),
         allocate_device(BACKEND, Float64, Int(face_cap)),
         allocate_device(BACKEND, Float64, Int(face_cap)),
         allocate_device(BACKEND, Float64, Int(face_cap)),
         allocate_device(BACKEND, Int32, Int(face_cap)))
    end
    (raw_owner, raw_neighbor, raw_owner_plane, raw_tag,
     raw_area, raw_nx, raw_ny, raw_nz, raw_cx, raw_cy, raw_cz, raw_plane_d, raw_inc_counts) = raw_bufs

    out_desc = Ref(Typhoon.KokkosCompactOut(
        Int32(nb), Int32(0), Int32(nb), Int32(64), Int32(128), Int32(1), face_cap,
        Typhoon.raw_buffer_ptr(status), Typhoon.raw_buffer_ptr(vol),
        Typhoon.raw_buffer_ptr(cx), Typhoon.raw_buffer_ptr(cy), Typhoon.raw_buffer_ptr(cz),
        Typhoon.raw_buffer_ptr(cscale), Typhoon.raw_buffer_ptr(rmax2),
        Typhoon.raw_buffer_ptr(face_cursor),
        Typhoon.raw_buffer_ptr(raw_owner), Typhoon.raw_buffer_ptr(raw_neighbor),
        Typhoon.raw_buffer_ptr(raw_owner_plane), Typhoon.raw_buffer_ptr(raw_tag),
        Typhoon.raw_buffer_ptr(raw_area), Typhoon.raw_buffer_ptr(raw_nx),
        Typhoon.raw_buffer_ptr(raw_ny), Typhoon.raw_buffer_ptr(raw_nz),
        Typhoon.raw_buffer_ptr(raw_cx), Typhoon.raw_buffer_ptr(raw_cy), Typhoon.raw_buffer_ptr(raw_cz),
        Typhoon.raw_buffer_ptr(raw_plane_d), Typhoon.raw_buffer_ptr(raw_inc_counts),
        Typhoon.raw_buffer_ptr(cell_face_raw_base), Typhoon.raw_buffer_ptr(cell_face_count),
    ))
    t_kokkos, _ = timed_sync() do
        GC.@preserve prep lbvh geom_bufs dom_desc lbvh_view out_desc status vol cx cy cz cscale rmax2 face_cursor cell_face_raw_base cell_face_count raw_owner raw_neighbor raw_owner_plane raw_tag raw_area raw_nx raw_ny raw_nz raw_cx raw_cy raw_cz raw_plane_d raw_inc_counts begin
            ccall(rt.sym_clip_compact, Int32,
                (Int32, Ptr{Cvoid}, Ref{Typhoon.KokkosLBVHView}, Ref{Typhoon.KokkosDomainDesc}, Ref{Typhoon.KokkosCompactOut}),
                Int32(1), stream_ptr, lbvh_view, dom_desc, out_desc)
        end
    end
    t_status, total_faces = timed_sync() do
        Typhoon.check_voronoi_status_codes(status, "profile")
        Int(Array(face_cursor)[1])
    end

    t_reorder, (face_owner, face_neighbor, face_owner_plane, face_tag, face_area, face_nx, face_ny, face_nz, face_cx, face_cy, face_cz, face_plane_d, face_inc_counts) = timed_sync() do
        cell_det_end = cumsum(Int64.(cell_face_count))
        fo = allocate_device(BACKEND, Int32, total_faces)
        fn = allocate_device(BACKEND, Int32, total_faces)
        fp = allocate_device(BACKEND, Int32, total_faces)
        ft = allocate_device(BACKEND, UInt8, total_faces)
        fa = allocate_device(BACKEND, Float64, total_faces)
        fnx = allocate_device(BACKEND, Float64, total_faces)
        fny = allocate_device(BACKEND, Float64, total_faces)
        fnz = allocate_device(BACKEND, Float64, total_faces)
        fcx = allocate_device(BACKEND, Float64, total_faces)
        fcy = allocate_device(BACKEND, Float64, total_faces)
        fcz = allocate_device(BACKEND, Float64, total_faces)
        fpd = allocate_device(BACKEND, Float64, total_faces)
        fic = allocate_device(BACKEND, Int32, total_faces)
        Typhoon.reorder_compact_faces_kernel!(BACKEND, 256)(
            fo, fn, fp, ft, fa, fnx, fny, fnz, fcx, fcy, fcz, fpd, fic,
            raw_owner, raw_neighbor, raw_owner_plane, raw_tag,
            raw_area, raw_nx, raw_ny, raw_nz, raw_cx, raw_cy, raw_cz, raw_plane_d, raw_inc_counts,
            cell_face_raw_base, cell_face_count, cell_det_end; ndrange = nb,
        )
        free_device_array!(cell_det_end)
        (fo, fn, fp, ft, fa, fnx, fny, fnz, fcx, fcy, fcz, fpd, fic)
    end
    for a in raw_bufs; free_device_array!(a); end
    free_device_array!(cell_face_raw_base); free_device_array!(cell_face_count)
    free_device_array!(status); free_device_array!(face_cursor)

    t_inc_scan, (face_inc_ends, n_inc) = timed_sync() do
        ends = cumsum(face_inc_counts)
        (ends, Int(sum(face_inc_counts)))
    end

    inc_cell = allocate_device(BACKEND, Int32, n_inc)
    inc_face_id = allocate_device(BACKEND, Int32, n_inc)
    inc_sign = allocate_device(BACKEND, Int8, n_inc)
    t_inc_scatter, _ = timed_sync() do
        Typhoon.scatter_incidences_kernel!(BACKEND)(
            inc_cell, inc_face_id, inc_sign, face_owner, face_neighbor, face_inc_counts, face_inc_ends;
            ndrange = total_faces,
        )
    end
    t_inc_sort, perm = timed_sync() do
        sortperm(inc_cell)
    end
    sorted_cells = allocate_device(BACKEND, Int32, n_inc)
    cell_face_ids = allocate_device(BACKEND, Int32, n_inc)
    cell_face_sign = allocate_device(BACKEND, Int8, n_inc)
    t_inc_gather, _ = timed_sync() do
        Typhoon.gather_incidences_kernel!(BACKEND)(
            cell_face_ids, cell_face_sign, sorted_cells, inc_cell, inc_face_id, inc_sign, perm;
            ndrange = n_inc,
        )
    end
    t_csr_offsets, _ = timed_sync() do
        cell_start = allocate_device(BACKEND, Int32, nb)
        cell_end = allocate_device(BACKEND, Int32, nb)
        Typhoon.init_empty_ranges_kernel!(BACKEND)(cell_start, cell_end; ndrange = nb)
        Typhoon.fill_bucket_ranges_kernel!(BACKEND)(cell_start, cell_end, sorted_cells, Int32(n_inc); ndrange = n_inc)
        cell_counts = allocate_device(BACKEND, Int32, nb)
        Typhoon.range_lengths_kernel!(BACKEND)(cell_counts, cell_start, cell_end; ndrange = nb)
        cell_ends = cumsum(cell_counts)
        cell_face_offsets = allocate_device(BACKEND, Int32, nb + 1)
        Typhoon.ends_to_csr_offsets_kernel!(BACKEND)(cell_face_offsets, cell_ends; ndrange = nb + 1)
        for a in (cell_start, cell_end, cell_counts, cell_ends, cell_face_offsets); free_device_array!(a); end
    end
    t_tag_counts, _ = timed_sync() do
        (Int32(count(==(Typhoon.FACE_INTERIOR), face_tag)),
         Int32(count(==(Typhoon.FACE_PERIODIC), face_tag)),
         Int32(count(==(Typhoon.FACE_SOLID_WALL), face_tag)),
         Int32(count(==(Typhoon.FACE_OPEN), face_tag)))
    end

    for a in (vol, cx, cy, cz, cscale, rmax2,
              face_owner, face_neighbor, face_owner_plane, face_tag,
              face_area, face_nx, face_ny, face_nz, face_cx, face_cy, face_cz, face_plane_d,
              face_inc_counts, face_inc_ends, inc_cell, inc_face_id, inc_sign, perm,
              sorted_cells, cell_face_ids, cell_face_sign)
        free_device_array!(a)
    end
    geom_bufs.portals_dev !== nothing && free_device_array!(geom_bufs.portals_dev)
    geom_bufs.sdf_dev !== nothing && free_device_array!(geom_bufs.sdf_dev)
    Typhoon.free_voronoi_search_index!(prep.index)
    if prep.owned_all_sites
        free_device_array!(prep.all_x); free_device_array!(prep.all_y); free_device_array!(prep.all_z)
    end

    return (; t_prep, lbvh_sub, t_alloc_raw, t_kokkos, t_status, t_reorder,
              t_inc_scan, t_inc_scatter, t_inc_sort, t_inc_gather, t_csr_offsets, t_tag_counts,
              total_faces, n_inc, n_total_sites = length(prep.all_x))
end

function copy_active_state(a::ActiveSetState)
    return ActiveSetState(
        copy(a.gen_x), copy(a.gen_y), copy(a.gen_z),
        copy(a.cell_h), copy(a.gen_id), copy(a.quiescent_steps), copy(a.adapt_cooldown),
        a.next_gen_id, copy(a.amb_x), copy(a.amb_y), copy(a.amb_z),
    )
end

function run_workload_rotor()
    println("====================================================================================")
    println("WORKLOAD 1: 3D Transonic WMLES Moving Adaptive Rotor (Device: $(CUDA.name(CUDA.device())))")
    println("====================================================================================")
    domain = unbounded_domain()
    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.2e-6, Pr = 0.72)
    geom = ProfRotorGeometry()
    rho_inf = 1.0; c_inf = 1.0; p_inf = rho_inf * c_inf^2 / eos.gamma
    u_inf = 0.34; omega_max = 0.88; tip_speed = omega_max * geom.tip_radius

    dn_first = parse(Float64, get(ENV, "PROF_DN_FIRST", "0.0060"))
    dt_wall = parse(Float64, get(ENV, "PROF_DT_WALL", "0.0135"))
    h_min = parse(Float64, get(ENV, "PROF_H_MIN", "0.0062"))
    h_max = parse(Float64, get(ENV, "PROF_H_MAX", "0.068"))
    grow_steps = parse(Int, get(ENV, "PROF_GROW_STEPS", "36"))

    res_cfg = ResolutionConfig(
        :wmles;
        base_flow_tol = 1.8e-3, bl_cells = 14, feature_cells = 14,
        wake_decay = 0.004, coarsen_ratio = 0.45,
        max_cells = 600_000, h_min = h_min, h_max = h_max,
    )
    acfg = ActiveSetConfig(
        h0 = h_min, growth_rate = res_cfg.gradation_rate, h_max = h_max,
        collar_layers = 12, guard_hops = Int(res_cfg.guard_hops),
        prune_deadband_hops = 2, eps_grow = res_cfg.base_flow_tol,
        eps_prune = 0.40 * res_cfg.base_flow_tol, prune_hyst_steps = 4,
        far_coarsen_factor = 0.50, max_wake_distance = 4.6, lloyd_sweeps = 1,
    )
    wall_cfg = WallLayerConfig(
        dn_first = dn_first, dt_target = dt_wall, growth_rate = res_cfg.gradation_rate,
        ar_max = 6.0, max_layers = 10, outer_isotropic_layers = 2, blend_layers = 2,
        surface_relax_sweeps = 3, lloyd_sweeps = 2, lloyd_beta = 0.30, seed_domain_walls = false,
    )

    azimuth = 0.0
    sdf0 = build_rotor_sdf(geom, azimuth)
    t_boot, (active, _wall_state) = timed_sync() do
        bootstrap_anisotropic_wall_layers(
            BACKEND, sdf0, domain, wall_cfg;
            active_cfg = acfg,
            search_bounds = (-0.30, 0.30, -1.16, 1.16, -1.16, 1.16),
        )
    end
    n0 = length(active)
    @printf("Bootstrap finished: N0 = %d cells, N_amb = %d in %.1f ms\n", n0, length(active.amb_x), t_boot)

    state = EulerState(BACKEND, n0)
    initialize_uniform_state!(state, eos, rho_inf, u_inf, 0.0, 0.0, p_inf)
    ref = ActiveSetReference(rho_inf, u_inf, 0.0, 0.0, p_inf, eos; L_ref = 2.0 * geom.chord_half_width, U_ref = tip_speed)
    imex_ws = IMEXWorkspace(BACKEND, n0, max(16 * n0, 1))
    prim = PrimitiveState(BACKEND, n0)
    conserved_to_primitive!(prim, state, eos)
    res_field = ResolutionField(BACKEND, n0)
    wmles_filter = WMLESFilterState(BACKEND, n0; T_filter = 0.04)
    initialize_wmles_filter!(wmles_filter, prim)
    lloyd_dx = zeros_device(BACKEND, Float64, n0)
    lloyd_dy = zeros_device(BACKEND, Float64, n0)
    lloyd_dz = zeros_device(BACKEND, Float64, n0)
    vol_start_cached = nothing

    r_inner, r_outer, a_inner, a_outer = 1.18, 1.42, 0.22, 0.36
    dt = 2.0e-3
    t_cur = 0.0
    t_ramp = 0.42
    local last_step_geom, last_wall_bc, last_imex_cfg, last_sdf_start, last_sdf_mid, last_sdf_end, last_omega_mid

    println("Spinning up & growing mesh for $grow_steps steps (adapting every 12 steps)...")
    for s in 1:grow_steps
        ramp_mid = smoothstep_f64((t_cur + 0.5 * dt) / t_ramp)
        omega_mid = omega_max * ramp_mid
        azimuth_end = azimuth + omega_mid * dt
        sdf_start = build_rotor_sdf(geom, azimuth)
        sdf_mid = build_rotor_sdf(geom, azimuth + 0.5 * omega_mid * dt)
        sdf_end = build_rotor_sdf(geom, azimuth_end)
        nc = length(active)
        vel_x = zeros_device(BACKEND, Float64, nc)
        vel_y = zeros_device(BACKEND, Float64, nc)
        vel_z = zeros_device(BACKEND, Float64, nc)
        compute_rotor_mesh_velocity_kernel!(BACKEND)(
            vel_x, vel_y, vel_z, active.gen_x, active.gen_y, active.gen_z,
            prim.u, prim.v, prim.w, lloyd_dx, lloyd_dy, lloyd_dz, active.cell_h,
            u_inf, omega_mid, dt, r_inner, r_outer, a_inner, a_outer, 0.16; ndrange = nc,
        )
        h_max_cur = Float64(maximum(active.cell_h))
        h_min_cur = Float64(minimum(active.cell_h))
        step_geom = build_moving_voronoi_step(
            active.gen_x, active.gen_y, active.gen_z, vel_x, vel_y, vel_z, dt, domain;
            sdf_start = sdf_start, sdf_mid = sdf_mid, sdf_end = sdf_end,
            wall_margin = 0.25 * dn_first,
            mirror_band = min(3.5 * h_max_cur, 5.0 * max(h_min_cur, dn_first)),
            ambient_x = active.amb_x, ambient_y = active.amb_y, ambient_z = active.amb_z,
            init_radius = max(12.0 * h_max_cur, 1.0),
            vol_start_cached = vol_start_cached,
            compute_topology_stats = false,
            pcg_rtol = 1.0e-12, pcg_max_iters = 100, preconditioner = :amg,
        )
        free_device_array!(vel_x); free_device_array!(vel_y); free_device_array!(vel_z)

        wall_bc = RigidBodyWallBC(AlgebraicWMLESWallBC(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, omega_mid, 0.0, 0.0)
        fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter(),
            open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf), wall_bc = wall_bc, turbulence = WALESGSModel())
        imex_cfg = IMEXConfig(fv_cfg; sigma_p_lo = 0.25, sigma_p_hi = 0.75,
            pcg_rtol = 1.0e-9, pcg_atol = 1.0e-13, pcg_max_iters = 100,
            cfl_conv = 0.36, cfl_exp = 0.40, preconditioner = :amg)
        nf = Int(step_geom.graph_mid.n_faces)
        Typhoon.ensure_imex_workspace!(imex_ws, nc, nf)
        state_next = EulerState(BACKEND, nc)
        advance_imex_rk2!(state_next, state, step_geom, imex_cfg; workspace = imex_ws, t = t_cur, wmles_filter = wmles_filter)
        dt_next = compute_imex_dt(state_next, step_geom, imex_cfg; workspace = imex_ws, t = t_cur + dt, dt_max = 0.015)

        copyto!(active.gen_x, step_geom.gen_x_end)
        copyto!(active.gen_y, step_geom.gen_y_end)
        copyto!(active.gen_z, step_geom.gen_z_end)
        state = state_next
        azimuth = azimuth_end
        t_cur += step_geom.dt
        dt = clamp(min(dt_next, 1.12 * dt), 2.0e-4, 0.015)
        conserved_to_primitive!(prim, state, eos)
        update_wmles_filter!(wmles_filter, prim, step_geom.dt)

        adapted = (s % 12 == 0)
        if adapted
            base_flow_cur = BaseFlowState(rho_inf, u_inf, 0.0, 0.0, p_inf; max_body_speed = max(omega_mid * geom.tip_radius, u_inf))
            compute_resolution_field!(res_field, state, step_geom, eos, base_flow_cur, domain, sdf_end, res_cfg;
                prim = prim, mu_t = view(imex_ws.fv_ws.mu_t, 1:nc), wall_bc = wall_bc)
            mband_adapt = min(3.5 * h_max_cur, 5.0 * max(h_min_cur, dn_first))
            state, _, adapt_step = adapt_active_set!(active, state, eos, ref, domain, sdf_end, acfg;
                step = step_geom, res_config = res_cfg, res_field = res_field,
                max_cells = res_cfg.max_cells, enable_prune = false, enable_body_refine = false,
                enable_interior_split = (s >= 24), split_max_passes = 1,
                mirror_band = mband_adapt, return_step = true)
            n_new = length(active)
            vol_start_cached = (adapt_step !== nothing && length(adapt_step.vol_end) == n_new) ? adapt_step.vol_end : nothing
            lloyd_dx = zeros_device(BACKEND, Float64, n_new)
            lloyd_dy = zeros_device(BACKEND, Float64, n_new)
            lloyd_dz = zeros_device(BACKEND, Float64, n_new)
            prim = PrimitiveState(BACKEND, n_new)
            conserved_to_primitive!(prim, state, eos)
            wmles_filter = WMLESFilterState(BACKEND, n_new; T_filter = 0.04)
            initialize_wmles_filter!(wmles_filter, prim)
            @printf("  grow step %2d: N = %d, N_amb = %d, t = %.4f, dt = %.2e\n", s, n_new, length(active.amb_x), t_cur, dt)
        else
            vol_start_cached = step_geom.vol_end
            lloyd_dx .= step_geom.centroid_x_mid .- step_geom.gen_x_mid
            lloyd_dy .= step_geom.centroid_y_mid .- step_geom.gen_y_mid
            lloyd_dz .= step_geom.centroid_z_mid .- step_geom.gen_z_mid
        end
        last_step_geom = step_geom
        last_wall_bc = wall_bc
        last_imex_cfg = imex_cfg
        last_sdf_start = sdf_start
        last_sdf_mid = sdf_mid
        last_sdf_end = sdf_end
        last_omega_mid = omega_mid
    end
    GC.gc(true); CUDA.reclaim()

    dt = max(dt, 1.5e-3)
    nc = length(active)
    n_amb = length(active.amb_x)
    @printf("\n--- Steady-State Snapshot for Deep Profiling: N = %d cells, N_amb = %d, t = %.4f, dt = %.2e ---\n", nc, n_amb, t_cur, dt)

    vel_x = zeros_device(BACKEND, Float64, nc)
    vel_y = zeros_device(BACKEND, Float64, nc)
    vel_z = zeros_device(BACKEND, Float64, nc)
    compute_rotor_mesh_velocity_kernel!(BACKEND)(
        vel_x, vel_y, vel_z, active.gen_x, active.gen_y, active.gen_z,
        prim.u, prim.v, prim.w, lloyd_dx, lloyd_dy, lloyd_dz, active.cell_h,
        u_inf, last_omega_mid, dt, r_inner, r_outer, a_inner, a_outer, 0.16; ndrange = nc,
    )
    h_max_cur = Float64(maximum(active.cell_h))
    h_min_cur = Float64(minimum(active.cell_h))
    mirror_band = min(3.5 * h_max_cur, 5.0 * max(h_min_cur, dn_first))
    init_radius = max(12.0 * h_max_cur, 1.0)

    # 1. Measure 3 full steady steps (with cached vol_start)
    t_geom_tot = 0.0; t_imex_tot = 0.0; t_dt_tot = 0.0; t_post_tot = 0.0
    local step_ref, imex_res_ref, nf_ref
    n_meas = 3
    for rep in 1:n_meas
        tg, step_ref = timed_sync() do
            build_moving_voronoi_step(
                active.gen_x, active.gen_y, active.gen_z, vel_x, vel_y, vel_z, dt, domain;
                sdf_start = last_sdf_end, sdf_mid = last_sdf_mid, sdf_end = last_sdf_end,
                wall_margin = 0.25 * dn_first, mirror_band = mirror_band,
                ambient_x = active.amb_x, ambient_y = active.amb_y, ambient_z = active.amb_z,
                init_radius = init_radius,
                vol_start_cached = vol_start_cached,
                compute_topology_stats = false,
                pcg_rtol = 1.0e-12, pcg_max_iters = 100, preconditioner = :amg,
            )
        end
        nf_ref = Int(step_ref.graph_mid.n_faces)
        Typhoon.ensure_imex_workspace!(imex_ws, nc, nf_ref)
        state_next = EulerState(BACKEND, nc)
        ti, imex_res_ref = timed_sync() do
            advance_imex_rk2!(state_next, state, step_ref, last_imex_cfg; workspace = imex_ws, t = t_cur, wmles_filter = wmles_filter)
        end
        td, _ = timed_sync() do
            compute_imex_dt(state_next, step_ref, last_imex_cfg; workspace = imex_ws, t = t_cur + dt, dt_max = 0.015)
        end
        tp, _ = timed_sync() do
            conserved_to_primitive!(prim, state_next, eos)
            update_wmles_filter!(wmles_filter, prim, step_ref.dt)
        end
        t_geom_tot += tg; t_imex_tot += ti; t_dt_tot += td; t_post_tot += tp
    end
    t_geom_avg = t_geom_tot / n_meas
    t_imex_avg = t_imex_tot / n_meas
    t_dt_avg = t_dt_tot / n_meas
    t_post_avg = t_post_tot / n_meas

    base_flow_cur = BaseFlowState(rho_inf, u_inf, 0.0, 0.0, p_inf; max_body_speed = max(last_omega_mid * geom.tip_radius, u_inf))
    t_res_avg, _ = timed_sync_avg(() -> compute_resolution_field!(
        res_field, state, step_ref, eos, base_flow_cur, domain, last_sdf_end, res_cfg;
        prim = prim, mu_t = view(imex_ws.fv_ws.mu_t, 1:nc), wall_bc = last_wall_bc,
    ), 2)

    # Measure adapt_active_set! once (on a copy of active/state so we keep nc fixed for sub-profiling!)
    active_copy = copy_active_state(active)
    state_copy = EulerState(copy(state.rho), copy(state.rhou), copy(state.rhov), copy(state.rhow), copy(state.rhoE))
    t_adapt_once, (_, astats_once) = timed_sync() do
        adapt_active_set!(active_copy, state_copy, eos, ref, domain, last_sdf_end, acfg;
            step = step_ref, res_config = res_cfg, res_field = res_field,
            max_cells = res_cfg.max_cells, enable_prune = false, enable_body_refine = false,
            enable_interior_split = true, split_max_passes = 1)
    end
    t_adapt_amort = (t_res_avg + t_adapt_once) / 12.0
    t_step_total = t_geom_avg + t_imex_avg + t_dt_avg + t_post_avg + t_adapt_amort

    println()
    println("=== [1A] TOP-LEVEL STEP BUDGET (N = $nc cells, N_faces = $nf_ref, GCL it = $(step_ref.pcg_result.iterations), IMEX it = $(imex_res_ref.total_pcg_iters), CFL_a = $(round(imex_res_ref.max_cfl_a, digits=2))) ===")
    @printf("  build_moving_voronoi_step (2 builds + GCL): %8.2f ms  (%5.1f%%)\n", t_geom_avg, 100 * t_geom_avg / t_step_total)
    @printf("  advance_imex_rk2! (2 stages):               %8.2f ms  (%5.1f%%)\n", t_imex_avg, 100 * t_imex_avg / t_step_total)
    @printf("  compute_imex_dt:                            %8.2f ms  (%5.1f%%)\n", t_dt_avg, 100 * t_dt_avg / t_step_total)
    @printf("  post-step (prim + wmles_filter):            %8.2f ms  (%5.1f%%)\n", t_post_avg, 100 * t_post_avg / t_step_total)
    @printf("  adapt amortized (/12: res=%.1f + adapt=%.1f): %6.2f ms  (%5.1f%%)  [spawn=%d split=%d]\n",
            t_res_avg, t_adapt_once, t_adapt_amort, 100 * t_adapt_amort / t_step_total,
            Int(astats_once.n_spawned), Int(astats_once.n_refined))
    @printf("  ---------------------------------------------------------------------\n")
    @printf("  TOTAL AMORTIZED STEP TIME:                  %8.2f ms  (%.1f kcell-steps/s)\n", t_step_total, nc / t_step_total)

    # 1B. Deep sub-phase breakdown of build_moving_voronoi_step
    println()
    println("=== [1B] DEEP BREAKDOWN: build_moving_voronoi_step ===")
    gx_mid = allocate_device(BACKEND, Float64, nc); gy_mid = allocate_device(BACKEND, Float64, nc); gz_mid = allocate_device(BACKEND, Float64, nc)
    gx_end = allocate_device(BACKEND, Float64, nc); gy_end = allocate_device(BACKEND, Float64, nc); gz_end = allocate_device(BACKEND, Float64, nc)
    dx_d = allocate_device(BACKEND, Float64, nc); dy_d = allocate_device(BACKEND, Float64, nc); dz_d = allocate_device(BACKEND, Float64, nc)
    t_adv, _ = timed_sync() do
        advance_generators!(gx_end, gy_end, gz_end, gx_mid, gy_mid, gz_mid, dx_d, dy_d, dz_d,
            active.gen_x, active.gen_y, active.gen_z, vel_x, vel_y, vel_z, dt, domain;
            sdf_start = last_sdf_start, sdf_mid = last_sdf_mid, sdf_end = last_sdf_end, wall_margin = 0.25 * dn_first)
    end
    @printf("  advance_generators!:                        %8.2f ms\n", t_adv)

    sub_end = profile_compact_voronoi_substeps(gx_end, gy_end, gz_end, domain, last_sdf_end, active.amb_x, active.amb_y, active.amb_z, mirror_band, init_radius; extract_graph = false)
    @printf("  mesh_end (extract_graph=false, sites=%d):\n", sub_end.n_total_sites)
    @printf("    prepare_sites_and_index (total):          %8.2f ms\n", sub_end.t_prep)
    @printf("      -> LBVH bbox (6x min/max):              %8.2f ms\n", sub_end.lbvh_sub.t_bbox)
    @printf("      -> LBVH morton_keys:                    %8.2f ms\n", sub_end.lbvh_sub.t_morton)
    @printf("      -> LBVH sortperm(morton_keys):          %8.2f ms\n", sub_end.lbvh_sub.t_sort)
    @printf("      -> LBVH gather_sorted_sites:            %8.2f ms\n", sub_end.lbvh_sub.t_gather)
    @printf("      -> LBVH radix_tree:                     %8.2f ms\n", sub_end.lbvh_sub.t_radix)
    @printf("      -> LBVH propagate_aabbs:                %8.2f ms\n", sub_end.lbvh_sub.t_aabb)
    @printf("      -> ghost_count+scatter+h_est (diff):    %8.2f ms\n", max(0.0, sub_end.t_prep - sub_end.lbvh_sub.total))
    @printf("    Kokkos clip (volumes only):               %8.2f ms\n", sub_end.t_kokkos)
    @printf("    check_status_codes:                       %8.2f ms\n", sub_end.t_status)

    sub_mid = profile_compact_voronoi_substeps(gx_mid, gy_mid, gz_mid, domain, last_sdf_mid, active.amb_x, active.amb_y, active.amb_z, mirror_band, init_radius; extract_graph = true)
    @printf("  mesh_mid (extract_graph=true, faces=%d, inc=%d):\n", sub_mid.total_faces, sub_mid.n_inc)
    @printf("    prepare_sites_and_index (total):          %8.2f ms\n", sub_mid.t_prep)
    @printf("    alloc_raw_face_buffers:                   %8.2f ms\n", sub_mid.t_alloc_raw)
    @printf("    Kokkos clip+compact (with faces):         %8.2f ms\n", sub_mid.t_kokkos)
    @printf("    check_status + face_cursor D2H:           %8.2f ms\n", sub_mid.t_status)
    @printf("    cumsum + reorder_compact_faces:           %8.2f ms\n", sub_mid.t_reorder)
    @printf("    face_inc cumsum + sum:                    %8.2f ms\n", sub_mid.t_inc_scan)
    @printf("    scatter_incidences:                       %8.2f ms\n", sub_mid.t_inc_scatter)
    @printf("    sortperm(inc_cell) [%d Int32]:       %8.2f ms  <-- CHECK!\n", sub_mid.n_inc, sub_mid.t_inc_sort)
    @printf("    gather_incidences:                        %8.2f ms\n", sub_mid.t_inc_gather)
    @printf("    bucket_ranges + CSR offsets:              %8.2f ms\n", sub_mid.t_csr_offsets)
    @printf("    4x count(==(tag)):                        %8.2f ms\n", sub_mid.t_tag_counts)

    # Reconcile sub-breakdown (AMG setup vs PCG solve)
    graph_mid = step_ref.graph_mid
    lap_w = zeros_device(BACKEND, Float64, nf_ref)
    fill!(lap_w, 1.0)
    diag_gcl = zeros_device(BACKEND, Float64, nc)
    Typhoon.build_laplacian_diag_kernel!(BACKEND)(diag_gcl, graph_mid.cell_face_offsets, graph_mid.cell_face_ids, lap_w; ndrange = nc)
    t_gcl_amg_setup, amg_gcl = timed_sync() do
        build_amg_hierarchy(graph_mid, lap_w, diag_gcl; n_owned = nc, n_total = nc, config = AMGConfig(), zero_mean = false)
    end
    gcl_rhs = zeros_device(BACKEND, Float64, nc); fill!(gcl_rhs, 1.0e-5)
    gcl_psi = zeros_device(BACKEND, Float64, nc)
    gcl_pcg_ws = PCGWorkspace(BACKEND, nc)
    t_gcl_pcg, gcl_pcg_res = timed_sync() do
        solve_pcg!(gcl_psi, (y, x) -> Typhoon.apply_amg_matrix!(y, x, amg_gcl.levels[1].mat),
            gcl_rhs, diag_gcl, gcl_pcg_ws; rtol = 1.0e-12, atol = 1.0e-15, max_iters = 100,
            zero_mean = false, preconditioner = amg_gcl, flexible = true)
    end
    Typhoon.free_amg_hierarchy!(amg_gcl); Typhoon.free_pcg_workspace!(gcl_pcg_ws)
    free_device_array!(lap_w); free_device_array!(diag_gcl); free_device_array!(gcl_rhs); free_device_array!(gcl_psi)
    t_reconcile_est = max(0.0, t_geom_avg - t_adv - (sub_end.t_prep + sub_end.t_kokkos + sub_end.t_status) -
                          (sub_mid.t_prep + sub_mid.t_alloc_raw + sub_mid.t_kokkos + sub_mid.t_status +
                           sub_mid.t_reorder + sub_mid.t_inc_scan + sub_mid.t_inc_scatter + sub_mid.t_inc_sort +
                           sub_mid.t_inc_gather + sub_mid.t_csr_offsets + sub_mid.t_tag_counts))
    @printf("  reconcile_moving_voronoi_step (est total):  %8.2f ms\n", t_reconcile_est)
    @printf("    -> GCL build_amg_hierarchy:               %8.2f ms\n", t_gcl_amg_setup)
    @printf("    -> GCL solve_pcg! (%d iters):             %8.2f ms\n", Int(gcl_pcg_res.iterations), t_gcl_pcg)

    t_mend_dir, mend_dir = timed_sync() do
        build_voronoi_compact(BACKEND, gx_end, gy_end, gz_end, domain;
            sdf = last_sdf_end, mirror_band = mirror_band,
            ambient_x = active.amb_x, ambient_y = active.amb_y, ambient_z = active.amb_z,
            init_radius = init_radius, extract_graph = false)
    end
    t_mmid_dir, mmid_dir = timed_sync() do
        build_voronoi_compact(BACKEND, gx_mid, gy_mid, gz_mid, domain;
            sdf = last_sdf_mid, mirror_band = mirror_band,
            ambient_x = active.amb_x, ambient_y = active.amb_y, ambient_z = active.amb_z,
            init_radius = init_radius, extract_graph = true)
    end
    t_rec_dir, rec_dir = timed_sync() do
        Typhoon.reconcile_moving_voronoi_step(
            mmid_dir, copy(vol_start_cached), mend_dir.volume,
            copy(active.gen_x), copy(active.gen_y), copy(active.gen_z),
            gx_mid, gy_mid, gz_mid, gx_end, gy_end, gz_end, dx_d, dy_d, dz_d, dt;
            sdf_start = last_sdf_end, sdf_mid = last_sdf_mid, sdf_end = last_sdf_end,
            has_ambient_frontier = true,
            pcg_rtol = 1.0e-12, pcg_max_iters = 100, preconditioner = :amg, domain = domain,
        )
    end
    @printf("  [DIRECT] mesh_end=%6.2fms | mesh_mid=%6.2fms | reconcile=%6.2fms (%d it) | sum=%6.2fms\n",
            t_mend_dir, t_mmid_dir, t_rec_dir, Int(rec_dir.pcg_result.iterations),
            t_adv + t_mend_dir + t_mmid_dir + t_rec_dir)

    # Warmup all 1C sub-calls once so zero JIT compile time pollutes measurements
    conserved_to_primitive!(imex_ws.fv_ws.prim, state, eos)
    compute_wlsq_gradients!(imex_ws.fv_ws.grads, imex_ws.fv_ws.prim, graph_mid,
        step_ref.gen_x_mid, step_ref.gen_y_mid, step_ref.gen_z_mid,
        step_ref.centroid_x_mid, step_ref.centroid_y_mid, step_ref.centroid_z_mid, step_ref.face_dist)
    compute_wale_eddy_viscosity!(imex_ws.fv_ws.mu_t, imex_ws.fv_ws.prim, imex_ws.fv_ws.grads, step_ref.vol_mid, last_imex_cfg.fv.turbulence)
    compute_slope_limiters!(imex_ws.fv_ws.lims, imex_ws.fv_ws.prim, imex_ws.fv_ws.grads, graph_mid, step_ref.vol_mid,
        step_ref.gen_x_mid, step_ref.gen_y_mid, step_ref.gen_z_mid,
        step_ref.centroid_x_mid, step_ref.centroid_y_mid, step_ref.centroid_z_mid, step_ref.face_dist, last_imex_cfg.fv.limiter)
    compute_explicit_face_fluxes!(imex_ws.fv_ws, state, step_ref, last_imex_cfg.fv; t = t_cur, wmles_filter = wmles_filter)
    Typhoon.compute_imex_sensors!(imex_ws, imex_ws.fv_ws.prim, imex_ws.fv_ws.grads, step_ref, last_imex_cfg; dt = step_ref.dt, t = t_cur)
    Typhoon.blend_implicit_low_mach_dissipation!(imex_ws, graph_mid, last_imex_cfg)
    state_tmp = EulerState(BACKEND, nc)
    Typhoon.solve_imex_stage_b!(state_tmp, imex_ws, step_ref, last_imex_cfg, imex_ws.fv_ws.prim.p, step_ref.dt, t_cur)
    amg_warm = build_amg_hierarchy(graph_mid, imex_ws.face_weight, imex_ws.helmholtz_diag;
        n_owned = nc, n_total = nc, config = last_imex_cfg.amg_config, zero_mean = false)
    apply_imex_amg! = (y, v) -> Typhoon.apply_amg_matrix!(y, v, amg_warm.levels[1].mat)
    solve_pcg!(imex_ws.delta_p, apply_imex_amg!, imex_ws.b_lin, imex_ws.helmholtz_diag, imex_ws.pcg_ws;
        rtol = last_imex_cfg.pcg_rtol, atol = last_imex_cfg.pcg_atol, max_iters = last_imex_cfg.pcg_max_iters,
        zero_mean = false, warm_start = false, preconditioner = amg_warm, flexible = true)
    Typhoon.free_amg_hierarchy!(amg_warm)
    CUDA.synchronize()

    # 1C. Deep sub-phase breakdown of advance_imex_rk2! (per stage, warmed up)
    println()
    println("=== [1C] DEEP BREAKDOWN: advance_imex_step! (1 of 2 RK2 stages, warmed up) ===")
    t_c2p, _ = timed_sync_avg(() -> conserved_to_primitive!(imex_ws.fv_ws.prim, state, eos), 3)
    t_wlsq, _ = timed_sync_avg(() -> compute_wlsq_gradients!(imex_ws.fv_ws.grads, imex_ws.fv_ws.prim, graph_mid,
        step_ref.gen_x_mid, step_ref.gen_y_mid, step_ref.gen_z_mid,
        step_ref.centroid_x_mid, step_ref.centroid_y_mid, step_ref.centroid_z_mid, step_ref.face_dist), 3)
    t_wale, _ = timed_sync_avg(() -> compute_wale_eddy_viscosity!(imex_ws.fv_ws.mu_t, imex_ws.fv_ws.prim, imex_ws.fv_ws.grads, step_ref.vol_mid, last_imex_cfg.fv.turbulence), 3)
    t_lim, _ = timed_sync_avg(() -> compute_slope_limiters!(imex_ws.fv_ws.lims, imex_ws.fv_ws.prim, imex_ws.fv_ws.grads, graph_mid, step_ref.vol_mid,
        step_ref.gen_x_mid, step_ref.gen_y_mid, step_ref.gen_z_mid,
        step_ref.centroid_x_mid, step_ref.centroid_y_mid, step_ref.centroid_z_mid, step_ref.face_dist, last_imex_cfg.fv.limiter), 3)
    t_exp_all, _ = timed_sync_avg(() -> compute_explicit_face_fluxes!(imex_ws.fv_ws, state, step_ref, last_imex_cfg.fv; t = t_cur, wmles_filter = wmles_filter), 3)
    t_flux = max(0.0, t_exp_all - t_c2p - t_wlsq - t_wale - t_lim)
    t_sens, _ = timed_sync_avg(() -> begin
        Typhoon.compute_imex_sensors!(imex_ws, imex_ws.fv_ws.prim, imex_ws.fv_ws.grads, step_ref, last_imex_cfg; dt = step_ref.dt, t = t_cur)
        Typhoon.blend_implicit_low_mach_dissipation!(imex_ws, graph_mid, last_imex_cfg)
    end, 3)
    t_stage_b, res_b = timed_sync_avg(() -> begin
        Typhoon.apply_fv_update_kernel!(BACKEND)(
            imex_ws.state_star.rho, imex_ws.state_star.rhou, imex_ws.state_star.rhov, imex_ws.state_star.rhow, imex_ws.state_star.rhoE,
            state.rho, state.rhou, state.rhov, state.rhow, state.rhoE,
            step_ref.vol_start, step_ref.vol_end, graph_mid.cell_face_offsets, graph_mid.cell_face_ids, graph_mid.cell_face_sign,
            imex_ws.fv_ws.flux_rho, imex_ws.fv_ws.flux_rhou, imex_ws.fv_ws.flux_rhov, imex_ws.fv_ws.flux_rhow, imex_ws.fv_ws.flux_rhoE,
            step_ref.dt; ndrange = nc,
        )
        Typhoon.solve_imex_stage_b!(state_tmp, imex_ws, step_ref, last_imex_cfg, imex_ws.fv_ws.prim.p, step_ref.dt, t_cur)
    end, 2)
    t_imex_amg_setup, amg_imex = timed_sync() do
        build_amg_hierarchy(graph_mid, imex_ws.face_weight, imex_ws.helmholtz_diag;
            n_owned = nc, n_total = nc, config = last_imex_cfg.amg_config, zero_mean = false)
    end
    apply_imex_amg2! = (y, v) -> Typhoon.apply_amg_matrix!(y, v, amg_imex.levels[1].mat)
    solve_pcg!(imex_ws.delta_p, apply_imex_amg2!, imex_ws.b_lin, imex_ws.helmholtz_diag, imex_ws.pcg_ws;
        rtol = last_imex_cfg.pcg_rtol, atol = last_imex_cfg.pcg_atol, max_iters = last_imex_cfg.pcg_max_iters,
        zero_mean = false, warm_start = false, preconditioner = amg_imex, flexible = true)
    t_imex_pcg, imex_pcg_res = timed_sync_avg(() -> solve_pcg!(imex_ws.delta_p, apply_imex_amg2!,
        imex_ws.b_lin, imex_ws.helmholtz_diag, imex_ws.pcg_ws;
        rtol = last_imex_cfg.pcg_rtol, atol = last_imex_cfg.pcg_atol, max_iters = last_imex_cfg.pcg_max_iters,
        zero_mean = false, warm_start = false, preconditioner = amg_imex, flexible = true), 2)
    Typhoon.free_amg_hierarchy!(amg_imex)

    @printf("  conserved_to_primitive!:                    %8.2f ms\n", t_c2p)
    @printf("  compute_wlsq_gradients!:                    %8.2f ms\n", t_wlsq)
    @printf("  compute_wale_eddy_viscosity!:               %8.2f ms\n", t_wale)
    @printf("  compute_slope_limiters!:                    %8.2f ms\n", t_lim)
    @printf("  compute_explicit_face_fluxes_kernel!:       %8.2f ms\n", t_flux)
    @printf("  imex_sensors + blend_lm_dissipation:        %8.2f ms\n", t_sens)
    @printf("  stage_b_total (fv_upd + helm + AMG + PCG):  %8.2f ms  (PCG %d iters)\n", t_stage_b, Int(res_b.total_pcg_iters))
    @printf("    -> IMEX build_amg_hierarchy (1 stage):    %8.2f ms  (x2 per RK2 = %.2f ms!)\n", t_imex_amg_setup, 2 * t_imex_amg_setup)
    @printf("    -> IMEX solve_pcg! (%d iters):            %8.2f ms  (x2 per RK2 = %.2f ms)\n", Int(imex_pcg_res.iterations), t_imex_pcg, 2 * t_imex_pcg)

    # 1D. CUDA.@profile on the 4 core macro calls!
    println()
    println("=== [1D] CUDA.@profile: build_moving_voronoi_step (Device vs Host API & Top Kernels) ===")
    run_cuda_profile(() -> build_moving_voronoi_step(
        active.gen_x, active.gen_y, active.gen_z, vel_x, vel_y, vel_z, dt, domain;
        sdf_start = last_sdf_end, sdf_mid = last_sdf_mid, sdf_end = last_sdf_end,
        wall_margin = 0.25 * dn_first, mirror_band = mirror_band,
        ambient_x = active.amb_x, ambient_y = active.amb_y, ambient_z = active.amb_z,
        init_radius = init_radius,
        vol_start_cached = vol_start_cached,
        compute_topology_stats = false,
        pcg_rtol = 1.0e-12, pcg_max_iters = 100, preconditioner = :amg,
    ))

    println()
    println("=== [1E] CUDA.@profile: advance_imex_rk2! ===")
    run_cuda_profile(() -> advance_imex_rk2!(state_tmp, state, step_ref, last_imex_cfg; workspace = imex_ws, t = t_cur, wmles_filter = wmles_filter))

    println()
    println("=== [1F] CUDA.@profile: compute_resolution_field! ===")
    run_cuda_profile(() -> compute_resolution_field!(
        res_field, state, step_ref, eos, base_flow_cur, domain, last_sdf_end, res_cfg;
        prim = prim, mu_t = view(imex_ws.fv_ws.mu_t, 1:nc), wall_bc = last_wall_bc,
    ))

    println()
    println("=== [1G] CUDA.@profile: adapt_active_set! ===")
    active_copy2 = copy_active_state(active)
    state_copy2 = EulerState(copy(state.rho), copy(state.rhou), copy(state.rhov), copy(state.rhow), copy(state.rhoE))
    run_cuda_profile(() -> adapt_active_set!(active_copy2, state_copy2, eos, ref, domain, last_sdf_end, acfg;
        step = step_ref, res_config = res_cfg, res_field = res_field,
        max_cells = res_cfg.max_cells, enable_prune = false, enable_body_refine = false,
        enable_interior_split = true, split_max_passes = 1))

    for a in (vel_x, vel_y, vel_z, gx_mid, gy_mid, gz_mid, gx_end, gy_end, gz_end, dx_d, dy_d, dz_d)
        free_device_array!(a)
    end
    GC.gc(true); CUDA.reclaim()
end

function run_workload_low_mach()
    println()
    println("====================================================================================")
    println("WORKLOAD 2: 3D Low-Mach Stiff IMEX (64^3 = 262,144 cells, Ma=0.05, CFL_a=22, AMG)")
    println("====================================================================================")
    nside = 64
    domain = periodic_box_domain(0.0, 2π, 0.0, 2π, 0.0, 2π)
    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.0 / 1600.0, Pr = 0.72)
    fv_cfg = ExplicitFVConfig(eos = eos, limiter = BarthJespersenLimiter(), turbulence = WALESGSModel())
    imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-8, pcg_atol = 1.0e-12, pcg_max_iters = 200, preconditioner = :amg)

    dx = 2π / nside
    n = nside^3
    gx_h = Vector{Float64}(undef, n); gy_h = Vector{Float64}(undef, n); gz_h = Vector{Float64}(undef, n)
    idx = 0
    for k in 0:(nside - 1), j in 0:(nside - 1), i in 0:(nside - 1)
        idx += 1
        gx_h[idx] = (i + 0.5) * dx + 0.12 * dx * sin(1.3 * i + 2.1 * j + 0.7 * k)
        gy_h[idx] = (j + 0.5) * dx + 0.12 * dx * cos(1.7 * i - 1.1 * j + 1.9 * k)
        gz_h[idx] = (k + 0.5) * dx + 0.12 * dx * sin(0.9 * i + 2.3 * j - 1.5 * k)
    end
    gx = to_device(BACKEND, gx_h); gy = to_device(BACKEND, gy_h); gz = to_device(BACKEND, gz_h)
    vx = to_device(BACKEND, [0.3 * sin(gy_h[i]) for i in 1:n])
    vy = to_device(BACKEND, [-0.3 * sin(gx_h[i]) for i in 1:n])
    vz = to_device(BACKEND, [0.15 * cos(gz_h[i]) for i in 1:n])

    c0 = 1.0 / 0.05; p0 = c0^2 / 1.4
    dt = 22.0 * dx / c0

    # Warmup
    step = build_moving_voronoi_step(gx, gy, gz, vx, vy, vz, dt, domain; compute_topology_stats = false, preconditioner = :amg)
    vol0 = copy(step.vol_start)
    cx_h = to_host(step.centroid_x_mid); cy_h = to_host(step.centroid_y_mid); cz_h = to_host(step.centroid_z_mid)
    state = EulerState(BACKEND, n); state_next = EulerState(BACKEND, n)
    set_primitive_state!(state, eos,
        to_device(BACKEND, fill(1.0, n)),
        to_device(BACKEND, [sin(cx_h[i]) * cos(cy_h[i]) * cos(cz_h[i]) for i in 1:n]),
        to_device(BACKEND, [-cos(cx_h[i]) * sin(cy_h[i]) * cos(cz_h[i]) for i in 1:n]),
        to_device(BACKEND, zeros(Float64, n)),
        to_device(BACKEND, [p0 + (cos(2 * cx_h[i]) + cos(2 * cy_h[i])) * (cos(2 * cz_h[i]) + 2.0) / 16.0 for i in 1:n]),
    )
    imex_ws = IMEXWorkspace(BACKEND, n, Int(step.graph_mid.n_faces))
    advance_imex_rk2!(state_next, state, step, imex_cfg; workspace = imex_ws)

    t_geom, step2 = timed_sync_avg(() -> build_moving_voronoi_step(
        gx, gy, gz, vx, vy, vz, dt, domain;
        vol_start_cached = vol0, compute_topology_stats = false, preconditioner = :amg,
    ), 2)
    t_imex, res2 = timed_sync_avg(() -> advance_imex_rk2!(state_next, state, step2, imex_cfg; workspace = imex_ws), 2)

    t_amg_setup, amg_p = timed_sync() do
        build_amg_hierarchy(step2.graph_mid, imex_ws.face_weight, imex_ws.helmholtz_diag;
            n_owned = n, n_total = n, config = imex_cfg.amg_config, zero_mean = false)
    end
    apply_low_mach_amg! = (y, v) -> Typhoon.apply_amg_matrix!(y, v, amg_p.levels[1].mat)
    solve_pcg!(imex_ws.delta_p, apply_low_mach_amg!,
        imex_ws.b_lin, imex_ws.helmholtz_diag, imex_ws.pcg_ws;
        rtol = imex_cfg.pcg_rtol, atol = imex_cfg.pcg_atol, max_iters = imex_cfg.pcg_max_iters,
        zero_mean = false, warm_start = false, preconditioner = amg_p, flexible = true)
    t_pcg_solve, pcg_r = timed_sync() do
        solve_pcg!(imex_ws.delta_p, apply_low_mach_amg!,
            imex_ws.b_lin, imex_ws.helmholtz_diag, imex_ws.pcg_ws;
            rtol = imex_cfg.pcg_rtol, atol = imex_cfg.pcg_atol, max_iters = imex_cfg.pcg_max_iters,
            zero_mean = false, warm_start = false, preconditioner = amg_p, flexible = true)
    end

    @printf("  N = %d cells, N_faces = %d, CFL_a = %.1f\n", n, Int(step2.graph_mid.n_faces), res2.max_cfl_a)
    @printf("  build_moving_voronoi_step (cached start): %8.2f ms  (GCL PCG %d iters)\n", t_geom, Int(step2.pcg_result.iterations))
    @printf("  advance_imex_rk2! (2 stages):             %8.2f ms  (total PCG %d iters)\n", t_imex, Int(res2.total_pcg_iters))
    @printf("    -> AMG build_amg_hierarchy (1x):        %8.2f ms  (x2 per RK2 = %.2f ms)\n", t_amg_setup, 2 * t_amg_setup)
    @printf("    -> AMG-PCG solve (%d iters):            %8.2f ms  (%.2f ms/iter)\n",
            Int(pcg_r.iterations), t_pcg_solve, t_pcg_solve / max(Int(pcg_r.iterations), 1))

    println()
    println("=== [2A] CUDA.@profile: build_amg_hierarchy (262k cells) ===")
    run_cuda_profile(() -> build_amg_hierarchy(step2.graph_mid, imex_ws.face_weight, imex_ws.helmholtz_diag;
        n_owned = n, n_total = n, config = imex_cfg.amg_config, zero_mean = false))

    println()
    println("=== [2B] CUDA.@profile: AMG-PCG solve_pcg! (262k cells) ===")
    run_cuda_profile(() -> solve_pcg!(imex_ws.delta_p, (y, v) -> Typhoon.apply_amg_matrix!(y, v, amg_p.levels[1].mat),
        imex_ws.b_lin, imex_ws.helmholtz_diag, imex_ws.pcg_ws;
        rtol = imex_cfg.pcg_rtol, atol = imex_cfg.pcg_atol, max_iters = imex_cfg.pcg_max_iters,
        zero_mean = false, warm_start = false, preconditioner = amg_p, flexible = true))

    println()
    println("=== [2C] CUDA.@profile: build_moving_voronoi_step (262k periodic cells) ===")
    run_cuda_profile(() -> build_moving_voronoi_step(
        gx, gy, gz, vx, vy, vz, dt, domain;
        vol_start_cached = vol0, compute_topology_stats = false, preconditioner = :amg,
    ))
    Typhoon.free_amg_hierarchy!(amg_p)
end

run_workload_rotor()
run_workload_low_mach()
