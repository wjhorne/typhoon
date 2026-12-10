"""
    ActiveSetConfig

Configuration parameters governing the zero-outer-box self-growing active-set
Voronoi lifecycle: minimal bootstrap collar, implicit virtual-ambient frontier,
guard-band spawning, Morton Poisson-disk deduplication, hysteresis wake
pruning, and conservative sliver merging.
"""
struct ActiveSetConfig
    h0::Float64
    growth_rate::Float64
    h_max::Float64
    collar_layers::Int32
    guard_hops::Int32
    prune_deadband_hops::Int32
    eps_grow::Float64
    eps_prune::Float64
    prune_hyst_steps::Int32
    ambient_clip_factor::Float64
    ambient_clear_factor::Float64
    dedup_factor::Float64
    sliver_min_factor::Float64
    far_coarsen_factor::Float64
    max_wake_distance::Float64
    lloyd_sweeps::Int32
    lloyd_beta::Float64
end

function ActiveSetConfig(;
    h0::Real = 0.05,
    growth_rate::Real = 0.25,
    h_max::Real = 1.0,
    collar_layers::Integer = 4,
    guard_hops::Integer = 2,
    prune_deadband_hops::Integer = 2,
    eps_grow::Real = 1.0e-3,
    eps_prune::Real = 2.0e-4,
    prune_hyst_steps::Integer = 3,
    ambient_clip_factor::Real = 1.35,
    ambient_clear_factor::Real = 0.80,
    dedup_factor::Real = 0.55,
    sliver_min_factor::Real = 0.35,
    far_coarsen_factor::Real = 0.52,
    max_wake_distance::Real = Inf,
    lloyd_sweeps::Integer = 2,
    lloyd_beta::Real = 0.35,
)
    h0_f = Float64(h0)
    gr_f = Float64(growth_rate)
    hmax_f = Float64(h_max)
    h0_f > 0.0 || error("ActiveSetConfig requires h0 > 0.")
    gr_f >= 0.0 || error("ActiveSetConfig requires growth_rate >= 0.")
    hmax_f >= h0_f || error("ActiveSetConfig requires h_max >= h0.")
    collar_layers >= 1 || error("ActiveSetConfig requires collar_layers >= 1.")
    guard_hops >= 1 || error("ActiveSetConfig requires guard_hops >= 1.")
    prune_deadband_hops >= 0 || error("ActiveSetConfig requires prune_deadband_hops >= 0.")
    Float64(eps_prune) < Float64(eps_grow) || error("ActiveSetConfig requires eps_prune < eps_grow.")
    Float64(ambient_clear_factor) < Float64(ambient_clip_factor) ||
        error("ActiveSetConfig requires ambient_clear_factor < ambient_clip_factor.")
    Float64(dedup_factor) >= 0.5 || error("ActiveSetConfig requires dedup_factor >= 0.5.")
    Float64(max_wake_distance) > 0.0 || error("ActiveSetConfig requires max_wake_distance > 0.")
    return ActiveSetConfig(
        h0_f,
        gr_f,
        hmax_f,
        Int32(collar_layers),
        Int32(guard_hops),
        Int32(prune_deadband_hops),
        Float64(eps_grow),
        Float64(eps_prune),
        Int32(max(1, prune_hyst_steps)),
        Float64(ambient_clip_factor),
        Float64(ambient_clear_factor),
        Float64(dedup_factor),
        Float64(sliver_min_factor),
        Float64(far_coarsen_factor),
        Float64(max_wake_distance),
        Int32(max(0, lloyd_sweeps)),
        Float64(lloyd_beta),
    )
end

"""
    ActiveSetReference

Ambient / base-flow reference state and characteristic scales used by the
dimensionless active-set perturbation sensor `S_i` and conservative ambient
insertion.
"""
struct ActiveSetReference
    rho_base::Float64
    u_base::Float64
    v_base::Float64
    w_base::Float64
    p_base::Float64
    L_ref::Float64
    U_ref::Float64
    p_ref::Float64
    c_ref::Float64
end

function ActiveSetReference(
    rho_base::Real,
    u_base::Real,
    v_base::Real,
    w_base::Real,
    p_base::Real,
    eos::IdealGasEOS;
    L_ref::Real = 1.0,
    U_ref::Real = 0.0,
)
    rb = Float64(rho_base)
    ub = Float64(u_base)
    vb = Float64(v_base)
    wb = Float64(w_base)
    pb = Float64(p_base)
    c_ref = eos_sound_speed(eos, rb, pb)
    u_mag = sqrt(ub * ub + vb * vb + wb * wb)
    u_ref_val = Float64(U_ref) > 0.0 ? Float64(U_ref) : max(u_mag, c_ref)
    return ActiveSetReference(rb, ub, vb, wb, pb, Float64(L_ref), u_ref_val, pb, c_ref)
end

function ActiveSetReference(open_bc::UniformOpenBC, eos::IdealGasEOS; L_ref::Real = 1.0, U_ref::Real = 0.0)
    return ActiveSetReference(
        open_bc.rho,
        open_bc.u,
        open_bc.v,
        open_bc.w,
        open_bc.p,
        eos;
        L_ref = L_ref,
        U_ref = U_ref,
    )
end

"""
    ActiveSetState{VF, VI, VU}

Device-resident dynamic active-set Voronoi generator cloud: fluid generator
coordinates `(gen_x, gen_y, gen_z)`, local target spacings `cell_h`, persistent
unique `UInt64` generator IDs `gen_id`, hysteresis quiescence counters
`quiescent_steps`, and the current 1-ring of virtual ambient frontier sites
`(amb_x, amb_y, amb_z)`.
"""
mutable struct ActiveSetState{
    VF <: AbstractVector{Float64},
    VI <: AbstractVector{Int32},
    VU <: AbstractVector{UInt64},
}
    gen_x::VF
    gen_y::VF
    gen_z::VF
    cell_h::VF
    gen_id::VU
    quiescent_steps::VI
    next_gen_id::UInt64
    amb_x::VF
    amb_y::VF
    amb_z::VF
end

Base.length(a::ActiveSetState) = length(a.gen_x)

"""
    ActiveSetAdaptStats

Diagnostic summary returned by `adapt_active_set!` reporting counts of active
cells before and after adaptation, newly spawned guard-band cells, pruned
quiescent frontier cells, conservatively merged slivers, body-collar
refinements, active frontier cells, and virtual ambient sites.
"""
struct ActiveSetAdaptStats
    n_before::Int32
    n_after::Int32
    n_spawned::Int32
    n_pruned::Int32
    n_slivers_merged::Int32
    n_refined::Int32
    n_frontier_cells::Int32
    n_ambient_sites::Int32
end

"""
    active_collar_radius(config::ActiveSetConfig) -> Float64

Return the cumulative radial thickness of the minimum starter collar surrounding
solid walls (`collar_layers` geometrically graded layers starting from `h0`).
"""
@inline function active_collar_radius(config::ActiveSetConfig)
    r = 0.0
    h = config.h0
    for _ in Int32(1):config.collar_layers
        r += h
        h = min(h * (1.0 + config.growth_rate), config.h_max)
    end
    return r
end

@inline function target_spacing_for_phi(phi::Float64, config::ActiveSetConfig)
    if isfinite(phi)
        return min(config.h0 + config.growth_rate * max(phi - 0.5 * config.h0, 0.0), config.h_max)
    else
        return config.h_max
    end
end

@inline function effective_cell_spacing(vol::Float64, h_ref::Float64, domain::AbstractDomain)
    if vol <= 0.0
        return 0.0
    end
    if !is_unbounded_z(domain) && (domain.zmax - domain.zmin) < 1.5 * h_ref
        return sqrt(vol / (domain.zmax - domain.zmin))
    elseif !is_unbounded_y(domain) && (domain.ymax - domain.ymin) < 1.5 * h_ref
        return sqrt(vol / (domain.ymax - domain.ymin))
    elseif !is_unbounded_x(domain) && (domain.xmax - domain.xmin) < 1.5 * h_ref
        return sqrt(vol / (domain.xmax - domain.xmin))
    else
        return cbrt(vol)
    end
end

@inline function ambient_stencil_mode(domain::AbstractDomain)
    ub_x = is_unbounded_x(domain)
    ub_y = is_unbounded_y(domain)
    ub_z = is_unbounded_z(domain)
    if ub_x && ub_y && ub_z
        return (Int32(3), Int32(14))
    elseif ub_x && ub_y && !ub_z
        return (Int32(2), Int32(8))
    elseif ub_x && !ub_y && ub_z
        return (Int32(4), Int32(8))
    elseif !ub_x && ub_y && ub_z
        return (Int32(5), Int32(8))
    elseif ub_x && !ub_y && !ub_z
        return (Int32(1), Int32(6))
    elseif !ub_x && ub_y && !ub_z
        return (Int32(6), Int32(6))
    elseif !ub_x && !ub_y && ub_z
        return (Int32(7), Int32(6))
    else
        return (Int32(0), Int32(0))
    end
end

@inline function ambient_stencil_direction(mode::Int32, d::Int32)
    inv_s3 = 0.5773502691896258
    inv_s2 = 0.7071067811865476
    if mode == Int32(3)
        if d == Int32(1);  return ( 1.0,  0.0,  0.0)
        elseif d == Int32(2);  return (-1.0,  0.0,  0.0)
        elseif d == Int32(3);  return ( 0.0,  1.0,  0.0)
        elseif d == Int32(4);  return ( 0.0, -1.0,  0.0)
        elseif d == Int32(5);  return ( 0.0,  0.0,  1.0)
        elseif d == Int32(6);  return ( 0.0,  0.0, -1.0)
        elseif d == Int32(7);  return ( inv_s3,  inv_s3,  inv_s3)
        elseif d == Int32(8);  return (-inv_s3,  inv_s3,  inv_s3)
        elseif d == Int32(9);  return ( inv_s3, -inv_s3,  inv_s3)
        elseif d == Int32(10); return (-inv_s3, -inv_s3,  inv_s3)
        elseif d == Int32(11); return ( inv_s3,  inv_s3, -inv_s3)
        elseif d == Int32(12); return (-inv_s3,  inv_s3, -inv_s3)
        elseif d == Int32(13); return ( inv_s3, -inv_s3, -inv_s3)
        else;                  return (-inv_s3, -inv_s3, -inv_s3)
        end
    elseif mode == Int32(2)
        if d == Int32(1);     return ( 1.0,     0.0,    0.0)
        elseif d == Int32(2); return (-1.0,     0.0,    0.0)
        elseif d == Int32(3); return ( 0.0,     1.0,    0.0)
        elseif d == Int32(4); return ( 0.0,    -1.0,    0.0)
        elseif d == Int32(5); return ( inv_s2,  inv_s2, 0.0)
        elseif d == Int32(6); return (-inv_s2,  inv_s2, 0.0)
        elseif d == Int32(7); return ( inv_s2, -inv_s2, 0.0)
        else;                 return (-inv_s2, -inv_s2, 0.0)
        end
    elseif mode == Int32(4)
        if d == Int32(1);     return ( 1.0,    0.0,  0.0)
        elseif d == Int32(2); return (-1.0,    0.0,  0.0)
        elseif d == Int32(3); return ( 0.0,    0.0,  1.0)
        elseif d == Int32(4); return ( 0.0,    0.0, -1.0)
        elseif d == Int32(5); return ( inv_s2, 0.0,  inv_s2)
        elseif d == Int32(6); return (-inv_s2, 0.0,  inv_s2)
        elseif d == Int32(7); return ( inv_s2, 0.0, -inv_s2)
        else;                 return (-inv_s2, 0.0, -inv_s2)
        end
    elseif mode == Int32(5)
        if d == Int32(1);     return (0.0,  1.0,     0.0)
        elseif d == Int32(2); return (0.0, -1.0,     0.0)
        elseif d == Int32(3); return (0.0,  0.0,     1.0)
        elseif d == Int32(4); return (0.0,  0.0,    -1.0)
        elseif d == Int32(5); return (0.0,  inv_s2,  inv_s2)
        elseif d == Int32(6); return (0.0, -inv_s2,  inv_s2)
        elseif d == Int32(7); return (0.0,  inv_s2, -inv_s2)
        else;                 return (0.0, -inv_s2, -inv_s2)
        end
    elseif mode == Int32(1)
        if d == Int32(1);     return ( 1.0,  0.0, 0.0)
        elseif d == Int32(2); return (-1.0,  0.0, 0.0)
        elseif d == Int32(3); return ( 0.8,  0.6, 0.0)
        elseif d == Int32(4); return ( 0.8, -0.6, 0.0)
        elseif d == Int32(5); return (-0.8,  0.6, 0.0)
        else;                 return (-0.8, -0.6, 0.0)
        end
    elseif mode == Int32(6)
        if d == Int32(1);     return ( 0.0,  1.0, 0.0)
        elseif d == Int32(2); return ( 0.0, -1.0, 0.0)
        elseif d == Int32(3); return ( 0.6,  0.8, 0.0)
        elseif d == Int32(4); return (-0.6,  0.8, 0.0)
        elseif d == Int32(5); return ( 0.6, -0.8, 0.0)
        else;                 return (-0.6, -0.8, 0.0)
        end
    elseif mode == Int32(7)
        if d == Int32(1);     return ( 0.0, 0.0,  1.0)
        elseif d == Int32(2); return ( 0.0, 0.0, -1.0)
        elseif d == Int32(3); return ( 0.6, 0.0,  0.8)
        elseif d == Int32(4); return (-0.6, 0.0,  0.8)
        elseif d == Int32(5); return ( 0.6, 0.0, -0.8)
        else;                 return (-0.6, 0.0, -0.8)
        end
    else
        return (0.0, 0.0, 0.0)
    end
end

@inline function has_nearby_point_in_grid(
    qx::Float64,
    qy::Float64,
    qz::Float64,
    hq::Float64,
    clear_factor::Float64,
    max_search_r::Float64,
    px,
    py,
    pz,
    ph,
    sorted_indices,
    bucket_start,
    bucket_end,
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    periodic_x::Bool,
    periodic_y::Bool,
    periodic_z::Bool,
)
    @inbounds begin
        bx = grid_bucket_coord(qx, gxmin, ginv_dx, gnx, periodic_x)
        by = grid_bucket_coord(qy, gymin, ginv_dy, gny, periodic_y)
        bz = grid_bucket_coord(qz, gzmin, ginv_dz, gnz, periodic_z)

        rx = Int32(ceil(Int, max_search_r * ginv_dx))
        ry = Int32(ceil(Int, max_search_r * ginv_dy))
        rz = Int32(ceil(Int, max_search_r * ginv_dz))

        dx_lo = periodic_x ? max(-rx, -gnx) : max(-rx, -bx)
        dx_hi = periodic_x ? min(rx, gnx) : min(rx, gnx - Int32(1) - bx)
        dy_lo = periodic_y ? max(-ry, -gny) : max(-ry, -by)
        dy_hi = periodic_y ? min(ry, gny) : min(ry, gny - Int32(1) - by)
        dz_lo = periodic_z ? max(-rz, -gnz) : max(-rz, -bz)
        dz_hi = periodic_z ? min(rz, gnz) : min(rz, gnz - Int32(1) - bz)

        for dz in dz_lo:dz_hi
            vz = bz + dz
            wz = periodic_z ? mod(vz, gnz) : vz
            for dy in dy_lo:dy_hi
                vy = by + dy
                wy = periodic_y ? mod(vy, gny) : vy
                for dx in dx_lo:dx_hi
                    vx = bx + dx
                    wx = periodic_x ? mod(vx, gnx) : vx
                    b = flat_bucket_index(wx, wy, wz, gnx, gny)
                    bs = bucket_start[b]
                    be = bucket_end[b]
                    if bs <= Int32(0)
                        continue
                    end
                    for s in bs:be
                        k = sorted_indices[s]
                        ddx = minimum_image_delta(px[k] - qx, lx, periodic_x)
                        ddy = minimum_image_delta(py[k] - qy, ly, periodic_y)
                        ddz = minimum_image_delta(pz[k] - qz, lz, periodic_z)
                        r_lim = clear_factor * 0.5 * (hq + ph[k])
                        if ddx * ddx + ddy * ddy + ddz * ddz < r_lim * r_lim
                            return true
                        end
                    end
                end
            end
        end
        return false
    end
end

@kernel function gather_float64_kernel!(dst, @Const(src), @Const(perm))
    i = Int32(@index(Global))
    @inbounds dst[i] = src[Int32(perm[i])]
end

@kernel function gather_uint64_kernel!(dst, @Const(src), @Const(perm))
    i = Int32(@index(Global))
    @inbounds dst[i] = src[Int32(perm[i])]
end

@kernel function compact_by_mask_4f_kernel!(
    out_x,
    out_y,
    out_z,
    out_h,
    @Const(in_x),
    @Const(in_y),
    @Const(in_z),
    @Const(in_h),
    @Const(mask),
    @Const(prefix_end),
)
    i = Int32(@index(Global))
    @inbounds begin
        if mask[i] == Int32(1)
            pos = prefix_end[i]
            out_x[pos] = in_x[i]
            out_y[pos] = in_y[i]
            out_z[pos] = in_z[i]
            out_h[pos] = in_h[i]
        end
    end
end

@kernel function compact_by_mask_f_kernel!(dst, @Const(src), @Const(mask), @Const(prefix_end))
    i = Int32(@index(Global))
    @inbounds begin
        if mask[i] == Int32(1)
            dst[prefix_end[i]] = src[i]
        end
    end
end

@kernel function compact_by_mask_i32_kernel!(dst, @Const(src), @Const(mask), @Const(prefix_end))
    i = Int32(@index(Global))
    @inbounds begin
        if mask[i] == Int32(1)
            dst[prefix_end[i]] = src[i]
        end
    end
end

@kernel function compact_by_mask_u64_kernel!(dst, @Const(src), @Const(mask), @Const(prefix_end))
    i = Int32(@index(Global))
    @inbounds begin
        if mask[i] == Int32(1)
            dst[prefix_end[i]] = src[i]
        end
    end
end

@kernel function select_poisson_winners_kernel!(
    status_out,
    @Const(status_in),
    @Const(cx),
    @Const(cy),
    @Const(cz),
    @Const(ch),
    @Const(sorted_indices),
    @Const(bucket_start),
    @Const(bucket_end),
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    periodic_x::Bool,
    periodic_y::Bool,
    periodic_z::Bool,
    min_factor::Float64,
    max_search_r::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        si = status_in[i]
        if si != Int32(0)
            status_out[i] = si
            return
        end
        xi = cx[i]
        yi = cy[i]
        zi = cz[i]
        hi = ch[i]

        bx = grid_bucket_coord(xi, gxmin, ginv_dx, gnx, periodic_x)
        by = grid_bucket_coord(yi, gymin, ginv_dy, gny, periodic_y)
        bz = grid_bucket_coord(zi, gzmin, ginv_dz, gnz, periodic_z)

        rx = Int32(ceil(Int, max_search_r * ginv_dx))
        ry = Int32(ceil(Int, max_search_r * ginv_dy))
        rz = Int32(ceil(Int, max_search_r * ginv_dz))

        dx_lo = periodic_x ? max(-rx, -gnx) : max(-rx, -bx)
        dx_hi = periodic_x ? min(rx, gnx) : min(rx, gnx - Int32(1) - bx)
        dy_lo = periodic_y ? max(-ry, -gny) : max(-ry, -by)
        dy_hi = periodic_y ? min(ry, gny) : min(ry, gny - Int32(1) - by)
        dz_lo = periodic_z ? max(-rz, -gnz) : max(-rz, -bz)
        dz_hi = periodic_z ? min(rz, gnz) : min(rz, gnz - Int32(1) - bz)

        blocked = false
        for dz in dz_lo:dz_hi
            vz = bz + dz
            wz = periodic_z ? mod(vz, gnz) : vz
            for dy in dy_lo:dy_hi
                vy = by + dy
                wy = periodic_y ? mod(vy, gny) : vy
                for dx in dx_lo:dx_hi
                    vx = bx + dx
                    wx = periodic_x ? mod(vx, gnx) : vx
                    b = flat_bucket_index(wx, wy, wz, gnx, gny)
                    bs = bucket_start[b]
                    be = bucket_end[b]
                    if bs <= Int32(0)
                        continue
                    end
                    for s in bs:be
                        k = sorted_indices[s]
                        if k >= i || status_in[k] != Int32(0)
                            continue
                        end
                        ddx = minimum_image_delta(cx[k] - xi, lx, periodic_x)
                        ddy = minimum_image_delta(cy[k] - yi, ly, periodic_y)
                        ddz = minimum_image_delta(cz[k] - zi, lz, periodic_z)
                        r_lim = min_factor * 0.5 * (hi + ch[k])
                        if ddx * ddx + ddy * ddy + ddz * ddz < r_lim * r_lim
                            blocked = true
                            break
                        end
                    end
                    blocked && break
                end
                blocked && break
            end
            blocked && break
        end

        status_out[i] = blocked ? Int32(0) : Int32(1)
    end
end

@kernel function reject_poisson_neighbors_kernel!(
    status_out,
    @Const(status_in),
    @Const(cx),
    @Const(cy),
    @Const(cz),
    @Const(ch),
    @Const(sorted_indices),
    @Const(bucket_start),
    @Const(bucket_end),
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    periodic_x::Bool,
    periodic_y::Bool,
    periodic_z::Bool,
    min_factor::Float64,
    max_search_r::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        si = status_in[i]
        if si != Int32(0)
            status_out[i] = si
            return
        end
        xi = cx[i]
        yi = cy[i]
        zi = cz[i]
        hi = ch[i]

        bx = grid_bucket_coord(xi, gxmin, ginv_dx, gnx, periodic_x)
        by = grid_bucket_coord(yi, gymin, ginv_dy, gny, periodic_y)
        bz = grid_bucket_coord(zi, gzmin, ginv_dz, gnz, periodic_z)

        rx = Int32(ceil(Int, max_search_r * ginv_dx))
        ry = Int32(ceil(Int, max_search_r * ginv_dy))
        rz = Int32(ceil(Int, max_search_r * ginv_dz))

        dx_lo = periodic_x ? max(-rx, -gnx) : max(-rx, -bx)
        dx_hi = periodic_x ? min(rx, gnx) : min(rx, gnx - Int32(1) - bx)
        dy_lo = periodic_y ? max(-ry, -gny) : max(-ry, -by)
        dy_hi = periodic_y ? min(ry, gny) : min(ry, gny - Int32(1) - by)
        dz_lo = periodic_z ? max(-rz, -gnz) : max(-rz, -bz)
        dz_hi = periodic_z ? min(rz, gnz) : min(rz, gnz - Int32(1) - bz)

        rejected = false
        for dz in dz_lo:dz_hi
            vz = bz + dz
            wz = periodic_z ? mod(vz, gnz) : vz
            for dy in dy_lo:dy_hi
                vy = by + dy
                wy = periodic_y ? mod(vy, gny) : vy
                for dx in dx_lo:dx_hi
                    vx = bx + dx
                    wx = periodic_x ? mod(vx, gnx) : vx
                    b = flat_bucket_index(wx, wy, wz, gnx, gny)
                    bs = bucket_start[b]
                    be = bucket_end[b]
                    if bs <= Int32(0)
                        continue
                    end
                    for s in bs:be
                        k = sorted_indices[s]
                        if status_in[k] != Int32(1)
                            continue
                        end
                        ddx = minimum_image_delta(cx[k] - xi, lx, periodic_x)
                        ddy = minimum_image_delta(cy[k] - yi, ly, periodic_y)
                        ddz = minimum_image_delta(cz[k] - zi, lz, periodic_z)
                        r_lim = min_factor * 0.5 * (hi + ch[k])
                        if ddx * ddx + ddy * ddy + ddz * ddz < r_lim * r_lim
                            rejected = true
                            break
                        end
                    end
                    rejected && break
                end
                rejected && break
            end
            rejected && break
        end
        status_out[i] = rejected ? Int32(-1) : Int32(0)
    end
end

@kernel function status_to_accept_mask_kernel!(mask, @Const(status))
    i = Int32(@index(Global))
    @inbounds mask[i] = status[i] == Int32(1) ? Int32(1) : Int32(0)
end

@kernel function status_to_undecided_mask_kernel!(mask, @Const(status))
    i = Int32(@index(Global))
    @inbounds mask[i] = status[i] == Int32(0) ? Int32(1) : Int32(0)
end

"""
    morton_poisson_disk_filter(cand_x, cand_y, cand_z, cand_h, domain; min_spacing_factor=0.55, max_passes=64) -> (x, y, z, h)

Deterministic on-device Morton-ordered Poisson-disk deduplication filter.
Candidates are ordered by their 64-bit 3D Morton Z-order keys and pruned via
an atomic-free parallel priority maximal independent set so every surviving
pair `(i, j)` satisfies `||x_i - x_j|| >= min_spacing_factor * 0.5 * (h_i + h_j)`
identically on `CPU()` and `CUDABackend()`.
"""
function morton_poisson_disk_filter(
    cand_x::AbstractVector{Float64},
    cand_y::AbstractVector{Float64},
    cand_z::AbstractVector{Float64},
    cand_h::AbstractVector{Float64},
    domain::AbstractDomain;
    min_spacing_factor::Float64 = 0.55,
    world_quantum::Float64 = 0.0,
    max_passes::Integer = 64,
)
    backend = KernelAbstractions.get_backend(cand_x)
    n = length(cand_x)
    if n == 0
        z = zeros_device(backend, Float64, 0)
        return (z, copy(z), copy(z), copy(z))
    end
    if n == 1
        return (copy(cand_x), copy(cand_y), copy(cand_z), copy(cand_h))
    end

    keys = allocate_device(backend, UInt64, n)
    if world_quantum > 0.0
        compute_morton_keys_fixed!(keys, cand_x, cand_y, cand_z, world_quantum)
    elseif has_unbounded_axis(domain)
        q_auto = max(0.05 * Float64(minimum(cand_h)), 1.0e-6)
        compute_morton_keys_fixed!(keys, cand_x, cand_y, cand_z, q_auto)
    else
        compute_morton_keys!(keys, cand_x, cand_y, cand_z, domain)
    end
    perm = sortperm(keys)

    sx = allocate_device(backend, Float64, n)
    sy = allocate_device(backend, Float64, n)
    sz = allocate_device(backend, Float64, n)
    sh = allocate_device(backend, Float64, n)
    gather_float64_kernel!(backend)(sx, cand_x, perm; ndrange = n)
    gather_float64_kernel!(backend)(sy, cand_y, perm; ndrange = n)
    gather_float64_kernel!(backend)(sz, cand_z, perm; ndrange = n)
    gather_float64_kernel!(backend)(sh, cand_h, perm; ndrange = n)

    grid = build_spatial_grid(backend, sx, sy, sz, domain; target_per_cell = 4.0)
    h_max_cand = Float64(maximum(sh))
    max_search_r = min_spacing_factor * h_max_cand * (1.0 + 1.0e-9)

    lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
    ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
    lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

    status = zeros_device(backend, Int32, n)
    status_tmp = zeros_device(backend, Int32, n)
    undecided = zeros_device(backend, Int32, n)

    for _ in 1:Int(max_passes)
        select_poisson_winners_kernel!(backend)(
            status_tmp,
            status,
            sx, sy, sz, sh,
            grid.sorted_indices,
            grid.bucket_start,
            grid.bucket_end,
            grid.xmin, grid.ymin, grid.zmin,
            grid.inv_dx, grid.inv_dy, grid.inv_dz,
            grid.nx, grid.ny, grid.nz,
            lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
            min_spacing_factor,
            max_search_r;
            ndrange = n,
        )
        reject_poisson_neighbors_kernel!(backend)(
            status,
            status_tmp,
            sx, sy, sz, sh,
            grid.sorted_indices,
            grid.bucket_start,
            grid.bucket_end,
            grid.xmin, grid.ymin, grid.zmin,
            grid.inv_dx, grid.inv_dy, grid.inv_dz,
            grid.nx, grid.ny, grid.nz,
            lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
            min_spacing_factor,
            max_search_r;
            ndrange = n,
        )
        status_to_undecided_mask_kernel!(backend)(undecided, status; ndrange = n)
        if Int(sum(undecided)) == 0
            break
        end
    end

    accept_mask = allocate_device(backend, Int32, n)
    status_to_accept_mask_kernel!(backend)(accept_mask, status; ndrange = n)
    prefix_end = cumsum(accept_mask)
    n_acc = Int(sum(accept_mask))

    ax = allocate_device(backend, Float64, n_acc)
    ay = allocate_device(backend, Float64, n_acc)
    az = allocate_device(backend, Float64, n_acc)
    ah = allocate_device(backend, Float64, n_acc)
    if n_acc > 0
        compact_by_mask_4f_kernel!(backend)(ax, ay, az, ah, sx, sy, sz, sh, accept_mask, prefix_end; ndrange = n)
    end
    return (ax, ay, az, ah)
end

@inline function has_forward_cone_occluder_in_grid(
    xi::Float64,
    yi::Float64,
    zi::Float64,
    dx_dir::Float64,
    dy_dir::Float64,
    dz_dir::Float64,
    self_idx::Int32,
    cone_radius::Float64,
    cos_cone::Float64,
    px,
    py,
    pz,
    sorted_indices,
    bucket_start,
    bucket_end,
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    periodic_x::Bool,
    periodic_y::Bool,
    periodic_z::Bool,
)
    @inbounds begin
        bx = grid_bucket_coord(xi, gxmin, ginv_dx, gnx, periodic_x)
        by = grid_bucket_coord(yi, gymin, ginv_dy, gny, periodic_y)
        bz = grid_bucket_coord(zi, gzmin, ginv_dz, gnz, periodic_z)

        rx = Int32(ceil(Int, cone_radius * ginv_dx))
        ry = Int32(ceil(Int, cone_radius * ginv_dy))
        rz = Int32(ceil(Int, cone_radius * ginv_dz))

        dx_lo = periodic_x ? max(-rx, -gnx) : max(-rx, -bx)
        dx_hi = periodic_x ? min(rx, gnx) : min(rx, gnx - Int32(1) - bx)
        dy_lo = periodic_y ? max(-ry, -gny) : max(-ry, -by)
        dy_hi = periodic_y ? min(ry, gny) : min(ry, gny - Int32(1) - by)
        dz_lo = periodic_z ? max(-rz, -gnz) : max(-rz, -bz)
        dz_hi = periodic_z ? min(rz, gnz) : min(rz, gnz - Int32(1) - bz)

        r2_max = cone_radius * cone_radius
        for dz in dz_lo:dz_hi
            vz = bz + dz
            wz = periodic_z ? mod(vz, gnz) : vz
            for dy in dy_lo:dy_hi
                vy = by + dy
                wy = periodic_y ? mod(vy, gny) : vy
                for dx in dx_lo:dx_hi
                    vx = bx + dx
                    wx = periodic_x ? mod(vx, gnx) : vx
                    b = flat_bucket_index(wx, wy, wz, gnx, gny)
                    bs = bucket_start[b]
                    be = bucket_end[b]
                    if bs <= Int32(0)
                        continue
                    end
                    for s in bs:be
                        k = sorted_indices[s]
                        if k == self_idx
                            continue
                        end
                        ddx = minimum_image_delta(px[k] - xi, lx, periodic_x)
                        ddy = minimum_image_delta(py[k] - yi, ly, periodic_y)
                        ddz = minimum_image_delta(pz[k] - zi, lz, periodic_z)
                        d2 = ddx * ddx + ddy * ddy + ddz * ddz
                        if d2 <= 1.0e-24 || d2 > r2_max
                            continue
                        end
                        proj = ddx * dx_dir + ddy * dy_dir + ddz * dz_dir
                        if proj > 0.0 && (proj * proj > cos_cone * cos_cone * d2)
                            return true
                        end
                    end
                end
            end
        end
        return false
    end
end

@kernel function propose_virtual_ambient_kernel!(
    cand_x,
    cand_y,
    cand_z,
    cand_h,
    valid_mask,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(cell_h),
    @Const(sorted_indices),
    @Const(bucket_start),
    @Const(bucket_end),
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    mode::Int32,
    n_dirs::Int32,
    alpha_clip::Float64,
    clear_factor::Float64,
    growth_rate::Float64,
    h_max::Float64,
    h_max_active::Float64,
    max_search_r::Float64,
)
    tid = Int32(@index(Global))
    @inbounds begin
        zero_based = tid - Int32(1)
        c = div(zero_based, n_dirs) + Int32(1)
        d = rem(zero_based, n_dirs) + Int32(1)

        hi = cell_h[c]
        dx, dy, dz = ambient_stencil_direction(mode, d)
        step = alpha_clip * hi
        qx = wrap_periodic_coord(gen_x[c] + step * dx, domain.xmin, domain.xmax, domain.periodic_x)
        qy = wrap_periodic_coord(gen_y[c] + step * dy, domain.ymin, domain.ymax, domain.periodic_y)
        qz = wrap_periodic_coord(gen_z[c] + step * dz, domain.zmin, domain.zmax, domain.periodic_z)
        hq = min((1.0 + growth_rate) * hi, h_max)

        if !point_inside_domain_and_sdf(domain, sdf, qx, qy, qz)
            valid_mask[tid] = Int32(0)
            return
        end

        phi_q, gxq, gyq, gzq = eval_sdf(sdf, qx, qy, qz)
        if isfinite(phi_q)
            if phi_q < 0.45 * hi
                valid_mask[tid] = Int32(0)
                return
            end
            if phi_q < 4.0 * hi && (dx * gxq + dy * gyq + dz * gzq) < -0.25
                valid_mask[tid] = Int32(0)
                return
            end
            for s_frac in (0.5, 1.5, 2.25, 3.0)
                tx = wrap_periodic_coord(gen_x[c] + (s_frac * step) * dx, domain.xmin, domain.xmax, domain.periodic_x)
                ty = wrap_periodic_coord(gen_y[c] + (s_frac * step) * dy, domain.ymin, domain.ymax, domain.periodic_y)
                tz = wrap_periodic_coord(gen_z[c] + (s_frac * step) * dz, domain.zmin, domain.zmax, domain.periodic_z)
                phi_t, _, _, _ = eval_sdf(sdf, tx, ty, tz)
                if phi_t <= 0.25 * hi
                    valid_mask[tid] = Int32(0)
                    return
                end
            end
        end

        cos_cone = mode == Int32(3) ? 0.72 : 0.76
        cone_r = max(3.2 * max(hi, hq), 2.5 * h_max_active)
        occluded = has_forward_cone_occluder_in_grid(
            gen_x[c], gen_y[c], gen_z[c],
            dx, dy, dz,
            c, cone_r, cos_cone,
            gen_x, gen_y, gen_z,
            sorted_indices, bucket_start, bucket_end,
            gxmin, gymin, gzmin,
            ginv_dx, ginv_dy, ginv_dz,
            gnx, gny, gnz,
            lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
        )
        if occluded
            valid_mask[tid] = Int32(0)
            return
        end

        too_close = has_nearby_point_in_grid(
            qx, qy, qz, hq,
            clear_factor, max_search_r,
            gen_x, gen_y, gen_z, cell_h,
            sorted_indices, bucket_start, bucket_end,
            gxmin, gymin, gzmin,
            ginv_dx, ginv_dy, ginv_dz,
            gnx, gny, gnz,
            lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
        )
        if too_close
            valid_mask[tid] = Int32(0)
            return
        end

        cand_x[tid] = qx
        cand_y[tid] = qy
        cand_z[tid] = qz
        cand_h[tid] = hq
        valid_mask[tid] = Int32(1)
    end
end

"""
    update_virtual_ambient_sites!(active, domain, sdf, config) -> Int

Generate a deterministic, Morton-deduplicated 1-ring of virtual ambient sites
surrounding all open frontier directions of `active` on-device and store them
in `(active.amb_x, active.amb_y, active.amb_z)`. When opposing fronts enter
neighbor range, real fluid generators automatically reject intermediate virtual
sites so opposing fronts weld seamlessly without special stitching logic.
"""
function update_virtual_ambient_sites!(
    active::ActiveSetState,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    n_cells = length(active.gen_x)
    mode, n_dirs = ambient_stencil_mode(domain)
    if n_cells == 0 || n_dirs == Int32(0)
        active.amb_x = zeros_device(backend, Float64, 0)
        active.amb_y = zeros_device(backend, Float64, 0)
        active.amb_z = zeros_device(backend, Float64, 0)
        return 0
    end

    grid = build_spatial_grid(backend, active.gen_x, active.gen_y, active.gen_z, domain; target_per_cell = 4.0)
    h_max_active = min(Float64(maximum(active.cell_h)) * (1.0 + config.growth_rate), config.h_max)
    max_search_r = config.ambient_clear_factor * h_max_active * (1.0 + 1.0e-9)

    lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
    ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
    lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

    n_cand = n_cells * Int(n_dirs)
    cand_x = allocate_device(backend, Float64, n_cand)
    cand_y = allocate_device(backend, Float64, n_cand)
    cand_z = allocate_device(backend, Float64, n_cand)
    cand_h = allocate_device(backend, Float64, n_cand)
    valid_mask = zeros_device(backend, Int32, n_cand)

    propose_virtual_ambient_kernel!(backend)(
        cand_x, cand_y, cand_z, cand_h, valid_mask,
        active.gen_x, active.gen_y, active.gen_z, active.cell_h,
        grid.sorted_indices, grid.bucket_start, grid.bucket_end,
        grid.xmin, grid.ymin, grid.zmin,
        grid.inv_dx, grid.inv_dy, grid.inv_dz,
        grid.nx, grid.ny, grid.nz,
        lx, ly, lz,
        domain, sdf,
        mode, n_dirs,
        config.ambient_clip_factor,
        config.ambient_clear_factor,
        config.growth_rate,
        config.h_max,
        h_max_active,
        max_search_r;
        ndrange = n_cand,
    )

    prefix_end = cumsum(valid_mask)
    n_valid = Int(sum(valid_mask))
    if n_valid == 0
        active.amb_x = zeros_device(backend, Float64, 0)
        active.amb_y = zeros_device(backend, Float64, 0)
        active.amb_z = zeros_device(backend, Float64, 0)
        return 0
    end

    vx = allocate_device(backend, Float64, n_valid)
    vy = allocate_device(backend, Float64, n_valid)
    vz = allocate_device(backend, Float64, n_valid)
    vh = allocate_device(backend, Float64, n_valid)
    compact_by_mask_4f_kernel!(backend)(vx, vy, vz, vh, cand_x, cand_y, cand_z, cand_h, valid_mask, prefix_end; ndrange = n_cand)

    amb_dedup = max(0.60, config.dedup_factor)
    wq = max(0.05 * config.h0, 1.0e-6)
    ax, ay, az, _ = morton_poisson_disk_filter(vx, vy, vz, vh, domain; min_spacing_factor = amb_dedup, world_quantum = wq)
    active.amb_x = ax
    active.amb_y = ay
    active.amb_z = az
    return length(ax)
end

function _append_fibonacci_sphere_shell!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    cx::Float64,
    cy::Float64,
    cz::Float64,
    radius::Float64,
    h_layer::Float64,
)
    n_pts = max(12, round(Int, 4.0 * pi * radius * radius / (0.8660254037844386 * h_layer * h_layer)))
    golden_angle = pi * (3.0 - sqrt(5.0))
    for k in 0:(n_pts - 1)
        y_u = 1.0 - 2.0 * (Float64(k) + 0.5) / Float64(n_pts)
        r_xy = sqrt(max(0.0, 1.0 - y_u * y_u))
        theta = golden_angle * Float64(k)
        push!(xs, cx + radius * r_xy * cos(theta))
        push!(ys, cy + radius * y_u)
        push!(zs, cz + radius * r_xy * sin(theta))
        push!(hs, h_layer)
    end
    return nothing
end

function _append_cylinder_shell!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    cx::Float64,
    cy::Float64,
    cz::Float64,
    ax::Float64,
    ay::Float64,
    az::Float64,
    radius::Float64,
    h_layer::Float64,
    s_min::Float64,
    s_max::Float64,
    layer_idx::Int,
)
    tx, ty, tz = abs(ax) < 0.9 ? (1.0, 0.0, 0.0) : (0.0, 1.0, 0.0)
    ux = ay * tz - az * ty
    uy = az * tx - ax * tz
    uz = ax * ty - ay * tx
    inv_u = 1.0 / sqrt(ux * ux + uy * uy + uz * uz)
    ux *= inv_u; uy *= inv_u; uz *= inv_u
    vx = ay * uz - az * uy
    vy = az * ux - ax * uz
    vz = ax * uy - ay * ux

    span_s = max(s_max - s_min, 0.0)
    nz = span_s <= 1.25 * h_layer ? 1 : max(1, round(Int, span_s / h_layer))
    n_theta = max(8, round(Int, 2.0 * pi * radius / h_layer))
    dtheta = 2.0 * pi / Float64(n_theta)
    ds = span_s / Float64(nz)

    for iz in 0:(nz - 1)
        s_val = nz == 1 ? 0.5 * (s_min + s_max) : (s_min + (Float64(iz) + 0.5) * ds)
        phase = 0.5 * dtheta * Float64(mod(layer_idx + iz, 2))
        for it in 0:(n_theta - 1)
            th = Float64(it) * dtheta + phase
            ct = cos(th)
            st = sin(th)
            px = cx + s_val * ax + radius * (ct * ux + st * vx)
            py = cy + s_val * ay + radius * (ct * uy + st * vy)
            pz = cz + s_val * az + radius * (ct * uz + st * vz)
            push!(xs, px)
            push!(ys, py)
            push!(zs, pz)
            push!(hs, h_layer)
        end
    end
    return nothing
end

function _seed_sdf_component_shells!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    sdf::CapsuleObstacleSDF,
    domain::AbstractDomain,
    config::ActiveSetConfig,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    h = config.h0
    r_off = 0.5 * h
    for layer in 1:Int(config.collar_layers)
        r_cur = sdf.radius + r_off
        if sdf.half_length > 0.0
            _append_cylinder_shell!(
                xs, ys, zs, hs,
                0.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                r_cur, h,
                -sdf.half_length, sdf.half_length,
                layer,
            )
        end
        tmp_x = Float64[]; tmp_y = Float64[]; tmp_z = Float64[]; tmp_h = Float64[]
        _append_fibonacci_sphere_shell!(tmp_x, tmp_y, tmp_z, tmp_h, 0.0, 0.0, 0.0, r_cur, h)
        for i in eachindex(tmp_x)
            if tmp_x[i] >= 0.0
                push!(xs, tmp_x[i] + sdf.half_length)
                push!(ys, tmp_y[i])
                push!(zs, tmp_z[i])
                push!(hs, tmp_h[i])
            else
                push!(xs, tmp_x[i] - sdf.half_length)
                push!(ys, tmp_y[i])
                push!(zs, tmp_z[i])
                push!(hs, tmp_h[i])
            end
        end
        h_next = min(h * (1.0 + config.growth_rate), config.h_max)
        r_off += 0.5 * (h + h_next)
        h = h_next
    end
    return nothing
end

function _seed_sdf_component_shells!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    sdf::StadiumObstacleSDF,
    domain::AbstractDomain,
    config::ActiveSetConfig,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    z_lo, z_hi = if axial_bounds !== nothing
        axial_bounds
    elseif !is_unbounded_z(domain)
        (domain.zmin, domain.zmax)
    else
        (-2.0 * sdf.radius, 2.0 * sdf.radius)
    end
    span_z = max(z_hi - z_lo, 0.0)
    h = config.h0
    r_off = 0.5 * h
    for layer in 1:Int(config.collar_layers)
        r_cur = sdf.radius + r_off
        nz = span_z <= 1.5 * h ? 1 : max(1, round(Int, span_z / h))
        dz = span_z / Float64(nz)
        perim = 4.0 * sdf.half_length + 2.0 * π * r_cur
        n_per = max(12, round(Int, perim / h))
        ds = perim / Float64(n_per)
        s_shift = isodd(layer) ? 0.0 : 0.5 * ds

        l_flat = 2.0 * sdf.half_length
        l_arc = π * r_cur

        for iz in 0:(nz - 1)
            z_val = z_lo + (Float64(iz) + 0.5) * dz
            for ip in 0:(n_per - 1)
                s = mod(Float64(ip) * ds + s_shift, perim)
                if s < l_flat
                    px = -sdf.half_length + s
                    py = r_cur
                elseif s < l_flat + l_arc
                    ang = 0.5 * π - (s - l_flat) / r_cur
                    px = sdf.half_length + r_cur * cos(ang)
                    py = r_cur * sin(ang)
                elseif s < 2.0 * l_flat + l_arc
                    px = sdf.half_length - (s - l_flat - l_arc)
                    py = -r_cur
                else
                    ang = -0.5 * π - (s - 2.0 * l_flat - l_arc) / r_cur
                    px = -sdf.half_length + r_cur * cos(ang)
                    py = r_cur * sin(ang)
                end
                push!(xs, px)
                push!(ys, py)
                push!(zs, z_val)
                push!(hs, h)
            end
        end
        h_next = min(h * (1.0 + config.growth_rate), config.h_max)
        r_off += 0.5 * (h + h_next)
        h = h_next
    end
    return nothing
end

function _seed_sdf_component_shells!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    rb::RigidBodySDF,
    domain::AbstractDomain,
    config::ActiveSetConfig,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    lx = Float64[]; ly = Float64[]; lz = Float64[]; lh = Float64[]
    _seed_sdf_component_shells!(lx, ly, lz, lh, rb.inner, domain, config, axial_bounds)
    for i in eachindex(lx)
        wx, wy, wz = quat_rotate_vec(rb.quat, lx[i], ly[i], lz[i])
        push!(xs, rb.cx + wx)
        push!(ys, rb.cy + wy)
        push!(zs, rb.cz + wz)
        push!(hs, lh[i])
    end
    return nothing
end

function _seed_sdf_component_shells!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    sdf::SphereObstacleSDF,
    domain::AbstractDomain,
    config::ActiveSetConfig,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    h = config.h0
    r_off = 0.5 * h
    for _ in 1:Int(config.collar_layers)
        _append_fibonacci_sphere_shell!(xs, ys, zs, hs, sdf.cx, sdf.cy, sdf.cz, sdf.radius + r_off, h)
        h_next = min(h * (1.0 + config.growth_rate), config.h_max)
        r_off += 0.5 * (h + h_next)
        h = h_next
    end
    return nothing
end

function _cylinder_axial_span(
    sdf::Union{CylinderObstacleSDF, CylinderDuctSDF},
    domain::AbstractDomain,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    if axial_bounds !== nothing
        return axial_bounds
    end
    if abs(sdf.az) > 0.9 && !is_unbounded_z(domain)
        return (domain.zmin - sdf.cz, domain.zmax - sdf.cz)
    elseif abs(sdf.ay) > 0.9 && !is_unbounded_y(domain)
        return (domain.ymin - sdf.cy, domain.ymax - sdf.cy)
    elseif abs(sdf.ax) > 0.9 && !is_unbounded_x(domain)
        return (domain.xmin - sdf.cx, domain.xmax - sdf.cx)
    else
        return (-2.0 * sdf.radius, 2.0 * sdf.radius)
    end
end

function _seed_sdf_component_shells!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    sdf::CylinderObstacleSDF,
    domain::AbstractDomain,
    config::ActiveSetConfig,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    s_min, s_max = _cylinder_axial_span(sdf, domain, axial_bounds)
    h = config.h0
    r_off = 0.5 * h
    for layer in 1:Int(config.collar_layers)
        _append_cylinder_shell!(
            xs, ys, zs, hs,
            sdf.cx, sdf.cy, sdf.cz,
            sdf.ax, sdf.ay, sdf.az,
            sdf.radius + r_off,
            h,
            s_min, s_max,
            layer,
        )
        h_next = min(h * (1.0 + config.growth_rate), config.h_max)
        r_off += 0.5 * (h + h_next)
        h = h_next
    end
    return nothing
end

function _seed_sdf_component_shells!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    sdf::CylinderDuctSDF,
    domain::AbstractDomain,
    config::ActiveSetConfig,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    s_min, s_max = _cylinder_axial_span(sdf, domain, axial_bounds)
    h = config.h0
    r_off = 0.5 * h
    for layer in 1:Int(config.collar_layers)
        r_cur = sdf.radius - r_off
        if r_cur <= 0.35 * h
            if r_cur > -0.25 * h
                span_s = max(s_max - s_min, 0.0)
                ns = max(1, round(Int, span_s / h))
                ds = span_s / Float64(ns)
                for is in 0:(ns - 1)
                    s_val = s_min + (Float64(is) + 0.5) * ds
                    push!(xs, sdf.cx + s_val * sdf.ax)
                    push!(ys, sdf.cy + s_val * sdf.ay)
                    push!(zs, sdf.cz + s_val * sdf.az)
                    push!(hs, h)
                end
            end
            break
        end
        _append_cylinder_shell!(
            xs, ys, zs, hs,
            sdf.cx, sdf.cy, sdf.cz,
            sdf.ax, sdf.ay, sdf.az,
            r_cur,
            h,
            s_min, s_max,
            layer,
        )
        h_next = min(h * (1.0 + config.growth_rate), config.h_max)
        r_off += 0.5 * (h + h_next)
        h = h_next
    end
    return nothing
end

function _seed_sdf_component_shells!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    sdf::CompositeSDF,
    domain::AbstractDomain,
    config::ActiveSetConfig,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    for comp in sdf.components
        _seed_sdf_component_shells!(xs, ys, zs, hs, comp, domain, config, axial_bounds)
    end
    return nothing
end

function _seed_sdf_component_shells!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    ::AbstractFluidSDF,
    domain::AbstractDomain,
    config::ActiveSetConfig,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    return nothing
end

@kernel function filter_valid_fluid_candidates_kernel!(
    valid_mask,
    @Const(cx),
    @Const(cy),
    @Const(cz),
    @Const(ch),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    wall_clear_frac::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        x = cx[i]
        y = cy[i]
        z = cz[i]
        h = ch[i]
        if !point_inside_domain_and_sdf(domain, sdf, x, y, z)
            valid_mask[i] = Int32(0)
            return
        end
        phi, _, _, _ = eval_sdf(sdf, x, y, z)
        valid_mask[i] = (phi >= wall_clear_frac * h) ? Int32(1) : Int32(0)
    end
end

@kernel function fill_sequential_ids_kernel!(ids, start_id::UInt64)
    i = Int32(@index(Global))
    @inbounds ids[i] = start_id + UInt64(i - Int32(1))
end

function _finalize_bootstrap_active_set(
    backend,
    raw_x::Vector{Float64},
    raw_y::Vector{Float64},
    raw_z::Vector{Float64},
    raw_h::Vector{Float64},
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    wall_clear_frac::Float64 = 0.25,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    n_raw = length(raw_x)
    n_raw > 0 || error("Bootstrap produced zero candidate generators.")

    dx_raw = to_device(backend, raw_x)
    dy_raw = to_device(backend, raw_y)
    dz_raw = to_device(backend, raw_z)
    dh_raw = to_device(backend, raw_h)

    valid_mask = zeros_device(backend, Int32, n_raw)
    filter_valid_fluid_candidates_kernel!(backend)(
        valid_mask, dx_raw, dy_raw, dz_raw, dh_raw, domain, sdf, wall_clear_frac; ndrange = n_raw
    )
    prefix_end = cumsum(valid_mask)
    n_valid = Int(sum(valid_mask))
    n_valid > 0 || error("All bootstrap candidates fell outside the fluid domain/SDF.")

    vx = allocate_device(backend, Float64, n_valid)
    vy = allocate_device(backend, Float64, n_valid)
    vz = allocate_device(backend, Float64, n_valid)
    vh = allocate_device(backend, Float64, n_valid)
    compact_by_mask_4f_kernel!(backend)(vx, vy, vz, vh, dx_raw, dy_raw, dz_raw, dh_raw, valid_mask, prefix_end; ndrange = n_raw)

    wq = max(0.05 * config.h0, 1.0e-6)
    gx, gy, gz, ch = morton_poisson_disk_filter(vx, vy, vz, vh, domain; min_spacing_factor = config.dedup_factor, world_quantum = wq)
    n_cells = length(gx)
    ids = allocate_device(backend, UInt64, n_cells)
    fill_sequential_ids_kernel!(backend)(ids, UInt64(1); ndrange = n_cells)
    qsteps = zeros_device(backend, Int32, n_cells)

    active = ActiveSetState(
        gx, gy, gz, ch, ids, qsteps,
        UInt64(n_cells + 1),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
        zeros_device(backend, Float64, 0),
    )

    update_virtual_ambient_sites!(active, domain, sdf, config)

    if config.lloyd_sweeps > Int32(0) && n_cells > 0
        ws = PolyhedronWorkspace(backend, n_cells; max_planes = max_planes, max_vertices = max_vertices)
        metrics = PolyhedronMetrics(backend, n_cells; max_planes = max_planes)
        status = zeros_device(backend, Int32, n_cells)
        h_max_cur = Float64(maximum(active.cell_h))
        h_min_cur = Float64(minimum(active.cell_h))
        r_init = max(12.0 * h_max_cur, 1.0)
        mband = min(3.5 * h_max_cur, 5.0 * h_min_cur)

        for _ in 1:Int(config.lloyd_sweeps)
            build_voronoi_cells!(
                ws, metrics, status,
                active.gen_x, active.gen_y, active.gen_z, domain;
                sdf = sdf,
                mirror_band = mband,
                ambient_x = active.amb_x,
                ambient_y = active.amb_y,
                ambient_z = active.amb_z,
                init_radius = r_init,
            )
            Int(maximum(abs.(status))) == 0 || error("Bootstrap Lloyd Voronoi build failed with non-zero status.")
            lloyd_relax_step!(
                active.gen_x, active.gen_y, active.gen_z, metrics, domain;
                sdf = sdf,
                beta = config.lloyd_beta,
                max_step_fraction = 0.25,
            )
            update_virtual_ambient_sites!(active, domain, sdf, config)
        end
    end

    return active
end

"""
    bootstrap_active_collar(backend, sdf, domain, config; axial_bounds=nothing, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> ActiveSetState

Seed a minimal geometrically graded `config.collar_layers`-layer Voronoi collar
around all solid surfaces in `sdf` via iso-shell Poisson-disk sampling,
deduplicate on-device with Morton keys, perform `config.lloyd_sweeps` bounded
Lloyd regularization sweeps, and populate the 1-ring virtual ambient frontier.
"""
function bootstrap_active_collar(
    backend,
    sdf::AbstractFluidSDF,
    domain::AbstractDomain,
    config::ActiveSetConfig;
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}} = nothing,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    xs = Float64[]
    ys = Float64[]
    zs = Float64[]
    hs = Float64[]
    _seed_sdf_component_shells!(xs, ys, zs, hs, sdf, domain, config, axial_bounds)
    return _finalize_bootstrap_active_set(
        backend, xs, ys, zs, hs, domain, sdf, config;
        max_planes = max_planes,
        max_vertices = max_vertices,
    )
end

"""
    bootstrap_active_region(backend, center, init_radius, domain, config; sdf=EmptySDF(), max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> ActiveSetState

Seed a compact active-set Voronoi cloud covering the spherical or circular-slab
region of radius `init_radius` around `center` plus a graded outer starter
collar of `config.collar_layers` layers (ideal for unbounded blast/acoustic
wave fronts or localized initial disturbances with `EmptySDF()`).
"""
function bootstrap_active_region(
    backend,
    center::NTuple{3, Real},
    init_radius::Real,
    domain::AbstractDomain,
    config::ActiveSetConfig;
    sdf::AbstractFluidSDF = EmptySDF(),
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    cx, cy, cz = Float64(center[1]), Float64(center[2]), Float64(center[3])
    r0 = max(Float64(init_radius), 0.0)
    xs = Float64[]
    ys = Float64[]
    zs = Float64[]
    hs = Float64[]

    is_xy_slab = is_unbounded_x(domain) && is_unbounded_y(domain) && !is_unbounded_z(domain)
    if is_xy_slab
        z_mid = 0.5 * (domain.zmin + domain.zmax)
        push!(xs, cx); push!(ys, cy); push!(zs, z_mid); push!(hs, config.h0)
        r = config.h0
        layer = 1
        while r <= r0 + 1.0e-12
            _append_cylinder_shell!(
                xs, ys, zs, hs,
                cx, cy, z_mid, 0.0, 0.0, 1.0,
                r, config.h0,
                domain.zmin - z_mid, domain.zmax - z_mid,
                layer,
            )
            r += config.h0
            layer += 1
        end
        h = config.h0
        for _ in 1:Int(config.collar_layers)
            h_next = min(h * (1.0 + config.growth_rate), config.h_max)
            r += 0.5 * (h + h_next)
            h = h_next
            _append_cylinder_shell!(
                xs, ys, zs, hs,
                cx, cy, z_mid, 0.0, 0.0, 1.0,
                r, h,
                domain.zmin - z_mid, domain.zmax - z_mid,
                layer,
            )
            layer += 1
        end
    else
        push!(xs, cx); push!(ys, cy); push!(zs, cz); push!(hs, config.h0)
        r = config.h0
        while r <= r0 + 1.0e-12
            _append_fibonacci_sphere_shell!(xs, ys, zs, hs, cx, cy, cz, r, config.h0)
            r += config.h0
        end
        h = config.h0
        for _ in 1:Int(config.collar_layers)
            h_next = min(h * (1.0 + config.growth_rate), config.h_max)
            r += 0.5 * (h + h_next)
            h = h_next
            _append_fibonacci_sphere_shell!(xs, ys, zs, hs, cx, cy, cz, r, h)
        end
    end

    return _finalize_bootstrap_active_set(
        backend, xs, ys, zs, hs, domain, sdf, config;
        max_planes = max_planes,
        max_vertices = max_vertices,
    )
end

"""
    build_active_static_step(active, dt, domain; sdf=EmptySDF(), mirror_band=0.0, target_per_cell=4.0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> MovingVoronoiStep

Construct a static `MovingVoronoiStep` for the zero-outer-box active-set cloud
`active` using its current virtual ambient frontier sites.
"""
function build_active_static_step(
    active::ActiveSetState,
    dt::Float64,
    domain::AbstractDomain;
    sdf::AbstractFluidSDF = EmptySDF(),
    mirror_band::Float64 = 0.0,
    target_per_cell::Float64 = 4.0,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    h_max_cur = length(active.cell_h) > 0 ? Float64(maximum(active.cell_h)) : 1.0
    h_min_cur = length(active.cell_h) > 0 ? Float64(minimum(active.cell_h)) : 1.0
    mband = mirror_band > 0.0 ? mirror_band : min(3.5 * h_max_cur, 5.0 * h_min_cur)
    r_init = max(12.0 * h_max_cur, 1.0)
    return build_static_voronoi_step(
        active.gen_x, active.gen_y, active.gen_z, dt, domain;
        sdf = sdf,
        mirror_band = mband,
        target_per_cell = target_per_cell,
        ambient_x = active.amb_x,
        ambient_y = active.amb_y,
        ambient_z = active.amb_z,
        init_radius = r_init,
        max_planes = max_planes,
        max_vertices = max_vertices,
    )
end

"""
    build_active_moving_step(active, vel_x, vel_y, vel_z, dt, domain; sdf_start=EmptySDF(), sdf_end=sdf_start, sdf_mid=interpolate_sdf(sdf_start, sdf_end, 0.5), wall_margin=0.0, mirror_band=0.0, target_per_cell=4.0, ambient_velocity=(0.0, 0.0, 0.0), pcg_rtol=1.0e-15, pcg_max_iters=0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> MovingVoronoiStep

Construct a moving 3D Voronoi step with exact discrete GCL reconciliation for
the active-set cloud `active` and its virtual ambient frontier sites.
"""
function build_active_moving_step(
    active::ActiveSetState,
    vel_x::AbstractVector{Float64},
    vel_y::AbstractVector{Float64},
    vel_z::AbstractVector{Float64},
    dt::Float64,
    domain::AbstractDomain;
    sdf_start::AbstractFluidSDF = EmptySDF(),
    sdf_end::AbstractFluidSDF = sdf_start,
    sdf_mid::AbstractFluidSDF = interpolate_sdf(sdf_start, sdf_end, 0.5),
    wall_margin::Float64 = 0.0,
    mirror_band::Float64 = 0.0,
    target_per_cell::Float64 = 4.0,
    ambient_velocity::NTuple{3, Float64} = (0.0, 0.0, 0.0),
    pcg_rtol::Float64 = 1.0e-15,
    pcg_max_iters::Integer = 0,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
    preconditioner::Symbol = :auto,
    amg_config::AMGConfig = AMGConfig(),
)
    h_max_cur = length(active.cell_h) > 0 ? Float64(maximum(active.cell_h)) : 1.0
    h_min_cur = length(active.cell_h) > 0 ? Float64(minimum(active.cell_h)) : 1.0
    mband = mirror_band > 0.0 ? mirror_band : min(3.5 * h_max_cur, 5.0 * h_min_cur)
    wmargin = wall_margin > 0.0 ? wall_margin : 0.05 * h_min_cur
    r_init = max(12.0 * h_max_cur, 1.0)
    return build_moving_voronoi_step(
        active.gen_x, active.gen_y, active.gen_z,
        vel_x, vel_y, vel_z,
        dt, domain;
        sdf_start = sdf_start,
        sdf_end = sdf_end,
        sdf_mid = sdf_mid,
        wall_margin = wmargin,
        mirror_band = mband,
        target_per_cell = target_per_cell,
        ambient_x = active.amb_x,
        ambient_y = active.amb_y,
        ambient_z = active.amb_z,
        ambient_velocity = ambient_velocity,
        init_radius = r_init,
        pcg_rtol = pcg_rtol,
        pcg_max_iters = pcg_max_iters,
        max_planes = max_planes,
        max_vertices = max_vertices,
        preconditioner = preconditioner,
        amg_config = amg_config,
    )
end

"""
    commit_active_motion!(active, step; ambient_velocity=(0.0, 0.0, 0.0))

Advance `active`'s generator coordinates to `step.gen_*_end` (and optionally
translate its virtual ambient sites by `step.dt * ambient_velocity`).
"""
function commit_active_motion!(
    active::ActiveSetState,
    step::MovingVoronoiStep;
    ambient_velocity::NTuple{3, Float64} = (0.0, 0.0, 0.0),
)
    copyto!(active.gen_x, step.gen_x_end)
    copyto!(active.gen_y, step.gen_y_end)
    copyto!(active.gen_z, step.gen_z_end)
    if length(active.amb_x) > 0 &&
       (ambient_velocity[1] != 0.0 || ambient_velocity[2] != 0.0 || ambient_velocity[3] != 0.0)
        active.amb_x .+= step.dt * ambient_velocity[1]
        active.amb_y .+= step.dt * ambient_velocity[2]
        active.amb_z .+= step.dt * ambient_velocity[3]
    end
    return active
end

@kernel function compute_perturbation_sensor_kernel!(
    sensor,
    @Const(rho),
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(p),
    @Const(du_dy),
    @Const(du_dz),
    @Const(dv_dx),
    @Const(dv_dz),
    @Const(dw_dx),
    @Const(dw_dy),
    ref::ActiveSetReference,
    inv_gamma::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        ri = max(rho[i], 1.0e-30)
        pi = max(p[i], 1.0e-30)
        sp = abs(pi - ref.p_base) / ref.p_ref

        du = u[i] - ref.u_base
        dv = v[i] - ref.v_base
        dw = w[i] - ref.w_base
        su = sqrt(du * du + dv * dv + dw * dw) / ref.c_ref

        wx = dw_dy[i] - dv_dz[i]
        wy = du_dz[i] - dw_dx[i]
        wz = dv_dx[i] - du_dy[i]
        sw = sqrt(wx * wx + wy * wy + wz * wz) * (ref.L_ref / ref.U_ref)

        ss = abs(inv_gamma * log(pi / ref.p_base) - log(ri / ref.rho_base))

        sensor[i] = max(max(sp, su), max(sw, ss))
    end
end

"""
    compute_perturbation_sensor!(sensor, state, step, eos, ref; prim=nothing, grads=nothing) -> AbstractVector{Float64}

Evaluate the dimensionless active-set perturbation sensor
`S_i = max(|p - p_base|/p_ref, ||u - u_base||/c_ref, ||omega||*L_ref/U_ref, |s - s_base|/c_p)`
on-device for every active cell.
"""
function compute_perturbation_sensor!(
    sensor::AbstractVector{Float64},
    state::EulerState,
    step::MovingVoronoiStep,
    eos::IdealGasEOS,
    ref::ActiveSetReference;
    prim::Union{Nothing, PrimitiveState} = nothing,
    grads::Union{Nothing, PrimitiveGradients} = nothing,
)
    n_cells = length(state)
    n_cells == 0 && return sensor
    backend = KernelAbstractions.get_backend(sensor)
    p_ws = prim === nothing ? PrimitiveState(backend, n_cells) : prim
    if prim === nothing
        conserved_to_primitive!(p_ws, state, eos)
    end
    g_ws = grads === nothing ? PrimitiveGradients(backend, n_cells) : grads
    if grads === nothing
        compute_wlsq_gradients!(
            g_ws,
            p_ws,
            step.graph_mid,
            step.gen_x_mid,
            step.gen_y_mid,
            step.gen_z_mid,
            step.centroid_x_mid,
            step.centroid_y_mid,
            step.centroid_z_mid,
            step.face_dist,
        )
    end
    compute_perturbation_sensor_kernel!(backend)(
        sensor,
        p_ws.rho, p_ws.u, p_ws.v, p_ws.w, p_ws.p,
        g_ws.du_dy, g_ws.du_dz, g_ws.dv_dx, g_ws.dv_dz, g_ws.dw_dx, g_ws.dw_dy,
        ref,
        1.0 / eos.gamma;
        ndrange = n_cells,
    )
    return sensor
end

@kernel function mark_frontier_cells_kernel!(
    is_frontier,
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(face_tag),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        flag = Int32(0)
        for idx in s:e
            if face_tag[cell_face_ids[idx]] == FACE_OPEN
                flag = Int32(1)
                break
            end
        end
        is_frontier[c] = flag
    end
end

@kernel function init_grow_seed_kernel!(
    grow_flag,
    @Const(sensor),
    @Const(is_frontier),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    sdf::AbstractFluidSDF,
    eps_grow::Float64,
    collar_radius::Float64,
    max_wake_distance::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        phi, _, _, _ = eval_sdf(sdf, gen_x[c], gen_y[c], gen_z[c])
        beyond_wake = isfinite(max_wake_distance) && isfinite(phi) && (phi > max_wake_distance)
        trig = !beyond_wake && (sensor[c] > eps_grow)
        if !trig && is_frontier[c] == Int32(1) && isfinite(phi) && (phi <= collar_radius)
            trig = true
        end
        grow_flag[c] = trig ? Int32(1) : Int32(0)
    end
end

@kernel function init_keep_seed_kernel!(
    keep_flag,
    @Const(sensor),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    sdf::AbstractFluidSDF,
    eps_prune::Float64,
    max_wake_distance::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        phi, _, _, _ = eval_sdf(sdf, gen_x[c], gen_y[c], gen_z[c])
        beyond_wake = isfinite(max_wake_distance) && isfinite(phi) && (phi > max_wake_distance)
        keep_flag[c] = (!beyond_wake && sensor[c] > eps_prune) ? Int32(1) : Int32(0)
    end
end

@kernel function dilate_cell_flag_kernel!(
    flag_out,
    @Const(flag_in),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    c = Int32(@index(Global))
    @inbounds begin
        v = flag_in[c]
        if v == Int32(0)
            s = cell_face_offsets[c]
            e = cell_face_offsets[c + Int32(1)] - Int32(1)
            for idx in s:e
                f = cell_face_ids[idx]
                tag = face_tag[f]
                if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                    nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                    if nbr > Int32(0) && flag_in[nbr] == Int32(1)
                        v = Int32(1)
                        break
                    end
                end
            end
        end
        flag_out[c] = v
    end
end

@kernel function detect_sliver_candidates_kernel!(
    sliver_cand,
    @Const(vol),
    @Const(cell_h),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_dist),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    sliver_min_factor::Float64,
    far_coarsen_factor::Float64,
    collar_radius::Float64,
    enable_far_coarsen::Bool,
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        hc = cell_h[c]
        has_int_nbr = false
        has_open = false
        min_d = Inf
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_OPEN
                has_open = true
            elseif tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c
                    has_int_nbr = true
                    df = face_dist[f]
                    if df < min_d
                        min_d = df
                    end
                end
            end
        end
        if !has_int_nbr
            sliver_cand[c] = Int32(0)
            return
        end
        factor = sliver_min_factor
        if enable_far_coarsen && !has_open
            phi, _, _, _ = eval_sdf(sdf, gen_x[c], gen_y[c], gen_z[c])
            if isfinite(phi) && phi > collar_radius
                factor = max(sliver_min_factor, far_coarsen_factor)
            end
        end
        d_floor = factor * hc
        heff = effective_cell_spacing(vol[c], hc, domain)
        is_sliver = (vol[c] <= 0.0) || (min_d < d_floor) || (heff < d_floor)
        sliver_cand[c] = is_sliver ? Int32(1) : Int32(0)
    end
end

@kernel function select_1hop_sliver_winners_kernel!(
    win1,
    @Const(sliver_cand),
    @Const(vol),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    c = Int32(@index(Global))
    @inbounds begin
        if sliver_cand[c] == Int32(0)
            win1[c] = Int32(0)
            return
        end
        vc = vol[c]
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c && sliver_cand[nbr] == Int32(1)
                    vn = vol[nbr]
                    if (vn < vc) || (vn == vc && nbr < c)
                        win1[c] = Int32(0)
                        return
                    end
                end
            end
        end
        win1[c] = Int32(1)
    end
end

@kernel function assign_sliver_donor_kernel!(
    donor_id,
    @Const(win1),
    @Const(vol),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    c = Int32(@index(Global))
    @inbounds begin
        if win1[c] == Int32(1)
            donor_id[c] = Int32(0)
            return
        end
        best = Int32(0)
        best_v = Inf
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c && win1[nbr] == Int32(1)
                    vn = vol[nbr]
                    if (best == Int32(0)) || (vn < best_v) || (vn == best_v && nbr < best)
                        best = nbr
                        best_v = vn
                    end
                end
            end
        end
        donor_id[c] = best
    end
end

@kernel function select_2hop_sliver_winners_kernel!(
    delete_mask,
    @Const(win1),
    @Const(donor_id),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    c = Int32(@index(Global))
    @inbounds begin
        if win1[c] == Int32(0)
            delete_mask[c] = Int32(0)
            return
        end
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c && donor_id[nbr] != c
                    delete_mask[c] = Int32(0)
                    return
                end
            end
        end
        delete_mask[c] = Int32(1)
    end
end

@kernel function invert_mask_kernel!(keep_mask, @Const(del_mask))
    i = Int32(@index(Global))
    @inbounds keep_mask[i] = del_mask[i] == Int32(0) ? Int32(1) : Int32(0)
end

@kernel function build_old_to_new_map_kernel!(old_to_new, @Const(keep_mask), @Const(keep_end))
    i = Int32(@index(Global))
    @inbounds old_to_new[i] = keep_mask[i] == Int32(1) ? keep_end[i] : Int32(0)
end

@kernel function compute_deleted_gain_sum_kernel!(
    del_gain_sum,
    @Const(del_mask),
    @Const(old_to_new),
    @Const(vol_pre),
    @Const(vol_post),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    d = Int32(@index(Global))
    @inbounds begin
        if del_mask[d] == Int32(0)
            del_gain_sum[d] = 0.0
            return
        end
        s = cell_face_offsets[d]
        e = cell_face_offsets[d + Int32(1)] - Int32(1)
        acc = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != d
                    kn = old_to_new[nbr]
                    if kn > Int32(0)
                        acc += max(vol_post[kn] - vol_pre[nbr], 0.0)
                    end
                end
            end
        end
        del_gain_sum[d] = acc
    end
end

@kernel function redistribute_deleted_slivers_kernel!(
    rho_out,
    rhou_out,
    rhov_out,
    rhow_out,
    rhoE_out,
    @Const(rho_in),
    @Const(rhou_in),
    @Const(rhov_in),
    @Const(rhow_in),
    @Const(rhoE_in),
    @Const(keep_mask),
    @Const(old_to_new),
    @Const(del_mask),
    @Const(del_gain_sum),
    @Const(vol_pre),
    @Const(vol_post),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    k = Int32(@index(Global))
    @inbounds begin
        if keep_mask[k] == Int32(0)
            return
        end
        kn = old_to_new[k]
        v0 = vol_pre[k]
        v1 = vol_post[kn]
        dv = max(v1 - v0, 0.0)

        m_r = v0 * rho_in[k]
        m_u = v0 * rhou_in[k]
        m_v = v0 * rhov_in[k]
        m_w = v0 * rhow_in[k]
        m_e = v0 * rhoE_in[k]

        donor = Int32(0)
        s = cell_face_offsets[k]
        e = cell_face_offsets[k + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != k && del_mask[nbr] == Int32(1)
                    donor = nbr
                    break
                end
            end
        end

        if donor > Int32(0) && dv > 0.0 && vol_pre[donor] > 0.0
            sd = del_gain_sum[donor]
            w_vol = sd > 0.0 ? (vol_pre[donor] * (dv / sd)) : dv
            v_eff = v0 + w_vol
            inv_veff = 1.0 / max(v_eff, 1.0e-30)
            rho_out[kn] = (m_r + w_vol * rho_in[donor]) * inv_veff
            rhou_out[kn] = (m_u + w_vol * rhou_in[donor]) * inv_veff
            rhov_out[kn] = (m_v + w_vol * rhov_in[donor]) * inv_veff
            rhow_out[kn] = (m_w + w_vol * rhow_in[donor]) * inv_veff
            rhoE_out[kn] = (m_e + w_vol * rhoE_in[donor]) * inv_veff
        else
            rho_out[kn] = rho_in[k]
            rhou_out[kn] = rhou_in[k]
            rhov_out[kn] = rhov_in[k]
            rhow_out[kn] = rhow_in[k]
            rhoE_out[kn] = rhoE_in[k]
        end
    end
end

"""
    cull_sliver_cells!(active, state, domain, sdf, config; max_passes=4, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, Int)

Detect sliver cells violating `config.sliver_min_factor * cell_h`, delete a
deterministic 2-hop independent set on-device while holding virtual ambient
sites fixed, and conservatively redistribute `V_del * U_del` among immediate
Voronoi neighbors weighted by each neighbor's exact post-deletion volume gain
`dV_k`. Returns `(new_state, n_merged)`.
"""
function cull_sliver_cells!(
    active::ActiveSetState,
    state::EulerState,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    enable_far_coarsen::Bool = true,
    max_passes::Integer = 4,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    cur_state = state
    total_merged = 0
    collar_r = active_collar_radius(config)

    for _ in 1:Int(max_passes)
        n_cells = length(active.gen_x)
        n_cells <= 4 && break

        step_pre = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        graph_pre = step_pre.graph_mid
        vol_pre = step_pre.vol_mid

        sliver_cand = zeros_device(backend, Int32, n_cells)
        detect_sliver_candidates_kernel!(backend)(
            sliver_cand,
            vol_pre,
            active.cell_h,
            active.gen_x,
            active.gen_y,
            active.gen_z,
            graph_pre.cell_face_offsets,
            graph_pre.cell_face_ids,
            graph_pre.cell_face_sign,
            graph_pre.face_owner,
            graph_pre.face_neighbor,
            graph_pre.face_tag,
            step_pre.face_dist,
            domain,
            sdf,
            config.sliver_min_factor,
            config.far_coarsen_factor,
            collar_r,
            enable_far_coarsen;
            ndrange = n_cells,
        )
        if Int(sum(sliver_cand)) == 0
            break
        end

        win1 = zeros_device(backend, Int32, n_cells)
        select_1hop_sliver_winners_kernel!(backend)(
            win1,
            sliver_cand,
            vol_pre,
            graph_pre.cell_face_offsets,
            graph_pre.cell_face_ids,
            graph_pre.cell_face_sign,
            graph_pre.face_owner,
            graph_pre.face_neighbor,
            graph_pre.face_tag;
            ndrange = n_cells,
        )

        donor_id = zeros_device(backend, Int32, n_cells)
        assign_sliver_donor_kernel!(backend)(
            donor_id,
            win1,
            vol_pre,
            graph_pre.cell_face_offsets,
            graph_pre.cell_face_ids,
            graph_pre.cell_face_sign,
            graph_pre.face_owner,
            graph_pre.face_neighbor,
            graph_pre.face_tag;
            ndrange = n_cells,
        )

        del_mask = zeros_device(backend, Int32, n_cells)
        select_2hop_sliver_winners_kernel!(backend)(
            del_mask,
            win1,
            donor_id,
            graph_pre.cell_face_offsets,
            graph_pre.cell_face_ids,
            graph_pre.cell_face_sign,
            graph_pre.face_owner,
            graph_pre.face_neighbor,
            graph_pre.face_tag;
            ndrange = n_cells,
        )

        n_del = Int(sum(del_mask))
        n_del == 0 && break

        keep_mask = allocate_device(backend, Int32, n_cells)
        invert_mask_kernel!(backend)(keep_mask, del_mask; ndrange = n_cells)
        keep_end = cumsum(keep_mask)
        n_keep = Int(sum(keep_mask))
        n_keep == 0 && break

        old_to_new = allocate_device(backend, Int32, n_cells)
        build_old_to_new_map_kernel!(backend)(old_to_new, keep_mask, keep_end; ndrange = n_cells)

        new_gx = allocate_device(backend, Float64, n_keep)
        new_gy = allocate_device(backend, Float64, n_keep)
        new_gz = allocate_device(backend, Float64, n_keep)
        new_ch = allocate_device(backend, Float64, n_keep)
        new_id = allocate_device(backend, UInt64, n_keep)
        new_qs = allocate_device(backend, Int32, n_keep)

        compact_by_mask_4f_kernel!(backend)(
            new_gx, new_gy, new_gz, new_ch,
            active.gen_x, active.gen_y, active.gen_z, active.cell_h,
            keep_mask, keep_end;
            ndrange = n_cells,
        )
        compact_by_mask_u64_kernel!(backend)(new_id, active.gen_id, keep_mask, keep_end; ndrange = n_cells)
        compact_by_mask_i32_kernel!(backend)(new_qs, active.quiescent_steps, keep_mask, keep_end; ndrange = n_cells)

        active.gen_x = new_gx
        active.gen_y = new_gy
        active.gen_z = new_gz
        active.cell_h = new_ch
        active.gen_id = new_id
        active.quiescent_steps = new_qs

        step_post = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        vol_post = step_post.vol_mid

        del_gain_sum = zeros_device(backend, Float64, n_cells)
        compute_deleted_gain_sum_kernel!(backend)(
            del_gain_sum,
            del_mask,
            old_to_new,
            vol_pre,
            vol_post,
            graph_pre.cell_face_offsets,
            graph_pre.cell_face_ids,
            graph_pre.cell_face_sign,
            graph_pre.face_owner,
            graph_pre.face_neighbor,
            graph_pre.face_tag;
            ndrange = n_cells,
        )

        next_state = EulerState(backend, n_keep)
        redistribute_deleted_slivers_kernel!(backend)(
            next_state.rho, next_state.rhou, next_state.rhov, next_state.rhow, next_state.rhoE,
            cur_state.rho, cur_state.rhou, cur_state.rhov, cur_state.rhow, cur_state.rhoE,
            keep_mask, old_to_new, del_mask, del_gain_sum,
            vol_pre, vol_post,
            graph_pre.cell_face_offsets,
            graph_pre.cell_face_ids,
            graph_pre.cell_face_sign,
            graph_pre.face_owner,
            graph_pre.face_neighbor,
            graph_pre.face_tag;
            ndrange = n_cells,
        )

        cur_state = next_state
        total_merged += n_del
    end

    return (cur_state, total_merged)
end

@kernel function propose_frontier_spawn_kernel!(
    cand_x,
    cand_y,
    cand_z,
    cand_h,
    valid_mask,
    @Const(face_owner),
    @Const(face_tag),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(grow_flag),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(cell_h),
    @Const(sorted_indices),
    @Const(bucket_start),
    @Const(bucket_end),
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig,
    collar_radius::Float64,
    max_search_r::Float64,
)
    f = Int32(@index(Global))
    @inbounds begin
        if face_tag[f] != FACE_OPEN
            valid_mask[f] = Int32(0)
            return
        end
        c = face_owner[f]
        if grow_flag[c] == Int32(0)
            valid_mask[f] = Int32(0)
            return
        end

        hc = cell_h[c]
        nx = face_nx[f]
        ny = face_ny[f]
        nz = face_nz[f]
        if !is_unbounded_x(domain) && !domain.periodic_x
            nx = 0.0
        end
        if !is_unbounded_y(domain) && !domain.periodic_y
            ny = 0.0
        end
        if !is_unbounded_z(domain) && !domain.periodic_z
            nz = 0.0
        end
        nmag = sqrt(nx * nx + ny * ny + nz * nz)
        if nmag < 1.0e-6
            valid_mask[f] = Int32(0)
            return
        end
        inv_nm = 1.0 / nmag
        nx *= inv_nm
        ny *= inv_nm
        nz *= inv_nm

        h_grow = min((1.0 + config.growth_rate) * hc, config.h_max)
        probe_x = wrap_periodic_coord(gen_x[c] + 0.5 * (hc + h_grow) * nx, domain.xmin, domain.xmax, domain.periodic_x)
        probe_y = wrap_periodic_coord(gen_y[c] + 0.5 * (hc + h_grow) * ny, domain.ymin, domain.ymax, domain.periodic_y)
        probe_z = wrap_periodic_coord(gen_z[c] + 0.5 * (hc + h_grow) * nz, domain.zmin, domain.zmax, domain.periodic_z)

        phi_probe, _, _, _ = eval_sdf(sdf, probe_x, probe_y, probe_z)
        h_new = (isfinite(phi_probe) && phi_probe <= collar_radius) ? target_spacing_for_phi(max(phi_probe, 0.0), config) : h_grow
        step_dist = 0.5 * (hc + h_new)

        qx = wrap_periodic_coord(gen_x[c] + step_dist * nx, domain.xmin, domain.xmax, domain.periodic_x)
        qy = wrap_periodic_coord(gen_y[c] + step_dist * ny, domain.ymin, domain.ymax, domain.periodic_y)
        qz = wrap_periodic_coord(gen_z[c] + step_dist * nz, domain.zmin, domain.zmax, domain.periodic_z)

        if !point_inside_domain_and_sdf(domain, sdf, qx, qy, qz)
            valid_mask[f] = Int32(0)
            return
        end

        phi_q, _, _, _ = eval_sdf(sdf, qx, qy, qz)
        if phi_q < 0.35 * h_new
            valid_mask[f] = Int32(0)
            return
        end

        too_close = has_nearby_point_in_grid(
            qx, qy, qz, h_new,
            config.dedup_factor, max_search_r,
            gen_x, gen_y, gen_z, cell_h,
            sorted_indices, bucket_start, bucket_end,
            gxmin, gymin, gzmin,
            ginv_dx, ginv_dy, ginv_dz,
            gnx, gny, gnz,
            lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
        )
        if too_close
            valid_mask[f] = Int32(0)
            return
        end

        cand_x[f] = qx
        cand_y[f] = qy
        cand_z[f] = qz
        cand_h[f] = h_new
        valid_mask[f] = Int32(1)
    end
end

@kernel function propose_body_refine_kernel!(
    cand_x,
    cand_y,
    cand_z,
    cand_h,
    valid_mask,
    cell_h_updated,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(cell_h),
    @Const(vol),
    @Const(sorted_indices),
    @Const(bucket_start),
    @Const(bucket_end),
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig,
    collar_radius::Float64,
    max_search_r::Float64,
    enable_far_coarsen::Bool,
)
    c = Int32(@index(Global))
    @inbounds begin
        x = gen_x[c]
        y = gen_y[c]
        z = gen_z[c]
        hc = cell_h[c]
        phi, gx, gy, gz = eval_sdf(sdf, x, y, z)
        if !isfinite(phi)
            cell_h_updated[c] = hc
            valid_mask[c] = Int32(0)
            return
        end

        h_tgt = target_spacing_for_phi(phi, config)
        if phi > collar_radius
            cell_h_updated[c] = enable_far_coarsen ? min(h_tgt, max(hc, hc * 1.15)) : hc
            valid_mask[c] = Int32(0)
            return
        end

        cell_h_updated[c] = min(hc, h_tgt)
        heff = effective_cell_spacing(vol[c], hc, domain)
        if heff <= 1.75 * h_tgt
            valid_mask[c] = Int32(0)
            return
        end

        shift = 0.65 * h_tgt
        qx = wrap_periodic_coord(x - shift * gx, domain.xmin, domain.xmax, domain.periodic_x)
        qy = wrap_periodic_coord(y - shift * gy, domain.ymin, domain.ymax, domain.periodic_y)
        qz = wrap_periodic_coord(z - shift * gz, domain.zmin, domain.zmax, domain.periodic_z)

        if !point_inside_domain_and_sdf(domain, sdf, qx, qy, qz)
            valid_mask[c] = Int32(0)
            return
        end
        phi_q, _, _, _ = eval_sdf(sdf, qx, qy, qz)
        if phi_q < 0.35 * h_tgt
            valid_mask[c] = Int32(0)
            return
        end

        too_close = has_nearby_point_in_grid(
            qx, qy, qz, h_tgt,
            config.dedup_factor, max_search_r,
            gen_x, gen_y, gen_z, cell_h,
            sorted_indices, bucket_start, bucket_end,
            gxmin, gymin, gzmin,
            ginv_dx, ginv_dy, ginv_dz,
            gnx, gny, gnz,
            lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
        )
        if too_close
            valid_mask[c] = Int32(0)
            return
        end

        cand_x[c] = qx
        cand_y[c] = qy
        cand_z[c] = qz
        cand_h[c] = h_tgt
        valid_mask[c] = Int32(1)
    end
end

@kernel function append_vec_f64_kernel!(dst, @Const(a), @Const(b), na::Int32)
    i = Int32(@index(Global))
    @inbounds begin
        if i <= na
            dst[i] = a[i]
        else
            dst[i] = b[i - na]
        end
    end
end

@kernel function append_ids_kernel!(dst, @Const(old_ids), na::Int32, start_id::UInt64)
    i = Int32(@index(Global))
    @inbounds begin
        if i <= na
            dst[i] = old_ids[i]
        else
            dst[i] = start_id + UInt64(i - na - Int32(1))
        end
    end
end

@kernel function append_quiescent_kernel!(dst, @Const(old_qs), na::Int32)
    i = Int32(@index(Global))
    @inbounds begin
        if i <= na
            dst[i] = old_qs[i]
        else
            dst[i] = Int32(0)
        end
    end
end

@kernel function compute_old_cell_new_area_sum_kernel!(
    old_new_area_sum,
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    n_old::Int32,
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        acc = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > n_old
                    acc += face_area[f]
                end
            end
        end
        old_new_area_sum[c] = acc
    end
end

@kernel function conservative_insertion_remap_kernel!(
    rho_out,
    rhou_out,
    rhov_out,
    rhow_out,
    rhoE_out,
    @Const(rho_old),
    @Const(rhou_old),
    @Const(rhov_old),
    @Const(rhow_old),
    @Const(rhoE_old),
    @Const(vol_pre),
    @Const(vol_post),
    @Const(old_new_area_sum),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    n_old::Int32,
    rho_b::Float64,
    rhou_b::Float64,
    rhov_b::Float64,
    rhow_b::Float64,
    rhoE_b::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        v1 = vol_post[c]
        inv_v1 = 1.0 / max(v1, 1.0e-30)
        if c <= n_old
            v0 = vol_pre[c]
            if v1 > v0
                dv = v1 - v0
                rho_out[c] = (v0 * rho_old[c] + dv * rho_b) * inv_v1
                rhou_out[c] = (v0 * rhou_old[c] + dv * rhou_b) * inv_v1
                rhov_out[c] = (v0 * rhov_old[c] + dv * rhov_b) * inv_v1
                rhow_out[c] = (v0 * rhow_old[c] + dv * rhow_b) * inv_v1
                rhoE_out[c] = (v0 * rhoE_old[c] + dv * rhoE_b) * inv_v1
            else
                rho_out[c] = rho_old[c]
                rhou_out[c] = rhou_old[c]
                rhov_out[c] = rhov_old[c]
                rhow_out[c] = rhow_old[c]
                rhoE_out[c] = rhoE_old[c]
            end
        else
            s = cell_face_offsets[c]
            e = cell_face_offsets[c + Int32(1)] - Int32(1)
            v_in = 0.0
            m_r = 0.0
            m_u = 0.0
            m_v = 0.0
            m_w = 0.0
            m_e = 0.0
            for idx in s:e
                f = cell_face_ids[idx]
                tag = face_tag[f]
                if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                    nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                    if nbr > Int32(0) && nbr <= n_old
                        dv_lost = max(vol_pre[nbr] - vol_post[nbr], 0.0)
                        asum = old_new_area_sum[nbr]
                        if dv_lost > 0.0 && asum > 0.0
                            dv_share = dv_lost * (face_area[f] / asum)
                            v_in += dv_share
                            m_r += dv_share * rho_old[nbr]
                            m_u += dv_share * rhou_old[nbr]
                            m_v += dv_share * rhov_old[nbr]
                            m_w += dv_share * rhow_old[nbr]
                            m_e += dv_share * rhoE_old[nbr]
                        end
                    end
                end
            end
            if v_in <= v1
                v_amb = v1 - v_in
                rho_out[c] = (m_r + v_amb * rho_b) * inv_v1
                rhou_out[c] = (m_u + v_amb * rhou_b) * inv_v1
                rhov_out[c] = (m_v + v_amb * rhov_b) * inv_v1
                rhow_out[c] = (m_w + v_amb * rhow_b) * inv_v1
                rhoE_out[c] = (m_e + v_amb * rhoE_b) * inv_v1
            else
                inv_vin = 1.0 / v_in
                rho_out[c] = m_r * inv_vin
                rhou_out[c] = m_u * inv_vin
                rhov_out[c] = m_v * inv_vin
                rhow_out[c] = m_w * inv_vin
                rhoE_out[c] = m_e * inv_vin
            end
        end
    end
end

@kernel function ambient_volume_exchange_kernel!(
    rho,
    rhou,
    rhov,
    rhow,
    rhoE,
    @Const(vol_pre),
    @Const(vol_post),
    rho_b::Float64,
    rhou_b::Float64,
    rhov_b::Float64,
    rhow_b::Float64,
    rhoE_b::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        v0 = vol_pre[c]
        v1 = vol_post[c]
        if v1 > v0 && v1 > 0.0
            dv = v1 - v0
            inv_v1 = 1.0 / v1
            rho[c] = (v0 * rho[c] + dv * rho_b) * inv_v1
            rhou[c] = (v0 * rhou[c] + dv * rhou_b) * inv_v1
            rhov[c] = (v0 * rhov[c] + dv * rhov_b) * inv_v1
            rhow[c] = (v0 * rhow[c] + dv * rhow_b) * inv_v1
            rhoE[c] = (v0 * rhoE[c] + dv * rhoE_b) * inv_v1
        end
    end
end

@kernel function update_quiescent_and_prune_mask_kernel!(
    quiescent_steps,
    prune_mask,
    @Const(sensor),
    @Const(is_frontier),
    @Const(keep_flag),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    sdf::AbstractFluidSDF,
    eps_prune::Float64,
    hyst_steps::Int32,
    collar_radius::Float64,
    max_wake_distance::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        phi, _, _, _ = eval_sdf(sdf, gen_x[c], gen_y[c], gen_z[c])
        beyond_wake = isfinite(max_wake_distance) && isfinite(phi) && (phi > max_wake_distance)
        if beyond_wake || (sensor[c] < eps_prune)
            q = quiescent_steps[c] + Int32(1)
        else
            q = Int32(0)
        end
        quiescent_steps[c] = q

        can_prune = (is_frontier[c] == Int32(1)) && (keep_flag[c] == Int32(0)) && (q >= hyst_steps)
        if can_prune && isfinite(phi) && (phi <= collar_radius)
            can_prune = false
        end
        prune_mask[c] = can_prune ? Int32(1) : Int32(0)
    end
end

@kernel function clamp_prune_mask_kernel!(prune_mask, @Const(prune_prefix), max_prune::Int32)
    c = Int32(@index(Global))
    @inbounds begin
        if prune_mask[c] == Int32(1) && prune_prefix[c] > max_prune
            prune_mask[c] = Int32(0)
        end
    end
end

@kernel function compact_euler_state_kernel!(
    rho_out,
    rhou_out,
    rhov_out,
    rhow_out,
    rhoE_out,
    @Const(rho_in),
    @Const(rhou_in),
    @Const(rhov_in),
    @Const(rhow_in),
    @Const(rhoE_in),
    @Const(keep_mask),
    @Const(keep_end),
)
    i = Int32(@index(Global))
    @inbounds begin
        if keep_mask[i] == Int32(1)
            p = keep_end[i]
            rho_out[p] = rho_in[i]
            rhou_out[p] = rhou_in[i]
            rhov_out[p] = rhov_in[i]
            rhow_out[p] = rhow_in[i]
            rhoE_out[p] = rhoE_in[i]
        end
    end
end

function _insert_candidates_conservatively!(
    active::ActiveSetState,
    state::EulerState,
    vol_pre::AbstractVector{Float64},
    ins_x::AbstractVector{Float64},
    ins_y::AbstractVector{Float64},
    ins_z::AbstractVector{Float64},
    ins_h::AbstractVector{Float64},
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig,
    eos::IdealGasEOS,
    ref::ActiveSetReference;
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    n_old = length(active.gen_x)
    n_ins = length(ins_x)
    n_ins == 0 && return state
    n_new = n_old + n_ins

    new_gx = allocate_device(backend, Float64, n_new)
    new_gy = allocate_device(backend, Float64, n_new)
    new_gz = allocate_device(backend, Float64, n_new)
    new_ch = allocate_device(backend, Float64, n_new)
    new_id = allocate_device(backend, UInt64, n_new)
    new_qs = allocate_device(backend, Int32, n_new)

    append_vec_f64_kernel!(backend)(new_gx, active.gen_x, ins_x, Int32(n_old); ndrange = n_new)
    append_vec_f64_kernel!(backend)(new_gy, active.gen_y, ins_y, Int32(n_old); ndrange = n_new)
    append_vec_f64_kernel!(backend)(new_gz, active.gen_z, ins_z, Int32(n_old); ndrange = n_new)
    append_vec_f64_kernel!(backend)(new_ch, active.cell_h, ins_h, Int32(n_old); ndrange = n_new)
    append_ids_kernel!(backend)(new_id, active.gen_id, Int32(n_old), active.next_gen_id; ndrange = n_new)
    append_quiescent_kernel!(backend)(new_qs, active.quiescent_steps, Int32(n_old); ndrange = n_new)

    active.gen_x = new_gx
    active.gen_y = new_gy
    active.gen_z = new_gz
    active.cell_h = new_ch
    active.gen_id = new_id
    active.quiescent_steps = new_qs
    active.next_gen_id += UInt64(n_ins)

    update_virtual_ambient_sites!(active, domain, sdf, config)

    step_post = build_active_static_step(
        active, 1.0, domain;
        sdf = sdf,
        max_planes = max_planes,
        max_vertices = max_vertices,
    )
    graph_post = step_post.graph_mid
    vol_post = step_post.vol_mid

    old_new_area_sum = zeros_device(backend, Float64, n_old)
    if n_old > 0
        compute_old_cell_new_area_sum_kernel!(backend)(
            old_new_area_sum,
            graph_post.cell_face_offsets,
            graph_post.cell_face_ids,
            graph_post.cell_face_sign,
            graph_post.face_owner,
            graph_post.face_neighbor,
            graph_post.face_tag,
            graph_post.face_area,
            Int32(n_old);
            ndrange = n_old,
        )
    end

    rho_b = ref.rho_base
    rhou_b = rho_b * ref.u_base
    rhov_b = rho_b * ref.v_base
    rhow_b = rho_b * ref.w_base
    rhoE_b = eos_total_energy(eos, rho_b, ref.u_base, ref.v_base, ref.w_base, ref.p_base)

    next_state = EulerState(backend, n_new)
    conservative_insertion_remap_kernel!(backend)(
        next_state.rho, next_state.rhou, next_state.rhov, next_state.rhow, next_state.rhoE,
        state.rho, state.rhou, state.rhov, state.rhow, state.rhoE,
        vol_pre, vol_post, old_new_area_sum,
        graph_post.cell_face_offsets,
        graph_post.cell_face_ids,
        graph_post.cell_face_sign,
        graph_post.face_owner,
        graph_post.face_neighbor,
        graph_post.face_tag,
        graph_post.face_area,
        Int32(n_old),
        rho_b, rhou_b, rhov_b, rhow_b, rhoE_b;
        ndrange = n_new,
    )
    return next_state
end

"""
    adapt_active_set!(active, state, eos, ref, domain, sdf, config; step=nothing, enable_spawn=true, enable_prune=true, enable_sliver_cull=true, enable_body_refine=true, refresh_ambient=true, min_cells=16, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, ActiveSetAdaptStats)

Execute one full on-device self-growing active-set lifecycle pass at the end of
a time step:
1. Conservative sliver merging/culling (`cull_sliver_cells!`),
2. Dimensionless perturbation sensor evaluation `S_i` and `guard_hops` CSR
   guard-band propagation,
3. Guard-band frontier spawning and optional approaching-body collar refinement
   deduplicated via `morton_poisson_disk_filter` with exact conservative
   Voronoi-insertion state transfer (zero free-stream pressure pulse),
4. Hysteresis pruning of quiescent frontier cells outside the starter collar,
5. Virtual ambient 1-ring frontier refresh preserving free-stream states to
   machine precision.
"""
function adapt_active_set!(
    active::ActiveSetState,
    state::EulerState,
    eos::IdealGasEOS,
    ref::ActiveSetReference,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    enable_spawn::Bool = true,
    enable_prune::Bool = true,
    enable_sliver_cull::Bool = true,
    enable_body_refine::Bool = true,
    enable_far_coarsen::Bool = true,
    refresh_ambient::Bool = true,
    min_cells::Integer = 16,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    n_before = length(active.gen_x)
    cur_state = state
    n_slivers = 0
    n_spawned = 0
    n_refined = 0
    n_pruned = 0
    did_refresh_amb = false
    wq = max(0.05 * config.h0, 1.0e-6)

    if enable_sliver_cull && n_before > 4
        cur_state, n_slivers = cull_sliver_cells!(
            active, cur_state, domain, sdf, config;
            enable_far_coarsen = enable_far_coarsen,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
    end

    cur_step = if step !== nothing && n_slivers == 0 && length(step.vol_end) == length(active.gen_x)
        step
    else
        build_active_static_step(
            active, 1.0, domain;
            sdf = sdf,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
    end

    n_cur = length(active.gen_x)
    graph_cur = cur_step.graph_mid
    vol_cur = cur_step.vol_end
    collar_r = active_collar_radius(config)

    sensor = zeros_device(backend, Float64, n_cur)
    compute_perturbation_sensor!(sensor, cur_state, cur_step, eos, ref)

    is_frontier = zeros_device(backend, Int32, n_cur)
    mark_frontier_cells_kernel!(backend)(
        is_frontier,
        graph_cur.cell_face_offsets,
        graph_cur.cell_face_ids,
        graph_cur.face_tag;
        ndrange = n_cur,
    )

    grow_a = zeros_device(backend, Int32, n_cur)
    grow_b = zeros_device(backend, Int32, n_cur)
    init_grow_seed_kernel!(backend)(
        grow_a,
        sensor,
        is_frontier,
        active.gen_x,
        active.gen_y,
        active.gen_z,
        sdf,
        config.eps_grow,
        collar_r,
        config.max_wake_distance;
        ndrange = n_cur,
    )
    for _ in 1:Int(config.guard_hops)
        dilate_cell_flag_kernel!(backend)(
            grow_b,
            grow_a,
            graph_cur.cell_face_offsets,
            graph_cur.cell_face_ids,
            graph_cur.cell_face_sign,
            graph_cur.face_owner,
            graph_cur.face_neighbor,
            graph_cur.face_tag;
            ndrange = n_cur,
        )
        grow_a, grow_b = grow_b, grow_a
    end
    grow_flag = grow_a

    keep_a = zeros_device(backend, Int32, n_cur)
    keep_b = zeros_device(backend, Int32, n_cur)
    init_keep_seed_kernel!(backend)(
        keep_a,
        sensor,
        active.gen_x,
        active.gen_y,
        active.gen_z,
        sdf,
        config.eps_prune,
        config.max_wake_distance;
        ndrange = n_cur,
    )
    keep_hops = Int(config.guard_hops) + Int(config.prune_deadband_hops)
    for _ in 1:keep_hops
        dilate_cell_flag_kernel!(backend)(
            keep_b,
            keep_a,
            graph_cur.cell_face_offsets,
            graph_cur.cell_face_ids,
            graph_cur.cell_face_sign,
            graph_cur.face_owner,
            graph_cur.face_neighbor,
            graph_cur.face_tag;
            ndrange = n_cur,
        )
        keep_a, keep_b = keep_b, keep_a
    end
    keep_flag = keep_a

    prune_mask = zeros_device(backend, Int32, n_cur)
    update_quiescent_and_prune_mask_kernel!(backend)(
        active.quiescent_steps,
        prune_mask,
        sensor,
        is_frontier,
        keep_flag,
        active.gen_x,
        active.gen_y,
        active.gen_z,
        sdf,
        config.eps_prune,
        config.prune_hyst_steps,
        collar_r,
        config.max_wake_distance;
        ndrange = n_cur,
    )

    if enable_spawn && n_cur > 0
        grid_ex = build_spatial_grid(backend, active.gen_x, active.gen_y, active.gen_z, domain; target_per_cell = 4.0)
        h_max_ex = min(Float64(maximum(active.cell_h)) * (1.0 + config.growth_rate), config.h_max)
        max_search_r = config.dedup_factor * h_max_ex * (1.0 + 1.0e-9)
        lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
        ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
        lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

        n_faces = Int(graph_cur.n_faces)
        n_valid_f = 0
        fx_v = zeros_device(backend, Float64, 0)
        fy_v = zeros_device(backend, Float64, 0)
        fz_v = zeros_device(backend, Float64, 0)
        fh_v = zeros_device(backend, Float64, 0)

        if n_faces > 0
            fc_x = allocate_device(backend, Float64, n_faces)
            fc_y = allocate_device(backend, Float64, n_faces)
            fc_z = allocate_device(backend, Float64, n_faces)
            fc_h = allocate_device(backend, Float64, n_faces)
            f_mask = zeros_device(backend, Int32, n_faces)
            propose_frontier_spawn_kernel!(backend)(
                fc_x, fc_y, fc_z, fc_h, f_mask,
                graph_cur.face_owner, graph_cur.face_tag,
                graph_cur.face_nx, graph_cur.face_ny, graph_cur.face_nz,
                grow_flag,
                active.gen_x, active.gen_y, active.gen_z, active.cell_h,
                grid_ex.sorted_indices, grid_ex.bucket_start, grid_ex.bucket_end,
                grid_ex.xmin, grid_ex.ymin, grid_ex.zmin,
                grid_ex.inv_dx, grid_ex.inv_dy, grid_ex.inv_dz,
                grid_ex.nx, grid_ex.ny, grid_ex.nz,
                lx, ly, lz,
                domain, sdf, config, collar_r, max_search_r;
                ndrange = n_faces,
            )
            f_end = cumsum(f_mask)
            n_valid_f = Int(sum(f_mask))
            if n_valid_f > 0
                fx_v = allocate_device(backend, Float64, n_valid_f)
                fy_v = allocate_device(backend, Float64, n_valid_f)
                fz_v = allocate_device(backend, Float64, n_valid_f)
                fh_v = allocate_device(backend, Float64, n_valid_f)
                compact_by_mask_4f_kernel!(backend)(fx_v, fy_v, fz_v, fh_v, fc_x, fc_y, fc_z, fc_h, f_mask, f_end; ndrange = n_faces)
            end
        end

        n_valid_r = 0
        rx_v = zeros_device(backend, Float64, 0)
        ry_v = zeros_device(backend, Float64, 0)
        rz_v = zeros_device(backend, Float64, 0)
        rh_v = zeros_device(backend, Float64, 0)

        if enable_body_refine && !(sdf isa EmptySDF)
            rc_x = allocate_device(backend, Float64, n_cur)
            rc_y = allocate_device(backend, Float64, n_cur)
            rc_z = allocate_device(backend, Float64, n_cur)
            rc_h = allocate_device(backend, Float64, n_cur)
            r_mask = zeros_device(backend, Int32, n_cur)
            ch_upd = allocate_device(backend, Float64, n_cur)
            propose_body_refine_kernel!(backend)(
                rc_x, rc_y, rc_z, rc_h, r_mask, ch_upd,
                active.gen_x, active.gen_y, active.gen_z, active.cell_h, vol_cur,
                grid_ex.sorted_indices, grid_ex.bucket_start, grid_ex.bucket_end,
                grid_ex.xmin, grid_ex.ymin, grid_ex.zmin,
                grid_ex.inv_dx, grid_ex.inv_dy, grid_ex.inv_dz,
                grid_ex.nx, grid_ex.ny, grid_ex.nz,
                lx, ly, lz,
                domain, sdf, config, collar_r, max_search_r, enable_far_coarsen;
                ndrange = n_cur,
            )
            active.cell_h = ch_upd
            r_end = cumsum(r_mask)
            n_valid_r = Int(sum(r_mask))
            if n_valid_r > 0
                rx_v = allocate_device(backend, Float64, n_valid_r)
                ry_v = allocate_device(backend, Float64, n_valid_r)
                rz_v = allocate_device(backend, Float64, n_valid_r)
                rh_v = allocate_device(backend, Float64, n_valid_r)
                compact_by_mask_4f_kernel!(backend)(rx_v, ry_v, rz_v, rh_v, rc_x, rc_y, rc_z, rc_h, r_mask, r_end; ndrange = n_cur)
            end
        end

        if n_valid_f > 0
            sx, sy, sz, sh = morton_poisson_disk_filter(fx_v, fy_v, fz_v, fh_v, domain; min_spacing_factor = config.dedup_factor, world_quantum = wq)
            n_spawned = length(sx)
            if n_spawned > 0
                cur_state = _insert_candidates_conservatively!(
                    active, cur_state, vol_cur, sx, sy, sz, sh,
                    domain, sdf, config, eos, ref;
                    max_planes = max_planes,
                    max_vertices = max_vertices,
                )
                did_refresh_amb = true
                if n_valid_r > 0
                    step_after_sp = build_active_static_step(
                        active, 1.0, domain;
                        sdf = sdf,
                        max_planes = max_planes,
                        max_vertices = max_vertices,
                    )
                    vol_cur = step_after_sp.vol_mid
                end
            end
        end

        if n_valid_r > 0
            if n_spawned > 0
                grid_post_sp = build_spatial_grid(backend, active.gen_x, active.gen_y, active.gen_z, domain; target_per_cell = 4.0)
                rm_keep = allocate_device(backend, Int32, n_valid_r)
                filter_against_existing_for_refine!(
                    rm_keep, rx_v, ry_v, rz_v, rh_v,
                    active.gen_x, active.gen_y, active.gen_z, active.cell_h,
                    grid_post_sp, domain, config.dedup_factor, max_search_r,
                )
                rm_end = cumsum(rm_keep)
                n_r2 = Int(sum(rm_keep))
                if n_r2 > 0
                    rx2 = allocate_device(backend, Float64, n_r2)
                    ry2 = allocate_device(backend, Float64, n_r2)
                    rz2 = allocate_device(backend, Float64, n_r2)
                    rh2 = allocate_device(backend, Float64, n_r2)
                    compact_by_mask_4f_kernel!(backend)(rx2, ry2, rz2, rh2, rx_v, ry_v, rz_v, rh_v, rm_keep, rm_end; ndrange = n_valid_r)
                    rx_v, ry_v, rz_v, rh_v = rx2, ry2, rz2, rh2
                else
                    rx_v = zeros_device(backend, Float64, 0)
                    ry_v = zeros_device(backend, Float64, 0)
                    rz_v = zeros_device(backend, Float64, 0)
                    rh_v = zeros_device(backend, Float64, 0)
                end
            end
            if length(rx_v) > 0
                ax_r, ay_r, az_r, ah_r = morton_poisson_disk_filter(rx_v, ry_v, rz_v, rh_v, domain; min_spacing_factor = config.dedup_factor, world_quantum = wq)
                n_refined = length(ax_r)
                if n_refined > 0
                    cur_state = _insert_candidates_conservatively!(
                        active, cur_state, vol_cur, ax_r, ay_r, az_r, ah_r,
                        domain, sdf, config, eos, ref;
                        max_planes = max_planes,
                        max_vertices = max_vertices,
                    )
                    did_refresh_amb = true
                end
            end
        end
    end

    if enable_prune && length(active.gen_x) > Int(min_cells)
        n_total_now = length(active.gen_x)
        n_prune_raw = Int(sum(prune_mask))
        max_allow = max(0, n_total_now - Int(min_cells))
        if n_prune_raw > 0 && max_allow > 0
            if n_prune_raw > max_allow
                p_pref = cumsum(prune_mask)
                clamp_prune_mask_kernel!(backend)(prune_mask, p_pref, Int32(max_allow); ndrange = n_cur)
                n_prune_raw = max_allow
            end

            full_keep = allocate_device(backend, Int32, n_total_now)
            fill!(full_keep, Int32(1))
            if n_cur > 0
                invert_mask_kernel!(backend)(full_keep, prune_mask; ndrange = n_cur)
            end
            keep_end = cumsum(full_keep)
            n_keep = Int(sum(full_keep))

            step_pre_p = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf,
                max_planes = max_planes,
                max_vertices = max_vertices,
            )
            vol_pre_all = step_pre_p.vol_mid
            vol_pre_kept = allocate_device(backend, Float64, n_keep)
            compact_by_mask_f_kernel!(backend)(vol_pre_kept, vol_pre_all, full_keep, keep_end; ndrange = n_total_now)

            new_gx = allocate_device(backend, Float64, n_keep)
            new_gy = allocate_device(backend, Float64, n_keep)
            new_gz = allocate_device(backend, Float64, n_keep)
            new_ch = allocate_device(backend, Float64, n_keep)
            new_id = allocate_device(backend, UInt64, n_keep)
            new_qs = allocate_device(backend, Int32, n_keep)
            compact_by_mask_4f_kernel!(backend)(
                new_gx, new_gy, new_gz, new_ch,
                active.gen_x, active.gen_y, active.gen_z, active.cell_h,
                full_keep, keep_end;
                ndrange = n_total_now,
            )
            compact_by_mask_u64_kernel!(backend)(new_id, active.gen_id, full_keep, keep_end; ndrange = n_total_now)
            compact_by_mask_i32_kernel!(backend)(new_qs, active.quiescent_steps, full_keep, keep_end; ndrange = n_total_now)

            pruned_state = EulerState(backend, n_keep)
            compact_euler_state_kernel!(backend)(
                pruned_state.rho, pruned_state.rhou, pruned_state.rhov, pruned_state.rhow, pruned_state.rhoE,
                cur_state.rho, cur_state.rhou, cur_state.rhov, cur_state.rhow, cur_state.rhoE,
                full_keep, keep_end;
                ndrange = n_total_now,
            )

            active.gen_x = new_gx
            active.gen_y = new_gy
            active.gen_z = new_gz
            active.cell_h = new_ch
            active.gen_id = new_id
            active.quiescent_steps = new_qs

            update_virtual_ambient_sites!(active, domain, sdf, config)
            did_refresh_amb = true

            step_post_p = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf,
                max_planes = max_planes,
                max_vertices = max_vertices,
            )
            rho_b = ref.rho_base
            rhou_b = rho_b * ref.u_base
            rhov_b = rho_b * ref.v_base
            rhow_b = rho_b * ref.w_base
            rhoE_b = eos_total_energy(eos, rho_b, ref.u_base, ref.v_base, ref.w_base, ref.p_base)
            ambient_volume_exchange_kernel!(backend)(
                pruned_state.rho, pruned_state.rhou, pruned_state.rhov, pruned_state.rhow, pruned_state.rhoE,
                vol_pre_kept, step_post_p.vol_mid,
                rho_b, rhou_b, rhov_b, rhow_b, rhoE_b;
                ndrange = n_keep,
            )
            cur_state = pruned_state
            n_pruned = n_prune_raw
        end
    end

    if refresh_ambient && !did_refresh_amb && length(active.gen_x) > 0
        n_now = length(active.gen_x)
        vol_pre_amb = cur_step.vol_end
        if length(vol_pre_amb) != n_now
            vol_pre_amb = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf,
                max_planes = max_planes,
                max_vertices = max_vertices,
            ).vol_mid
        end
        update_virtual_ambient_sites!(active, domain, sdf, config)
        step_post_amb = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        rho_b = ref.rho_base
        rhou_b = rho_b * ref.u_base
        rhov_b = rho_b * ref.v_base
        rhow_b = rho_b * ref.w_base
        rhoE_b = eos_total_energy(eos, rho_b, ref.u_base, ref.v_base, ref.w_base, ref.p_base)
        ambient_volume_exchange_kernel!(backend)(
            cur_state.rho, cur_state.rhou, cur_state.rhov, cur_state.rhow, cur_state.rhoE,
            vol_pre_amb, step_post_amb.vol_mid,
            rho_b, rhou_b, rhov_b, rhow_b, rhoE_b;
            ndrange = n_now,
        )
    end

    n_after = length(active.gen_x)
    n_front_final = Int(sum(is_frontier))
    if n_spawned > 0 || n_pruned > 0 || n_refined > 0 || n_slivers > 0
        final_step = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        front_final = zeros_device(backend, Int32, n_after)
        mark_frontier_cells_kernel!(backend)(
            front_final,
            final_step.graph_mid.cell_face_offsets,
            final_step.graph_mid.cell_face_ids,
            final_step.graph_mid.face_tag;
            ndrange = n_after,
        )
        n_front_final = Int(sum(front_final))
    end

    stats = ActiveSetAdaptStats(
        Int32(n_before),
        Int32(n_after),
        Int32(n_spawned),
        Int32(n_pruned),
        Int32(n_slivers),
        Int32(n_refined),
        Int32(n_front_final),
        Int32(length(active.amb_x)),
    )
    return (cur_state, stats)
end

@kernel function filter_against_existing_kernel!(
    keep_mask,
    @Const(cx),
    @Const(cy),
    @Const(cz),
    @Const(ch),
    @Const(ex_x),
    @Const(ex_y),
    @Const(ex_z),
    @Const(ex_h),
    @Const(sorted_indices),
    @Const(bucket_start),
    @Const(bucket_end),
    gxmin::Float64,
    gymin::Float64,
    gzmin::Float64,
    ginv_dx::Float64,
    ginv_dy::Float64,
    ginv_dz::Float64,
    gnx::Int32,
    gny::Int32,
    gnz::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    periodic_x::Bool,
    periodic_y::Bool,
    periodic_z::Bool,
    clear_factor::Float64,
    max_search_r::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        too_close = has_nearby_point_in_grid(
            cx[i], cy[i], cz[i], ch[i],
            clear_factor, max_search_r,
            ex_x, ex_y, ex_z, ex_h,
            sorted_indices, bucket_start, bucket_end,
            gxmin, gymin, gzmin,
            ginv_dx, ginv_dy, ginv_dz,
            gnx, gny, gnz,
            lx, ly, lz,
            periodic_x, periodic_y, periodic_z,
        )
        keep_mask[i] = too_close ? Int32(0) : Int32(1)
    end
end

function filter_against_existing_for_refine!(
    keep_mask::AbstractVector{Int32},
    cx::AbstractVector{Float64},
    cy::AbstractVector{Float64},
    cz::AbstractVector{Float64},
    ch::AbstractVector{Float64},
    ex_x::AbstractVector{Float64},
    ex_y::AbstractVector{Float64},
    ex_z::AbstractVector{Float64},
    ex_h::AbstractVector{Float64},
    grid::SpatialGrid,
    domain::AbstractDomain,
    clear_factor::Float64,
    max_search_r::Float64,
)
    n = length(cx)
    n == 0 && return keep_mask
    backend = KernelAbstractions.get_backend(cx)
    lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
    ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
    lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0
    filter_against_existing_kernel!(backend)(
        keep_mask,
        cx, cy, cz, ch,
        ex_x, ex_y, ex_z, ex_h,
        grid.sorted_indices, grid.bucket_start, grid.bucket_end,
        grid.xmin, grid.ymin, grid.zmin,
        grid.inv_dx, grid.inv_dy, grid.inv_dz,
        grid.nx, grid.ny, grid.nz,
        lx, ly, lz,
        domain.periodic_x, domain.periodic_y, domain.periodic_z,
        clear_factor, max_search_r;
        ndrange = n,
    )
    return keep_mask
end
