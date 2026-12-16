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

const DEFAULT_MIN_COMPONENT_CELLS_3D = Int32(8)
const DEFAULT_MIN_COMPONENT_CELLS_2D = Int32(4)
const DEFAULT_ADAPT_COOLDOWN_STEPS = Int32(3)

"""
    ActiveSetState{VF, VI, VU}

Device-resident dynamic active-set Voronoi generator cloud: fluid generator
coordinates `(gen_x, gen_y, gen_z)`, local target spacings `cell_h`, persistent
unique `UInt64` generator IDs `gen_id`, hysteresis quiescence counters
`quiescent_steps`, split/recycle anti-thrashing cooldown counters
`adapt_cooldown`, and the current 1-ring of virtual ambient frontier sites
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
    adapt_cooldown::VI
    next_gen_id::UInt64
    amb_x::VF
    amb_y::VF
    amb_z::VF
end

function ActiveSetState(
    gen_x::VF,
    gen_y::VF,
    gen_z::VF,
    cell_h::VF,
    gen_id::VU,
    quiescent_steps::VI,
    next_gen_id::UInt64,
    amb_x::VF,
    amb_y::VF,
    amb_z::VF,
) where {
    VF <: AbstractVector{Float64},
    VI <: AbstractVector{Int32},
    VU <: AbstractVector{UInt64},
}
    backend = KernelAbstractions.get_backend(gen_x)
    return ActiveSetState{VF, VI, VU}(
        gen_x,
        gen_y,
        gen_z,
        cell_h,
        gen_id,
        quiescent_steps,
        zeros_device(backend, Int32, length(gen_x)),
        next_gen_id,
        amb_x,
        amb_y,
        amb_z,
    )
end

Base.length(a::ActiveSetState) = length(a.gen_x)

@kernel function copy_prefix_i32_kernel!(dst, @Const(src), n_copy::Int32)
    i = Int32(@index(Global))
    @inbounds dst[i] = i <= n_copy ? src[i] : Int32(0)
end

@kernel function decrement_cooldown_kernel!(cooldown)
    i = Int32(@index(Global))
    @inbounds begin
        v = cooldown[i]
        cooldown[i] = v > Int32(0) ? (v - Int32(1)) : Int32(0)
    end
end

function ensure_active_cooldown!(active::ActiveSetState)
    n = length(active.gen_x)
    n_cd = length(active.adapt_cooldown)
    if n_cd == n
        return active.adapt_cooldown
    end
    backend = KernelAbstractions.get_backend(active.gen_x)
    new_cd = zeros_device(backend, Int32, n)
    n_copy = min(n, n_cd)
    if n_copy > 0
        copy_prefix_i32_kernel!(backend)(new_cd, active.adapt_cooldown, Int32(n_copy); ndrange = n)
    end
    active.adapt_cooldown = new_cd
    return active.adapt_cooldown
end

"""
    ActiveSetAdaptStats

Diagnostic summary returned by `adapt_active_set!` reporting counts of active
cells before and after adaptation, newly spawned guard-band cells, pruned
quiescent frontier cells, conservatively merged slivers, body-collar
refinements, active frontier cells, virtual ambient sites, conservatively
recycled donors, culled wall-detached debris, culled dangling whiskers,
closed internal pinholes, and continuous `max_cells` budget scale.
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
    n_recycled::Int32
    n_debris_culled::Int32
    n_dangling_culled::Int32
    n_pinholes_closed::Int32
    budget_scale::Float64
end

function ActiveSetAdaptStats(
    n_before::Int32,
    n_after::Int32,
    n_spawned::Int32,
    n_pruned::Int32,
    n_slivers_merged::Int32,
    n_refined::Int32,
    n_frontier_cells::Int32,
    n_ambient_sites::Int32,
)
    return ActiveSetAdaptStats(
        n_before,
        n_after,
        n_spawned,
        n_pruned,
        n_slivers_merged,
        n_refined,
        n_frontier_cells,
        n_ambient_sites,
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        1.0,
    )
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
        return (Int32(1), Int32(8))
    elseif !ub_x && ub_y && !ub_z
        return (Int32(6), Int32(8))
    elseif !ub_x && !ub_y && ub_z
        return (Int32(7), Int32(8))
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
        elseif d == Int32(3); return ( 0.0,  1.0, 0.0)
        elseif d == Int32(4); return ( 0.0, -1.0, 0.0)
        elseif d == Int32(5); return ( inv_s2,  inv_s2, 0.0)
        elseif d == Int32(6); return (-inv_s2,  inv_s2, 0.0)
        elseif d == Int32(7); return ( inv_s2, -inv_s2, 0.0)
        else;                 return (-inv_s2, -inv_s2, 0.0)
        end
    elseif mode == Int32(6)
        if d == Int32(1);     return ( 0.0,  1.0, 0.0)
        elseif d == Int32(2); return ( 0.0, -1.0, 0.0)
        elseif d == Int32(3); return ( 1.0,  0.0, 0.0)
        elseif d == Int32(4); return (-1.0,  0.0, 0.0)
        elseif d == Int32(5); return ( inv_s2,  inv_s2, 0.0)
        elseif d == Int32(6); return (-inv_s2,  inv_s2, 0.0)
        elseif d == Int32(7); return ( inv_s2, -inv_s2, 0.0)
        else;                 return (-inv_s2, -inv_s2, 0.0)
        end
    elseif mode == Int32(7)
        if d == Int32(1);     return ( 0.0, 0.0,  1.0)
        elseif d == Int32(2); return ( 0.0, 0.0, -1.0)
        elseif d == Int32(3); return ( 1.0, 0.0,  0.0)
        elseif d == Int32(4); return (-1.0, 0.0,  0.0)
        elseif d == Int32(5); return ( inv_s2, 0.0,  inv_s2)
        elseif d == Int32(6); return (-inv_s2, 0.0,  inv_s2)
        elseif d == Int32(7); return ( inv_s2, 0.0, -inv_s2)
        else;                 return (-inv_s2, 0.0, -inv_s2)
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

        max_shell = max(max(abs(dx_lo), abs(dx_hi)), max(max(abs(dy_lo), abs(dy_hi)), max(abs(dz_lo), abs(dz_hi))))
        for shell in Int32(0):max_shell
            zlo = max(dz_lo, -shell)
            zhi = min(dz_hi, shell)
            ylo = max(dy_lo, -shell)
            yhi = min(dy_hi, shell)
            xlo = max(dx_lo, -shell)
            xhi = min(dx_hi, shell)
            for dz in zlo:zhi
                az = abs(dz)
                vz = bz + dz
                wz = periodic_z ? mod(vz, gnz) : vz
                for dy in ylo:yhi
                    ay = abs(dy)
                    vy = by + dy
                    wy = periodic_y ? mod(vy, gny) : vy
                    on_zy_shell = (az == shell) || (ay == shell)
                    for dx in xlo:xhi
                        if !on_zy_shell && abs(dx) != shell
                            continue
                        end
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

@inline function _splitmix64_u64(x::UInt64)
    z = x + UInt64(0x9e3779b97f4a7c15)
    z = (z ⊻ (z >> 30)) * UInt64(0xbf58476d1ce4e5b9)
    z = (z ⊻ (z >> 27)) * UInt64(0x94d049bb133111eb)
    return z ⊻ (z >> 31)
end

@kernel function hash_morton_keys_kernel!(keys)
    i = Int32(@index(Global))
    @inbounds keys[i] = _splitmix64_u64(keys[i])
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
    if n > 2048
        hash_morton_keys_kernel!(backend)(keys; ndrange = n)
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

        cell_dx = 1.0 / ginv_dx
        cell_dy = 1.0 / ginv_dy
        cell_dz = 1.0 / ginv_dz
        half_pad = cell_dx * abs(dx_dir) + cell_dy * abs(dy_dir) + cell_dz * abs(dz_dir)
        r2_max = cone_radius * cone_radius
        cos2 = cos_cone * cos_cone
        max_shell = max(max(abs(dx_lo), abs(dx_hi)), max(max(abs(dy_lo), abs(dy_hi)), max(abs(dz_lo), abs(dz_hi))))

        for shell in Int32(0):max_shell
            zlo = max(dz_lo, -shell)
            zhi = min(dz_hi, shell)
            ylo = max(dy_lo, -shell)
            yhi = min(dy_hi, shell)
            xlo = max(dx_lo, -shell)
            xhi = min(dx_hi, shell)
            for dz in zlo:zhi
                az = abs(dz)
                vz = bz + dz
                wz = periodic_z ? mod(vz, gnz) : vz
                pz_b = Float64(dz) * cell_dz * dz_dir
                for dy in ylo:yhi
                    ay = abs(dy)
                    vy = by + dy
                    wy = periodic_y ? mod(vy, gny) : vy
                    on_zy_shell = (az == shell) || (ay == shell)
                    pyz_b = pz_b + Float64(dy) * cell_dy * dy_dir
                    for dx in xlo:xhi
                        if !on_zy_shell && abs(dx) != shell
                            continue
                        end
                        if pyz_b + Float64(dx) * cell_dx * dx_dir + half_pad <= 0.0
                            continue
                        end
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
                            if proj > 0.0 && (proj * proj > cos2 * d2)
                                return true
                            end
                        end
                    end
                end
            end
        end
        return false
    end
end

@kernel function compact_active_indices_kernel!(out_idx, @Const(mask), @Const(prefix_end))
    i = Int32(@index(Global))
    @inbounds begin
        if mask[i] == Int32(1)
            out_idx[prefix_end[i]] = i
        end
    end
end

@kernel function propose_virtual_ambient_kernel!(
    cand_x,
    cand_y,
    cand_z,
    cand_h,
    valid_mask,
    @Const(cand_cells),
    use_subset::Bool,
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
        slot = div(zero_based, n_dirs) + Int32(1)
        c = use_subset ? cand_cells[slot] : slot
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
    config::ActiveSetConfig;
    graph::Union{Nothing, FaceGraph} = nothing,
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

    use_subset = false
    cand_cells = zeros_device(backend, Int32, 1)
    n_src = n_cells
    if graph !== nothing && Int(graph.n_cells) > 0 && Int(graph.n_cells) <= n_cells && n_cells >= 256
        n_g = Int(graph.n_cells)
        f_a = zeros_device(backend, Int32, n_g)
        f_b = zeros_device(backend, Int32, n_g)
        mark_frontier_cells_kernel!(backend)(
            f_a,
            graph.cell_face_offsets,
            graph.cell_face_ids,
            graph.face_tag;
            ndrange = n_g,
        )
        for _ in 1:2
            dilate_cell_flag_kernel!(backend)(
                f_b, f_a,
                graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
                graph.face_owner, graph.face_neighbor, graph.face_tag;
                ndrange = n_g,
            )
            f_a, f_b = f_b, f_a
        end
        cand_mask = if n_g == n_cells
            f_a
        else
            cm = allocate_device(backend, Int32, n_cells)
            copyto!(cm, 1, f_a, 1, n_g)
            fill!(view(cm, (n_g + 1):n_cells), Int32(1))
            cm
        end
        c_pref = cumsum(cand_mask)
        n_sub = Int(device_last_int(c_pref))
        if n_sub > 0 && n_sub < n_cells
            cand_cells = allocate_device(backend, Int32, n_sub)
            compact_active_indices_kernel!(backend)(cand_cells, cand_mask, c_pref; ndrange = n_cells)
            use_subset = true
            n_src = n_sub
        end
    end

    grid = build_spatial_grid(backend, active.gen_x, active.gen_y, active.gen_z, domain; target_per_cell = 4.0)
    h_max_active = min(Float64(maximum(active.cell_h)) * (1.0 + config.growth_rate), config.h_max)
    max_search_r = config.ambient_clear_factor * h_max_active * (1.0 + 1.0e-9)

    lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
    ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
    lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

    n_cand = n_src * Int(n_dirs)
    cand_x = allocate_device(backend, Float64, n_cand)
    cand_y = allocate_device(backend, Float64, n_cand)
    cand_z = allocate_device(backend, Float64, n_cand)
    cand_h = allocate_device(backend, Float64, n_cand)
    valid_mask = zeros_device(backend, Int32, n_cand)

    propose_virtual_ambient_kernel!(backend)(
        cand_x, cand_y, cand_z, cand_h, valid_mask,
        cand_cells, use_subset,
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
    ::EmptySDF,
    domain::AbstractDomain,
    config::ActiveSetConfig,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    return nothing
end

function _seed_sdf_component_shells!(
    xs::Vector{Float64},
    ys::Vector{Float64},
    zs::Vector{Float64},
    hs::Vector{Float64},
    sdf::AbstractFluidSDF,
    domain::AbstractDomain,
    config::ActiveSetConfig,
    axial_bounds::Union{Nothing, Tuple{Float64, Float64}},
)
    wcfg = WallLayerConfig(
        dn_first = config.h0,
        dt_target = config.h0,
        growth_rate = config.growth_rate,
        ar_max = 1.0,
        max_layers = Int(config.collar_layers),
        outer_isotropic_layers = max(0, Int(config.collar_layers) - 1),
        surface_relax_sweeps = 2,
        lloyd_sweeps = 0,
        seed_domain_walls = false,
    )
    surf = seed_sdf_isosurface_poisson(CPU(), sdf, domain, wcfg; axial_bounds = axial_bounds)
    h = config.h0
    r_off = 0.5 * h
    for _ in 1:Int(config.collar_layers)
        for k in eachindex(surf.x)
            push!(xs, surf.x[k] + r_off * surf.nx[k])
            push!(ys, surf.y[k] + r_off * surf.ny[k])
            push!(zs, surf.z[k] + r_off * surf.nz[k])
            push!(hs, h)
        end
        h_next = min(h * (1.0 + config.growth_rate), config.h_max)
        r_off += 0.5 * (h + h_next)
        h = h_next
    end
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
    spatial_index::Symbol = :auto,
    clipper_backend::Symbol = :auto,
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
        spatial_index = spatial_index,
        clipper_backend = clipper_backend,
    )
end

"""
    build_active_moving_step(active, vel_x, vel_y, vel_z, dt, domain; sdf_start=EmptySDF(), sdf_end=sdf_start, sdf_mid=interpolate_sdf(sdf_start, sdf_end, 0.5), wall_margin=0.0, mirror_band=0.0, target_per_cell=4.0, ambient_velocity=(0.0, 0.0, 0.0), pcg_rtol=1.0e-15, pcg_max_iters=0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES, vol_start_cached=nothing, graph_start_cached=nothing, compute_topology_stats=true) -> MovingVoronoiStep

Construct a moving 3D Voronoi step with exact discrete GCL reconciliation for
the active-set cloud `active` and its virtual ambient frontier sites. Pass
`vol_start_cached` (for example `prev_step.vol_end` or `adapt_step.vol_end`) and
`compute_topology_stats = false` to skip rebuilding the start tessellation.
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
    vol_start_cached::Union{Nothing, AbstractVector{Float64}} = nothing,
    graph_start_cached::Union{Nothing, FaceGraph} = nothing,
    compute_topology_stats::Bool = true,
    spatial_index::Symbol = :auto,
    clipper_backend::Symbol = :auto,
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
        vol_start_cached = vol_start_cached,
        graph_start_cached = graph_start_cached,
        compute_topology_stats = compute_topology_stats,
        spatial_index = spatial_index,
        clipper_backend = clipper_backend,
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

@kernel function detect_coarsen_and_sliver_candidates_kernel!(
    sliver_cand,
    rank_key,
    @Const(vol),
    @Const(cell_h),
    @Const(h_target),
    @Const(is_collar),
    @Const(is_bridge),
    @Const(adapt_cooldown),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_dist),
    dim::Int32,
    slab_thickness::Float64,
    sliver_min_factor::Float64,
    coarsen_ratio::Float64,
    protect_collar::Bool,
    protect_bridges::Bool,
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
            rank_key[c] = Inf
            return
        end

        vc = vol[c]
        h_act = cell_characteristic_length(vc, dim, slab_thickness)
        d_sliv = sliver_min_factor * hc
        is_sliver = (vc <= 0.0) || (min_d < d_sliv) || (h_act < d_sliv)
        if is_sliver
            sliver_cand[c] = Int32(1)
            rank_key[c] = -1.0e6 + max(vc, 0.0)
            return
        end

        ht = h_target[c]
        can_coarsen = !has_open &&
                      (adapt_cooldown[c] <= Int32(0)) &&
                      (!protect_collar || is_collar[c] == Int32(0)) &&
                      (!protect_bridges || is_bridge[c] == Int32(0)) &&
                      isfinite(ht) && (ht > 0.0) &&
                      (h_act < coarsen_ratio * ht)
        if can_coarsen
            sliver_cand[c] = Int32(1)
            rank_key[c] = h_act / max(ht, 1.0e-30)
        else
            sliver_cand[c] = Int32(0)
            rank_key[c] = Inf
        end
    end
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
                        dup = false
                        for prev in s:(idx - Int32(1))
                            fp = cell_face_ids[prev]
                            tp = face_tag[fp]
                            if tp == FACE_INTERIOR || tp == FACE_PERIODIC
                                pn = cell_face_sign[prev] > Int8(0) ? face_neighbor[fp] : face_owner[fp]
                                if pn == nbr
                                    dup = true
                                    break
                                end
                            end
                        end
                        if !dup
                            acc += max(vol_post[kn] - vol_pre[nbr], 0.0)
                        end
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
    cooldown_out,
    @Const(rho_in),
    @Const(rhou_in),
    @Const(rhov_in),
    @Const(rhow_in),
    @Const(rhoE_in),
    @Const(cooldown_in),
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
    cooldown_steps::Int32,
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
            cd_k = cooldown_in[k]
            cooldown_out[kn] = cd_k > cooldown_steps ? cd_k : cooldown_steps
        else
            rho_out[kn] = rho_in[k]
            rhou_out[kn] = rhou_in[k]
            rhov_out[kn] = rhov_in[k]
            rhow_out[kn] = rhow_in[k]
            rhoE_out[kn] = rhoE_in[k]
            cooldown_out[kn] = cooldown_in[k]
        end
    end
end

"""
    cull_sliver_cells!(active, state, domain, sdf, config; h_target=nothing, coarsen_ratio=DEFAULT_COARSEN_RATIO, cooldown_steps=DEFAULT_ADAPT_COOLDOWN_STEPS, protect_collar=true, protect_bridges=true, enable_far_coarsen=true, max_passes=4, min_cells=4, extra_f64=nothing, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, Int)

Detect geometric sliver cells violating `config.sliver_min_factor * cell_h` and,
when `h_target` is provided, over-resolved non-collar, non-bridge, off-cooldown
interior cells satisfying `h_i < coarsen_ratio * h_target[i]`. Delete a
deterministic 2-hop independent set on-device while holding virtual ambient
sites fixed, conservatively redistribute `V_del * U_del` among immediate Voronoi
neighbors weighted by exact post-deletion volume gain `dV_k` (`< 1e-13`
conservation), and apply anti-thrashing cooldown to absorbing neighbors. Returns
`(new_state, n_merged)` (or `(new_state, n_merged, compacted_h_target)` when
`return_h_target=true`).
"""
function cull_sliver_cells!(
    active::ActiveSetState,
    state::EulerState,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    h_target::Union{Nothing, AbstractVector{Float64}} = nothing,
    coarsen_ratio::Float64 = DEFAULT_COARSEN_RATIO,
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    protect_collar::Bool = true,
    protect_bridges::Bool = true,
    enable_far_coarsen::Bool = true,
    max_passes::Integer = 4,
    min_cells::Integer = 4,
    return_h_target::Bool = false,
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    return_step::Bool = false,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    cur_state = state
    cur_h_target = h_target
    cur_step = step
    total_merged = 0
    collar_r = active_collar_radius(config)
    use_metric = h_target !== nothing

    for _ in 1:Int(max_passes)
        n_cells = length(active.gen_x)
        n_cells <= Int(min_cells) && break
        ensure_active_cooldown!(active)

        step_pre = if cur_step !== nothing && length(cur_step.vol_mid) == n_cells
            cur_step
        else
            build_active_static_step(
                active, 1.0, domain;
                sdf = sdf,
                max_planes = max_planes,
                max_vertices = max_vertices,
            )
        end
        cur_step = step_pre
        graph_pre = step_pre.graph_mid
        vol_pre = step_pre.vol_mid

        sliver_cand = zeros_device(backend, Int32, n_cells)
        win1 = zeros_device(backend, Int32, n_cells)
        donor_id = zeros_device(backend, Int32, n_cells)

        if use_metric && cur_h_target !== nothing && length(cur_h_target) == n_cells
            dim, slab_thick, _ = detect_mesh_dimension(active.gen_x, active.gen_y, active.gen_z, domain)
            is_collar = zeros_device(backend, Int32, n_cells)
            if protect_collar
                mark_wall_collar_cells!(is_collar, active, graph_pre, domain, sdf; collar_radius = collar_r)
            end
            is_bridge = zeros_device(backend, Int32, n_cells)
            rank_key = allocate_device(backend, Float64, n_cells)
            detect_coarsen_and_sliver_candidates_kernel!(backend)(
                sliver_cand,
                rank_key,
                vol_pre,
                active.cell_h,
                cur_h_target,
                is_collar,
                is_bridge,
                active.adapt_cooldown,
                graph_pre.cell_face_offsets,
                graph_pre.cell_face_ids,
                graph_pre.cell_face_sign,
                graph_pre.face_owner,
                graph_pre.face_neighbor,
                graph_pre.face_tag,
                step_pre.face_dist,
                dim,
                slab_thick,
                config.sliver_min_factor,
                coarsen_ratio,
                protect_collar,
                false;
                ndrange = n_cells,
            )
            Int(sum(sliver_cand)) == 0 && break
            if protect_bridges
                mark_bridge_cells!(is_bridge, graph_pre; cand_mask = sliver_cand)
                filter_non_bridge_candidates_kernel!(backend)(sliver_cand, is_bridge; ndrange = n_cells)
                Int(sum(sliver_cand)) == 0 && break
            end

            select_1hop_priority_winners_kernel!(backend)(
                win1,
                sliver_cand,
                rank_key,
                graph_pre.cell_face_offsets,
                graph_pre.cell_face_ids,
                graph_pre.cell_face_sign,
                graph_pre.face_owner,
                graph_pre.face_neighbor,
                graph_pre.face_tag;
                ndrange = n_cells,
            )
            assign_priority_donor_kernel!(backend)(
                donor_id,
                win1,
                rank_key,
                graph_pre.cell_face_offsets,
                graph_pre.cell_face_ids,
                graph_pre.cell_face_sign,
                graph_pre.face_owner,
                graph_pre.face_neighbor,
                graph_pre.face_tag;
                ndrange = n_cells,
            )
        else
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
            Int(sum(sliver_cand)) == 0 && break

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
        end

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
        max_allow = max(0, n_cells - Int(min_cells))
        if n_del > max_allow
            max_allow == 0 && break
            p_pref = cumsum(del_mask)
            clamp_prune_mask_kernel!(backend)(del_mask, p_pref, Int32(max_allow); ndrange = n_cells)
            n_del = max_allow
        end

        keep_mask = allocate_device(backend, Int32, n_cells)
        invert_mask_kernel!(backend)(keep_mask, del_mask; ndrange = n_cells)
        keep_end = cumsum(keep_mask)
        n_keep = Int(sum(keep_mask))
        n_keep == 0 && break

        old_to_new = allocate_device(backend, Int32, n_cells)
        build_old_to_new_map_kernel!(backend)(old_to_new, keep_mask, keep_end; ndrange = n_cells)

        old_cd = active.adapt_cooldown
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
        if cur_h_target !== nothing && length(cur_h_target) == n_cells
            new_ht = allocate_device(backend, Float64, n_keep)
            compact_by_mask_f_kernel!(backend)(new_ht, cur_h_target, keep_mask, keep_end; ndrange = n_cells)
            cur_h_target = new_ht
        end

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
        next_cd = allocate_device(backend, Int32, n_keep)
        cd_apply = use_metric ? Int32(max(0, cooldown_steps)) : Int32(0)
        redistribute_deleted_slivers_kernel!(backend)(
            next_state.rho, next_state.rhou, next_state.rhov, next_state.rhow, next_state.rhoE,
            next_cd,
            cur_state.rho, cur_state.rhou, cur_state.rhov, cur_state.rhow, cur_state.rhoE,
            old_cd,
            keep_mask, old_to_new, del_mask, del_gain_sum,
            vol_pre, vol_post,
            graph_pre.cell_face_offsets,
            graph_pre.cell_face_ids,
            graph_pre.cell_face_sign,
            graph_pre.face_owner,
            graph_pre.face_neighbor,
            graph_pre.face_tag,
            cd_apply;
            ndrange = n_cells,
        )

        active.adapt_cooldown = next_cd
        cur_state = next_state
        cur_step = step_post
        total_merged += n_del
    end

    if return_step
        return return_h_target ? (cur_state, total_merged, cur_h_target, cur_step) : (cur_state, total_merged, cur_step)
    end
    if return_h_target
        return (cur_state, total_merged, cur_h_target)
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
        if !is_unbounded_x(domain) && (domain.xmax - domain.xmin) < 1.5 * hc
            nx = 0.0
        end
        if !is_unbounded_y(domain) && (domain.ymax - domain.ymin) < 1.5 * hc
            ny = 0.0
        end
        if !is_unbounded_z(domain) && (domain.zmax - domain.zmin) < 1.5 * hc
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

@kernel function append_cooldown_kernel!(dst, @Const(old_cd), na::Int32, init_val::Int32)
    i = Int32(@index(Global))
    @inbounds begin
        if i <= na
            dst[i] = old_cd[i]
        else
            dst[i] = init_val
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
    gamma::Float64,
    p_b::Float64,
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
            elseif v1 < v0 && old_new_area_sum[c] <= 0.0
                dv_amb = v0 - v1
                r_cand = (v0 * rho_old[c] - dv_amb * rho_b) * inv_v1
                ru_cand = (v0 * rhou_old[c] - dv_amb * rhou_b) * inv_v1
                rv_cand = (v0 * rhov_old[c] - dv_amb * rhov_b) * inv_v1
                rw_cand = (v0 * rhow_old[c] - dv_amb * rhow_b) * inv_v1
                re_cand = (v0 * rhoE_old[c] - dv_amb * rhoE_b) * inv_v1
                ke_cand = r_cand > 0.0 ? 0.5 * (ru_cand * ru_cand + rv_cand * rv_cand + rw_cand * rw_cand) / r_cand : 0.0
                p_cand = (gamma - 1.0) * (re_cand - ke_cand)
                if r_cand > 1.0e-12 * rho_b && p_cand > 1.0e-12 * p_b
                    rho_out[c] = r_cand
                    rhou_out[c] = ru_cand
                    rhov_out[c] = rv_cand
                    rhow_out[c] = rw_cand
                    rhoE_out[c] = re_cand
                else
                    rho_out[c] = rho_old[c]
                    rhou_out[c] = rhou_old[c]
                    rhov_out[c] = rhov_old[c]
                    rhow_out[c] = rhow_old[c]
                    rhoE_out[c] = rhoE_old[c]
                end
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
            v_amb = v1 - v_in
            r_cand = (m_r + v_amb * rho_b) * inv_v1
            ru_cand = (m_u + v_amb * rhou_b) * inv_v1
            rv_cand = (m_v + v_amb * rhov_b) * inv_v1
            rw_cand = (m_w + v_amb * rhow_b) * inv_v1
            re_cand = (m_e + v_amb * rhoE_b) * inv_v1
            ke_cand = r_cand > 0.0 ? 0.5 * (ru_cand * ru_cand + rv_cand * rv_cand + rw_cand * rw_cand) / r_cand : 0.0
            p_cand = (gamma - 1.0) * (re_cand - ke_cand)
            if v_in <= v1 || (r_cand > 1.0e-12 * rho_b && p_cand > 1.0e-12 * p_b)
                rho_out[c] = r_cand
                rhou_out[c] = ru_cand
                rhov_out[c] = rv_cand
                rhow_out[c] = rw_cand
                rhoE_out[c] = re_cand
            else
                inv_vin = 1.0 / max(v_in, 1.0e-30)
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
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    eps_prune::Float64,
    hyst_steps::Int32,
    collar_radius::Float64,
    max_wake_distance::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        phi_w, _, _, _, _ = eval_wall_distance_and_curvature(domain, sdf, gen_x[c], gen_y[c], gen_z[c], 0.0)
        beyond_wake = isfinite(max_wake_distance) && isfinite(phi_w) && (phi_w > max_wake_distance)
        if beyond_wake || (sensor[c] < eps_prune)
            q = quiescent_steps[c] + Int32(1)
        else
            q = Int32(0)
        end
        quiescent_steps[c] = q

        can_prune = (is_frontier[c] == Int32(1)) && (keep_flag[c] == Int32(0)) && (q >= hyst_steps)
        if can_prune && isfinite(phi_w) && (phi_w <= collar_radius)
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
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    graph_pre::Union{Nothing, FaceGraph} = nothing,
    mirror_band::Float64 = 0.0,
    return_step::Bool = false,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    ensure_active_cooldown!(active)
    n_old = length(active.gen_x)
    n_ins = length(ins_x)
    if n_ins == 0
        return return_step ? (state, nothing) : state
    end
    n_new = n_old + n_ins

    new_gx = allocate_device(backend, Float64, n_new)
    new_gy = allocate_device(backend, Float64, n_new)
    new_gz = allocate_device(backend, Float64, n_new)
    new_ch = allocate_device(backend, Float64, n_new)
    new_id = allocate_device(backend, UInt64, n_new)
    new_qs = allocate_device(backend, Int32, n_new)
    new_cd = allocate_device(backend, Int32, n_new)

    append_vec_f64_kernel!(backend)(new_gx, active.gen_x, ins_x, Int32(n_old); ndrange = n_new)
    append_vec_f64_kernel!(backend)(new_gy, active.gen_y, ins_y, Int32(n_old); ndrange = n_new)
    append_vec_f64_kernel!(backend)(new_gz, active.gen_z, ins_z, Int32(n_old); ndrange = n_new)
    append_vec_f64_kernel!(backend)(new_ch, active.cell_h, ins_h, Int32(n_old); ndrange = n_new)
    append_ids_kernel!(backend)(new_id, active.gen_id, Int32(n_old), active.next_gen_id; ndrange = n_new)
    append_quiescent_kernel!(backend)(new_qs, active.quiescent_steps, Int32(n_old); ndrange = n_new)
    append_cooldown_kernel!(backend)(new_cd, active.adapt_cooldown, Int32(n_old), Int32(max(0, cooldown_steps)); ndrange = n_new)

    active.gen_x = new_gx
    active.gen_y = new_gy
    active.gen_z = new_gz
    active.cell_h = new_ch
    active.gen_id = new_id
    active.quiescent_steps = new_qs
    active.adapt_cooldown = new_cd
    active.next_gen_id += UInt64(n_ins)

    update_virtual_ambient_sites!(active, domain, sdf, config; graph = graph_pre)

    step_post = build_active_static_step(
        active, 1.0, domain;
        sdf = sdf,
        mirror_band = mirror_band,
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
        rho_b, rhou_b, rhov_b, rhow_b, rhoE_b,
        eos.gamma, ref.p_base;
        ndrange = n_new,
    )
    return return_step ? (next_state, step_post) : next_state
end

@kernel function ambient_volume_exchange_exact_kernel!(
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
    gamma::Float64,
    p_b::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        v0 = vol_pre[c]
        v1 = vol_post[c]
        if v1 > 0.0 && v1 != v0
            dv = v1 - v0
            inv_v1 = 1.0 / v1
            r_cand = (v0 * rho[c] + dv * rho_b) * inv_v1
            ru_cand = (v0 * rhou[c] + dv * rhou_b) * inv_v1
            rv_cand = (v0 * rhov[c] + dv * rhov_b) * inv_v1
            rw_cand = (v0 * rhow[c] + dv * rhow_b) * inv_v1
            re_cand = (v0 * rhoE[c] + dv * rhoE_b) * inv_v1
            if v1 > v0
                rho[c] = r_cand
                rhou[c] = ru_cand
                rhov[c] = rv_cand
                rhow[c] = rw_cand
                rhoE[c] = re_cand
            else
                ke_cand = r_cand > 0.0 ? 0.5 * (ru_cand * ru_cand + rv_cand * rv_cand + rw_cand * rw_cand) / r_cand : 0.0
                p_cand = (gamma - 1.0) * (re_cand - ke_cand)
                if r_cand > 1.0e-12 * rho_b && p_cand > 1.0e-12 * p_b
                    rho[c] = r_cand
                    rhou[c] = ru_cand
                    rhov[c] = rv_cand
                    rhow[c] = rw_cand
                    rhoE[c] = re_cand
                end
            end
        end
    end
end

@kernel function gather_i32_kernel!(dst, @Const(src), @Const(perm))
    i = Int32(@index(Global))
    @inbounds dst[i] = src[Int32(perm[i])]
end

@kernel function negate_f64_kernel!(dst, @Const(src))
    i = Int32(@index(Global))
    @inbounds dst[i] = -src[i]
end

@kernel function take_prefix_4f_kernel!(
    ox, oy, oz, oh,
    @Const(ix), @Const(iy), @Const(iz), @Const(ih),
    @Const(perm),
)
    i = Int32(@index(Global))
    @inbounds begin
        p = Int32(perm[i])
        ox[i] = ix[p]
        oy[i] = iy[p]
        oz[i] = iz[p]
        oh[i] = ih[p]
    end
end

@kernel function take_prefix_5f_kernel!(
    ox, oy, oz, oh, os,
    @Const(ix), @Const(iy), @Const(iz), @Const(ih), @Const(is),
    @Const(perm),
)
    i = Int32(@index(Global))
    @inbounds begin
        p = Int32(perm[i])
        ox[i] = ix[p]
        oy[i] = iy[p]
        oz[i] = iz[p]
        oh[i] = ih[p]
        os[i] = is[p]
    end
end

@kernel function compact_by_mask_5f_kernel!(
    ox, oy, oz, oh, os,
    @Const(ix), @Const(iy), @Const(iz), @Const(ih), @Const(is),
    @Const(mask), @Const(prefix_end),
)
    i = Int32(@index(Global))
    @inbounds begin
        if mask[i] == Int32(1)
            pos = prefix_end[i]
            ox[pos] = ix[i]
            oy[pos] = iy[i]
            oz[pos] = iz[i]
            oh[pos] = ih[i]
            os[pos] = is[i]
        end
    end
end

function _morton_poisson_disk_filter_with_score(
    cand_x::AbstractVector{Float64},
    cand_y::AbstractVector{Float64},
    cand_z::AbstractVector{Float64},
    cand_h::AbstractVector{Float64},
    cand_s::AbstractVector{Float64},
    domain::AbstractDomain;
    min_spacing_factor::Float64 = 0.55,
    world_quantum::Float64 = 0.0,
    max_passes::Integer = 64,
)
    backend = KernelAbstractions.get_backend(cand_x)
    n = length(cand_x)
    if n == 0
        z = zeros_device(backend, Float64, 0)
        return (z, copy(z), copy(z), copy(z), copy(z))
    end
    if n == 1
        return (copy(cand_x), copy(cand_y), copy(cand_z), copy(cand_h), copy(cand_s))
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
    if n > 2048
        hash_morton_keys_kernel!(backend)(keys; ndrange = n)
    end
    perm = sortperm(keys)

    sx = allocate_device(backend, Float64, n)
    sy = allocate_device(backend, Float64, n)
    sz = allocate_device(backend, Float64, n)
    sh = allocate_device(backend, Float64, n)
    ss = allocate_device(backend, Float64, n)
    take_prefix_5f_kernel!(backend)(sx, sy, sz, sh, ss, cand_x, cand_y, cand_z, cand_h, cand_s, perm; ndrange = n)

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
            status_tmp, status, sx, sy, sz, sh,
            grid.sorted_indices, grid.bucket_start, grid.bucket_end,
            grid.xmin, grid.ymin, grid.zmin,
            grid.inv_dx, grid.inv_dy, grid.inv_dz,
            grid.nx, grid.ny, grid.nz,
            lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
            min_spacing_factor, max_search_r;
            ndrange = n,
        )
        reject_poisson_neighbors_kernel!(backend)(
            status, status_tmp, sx, sy, sz, sh,
            grid.sorted_indices, grid.bucket_start, grid.bucket_end,
            grid.xmin, grid.ymin, grid.zmin,
            grid.inv_dx, grid.inv_dy, grid.inv_dz,
            grid.nx, grid.ny, grid.nz,
            lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
            min_spacing_factor, max_search_r;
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
    as = allocate_device(backend, Float64, n_acc)
    if n_acc > 0
        compact_by_mask_5f_kernel!(backend)(ax, ay, az, ah, as, sx, sy, sz, sh, ss, accept_mask, prefix_end; ndrange = n)
    end
    return (ax, ay, az, ah, as)
end

function _compact_active_and_state!(
    active::ActiveSetState,
    state::EulerState,
    keep_mask::AbstractVector{Int32},
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    ensure_active_cooldown!(active)
    n_old = length(active.gen_x)
    keep_end = cumsum(keep_mask)
    n_keep = Int(sum(keep_mask))

    new_gx = allocate_device(backend, Float64, n_keep)
    new_gy = allocate_device(backend, Float64, n_keep)
    new_gz = allocate_device(backend, Float64, n_keep)
    new_ch = allocate_device(backend, Float64, n_keep)
    new_id = allocate_device(backend, UInt64, n_keep)
    new_qs = allocate_device(backend, Int32, n_keep)
    new_cd = allocate_device(backend, Int32, n_keep)
    new_state = EulerState(backend, n_keep)

    if n_old > 0 && n_keep > 0
        compact_by_mask_4f_kernel!(backend)(
            new_gx, new_gy, new_gz, new_ch,
            active.gen_x, active.gen_y, active.gen_z, active.cell_h,
            keep_mask, keep_end;
            ndrange = n_old,
        )
        compact_by_mask_u64_kernel!(backend)(new_id, active.gen_id, keep_mask, keep_end; ndrange = n_old)
        compact_by_mask_i32_kernel!(backend)(new_qs, active.quiescent_steps, keep_mask, keep_end; ndrange = n_old)
        compact_by_mask_i32_kernel!(backend)(new_cd, active.adapt_cooldown, keep_mask, keep_end; ndrange = n_old)
        compact_euler_state_kernel!(backend)(
            new_state.rho, new_state.rhou, new_state.rhov, new_state.rhow, new_state.rhoE,
            state.rho, state.rhou, state.rhov, state.rhow, state.rhoE,
            keep_mask, keep_end;
            ndrange = n_old,
        )
    end

    active.gen_x = new_gx
    active.gen_y = new_gy
    active.gen_z = new_gz
    active.cell_h = new_ch
    active.gen_id = new_id
    active.quiescent_steps = new_qs
    active.adapt_cooldown = new_cd
    return (new_state, keep_end, n_keep)
end

@kernel function erode_cell_flag_kernel!(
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
        if flag_in[c] == Int32(0)
            flag_out[c] = Int32(0)
            return
        end
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        keep = Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_OPEN
                keep = Int32(0)
                break
            elseif tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c && flag_in[nbr] == Int32(0)
                    keep = Int32(0)
                    break
                end
            end
        end
        flag_out[c] = keep
    end
end

@kernel function union_cell_flag_kernel!(flag_out, @Const(flag_a), @Const(flag_b))
    c = Int32(@index(Global))
    @inbounds flag_out[c] = (flag_a[c] == Int32(1) || flag_b[c] == Int32(1)) ? Int32(1) : Int32(0)
end

"""
    morphological_close_mask!(mask_out, mask_in, graph; radius=1) -> AbstractVector{Int32}

Apply an on-device CSR morphological closing (`mask_in ∪ E^r(D^r(mask_in))`) on
`graph`, where `FACE_OPEN` acts as an exterior zero boundary during erosion while
`FACE_SOLID_WALL` does not erode. Eliminates internal 1–`radius` quiescent
pinholes in active-set existence masks without expanding open frontiers or
bridging wide physical gaps.
"""
function morphological_close_mask!(
    mask_out::AbstractVector{Int32},
    mask_in::AbstractVector{Int32},
    graph::FaceGraph;
    radius::Integer = 1,
)
    n = length(mask_in)
    n == 0 && return mask_out
    r = Int(radius)
    if r <= 0
        copyto!(mask_out, mask_in)
        return mask_out
    end
    backend = KernelAbstractions.get_backend(mask_in)
    buf_a = copy(mask_in)
    buf_b = allocate_device(backend, Int32, n)
    for _ in 1:r
        dilate_cell_flag_kernel!(backend)(
            buf_b, buf_a,
            graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
            graph.face_owner, graph.face_neighbor, graph.face_tag;
            ndrange = n,
        )
        buf_a, buf_b = buf_b, buf_a
    end
    for _ in 1:r
        erode_cell_flag_kernel!(backend)(
            buf_b, buf_a,
            graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
            graph.face_owner, graph.face_neighbor, graph.face_tag;
            ndrange = n,
        )
        buf_a, buf_b = buf_b, buf_a
    end
    union_cell_flag_kernel!(backend)(mask_out, mask_in, buf_a; ndrange = n)
    return mask_out
end

@inline function nearest_fluid_spacing_in_grid(
    qx::Float64,
    qy::Float64,
    qz::Float64,
    max_search_r::Float64,
    px, py, pz, ph,
    sorted_indices, bucket_start, bucket_end,
    gxmin::Float64, gymin::Float64, gzmin::Float64,
    ginv_dx::Float64, ginv_dy::Float64, ginv_dz::Float64,
    gnx::Int32, gny::Int32, gnz::Int32,
    lx::Float64, ly::Float64, lz::Float64,
    periodic_x::Bool, periodic_y::Bool, periodic_z::Bool,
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

        best_d2 = max_search_r * max_search_r
        best_h = 0.0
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
                        d2 = ddx * ddx + ddy * ddy + ddz * ddz
                        if d2 < best_d2
                            best_d2 = d2
                            best_h = ph[k]
                        end
                    end
                end
            end
        end
        return best_h
    end
end

@kernel function detect_enclosed_ambient_pinholes_kernel!(
    cand_x,
    cand_y,
    cand_z,
    cand_h,
    valid_mask,
    @Const(amb_x),
    @Const(amb_y),
    @Const(amb_z),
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
    dedup_factor::Float64,
    max_search_r::Float64,
    slab_axis::Int32,
    close_radius_factor::Float64,
    cos_cone::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        ax = amb_x[i]
        ay = amb_y[i]
        az = amb_z[i]
        if !point_inside_domain_and_sdf(domain, sdf, ax, ay, az)
            valid_mask[i] = Int32(0)
            return
        end

        h_loc = nearest_fluid_spacing_in_grid(
            ax, ay, az, max_search_r,
            gen_x, gen_y, gen_z, cell_h,
            sorted_indices, bucket_start, bucket_end,
            gxmin, gymin, gzmin, ginv_dx, ginv_dy, ginv_dz,
            gnx, gny, gnz, lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
        )
        if h_loc <= 0.0
            valid_mask[i] = Int32(0)
            return
        end

        phi_w, wgx, wgy, wgz, _ = eval_wall_distance_and_curvature(domain, sdf, ax, ay, az, h_loc)
        if isfinite(phi_w) && phi_w < 0.35 * h_loc
            valid_mask[i] = Int32(0)
            return
        end

        too_close = has_nearby_point_in_grid(
            ax, ay, az, h_loc,
            dedup_factor, max_search_r,
            gen_x, gen_y, gen_z, cell_h,
            sorted_indices, bucket_start, bucket_end,
            gxmin, gymin, gzmin, ginv_dx, ginv_dy, ginv_dz,
            gnx, gny, gnz, lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
        )
        if too_close
            valid_mask[i] = Int32(0)
            return
        end

        cone_r = close_radius_factor * h_loc
        enclosed = true
        for dir_id in Int32(1):Int32(6)
            if slab_axis == Int32(1) && (dir_id == Int32(1) || dir_id == Int32(2))
                continue
            elseif slab_axis == Int32(2) && (dir_id == Int32(3) || dir_id == Int32(4))
                continue
            elseif slab_axis == Int32(3) && (dir_id == Int32(5) || dir_id == Int32(6))
                continue
            end
            dx = dir_id == Int32(1) ? 1.0 : (dir_id == Int32(2) ? -1.0 : 0.0)
            dy = dir_id == Int32(3) ? 1.0 : (dir_id == Int32(4) ? -1.0 : 0.0)
            dz = dir_id == Int32(5) ? 1.0 : (dir_id == Int32(6) ? -1.0 : 0.0)

            wall_closed = isfinite(phi_w) && (phi_w <= 1.6 * h_loc) && (-(dx * wgx + dy * wgy + dz * wgz) > 0.75)
            if !wall_closed
                occ = has_forward_cone_occluder_in_grid(
                    ax, ay, az, dx, dy, dz,
                    Int32(0), cone_r, cos_cone,
                    gen_x, gen_y, gen_z,
                    sorted_indices, bucket_start, bucket_end,
                    gxmin, gymin, gzmin, ginv_dx, ginv_dy, ginv_dz,
                    gnx, gny, gnz, lx, ly, lz,
                    domain.periodic_x, domain.periodic_y, domain.periodic_z,
                )
                if !occ
                    enclosed = false
                    break
                end
            end
        end

        if enclosed
            cand_x[i] = ax
            cand_y[i] = ay
            cand_z[i] = az
            cand_h[i] = h_loc
            valid_mask[i] = Int32(1)
        else
            valid_mask[i] = Int32(0)
        end
    end
end

"""
    close_internal_pinholes!(active, state, eos, ref, domain, sdf, config; vol_pre=nothing, max_cells=typemax(Int64), close_radius_factor=2.2, cos_cone=0.80, cooldown_steps=DEFAULT_ADAPT_COOLDOWN_STEPS, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, Int)

Detect virtual ambient frontier sites trapped inside small internal geometric
pinholes (enclosed on all active cardinal directions within
`close_radius_factor * h_local`, never bridging wide physical gaps such as
developing channel cores) and promote them conservatively into active fluid
cells. Returns `(new_state, n_pinholes_closed)`.
"""
function close_internal_pinholes!(
    active::ActiveSetState,
    state::EulerState,
    eos::IdealGasEOS,
    ref::ActiveSetReference,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    vol_pre::Union{Nothing, AbstractVector{Float64}} = nothing,
    max_cells::Integer = typemax(Int64),
    close_radius_factor::Float64 = 2.2,
    cos_cone::Float64 = 0.80,
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    graph_pre::Union{Nothing, FaceGraph} = nothing,
    return_step::Bool = false,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    n_cur = length(active.gen_x)
    n_amb = length(active.amb_x)
    headroom = max(0, Int(max_cells) - n_cur)
    if n_cur == 0 || n_amb == 0 || headroom == 0
        return return_step ? (state, 0, nothing) : (state, 0)
    end

    _, _, slab_axis = detect_mesh_dimension(active.gen_x, active.gen_y, active.gen_z, domain)
    grid = build_spatial_grid(backend, active.gen_x, active.gen_y, active.gen_z, domain; target_per_cell = 4.0)
    h_max_cur = Float64(maximum(active.cell_h))
    max_search_r = max(close_radius_factor, 2.0) * h_max_cur * (1.0 + 1.0e-9)
    lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
    ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
    lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

    cand_x = allocate_device(backend, Float64, n_amb)
    cand_y = allocate_device(backend, Float64, n_amb)
    cand_z = allocate_device(backend, Float64, n_amb)
    cand_h = allocate_device(backend, Float64, n_amb)
    valid_mask = zeros_device(backend, Int32, n_amb)

    detect_enclosed_ambient_pinholes_kernel!(backend)(
        cand_x, cand_y, cand_z, cand_h, valid_mask,
        active.amb_x, active.amb_y, active.amb_z,
        active.gen_x, active.gen_y, active.gen_z, active.cell_h,
        grid.sorted_indices, grid.bucket_start, grid.bucket_end,
        grid.xmin, grid.ymin, grid.zmin,
        grid.inv_dx, grid.inv_dy, grid.inv_dz,
        grid.nx, grid.ny, grid.nz,
        lx, ly, lz,
        domain, sdf,
        config.dedup_factor, max_search_r,
        slab_axis, close_radius_factor, cos_cone;
        ndrange = n_amb,
    )

    pref = cumsum(valid_mask)
    n_valid = Int(sum(valid_mask))
    if n_valid == 0
        return return_step ? (state, 0, nothing) : (state, 0)
    end

    vx = allocate_device(backend, Float64, n_valid)
    vy = allocate_device(backend, Float64, n_valid)
    vz = allocate_device(backend, Float64, n_valid)
    vh = allocate_device(backend, Float64, n_valid)
    compact_by_mask_4f_kernel!(backend)(vx, vy, vz, vh, cand_x, cand_y, cand_z, cand_h, valid_mask, pref; ndrange = n_amb)

    wq = max(0.05 * config.h0, 1.0e-6)
    px, py, pz, ph = morton_poisson_disk_filter(vx, vy, vz, vh, domain; min_spacing_factor = config.dedup_factor, world_quantum = wq)
    n_ins = min(length(px), headroom)
    if n_ins == 0
        return return_step ? (state, 0, nothing) : (state, 0)
    end

    if n_ins < length(px)
        px = copy(view(px, 1:n_ins))
        py = copy(view(py, 1:n_ins))
        pz = copy(view(pz, 1:n_ins))
        ph = copy(view(ph, 1:n_ins))
    end

    v_pre = if vol_pre !== nothing && length(vol_pre) == n_cur
        vol_pre
    else
        build_active_static_step(active, 1.0, domain; sdf = sdf, max_planes = max_planes, max_vertices = max_vertices).vol_mid
    end

    new_state, step_post = _insert_candidates_conservatively!(
        active, state, v_pre, px, py, pz, ph,
        domain, sdf, config, eos, ref;
        cooldown_steps = cooldown_steps,
        graph_pre = (graph_pre !== nothing && Int(graph_pre.n_cells) == n_cur) ? graph_pre : nothing,
        return_step = true,
        max_planes = max_planes,
        max_vertices = max_vertices,
    )
    return return_step ? (new_state, n_ins, step_post) : (new_state, n_ins)
end

@kernel function init_component_ids_kernel!(comp_id)
    c = Int32(@index(Global))
    @inbounds comp_id[c] = c
end

@kernel function cc_relax_edges_kernel!(
    comp_out,
    @Const(comp_in),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    c = Int32(@index(Global))
    @inbounds begin
        m = comp_in[c]
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c
                    ln = comp_in[nbr]
                    if ln < m
                        m = ln
                    end
                end
            end
        end
        comp_out[c] = m
    end
end

@kernel function cc_pointer_double_kernel!(comp_out, @Const(comp_in))
    c = Int32(@index(Global))
    @inbounds begin
        p = comp_in[c]
        comp_out[c] = comp_in[p]
    end
end

@kernel function cc_diff_count_kernel!(diff_mask, @Const(a), @Const(b))
    c = Int32(@index(Global))
    @inbounds diff_mask[c] = a[c] != b[c] ? Int32(1) : Int32(0)
end

"""
    label_connected_components!(comp_id, graph; max_iters=0) -> AbstractVector{Int32}

Compute exact connected components of the interior/periodic cell adjacency graph
on-device using atomic-free monotonic minimum-label edge relaxation interleaved
with pointer doubling (`comp_id[c] <= c` forest invariant). Every cell `c`
receives the exact minimum `Int32` cell index in its connected component,
bit-identically on `CPU()` and `CUDABackend()`.
"""
function label_connected_components!(
    comp_id::AbstractVector{Int32},
    graph::FaceGraph;
    max_iters::Integer = 0,
)
    n = length(comp_id)
    n == 0 && return comp_id
    backend = KernelAbstractions.get_backend(comp_id)
    init_component_ids_kernel!(backend)(comp_id; ndrange = n)
    n == 1 && return comp_id

    buf_a = comp_id
    buf_b = allocate_device(backend, Int32, n)
    diff_mask = allocate_device(backend, Int32, n)
    limit = max_iters > 0 ? Int(max_iters) : max(n, 32)

    for _ in 1:limit
        cc_relax_edges_kernel!(backend)(
            buf_b, buf_a,
            graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
            graph.face_owner, graph.face_neighbor, graph.face_tag;
            ndrange = n,
        )
        cc_diff_count_kernel!(backend)(diff_mask, buf_a, buf_b; ndrange = n)
        if Int(sum(diff_mask)) == 0
            if buf_b !== comp_id
                copyto!(comp_id, buf_b)
            end
            return comp_id
        end
        cc_pointer_double_kernel!(backend)(buf_a, buf_b; ndrange = n)
        cc_pointer_double_kernel!(backend)(buf_b, buf_a; ndrange = n)
        buf_a, buf_b = buf_b, buf_a
    end
    if buf_a !== comp_id
        copyto!(comp_id, buf_a)
    end
    return comp_id
end

@kernel function mark_wall_collar_cells_kernel!(
    is_collar,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(cell_h),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(face_tag),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    collar_radius::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        flag = Int32(0)
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            if face_tag[cell_face_ids[idx]] == FACE_SOLID_WALL
                flag = Int32(1)
                break
            end
        end
        if flag == Int32(0) && collar_radius > 0.0
            phi_w, _, _, _, _ = eval_wall_distance_and_curvature(domain, sdf, gen_x[c], gen_y[c], gen_z[c], cell_h[c])
            if isfinite(phi_w) && phi_w <= collar_radius
                flag = Int32(1)
            end
        end
        is_collar[c] = flag
    end
end

"""
    mark_wall_collar_cells!(is_collar, active, graph, domain, sdf; collar_radius=0.0, collar_hops=2) -> AbstractVector{Int32}

Mark every cell belonging to a solid-wall collar (`FACE_SOLID_WALL` boundary or
within `collar_radius` of any `sdf` or `FACE_SOLID_WALL` domain boundary). When
`collar_radius <= 0`, dilates direct wall-touching cells by `collar_hops` hops.
"""
function mark_wall_collar_cells!(
    is_collar::AbstractVector{Int32},
    active::ActiveSetState,
    graph::FaceGraph,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF;
    collar_radius::Float64 = 0.0,
    collar_hops::Integer = 2,
)
    n = length(is_collar)
    n == 0 && return is_collar
    backend = KernelAbstractions.get_backend(is_collar)
    mark_wall_collar_cells_kernel!(backend)(
        is_collar,
        active.gen_x, active.gen_y, active.gen_z, active.cell_h,
        graph.cell_face_offsets, graph.cell_face_ids, graph.face_tag,
        domain, sdf, collar_radius;
        ndrange = n,
    )
    if collar_radius <= 0.0 && collar_hops > 0
        tmp = allocate_device(backend, Int32, n)
        src = is_collar
        dst = tmp
        for _ in 1:Int(collar_hops)
            dilate_cell_flag_kernel!(backend)(
                dst, src,
                graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
                graph.face_owner, graph.face_neighbor, graph.face_tag;
                ndrange = n,
            )
            src, dst = dst, src
        end
        if src !== is_collar
            copyto!(is_collar, src)
        end
    end
    return is_collar
end

@kernel function compute_interior_degree_kernel!(
    deg_int,
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        deg = Int32(0)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c
                    dup = false
                    for prev in s:(idx - Int32(1))
                        fp = cell_face_ids[prev]
                        tp = face_tag[fp]
                        if tp == FACE_INTERIOR || tp == FACE_PERIODIC
                            pn = cell_face_sign[prev] > Int8(0) ? face_neighbor[fp] : face_owner[fp]
                            if pn == nbr
                                dup = true
                                break
                            end
                        end
                    end
                    if !dup
                        deg += Int32(1)
                    end
                end
            end
        end
        deg_int[c] = deg
    end
end

@kernel function filter_non_bridge_candidates_kernel!(cand_mask, @Const(is_bridge))
    c = Int32(@index(Global))
    @inbounds begin
        if is_bridge[c] != Int32(0)
            cand_mask[c] = Int32(0)
        end
    end
end

@kernel function mark_bridge_cells_kernel!(
    is_bridge,
    @Const(deg_int),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(cand_mask),
    use_cand_mask::Bool,
)
    c = Int32(@index(Global))
    @inbounds begin
        if use_cand_mask && cand_mask[c] == Int32(0)
            is_bridge[c] = Int32(0)
            return
        end
        deg = deg_int[c]
        if deg == Int32(0)
            is_bridge[c] = Int32(1)
            return
        end
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        n_slots = e - s + Int32(1)
        if n_slots > Int32(64)
            is_bridge[c] = Int32(1)
            return
        end
        if deg == Int32(1)
            for idx in s:e
                f = cell_face_ids[idx]
                tag = face_tag[f]
                if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                    nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                    if nbr > Int32(0) && nbr != c
                        is_bridge[c] = deg_int[nbr] <= Int32(1) ? Int32(1) : Int32(0)
                        return
                    end
                end
            end
            is_bridge[c] = Int32(1)
            return
        end

        all_bits = UInt64(0)
        first_bit = UInt64(0)
        for b in Int32(0):(n_slots - Int32(1))
            idx = s + b
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c
                    if deg_int[nbr] <= Int32(1)
                        is_bridge[c] = Int32(1)
                        return
                    end
                    bit = UInt64(1) << b
                    all_bits |= bit
                    if first_bit == UInt64(0)
                        first_bit = bit
                    end
                end
            end
        end

        visited = first_bit
        frontier = first_bit
        for _ in Int32(1):n_slots
            frontier == UInt64(0) && break
            next_front = UInt64(0)
            unvis = all_bits & ~visited
            unvis == UInt64(0) && break
            for b in Int32(0):(n_slots - Int32(1))
                if (frontier & (UInt64(1) << b)) == UInt64(0)
                    continue
                end
                idx_u = s + b
                fu = cell_face_ids[idx_u]
                u = cell_face_sign[idx_u] > Int8(0) ? face_neighbor[fu] : face_owner[fu]
                su = cell_face_offsets[u]
                eu = cell_face_offsets[u + Int32(1)] - Int32(1)
                for iu in su:eu
                    fw = cell_face_ids[iu]
                    tw = face_tag[fw]
                    if tw == FACE_INTERIOR || tw == FACE_PERIODIC
                        w = cell_face_sign[iu] > Int8(0) ? face_neighbor[fw] : face_owner[fw]
                        if w > Int32(0) && w != c && w != u
                            matched_direct = false
                            for b2 in Int32(0):(n_slots - Int32(1))
                                bit2 = UInt64(1) << b2
                                if (unvis & bit2) != UInt64(0)
                                    idx2 = s + b2
                                    f2 = cell_face_ids[idx2]
                                    n2 = cell_face_sign[idx2] > Int8(0) ? face_neighbor[f2] : face_owner[f2]
                                    if n2 == w
                                        visited |= bit2
                                        next_front |= bit2
                                        unvis &= ~bit2
                                        matched_direct = true
                                    end
                                end
                            end
                            if !matched_direct && unvis != UInt64(0)
                                sw = cell_face_offsets[w]
                                ew = cell_face_offsets[w + Int32(1)] - Int32(1)
                                for iw in sw:ew
                                    fv = cell_face_ids[iw]
                                    tv = face_tag[fv]
                                    if tv == FACE_INTERIOR || tv == FACE_PERIODIC
                                        v = cell_face_sign[iw] > Int8(0) ? face_neighbor[fv] : face_owner[fv]
                                        if v > Int32(0) && v != c && v != w
                                            for b2 in Int32(0):(n_slots - Int32(1))
                                                bit2 = UInt64(1) << b2
                                                if (unvis & bit2) != UInt64(0)
                                                    idx2 = s + b2
                                                    f2 = cell_face_ids[idx2]
                                                    n2 = cell_face_sign[idx2] > Int8(0) ? face_neighbor[f2] : face_owner[f2]
                                                    if n2 == v
                                                        visited |= bit2
                                                        next_front |= bit2
                                                        unvis &= ~bit2
                                                    end
                                                end
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
            frontier = next_front
        end

        is_bridge[c] = (visited == all_bits) ? Int32(0) : Int32(1)
    end
end

"""
    mark_bridge_cells!(is_bridge, graph; deg_int=nothing) -> AbstractVector{Int32}

Identify local articulation / bridge cells in `graph` on-device using a
register-only 64-bit bitmask BFS over each cell's interior/periodic 1-ring
neighborhood. A cell is marked as a bridge (`1`) if deleting it would disconnect
its 1-ring neighbors or strand a degree-1 neighbor.
"""
function mark_bridge_cells!(
    is_bridge::AbstractVector{Int32},
    graph::FaceGraph;
    deg_int::Union{Nothing, AbstractVector{Int32}} = nothing,
    cand_mask::Union{Nothing, AbstractVector{Int32}} = nothing,
)
    n = length(is_bridge)
    n == 0 && return is_bridge
    backend = KernelAbstractions.get_backend(is_bridge)
    deg = deg_int === nothing ? allocate_device(backend, Int32, n) : deg_int
    if deg_int === nothing
        compute_interior_degree_kernel!(backend)(
            deg,
            graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
            graph.face_owner, graph.face_neighbor, graph.face_tag;
            ndrange = n,
        )
    end
    use_mask = cand_mask !== nothing && length(cand_mask) == n
    mask_arg = use_mask ? cand_mask : deg
    mark_bridge_cells_kernel!(backend)(
        is_bridge, deg,
        graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
        graph.face_owner, graph.face_neighbor, graph.face_tag,
        mask_arg, use_mask;
        ndrange = n,
    )
    return is_bridge
end

@kernel function mark_dangling_cells_kernel!(
    dangling_mask,
    @Const(deg_int),
    @Const(is_collar),
)
    c = Int32(@index(Global))
    @inbounds dangling_mask[c] = (deg_int[c] <= Int32(1) && is_collar[c] == Int32(0)) ? Int32(1) : Int32(0)
end

"""
    cull_dangling_cells!(active, state, eos, ref, domain, sdf, config; step=nothing, collar_radius=active_collar_radius(config), max_passes=3, min_cells=0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, Int)

Iteratively eliminate dangling whisker cells (`<= 1` distinct interior/periodic
neighbor outside solid-wall collars) on-device, refreshing virtual ambient sites
and preserving exact base-flow states. Returns `(new_state, n_dangling_culled)`.
"""
function cull_dangling_cells!(
    active::ActiveSetState,
    state::EulerState,
    eos::IdealGasEOS,
    ref::ActiveSetReference,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    collar_radius::Float64 = active_collar_radius(config),
    max_passes::Integer = 3,
    min_cells::Integer = 0,
    extra_f64::Union{Nothing, AbstractVector{Float64}} = nothing,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    cur_state = state
    cur_extra = extra_f64
    total_culled = 0
    cur_step = step

    rho_b = ref.rho_base
    rhou_b = rho_b * ref.u_base
    rhov_b = rho_b * ref.v_base
    rhow_b = rho_b * ref.w_base
    rhoE_b = eos_total_energy(eos, rho_b, ref.u_base, ref.v_base, ref.w_base, ref.p_base)

    for pass in 1:Int(max_passes)
        n_cells = length(active.gen_x)
        n_cells <= Int(min_cells) && break

        if cur_step === nothing || pass > 1 || length(cur_step.vol_mid) != n_cells
            cur_step = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
            )
        end
        graph = cur_step.graph_mid
        vol_pre_all = cur_step.vol_end

        deg_int = allocate_device(backend, Int32, n_cells)
        compute_interior_degree_kernel!(backend)(
            deg_int,
            graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
            graph.face_owner, graph.face_neighbor, graph.face_tag;
            ndrange = n_cells,
        )
        is_collar = zeros_device(backend, Int32, n_cells)
        mark_wall_collar_cells!(is_collar, active, graph, domain, sdf; collar_radius = collar_radius)

        del_mask = zeros_device(backend, Int32, n_cells)
        mark_dangling_cells_kernel!(backend)(del_mask, deg_int, is_collar; ndrange = n_cells)
        n_del = Int(sum(del_mask))
        n_del == 0 && break

        max_allow = max(0, n_cells - Int(min_cells))
        if n_del > max_allow
            max_allow == 0 && break
            p_pref = cumsum(del_mask)
            clamp_prune_mask_kernel!(backend)(del_mask, p_pref, Int32(max_allow); ndrange = n_cells)
            n_del = max_allow
        end

        keep_mask = allocate_device(backend, Int32, n_cells)
        invert_mask_kernel!(backend)(keep_mask, del_mask; ndrange = n_cells)
        cur_state, keep_end, n_keep = _compact_active_and_state!(active, cur_state, keep_mask)
        if cur_extra !== nothing && length(cur_extra) == n_cells
            next_extra = allocate_device(backend, Float64, n_keep)
            if n_keep > 0
                compact_by_mask_f_kernel!(backend)(next_extra, cur_extra, keep_mask, keep_end; ndrange = n_cells)
            end
            cur_extra = next_extra
        end

        vol_pre_kept = allocate_device(backend, Float64, n_keep)
        if n_keep > 0
            compact_by_mask_f_kernel!(backend)(vol_pre_kept, vol_pre_all, keep_mask, keep_end; ndrange = n_cells)
        end

        update_virtual_ambient_sites!(active, domain, sdf, config)
        if n_keep > 0
            cur_step = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
            )
            ambient_volume_exchange_exact_kernel!(backend)(
                cur_state.rho, cur_state.rhou, cur_state.rhov, cur_state.rhow, cur_state.rhoE,
                vol_pre_kept, cur_step.vol_mid,
                rho_b, rhou_b, rhov_b, rhow_b, rhoE_b,
                eos.gamma, ref.p_base;
                ndrange = n_keep,
            )
        end
        total_culled += n_del
    end

    if extra_f64 !== nothing
        return (cur_state, total_culled, cur_extra)
    end
    return (cur_state, total_culled)
end

@kernel function mark_core_perturbed_kernel!(is_core, @Const(sensor), eps_core::Float64)
    c = Int32(@index(Global))
    @inbounds is_core[c] = sensor[c] > eps_core ? Int32(1) : Int32(0)
end

@kernel function find_comp_run_bounds_kernel!(run_start, run_end, @Const(sorted_comp), n::Int32)
    i = Int32(@index(Global))
    @inbounds begin
        r = sorted_comp[i]
        if i == Int32(1) || sorted_comp[i - Int32(1)] != r
            run_start[r] = i
        end
        if i == n || sorted_comp[i + Int32(1)] != r
            run_end[r] = i
        end
    end
end

@kernel function mark_debris_cells_kernel!(
    debris_mask,
    comp_size_out,
    @Const(comp_id),
    @Const(run_start),
    @Const(run_end),
    @Const(collar_pref),
    @Const(core_pref),
    n_min::Int32,
)
    c = Int32(@index(Global))
    @inbounds begin
        r = comp_id[c]
        s = run_start[r]
        e = run_end[r]
        sz = e - s + Int32(1)
        comp_size_out[c] = sz
        collar_cnt = collar_pref[e] - (s > Int32(1) ? collar_pref[s - Int32(1)] : Int32(0))
        core_cnt = core_pref[e] - (s > Int32(1) ? core_pref[s - Int32(1)] : Int32(0))
        keep = (collar_cnt > Int32(0)) || (core_cnt > Int32(0) && sz >= n_min)
        debris_mask[c] = keep ? Int32(0) : Int32(1)
    end
end

@kernel function protect_largest_comp_kernel!(debris_mask, @Const(comp_size), max_sz::Int32)
    c = Int32(@index(Global))
    @inbounds begin
        if comp_size[c] == max_sz
            debris_mask[c] = Int32(0)
        end
    end
end

"""
    cull_detached_debris!(active, state, sensor, eos, ref, domain, sdf, config; step=nothing, eps_core=config.eps_grow, collar_radius=active_collar_radius(config), min_component_cells=0, min_cells=0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, Int)

Eliminate wall-detached connected components that either contain zero
core-perturbed cells (`sensor <= eps_core`) or fewer than `N_min` cells
(`N_min = 4` in 2D slabs, `8` in 3D when `min_component_cells <= 0`), while
preserving developing dual-wall boundary layers, multi-body wall collars, and
coherent detached vortices/pulses. Returns `(new_state, n_debris_culled)`.
"""
function cull_detached_debris!(
    active::ActiveSetState,
    state::EulerState,
    sensor::AbstractVector{Float64},
    eos::IdealGasEOS,
    ref::ActiveSetReference,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    eps_core::Float64 = config.eps_grow,
    collar_radius::Float64 = active_collar_radius(config),
    min_component_cells::Integer = 0,
    min_cells::Integer = 0,
    extra_f64::Union{Nothing, AbstractVector{Float64}} = nothing,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    n_cells = length(active.gen_x)
    if n_cells == 0 || n_cells <= Int(min_cells)
        return extra_f64 === nothing ? (state, 0) : (state, 0, extra_f64)
    end

    cur_step = if step !== nothing && length(step.vol_mid) == n_cells
        step
    else
        build_active_static_step(active, 1.0, domain; sdf = sdf, max_planes = max_planes, max_vertices = max_vertices)
    end
    graph = cur_step.graph_mid
    vol_pre_all = cur_step.vol_end

    dim, _, _ = detect_mesh_dimension(active.gen_x, active.gen_y, active.gen_z, domain)
    n_min = min_component_cells > 0 ? Int32(min_component_cells) :
        (dim == Int32(2) ? DEFAULT_MIN_COMPONENT_CELLS_2D : DEFAULT_MIN_COMPONENT_CELLS_3D)

    comp_id = allocate_device(backend, Int32, n_cells)
    label_connected_components!(comp_id, graph)

    is_collar = zeros_device(backend, Int32, n_cells)
    mark_wall_collar_cells!(is_collar, active, graph, domain, sdf; collar_radius = collar_radius)

    is_core = zeros_device(backend, Int32, n_cells)
    mark_core_perturbed_kernel!(backend)(is_core, sensor, eps_core; ndrange = n_cells)

    perm = sortperm(comp_id)
    sorted_comp = allocate_device(backend, Int32, n_cells)
    sorted_collar = allocate_device(backend, Int32, n_cells)
    sorted_core = allocate_device(backend, Int32, n_cells)
    gather_i32_kernel!(backend)(sorted_comp, comp_id, perm; ndrange = n_cells)
    gather_i32_kernel!(backend)(sorted_collar, is_collar, perm; ndrange = n_cells)
    gather_i32_kernel!(backend)(sorted_core, is_core, perm; ndrange = n_cells)

    run_start = zeros_device(backend, Int32, n_cells)
    run_end = zeros_device(backend, Int32, n_cells)
    find_comp_run_bounds_kernel!(backend)(run_start, run_end, sorted_comp, Int32(n_cells); ndrange = n_cells)

    collar_pref = cumsum(sorted_collar)
    core_pref = cumsum(sorted_core)

    debris_mask = zeros_device(backend, Int32, n_cells)
    comp_size = zeros_device(backend, Int32, n_cells)
    mark_debris_cells_kernel!(backend)(
        debris_mask, comp_size,
        comp_id, run_start, run_end, collar_pref, core_pref, n_min;
        ndrange = n_cells,
    )

    n_debris = Int(sum(debris_mask))
    if n_debris == 0
        return extra_f64 === nothing ? (state, 0) : (state, 0, extra_f64)
    end
    if n_cells - n_debris < Int(min_cells) && Int(min_cells) > 0
        max_sz = Int32(maximum(comp_size))
        protect_largest_comp_kernel!(backend)(debris_mask, comp_size, max_sz; ndrange = n_cells)
        n_debris = Int(sum(debris_mask))
        if n_debris == 0 || (n_cells - n_debris < Int(min_cells))
            return extra_f64 === nothing ? (state, 0) : (state, 0, extra_f64)
        end
    end

    keep_mask = allocate_device(backend, Int32, n_cells)
    invert_mask_kernel!(backend)(keep_mask, debris_mask; ndrange = n_cells)
    new_state, keep_end, n_keep = _compact_active_and_state!(active, state, keep_mask)
    next_extra = extra_f64
    if extra_f64 !== nothing && length(extra_f64) == n_cells
        next_extra = allocate_device(backend, Float64, n_keep)
        if n_keep > 0
            compact_by_mask_f_kernel!(backend)(next_extra, extra_f64, keep_mask, keep_end; ndrange = n_cells)
        end
    end

    vol_pre_kept = allocate_device(backend, Float64, n_keep)
    if n_keep > 0
        compact_by_mask_f_kernel!(backend)(vol_pre_kept, vol_pre_all, keep_mask, keep_end; ndrange = n_cells)
    end

    update_virtual_ambient_sites!(active, domain, sdf, config)
    if n_keep > 0
        step_post = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
        )
        rho_b = ref.rho_base
        rhou_b = rho_b * ref.u_base
        rhov_b = rho_b * ref.v_base
        rhow_b = rho_b * ref.w_base
        rhoE_b = eos_total_energy(eos, rho_b, ref.u_base, ref.v_base, ref.w_base, ref.p_base)
        ambient_volume_exchange_exact_kernel!(backend)(
            new_state.rho, new_state.rhou, new_state.rhov, new_state.rhow, new_state.rhoE,
            vol_pre_kept, step_post.vol_mid,
            rho_b, rhou_b, rhov_b, rhow_b, rhoE_b,
            eos.gamma, ref.p_base;
            ndrange = n_keep,
        )
    end
    if extra_f64 !== nothing
        return (new_state, n_debris, next_extra)
    end
    return (new_state, n_debris)
end

@kernel function compute_donor_priority_kernel!(
    donor_rank_key,
    rho_need_out,
    cand_mask,
    @Const(vol),
    @Const(h_target),
    @Const(sensor),
    @Const(is_frontier),
    @Const(grow_flag),
    @Const(is_collar),
    @Const(is_bridge),
    @Const(deg_int),
    @Const(adapt_cooldown),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    sdf::AbstractFluidSDF,
    dim::Int32,
    slab_thickness::Float64,
    eps_grow::Float64,
    max_wake_distance::Float64,
    max_donor_rho::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        h_act = cell_characteristic_length(vol[c], dim, slab_thickness)
        ht = h_target[c]
        rn = (isfinite(ht) && ht > 0.0) ? (h_act / max(ht, 1.0e-30)) : 0.0
        if isnan(rn)
            rn = 0.0
        end
        rho_need_out[c] = rn

        ineligible = (is_collar[c] == Int32(1)) ||
                     (is_bridge[c] == Int32(1)) ||
                     (deg_int[c] <= Int32(0)) ||
                     (adapt_cooldown[c] > Int32(0)) ||
                     (is_frontier[c] == Int32(1) && grow_flag[c] == Int32(1)) ||
                     (rn > max_donor_rho)
        if ineligible
            donor_rank_key[c] = Inf
            cand_mask[c] = Int32(0)
            return
        end

        phi, _, _, _ = eval_sdf(sdf, gen_x[c], gen_y[c], gen_z[c])
        beyond_wake = isfinite(max_wake_distance) && isfinite(phi) && (phi > max_wake_distance)
        if is_frontier[c] == Int32(1) && (beyond_wake || sensor[c] <= eps_grow)
            rho_need_out[c] = 0.0
            donor_rank_key[c] = -1.0e6 + rn
        elseif is_frontier[c] == Int32(0)
            donor_rank_key[c] = rn
        else
            donor_rank_key[c] = rn + 1.0e6
        end
        cand_mask[c] = Int32(1)
    end
end

@kernel function select_1hop_priority_winners_kernel!(
    win1,
    @Const(cand_mask),
    @Const(rank_key),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    c = Int32(@index(Global))
    @inbounds begin
        if cand_mask[c] == Int32(0)
            win1[c] = Int32(0)
            return
        end
        kc = rank_key[c]
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c && cand_mask[nbr] == Int32(1)
                    kn = rank_key[nbr]
                    if (kn < kc) || (kn == kc && nbr < c)
                        win1[c] = Int32(0)
                        return
                    end
                end
            end
        end
        win1[c] = Int32(1)
    end
end

@kernel function assign_priority_donor_kernel!(
    donor_id,
    @Const(win1),
    @Const(rank_key),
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
        best_k = Inf
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c && win1[nbr] == Int32(1)
                    kn = rank_key[nbr]
                    if (best == Int32(0)) || (kn < best_k) || (kn == best_k && nbr < best)
                        best = nbr
                        best_k = kn
                    end
                end
            end
        end
        donor_id[c] = best
    end
end

@kernel function mask_rank_key_kernel!(masked_key, @Const(del_mask), @Const(rank_key))
    c = Int32(@index(Global))
    @inbounds masked_key[c] = del_mask[c] == Int32(1) ? rank_key[c] : Inf
end

@kernel function select_top_k_from_perm_kernel!(del_mask, @Const(perm))
    i = Int32(@index(Global))
    @inbounds del_mask[Int32(perm[i])] = Int32(1)
end

@kernel function count_gain_margin_pairs_kernel!(
    pair_ok,
    @Const(want_rho_desc),
    @Const(donor_rho_all),
    @Const(donor_perm_asc),
    gain_margin::Float64,
)
    k = Int32(@index(Global))
    @inbounds begin
        d_idx = Int32(donor_perm_asc[k])
        rho_w = want_rho_desc[k]
        rho_d = donor_rho_all[d_idx]
        pair_ok[k] = (rho_w > gain_margin * max(rho_d, 1.0e-12)) ? Int32(1) : Int32(0)
    end
end

@kernel function compute_deleted_gain_and_area_sum_kernel!(
    del_gain_sum,
    del_area_sum,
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
    @Const(face_area),
)
    d = Int32(@index(Global))
    @inbounds begin
        if del_mask[d] == Int32(0)
            del_gain_sum[d] = 0.0
            del_area_sum[d] = 0.0
            return
        end
        s = cell_face_offsets[d]
        e = cell_face_offsets[d + Int32(1)] - Int32(1)
        acc_v = 0.0
        acc_a = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != d
                    kn = old_to_new[nbr]
                    if kn > Int32(0)
                        acc_a += face_area[f]
                        dup = false
                        for prev in s:(idx - Int32(1))
                            fp = cell_face_ids[prev]
                            tp = face_tag[fp]
                            if tp == FACE_INTERIOR || tp == FACE_PERIODIC
                                pn = cell_face_sign[prev] > Int8(0) ? face_neighbor[fp] : face_owner[fp]
                                if pn == nbr
                                    dup = true
                                    break
                                end
                            end
                        end
                        if !dup
                            acc_v += max(vol_post[kn] - vol_pre[nbr], 0.0)
                        end
                    end
                end
            end
        end
        del_gain_sum[d] = acc_v
        del_area_sum[d] = acc_a
    end
end

@kernel function redistribute_harvested_donors_kernel!(
    rho_out,
    rhou_out,
    rhov_out,
    rhow_out,
    rhoE_out,
    cooldown_out,
    @Const(rho_in),
    @Const(rhou_in),
    @Const(rhov_in),
    @Const(rhow_in),
    @Const(rhoE_in),
    @Const(cooldown_in),
    @Const(keep_mask),
    @Const(old_to_new),
    @Const(del_mask),
    @Const(del_gain_sum),
    @Const(del_area_sum),
    @Const(vol_pre),
    @Const(vol_post),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    rho_b::Float64,
    rhou_b::Float64,
    rhov_b::Float64,
    rhow_b::Float64,
    rhoE_b::Float64,
    gamma::Float64,
    p_b::Float64,
    cooldown_steps::Int32,
)
    k = Int32(@index(Global))
    @inbounds begin
        if keep_mask[k] == Int32(0)
            return
        end
        kn = old_to_new[k]
        v0 = vol_pre[k]
        v1 = vol_post[kn]
        dv = v1 - v0
        inv_v1 = 1.0 / max(v1, 1.0e-30)

        donor = Int32(0)
        donor_area = 0.0
        s = cell_face_offsets[k]
        e = cell_face_offsets[k + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != k && del_mask[nbr] == Int32(1)
                    donor = nbr
                    donor_area += face_area[f]
                end
            end
        end

        if donor > Int32(0) && vol_pre[donor] > 0.0
            sd = del_gain_sum[donor]
            sa = del_area_sum[donor]
            w_k = sd > 0.0 ? (max(dv, 0.0) / sd) : (sa > 0.0 ? (donor_area / sa) : 0.0)
            vd = vol_pre[donor]
            r_cand = (v0 * rho_in[k] + dv * rho_b + w_k * vd * (rho_in[donor] - rho_b)) * inv_v1
            ru_cand = (v0 * rhou_in[k] + dv * rhou_b + w_k * vd * (rhou_in[donor] - rhou_b)) * inv_v1
            rv_cand = (v0 * rhov_in[k] + dv * rhov_b + w_k * vd * (rhov_in[donor] - rhov_b)) * inv_v1
            rw_cand = (v0 * rhow_in[k] + dv * rhow_b + w_k * vd * (rhow_in[donor] - rhow_b)) * inv_v1
            re_cand = (v0 * rhoE_in[k] + dv * rhoE_b + w_k * vd * (rhoE_in[donor] - rhoE_b)) * inv_v1
            ke_cand = r_cand > 0.0 ? 0.5 * (ru_cand * ru_cand + rv_cand * rv_cand + rw_cand * rw_cand) / r_cand : 0.0
            p_cand = (gamma - 1.0) * (re_cand - ke_cand)
            if r_cand > 1.0e-12 * rho_b && p_cand > 1.0e-12 * p_b
                rho_out[kn] = r_cand
                rhou_out[kn] = ru_cand
                rhov_out[kn] = rv_cand
                rhow_out[kn] = rw_cand
                rhoE_out[kn] = re_cand
            else
                dv_pos = max(dv, 0.0)
                inv_v_eff = 1.0 / max(v0 + dv_pos, 1.0e-30)
                rho_out[kn] = (v0 * rho_in[k] + dv_pos * rho_in[donor]) * inv_v_eff
                rhou_out[kn] = (v0 * rhou_in[k] + dv_pos * rhou_in[donor]) * inv_v_eff
                rhov_out[kn] = (v0 * rhov_in[k] + dv_pos * rhov_in[donor]) * inv_v_eff
                rhow_out[kn] = (v0 * rhow_in[k] + dv_pos * rhow_in[donor]) * inv_v_eff
                rhoE_out[kn] = (v0 * rhoE_in[k] + dv_pos * rhoE_in[donor]) * inv_v_eff
            end
            cd_k = cooldown_in[k]
            cooldown_out[kn] = cd_k > cooldown_steps ? cd_k : cooldown_steps
        else
            if dv != 0.0 && v1 > 0.0
                r_cand = (v0 * rho_in[k] + dv * rho_b) * inv_v1
                ru_cand = (v0 * rhou_in[k] + dv * rhou_b) * inv_v1
                rv_cand = (v0 * rhov_in[k] + dv * rhov_b) * inv_v1
                rw_cand = (v0 * rhow_in[k] + dv * rhow_b) * inv_v1
                re_cand = (v0 * rhoE_in[k] + dv * rhoE_b) * inv_v1
                ke_cand = r_cand > 0.0 ? 0.5 * (ru_cand * ru_cand + rv_cand * rv_cand + rw_cand * rw_cand) / r_cand : 0.0
                p_cand = (gamma - 1.0) * (re_cand - ke_cand)
                if dv > 0.0 || (r_cand > 1.0e-12 * rho_b && p_cand > 1.0e-12 * p_b)
                    rho_out[kn] = r_cand
                    rhou_out[kn] = ru_cand
                    rhov_out[kn] = rv_cand
                    rhow_out[kn] = rw_cand
                    rhoE_out[kn] = re_cand
                else
                    rho_out[kn] = rho_in[k]
                    rhou_out[kn] = rhou_in[k]
                    rhov_out[kn] = rhov_in[k]
                    rhow_out[kn] = rhow_in[k]
                    rhoE_out[kn] = rhoE_in[k]
                end
            else
                rho_out[kn] = rho_in[k]
                rhou_out[kn] = rhou_in[k]
                rhov_out[kn] = rhov_in[k]
                rhow_out[kn] = rhow_in[k]
                rhoE_out[kn] = rhoE_in[k]
            end
            cooldown_out[kn] = cooldown_in[k]
        end
    end
end

function _harvest_recycle_donors_impl!(
    active::ActiveSetState,
    state::EulerState,
    h_target::AbstractVector{Float64},
    sensor::AbstractVector{Float64},
    grow_flag::AbstractVector{Int32},
    eos::IdealGasEOS,
    ref::ActiveSetReference,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    max_harvest::Integer,
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    max_donor_rho::Float64 = Inf,
    want_rho_desc::Union{Nothing, AbstractVector{Float64}} = nothing,
    gain_margin::Float64 = DEFAULT_RECYCLE_GAIN_MARGIN,
    collar_radius::Float64 = active_collar_radius(config),
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    min_cells::Integer = 4,
    max_passes::Integer = 4,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    ensure_active_cooldown!(active)
    cur_state = state
    cur_h_target = h_target
    cur_sensor = sensor
    cur_grow = grow_flag
    cur_step = step
    total_harvested = 0
    k_target = Int(max_harvest)

    if k_target <= 0
        v_cur = if cur_step !== nothing && length(cur_step.vol_end) == length(active.gen_x)
            cur_step.vol_end
        else
            build_active_static_step(active, 1.0, domain; sdf = sdf, max_planes = max_planes, max_vertices = max_vertices).vol_mid
        end
        return (cur_state, v_cur, 0, cur_h_target, cur_sensor, cur_grow)
    end

    rho_b = ref.rho_base
    rhou_b = rho_b * ref.u_base
    rhov_b = rho_b * ref.v_base
    rhow_b = rho_b * ref.w_base
    rhoE_b = eos_total_energy(eos, rho_b, ref.u_base, ref.v_base, ref.w_base, ref.p_base)

    vol_latest = nothing

    for pass in 1:Int(max_passes)
        k_rem = k_target - total_harvested
        k_rem <= 0 && break
        n_cells = length(active.gen_x)
        n_cells <= Int(min_cells) && break
        k_rem = min(k_rem, n_cells - Int(min_cells))
        k_rem <= 0 && break

        if cur_step === nothing || pass > 1 || length(cur_step.vol_mid) != n_cells
            cur_step = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
            )
        end
        graph_pre = cur_step.graph_mid
        vol_pre = pass == 1 ? cur_step.vol_end : cur_step.vol_mid
        vol_latest = vol_pre

        dim, slab_thick, _ = detect_mesh_dimension(active.gen_x, active.gen_y, active.gen_z, domain)

        is_frontier = zeros_device(backend, Int32, n_cells)
        mark_frontier_cells_kernel!(backend)(
            is_frontier,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.face_tag;
            ndrange = n_cells,
        )
        is_collar = zeros_device(backend, Int32, n_cells)
        mark_wall_collar_cells!(is_collar, active, graph_pre, domain, sdf; collar_radius = collar_radius)

        deg_int = allocate_device(backend, Int32, n_cells)
        compute_interior_degree_kernel!(backend)(
            deg_int,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
            ndrange = n_cells,
        )
        is_bridge = zeros_device(backend, Int32, n_cells)
        mark_bridge_cells!(is_bridge, graph_pre; deg_int = deg_int)

        rank_key = allocate_device(backend, Float64, n_cells)
        rho_need = allocate_device(backend, Float64, n_cells)
        cand_mask = zeros_device(backend, Int32, n_cells)
        compute_donor_priority_kernel!(backend)(
            rank_key, rho_need, cand_mask,
            vol_pre, cur_h_target, cur_sensor,
            is_frontier, cur_grow, is_collar, is_bridge, deg_int, active.adapt_cooldown,
            active.gen_x, active.gen_y, active.gen_z,
            sdf, dim, slab_thick, config.eps_grow, config.max_wake_distance, max_donor_rho;
            ndrange = n_cells,
        )
        Int(sum(cand_mask)) == 0 && break

        win1 = zeros_device(backend, Int32, n_cells)
        select_1hop_priority_winners_kernel!(backend)(
            win1, cand_mask, rank_key,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
            ndrange = n_cells,
        )
        donor_id = zeros_device(backend, Int32, n_cells)
        assign_priority_donor_kernel!(backend)(
            donor_id, win1, rank_key,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
            ndrange = n_cells,
        )
        del_mask = zeros_device(backend, Int32, n_cells)
        select_2hop_sliver_winners_kernel!(backend)(
            del_mask, win1, donor_id,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
            ndrange = n_cells,
        )

        n_del_avail = Int(sum(del_mask))
        n_del_avail == 0 && break

        n_take = min(n_del_avail, k_rem)
        if want_rho_desc !== nothing || n_del_avail > k_rem
            masked_key = allocate_device(backend, Float64, n_cells)
            if want_rho_desc !== nothing
                mask_rank_key_kernel!(backend)(masked_key, del_mask, rho_need; ndrange = n_cells)
            else
                mask_rank_key_kernel!(backend)(masked_key, del_mask, rank_key; ndrange = n_cells)
            end
            perm = sortperm(masked_key)

            if want_rho_desc !== nothing
                want_offset = total_harvested
                n_want_rem = length(want_rho_desc) - want_offset
                n_pair = min(n_take, n_want_rem)
                if n_pair <= 0
                    break
                end
                want_slice = want_offset == 0 ? want_rho_desc : copy(view(want_rho_desc, (want_offset + 1):length(want_rho_desc)))
                pair_ok = zeros_device(backend, Int32, n_pair)
                count_gain_margin_pairs_kernel!(backend)(
                    pair_ok, want_slice, rho_need, perm, gain_margin;
                    ndrange = n_pair,
                )
                n_take = Int(sum(pair_ok))
                n_take == 0 && break
            end

            if n_take < n_del_avail
                fill!(del_mask, Int32(0))
                select_top_k_from_perm_kernel!(backend)(del_mask, perm; ndrange = n_take)
            end
        end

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
        new_ht = allocate_device(backend, Float64, n_keep)
        new_sn = allocate_device(backend, Float64, n_keep)
        new_gr = allocate_device(backend, Int32, n_keep)

        compact_by_mask_4f_kernel!(backend)(
            new_gx, new_gy, new_gz, new_ch,
            active.gen_x, active.gen_y, active.gen_z, active.cell_h,
            keep_mask, keep_end;
            ndrange = n_cells,
        )
        compact_by_mask_u64_kernel!(backend)(new_id, active.gen_id, keep_mask, keep_end; ndrange = n_cells)
        compact_by_mask_i32_kernel!(backend)(new_qs, active.quiescent_steps, keep_mask, keep_end; ndrange = n_cells)
        compact_by_mask_f_kernel!(backend)(new_ht, cur_h_target, keep_mask, keep_end; ndrange = n_cells)
        compact_by_mask_f_kernel!(backend)(new_sn, cur_sensor, keep_mask, keep_end; ndrange = n_cells)
        compact_by_mask_i32_kernel!(backend)(new_gr, cur_grow, keep_mask, keep_end; ndrange = n_cells)

        old_cd = active.adapt_cooldown
        active.gen_x = new_gx
        active.gen_y = new_gy
        active.gen_z = new_gz
        active.cell_h = new_ch
        active.gen_id = new_id
        active.quiescent_steps = new_qs

        step_post = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
        )
        vol_post = step_post.vol_mid

        del_gain_sum = zeros_device(backend, Float64, n_cells)
        del_area_sum = zeros_device(backend, Float64, n_cells)
        compute_deleted_gain_and_area_sum_kernel!(backend)(
            del_gain_sum, del_area_sum,
            del_mask, old_to_new, vol_pre, vol_post,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag,
            graph_pre.face_area;
            ndrange = n_cells,
        )

        next_state = EulerState(backend, n_keep)
        next_cd = allocate_device(backend, Int32, n_keep)
        redistribute_harvested_donors_kernel!(backend)(
            next_state.rho, next_state.rhou, next_state.rhov, next_state.rhow, next_state.rhoE,
            next_cd,
            cur_state.rho, cur_state.rhou, cur_state.rhov, cur_state.rhow, cur_state.rhoE,
            old_cd,
            keep_mask, old_to_new, del_mask, del_gain_sum, del_area_sum,
            vol_pre, vol_post,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag,
            graph_pre.face_area,
            rho_b, rhou_b, rhov_b, rhow_b, rhoE_b,
            eos.gamma, ref.p_base,
            Int32(max(0, cooldown_steps));
            ndrange = n_cells,
        )

        active.adapt_cooldown = next_cd
        cur_state = next_state
        cur_h_target = new_ht
        cur_sensor = new_sn
        cur_grow = new_gr
        cur_step = step_post
        vol_latest = vol_post
        total_harvested += n_take
    end

    if vol_latest === nothing
        vol_latest = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
        ).vol_mid
    end
    return (cur_state, vol_latest, total_harvested, cur_h_target, cur_sensor, cur_grow)
end

"""
    harvest_recycle_donors!(active, state, h_target, sensor, grow_flag, eos, ref, domain, sdf, config; max_harvest, step=nothing, max_donor_rho=Inf, collar_radius=active_collar_radius(config), cooldown_steps=DEFAULT_ADAPT_COOLDOWN_STEPS, min_cells=4, max_passes=4, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, AbstractVector{Float64}, Int)

Harvest up to `max_harvest` 2-hop independent non-collar, non-bridge,
off-cooldown donor generators ranked by lowest need ratio `rho_need = h / h^*`
(quiescent/far-wake frontier first, then most over-resolved interior) and
conservatively merge each donor's mass, momentum, and total energy into its
immediate Voronoi neighbors (`< 1e-13` conservation) while holding virtual
ambient sites fixed. Returns `(new_state, vol_post, n_harvested)`.
"""
function harvest_recycle_donors!(
    active::ActiveSetState,
    state::EulerState,
    h_target::AbstractVector{Float64},
    sensor::AbstractVector{Float64},
    grow_flag::AbstractVector{Int32},
    eos::IdealGasEOS,
    ref::ActiveSetReference,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    max_harvest::Integer,
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    max_donor_rho::Float64 = Inf,
    collar_radius::Float64 = active_collar_radius(config),
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    min_cells::Integer = 4,
    max_passes::Integer = 4,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    cur_state, vol_post, n_harv, _, _, _ = _harvest_recycle_donors_impl!(
        active, state, h_target, sensor, grow_flag, eos, ref, domain, sdf, config;
        max_harvest = max_harvest,
        step = step,
        max_donor_rho = max_donor_rho,
        collar_radius = collar_radius,
        cooldown_steps = cooldown_steps,
        min_cells = min_cells,
        max_passes = max_passes,
        max_planes = max_planes,
        max_vertices = max_vertices,
    )
    return (cur_state, vol_post, n_harv)
end

"""
    recycle_and_insert_tier2!(active, state, cand_x, cand_y, cand_z, cand_h, cand_rho, h_target, sensor, grow_flag, eos, ref, domain, sdf, config; max_cells, vol_pre=nothing, step=nothing, gain_margin=DEFAULT_RECYCLE_GAIN_MARGIN, collar_radius=active_collar_radius(config), cooldown_steps=DEFAULT_ADAPT_COOLDOWN_STEPS, min_cells=4, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, Int, Int)

Rank Tier-2 refinement/split candidates `(cand_x, cand_y, cand_z, cand_h)` by
descending need ratio `cand_rho`, fund free headroom up to `max_cells` first,
then fund remaining highest-need candidates by conservatively harvesting 2-hop
independent donors satisfying the gain margin `rho_want > gain_margin * rho_donor`.
Strictly enforces `length(active) <= max_cells` without erroring. Returns
`(new_state, n_inserted, n_recycled)`.
"""
function recycle_and_insert_tier2!(
    active::ActiveSetState,
    state::EulerState,
    cand_x::AbstractVector{Float64},
    cand_y::AbstractVector{Float64},
    cand_z::AbstractVector{Float64},
    cand_h::AbstractVector{Float64},
    cand_rho::AbstractVector{Float64},
    h_target::AbstractVector{Float64},
    sensor::AbstractVector{Float64},
    grow_flag::AbstractVector{Int32},
    eos::IdealGasEOS,
    ref::ActiveSetReference,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    max_cells::Integer,
    vol_pre::Union{Nothing, AbstractVector{Float64}} = nothing,
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    gain_margin::Float64 = DEFAULT_RECYCLE_GAIN_MARGIN,
    collar_radius::Float64 = active_collar_radius(config),
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    min_cells::Integer = 4,
    mirror_band::Float64 = 0.0,
    return_step::Bool = false,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    n_cand = length(cand_x)
    n_cand == 0 && return return_step ? (state, 0, 0, nothing) : (state, 0, 0)

    neg_rho = allocate_device(backend, Float64, n_cand)
    negate_f64_kernel!(backend)(neg_rho, cand_rho; ndrange = n_cand)
    perm_desc = sortperm(neg_rho)

    sx = allocate_device(backend, Float64, n_cand)
    sy = allocate_device(backend, Float64, n_cand)
    sz = allocate_device(backend, Float64, n_cand)
    sh = allocate_device(backend, Float64, n_cand)
    sr = allocate_device(backend, Float64, n_cand)
    take_prefix_5f_kernel!(backend)(sx, sy, sz, sh, sr, cand_x, cand_y, cand_z, cand_h, cand_rho, perm_desc; ndrange = n_cand)

    cur_state = state
    n_cur = length(active.gen_x)
    headroom = max(0, Int(max_cells) - n_cur)
    n_free = min(n_cand, headroom)
    n_need_recycle = n_cand - n_free
    n_recycled = 0
    v_cur = vol_pre

    if n_need_recycle > 0
        want_rem = n_free == 0 ? sr : copy(view(sr, (n_free + 1):n_cand))
        cur_state, v_cur, n_recycled, _, _, _ = _harvest_recycle_donors_impl!(
            active, cur_state, h_target, sensor, grow_flag, eos, ref, domain, sdf, config;
            max_harvest = n_need_recycle,
            step = step,
            want_rho_desc = want_rem,
            gain_margin = gain_margin,
            collar_radius = collar_radius,
            cooldown_steps = cooldown_steps,
            min_cells = min_cells,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
    end

    allow_now = max(0, Int(max_cells) - length(active.gen_x))
    n_ins = min(n_free + n_recycled, allow_now)
    if n_ins <= 0
        return return_step ? (cur_state, 0, n_recycled, nothing) : (cur_state, 0, n_recycled)
    end

    ins_x = n_ins == n_cand ? sx : copy(view(sx, 1:n_ins))
    ins_y = n_ins == n_cand ? sy : copy(view(sy, 1:n_ins))
    ins_z = n_ins == n_cand ? sz : copy(view(sz, 1:n_ins))
    ins_h = n_ins == n_cand ? sh : copy(view(sh, 1:n_ins))

    if v_cur === nothing || length(v_cur) != length(active.gen_x)
        v_cur = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf, mirror_band = mirror_band, max_planes = max_planes, max_vertices = max_vertices,
        ).vol_mid
    end

    cur_state, step_post = _insert_candidates_conservatively!(
        active, cur_state, v_cur, ins_x, ins_y, ins_z, ins_h,
        domain, sdf, config, eos, ref;
        cooldown_steps = cooldown_steps,
        graph_pre = (step !== nothing && Int(step.graph_mid.n_cells) == length(active.gen_x)) ? step.graph_mid : nothing,
        mirror_band = mirror_band,
        return_step = true,
        max_planes = max_planes,
        max_vertices = max_vertices,
    )
    return return_step ? (cur_state, n_ins, n_recycled, step_post) : (cur_state, n_ins, n_recycled)
end

@kernel function compute_frontier_spawn_scores_kernel!(
    cand_score,
    @Const(face_owner),
    @Const(f_mask),
    @Const(sensor),
)
    f = Int32(@index(Global))
    @inbounds cand_score[f] = f_mask[f] == Int32(1) ? sensor[face_owner[f]] : 0.0
end

@kernel function compute_body_refine_scores_kernel!(
    cand_rho,
    @Const(r_mask),
    @Const(vol),
    @Const(cand_h),
    dim::Int32,
    slab_thickness::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        if r_mask[c] == Int32(1)
            h_act = cell_characteristic_length(vol[c], dim, slab_thickness)
            cand_rho[c] = h_act / max(cand_h[c], 1.0e-30)
        else
            cand_rho[c] = 0.0
        end
    end
end

"""
    compute_metric_lloyd_velocity!(ugen_x, ugen_y, ugen_z, ufluid_x, ufluid_y, ufluid_z, gen_x, gen_y, gen_z, step, dt; h_target=nothing, cell_h=nothing, beta_max=0.35, metric_weight=0.5, max_step_fraction=0.25, shear_rate=nothing)

Compute bounded quasi-Lagrangian generator velocities directly from a
`MovingVoronoiStep` on-device (`CPU()` and `CUDABackend()`). Combines geometric
Voronoi centroid relaxation with a scale-invariant, wall-safe metric-weighted
drift biasing generators smoothly toward finer `h_target`.
"""
function compute_metric_lloyd_velocity!(
    ugen_x::AbstractVector{Float64},
    ugen_y::AbstractVector{Float64},
    ugen_z::AbstractVector{Float64},
    ufluid_x::AbstractVector{Float64},
    ufluid_y::AbstractVector{Float64},
    ufluid_z::AbstractVector{Float64},
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    step::MovingVoronoiStep,
    dt::Float64;
    h_target::Union{Nothing, AbstractVector{Float64}} = nothing,
    cell_h::Union{Nothing, AbstractVector{Float64}} = nothing,
    beta_max::Float64 = 0.35,
    metric_weight::Float64 = 0.5,
    max_step_fraction::Float64 = 0.25,
    shear_rate::Union{Nothing, AbstractVector{Float64}} = nothing,
)
    dt > 0.0 || error("dt must be strictly positive.")
    graph = step.graph_mid
    n_cells = Int(graph.n_cells)
    n_cells == 0 && return nothing
    backend = KernelAbstractions.get_backend(ugen_x)
    has_shear = shear_rate !== nothing
    shear_arr = has_shear ? shear_rate : step.vol_mid
    has_metric = (h_target !== nothing) && (length(h_target) == n_cells) && (metric_weight != 0.0)
    h_arr = has_metric ? h_target : step.vol_mid
    use_graph_rad = cell_h === nothing
    rad_arr = use_graph_rad ? step.vol_mid : cell_h

    compute_metric_lloyd_velocity_kernel!(backend)(
        ugen_x,
        ugen_y,
        ugen_z,
        ufluid_x,
        ufluid_y,
        ufluid_z,
        gen_x,
        gen_y,
        gen_z,
        step.centroid_x_mid,
        step.centroid_y_mid,
        step.centroid_z_mid,
        rad_arr,
        false,
        use_graph_rad,
        step.vol_mid,
        shear_arr,
        has_shear,
        h_arr,
        has_metric,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.cell_face_sign,
        graph.face_owner,
        graph.face_neighbor,
        graph.face_tag,
        graph.face_area,
        graph.face_nx,
        graph.face_ny,
        graph.face_nz,
        step.face_dist,
        dt,
        beta_max,
        metric_weight,
        max_step_fraction;
        ndrange = n_cells,
    )
    return nothing
end

@inline function canonicalize_unit_dir(ex::Float64, ey::Float64, ez::Float64, slab_axis::Int32)
    if slab_axis == Int32(1)
        ex = 0.0
    elseif slab_axis == Int32(2)
        ey = 0.0
    elseif slab_axis == Int32(3)
        ez = 0.0
    end
    mag = sqrt(ex * ex + ey * ey + ez * ez)
    if mag <= 1.0e-30
        if slab_axis == Int32(1)
            return (0.0, 1.0, 0.0)
        else
            return (1.0, 0.0, 0.0)
        end
    end
    inv_m = 1.0 / mag
    ex *= inv_m
    ey *= inv_m
    ez *= inv_m
    flip = if abs(ex) > 1.0e-12
        ex < 0.0
    elseif abs(ey) > 1.0e-12
        ey < 0.0
    else
        ez < 0.0
    end
    return flip ? (-ex, -ey, -ez) : (ex, ey, ez)
end

@inline function dominant_eigenvector_sym2x2(a::Float64, b::Float64, d::Float64)
    tr = a + d
    if tr <= 1.0e-30
        return (1.0, 0.0, 1.0, 0.0)
    end
    diff = a - d
    disc = sqrt(diff * diff + 4.0 * b * b)
    lam_max = 0.5 * (tr + disc)
    lam_min = max(0.5 * (tr - disc), 1.0e-30)
    elong = lam_max / lam_min
    if abs(b) > 1.0e-14 * tr
        vx = lam_max - d
        vy = b
        inv_n = 1.0 / max(sqrt(vx * vx + vy * vy), 1.0e-30)
        return (vx * inv_n, vy * inv_n, elong, lam_max)
    elseif a >= d
        return (1.0, 0.0, elong, lam_max)
    else
        return (0.0, 1.0, elong, lam_max)
    end
end

@inline function dominant_eigenvector_sym3x3(
    axx::Float64,
    axy::Float64,
    axz::Float64,
    ayy::Float64,
    ayz::Float64,
    azz::Float64,
    slab_axis::Int32,
)
    if slab_axis == Int32(3)
        vx, vy, elong, lmax = dominant_eigenvector_sym2x2(axx, axy, ayy)
        ex, ey, ez = canonicalize_unit_dir(vx, vy, 0.0, slab_axis)
        return (ex, ey, ez, elong, lmax)
    elseif slab_axis == Int32(2)
        vx, vz, elong, lmax = dominant_eigenvector_sym2x2(axx, axz, azz)
        ex, ey, ez = canonicalize_unit_dir(vx, 0.0, vz, slab_axis)
        return (ex, ey, ez, elong, lmax)
    elseif slab_axis == Int32(1)
        vy, vz, elong, lmax = dominant_eigenvector_sym2x2(ayy, ayz, azz)
        ex, ey, ez = canonicalize_unit_dir(0.0, vy, vz, slab_axis)
        return (ex, ey, ez, elong, lmax)
    end

    tr = axx + ayy + azz
    if tr <= 1.0e-30
        return (1.0, 0.0, 0.0, 1.0, 0.0)
    end

    vx = 1.0; vy = 0.37; vz = 0.19
    if ayy >= axx && ayy >= azz
        vx = 0.37; vy = 1.0; vz = 0.19
    elseif azz >= axx && azz >= ayy
        vx = 0.19; vy = 0.37; vz = 1.0
    end
    inv_v = 1.0 / sqrt(vx * vx + vy * vy + vz * vz)
    vx *= inv_v; vy *= inv_v; vz *= inv_v

    shift = 1.0e-12 * tr
    for _ in Int32(1):Int32(10)
        wx = (axx + shift) * vx + axy * vy + axz * vz
        wy = axy * vx + (ayy + shift) * vy + ayz * vz
        wz = axz * vx + ayz * vy + (azz + shift) * vz
        wm = sqrt(wx * wx + wy * wy + wz * wz)
        if wm <= 1.0e-30
            break
        end
        inv_w = 1.0 / wm
        vx = wx * inv_w
        vy = wy * inv_w
        vz = wz * inv_w
    end

    lam_max = vx * (axx * vx + axy * vy + axz * vz) +
              vy * (axy * vx + ayy * vy + ayz * vz) +
              vz * (axz * vx + ayz * vy + azz * vz)
    lam_other = max(0.5 * (tr - lam_max), 1.0e-30)
    elong = lam_max / lam_other
    ex, ey, ez = canonicalize_unit_dir(vx, vy, vz, Int32(0))
    return (ex, ey, ez, elong, lam_max)
end

@kernel function propose_interior_splits_kernel!(
    split_cand,
    rank_key,
    rho_need_out,
    child1_x,
    child1_y,
    child1_z,
    child2_x,
    child2_y,
    child2_z,
    child_h,
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(vol),
    @Const(cell_h),
    @Const(h_target),
    @Const(adapt_cooldown),
    @Const(is_frontier),
    @Const(rho),
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(p),
    @Const(c_sound),
    @Const(drho_dx), @Const(drho_dy), @Const(drho_dz),
    @Const(du_dx), @Const(du_dy), @Const(du_dz),
    @Const(dv_dx), @Const(dv_dy), @Const(dv_dz),
    @Const(dw_dx), @Const(dw_dy), @Const(dw_dz),
    @Const(dp_dx), @Const(dp_dy), @Const(dp_dz),
    @Const(psi_shock),
    has_psi_shock::Bool,
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_area),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_cx),
    @Const(face_cy),
    @Const(face_cz),
    @Const(face_dist),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    dim::Int32,
    slab_thickness::Float64,
    slab_axis::Int32,
    split_ratio::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        vc = vol[c]
        ht = h_target[c]
        if vc <= 0.0 || !isfinite(ht) || ht <= 0.0 ||
           adapt_cooldown[c] > Int32(0) || is_frontier[c] == Int32(1)
            split_cand[c] = Int32(0)
            rank_key[c] = Inf
            rho_need_out[c] = 0.0
            return
        end

        h_act = cell_characteristic_length(vc, dim, slab_thickness)
        rn = h_act / max(ht, 1.0e-30)
        rho_need_out[c] = rn
        if rn <= split_ratio
            split_cand[c] = Int32(0)
            rank_key[c] = Inf
            return
        end

        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        cx_c = centroid_x[c]
        cy_c = centroid_y[c]
        cz_c = centroid_z[c]
        off_x = cx_c - gen_x[c]
        off_y = cy_c - gen_y[c]
        off_z = cz_c - gen_z[c]

        rc = max(rho[c], 1.0e-30)
        pc = max(p[c], 1.0e-30)
        cc = max(c_sound[c], 1.0e-30)
        u_mag = sqrt(u[c] * u[c] + v[c] * v[c] + w[c] * w[c])
        u_scale_loc = max(u_mag, cc)
        inv_r = 1.0 / rc
        inv_p = 1.0 / pc
        inv_u = 1.0 / max(u_scale_loc, 1.0e-30)

        grx = drho_dx[c]; gry = drho_dy[c]; grz = drho_dz[c]
        gux = du_dx[c];   guy = du_dy[c];   guz = du_dz[c]
        gvx = dv_dx[c];   gvy = dv_dy[c];   gvz = dv_dz[c]
        gwx = dw_dx[c];   gwy = dw_dy[c];   gwz = dw_dz[c]
        gpx = dp_dx[c];   gpy = dp_dy[c];   gpz = dp_dz[c]

        cxx = 0.0; cxy = 0.0; cxz = 0.0; cyy = 0.0; cyz = 0.0; czz = 0.0
        hxx = (gpx * gpx) * (inv_p * inv_p) + (grx * grx) * (inv_r * inv_r) +
              (gux * gux + gvx * gvx + gwx * gwx) * (inv_u * inv_u)
        hxy = (gpx * gpy) * (inv_p * inv_p) + (grx * gry) * (inv_r * inv_r) +
              (gux * guy + gvx * gvy + gwx * gwy) * (inv_u * inv_u)
        hxz = (gpx * gpz) * (inv_p * inv_p) + (grx * grz) * (inv_r * inv_r) +
              (gux * guz + gvx * gvz + gwx * gwz) * (inv_u * inv_u)
        hyy = (gpy * gpy) * (inv_p * inv_p) + (gry * gry) * (inv_r * inv_r) +
              (guy * guy + gvy * gvy + gwy * gwy) * (inv_u * inv_u)
        hyz = (gpy * gpz) * (inv_p * inv_p) + (gry * grz) * (inv_r * inv_r) +
              (guy * guz + gvy * gvz + gwy * gwz) * (inv_u * inv_u)
        hzz = (gpz * gpz) * (inv_p * inv_p) + (grz * grz) * (inv_r * inv_r) +
              (guz * guz + gvz * gvz + gwz * gwz) * (inv_u * inv_u)

        has_int = false
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            sgn = Float64(cell_face_sign[idx])
            nx = sgn * face_nx[f]
            ny = sgn * face_ny[f]
            nz = sgn * face_nz[f]
            af = face_area[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr <= Int32(0) || nbr == c
                    continue
                end
                has_int = true
                df = face_dist[f]
                d_n = max(0.5 * df - (off_x * nx + off_y * ny + off_z * nz), 0.0)
                rx = d_n * nx
                ry = d_n * ny
                rz = d_n * nz
                if slab_axis == Int32(1)
                    rx = 0.0
                elseif slab_axis == Int32(2)
                    ry = 0.0
                elseif slab_axis == Int32(3)
                    rz = 0.0
                end
                cxx += af * rx * rx; cxy += af * rx * ry; cxz += af * rx * rz
                cyy += af * ry * ry; cyz += af * ry * rz; czz += af * rz * rz

                if df > 1.0e-30
                    dgr = (drho_dx[nbr] - grx)^2 + (drho_dy[nbr] - gry)^2 + (drho_dz[nbr] - grz)^2
                    dgp = (dp_dx[nbr] - gpx)^2 + (dp_dy[nbr] - gpy)^2 + (dp_dz[nbr] - gpz)^2
                    dgu = (du_dx[nbr] - gux)^2 + (du_dy[nbr] - guy)^2 + (du_dz[nbr] - guz)^2 +
                          (dv_dx[nbr] - gvx)^2 + (dv_dy[nbr] - gvy)^2 + (dv_dz[nbr] - gvz)^2 +
                          (dw_dx[nbr] - gwx)^2 + (dw_dy[nbr] - gwy)^2 + (dw_dz[nbr] - gwz)^2
                    jump_w = (dgr * (inv_r * inv_r) + dgp * (inv_p * inv_p) + dgu * (inv_u * inv_u)) * (h_act * h_act / max(df * df, 1.0e-30))
                    dnx = slab_axis == Int32(1) ? 0.0 : nx
                    dny = slab_axis == Int32(2) ? 0.0 : ny
                    dnz = slab_axis == Int32(3) ? 0.0 : nz
                    hxx += jump_w * dnx * dnx; hxy += jump_w * dnx * dny; hxz += jump_w * dnx * dnz
                    hyy += jump_w * dny * dny; hyz += jump_w * dny * dnz; hzz += jump_w * dnz * dnz
                end
            elseif tag == FACE_SOLID_WALL
                d_n = max((face_cx[f] - cx_c) * nx + (face_cy[f] - cy_c) * ny + (face_cz[f] - cz_c) * nz, 0.0)
                rx = d_n * nx
                ry = d_n * ny
                rz = d_n * nz
                if slab_axis == Int32(1)
                    rx = 0.0
                elseif slab_axis == Int32(2)
                    ry = 0.0
                elseif slab_axis == Int32(3)
                    rz = 0.0
                end
                cxx += af * rx * rx; cxy += af * rx * ry; cxz += af * rx * rz
                cyy += af * ry * ry; cyz += af * ry * rz; czz += af * rz * rz
            end
        end

        if !has_int
            split_cand[c] = Int32(0)
            rank_key[c] = Inf
            return
        end

        egx, egy, egz, elong, _ = dominant_eigenvector_sym3x3(cxx, cxy, cxz, cyy, cyz, czz, slab_axis)
        ex = egx; ey = egy; ez = egz

        if elong <= 1.45
            gpx_p = slab_axis == Int32(1) ? 0.0 : gpx
            gpy_p = slab_axis == Int32(2) ? 0.0 : gpy
            gpz_p = slab_axis == Int32(3) ? 0.0 : gpz
            gp_mag = sqrt(gpx_p * gpx_p + gpy_p * gpy_p + gpz_p * gpz_p)
            is_shock_dir = (has_psi_shock && psi_shock[c] > 0.25) || (gp_mag * h_act * inv_p > 0.05)
            if is_shock_dir && gp_mag > 1.0e-30
                ex, ey, ez = canonicalize_unit_dir(gpx_p, gpy_p, gpz_p, slab_axis)
            else
                ehx, ehy, ehz, _, h_lmax = dominant_eigenvector_sym3x3(hxx, hxy, hxz, hyy, hyz, hzz, slab_axis)
                if h_lmax * h_act * h_act > 1.0e-12
                    ex = ehx; ey = ehy; ez = ehz
                end
            end
        end

        r_plus = 4.0 * h_act
        r_minus = 4.0 * h_act
        found_p = false
        found_m = false
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            sgn = Float64(cell_face_sign[idx])
            nx = sgn * face_nx[f]
            ny = sgn * face_ny[f]
            nz = sgn * face_nz[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr <= Int32(0) || nbr == c
                    continue
                end
                d_n = max(0.5 * face_dist[f] - (off_x * nx + off_y * ny + off_z * nz), 0.0)
            else
                d_n = max((face_cx[f] - cx_c) * nx + (face_cy[f] - cy_c) * ny + (face_cz[f] - cz_c) * nz, 0.0)
            end
            proj = nx * ex + ny * ey + nz * ez
            if proj > 0.15
                t_hit = d_n / proj
                if !found_p || t_hit < r_plus
                    r_plus = t_hit
                    found_p = true
                end
            elseif proj < -0.15
                t_hit = d_n / (-proj)
                if !found_m || t_hit < r_minus
                    r_minus = t_hit
                    found_m = true
                end
            end
        end
        if !found_p
            r_plus = 0.5 * h_act
        end
        if !found_m
            r_minus = 0.5 * h_act
        end
        r_lim = min(r_plus, r_minus)
        delta = min(0.5 * r_lim, 0.45 * h_act)
        h_ch = min(cell_h[c], max(ht, 0.5 * h_act))
        if h_ch <= 0.0 || !isfinite(h_ch)
            h_ch = 0.5 * h_act
        end

        ok = false
        x1 = cx_c; y1 = cy_c; z1 = cz_c
        x2 = cx_c; y2 = cy_c; z2 = cz_c
        for _ in Int32(1):Int32(5)
            if delta < 0.05 * h_act
                break
            end
            x1 = wrap_periodic_coord(cx_c - delta * ex, domain.xmin, domain.xmax, domain.periodic_x)
            y1 = wrap_periodic_coord(cy_c - delta * ey, domain.ymin, domain.ymax, domain.periodic_y)
            z1 = wrap_periodic_coord(cz_c - delta * ez, domain.zmin, domain.zmax, domain.periodic_z)
            x2 = wrap_periodic_coord(cx_c + delta * ex, domain.xmin, domain.xmax, domain.periodic_x)
            y2 = wrap_periodic_coord(cy_c + delta * ey, domain.ymin, domain.ymax, domain.periodic_y)
            z2 = wrap_periodic_coord(cz_c + delta * ez, domain.zmin, domain.zmax, domain.periodic_z)
            if point_inside_domain_and_sdf(domain, sdf, x1, y1, z1) &&
               point_inside_domain_and_sdf(domain, sdf, x2, y2, z2)
                phi1, _, _, _ = eval_sdf(sdf, x1, y1, z1)
                phi2, _, _, _ = eval_sdf(sdf, x2, y2, z2)
                if (!isfinite(phi1) || phi1 >= 0.25 * h_ch) && (!isfinite(phi2) || phi2 >= 0.25 * h_ch)
                    ok = true
                    break
                end
            end
            delta *= 0.5
        end

        if ok
            child1_x[c] = x1
            child1_y[c] = y1
            child1_z[c] = z1
            child2_x[c] = x2
            child2_y[c] = y2
            child2_z[c] = z2
            child_h[c] = h_ch
            split_cand[c] = Int32(1)
            rank_key[c] = -rn
        else
            split_cand[c] = Int32(0)
            rank_key[c] = Inf
        end
    end
end

@kernel function assign_split_owner_kernel!(
    owner_split,
    @Const(split_mask),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    c = Int32(@index(Global))
    @inbounds begin
        if split_mask[c] == Int32(1)
            owner_split[c] = c
            return
        end
        found = Int32(0)
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c && split_mask[nbr] == Int32(1)
                    found = nbr
                    break
                end
            end
        end
        owner_split[c] = found
    end
end

@kernel function enforce_3hop_split_independence_kernel!(
    split_out,
    @Const(split_in),
    @Const(owner_split),
    @Const(rank_key),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
)
    p = Int32(@index(Global))
    @inbounds begin
        if split_in[p] == Int32(0)
            split_out[p] = Int32(0)
            return
        end
        kp = rank_key[p]
        sp = cell_face_offsets[p]
        ep = cell_face_offsets[p + Int32(1)] - Int32(1)
        for idx in sp:ep
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                k = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if k > Int32(0) && k != p
                    sk = cell_face_offsets[k]
                    ek = cell_face_offsets[k + Int32(1)] - Int32(1)
                    for idx2 in sk:ek
                        f2 = cell_face_ids[idx2]
                        t2 = face_tag[f2]
                        if t2 == FACE_INTERIOR || t2 == FACE_PERIODIC
                            m = cell_face_sign[idx2] > Int8(0) ? face_neighbor[f2] : face_owner[f2]
                            if m > Int32(0) && m != p && m != k
                                q = owner_split[m]
                                if q > Int32(0) && q != p
                                    kq = rank_key[q]
                                    if (kq < kp) || (kq == kp && q < p)
                                        split_out[p] = Int32(0)
                                        return
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        split_out[p] = Int32(1)
    end
end

@kernel function apply_interior_splits_to_active_kernel!(
    new_gx,
    new_gy,
    new_gz,
    new_ch,
    new_id,
    new_qs,
    new_cd,
    new_ht,
    new_psi,
    has_psi::Bool,
    split_sibling,
    new_to_parent,
    @Const(old_gx),
    @Const(old_gy),
    @Const(old_gz),
    @Const(old_ch),
    @Const(old_id),
    @Const(old_qs),
    @Const(old_cd),
    @Const(old_ht),
    @Const(old_psi),
    @Const(split_mask),
    @Const(split_pref),
    @Const(child1_x),
    @Const(child1_y),
    @Const(child1_z),
    @Const(child2_x),
    @Const(child2_y),
    @Const(child2_z),
    @Const(child_h),
    n_old::Int32,
    next_gen_id::UInt64,
    cooldown_steps::Int32,
)
    c = Int32(@index(Global))
    @inbounds begin
        if split_mask[c] == Int32(1)
            pos = split_pref[c]
            c2 = n_old + pos
            h_ch = child_h[c]

            new_gx[c] = child1_x[c]
            new_gy[c] = child1_y[c]
            new_gz[c] = child1_z[c]
            new_ch[c] = h_ch
            new_id[c] = old_id[c]
            new_qs[c] = Int32(0)
            new_cd[c] = cooldown_steps
            new_ht[c] = old_ht[c]

            new_gx[c2] = child2_x[c]
            new_gy[c2] = child2_y[c]
            new_gz[c2] = child2_z[c]
            new_ch[c2] = h_ch
            new_id[c2] = next_gen_id + UInt64(pos - Int32(1))
            new_qs[c2] = Int32(0)
            new_cd[c2] = cooldown_steps
            new_ht[c2] = old_ht[c]

            if has_psi
                new_psi[c] = old_psi[c]
                new_psi[c2] = old_psi[c]
            end

            split_sibling[c] = c2
            new_to_parent[c] = c
            new_to_parent[c2] = c
        else
            new_gx[c] = old_gx[c]
            new_gy[c] = old_gy[c]
            new_gz[c] = old_gz[c]
            new_ch[c] = old_ch[c]
            new_id[c] = old_id[c]
            new_qs[c] = old_qs[c]
            new_cd[c] = old_cd[c]
            new_ht[c] = old_ht[c]
            if has_psi
                new_psi[c] = old_psi[c]
            end
            split_sibling[c] = Int32(0)
            new_to_parent[c] = Int32(0)
        end
    end
end

@kernel function remap_nonsplit_neighbors_kernel!(
    rho_out,
    rhou_out,
    rhov_out,
    rhow_out,
    rhoE_out,
    grow_parent,
    shrink_area_sum,
    @Const(rho_in),
    @Const(rhou_in),
    @Const(rhov_in),
    @Const(rhow_in),
    @Const(rhoE_in),
    @Const(split_mask),
    @Const(new_to_parent),
    @Const(vol_pre),
    @Const(vol_post),
    @Const(pre_offsets),
    @Const(pre_face_ids),
    @Const(pre_face_sign),
    @Const(pre_owner),
    @Const(pre_neighbor),
    @Const(pre_tag),
    @Const(post_offsets),
    @Const(post_face_ids),
    @Const(post_face_sign),
    @Const(post_owner),
    @Const(post_neighbor),
    @Const(post_tag),
    @Const(post_area),
)
    k = Int32(@index(Global))
    @inbounds begin
        if split_mask[k] == Int32(1)
            grow_parent[k] = Int32(0)
            shrink_area_sum[k] = 0.0
            return
        end

        v0 = vol_pre[k]
        v1 = vol_post[k]
        dv = v1 - v0

        if dv > 0.0
            p_found = Int32(0)
            s_pre = pre_offsets[k]
            e_pre = pre_offsets[k + Int32(1)] - Int32(1)
            for idx in s_pre:e_pre
                f = pre_face_ids[idx]
                tag = pre_tag[f]
                if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                    nbr = pre_face_sign[idx] > Int8(0) ? pre_neighbor[f] : pre_owner[f]
                    if nbr > Int32(0) && nbr != k && split_mask[nbr] == Int32(1)
                        p_found = nbr
                        break
                    end
                end
            end
            if p_found == Int32(0)
                s_post = post_offsets[k]
                e_post = post_offsets[k + Int32(1)] - Int32(1)
                best_a = 0.0
                for idx in s_post:e_post
                    f = post_face_ids[idx]
                    tag = post_tag[f]
                    if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                        nbr = post_face_sign[idx] > Int8(0) ? post_neighbor[f] : post_owner[f]
                        if nbr > Int32(0) && nbr != k
                            par = new_to_parent[nbr]
                            if par > Int32(0) && post_area[f] > best_a
                                best_a = post_area[f]
                                p_found = par
                            end
                        end
                    end
                end
            end

            grow_parent[k] = p_found
            shrink_area_sum[k] = 0.0
            if p_found > Int32(0) && v1 > 0.0
                inv_v1 = 1.0 / v1
                rho_out[k] = (v0 * rho_in[k] + dv * rho_in[p_found]) * inv_v1
                rhou_out[k] = (v0 * rhou_in[k] + dv * rhou_in[p_found]) * inv_v1
                rhov_out[k] = (v0 * rhov_in[k] + dv * rhov_in[p_found]) * inv_v1
                rhow_out[k] = (v0 * rhow_in[k] + dv * rhow_in[p_found]) * inv_v1
                rhoE_out[k] = (v0 * rhoE_in[k] + dv * rhoE_in[p_found]) * inv_v1
            else
                rho_out[k] = rho_in[k]
                rhou_out[k] = rhou_in[k]
                rhov_out[k] = rhov_in[k]
                rhow_out[k] = rhow_in[k]
                rhoE_out[k] = rhoE_in[k]
            end
        else
            grow_parent[k] = Int32(0)
            asum = 0.0
            if dv < 0.0
                s_post = post_offsets[k]
                e_post = post_offsets[k + Int32(1)] - Int32(1)
                for idx in s_post:e_post
                    f = post_face_ids[idx]
                    tag = post_tag[f]
                    if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                        nbr = post_face_sign[idx] > Int8(0) ? post_neighbor[f] : post_owner[f]
                        if nbr > Int32(0) && nbr != k && new_to_parent[nbr] > Int32(0)
                            asum += post_area[f]
                        end
                    end
                end
            end
            shrink_area_sum[k] = asum
            rho_out[k] = rho_in[k]
            rhou_out[k] = rhou_in[k]
            rhov_out[k] = rhov_in[k]
            rhow_out[k] = rhow_in[k]
            rhoE_out[k] = rhoE_in[k]
        end
    end
end

@kernel function remap_split_children_kernel!(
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
    @Const(prim_rho),
    @Const(prim_u),
    @Const(prim_v),
    @Const(prim_w),
    @Const(prim_p),
    @Const(drho_dx), @Const(drho_dy), @Const(drho_dz),
    @Const(du_dx), @Const(du_dy), @Const(du_dz),
    @Const(dv_dx), @Const(dv_dy), @Const(dv_dz),
    @Const(dw_dx), @Const(dw_dy), @Const(dw_dz),
    @Const(dp_dx), @Const(dp_dy), @Const(dp_dz),
    @Const(lim_rho),
    @Const(lim_u),
    @Const(lim_v),
    @Const(lim_w),
    @Const(lim_p),
    @Const(split_mask),
    @Const(split_sibling),
    @Const(grow_parent),
    @Const(shrink_area_sum),
    @Const(vol_pre),
    @Const(vol_post),
    @Const(cx_pre), @Const(cy_pre), @Const(cz_pre),
    @Const(cx_post), @Const(cy_post), @Const(cz_post),
    @Const(pre_offsets),
    @Const(pre_face_ids),
    @Const(pre_face_sign),
    @Const(pre_owner),
    @Const(pre_neighbor),
    @Const(pre_tag),
    @Const(post_offsets),
    @Const(post_face_ids),
    @Const(post_face_sign),
    @Const(post_owner),
    @Const(post_neighbor),
    @Const(post_tag),
    @Const(post_area),
    n_old::Int32,
    lx::Float64,
    ly::Float64,
    lz::Float64,
    periodic_x::Bool,
    periodic_y::Bool,
    periodic_z::Bool,
    eos::IdealGasEOS,
)
    p = Int32(@index(Global))
    @inbounds begin
        if split_mask[p] == Int32(0)
            return
        end

        c1 = p
        c2 = split_sibling[p]
        v1 = max(vol_post[c1], 1.0e-30)
        v2 = max(vol_post[c2], 1.0e-30)
        v_pair = v1 + v2
        inv_vpair = 1.0 / v_pair

        dv_out = 0.0
        s_pre = pre_offsets[p]
        e_pre = pre_offsets[p + Int32(1)] - Int32(1)
        for idx in s_pre:e_pre
            f = pre_face_ids[idx]
            tag = pre_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                k = pre_face_sign[idx] > Int8(0) ? pre_neighbor[f] : pre_owner[f]
                if k > Int32(0) && k != p && split_mask[k] == Int32(0) && grow_parent[k] == p
                    dup = false
                    for prev in s_pre:(idx - Int32(1))
                        fp = pre_face_ids[prev]
                        tp = pre_tag[fp]
                        if tp == FACE_INTERIOR || tp == FACE_PERIODIC
                            kp = pre_face_sign[prev] > Int8(0) ? pre_neighbor[fp] : pre_owner[fp]
                            if kp == k
                                dup = true
                                break
                            end
                        end
                    end
                    if !dup
                        dv_out += max(vol_post[k] - vol_pre[k], 0.0)
                    end
                end
            end
        end

        v_in = 0.0
        mi_r = 0.0; mi_u = 0.0; mi_v = 0.0; mi_w = 0.0; mi_e = 0.0
        for child_idx in (c1, c2)
            s_post = post_offsets[child_idx]
            e_post = post_offsets[child_idx + Int32(1)] - Int32(1)
            for idx in s_post:e_post
                f = post_face_ids[idx]
                tag = post_tag[f]
                if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                    k = post_face_sign[idx] > Int8(0) ? post_neighbor[f] : post_owner[f]
                    if k > Int32(0) && k <= n_old && split_mask[k] == Int32(0)
                        dv_lost = max(vol_pre[k] - vol_post[k], 0.0)
                        asum = shrink_area_sum[k]
                        if dv_lost > 0.0 && asum > 0.0
                            w_dv = dv_lost * (post_area[f] / asum)
                            v_in += w_dv
                            mi_r += w_dv * rho_in[k]
                            mi_u += w_dv * rhou_in[k]
                            mi_v += w_dv * rhov_in[k]
                            mi_w += w_dv * rhow_in[k]
                            mi_e += w_dv * rhoE_in[k]
                        end
                    end
                end
            end
        end

        v_rem = vol_pre[p] - dv_out
        dv_res = v_pair - (v_rem + v_in)
        v_self = v_rem + dv_res

        r_bar = (v_self * rho_in[p] + mi_r) * inv_vpair
        ru_bar = (v_self * rhou_in[p] + mi_u) * inv_vpair
        rv_bar = (v_self * rhov_in[p] + mi_v) * inv_vpair
        rw_bar = (v_self * rhow_in[p] + mi_w) * inv_vpair
        re_bar = (v_self * rhoE_in[p] + mi_e) * inv_vpair

        ke_bar = r_bar > 0.0 ? 0.5 * (ru_bar * ru_bar + rv_bar * rv_bar + rw_bar * rw_bar) / r_bar : 0.0
        p_bar = (eos.gamma - 1.0) * (re_bar - ke_bar)
        if r_bar <= 1.0e-12 * prim_rho[p] || p_bar <= 1.0e-12 * prim_p[p]
            r_bar = rho_in[p]
            ru_bar = rhou_in[p]
            rv_bar = rhov_in[p]
            rw_bar = rhow_in[p]
            re_bar = rhoE_in[p]
            p_bar = prim_p[p]
        end

        dx1 = minimum_image_delta(cx_post[c1] - cx_pre[p], lx, periodic_x)
        dy1 = minimum_image_delta(cy_post[c1] - cy_pre[p], ly, periodic_y)
        dz1 = minimum_image_delta(cz_post[c1] - cz_pre[p], lz, periodic_z)
        dx2 = minimum_image_delta(cx_post[c2] - cx_pre[p], lx, periodic_x)
        dy2 = minimum_image_delta(cy_post[c2] - cy_pre[p], ly, periodic_y)
        dz2 = minimum_image_delta(cz_post[c2] - cz_pre[p], lz, periodic_z)

        ar = lim_rho[p]; au = lim_u[p]; av = lim_v[p]; aw = lim_w[p]; ap = lim_p[p]
        dr1 = ar * (drho_dx[p] * dx1 + drho_dy[p] * dy1 + drho_dz[p] * dz1)
        du1 = au * (du_dx[p] * dx1 + du_dy[p] * dy1 + du_dz[p] * dz1)
        dv1 = av * (dv_dx[p] * dx1 + dv_dy[p] * dy1 + dv_dz[p] * dz1)
        dw1 = aw * (dw_dx[p] * dx1 + dw_dy[p] * dy1 + dw_dz[p] * dz1)
        dp1 = ap * (dp_dx[p] * dx1 + dp_dy[p] * dy1 + dp_dz[p] * dz1)

        dr2 = ar * (drho_dx[p] * dx2 + drho_dy[p] * dy2 + drho_dz[p] * dz2)
        du2 = au * (du_dx[p] * dx2 + du_dy[p] * dy2 + du_dz[p] * dz2)
        dv2 = av * (dv_dx[p] * dx2 + dv_dy[p] * dy2 + dv_dz[p] * dz2)
        dw2 = aw * (dw_dx[p] * dx2 + dw_dy[p] * dy2 + dw_dz[p] * dz2)
        dp2 = ap * (dp_dx[p] * dx2 + dp_dy[p] * dy2 + dp_dz[p] * dz2)

        rp = prim_rho[p]; up = prim_u[p]; vp = prim_v[p]; wp = prim_w[p]; pp = prim_p[p]
        theta = 1.0
        r_floor_p = 0.1 * rp
        p_floor_p = 0.1 * pp
        if rp + dr1 < r_floor_p && dr1 < 0.0
            theta = min(theta, max(0.0, (rp - r_floor_p) / (-dr1)))
        end
        if rp + dr2 < r_floor_p && dr2 < 0.0
            theta = min(theta, max(0.0, (rp - r_floor_p) / (-dr2)))
        end
        if pp + dp1 < p_floor_p && dp1 < 0.0
            theta = min(theta, max(0.0, (pp - p_floor_p) / (-dp1)))
        end
        if pp + dp2 < p_floor_p && dp2 < 0.0
            theta = min(theta, max(0.0, (pp - p_floor_p) / (-dp2)))
        end

        r1_rec = rp + theta * dr1
        u1_rec = up + theta * du1
        v1_rec = vp + theta * dv1
        w1_rec = wp + theta * dw1
        p1_rec = pp + theta * dp1

        r2_rec = rp + theta * dr2
        u2_rec = up + theta * du2
        v2_rec = vp + theta * dv2
        w2_rec = wp + theta * dw2
        p2_rec = pp + theta * dp2

        e1_rec = eos_total_energy(eos, r1_rec, u1_rec, v1_rec, w1_rec, p1_rec)
        e2_rec = eos_total_energy(eos, r2_rec, u2_rec, v2_rec, w2_rec, p2_rec)

        dUr = r2_rec - r1_rec
        dUu = r2_rec * u2_rec - r1_rec * u1_rec
        dUv = r2_rec * v2_rec - r1_rec * v1_rec
        dUw = r2_rec * w2_rec - r1_rec * w1_rec
        dUe = e2_rec - e1_rec

        w1_f = v2 * inv_vpair
        w2_f = v1 * inv_vpair
        r_min_ok = max(1.0e-12 * r_bar, 0.05 * min(r_bar, min(r1_rec, r2_rec)))
        p_min_ok = max(1.0e-12 * p_bar, 0.05 * min(p_bar, min(p1_rec, p2_rec)))

        beta = 1.0
        r1_f = r_bar; ru1_f = ru_bar; rv1_f = rv_bar; rw1_f = rw_bar; re1_f = re_bar
        r2_f = r_bar; ru2_f = ru_bar; rv2_f = rv_bar; rw2_f = rw_bar; re2_f = re_bar
        accepted = false
        for _ in Int32(1):Int32(8)
            r1_t = r_bar - beta * w1_f * dUr
            ru1_t = ru_bar - beta * w1_f * dUu
            rv1_t = rv_bar - beta * w1_f * dUv
            rw1_t = rw_bar - beta * w1_f * dUw
            re1_t = re_bar - beta * w1_f * dUe

            r2_t = r_bar + beta * w2_f * dUr
            ru2_t = ru_bar + beta * w2_f * dUu
            rv2_t = rv_bar + beta * w2_f * dUv
            rw2_t = rw_bar + beta * w2_f * dUw
            re2_t = re_bar + beta * w2_f * dUe

            p1_t = r1_t > 0.0 ? (eos.gamma - 1.0) * (re1_t - 0.5 * (ru1_t * ru1_t + rv1_t * rv1_t + rw1_t * rw1_t) / r1_t) : -1.0
            p2_t = r2_t > 0.0 ? (eos.gamma - 1.0) * (re2_t - 0.5 * (ru2_t * ru2_t + rv2_t * rv2_t + rw2_t * rw2_t) / r2_t) : -1.0

            if r1_t > r_min_ok && r2_t > r_min_ok && p1_t > p_min_ok && p2_t > p_min_ok
                r1_f = r1_t; ru1_f = ru1_t; rv1_f = rv1_t; rw1_f = rw1_t; re1_f = re1_t
                r2_f = r2_t; ru2_f = ru2_t; rv2_f = rv2_t; rw2_f = rw2_t; re2_f = re2_t
                accepted = true
                break
            end
            beta *= 0.5
        end

        if !accepted
            r1_f = r_bar; ru1_f = ru_bar; rv1_f = rv_bar; rw1_f = rw_bar; re1_f = re_bar
            r2_f = r_bar; ru2_f = ru_bar; rv2_f = rv_bar; rw2_f = rw_bar; re2_f = re_bar
        end

        rho_out[c1] = r1_f
        rhou_out[c1] = ru1_f
        rhov_out[c1] = rv1_f
        rhow_out[c1] = rw1_f
        rhoE_out[c1] = re1_f

        rho_out[c2] = r2_f
        rhou_out[c2] = ru2_f
        rhov_out[c2] = rv2_f
        rhow_out[c2] = rw2_f
        rhoE_out[c2] = re2_f
    end
end

@kernel function sync_cell_h_from_metric_kernel!(
    cell_h,
    @Const(vol),
    @Const(h_target),
    dim::Int32,
    slab_thickness::Float64,
    h_floor::Float64,
    h_ceil::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        h_act = cell_characteristic_length(vol[c], dim, slab_thickness)
        ht = h_target[c]
        hc = isfinite(ht) && ht > 0.0 ? clamp(ht, 0.70 * h_act, 1.35 * h_act) : h_act
        cell_h[c] = clamp(hc, h_floor, h_ceil)
    end
end

"""
    split_interior_cells!(active, state, h_target, eos, domain, sdf, config; step=nothing, split_ratio=DEFAULT_SPLIT_RATIO, max_cells=typemax(Int64), gain_margin=DEFAULT_RECYCLE_GAIN_MARGIN, cooldown_steps=DEFAULT_ADAPT_COOLDOWN_STEPS, max_passes=2, ref=nothing, sensor=nothing, grow_flag=nothing, psi_shock=nothing, limiter=BarthJespersenLimiter(), collar_radius=active_collar_radius(config), min_cells=4, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, Int, Int)

Perform 2-hop independent conservative interior cell splitting on-device for
off-cooldown, non-frontier cells violating `h_i > split_ratio * h_target[i]`.
Replaces each winning generator `i` with a symmetric child pair
`x_{c,i} +/- delta * e_hat` aligned with the principal refinement direction
(longest cell axis when elongated, `grad(p)` at shocks, or dominant 1-ring
gradient-jump Hessian eigenvector), holds virtual ambient sites fixed (zero
ambient mixing), and remaps conserved states via limited WLSQ linear
reconstruction plus an exact local 1-ring conservative volume correction
(`< 1e-13` conservation, `< 1e-13` free-stream preservation, strict density and
pressure positivity). When `N_cur + N_split > max_cells` and `ref` is provided,
conservatively recycles low-need donors satisfying `rho_want > gain_margin * rho_donor`
to fund highest-need splits without exceeding `max_cells`. Returns
`(new_state, n_split, n_recycled)`.
"""
function split_interior_cells!(
    active::ActiveSetState,
    state::EulerState,
    h_target::AbstractVector{Float64},
    eos::IdealGasEOS,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ActiveSetConfig;
    step::Union{Nothing, MovingVoronoiStep} = nothing,
    split_ratio::Float64 = DEFAULT_SPLIT_RATIO,
    max_cells::Integer = typemax(Int64),
    gain_margin::Float64 = DEFAULT_RECYCLE_GAIN_MARGIN,
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    max_passes::Integer = 2,
    ref::Union{Nothing, ActiveSetReference} = nothing,
    sensor::Union{Nothing, AbstractVector{Float64}} = nothing,
    grow_flag::Union{Nothing, AbstractVector{Int32}} = nothing,
    psi_shock::Union{Nothing, AbstractVector{Float64}} = nothing,
    limiter::AbstractSlopeLimiter = BarthJespersenLimiter(),
    collar_radius::Float64 = active_collar_radius(config),
    min_cells::Integer = 4,
    mirror_band::Float64 = 0.0,
    return_step::Bool = false,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    ensure_active_cooldown!(active)
    cur_state = state
    cur_ht = copy(h_target)
    cur_psi = psi_shock === nothing ? nothing : copy(psi_shock)
    cur_sensor = sensor === nothing ? nothing : copy(sensor)
    cur_grow = grow_flag === nothing ? nothing : copy(grow_flag)
    cur_step = step
    cap_cells = Int64(max_cells)
    total_split = 0
    total_recycled = 0

    lx = domain.periodic_x ? (domain.xmax - domain.xmin) : 1.0
    ly = domain.periodic_y ? (domain.ymax - domain.ymin) : 1.0
    lz = domain.periodic_z ? (domain.zmax - domain.zmin) : 1.0

    for pass in 1:Int(max_passes)
        n_old = length(active.gen_x)
        n_old == 0 && break
        length(cur_ht) == n_old || break
        ensure_active_cooldown!(active)

        if cur_step === nothing || pass > 1 || length(cur_step.vol_mid) != n_old
            cur_step = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf,
                mirror_band = mirror_band,
                max_planes = max_planes,
                max_vertices = max_vertices,
            )
        end
        graph_pre = cur_step.graph_mid
        vol_pre = pass == 1 ? cur_step.vol_end : cur_step.vol_mid

        dim, slab_thick, slab_axis = detect_mesh_dimension(active.gen_x, active.gen_y, active.gen_z, domain)

        is_frontier = zeros_device(backend, Int32, n_old)
        mark_frontier_cells_kernel!(backend)(
            is_frontier,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.face_tag;
            ndrange = n_old,
        )

        prim_pre = PrimitiveState(backend, n_old)
        conserved_to_primitive!(prim_pre, cur_state, eos)
        grads_pre = PrimitiveGradients(backend, n_old)
        compute_wlsq_gradients!(
            grads_pre, prim_pre, graph_pre,
            cur_step.gen_x_mid, cur_step.gen_y_mid, cur_step.gen_z_mid,
            cur_step.centroid_x_mid, cur_step.centroid_y_mid, cur_step.centroid_z_mid,
            cur_step.face_dist,
        )

        has_psi = cur_psi !== nothing && length(cur_psi) == n_old
        psi_arr = has_psi ? cur_psi : vol_pre

        split_cand = zeros_device(backend, Int32, n_old)
        rank_key = allocate_device(backend, Float64, n_old)
        rho_need = allocate_device(backend, Float64, n_old)
        c1x = allocate_device(backend, Float64, n_old)
        c1y = allocate_device(backend, Float64, n_old)
        c1z = allocate_device(backend, Float64, n_old)
        c2x = allocate_device(backend, Float64, n_old)
        c2y = allocate_device(backend, Float64, n_old)
        c2z = allocate_device(backend, Float64, n_old)
        ch_out = allocate_device(backend, Float64, n_old)

        propose_interior_splits_kernel!(backend)(
            split_cand, rank_key, rho_need,
            c1x, c1y, c1z, c2x, c2y, c2z, ch_out,
            cur_step.gen_x_mid, cur_step.gen_y_mid, cur_step.gen_z_mid,
            cur_step.centroid_x_mid, cur_step.centroid_y_mid, cur_step.centroid_z_mid,
            vol_pre, active.cell_h, cur_ht, active.adapt_cooldown, is_frontier,
            prim_pre.rho, prim_pre.u, prim_pre.v, prim_pre.w, prim_pre.p, prim_pre.c,
            grads_pre.drho_dx, grads_pre.drho_dy, grads_pre.drho_dz,
            grads_pre.du_dx, grads_pre.du_dy, grads_pre.du_dz,
            grads_pre.dv_dx, grads_pre.dv_dy, grads_pre.dv_dz,
            grads_pre.dw_dx, grads_pre.dw_dy, grads_pre.dw_dz,
            grads_pre.dp_dx, grads_pre.dp_dy, grads_pre.dp_dz,
            psi_arr, has_psi,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag,
            graph_pre.face_area, graph_pre.face_nx, graph_pre.face_ny, graph_pre.face_nz,
            graph_pre.face_cx, graph_pre.face_cy, graph_pre.face_cz,
            cur_step.face_dist,
            domain, sdf,
            dim, slab_thick, slab_axis, split_ratio;
            ndrange = n_old,
        )
        Int(sum(split_cand)) == 0 && break

        win1 = zeros_device(backend, Int32, n_old)
        select_1hop_priority_winners_kernel!(backend)(
            win1, split_cand, rank_key,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
            ndrange = n_old,
        )
        donor_id = zeros_device(backend, Int32, n_old)
        assign_priority_donor_kernel!(backend)(
            donor_id, win1, rank_key,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
            ndrange = n_old,
        )
        split_mask2 = zeros_device(backend, Int32, n_old)
        select_2hop_sliver_winners_kernel!(backend)(
            split_mask2, win1, donor_id,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
            ndrange = n_old,
        )
        owner_split = zeros_device(backend, Int32, n_old)
        assign_split_owner_kernel!(backend)(
            owner_split, split_mask2,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
            ndrange = n_old,
        )
        split_mask = zeros_device(backend, Int32, n_old)
        enforce_3hop_split_independence_kernel!(backend)(
            split_mask, split_mask2, owner_split, rank_key,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
            ndrange = n_old,
        )

        n_avail = Int(sum(split_mask))
        n_avail == 0 && break

        headroom = max(0, Int(cap_cells - Int64(n_old)))
        if n_avail > headroom && ref !== nothing
            n_need_rec = n_avail - headroom
            masked_key = allocate_device(backend, Float64, n_old)
            mask_rank_key_kernel!(backend)(masked_key, split_mask, rank_key; ndrange = n_old)
            perm_desc = sortperm(masked_key)

            want_all_rho = allocate_device(backend, Float64, n_avail)
            gather_float64_kernel!(backend)(want_all_rho, rho_need, perm_desc; ndrange = n_avail)
            want_rem = headroom == 0 ? want_all_rho : copy(view(want_all_rho, (headroom + 1):n_avail))

            sens_use = if cur_sensor !== nothing && length(cur_sensor) == n_old
                cur_sensor
            else
                zeros_device(backend, Float64, n_old)
            end
            grow_use = if cur_grow !== nothing && length(cur_grow) == n_old
                cur_grow
            else
                zeros_device(backend, Int32, n_old)
            end

            cur_state, _, n_harv, cur_ht, cur_sensor, cur_grow = _harvest_recycle_donors_impl!(
                active, cur_state, cur_ht, sens_use, grow_use, eos, ref, domain, sdf, config;
                max_harvest = n_need_rec,
                step = cur_step,
                want_rho_desc = want_rem,
                gain_margin = gain_margin,
                collar_radius = collar_radius,
                cooldown_steps = cooldown_steps,
                min_cells = min(Int(min_cells), Int(cap_cells)),
                max_planes = max_planes,
                max_vertices = max_vertices,
            )
            total_recycled += n_harv
            if n_harv > 0
                cur_psi = nothing
                cur_step = build_active_static_step(
                    active, 1.0, domain;
                    sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
                )
                n_old = length(active.gen_x)
                graph_pre = cur_step.graph_mid
                vol_pre = cur_step.vol_mid

                is_frontier = zeros_device(backend, Int32, n_old)
                mark_frontier_cells_kernel!(backend)(
                    is_frontier,
                    graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.face_tag;
                    ndrange = n_old,
                )
                prim_pre = PrimitiveState(backend, n_old)
                conserved_to_primitive!(prim_pre, cur_state, eos)
                grads_pre = PrimitiveGradients(backend, n_old)
                compute_wlsq_gradients!(
                    grads_pre, prim_pre, graph_pre,
                    cur_step.gen_x_mid, cur_step.gen_y_mid, cur_step.gen_z_mid,
                    cur_step.centroid_x_mid, cur_step.centroid_y_mid, cur_step.centroid_z_mid,
                    cur_step.face_dist,
                )
                has_psi = false
                psi_arr = vol_pre
                split_cand = zeros_device(backend, Int32, n_old)
                rank_key = allocate_device(backend, Float64, n_old)
                rho_need = allocate_device(backend, Float64, n_old)
                c1x = allocate_device(backend, Float64, n_old)
                c1y = allocate_device(backend, Float64, n_old)
                c1z = allocate_device(backend, Float64, n_old)
                c2x = allocate_device(backend, Float64, n_old)
                c2y = allocate_device(backend, Float64, n_old)
                c2z = allocate_device(backend, Float64, n_old)
                ch_out = allocate_device(backend, Float64, n_old)
                propose_interior_splits_kernel!(backend)(
                    split_cand, rank_key, rho_need,
                    c1x, c1y, c1z, c2x, c2y, c2z, ch_out,
                    cur_step.gen_x_mid, cur_step.gen_y_mid, cur_step.gen_z_mid,
                    cur_step.centroid_x_mid, cur_step.centroid_y_mid, cur_step.centroid_z_mid,
                    vol_pre, active.cell_h, cur_ht, active.adapt_cooldown, is_frontier,
                    prim_pre.rho, prim_pre.u, prim_pre.v, prim_pre.w, prim_pre.p, prim_pre.c,
                    grads_pre.drho_dx, grads_pre.drho_dy, grads_pre.drho_dz,
                    grads_pre.du_dx, grads_pre.du_dy, grads_pre.du_dz,
                    grads_pre.dv_dx, grads_pre.dv_dy, grads_pre.dv_dz,
                    grads_pre.dw_dx, grads_pre.dw_dy, grads_pre.dw_dz,
                    grads_pre.dp_dx, grads_pre.dp_dy, grads_pre.dp_dz,
                    psi_arr, false,
                    graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
                    graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag,
                    graph_pre.face_area, graph_pre.face_nx, graph_pre.face_ny, graph_pre.face_nz,
                    graph_pre.face_cx, graph_pre.face_cy, graph_pre.face_cz,
                    cur_step.face_dist,
                    domain, sdf,
                    dim, slab_thick, slab_axis, split_ratio;
                    ndrange = n_old,
                )
                Int(sum(split_cand)) == 0 && break
                win1 = zeros_device(backend, Int32, n_old)
                select_1hop_priority_winners_kernel!(backend)(
                    win1, split_cand, rank_key,
                    graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
                    graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
                    ndrange = n_old,
                )
                donor_id = zeros_device(backend, Int32, n_old)
                assign_priority_donor_kernel!(backend)(
                    donor_id, win1, rank_key,
                    graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
                    graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
                    ndrange = n_old,
                )
                split_mask2 = zeros_device(backend, Int32, n_old)
                select_2hop_sliver_winners_kernel!(backend)(
                    split_mask2, win1, donor_id,
                    graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
                    graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
                    ndrange = n_old,
                )
                owner_split = zeros_device(backend, Int32, n_old)
                assign_split_owner_kernel!(backend)(
                    owner_split, split_mask2,
                    graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
                    graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
                    ndrange = n_old,
                )
                split_mask = zeros_device(backend, Int32, n_old)
                enforce_3hop_split_independence_kernel!(backend)(
                    split_mask, split_mask2, owner_split, rank_key,
                    graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
                    graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag;
                    ndrange = n_old,
                )
                n_avail = Int(sum(split_mask))
                n_avail == 0 && break
            end
        end

        allow_now = max(0, Int(cap_cells - Int64(n_old)))
        n_split = min(n_avail, allow_now)
        n_split <= 0 && break

        if n_split < n_avail
            masked_key = allocate_device(backend, Float64, n_old)
            mask_rank_key_kernel!(backend)(masked_key, split_mask, rank_key; ndrange = n_old)
            perm_top = sortperm(masked_key)
            fill!(split_mask, Int32(0))
            select_top_k_from_perm_kernel!(backend)(split_mask, perm_top; ndrange = n_split)
        end

        lim_pre = PrimitiveLimiters(backend, n_old)
        compute_slope_limiters!(
            lim_pre, prim_pre, grads_pre, graph_pre, vol_pre,
            cur_step.gen_x_mid, cur_step.gen_y_mid, cur_step.gen_z_mid,
            cur_step.centroid_x_mid, cur_step.centroid_y_mid, cur_step.centroid_z_mid,
            cur_step.face_dist, limiter,
        )

        split_pref = cumsum(split_mask)
        n_new = n_old + n_split

        new_gx = allocate_device(backend, Float64, n_new)
        new_gy = allocate_device(backend, Float64, n_new)
        new_gz = allocate_device(backend, Float64, n_new)
        new_ch = allocate_device(backend, Float64, n_new)
        new_id = allocate_device(backend, UInt64, n_new)
        new_qs = allocate_device(backend, Int32, n_new)
        new_cd = allocate_device(backend, Int32, n_new)
        new_ht = allocate_device(backend, Float64, n_new)
        new_psi = has_psi ? allocate_device(backend, Float64, n_new) : new_ht
        split_sibling = zeros_device(backend, Int32, n_old)
        new_to_parent = zeros_device(backend, Int32, n_new)

        apply_interior_splits_to_active_kernel!(backend)(
            new_gx, new_gy, new_gz, new_ch, new_id, new_qs, new_cd,
            new_ht, new_psi, has_psi,
            split_sibling, new_to_parent,
            active.gen_x, active.gen_y, active.gen_z, active.cell_h,
            active.gen_id, active.quiescent_steps, active.adapt_cooldown,
            cur_ht, psi_arr,
            split_mask, split_pref,
            c1x, c1y, c1z, c2x, c2y, c2z, ch_out,
            Int32(n_old), active.next_gen_id, Int32(max(0, cooldown_steps));
            ndrange = n_old,
        )

        active.gen_x = new_gx
        active.gen_y = new_gy
        active.gen_z = new_gz
        active.cell_h = new_ch
        active.gen_id = new_id
        active.quiescent_steps = new_qs
        active.adapt_cooldown = new_cd
        active.next_gen_id += UInt64(n_split)

        step_post = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf,
            mirror_band = mirror_band,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        graph_post = step_post.graph_mid
        vol_post = step_post.vol_mid

        next_state = EulerState(backend, n_new)
        grow_parent = zeros_device(backend, Int32, n_old)
        shrink_area_sum = zeros_device(backend, Float64, n_old)

        remap_nonsplit_neighbors_kernel!(backend)(
            next_state.rho, next_state.rhou, next_state.rhov, next_state.rhow, next_state.rhoE,
            grow_parent, shrink_area_sum,
            cur_state.rho, cur_state.rhou, cur_state.rhov, cur_state.rhow, cur_state.rhoE,
            split_mask, new_to_parent,
            vol_pre, vol_post,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag,
            graph_post.cell_face_offsets, graph_post.cell_face_ids, graph_post.cell_face_sign,
            graph_post.face_owner, graph_post.face_neighbor, graph_post.face_tag,
            graph_post.face_area;
            ndrange = n_old,
        )

        remap_split_children_kernel!(backend)(
            next_state.rho, next_state.rhou, next_state.rhov, next_state.rhow, next_state.rhoE,
            cur_state.rho, cur_state.rhou, cur_state.rhov, cur_state.rhow, cur_state.rhoE,
            prim_pre.rho, prim_pre.u, prim_pre.v, prim_pre.w, prim_pre.p,
            grads_pre.drho_dx, grads_pre.drho_dy, grads_pre.drho_dz,
            grads_pre.du_dx, grads_pre.du_dy, grads_pre.du_dz,
            grads_pre.dv_dx, grads_pre.dv_dy, grads_pre.dv_dz,
            grads_pre.dw_dx, grads_pre.dw_dy, grads_pre.dw_dz,
            grads_pre.dp_dx, grads_pre.dp_dy, grads_pre.dp_dz,
            lim_pre.rho, lim_pre.u, lim_pre.v, lim_pre.w, lim_pre.p,
            split_mask, split_sibling, grow_parent, shrink_area_sum,
            vol_pre, vol_post,
            cur_step.centroid_x_mid, cur_step.centroid_y_mid, cur_step.centroid_z_mid,
            step_post.centroid_x_mid, step_post.centroid_y_mid, step_post.centroid_z_mid,
            graph_pre.cell_face_offsets, graph_pre.cell_face_ids, graph_pre.cell_face_sign,
            graph_pre.face_owner, graph_pre.face_neighbor, graph_pre.face_tag,
            graph_post.cell_face_offsets, graph_post.cell_face_ids, graph_post.cell_face_sign,
            graph_post.face_owner, graph_post.face_neighbor, graph_post.face_tag,
            graph_post.face_area,
            Int32(n_old),
            lx, ly, lz,
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
            eos;
            ndrange = n_old,
        )

        cur_state = next_state
        cur_ht = new_ht
        cur_psi = has_psi ? new_psi : nothing
        if cur_sensor !== nothing && length(cur_sensor) == n_old
            next_s = zeros_device(backend, Float64, n_new)
            append_vec_f64_kernel!(backend)(next_s, cur_sensor, zeros_device(backend, Float64, n_split), Int32(n_old); ndrange = n_new)
            cur_sensor = next_s
        end
        if cur_grow !== nothing && length(cur_grow) == n_old
            next_g = zeros_device(backend, Int32, n_new)
            append_quiescent_kernel!(backend)(next_g, cur_grow, Int32(n_old); ndrange = n_new)
            cur_grow = next_g
        end
        cur_step = step_post
        total_split += n_split
    end

    return return_step ? (cur_state, total_split, total_recycled, cur_step) : (cur_state, total_split, total_recycled)
end

"""
    adapt_active_set!(active, state, eos, ref, domain, sdf, config; step=nothing, res_config=nothing, res_field=nothing, max_cells=..., enable_spawn=true, enable_prune=true, enable_sliver_cull=true, enable_body_refine=(res_field===nothing), enable_interior_split=(res_field!==nothing), enable_far_coarsen=true, enable_topology_cleanup=true, enable_pinhole_closing=true, refresh_ambient=true, min_cells=16, cooldown_steps=DEFAULT_ADAPT_COOLDOWN_STEPS, split_max_passes=2, tier2_x=nothing, tier2_y=nothing, tier2_z=nothing, tier2_h=nothing, tier2_rho=nothing, mirror_band=0.0, return_step=false, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> (EulerState, ActiveSetAdaptStats) or (EulerState, ActiveSetAdaptStats, Union{Nothing, MovingVoronoiStep})

Execute one full on-device self-growing active-set lifecycle pass at the end of
a time step:
1. Decrement anti-thrashing `adapt_cooldown` counters and merge geometric
   slivers plus (when `res_field` is provided) over-resolved interior cells
   (`h_i < coarsen_ratio * h_target[i]`) via 2-hop `cull_sliver_cells!`,
2. Evaluate perturbation/existence sensor `S_i` (or reuse `res_field.sensor_S`),
3. Eliminate dangling whiskers (`cull_dangling_cells!`) and wall-detached debris
   components (`cull_detached_debris!`) while preserving developing dual-wall
   boundary layers, multi-body collars, and coherent detached vortices/pulses,
4. Propagate `guard_hops` growth/keep bands with CSR morphological closing
   (`morphological_close_mask!`) and close enclosed internal geometric pinholes
   (`close_internal_pinholes!`) without bridging wide physical gaps,
5. Fund Tier-1 mandatory frontier spawns, Tier-2 2-hop independent conservative
   interior cell splits (`split_interior_cells!` when `h_i > split_ratio * h_i^*`),
   and any external Tier-2 refinements via priority-ranked conservative
   generator recycling when `N_cur + N_want > max_cells` (strictly enforcing
   `N <= max_cells`, gain margin `> 2.2`, cooldown hysteresis, and `< 1e-13`
   conservation),
6. Execute hysteresis pruning of quiescent frontier cells outside wall collars
   and refresh the virtual ambient 1-ring frontier.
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
    res_config::Union{Nothing, ResolutionConfig} = nothing,
    res_field::Union{Nothing, ResolutionField} = nothing,
    max_cells::Integer = (res_config === nothing ? typemax(Int64) : res_config.max_cells),
    enable_spawn::Bool = true,
    enable_prune::Bool = true,
    enable_sliver_cull::Bool = true,
    enable_body_refine::Bool = (res_field === nothing),
    enable_interior_split::Bool = (res_field !== nothing),
    enable_far_coarsen::Bool = true,
    enable_topology_cleanup::Bool = true,
    enable_pinhole_closing::Bool = true,
    refresh_ambient::Bool = true,
    min_cells::Integer = 16,
    cooldown_steps::Integer = DEFAULT_ADAPT_COOLDOWN_STEPS,
    split_max_passes::Integer = 2,
    tier2_x::Union{Nothing, AbstractVector{Float64}} = nothing,
    tier2_y::Union{Nothing, AbstractVector{Float64}} = nothing,
    tier2_z::Union{Nothing, AbstractVector{Float64}} = nothing,
    tier2_h::Union{Nothing, AbstractVector{Float64}} = nothing,
    tier2_rho::Union{Nothing, AbstractVector{Float64}} = nothing,
    mirror_band::Float64 = 0.0,
    return_step::Bool = false,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    backend = KernelAbstractions.get_backend(active.gen_x)
    ensure_active_cooldown!(active)
    n_before = length(active.gen_x)
    if n_before > 0
        decrement_cooldown_kernel!(backend)(active.adapt_cooldown; ndrange = n_before)
    end

    cur_state = state
    n_slivers = 0
    n_spawned = 0
    n_refined = 0
    n_pruned = 0
    n_recycled = 0
    n_debris_culled = 0
    n_dangling_culled = 0
    n_pinholes_closed = 0
    did_refresh_amb = false
    wq = max(0.05 * config.h0, 1.0e-6)
    cap_cells = Int64(max_cells)
    gain_margin = res_config === nothing ? DEFAULT_RECYCLE_GAIN_MARGIN : res_config.recycle_gain_margin
    split_ratio = res_config === nothing ? DEFAULT_SPLIT_RATIO : res_config.split_ratio
    coarsen_ratio = res_config === nothing ? DEFAULT_COARSEN_RATIO : res_config.coarsen_ratio
    budget_scale = res_field === nothing ? 1.0 : res_field.budget_scale
    eps_grow_eff = res_config === nothing ? config.eps_grow : res_config.base_flow_tol
    eps_prune_eff = min(config.eps_prune, 0.5 * eps_grow_eff)
    collar_r = active_collar_radius(config)

    has_res_ht = res_field !== nothing && length(res_field.h_target) == n_before
    h_target_cur = has_res_ht ? copy(res_field.h_target) : copy(active.cell_h)
    psi_shock_cur = (res_field !== nothing && length(res_field.psi_shock) == n_before) ? copy(res_field.psi_shock) : nothing

    sliver_step = step
    if enable_sliver_cull && n_before > 4
        if has_res_ht
            cur_state, n_slivers, h_target_cur, sliver_step = cull_sliver_cells!(
                active, cur_state, domain, sdf, config;
                h_target = h_target_cur,
                coarsen_ratio = coarsen_ratio,
                cooldown_steps = cooldown_steps,
                protect_collar = true,
                protect_bridges = true,
                enable_far_coarsen = enable_far_coarsen,
                min_cells = min(Int(min_cells), max(4, Int(min_cells))),
                return_h_target = true,
                step = step,
                return_step = true,
                max_planes = max_planes,
                max_vertices = max_vertices,
            )
            if n_slivers > 0
                psi_shock_cur = nothing
            end
        else
            cur_state, n_slivers, sliver_step = cull_sliver_cells!(
                active, cur_state, domain, sdf, config;
                enable_far_coarsen = enable_far_coarsen,
                step = step,
                return_step = true,
                max_planes = max_planes,
                max_vertices = max_vertices,
            )
            if n_slivers > 0
                h_target_cur = copy(active.cell_h)
            end
        end
    end

    cur_step = if sliver_step !== nothing && length(sliver_step.vol_end) == length(active.gen_x)
        sliver_step
    else
        build_active_static_step(
            active, 1.0, domain;
            sdf = sdf,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
    end

    n_cur = length(active.gen_x)
    if length(h_target_cur) != n_cur
        h_target_cur = copy(active.cell_h)
    end

    if enable_topology_cleanup && n_cur > 0
        cur_state, n_dangling_culled, h_target_cur = cull_dangling_cells!(
            active, cur_state, eos, ref, domain, sdf, config;
            step = cur_step,
            collar_radius = collar_r,
            min_cells = min_cells,
            extra_f64 = h_target_cur,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        if n_dangling_culled > 0
            did_refresh_amb = true
            psi_shock_cur = nothing
            n_cur = length(active.gen_x)
            cur_step = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
            )
        end
    end

    sensor = zeros_device(backend, Float64, n_cur)
    if res_field !== nothing && length(res_field.sensor_S) == n_cur && n_slivers == 0 && n_dangling_culled == 0
        copyto!(sensor, res_field.sensor_S)
    elseif n_cur > 0
        compute_perturbation_sensor!(sensor, cur_state, cur_step, eos, ref)
    end

    if enable_topology_cleanup && n_cur > 0
        cur_state, n_debris_culled, h_target_cur = cull_detached_debris!(
            active, cur_state, sensor, eos, ref, domain, sdf, config;
            step = cur_step,
            eps_core = eps_grow_eff,
            collar_radius = collar_r,
            min_cells = min_cells,
            extra_f64 = h_target_cur,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        if n_debris_culled > 0
            did_refresh_amb = true
            psi_shock_cur = nothing
            n_cur = length(active.gen_x)
            cur_step = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
            )
            sensor = zeros_device(backend, Float64, n_cur)
            if n_cur > 0
                compute_perturbation_sensor!(sensor, cur_state, cur_step, eos, ref)
            end
        end
    end

    if enable_topology_cleanup && enable_pinhole_closing && n_cur > 0 && Int64(n_cur) < cap_cells
        n_before_pin = n_cur
        cur_state, n_pinholes_closed, pin_step = close_internal_pinholes!(
            active, cur_state, eos, ref, domain, sdf, config;
            vol_pre = cur_step.vol_end,
            max_cells = cap_cells,
            cooldown_steps = cooldown_steps,
            graph_pre = cur_step.graph_mid,
            return_step = true,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        if n_pinholes_closed > 0
            did_refresh_amb = true
            psi_shock_cur = nothing
            n_cur = length(active.gen_x)
            cur_step = if pin_step !== nothing && length(pin_step.vol_mid) == n_cur
                pin_step
            else
                build_active_static_step(
                    active, 1.0, domain;
                    sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
                )
            end
            if length(h_target_cur) == n_before_pin
                ext_ht = allocate_device(backend, Float64, n_cur)
                pin_ch = copy(view(active.cell_h, (n_before_pin + 1):n_cur))
                append_vec_f64_kernel!(backend)(ext_ht, h_target_cur, pin_ch, Int32(n_before_pin); ndrange = n_cur)
                h_target_cur = ext_ht
            else
                h_target_cur = copy(active.cell_h)
            end
            sensor = zeros_device(backend, Float64, n_cur)
            compute_perturbation_sensor!(sensor, cur_state, cur_step, eos, ref)
        end
    end

    graph_cur = cur_step.graph_mid
    vol_cur = cur_step.vol_end

    if has_res_ht && n_cur > 0 && length(h_target_cur) == n_cur
        dim_s, slab_s, _ = detect_mesh_dimension(active.gen_x, active.gen_y, active.gen_z, domain)
        h_floor_s = res_config !== nothing && res_config.h_min > 0.0 ? res_config.h_min : 0.1 * config.h0
        h_ceil_s = res_config !== nothing && isfinite(res_config.h_max) ? min(res_config.h_max, config.h_max) : config.h_max
        sync_cell_h_from_metric_kernel!(backend)(
            active.cell_h, vol_cur, h_target_cur, dim_s, slab_s, h_floor_s, h_ceil_s;
            ndrange = n_cur,
        )
    end

    is_frontier = zeros_device(backend, Int32, n_cur)
    if n_cur > 0
        mark_frontier_cells_kernel!(backend)(
            is_frontier,
            graph_cur.cell_face_offsets,
            graph_cur.cell_face_ids,
            graph_cur.face_tag;
            ndrange = n_cur,
        )
    end

    grow_a = zeros_device(backend, Int32, n_cur)
    grow_b = zeros_device(backend, Int32, n_cur)
    if n_cur > 0
        init_grow_seed_kernel!(backend)(
            grow_a,
            sensor,
            is_frontier,
            active.gen_x,
            active.gen_y,
            active.gen_z,
            sdf,
            eps_grow_eff,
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
    end
    grow_flag = grow_a

    keep_a = zeros_device(backend, Int32, n_cur)
    keep_b = zeros_device(backend, Int32, n_cur)
    if n_cur > 0
        init_keep_seed_kernel!(backend)(
            keep_a,
            sensor,
            active.gen_x,
            active.gen_y,
            active.gen_z,
            sdf,
            eps_prune_eff,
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
        if enable_topology_cleanup
            morphological_close_mask!(keep_b, keep_a, graph_cur; radius = 1)
            keep_a, keep_b = keep_b, keep_a
        end
    end
    keep_flag = keep_a

    prune_mask = zeros_device(backend, Int32, n_cur)
    if n_cur > 0
        update_quiescent_and_prune_mask_kernel!(backend)(
            active.quiescent_steps,
            prune_mask,
            sensor,
            is_frontier,
            keep_flag,
            active.gen_x,
            active.gen_y,
            active.gen_z,
            domain,
            sdf,
            eps_prune_eff,
            config.prune_hyst_steps,
            collar_r,
            config.max_wake_distance;
            ndrange = n_cur,
        )
    end

    if Int64(n_cur) > cap_cells && cap_cells > 0
        excess_n = Int(Int64(n_cur) - cap_cells)
        cur_state, vol_cur, n_harv_cap, h_target_cur, sensor, grow_flag = _harvest_recycle_donors_impl!(
            active, cur_state, h_target_cur, sensor, grow_flag, eos, ref, domain, sdf, config;
            max_harvest = excess_n,
            step = cur_step,
            collar_radius = collar_r,
            cooldown_steps = cooldown_steps,
            min_cells = min(Int(min_cells), Int(cap_cells)),
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        n_recycled += n_harv_cap
        if n_harv_cap > 0
            psi_shock_cur = nothing
            n_cur = length(active.gen_x)
            cur_step = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf, max_planes = max_planes, max_vertices = max_vertices,
            )
            graph_cur = cur_step.graph_mid
            vol_cur = cur_step.vol_mid
            prune_mask = zeros_device(backend, Int32, n_cur)
        end
    end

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
        fs_v = zeros_device(backend, Float64, 0)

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
                fc_s = allocate_device(backend, Float64, n_faces)
                compute_frontier_spawn_scores_kernel!(backend)(fc_s, graph_cur.face_owner, f_mask, sensor; ndrange = n_faces)
                fx_v = allocate_device(backend, Float64, n_valid_f)
                fy_v = allocate_device(backend, Float64, n_valid_f)
                fz_v = allocate_device(backend, Float64, n_valid_f)
                fh_v = allocate_device(backend, Float64, n_valid_f)
                fs_v = allocate_device(backend, Float64, n_valid_f)
                compact_by_mask_5f_kernel!(backend)(fx_v, fy_v, fz_v, fh_v, fs_v, fc_x, fc_y, fc_z, fc_h, fc_s, f_mask, f_end; ndrange = n_faces)
            end
        end

        n_valid_r = 0
        rx_v = zeros_device(backend, Float64, 0)
        ry_v = zeros_device(backend, Float64, 0)
        rz_v = zeros_device(backend, Float64, 0)
        rh_v = zeros_device(backend, Float64, 0)
        rr_v = zeros_device(backend, Float64, 0)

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
                dim_r, slab_r, _ = detect_mesh_dimension(active.gen_x, active.gen_y, active.gen_z, domain)
                rc_rho = allocate_device(backend, Float64, n_cur)
                compute_body_refine_scores_kernel!(backend)(rc_rho, r_mask, vol_cur, rc_h, dim_r, slab_r; ndrange = n_cur)
                rx_v = allocate_device(backend, Float64, n_valid_r)
                ry_v = allocate_device(backend, Float64, n_valid_r)
                rz_v = allocate_device(backend, Float64, n_valid_r)
                rh_v = allocate_device(backend, Float64, n_valid_r)
                rr_v = allocate_device(backend, Float64, n_valid_r)
                compact_by_mask_5f_kernel!(backend)(rx_v, ry_v, rz_v, rh_v, rr_v, rc_x, rc_y, rc_z, rc_h, rc_rho, r_mask, r_end; ndrange = n_cur)
            end
        end

        if tier2_x !== nothing && length(tier2_x) > 0
            n_ext = length(tier2_x)
            if n_valid_r == 0
                rx_v = copy(tier2_x)
                ry_v = copy(tier2_y)
                rz_v = copy(tier2_z)
                rh_v = copy(tier2_h)
                rr_v = copy(tier2_rho)
                n_valid_r = n_ext
            else
                n_tot_r = n_valid_r + n_ext
                nx_r = allocate_device(backend, Float64, n_tot_r)
                ny_r = allocate_device(backend, Float64, n_tot_r)
                nz_r = allocate_device(backend, Float64, n_tot_r)
                nh_r = allocate_device(backend, Float64, n_tot_r)
                nr_r = allocate_device(backend, Float64, n_tot_r)
                append_vec_f64_kernel!(backend)(nx_r, rx_v, tier2_x, Int32(n_valid_r); ndrange = n_tot_r)
                append_vec_f64_kernel!(backend)(ny_r, ry_v, tier2_y, Int32(n_valid_r); ndrange = n_tot_r)
                append_vec_f64_kernel!(backend)(nz_r, rz_v, tier2_z, Int32(n_valid_r); ndrange = n_tot_r)
                append_vec_f64_kernel!(backend)(nh_r, rh_v, tier2_h, Int32(n_valid_r); ndrange = n_tot_r)
                append_vec_f64_kernel!(backend)(nr_r, rr_v, tier2_rho, Int32(n_valid_r); ndrange = n_tot_r)
                rx_v, ry_v, rz_v, rh_v, rr_v = nx_r, ny_r, nz_r, nh_r, nr_r
                n_valid_r = n_tot_r
            end
        end

        if n_valid_f > 0
            sx, sy, sz, sh, ss = _morton_poisson_disk_filter_with_score(
                fx_v, fy_v, fz_v, fh_v, fs_v, domain;
                min_spacing_factor = config.dedup_factor, world_quantum = wq,
            )
            n_t1 = length(sx)
            if n_t1 > 0
                headroom_t1 = max(0, Int(cap_cells - Int64(length(active.gen_x))))
                deficit_t1 = max(0, n_t1 - headroom_t1)
                if deficit_t1 > 0
                    cur_state, vol_cur, n_harv_t1, h_target_cur, sensor, grow_flag = _harvest_recycle_donors_impl!(
                        active, cur_state, h_target_cur, sensor, grow_flag, eos, ref, domain, sdf, config;
                        max_harvest = deficit_t1,
                        step = cur_step,
                        collar_radius = collar_r,
                        cooldown_steps = cooldown_steps,
                        min_cells = min(Int(min_cells), Int(cap_cells)),
                        max_planes = max_planes,
                        max_vertices = max_vertices,
                    )
                    n_recycled += n_harv_t1
                    if n_harv_t1 > 0
                        psi_shock_cur = nothing
                        n_cur = length(active.gen_x)
                        prune_mask = zeros_device(backend, Int32, n_cur)
                    end
                end

                allow_t1 = max(0, Int(cap_cells - Int64(length(active.gen_x))))
                n_spawned = min(n_t1, allow_t1)
                if n_spawned > 0
                    if n_spawned < n_t1
                        neg_ss = allocate_device(backend, Float64, n_t1)
                        negate_f64_kernel!(backend)(neg_ss, ss; ndrange = n_t1)
                        perm_t1 = sortperm(neg_ss)
                        tx = allocate_device(backend, Float64, n_spawned)
                        ty = allocate_device(backend, Float64, n_spawned)
                        tz = allocate_device(backend, Float64, n_spawned)
                        th = allocate_device(backend, Float64, n_spawned)
                        take_prefix_4f_kernel!(backend)(tx, ty, tz, th, sx, sy, sz, sh, perm_t1; ndrange = n_spawned)
                        sx, sy, sz, sh = tx, ty, tz, th
                    end
                    n_pre_sp = length(active.gen_x)
                    cur_state, step_after_sp = _insert_candidates_conservatively!(
                        active, cur_state, vol_cur, sx, sy, sz, sh,
                        domain, sdf, config, eos, ref;
                        cooldown_steps = cooldown_steps,
                        graph_pre = (cur_step !== nothing && Int(cur_step.graph_mid.n_cells) == n_pre_sp) ? cur_step.graph_mid : nothing,
                        mirror_band = mirror_band,
                        return_step = true,
                        max_planes = max_planes,
                        max_vertices = max_vertices,
                    )
                    did_refresh_amb = true
                    n_post_sp = length(active.gen_x)
                    if length(h_target_cur) == n_pre_sp
                        ext_ht = allocate_device(backend, Float64, n_post_sp)
                        append_vec_f64_kernel!(backend)(ext_ht, h_target_cur, sh, Int32(n_pre_sp); ndrange = n_post_sp)
                        h_target_cur = ext_ht
                    end
                    if psi_shock_cur !== nothing && length(psi_shock_cur) == n_pre_sp
                        ext_psi = allocate_device(backend, Float64, n_post_sp)
                        append_vec_f64_kernel!(backend)(ext_psi, psi_shock_cur, zeros_device(backend, Float64, n_spawned), Int32(n_pre_sp); ndrange = n_post_sp)
                        psi_shock_cur = ext_psi
                    end
                    if step_after_sp !== nothing
                        cur_step = step_after_sp
                        vol_cur = step_after_sp.vol_mid
                    end
                    if n_valid_r > 0 || enable_interior_split
                        if step_after_sp === nothing || length(step_after_sp.vol_mid) != n_post_sp
                            step_after_sp = build_active_static_step(
                                active, 1.0, domain;
                                sdf = sdf,
                                max_planes = max_planes,
                                max_vertices = max_vertices,
                            )
                            vol_cur = step_after_sp.vol_mid
                            cur_step = step_after_sp
                        end
                        sensor = zeros_device(backend, Float64, n_post_sp)
                        compute_perturbation_sensor!(sensor, cur_state, step_after_sp, eos, ref)
                        grow_flag = zeros_device(backend, Int32, n_post_sp)
                    end
                end
            end
        end

        if n_valid_r > 0
            if n_spawned > 0 || n_recycled > 0 || n_refined > 0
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
                    rr2 = allocate_device(backend, Float64, n_r2)
                    compact_by_mask_5f_kernel!(backend)(rx2, ry2, rz2, rh2, rr2, rx_v, ry_v, rz_v, rh_v, rr_v, rm_keep, rm_end; ndrange = n_valid_r)
                    rx_v, ry_v, rz_v, rh_v, rr_v = rx2, ry2, rz2, rh2, rr2
                else
                    rx_v = zeros_device(backend, Float64, 0)
                    ry_v = zeros_device(backend, Float64, 0)
                    rz_v = zeros_device(backend, Float64, 0)
                    rh_v = zeros_device(backend, Float64, 0)
                    rr_v = zeros_device(backend, Float64, 0)
                end
            end
            if length(rx_v) > 0
                ax_r, ay_r, az_r, ah_r, ar_r = _morton_poisson_disk_filter_with_score(
                    rx_v, ry_v, rz_v, rh_v, rr_v, domain;
                    min_spacing_factor = config.dedup_factor, world_quantum = wq,
                )
                if length(ax_r) > 0
                    cur_state, n_ref_t2, n_rec_t2, step_t2 = recycle_and_insert_tier2!(
                        active, cur_state,
                        ax_r, ay_r, az_r, ah_r, ar_r,
                        h_target_cur, sensor, grow_flag,
                        eos, ref, domain, sdf, config;
                        max_cells = cap_cells,
                        vol_pre = vol_cur,
                        step = cur_step,
                        gain_margin = gain_margin,
                        collar_radius = collar_r,
                        cooldown_steps = cooldown_steps,
                        min_cells = min(Int(min_cells), Int(cap_cells)),
                        mirror_band = mirror_band,
                        return_step = true,
                        max_planes = max_planes,
                        max_vertices = max_vertices,
                    )
                    n_refined += n_ref_t2
                    n_recycled += n_rec_t2
                    if n_ref_t2 > 0 || n_rec_t2 > 0
                        did_refresh_amb = true
                        if step_t2 !== nothing && length(step_t2.vol_mid) == length(active.gen_x)
                            cur_step = step_t2
                            vol_cur = step_t2.vol_mid
                        end
                        if n_rec_t2 > 0
                            n_cur = length(active.gen_x)
                            prune_mask = zeros_device(backend, Int32, n_cur)
                        end
                    end
                end
            end
        end
    end

    if enable_interior_split && length(active.gen_x) > 0 && length(h_target_cur) == length(active.gen_x)
        cur_state, n_split_int, n_rec_int, step_after_split = split_interior_cells!(
            active, cur_state, h_target_cur, eos, domain, sdf, config;
            step = cur_step,
            split_ratio = split_ratio,
            max_cells = cap_cells,
            gain_margin = gain_margin,
            cooldown_steps = cooldown_steps,
            max_passes = split_max_passes,
            ref = ref,
            sensor = sensor,
            grow_flag = grow_flag,
            psi_shock = psi_shock_cur,
            collar_radius = collar_r,
            min_cells = min(Int(min_cells), Int(cap_cells)),
            mirror_band = mirror_band,
            return_step = true,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        n_refined += n_split_int
        n_recycled += n_rec_int
        if n_split_int > 0 || n_rec_int > 0
            cur_step = if step_after_split !== nothing && length(step_after_split.vol_mid) == length(active.gen_x)
                step_after_split
            else
                build_active_static_step(
                    active, 1.0, domain;
                    sdf = sdf, mirror_band = mirror_band, max_planes = max_planes, max_vertices = max_vertices,
                )
            end
            vol_cur = cur_step.vol_mid
            if n_rec_int > 0
                prune_mask = zeros_device(backend, Int32, length(active.gen_x))
            end
        end
    end

    if enable_prune && length(active.gen_x) > Int(min_cells) && length(prune_mask) <= length(active.gen_x)
        n_total_now = length(active.gen_x)
        n_pm = length(prune_mask)
        n_prune_raw = n_pm > 0 ? Int(sum(prune_mask)) : 0
        max_allow = max(0, n_total_now - Int(min_cells))
        if n_prune_raw > 0 && max_allow > 0
            if n_prune_raw > max_allow
                p_pref = cumsum(prune_mask)
                clamp_prune_mask_kernel!(backend)(prune_mask, p_pref, Int32(max_allow); ndrange = n_pm)
                n_prune_raw = max_allow
            end

            full_keep = allocate_device(backend, Int32, n_total_now)
            fill!(full_keep, Int32(1))
            if n_pm > 0
                invert_mask_kernel!(backend)(full_keep, prune_mask; ndrange = n_pm)
            end

            step_pre_p = if cur_step !== nothing && length(cur_step.vol_mid) == n_total_now
                cur_step
            else
                build_active_static_step(
                    active, 1.0, domain;
                    sdf = sdf,
                    max_planes = max_planes,
                    max_vertices = max_vertices,
                )
            end
            vol_pre_all = step_pre_p.vol_mid
            pruned_state, keep_end, n_keep = _compact_active_and_state!(active, cur_state, full_keep)

            vol_pre_kept = allocate_device(backend, Float64, n_keep)
            if n_keep > 0
                compact_by_mask_f_kernel!(backend)(vol_pre_kept, vol_pre_all, full_keep, keep_end; ndrange = n_total_now)
            end

            update_virtual_ambient_sites!(active, domain, sdf, config)
            did_refresh_amb = true

            if n_keep > 0
                step_post_p = build_active_static_step(
                    active, 1.0, domain;
                    sdf = sdf,
                    mirror_band = mirror_band,
                    max_planes = max_planes,
                    max_vertices = max_vertices,
                )
                cur_step = step_post_p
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
            else
                cur_step = nothing
            end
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
        update_virtual_ambient_sites!(
            active, domain, sdf, config;
            graph = (cur_step !== nothing && Int(cur_step.graph_mid.n_cells) == n_now) ? cur_step.graph_mid : nothing,
        )
        step_post_amb = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf,
            mirror_band = mirror_band,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
        cur_step = step_post_amb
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
    n_front_final = length(is_frontier) == n_after ? Int(sum(is_frontier)) : 0
    final_step = (cur_step !== nothing && length(cur_step.vol_end) == n_after) ? cur_step : nothing
    if n_after > 0 && (n_spawned > 0 || n_pruned > 0 || n_refined > 0 || n_slivers > 0 ||
                       n_recycled > 0 || n_debris_culled > 0 || n_dangling_culled > 0 || n_pinholes_closed > 0)
        if final_step === nothing
            final_step = build_active_static_step(
                active, 1.0, domain;
                sdf = sdf,
                mirror_band = mirror_band,
                max_planes = max_planes,
                max_vertices = max_vertices,
            )
        end
        front_final = zeros_device(backend, Int32, n_after)
        mark_frontier_cells_kernel!(backend)(
            front_final,
            final_step.graph_mid.cell_face_offsets,
            final_step.graph_mid.cell_face_ids,
            final_step.graph_mid.face_tag;
            ndrange = n_after,
        )
        n_front_final = Int(sum(front_final))
    elseif return_step && n_after > 0 && final_step === nothing
        final_step = build_active_static_step(
            active, 1.0, domain;
            sdf = sdf,
            mirror_band = mirror_band,
            max_planes = max_planes,
            max_vertices = max_vertices,
        )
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
        Int32(n_recycled),
        Int32(n_debris_culled),
        Int32(n_dangling_culled),
        Int32(n_pinholes_closed),
        budget_scale,
    )
    return return_step ? (cur_state, stats, final_step) : (cur_state, stats)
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
