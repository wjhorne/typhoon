@kernel function compute_lloyd_velocity_kernel!(
    ugen_x,
    ugen_y,
    ugen_z,
    @Const(ufluid_x),
    @Const(ufluid_y),
    @Const(ufluid_z),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(max_radius_sq),
    @Const(volume),
    @Const(shear_rate),
    has_shear::Bool,
    dt::Float64,
    beta_max::Float64,
    max_step_fraction::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        if volume[i] <= 0.0
            ugen_x[i] = ufluid_x[i]
            ugen_y[i] = ufluid_y[i]
            ugen_z[i] = ufluid_z[i]
            return
        end

        beta_eff = beta_max
        if has_shear
            st = shear_rate[i] * dt
            beta_eff = beta_max / (1.0 + st * st)
        end

        dx = beta_eff * (centroid_x[i] - gen_x[i])
        dy = beta_eff * (centroid_y[i] - gen_y[i])
        dz = beta_eff * (centroid_z[i] - gen_z[i])

        step_sq = dx * dx + dy * dy + dz * dz
        max_step = max_step_fraction * sqrt(max_radius_sq[i])
        if max_step > 0.0 && step_sq > max_step * max_step
            scale = max_step / sqrt(step_sq)
            dx *= scale
            dy *= scale
            dz *= scale
        end

        inv_dt = 1.0 / dt
        ugen_x[i] = ufluid_x[i] + dx * inv_dt
        ugen_y[i] = ufluid_y[i] + dy * inv_dt
        ugen_z[i] = ufluid_z[i] + dz * inv_dt
    end
end

@inline function compute_cell_metric_drift(
    i::Int32,
    h_target,
    cell_face_offsets,
    cell_face_ids,
    cell_face_sign,
    face_owner,
    face_neighbor,
    face_tag,
    face_area,
    face_nx,
    face_ny,
    face_nz,
    face_dist,
    metric_weight::Float64,
)
    @inbounds begin
        hi = h_target[i]
        if !isfinite(hi) || hi <= 0.0 || metric_weight == 0.0
            return (0.0, 0.0, 0.0)
        end

        s = cell_face_offsets[i]
        e = cell_face_offsets[i + Int32(1)] - Int32(1)
        dx_m = 0.0
        dy_m = 0.0
        dz_m = 0.0
        w_sum = 0.0
        wnx = 0.0
        wny = 0.0
        wnz = 0.0
        has_wall = false

        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            sgn = Float64(cell_face_sign[idx])
            if tag == FACE_SOLID_WALL
                af = face_area[f]
                wnx += af * sgn * face_nx[f]
                wny += af * sgn * face_ny[f]
                wnz += af * sgn * face_nz[f]
                has_wall = true
            elseif tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr <= Int32(0) || nbr == i
                    continue
                end
                hj = h_target[nbr]
                if !isfinite(hj) || hj <= 0.0
                    continue
                end
                df = face_dist[f]
                af = face_area[f]
                if df <= 1.0e-30 || af <= 0.0
                    continue
                end
                w = af / df
                ratio = (hi - hj) / (hi + hj)
                dx_m += w * ratio * (sgn * df * face_nx[f])
                dy_m += w * ratio * (sgn * df * face_ny[f])
                dz_m += w * ratio * (sgn * df * face_nz[f])
                w_sum += w
            end
        end

        if w_sum <= 1.0e-30
            return (0.0, 0.0, 0.0)
        end
        scale = metric_weight / w_sum
        dx_m *= scale
        dy_m *= scale
        dz_m *= scale

        if has_wall
            wn_mag = sqrt(wnx * wnx + wny * wny + wnz * wnz)
            if wn_mag > 1.0e-30
                inv_wn = 1.0 / wn_mag
                wnx *= inv_wn
                wny *= inv_wn
                wnz *= inv_wn
                proj = dx_m * wnx + dy_m * wny + dz_m * wnz
                if proj > 0.0
                    dx_m -= proj * wnx
                    dy_m -= proj * wny
                    dz_m -= proj * wnz
                end
            end
        end

        return (dx_m, dy_m, dz_m)
    end
end

@inline function compute_cell_graph_radius(
    i::Int32,
    vol_i::Float64,
    cell_face_offsets,
    cell_face_ids,
    cell_face_sign,
    face_owner,
    face_neighbor,
    face_tag,
    face_dist,
)
    @inbounds begin
        s = cell_face_offsets[i]
        e = cell_face_offsets[i + Int32(1)] - Int32(1)
        r_max = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != i
                    rf = 0.5 * face_dist[f]
                    if rf > r_max
                        r_max = rf
                    end
                end
            end
        end
        return r_max > 0.0 ? r_max : cbrt(max(vol_i, 0.0))
    end
end

@kernel function compute_metric_lloyd_velocity_kernel!(
    ugen_x,
    ugen_y,
    ugen_z,
    @Const(ufluid_x),
    @Const(ufluid_y),
    @Const(ufluid_z),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(radius_ref),
    use_radius_sq::Bool,
    use_graph_radius::Bool,
    @Const(volume),
    @Const(shear_rate),
    has_shear::Bool,
    @Const(h_target),
    has_metric::Bool,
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
    @Const(face_dist),
    dt::Float64,
    beta_max::Float64,
    metric_weight::Float64,
    max_step_fraction::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        vi = volume[i]
        if vi <= 0.0
            ugen_x[i] = ufluid_x[i]
            ugen_y[i] = ufluid_y[i]
            ugen_z[i] = ufluid_z[i]
            return
        end

        beta_eff = beta_max
        if has_shear
            st = shear_rate[i] * dt
            beta_eff = beta_max / (1.0 + st * st)
        end

        dx_c = centroid_x[i] - gen_x[i]
        dy_c = centroid_y[i] - gen_y[i]
        dz_c = centroid_z[i] - gen_z[i]

        dx_m = 0.0
        dy_m = 0.0
        dz_m = 0.0
        if has_metric
            dx_m, dy_m, dz_m = compute_cell_metric_drift(
                i, h_target,
                cell_face_offsets, cell_face_ids, cell_face_sign,
                face_owner, face_neighbor, face_tag,
                face_area, face_nx, face_ny, face_nz, face_dist,
                metric_weight,
            )
        end

        dx = beta_eff * (dx_c + dx_m)
        dy = beta_eff * (dy_c + dy_m)
        dz = beta_eff * (dz_c + dz_m)

        r_cap = if use_graph_radius
            compute_cell_graph_radius(
                i, vi,
                cell_face_offsets, cell_face_ids, cell_face_sign,
                face_owner, face_neighbor, face_tag, face_dist,
            )
        elseif use_radius_sq
            sqrt(max(radius_ref[i], 0.0))
        else
            radius_ref[i]
        end

        step_sq = dx * dx + dy * dy + dz * dz
        max_step = max_step_fraction * r_cap
        if max_step > 0.0 && step_sq > max_step * max_step
            scale = max_step / sqrt(step_sq)
            dx *= scale
            dy *= scale
            dz *= scale
        end

        inv_dt = 1.0 / dt
        ugen_x[i] = ufluid_x[i] + dx * inv_dt
        ugen_y[i] = ufluid_y[i] + dy * inv_dt
        ugen_z[i] = ufluid_z[i] + dz * inv_dt
    end
end

"""
    compute_lloyd_velocity!(ugen_x, ugen_y, ugen_z, ufluid_x, ufluid_y, ufluid_z, gen_x, gen_y, gen_z, metrics, dt; beta_max=0.5, max_step_fraction=0.5, shear_rate=nothing, graph=nothing, face_dist=nothing, h_target=nothing, metric_weight=0.5)

Compute bounded quasi-Lagrangian generator velocities
`u_gen = u_fluid + beta_i * (x_cent - x_gen + dx_metric) / dt` on-device. When
`shear_rate` is provided, `beta_i` is smoothly shear-damped as
`beta_max / (1 + (shear*dt)^2)`. When `graph`, `face_dist`, and `h_target` are
provided, adds a scale-invariant metric-weighted CVT drift biasing generators
smoothly toward finer `h_target`, clamped to `max_step_fraction * R_max`.
"""
function compute_lloyd_velocity!(
    ugen_x::AbstractVector{Float64},
    ugen_y::AbstractVector{Float64},
    ugen_z::AbstractVector{Float64},
    ufluid_x::AbstractVector{Float64},
    ufluid_y::AbstractVector{Float64},
    ufluid_z::AbstractVector{Float64},
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    metrics::PolyhedronMetrics,
    dt::Float64;
    beta_max::Float64 = 0.5,
    max_step_fraction::Float64 = 0.5,
    shear_rate::Union{Nothing, AbstractVector{Float64}} = nothing,
    graph::Union{Nothing, FaceGraph} = nothing,
    face_dist::Union{Nothing, AbstractVector{Float64}} = nothing,
    h_target::Union{Nothing, AbstractVector{Float64}} = nothing,
    metric_weight::Float64 = 0.5,
)
    dt > 0.0 || error("dt must be strictly positive.")
    n_cells = Int(metrics.n_cells)
    n_cells == 0 && return nothing
    backend = KernelAbstractions.get_backend(ugen_x)
    has_shear = shear_rate !== nothing
    shear_arr = has_shear ? shear_rate : metrics.volume
    has_metric = (h_target !== nothing) && (graph !== nothing) && (face_dist !== nothing) && (metric_weight != 0.0)
    if !has_metric
        compute_lloyd_velocity_kernel!(backend)(
            ugen_x,
            ugen_y,
            ugen_z,
            ufluid_x,
            ufluid_y,
            ufluid_z,
            gen_x,
            gen_y,
            gen_z,
            metrics.centroid_x,
            metrics.centroid_y,
            metrics.centroid_z,
            metrics.max_radius_sq,
            metrics.volume,
            shear_arr,
            has_shear,
            dt,
            beta_max,
            max_step_fraction;
            ndrange = n_cells,
        )
        return nothing
    end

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
        metrics.centroid_x,
        metrics.centroid_y,
        metrics.centroid_z,
        metrics.max_radius_sq,
        true,
        false,
        metrics.volume,
        shear_arr,
        has_shear,
        h_target,
        true,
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
        face_dist,
        dt,
        beta_max,
        metric_weight,
        max_step_fraction;
        ndrange = n_cells,
    )
    return nothing
end

@kernel function metric_lloyd_relax_step_kernel!(
    gen_x,
    gen_y,
    gen_z,
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(max_radius_sq),
    @Const(volume),
    @Const(h_target),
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
    @Const(face_dist),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    beta::Float64,
    metric_weight::Float64,
    max_step_fraction::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        if volume[i] <= 0.0
            return
        end

        gx = gen_x[i]
        gy = gen_y[i]
        gz = gen_z[i]

        dx_m, dy_m, dz_m = compute_cell_metric_drift(
            i, h_target,
            cell_face_offsets, cell_face_ids, cell_face_sign,
            face_owner, face_neighbor, face_tag,
            face_area, face_nx, face_ny, face_nz, face_dist,
            metric_weight,
        )

        dx = beta * ((centroid_x[i] - gx) + dx_m)
        dy = beta * ((centroid_y[i] - gy) + dy_m)
        dz = beta * ((centroid_z[i] - gz) + dz_m)

        step_sq = dx * dx + dy * dy + dz * dz
        max_step = max_step_fraction * sqrt(max_radius_sq[i])
        if max_step > 0.0 && step_sq > max_step * max_step
            scale = max_step / sqrt(step_sq)
            dx *= scale
            dy *= scale
            dz *= scale
        end

        factor = 1.0
        for _ in Int32(1):Int32(8)
            nx = wrap_periodic_coord(gx + factor * dx, domain.xmin, domain.xmax, domain.periodic_x)
            ny = wrap_periodic_coord(gy + factor * dy, domain.ymin, domain.ymax, domain.periodic_y)
            nz = wrap_periodic_coord(gz + factor * dz, domain.zmin, domain.zmax, domain.periodic_z)
            if point_inside_domain_and_sdf(domain, sdf, nx, ny, nz)
                gen_x[i] = nx
                gen_y[i] = ny
                gen_z[i] = nz
                return
            end
            factor *= 0.5
        end
    end
end

@kernel function lloyd_relax_step_kernel!(
    gen_x,
    gen_y,
    gen_z,
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(max_radius_sq),
    @Const(volume),
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    beta::Float64,
    max_step_fraction::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        if volume[i] <= 0.0
            return
        end

        gx = gen_x[i]
        gy = gen_y[i]
        gz = gen_z[i]

        dx = beta * (centroid_x[i] - gx)
        dy = beta * (centroid_y[i] - gy)
        dz = beta * (centroid_z[i] - gz)

        step_sq = dx * dx + dy * dy + dz * dz
        max_step = max_step_fraction * sqrt(max_radius_sq[i])
        if max_step > 0.0 && step_sq > max_step * max_step
            scale = max_step / sqrt(step_sq)
            dx *= scale
            dy *= scale
            dz *= scale
        end

        factor = 1.0
        for _ in Int32(1):Int32(8)
            nx = wrap_periodic_coord(gx + factor * dx, domain.xmin, domain.xmax, domain.periodic_x)
            ny = wrap_periodic_coord(gy + factor * dy, domain.ymin, domain.ymax, domain.periodic_y)
            nz = wrap_periodic_coord(gz + factor * dz, domain.zmin, domain.zmax, domain.periodic_z)
            if point_inside_domain_and_sdf(domain, sdf, nx, ny, nz)
                gen_x[i] = nx
                gen_y[i] = ny
                gen_z[i] = nz
                return
            end
            factor *= 0.5
        end
    end
end

"""
    lloyd_relax_step!(gen_x, gen_y, gen_z, metrics, domain; sdf=EmptySDF(), beta=0.5, max_step_fraction=0.5, graph=nothing, face_dist=nothing, h_target=nothing, metric_weight=0.5)

Advance generators in-place toward their Voronoi cell centroids on-device,
optionally adding a metric-weighted drift toward finer `h_target` when `graph`,
`face_dist`, and `h_target` are supplied, wrapping periodic axes and
backtracking if a candidate step would exit `domain` or enter `phi_fluid <= 0`.
"""
function lloyd_relax_step!(
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    metrics::PolyhedronMetrics,
    domain::AbstractDomain;
    sdf::AbstractFluidSDF = EmptySDF(),
    beta::Float64 = 0.5,
    max_step_fraction::Float64 = 0.5,
    graph::Union{Nothing, FaceGraph} = nothing,
    face_dist::Union{Nothing, AbstractVector{Float64}} = nothing,
    h_target::Union{Nothing, AbstractVector{Float64}} = nothing,
    metric_weight::Float64 = 0.5,
)
    n_cells = Int(metrics.n_cells)
    n_cells == 0 && return nothing
    backend = KernelAbstractions.get_backend(gen_x)
    has_metric = (h_target !== nothing) && (graph !== nothing) && (face_dist !== nothing) && (metric_weight != 0.0)
    if !has_metric
        lloyd_relax_step_kernel!(backend)(
            gen_x,
            gen_y,
            gen_z,
            metrics.centroid_x,
            metrics.centroid_y,
            metrics.centroid_z,
            metrics.max_radius_sq,
            metrics.volume,
            domain,
            sdf,
            beta,
            max_step_fraction;
            ndrange = n_cells,
        )
        return nothing
    end

    metric_lloyd_relax_step_kernel!(backend)(
        gen_x,
        gen_y,
        gen_z,
        metrics.centroid_x,
        metrics.centroid_y,
        metrics.centroid_z,
        metrics.max_radius_sq,
        metrics.volume,
        h_target,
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
        face_dist,
        domain,
        sdf,
        beta,
        metric_weight,
        max_step_fraction;
        ndrange = n_cells,
    )
    return nothing
end
