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

"""
    compute_lloyd_velocity!(ugen_x, ugen_y, ugen_z, ufluid_x, ufluid_y, ufluid_z, gen_x, gen_y, gen_z, metrics, dt; beta_max=0.5, max_step_fraction=0.5, shear_rate=nothing)

Compute bounded quasi-Lagrangian generator velocities
`u_gen = u_fluid + beta_i * (x_cent - x_gen) / dt` on-device. When `shear_rate`
is provided, `beta_i` is smoothly shear-damped as `beta_max / (1 + (shear*dt)^2)`,
and the regularization displacement is clamped to `max_step_fraction * R_max`.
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
)
    dt > 0.0 || error("dt must be strictly positive.")
    n_cells = Int(metrics.n_cells)
    n_cells == 0 && return nothing
    backend = KernelAbstractions.get_backend(ugen_x)
    has_shear = shear_rate !== nothing
    shear_arr = has_shear ? shear_rate : metrics.volume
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
    lloyd_relax_step!(gen_x, gen_y, gen_z, metrics, domain; sdf=EmptySDF(), beta=0.5, max_step_fraction=0.5)

Advance generators in-place toward their Voronoi cell centroids on-device,
wrapping periodic axes and backtracking if a candidate step would exit `domain`
or enter the solid region `phi_fluid <= 0`.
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
)
    n_cells = Int(metrics.n_cells)
    n_cells == 0 && return nothing
    backend = KernelAbstractions.get_backend(gen_x)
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
