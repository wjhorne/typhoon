"""
    AbstractSlopeLimiter

Abstract supertype for `isbits` GPU-callable slope limiters used during
polyhedral linear reconstruction.
"""
abstract type AbstractSlopeLimiter end

"""
    FirstOrderLimiter()

Disable linear reconstruction (`alpha = 0`), producing first-order piecewise-
constant cell states on faces.
"""
struct FirstOrderLimiter <: AbstractSlopeLimiter end

"""
    UnlimitedLimiter()

Use unlimited WLSQ linear reconstruction (`alpha = 1`), retaining only a
positivity guard on density and pressure.
"""
struct UnlimitedLimiter <: AbstractSlopeLimiter end

"""
    BarthJespersenLimiter()

Strict multi-dimensional Barth-Jespersen slope limiter enforcing cell-stencil
monotonicity across every face centroid of arbitrary 3D Voronoi polyhedra.
"""
struct BarthJespersenLimiter <: AbstractSlopeLimiter end

"""
    VenkatakrishnanLimiter(k=0.3)

Smooth differentiable Venkatakrishnan limiter with tunable threshold `k >= 0`
to reduce clipping at smooth extrema while controlling overshoots at shocks.
"""
struct VenkatakrishnanLimiter <: AbstractSlopeLimiter
    k::Float64
end
VenkatakrishnanLimiter() = VenkatakrishnanLimiter(0.3)

"""
    PrimitiveGradients{VF}

Structure-of-Arrays device container storing cell-centered 3D gradients of
`(rho, u, v, w, p, T)`.
"""
struct PrimitiveGradients{VF <: AbstractVector{Float64}}
    drho_dx::VF
    drho_dy::VF
    drho_dz::VF
    du_dx::VF
    du_dy::VF
    du_dz::VF
    dv_dx::VF
    dv_dy::VF
    dv_dz::VF
    dw_dx::VF
    dw_dy::VF
    dw_dz::VF
    dp_dx::VF
    dp_dy::VF
    dp_dz::VF
    dT_dx::VF
    dT_dy::VF
    dT_dz::VF
end

function PrimitiveGradients(backend, n_cells::Integer)
    nc = Int(n_cells)
    z = zeros_device(backend, Float64, nc)
    return PrimitiveGradients{typeof(z)}(
        z,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
    )
end

"""
    PrimitiveLimiters{VF}

Structure-of-Arrays device container storing scalar slope-limiter factors in
`[0, 1]` for `(rho, u, v, w, p)` per cell.
"""
struct PrimitiveLimiters{VF <: AbstractVector{Float64}}
    rho::VF
    u::VF
    v::VF
    w::VF
    p::VF
end

function PrimitiveLimiters(backend, n_cells::Integer)
    nc = Int(n_cells)
    z = zeros_device(backend, Float64, nc)
    return PrimitiveLimiters{typeof(z)}(
        z,
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
        zeros_device(backend, Float64, nc),
    )
end

@inline function invert_sym3x3_regularized(
    gxx::Float64,
    gxy::Float64,
    gxz::Float64,
    gyy::Float64,
    gyz::Float64,
    gzz::Float64,
)
    scale = (gxx + gyy + gzz) / 3.0
    if scale <= 1.0e-30
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    end

    c00 = gyy * gzz - gyz * gyz
    c01 = gxz * gyz - gxy * gzz
    c02 = gxy * gyz - gxz * gyy
    c11 = gxx * gzz - gxz * gxz
    c12 = gxy * gxz - gxx * gyz
    c22 = gxx * gyy - gxy * gxy
    det = gxx * c00 + gxy * c01 + gxz * c02

    if det <= 1.0e-10 * scale * scale * scale
        reg = 1.0e-9 * scale
        rxx = gxx + reg
        ryy = gyy + reg
        rzz = gzz + reg
        c00 = ryy * rzz - gyz * gyz
        c01 = gxz * gyz - gxy * rzz
        c02 = gxy * gyz - gxz * ryy
        c11 = rxx * rzz - gxz * gxz
        c12 = gxy * gxz - rxx * gyz
        c22 = rxx * ryy - gxy * gxy
        det = rxx * c00 + gxy * c01 + gxz * c02
        if abs(det) <= 1.0e-30
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        end
    end

    inv_det = 1.0 / det
    return (
        c00 * inv_det,
        c01 * inv_det,
        c02 * inv_det,
        c11 * inv_det,
        c12 * inv_det,
        c22 * inv_det,
    )
end

@inline function matvec_sym3x3(
    i00::Float64,
    i01::Float64,
    i02::Float64,
    i11::Float64,
    i12::Float64,
    i22::Float64,
    bx::Float64,
    by::Float64,
    bz::Float64,
)
    return (
        i00 * bx + i01 * by + i02 * bz,
        i01 * bx + i11 * by + i12 * bz,
        i02 * bx + i12 * by + i22 * bz,
    )
end

@kernel function compute_wlsq_gradients_kernel!(
    drho_dx,
    drho_dy,
    drho_dz,
    du_dx,
    du_dy,
    du_dz,
    dv_dx,
    dv_dy,
    dv_dz,
    dw_dx,
    dw_dy,
    dw_dz,
    dp_dx,
    dp_dy,
    dp_dz,
    dT_dx,
    dT_dy,
    dT_dz,
    @Const(rho),
    @Const(u),
    @Const(v),
    @Const(w),
    @Const(p),
    @Const(T),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_dist),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)

        rc = rho[c]
        uc = u[c]
        vc = v[c]
        wc = w[c]
        pc = p[c]
        Tc = T[c]

        gxx = 0.0; gxy = 0.0; gxz = 0.0
        gyy = 0.0; gyz = 0.0; gzz = 0.0

        brx = 0.0; bry = 0.0; brz = 0.0
        bux = 0.0; buy = 0.0; buz = 0.0
        bvx = 0.0; bvy = 0.0; bvz = 0.0
        bwx = 0.0; bwy = 0.0; bwz = 0.0
        bpx = 0.0; bpy = 0.0; bpz = 0.0
        bTx = 0.0; bTy = 0.0; bTz = 0.0

        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag != FACE_INTERIOR && tag != FACE_PERIODIC
                continue
            end
            o = face_owner[f]
            nb = face_neighbor[f]
            if nb <= Int32(0)
                continue
            end

            df = face_dist[f]
            dx_on = df * face_nx[f] + (centroid_x[nb] - gen_x[nb]) - (centroid_x[o] - gen_x[o])
            dy_on = df * face_ny[f] + (centroid_y[nb] - gen_y[nb]) - (centroid_y[o] - gen_y[o])
            dz_on = df * face_nz[f] + (centroid_z[nb] - gen_z[nb]) - (centroid_z[o] - gen_z[o])

            sgn = Float64(cell_face_sign[idx])
            j = cell_face_sign[idx] == Int8(1) ? nb : o
            dx = sgn * dx_on
            dy = sgn * dy_on
            dz = sgn * dz_on

            dist_sq = dx * dx + dy * dy + dz * dz
            if dist_sq <= 1.0e-30
                continue
            end
            wt = 1.0 / dist_sq

            gxx += wt * dx * dx
            gxy += wt * dx * dy
            gxz += wt * dx * dz
            gyy += wt * dy * dy
            gyz += wt * dy * dz
            gzz += wt * dz * dz

            dr = rho[j] - rc
            du = u[j] - uc
            dv = v[j] - vc
            dw = w[j] - wc
            dp = p[j] - pc
            dT = T[j] - Tc

            wx = wt * dx
            wy = wt * dy
            wz = wt * dz

            brx += wx * dr; bry += wy * dr; brz += wz * dr
            bux += wx * du; buy += wy * du; buz += wz * du
            bvx += wx * dv; bvy += wy * dv; bvz += wz * dv
            bwx += wx * dw; bwy += wy * dw; bwz += wz * dw
            bpx += wx * dp; bpy += wy * dp; bpz += wz * dp
            bTx += wx * dT; bTy += wy * dT; bTz += wz * dT
        end

        i00, i01, i02, i11, i12, i22 = invert_sym3x3_regularized(gxx, gxy, gxz, gyy, gyz, gzz)

        grx, gry, grz = matvec_sym3x3(i00, i01, i02, i11, i12, i22, brx, bry, brz)
        gux, guy, guz = matvec_sym3x3(i00, i01, i02, i11, i12, i22, bux, buy, buz)
        gvx, gvy, gvz = matvec_sym3x3(i00, i01, i02, i11, i12, i22, bvx, bvy, bvz)
        gwx, gwy, gwz = matvec_sym3x3(i00, i01, i02, i11, i12, i22, bwx, bwy, bwz)
        gpx, gpy, gpz = matvec_sym3x3(i00, i01, i02, i11, i12, i22, bpx, bpy, bpz)
        gTx, gTy, gTz = matvec_sym3x3(i00, i01, i02, i11, i12, i22, bTx, bTy, bTz)

        drho_dx[c] = grx; drho_dy[c] = gry; drho_dz[c] = grz
        du_dx[c] = gux;   du_dy[c] = guy;   du_dz[c] = guz
        dv_dx[c] = gvx;   dv_dy[c] = gvy;   dv_dz[c] = gvz
        dw_dx[c] = gwx;   dw_dy[c] = gwy;   dw_dz[c] = gwz
        dp_dx[c] = gpx;   dp_dy[c] = gpy;   dp_dz[c] = gpz
        dT_dx[c] = gTx;   dT_dy[c] = gTy;   dT_dz[c] = gTz
    end
end

"""
    compute_wlsq_gradients!(grads, prim, graph, gen_x, gen_y, gen_z, centroid_x, centroid_y, centroid_z, face_dist)

Compute exact inverse-distance-squared weighted least-squares (WLSQ) 3D
gradients of `(rho, u, v, w, p, T)` on-device over the Voronoi CSR face graph,
using exact minimum-image centroid displacements across periodic boundaries and
1-layer extruded periodic slabs.
"""
function compute_wlsq_gradients!(
    grads::PrimitiveGradients,
    prim::PrimitiveState,
    graph::FaceGraph,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    centroid_x::AbstractVector{Float64},
    centroid_y::AbstractVector{Float64},
    centroid_z::AbstractVector{Float64},
    face_dist::AbstractVector{Float64},
)
    n_cells = Int(graph.n_cells)
    n_cells == 0 && return grads
    backend = KernelAbstractions.get_backend(prim.rho)
    compute_wlsq_gradients_kernel!(backend)(
        grads.drho_dx, grads.drho_dy, grads.drho_dz,
        grads.du_dx, grads.du_dy, grads.du_dz,
        grads.dv_dx, grads.dv_dy, grads.dv_dz,
        grads.dw_dx, grads.dw_dy, grads.dw_dz,
        grads.dp_dx, grads.dp_dy, grads.dp_dz,
        grads.dT_dx, grads.dT_dy, grads.dT_dz,
        prim.rho, prim.u, prim.v, prim.w, prim.p, prim.T,
        gen_x, gen_y, gen_z,
        centroid_x, centroid_y, centroid_z,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.cell_face_sign,
        graph.face_owner,
        graph.face_neighbor,
        graph.face_tag,
        graph.face_nx,
        graph.face_ny,
        graph.face_nz,
        face_dist;
        ndrange = n_cells,
    )
    return grads
end

@inline function eval_face_limiter_factor(
    ::BarthJespersenLimiter,
    d1_max::Float64,
    d1_min::Float64,
    d2::Float64,
    eps_sq::Float64,
)
    if d2 > 1.0e-30
        return d1_max > 0.0 ? min(1.0, d1_max / d2) : 0.0
    elseif d2 < -1.0e-30
        return d1_min < 0.0 ? min(1.0, d1_min / d2) : 0.0
    else
        return 1.0
    end
end

@inline function eval_face_limiter_factor(
    ::VenkatakrishnanLimiter,
    d1_max::Float64,
    d1_min::Float64,
    d2::Float64,
    eps_sq::Float64,
)
    if d2 > 1.0e-30
        d1 = max(d1_max, 0.0)
        d1_sq = d1 * d1
        d2_sq = d2 * d2
        num = d1_sq + eps_sq + 2.0 * d2 * d1
        den = d1_sq + 2.0 * d2_sq + d1 * d2 + eps_sq
        return min(1.0, num / max(den, 1.0e-30))
    elseif d2 < -1.0e-30
        d1 = min(d1_min, 0.0)
        d1_sq = d1 * d1
        d2_sq = d2 * d2
        num = d1_sq + eps_sq + 2.0 * d2 * d1
        den = d1_sq + 2.0 * d2_sq + d1 * d2 + eps_sq
        return min(1.0, num / max(den, 1.0e-30))
    else
        return 1.0
    end
end

@inline function eval_face_limiter_factor(
    ::UnlimitedLimiter,
    d1_max::Float64,
    d1_min::Float64,
    d2::Float64,
    eps_sq::Float64,
)
    return 1.0
end

@inline function eval_face_limiter_factor(
    ::FirstOrderLimiter,
    d1_max::Float64,
    d1_min::Float64,
    d2::Float64,
    eps_sq::Float64,
)
    return 0.0
end

@inline function apply_positivity_guard(alpha::Float64, qc::Float64, d2::Float64)
    if d2 < -1.0e-30 && qc + alpha * d2 < 0.2 * qc
        return min(alpha, max(0.0, 0.8 * qc / (-d2)))
    end
    return alpha
end

@inline limiter_venk_k(lim::VenkatakrishnanLimiter) = lim.k
@inline limiter_venk_k(::AbstractSlopeLimiter) = 0.0

@kernel function compute_slope_limiters_kernel!(
    lim_rho,
    lim_u,
    lim_v,
    lim_w,
    lim_p,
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
    @Const(volume),
    @Const(gen_x),
    @Const(gen_y),
    @Const(gen_z),
    @Const(centroid_x),
    @Const(centroid_y),
    @Const(centroid_z),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_nx),
    @Const(face_ny),
    @Const(face_nz),
    @Const(face_cx),
    @Const(face_cy),
    @Const(face_cz),
    @Const(face_dist),
    limiter::AbstractSlopeLimiter,
)
    c = Int32(@index(Global))
    @inbounds begin
        if limiter isa FirstOrderLimiter
            lim_rho[c] = 0.0
            lim_u[c] = 0.0
            lim_v[c] = 0.0
            lim_w[c] = 0.0
            lim_p[c] = 0.0
            return
        end

        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)

        rc = rho[c]; rmin = rc; rmax = rc
        uc = u[c];   umin = uc; umax = uc
        vc = v[c];   vmin = vc; vmax = vc
        wc = w[c];   wmin = wc; wmax = wc
        pc = p[c];   pmin = pc; pmax = pc

        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag != FACE_INTERIOR && tag != FACE_PERIODIC
                continue
            end
            o = face_owner[f]
            nb = face_neighbor[f]
            if nb <= Int32(0)
                continue
            end
            j = cell_face_sign[idx] == Int8(1) ? nb : o
            rj = rho[j]; rmin = min(rmin, rj); rmax = max(rmax, rj)
            uj = u[j];   umin = min(umin, uj); umax = max(umax, uj)
            vj = v[j];   vmin = min(vmin, vj); vmax = max(vmax, vj)
            wj = w[j];   wmin = min(wmin, wj); wmax = max(wmax, wj)
            pj = p[j];   pmin = min(pmin, pj); pmax = max(pmax, pj)
        end

        k_venk = limiter_venk_k(limiter)
        h3 = max(volume[c], 1.0e-30)
        k3_h3 = k_venk * k_venk * k_venk * h3
        eps_r = k3_h3 * max(rc * rc, 1.0e-12)
        vel_scale_sq = max(c_sound[c] * c_sound[c], uc * uc + vc * vc + wc * wc, 1.0e-12)
        eps_v = k3_h3 * vel_scale_sq
        eps_p = k3_h3 * max(pc * pc, 1.0e-12)

        ar = 1.0
        au = 1.0
        av = 1.0
        aw = 1.0
        ap = 1.0

        grx = drho_dx[c]; gry = drho_dy[c]; grz = drho_dz[c]
        gux = du_dx[c];   guy = du_dy[c];   guz = du_dz[c]
        gvx = dv_dx[c];   gvy = dv_dy[c];   gvz = dv_dz[c]
        gwx = dw_dx[c];   gwy = dw_dy[c];   gwz = dw_dz[c]
        gpx = dp_dx[c];   gpy = dp_dy[c];   gpz = dp_dz[c]

        for idx in s:e
            f = cell_face_ids[idx]
            o = face_owner[f]
            nb = face_neighbor[f]
            rx = face_cx[f] - centroid_x[o]
            ry = face_cy[f] - centroid_y[o]
            rz = face_cz[f] - centroid_z[o]
            if cell_face_sign[idx] == Int8(-1) && nb > Int32(0)
                df = face_dist[f]
                dx_on = df * face_nx[f] + (centroid_x[nb] - gen_x[nb]) - (centroid_x[o] - gen_x[o])
                dy_on = df * face_ny[f] + (centroid_y[nb] - gen_y[nb]) - (centroid_y[o] - gen_y[o])
                dz_on = df * face_nz[f] + (centroid_z[nb] - gen_z[nb]) - (centroid_z[o] - gen_z[o])
                rx -= dx_on
                ry -= dy_on
                rz -= dz_on
            end

            d2r = grx * rx + gry * ry + grz * rz
            d2u = gux * rx + guy * ry + guz * rz
            d2v = gvx * rx + gvy * ry + gvz * rz
            d2w = gwx * rx + gwy * ry + gwz * rz
            d2p = gpx * rx + gpy * ry + gpz * rz

            ar = min(ar, eval_face_limiter_factor(limiter, rmax - rc, rmin - rc, d2r, eps_r))
            au = min(au, eval_face_limiter_factor(limiter, umax - uc, umin - uc, d2u, eps_v))
            av = min(av, eval_face_limiter_factor(limiter, vmax - vc, vmin - vc, d2v, eps_v))
            aw = min(aw, eval_face_limiter_factor(limiter, wmax - wc, wmin - wc, d2w, eps_v))
            ap = min(ap, eval_face_limiter_factor(limiter, pmax - pc, pmin - pc, d2p, eps_p))

            ar = apply_positivity_guard(ar, rc, d2r)
            ap = apply_positivity_guard(ap, pc, d2p)
        end

        lim_rho[c] = ar
        lim_u[c] = au
        lim_v[c] = av
        lim_w[c] = aw
        lim_p[c] = ap
    end
end

"""
    compute_slope_limiters!(lims, prim, grads, graph, volume, gen_x, gen_y, gen_z, centroid_x, centroid_y, centroid_z, face_dist, limiter)

Evaluate per-cell multi-dimensional slope limiters (`BarthJespersenLimiter`,
`VenkatakrishnanLimiter`, `UnlimitedLimiter`, or `FirstOrderLimiter`) across
every face centroid of each 3D polyhedron on-device, with strict density and
pressure positivity guards.
"""
function compute_slope_limiters!(
    lims::PrimitiveLimiters,
    prim::PrimitiveState,
    grads::PrimitiveGradients,
    graph::FaceGraph,
    volume::AbstractVector{Float64},
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    centroid_x::AbstractVector{Float64},
    centroid_y::AbstractVector{Float64},
    centroid_z::AbstractVector{Float64},
    face_dist::AbstractVector{Float64},
    limiter::AbstractSlopeLimiter,
)
    n_cells = Int(graph.n_cells)
    n_cells == 0 && return lims
    backend = KernelAbstractions.get_backend(prim.rho)
    compute_slope_limiters_kernel!(backend)(
        lims.rho, lims.u, lims.v, lims.w, lims.p,
        prim.rho, prim.u, prim.v, prim.w, prim.p, prim.c,
        grads.drho_dx, grads.drho_dy, grads.drho_dz,
        grads.du_dx, grads.du_dy, grads.du_dz,
        grads.dv_dx, grads.dv_dy, grads.dv_dz,
        grads.dw_dx, grads.dw_dy, grads.dw_dz,
        grads.dp_dx, grads.dp_dy, grads.dp_dz,
        volume,
        gen_x, gen_y, gen_z,
        centroid_x, centroid_y, centroid_z,
        graph.cell_face_offsets,
        graph.cell_face_ids,
        graph.cell_face_sign,
        graph.face_owner,
        graph.face_neighbor,
        graph.face_tag,
        graph.face_nx,
        graph.face_ny,
        graph.face_nz,
        graph.face_cx,
        graph.face_cy,
        graph.face_cz,
        face_dist,
        limiter;
        ndrange = n_cells,
    )
    return lims
end
