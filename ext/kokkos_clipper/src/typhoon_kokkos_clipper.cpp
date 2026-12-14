#include "typhoon_kokkos_clipper.h"

#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr uint8_t FACE_INTERIOR = 0;
constexpr uint8_t FACE_SOLID_WALL = 1;
constexpr uint8_t FACE_PERIODIC = 2;
constexpr uint8_t FACE_OPEN = 3;

constexpr uint8_t LBVH_MASK_FLUID_OR_AMBIENT = 0x01;
constexpr uint8_t LBVH_MASK_WALL_GHOST = 0x02;

constexpr int32_t LBVH_STACK_CAP = 80;
constexpr int32_t FAST_PLANES_CAP = 40;
constexpr int32_t FAST_VERTICES_CAP = 64;
constexpr int32_t MAX_PLANES_CAP = 64;
constexpr int32_t MAX_VERTICES_CAP = 192;

constexpr int32_t STATUS_NEEDS_FULL_FALLBACK = 99;

constexpr int32_t SDF_KIND_PLANE = 1;
constexpr int32_t SDF_KIND_SPHERE = 2;
constexpr int32_t SDF_KIND_CYLINDER_DUCT = 3;
constexpr int32_t SDF_KIND_CYLINDER_OBSTACLE = 4;
constexpr int32_t SDF_KIND_CAPSULE = 5;
constexpr int32_t SDF_KIND_STADIUM = 6;
constexpr int32_t SDF_KIND_ROUNDED_PLATE = 7;

KOKKOS_INLINE_FUNCTION int32_t popcount64(uint64_t bits) {
#if defined(__CUDA_ARCH__)
    return __popcll(static_cast<unsigned long long>(bits));
#else
    return __builtin_popcountll(bits);
#endif
}

KOKKOS_INLINE_FUNCTION int32_t ctz64(uint64_t bits) {
#if defined(__CUDA_ARCH__)
    return __ffsll(static_cast<long long>(bits)) - 1;
#else
    return __builtin_ctzll(bits);
#endif
}

KOKKOS_INLINE_FUNCTION bool triangle_has_directed_edge(
    uint8_t p0,
    uint8_t p1,
    uint8_t p2,
    uint8_t a,
    uint8_t b
) {
    return (p0 == a && p1 == b) || (p1 == a && p2 == b) || (p2 == a && p0 == b);
}

KOKKOS_INLINE_FUNCTION double clamp_val(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

KOKKOS_INLINE_FUNCTION void quat_rotate_vec(
    double qw,
    double qx,
    double qy,
    double qz,
    double vx,
    double vy,
    double vz,
    double& rx,
    double& ry,
    double& rz
) {
    const double tx = 2.0 * (qy * vz - qz * vy);
    const double ty = 2.0 * (qz * vx - qx * vz);
    const double tz = 2.0 * (qx * vy - qy * vx);
    rx = vx + qw * tx + (qy * tz - qz * ty);
    ry = vy + qw * ty + (qz * tx - qx * tz);
    rz = vz + qw * tz + (qx * ty - qy * tx);
}

KOKKOS_INLINE_FUNCTION void eval_sdf_primitive_local(
    const TyphoonSDFPrimitive& prim,
    double x,
    double y,
    double z,
    double& phi,
    double& gx,
    double& gy,
    double& gz
) {
    switch (prim.kind) {
        case SDF_KIND_PLANE: {
            phi = -(prim.p0 * x + prim.p1 * y + prim.p2 * z + prim.p3);
            gx = -prim.p0;
            gy = -prim.p1;
            gz = -prim.p2;
            return;
        }
        case SDF_KIND_SPHERE: {
            const double dx = x - prim.p0;
            const double dy = y - prim.p1;
            const double dz = z - prim.p2;
            const double r = Kokkos::sqrt(dx * dx + dy * dy + dz * dz);
            if (r > 1.0e-15) {
                const double inv_r = 1.0 / r;
                phi = r - prim.p3;
                gx = dx * inv_r;
                gy = dy * inv_r;
                gz = dz * inv_r;
            } else {
                phi = -prim.p3;
                gx = 1.0;
                gy = 0.0;
                gz = 0.0;
            }
            return;
        }
        case SDF_KIND_CYLINDER_DUCT: {
            const double vx = x - prim.p0;
            const double vy = y - prim.p1;
            const double vz = z - prim.p2;
            const double proj = vx * prim.p3 + vy * prim.p4 + vz * prim.p5;
            const double px = vx - proj * prim.p3;
            const double py = vy - proj * prim.p4;
            const double pz = vz - proj * prim.p5;
            const double r = Kokkos::sqrt(px * px + py * py + pz * pz);
            if (r > 1.0e-15) {
                const double inv_r = 1.0 / r;
                phi = prim.p6 - r;
                gx = -px * inv_r;
                gy = -py * inv_r;
                gz = -pz * inv_r;
            } else {
                phi = prim.p6;
                gx = 0.0;
                gy = 0.0;
                gz = 0.0;
            }
            return;
        }
        case SDF_KIND_CYLINDER_OBSTACLE: {
            const double vx = x - prim.p0;
            const double vy = y - prim.p1;
            const double vz = z - prim.p2;
            const double proj = vx * prim.p3 + vy * prim.p4 + vz * prim.p5;
            const double px = vx - proj * prim.p3;
            const double py = vy - proj * prim.p4;
            const double pz = vz - proj * prim.p5;
            const double r = Kokkos::sqrt(px * px + py * py + pz * pz);
            if (r > 1.0e-15) {
                const double inv_r = 1.0 / r;
                phi = r - prim.p6;
                gx = px * inv_r;
                gy = py * inv_r;
                gz = pz * inv_r;
            } else {
                phi = -prim.p6;
                gx = 1.0;
                gy = 0.0;
                gz = 0.0;
            }
            return;
        }
        case SDF_KIND_CAPSULE: {
            const double px = clamp_val(x, -prim.p0, prim.p0);
            const double dx = x - px;
            const double r = Kokkos::sqrt(dx * dx + y * y + z * z);
            if (r > 1.0e-15) {
                const double inv_r = 1.0 / r;
                phi = r - prim.p1;
                gx = dx * inv_r;
                gy = y * inv_r;
                gz = z * inv_r;
            } else {
                phi = -prim.p1;
                gx = 0.0;
                gy = 1.0;
                gz = 0.0;
            }
            return;
        }
        case SDF_KIND_STADIUM: {
            const double px = clamp_val(x, -prim.p0, prim.p0);
            const double dx = x - px;
            const double r = Kokkos::sqrt(dx * dx + y * y);
            if (r > 1.0e-15) {
                const double inv_r = 1.0 / r;
                phi = r - prim.p1;
                gx = dx * inv_r;
                gy = y * inv_r;
                gz = 0.0;
            } else {
                phi = -prim.p1;
                gx = 0.0;
                gy = 1.0;
                gz = 0.0;
            }
            return;
        }
        case SDF_KIND_ROUNDED_PLATE: {
            const double dx = x - clamp_val(x, -prim.p0, prim.p0);
            const double dy = y - clamp_val(y, -prim.p1, prim.p1);
            const double r = Kokkos::sqrt(dx * dx + dy * dy + z * z);
            if (r > 1.0e-15) {
                const double inv_r = 1.0 / r;
                phi = r - prim.p2;
                gx = dx * inv_r;
                gy = dy * inv_r;
                gz = z * inv_r;
            } else {
                phi = -prim.p2;
                gx = 0.0;
                gy = 0.0;
                gz = 1.0;
            }
            return;
        }
        default: {
            phi = std::numeric_limits<double>::infinity();
            gx = 0.0;
            gy = 0.0;
            gz = 0.0;
            return;
        }
    }
}

KOKKOS_INLINE_FUNCTION void eval_sdf_primitive(
    const TyphoonSDFPrimitive& prim,
    double x,
    double y,
    double z,
    double& phi,
    double& gx,
    double& gy,
    double& gz
) {
    if (prim.has_xform == 0) {
        eval_sdf_primitive_local(prim, x, y, z, phi, gx, gy, gz);
        return;
    }
    double lx, ly, lz;
    quat_rotate_vec(prim.qw, -prim.qx, -prim.qy, -prim.qz, x - prim.tx, y - prim.ty, z - prim.tz, lx, ly, lz);
    double lgx, lgy, lgz;
    eval_sdf_primitive_local(prim, lx, ly, lz, phi, lgx, lgy, lgz);
    quat_rotate_vec(prim.qw, prim.qx, prim.qy, prim.qz, lgx, lgy, lgz, gx, gy, gz);
}

KOKKOS_INLINE_FUNCTION double mirror_cutoff_primitive(const TyphoonSDFPrimitive& prim, double band) {
    switch (prim.kind) {
        case SDF_KIND_SPHERE:
            return band < 0.75 * prim.p3 ? band : 0.75 * prim.p3;
        case SDF_KIND_CYLINDER_DUCT:
            return band < 0.95 * prim.p6 ? band : 0.95 * prim.p6;
        case SDF_KIND_CYLINDER_OBSTACLE:
            return band < 0.75 * prim.p6 ? band : 0.75 * prim.p6;
        case SDF_KIND_CAPSULE:
        case SDF_KIND_STADIUM:
            return band < 0.75 * prim.p1 ? band : 0.75 * prim.p1;
        case SDF_KIND_ROUNDED_PLATE:
            return band < 0.75 * prim.p2 ? band : 0.75 * prim.p2;
        default:
            return 0.0;
    }
}

KOKKOS_INLINE_FUNCTION double eval_full_sdf_phi(
    const TyphoonDomainDesc& domain,
    double x,
    double y,
    double z
) {
    double best_phi = std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < domain.n_sdf_prims; ++i) {
        double phi, gx, gy, gz;
        eval_sdf_primitive(domain.sdf_prims[i], x, y, z, phi, gx, gy, gz);
        if (phi < best_phi) {
            best_phi = phi;
        }
    }
    return best_phi;
}

KOKKOS_INLINE_FUNCTION bool point_inside_domain_and_sdf(
    const TyphoonDomainDesc& domain,
    double x,
    double y,
    double z
) {
    if (!domain.unbounded_x && !domain.periodic_x && (x <= domain.xmin || x >= domain.xmax)) {
        return false;
    }
    if (!domain.unbounded_y && !domain.periodic_y && (y <= domain.ymin || y >= domain.ymax)) {
        return false;
    }
    if (!domain.unbounded_z && !domain.periodic_z && (z <= domain.zmin || z >= domain.zmax)) {
        return false;
    }
    for (int32_t i = 0; i < domain.n_extra_portals; ++i) {
        const TyphoonPortalPlane& p = domain.extra_portals[i];
        if (p.nx * x + p.ny * y + p.nz * z + p.d >= 0.0) {
            return false;
        }
    }
    if (domain.n_sdf_prims == 0) {
        return true;
    }
    return eval_full_sdf_phi(domain, x, y, z) > 0.0;
}

KOKKOS_INLINE_FUNCTION bool intersect_three_planes(
    double n1x, double n1y, double n1z, double d1,
    double n2x, double n2y, double n2z, double d2,
    double n3x, double n3y, double n3z, double d3,
    double& vx, double& vy, double& vz
) {
    const double c23x = n2y * n3z - n2z * n3y;
    const double c23y = n2z * n3x - n2x * n3z;
    const double c23z = n2x * n3y - n2y * n3x;

    const double det = n1x * c23x + n1y * c23y + n1z * c23z;
    if (Kokkos::fabs(det) <= 1.0e-11) {
        vx = 0.0;
        vy = 0.0;
        vz = 0.0;
        return false;
    }

    const double c31x = n3y * n1z - n3z * n1y;
    const double c31y = n3z * n1x - n3x * n1z;
    const double c31z = n3x * n1y - n3y * n1x;

    const double c12x = n1y * n2z - n1z * n2y;
    const double c12y = n1z * n2x - n1x * n2z;
    const double c12z = n1x * n2y - n1y * n2x;

    const double inv_det = -1.0 / det;
    vx = (d1 * c23x + d2 * c31x + d3 * c12x) * inv_det;
    vy = (d1 * c23y + d2 * c31y + d3 * c12y) * inv_det;
    vz = (d1 * c23z + d2 * c31z + d3 * c12z) * inv_det;

    const double r1 = Kokkos::fma(n1x, vx, Kokkos::fma(n1y, vy, Kokkos::fma(n1z, vz, d1)));
    const double r2 = Kokkos::fma(n2x, vx, Kokkos::fma(n2y, vy, Kokkos::fma(n2z, vz, d2)));
    const double r3 = Kokkos::fma(n3x, vx, Kokkos::fma(n3y, vy, Kokkos::fma(n3z, vz, d3)));

    vx += (r1 * c23x + r2 * c31x + r3 * c12x) * inv_det;
    vy += (r1 * c23y + r2 * c31y + r3 * c12y) * inv_det;
    vz += (r1 * c23z + r2 * c31z + r3 * c12z) * inv_det;
    return true;
}

KOKKOS_INLINE_FUNCTION bool is_lexicographically_positive_normal(double nx, double ny, double nz) {
    if (nx > 1.0e-12) {
        return true;
    }
    if (nx < -1.0e-12) {
        return false;
    }
    if (ny > 1.0e-12) {
        return true;
    }
    if (ny < -1.0e-12) {
        return false;
    }
    return nz > 0.0;
}

KOKKOS_INLINE_FUNCTION bool is_canonical_owned_face(
    int32_t cell_idx_1based,
    int32_t nbr_1based,
    uint8_t tag,
    double nx,
    double ny,
    double nz
) {
    if (tag == FACE_SOLID_WALL || tag == FACE_OPEN) {
        return true;
    }
    if (tag == FACE_INTERIOR) {
        return cell_idx_1based < nbr_1based;
    }
    if (tag == FACE_PERIODIC) {
        if (cell_idx_1based < nbr_1based) {
            return true;
        }
        if (cell_idx_1based > nbr_1based) {
            return false;
        }
        return is_lexicographically_positive_normal(nx, ny, nz);
    }
    return false;
}

KOKKOS_INLINE_FUNCTION double axis_dist_d(double q, double lo, double hi) {
    return q < lo ? (lo - q) : (q > hi ? (q - hi) : 0.0);
}

KOKKOS_INLINE_FUNCTION double aabb_min_dist_sq(
    double qx, double qy, double qz,
    double xmin, double xmax,
    double ymin, double ymax,
    double zmin, double zmax
) {
    const double dx = axis_dist_d(qx, xmin, xmax);
    const double dy = axis_dist_d(qy, ymin, ymax);
    const double dz = axis_dist_d(qz, zmin, zmax);
    return dx * dx + dy * dy + dz * dz;
}

template <int32_t MaxP, int32_t MaxV>
struct LocalPolyhedron {
    double pnx[MaxP];
    double pny[MaxP];
    double pnz[MaxP];
    double pd[MaxP];
    int32_t pnbr[MaxP];
    uint8_t ptag[MaxP];

    double vx[MaxV];
    double vy[MaxV];
    double vz[MaxV];
    uint8_t vp0[MaxV];
    uint8_t vp1[MaxV];
    uint8_t vp2[MaxV];

    int32_t n_planes;
    int32_t n_vertices;
    double cell_scale;
    double rmax_sq;
    bool is_empty;

    KOKKOS_INLINE_FUNCTION void init_box_bounds(
        double lo_x, double hi_x,
        double lo_y, double hi_y,
        double lo_z, double hi_z,
        uint8_t tag_xmin, uint8_t tag_xmax,
        uint8_t tag_ymin, uint8_t tag_ymax,
        uint8_t tag_zmin, uint8_t tag_zmax,
        int32_t nbr_x, int32_t nbr_y, int32_t nbr_z
    ) {
        pnx[0] = -1.0; pny[0] =  0.0; pnz[0] =  0.0; pd[0] =  lo_x; pnbr[0] = nbr_x; ptag[0] = tag_xmin;
        pnx[1] =  1.0; pny[1] =  0.0; pnz[1] =  0.0; pd[1] = -hi_x; pnbr[1] = nbr_x; ptag[1] = tag_xmax;
        pnx[2] =  0.0; pny[2] = -1.0; pnz[2] =  0.0; pd[2] =  lo_y; pnbr[2] = nbr_y; ptag[2] = tag_ymin;
        pnx[3] =  0.0; pny[3] =  1.0; pnz[3] =  0.0; pd[3] = -hi_y; pnbr[3] = nbr_y; ptag[3] = tag_ymax;
        pnx[4] =  0.0; pny[4] =  0.0; pnz[4] = -1.0; pd[4] =  lo_z; pnbr[4] = nbr_z; ptag[4] = tag_zmin;
        pnx[5] =  0.0; pny[5] =  0.0; pnz[5] =  1.0; pd[5] = -hi_z; pnbr[5] = nbr_z; ptag[5] = tag_zmax;
        n_planes = 6;

        vx[0] = lo_x; vy[0] = lo_y; vz[0] = lo_z; vp0[0] = 0; vp1[0] = 4; vp2[0] = 2;
        vx[1] = hi_x; vy[1] = lo_y; vz[1] = lo_z; vp0[1] = 1; vp1[1] = 2; vp2[1] = 4;
        vx[2] = hi_x; vy[2] = hi_y; vz[2] = lo_z; vp0[2] = 1; vp1[2] = 4; vp2[2] = 3;
        vx[3] = lo_x; vy[3] = hi_y; vz[3] = lo_z; vp0[3] = 0; vp1[3] = 3; vp2[3] = 4;
        vx[4] = lo_x; vy[4] = lo_y; vz[4] = hi_z; vp0[4] = 5; vp1[4] = 0; vp2[4] = 2;
        vx[5] = hi_x; vy[5] = lo_y; vz[5] = hi_z; vp0[5] = 5; vp1[5] = 2; vp2[5] = 1;
        vx[6] = hi_x; vy[6] = hi_y; vz[6] = hi_z; vp0[6] = 5; vp1[6] = 1; vp2[6] = 3;
        vx[7] = lo_x; vy[7] = hi_y; vz[7] = hi_z; vp0[7] = 5; vp1[7] = 3; vp2[7] = 0;
        n_vertices = 8;

        const double ex = hi_x - lo_x;
        const double ey = hi_y - lo_y;
        const double ez = hi_z - lo_z;
        cell_scale = ex > ey ? (ex > ez ? ex : ez) : (ey > ez ? ey : ez);
        is_empty = false;

        const double mx = Kokkos::fabs(lo_x) > Kokkos::fabs(hi_x) ? lo_x : hi_x;
        const double my = Kokkos::fabs(lo_y) > Kokkos::fabs(hi_y) ? lo_y : hi_y;
        const double mz = Kokkos::fabs(lo_z) > Kokkos::fabs(hi_z) ? lo_z : hi_z;
        rmax_sq = mx * mx + my * my + mz * mz;
    }

    KOKKOS_INLINE_FUNCTION void compact_unused_planes() {
        uint64_t used_mask = 0;
        for (int32_t v = 0; v < n_vertices; ++v) {
            used_mask |= (uint64_t(1) << vp0[v]);
            used_mask |= (uint64_t(1) << vp1[v]);
            used_mask |= (uint64_t(1) << vp2[v]);
        }

        int32_t new_count = 0;
        for (int32_t p = 0; p < n_planes; ++p) {
            if (((used_mask >> p) & uint64_t(1)) != 0) {
                if (new_count != p) {
                    pnx[new_count] = pnx[p];
                    pny[new_count] = pny[p];
                    pnz[new_count] = pnz[p];
                    pd[new_count] = pd[p];
                    pnbr[new_count] = pnbr[p];
                    ptag[new_count] = ptag[p];
                }
                ++new_count;
            }
        }

        if (new_count < n_planes) {
            for (int32_t v = 0; v < n_vertices; ++v) {
                const uint8_t a = vp0[v];
                const uint8_t b = vp1[v];
                const uint8_t c = vp2[v];
                vp0[v] = static_cast<uint8_t>(popcount64(used_mask & ((uint64_t(1) << a) - uint64_t(1))));
                vp1[v] = static_cast<uint8_t>(popcount64(used_mask & ((uint64_t(1) << b) - uint64_t(1))));
                vp2[v] = static_cast<uint8_t>(popcount64(used_mask & ((uint64_t(1) << c) - uint64_t(1))));
            }
            n_planes = new_count;
        }
    }

    KOKKOS_INLINE_FUNCTION int32_t clip_halfspace(
        double nx_in,
        double ny_in,
        double nz_in,
        double d_in,
        int32_t neighbor_id,
        uint8_t tag,
        int32_t max_planes,
        int32_t max_vertices
    ) {
        if (is_empty) {
            return 0;
        }

        const int32_t eff_max_p = max_planes < MaxP ? max_planes : MaxP;
        const int32_t eff_max_v = max_vertices < MaxV ? max_vertices : MaxV;
        const int32_t nv = n_vertices;

        if constexpr (MaxV <= 64) {
            uint64_t cand = 0;
            for (int32_t v = 0; v < nv; ++v) {
                if (nx_in * vx[v] + ny_in * vy[v] + nz_in * vz[v] + d_in > 0.0) {
                    cand |= (uint64_t(1) << v);
                }
            }
            if (cand == 0) {
                return 0;
            }

            const double inv_norm = 1.0 / Kokkos::sqrt(nx_in * nx_in + ny_in * ny_in + nz_in * nz_in);
            const double nx = nx_in * inv_norm;
            const double ny = ny_in * inv_norm;
            const double nz = nz_in * inv_norm;
            const double d = d_in * inv_norm;
            const double tol = 1.0e-12 * cell_scale;

            uint64_t clipped = 0;
            int32_t n_clipped = 0;
            uint64_t tmp = cand;
            while (tmp != 0) {
                const int32_t v = ctz64(tmp);
                tmp &= (tmp - uint64_t(1));
                if (nx * vx[v] + ny * vy[v] + nz * vz[v] + d > tol) {
                    clipped |= (uint64_t(1) << v);
                    ++n_clipped;
                }
            }
            if (n_clipped == 0) {
                return 0;
            }
            if (n_clipped == nv) {
                is_empty = true;
                n_vertices = 0;
                rmax_sq = 0.0;
                return 0;
            }
            if (n_planes >= eff_max_p) {
                compact_unused_planes();
                if (n_planes >= eff_max_p) {
                    return 1;
                }
            }

            const uint8_t new_plane = static_cast<uint8_t>(n_planes);
            pnx[new_plane] = nx;
            pny[new_plane] = ny;
            pnz[new_plane] = nz;
            pd[new_plane] = d;
            pnbr[new_plane] = neighbor_id;
            ptag[new_plane] = tag;
            n_planes = static_cast<int32_t>(new_plane) + 1;

            const uint64_t valid_mask = nv >= 64 ? ~uint64_t(0) : ((uint64_t(1) << nv) - uint64_t(1));
            const uint64_t kept = (~clipped) & valid_mask;
            const bool scan_clipped = (n_clipped <= (nv - n_clipped));
            int32_t append_count = 0;

            uint64_t cbits = clipped;
            while (cbits != 0) {
                const int32_t v = ctz64(cbits);
                cbits &= (cbits - uint64_t(1));

                const uint8_t p0 = vp0[v];
                const uint8_t p1 = vp1[v];
                const uint8_t p2 = vp2[v];
                const double vcx = vx[v];
                const double vcy = vy[v];
                const double vcz = vz[v];
                const double sc = nx * vcx + ny * vcy + nz * vcz + d;

                for (int32_t edge_slot = 0; edge_slot < 3; ++edge_slot) {
                    const uint8_t ea = edge_slot == 0 ? p0 : (edge_slot == 1 ? p1 : p2);
                    const uint8_t eb = edge_slot == 0 ? p1 : (edge_slot == 1 ? p2 : p0);

                    int32_t kept_twin = -1;
                    bool has_boundary = false;

                    if (scan_clipped) {
                        bool twin_clipped = false;
                        uint64_t mb = clipped & ~(uint64_t(1) << v);
                        while (mb != 0) {
                            const int32_t c = ctz64(mb);
                            mb &= (mb - uint64_t(1));
                            if (triangle_has_directed_edge(vp0[c], vp1[c], vp2[c], eb, ea)) {
                                twin_clipped = true;
                                break;
                            }
                        }
                        has_boundary = !twin_clipped;
                    } else {
                        uint64_t kb = kept;
                        while (kb != 0) {
                            const int32_t k = ctz64(kb);
                            kb &= (kb - uint64_t(1));
                            if (triangle_has_directed_edge(vp0[k], vp1[k], vp2[k], eb, ea)) {
                                kept_twin = k;
                                break;
                            }
                        }
                        has_boundary = (kept_twin >= 0);
                    }

                    if (!has_boundary) {
                        continue;
                    }

                    const int32_t slot = nv + append_count;
                    if (slot >= eff_max_v) {
                        return 2;
                    }
                    ++append_count;

                    double ix, iy, iz;
                    const bool ok = intersect_three_planes(
                        pnx[ea], pny[ea], pnz[ea], pd[ea],
                        pnx[eb], pny[eb], pnz[eb], pd[eb],
                        nx, ny, nz, d,
                        ix, iy, iz
                    );

                    if (!ok) {
                        if (kept_twin < 0) {
                            uint64_t kb = kept;
                            while (kb != 0) {
                                const int32_t k = ctz64(kb);
                                kb &= (kb - uint64_t(1));
                                if (triangle_has_directed_edge(vp0[k], vp1[k], vp2[k], eb, ea)) {
                                    kept_twin = k;
                                    break;
                                }
                            }
                        }
                        if (kept_twin >= 0) {
                            const double vkx = vx[kept_twin];
                            const double vky = vy[kept_twin];
                            const double vkz = vz[kept_twin];
                            const double sk = nx * vkx + ny * vky + nz * vkz + d;
                            const double denom = sc - sk;
                            const double alpha = denom > 0.0 ? clamp_val(-sk / denom, 0.0, 1.0) : 0.0;
                            ix = vkx + alpha * (vcx - vkx);
                            iy = vky + alpha * (vcy - vky);
                            iz = vkz + alpha * (vcz - vkz);
                        } else {
                            --append_count;
                            continue;
                        }
                    }

                    vx[slot] = ix;
                    vy[slot] = iy;
                    vz[slot] = iz;
                    vp0[slot] = ea;
                    vp1[slot] = eb;
                    vp2[slot] = new_plane;
                }
            }

            int32_t write_idx = 0;
            double new_rmax_sq = 0.0;
            uint64_t kb = kept;
            while (kb != 0) {
                const int32_t v = ctz64(kb);
                kb &= (kb - uint64_t(1));
                const double xk = vx[v];
                const double yk = vy[v];
                const double zk = vz[v];
                if (write_idx != v) {
                    vx[write_idx] = xk;
                    vy[write_idx] = yk;
                    vz[write_idx] = zk;
                    vp0[write_idx] = vp0[v];
                    vp1[write_idx] = vp1[v];
                    vp2[write_idx] = vp2[v];
                }
                const double r2 = xk * xk + yk * yk + zk * zk;
                if (r2 > new_rmax_sq) {
                    new_rmax_sq = r2;
                }
                ++write_idx;
            }

            for (int32_t idx = 0; idx < append_count; ++idx) {
                const int32_t src = nv + idx;
                const double xa = vx[src];
                const double ya = vy[src];
                const double za = vz[src];
                vx[write_idx] = xa;
                vy[write_idx] = ya;
                vz[write_idx] = za;
                vp0[write_idx] = vp0[src];
                vp1[write_idx] = vp1[src];
                vp2[write_idx] = vp2[src];
                const double r2 = xa * xa + ya * ya + za * za;
                if (r2 > new_rmax_sq) {
                    new_rmax_sq = r2;
                }
                ++write_idx;
            }

            n_vertices = write_idx;
            if (write_idx < 4) {
                is_empty = true;
                n_vertices = 0;
                rmax_sq = 0.0;
            } else {
                rmax_sq = new_rmax_sq;
                const double cur_r = Kokkos::sqrt(new_rmax_sq);
                const double floor_s = 1.0e-12 * cell_scale;
                cell_scale = cur_r > floor_s ? cur_r : floor_s;
            }
            return 0;
        } else {
            uint64_t p0_m = 0, p1_m = 0, p2_m = 0;
            for (int32_t v = 0; v < nv; ++v) {
                if (nx_in * vx[v] + ny_in * vy[v] + nz_in * vz[v] + d_in > 0.0) {
                    if (v < 64) {
                        p0_m |= (uint64_t(1) << v);
                    } else if (v < 128) {
                        p1_m |= (uint64_t(1) << (v - 64));
                    } else {
                        p2_m |= (uint64_t(1) << (v - 128));
                    }
                }
            }
            if ((p0_m | p1_m | p2_m) == 0) {
                return 0;
            }

            const double inv_norm = 1.0 / Kokkos::sqrt(nx_in * nx_in + ny_in * ny_in + nz_in * nz_in);
            const double nx = nx_in * inv_norm;
            const double ny = ny_in * inv_norm;
            const double nz = nz_in * inv_norm;
            const double d = d_in * inv_norm;
            const double tol = 1.0e-12 * cell_scale;

            uint64_t c0 = 0, c1 = 0, c2 = 0;
            int32_t n_clipped = 0;
            for (int32_t w = 0; w < 3; ++w) {
                uint64_t tmp = (w == 0) ? p0_m : ((w == 1) ? p1_m : p2_m);
                while (tmp != 0) {
                    const int32_t bit = ctz64(tmp);
                    tmp &= (tmp - uint64_t(1));
                    const int32_t v = (w << 6) + bit;
                    if (nx * vx[v] + ny * vy[v] + nz * vz[v] + d > tol) {
                        if (w == 0) {
                            c0 |= (uint64_t(1) << bit);
                        } else if (w == 1) {
                            c1 |= (uint64_t(1) << bit);
                        } else {
                            c2 |= (uint64_t(1) << bit);
                        }
                        ++n_clipped;
                    }
                }
            }
            if (n_clipped == 0) {
                return 0;
            }
            if (n_clipped == nv) {
                is_empty = true;
                n_vertices = 0;
                rmax_sq = 0.0;
                return 0;
            }
            if (n_planes >= eff_max_p) {
                compact_unused_planes();
                if (n_planes >= eff_max_p) {
                    return 1;
                }
            }

            const uint8_t new_plane = static_cast<uint8_t>(n_planes);
            pnx[new_plane] = nx;
            pny[new_plane] = ny;
            pnz[new_plane] = nz;
            pd[new_plane] = d;
            pnbr[new_plane] = neighbor_id;
            ptag[new_plane] = tag;
            n_planes = static_cast<int32_t>(new_plane) + 1;

            const uint64_t m0 = nv >= 64 ? ~uint64_t(0) : ((uint64_t(1) << nv) - uint64_t(1));
            const uint64_t m1 = nv >= 128 ? ~uint64_t(0) : (nv > 64 ? ((uint64_t(1) << (nv - 64)) - uint64_t(1)) : uint64_t(0));
            const uint64_t m2 = nv >= 192 ? ~uint64_t(0) : (nv > 128 ? ((uint64_t(1) << (nv - 128)) - uint64_t(1)) : uint64_t(0));
            const uint64_t k0 = (~c0) & m0;
            const uint64_t k1 = (~c1) & m1;
            const uint64_t k2 = (~c2) & m2;

            const bool scan_clipped = (n_clipped <= (nv - n_clipped));
            int32_t append_count = 0;

            for (int32_t w = 0; w < 3; ++w) {
                uint64_t cbits = (w == 0) ? c0 : ((w == 1) ? c1 : c2);
                while (cbits != 0) {
                    const int32_t v = (w << 6) + ctz64(cbits);
                    cbits &= (cbits - uint64_t(1));

                    const uint8_t p0 = vp0[v];
                    const uint8_t p1 = vp1[v];
                    const uint8_t p2 = vp2[v];
                    const double vcx = vx[v];
                    const double vcy = vy[v];
                    const double vcz = vz[v];
                    const double sc = nx * vcx + ny * vcy + nz * vcz + d;

                    for (int32_t edge_slot = 0; edge_slot < 3; ++edge_slot) {
                        const uint8_t ea = edge_slot == 0 ? p0 : (edge_slot == 1 ? p1 : p2);
                        const uint8_t eb = edge_slot == 0 ? p1 : (edge_slot == 1 ? p2 : p0);

                        int32_t kept_twin = -1;
                        bool has_boundary = false;

                        if (scan_clipped) {
                            bool twin_clipped = false;
                            for (int32_t cw = 0; cw < 3 && !twin_clipped; ++cw) {
                                uint64_t mb = (cw == 0) ? c0 : ((cw == 1) ? c1 : c2);
                                while (mb != 0) {
                                    const int32_t c = (cw << 6) + ctz64(mb);
                                    mb &= (mb - uint64_t(1));
                                    if (c != v && triangle_has_directed_edge(vp0[c], vp1[c], vp2[c], eb, ea)) {
                                        twin_clipped = true;
                                        break;
                                    }
                                }
                            }
                            has_boundary = !twin_clipped;
                        } else {
                            for (int32_t kw = 0; kw < 3 && kept_twin < 0; ++kw) {
                                uint64_t kb = (kw == 0) ? k0 : ((kw == 1) ? k1 : k2);
                                while (kb != 0) {
                                    const int32_t k = (kw << 6) + ctz64(kb);
                                    kb &= (kb - uint64_t(1));
                                    if (triangle_has_directed_edge(vp0[k], vp1[k], vp2[k], eb, ea)) {
                                        kept_twin = k;
                                        break;
                                    }
                                }
                            }
                            has_boundary = (kept_twin >= 0);
                        }

                        if (!has_boundary) {
                            continue;
                        }

                        const int32_t slot = nv + append_count;
                        if (slot >= eff_max_v) {
                            return 2;
                        }
                        ++append_count;

                        double ix, iy, iz;
                        const bool ok = intersect_three_planes(
                            pnx[ea], pny[ea], pnz[ea], pd[ea],
                            pnx[eb], pny[eb], pnz[eb], pd[eb],
                            nx, ny, nz, d,
                            ix, iy, iz
                        );

                        if (!ok) {
                            if (kept_twin < 0) {
                                for (int32_t kw = 0; kw < 3 && kept_twin < 0; ++kw) {
                                    uint64_t kb = (kw == 0) ? k0 : ((kw == 1) ? k1 : k2);
                                    while (kb != 0) {
                                        const int32_t k = (kw << 6) + ctz64(kb);
                                        kb &= (kb - uint64_t(1));
                                        if (triangle_has_directed_edge(vp0[k], vp1[k], vp2[k], eb, ea)) {
                                            kept_twin = k;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (kept_twin >= 0) {
                                const double vkx = vx[kept_twin];
                                const double vky = vy[kept_twin];
                                const double vkz = vz[kept_twin];
                                const double sk = nx * vkx + ny * vky + nz * vkz + d;
                                const double denom = sc - sk;
                                const double alpha = denom > 0.0 ? clamp_val(-sk / denom, 0.0, 1.0) : 0.0;
                                ix = vkx + alpha * (vcx - vkx);
                                iy = vky + alpha * (vcy - vky);
                                iz = vkz + alpha * (vcz - vkz);
                            } else {
                                --append_count;
                                continue;
                            }
                        }

                        vx[slot] = ix;
                        vy[slot] = iy;
                        vz[slot] = iz;
                        vp0[slot] = ea;
                        vp1[slot] = eb;
                        vp2[slot] = new_plane;
                    }
                }
            }

            int32_t write_idx = 0;
            double new_rmax_sq = 0.0;
            for (int32_t kw = 0; kw < 3; ++kw) {
                uint64_t kb = (kw == 0) ? k0 : ((kw == 1) ? k1 : k2);
                while (kb != 0) {
                    const int32_t v = (kw << 6) + ctz64(kb);
                    kb &= (kb - uint64_t(1));
                    const double xk = vx[v];
                    const double yk = vy[v];
                    const double zk = vz[v];
                    if (write_idx != v) {
                        vx[write_idx] = xk;
                        vy[write_idx] = yk;
                        vz[write_idx] = zk;
                        vp0[write_idx] = vp0[v];
                        vp1[write_idx] = vp1[v];
                        vp2[write_idx] = vp2[v];
                    }
                    const double r2 = xk * xk + yk * yk + zk * zk;
                    if (r2 > new_rmax_sq) {
                        new_rmax_sq = r2;
                    }
                    ++write_idx;
                }
            }

            for (int32_t idx = 0; idx < append_count; ++idx) {
                const int32_t src = nv + idx;
                const double xa = vx[src];
                const double ya = vy[src];
                const double za = vz[src];
                vx[write_idx] = xa;
                vy[write_idx] = ya;
                vz[write_idx] = za;
                vp0[write_idx] = vp0[src];
                vp1[write_idx] = vp1[src];
                vp2[write_idx] = vp2[src];
                const double r2 = xa * xa + ya * ya + za * za;
                if (r2 > new_rmax_sq) {
                    new_rmax_sq = r2;
                }
                ++write_idx;
            }

            n_vertices = write_idx;
            if (write_idx < 4) {
                is_empty = true;
                n_vertices = 0;
                rmax_sq = 0.0;
            } else {
                rmax_sq = new_rmax_sq;
                const double cur_r = Kokkos::sqrt(new_rmax_sq);
                const double floor_s = 1.0e-12 * cell_scale;
                cell_scale = cur_r > floor_s ? cur_r : floor_s;
            }
            return 0;
        }
    }
};

KOKKOS_INLINE_FUNCTION double lbvh_seed_radius_sq(
    const TyphoonLBVHView& lbvh,
    int32_t my_leaf_1based,
    double xi,
    double yi,
    double zi,
    int32_t site_filter
) {
    double best_filtered_d2 = std::numeric_limits<double>::infinity();
    double best_any_d2 = std::numeric_limits<double>::infinity();
    const int32_t lo = my_leaf_1based - 6 > 1 ? my_leaf_1based - 6 : 1;
    const int32_t hi = my_leaf_1based + 6 < lbvh.n_points ? my_leaf_1based + 6 : lbvh.n_points;

    for (int32_t l1 = lo; l1 <= hi; ++l1) {
        if (l1 == my_leaf_1based) {
            continue;
        }
        const int32_t l0 = l1 - 1;
        const double dx = lbvh.sorted_x[l0] - xi;
        const double dy = lbvh.sorted_y[l0] - yi;
        const double dz = lbvh.sorted_z[l0] - zi;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= 1.0e-28) {
            continue;
        }
        if (d2 < best_any_d2) {
            best_any_d2 = d2;
        }
        if (site_filter != 0) {
            const int32_t k1 = lbvh.sorted_indices[l0];
            const bool is_wall_ghost = (k1 > lbvh.n_fluid) && (k1 <= lbvh.n_fluid_and_wall);
            if ((site_filter == 1 && is_wall_ghost) || (site_filter == 2 && !is_wall_ghost)) {
                continue;
            }
        }
        if (d2 < best_filtered_d2) {
            best_filtered_d2 = d2;
        }
    }
    return Kokkos::isfinite(best_filtered_d2) ? best_filtered_d2 : best_any_d2;
}

template <int32_t MaxP, int32_t MaxV>
KOKKOS_INLINE_FUNCTION int32_t clip_lbvh_leaf(
    LocalPolyhedron<MaxP, MaxV>& cell,
    const TyphoonLBVHView& lbvh,
    int32_t global_cell_1based,
    double qx, double qy, double qz,
    bool is_zero_shift,
    int32_t site_filter,
    int32_t leaf_1based,
    int32_t pre_lo,
    int32_t pre_hi,
    double pre_clip_sq,
    double r_cap_sq,
    double skip_below_sq,
    int32_t max_planes,
    int32_t max_vertices
) {
    const int32_t l0 = leaf_1based - 1;
    const int32_t k1 = lbvh.sorted_indices[l0];
    if (is_zero_shift && k1 == global_cell_1based) {
        return 0;
    }
    if (site_filter != 0) {
        const bool is_wall_ghost = (k1 > lbvh.n_fluid) && (k1 <= lbvh.n_fluid_and_wall);
        if ((site_filter == 1 && is_wall_ghost) || (site_filter == 2 && !is_wall_ghost)) {
            return 0;
        }
    }

    const double rx = lbvh.sorted_x[l0] - qx;
    const double ry = lbvh.sorted_y[l0] - qy;
    const double rz = lbvh.sorted_z[l0] - qz;
    const double dist_sq = rx * rx + ry * ry + rz * rz;

    if (is_zero_shift && pre_clip_sq > 0.0 && leaf_1based >= pre_lo && leaf_1based <= pre_hi && dist_sq <= pre_clip_sq) {
        return 0;
    }

    const double bound_sq = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
    const double thresh = bound_sq < r_cap_sq ? bound_sq : r_cap_sq;
    if (dist_sq <= 1.0e-28 || dist_sq < skip_below_sq || dist_sq > thresh) {
        return 0;
    }

    int32_t nbr_id = 0;
    uint8_t ftag = FACE_INTERIOR;
    if (k1 > lbvh.n_fluid_and_wall) {
        nbr_id = 0;
        ftag = FACE_OPEN;
    } else if (k1 > lbvh.n_fluid) {
        nbr_id = -k1;
        ftag = FACE_SOLID_WALL;
    } else if (!is_zero_shift) {
        nbr_id = k1;
        ftag = FACE_PERIODIC;
    } else {
        nbr_id = k1;
        ftag = FACE_INTERIOR;
    }

    return cell.clip_halfspace(rx, ry, rz, -0.5 * dist_sq, nbr_id, ftag, max_planes, max_vertices);
}

template <int32_t MaxP, int32_t MaxV>
KOKKOS_INLINE_FUNCTION int32_t clip_voronoi_lbvh_shift(
    LocalPolyhedron<MaxP, MaxV>& cell,
    const TyphoonLBVHView& lbvh,
    int32_t* stack_node,
    double* stack_dist,
    int32_t global_cell_1based,
    double qx, double qy, double qz,
    bool is_zero_shift,
    int32_t site_filter,
    int32_t pre_lo,
    int32_t pre_hi,
    double pre_clip_sq,
    double r_cap_sq,
    double skip_below_sq,
    int32_t max_planes,
    int32_t max_vertices
) {
    if (lbvh.n_points <= 0) {
        return 0;
    }

    const uint8_t req_mask = site_filter == 1 ? LBVH_MASK_FLUID_OR_AMBIENT :
                             (site_filter == 2 ? LBVH_MASK_WALL_GHOST : uint8_t(0));

    int32_t curr = -1;
    if (lbvh.n_points >= 2) {
        if (req_mask != 0 && (lbvh.node_mask[0] & req_mask) == 0) {
            return 0;
        }
        const double d_root = aabb_min_dist_sq(
            qx, qy, qz,
            lbvh.bbox_xmin[0], lbvh.bbox_xmax[0],
            lbvh.bbox_ymin[0], lbvh.bbox_ymax[0],
            lbvh.bbox_zmin[0], lbvh.bbox_zmax[0]
        );
        const double bound_sq = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
        const double thresh0 = bound_sq < r_cap_sq ? bound_sq : r_cap_sq;
        if (d_root > thresh0) {
            return 0;
        }
        curr = 1;
    }

    int32_t sp = 0;
    while (true) {
        if (curr < 0) {
            const int32_t code = clip_lbvh_leaf(
                cell, lbvh, global_cell_1based, qx, qy, qz, is_zero_shift,
                site_filter, -curr, pre_lo, pre_hi, pre_clip_sq,
                r_cap_sq, skip_below_sq, max_planes, max_vertices
            );
            if (code != 0 || cell.is_empty) {
                return code;
            }
        } else {
            const double bound_sq = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
            const double thresh = bound_sq < r_cap_sq ? bound_sq : r_cap_sq;
            const int32_t c0 = curr - 1;
            const int32_t lc = lbvh.left_child[c0];
            const int32_t rc = lbvh.right_child[c0];

            double dl = std::numeric_limits<double>::infinity();
            bool visit_l = false;
            if (lc < 0) {
                const int32_t ll = -lc - 1;
                const double dx_l = lbvh.sorted_x[ll] - qx;
                const double dy_l = lbvh.sorted_y[ll] - qy;
                const double dz_l = lbvh.sorted_z[ll] - qz;
                dl = dx_l * dx_l + dy_l * dy_l + dz_l * dz_l;
                visit_l = (dl <= thresh) && (dl >= skip_below_sq);
            } else {
                const int32_t lc0 = lc - 1;
                if (req_mask == 0 || (lbvh.node_mask[lc0] & req_mask) != 0) {
                    dl = aabb_min_dist_sq(
                        qx, qy, qz,
                        lbvh.bbox_xmin[lc0], lbvh.bbox_xmax[lc0],
                        lbvh.bbox_ymin[lc0], lbvh.bbox_ymax[lc0],
                        lbvh.bbox_zmin[lc0], lbvh.bbox_zmax[lc0]
                    );
                    visit_l = (dl <= thresh);
                }
            }

            double dr = std::numeric_limits<double>::infinity();
            bool visit_r = false;
            if (rc < 0) {
                const int32_t rl = -rc - 1;
                const double dx_r = lbvh.sorted_x[rl] - qx;
                const double dy_r = lbvh.sorted_y[rl] - qy;
                const double dz_r = lbvh.sorted_z[rl] - qz;
                dr = dx_r * dx_r + dy_r * dy_r + dz_r * dz_r;
                visit_r = (dr <= thresh) && (dr >= skip_below_sq);
            } else {
                const int32_t rc0 = rc - 1;
                if (req_mask == 0 || (lbvh.node_mask[rc0] & req_mask) != 0) {
                    dr = aabb_min_dist_sq(
                        qx, qy, qz,
                        lbvh.bbox_xmin[rc0], lbvh.bbox_xmax[rc0],
                        lbvh.bbox_ymin[rc0], lbvh.bbox_ymax[rc0],
                        lbvh.bbox_zmin[rc0], lbvh.bbox_zmax[rc0]
                    );
                    visit_r = (dr <= thresh);
                }
            }

            if (visit_l && visit_r) {
                int32_t near_c, far_c;
                double far_d;
                if (dl <= dr) {
                    near_c = lc;
                    far_c = rc;
                    far_d = dr;
                } else {
                    near_c = rc;
                    far_c = lc;
                    far_d = dl;
                }
                if (sp >= LBVH_STACK_CAP) {
                    return -9;
                }
                stack_node[sp] = far_c;
                stack_dist[sp] = far_d;
                ++sp;
                curr = near_c;
                continue;
            }
            if (visit_l) {
                curr = lc;
                continue;
            }
            if (visit_r) {
                curr = rc;
                continue;
            }
        }

        bool found_next = false;
        const double bound_pop = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
        const double thresh_pop = bound_pop < r_cap_sq ? bound_pop : r_cap_sq;
        while (sp > 0) {
            --sp;
            const int32_t cand = stack_node[sp];
            const double cdist = stack_dist[sp];
            if (cdist <= thresh_pop) {
                curr = cand;
                found_next = true;
                break;
            }
        }
        if (!found_next) {
            break;
        }
    }

    return 0;
}

template <int32_t MaxP, int32_t MaxV>
KOKKOS_INLINE_FUNCTION int32_t clip_voronoi_lbvh_all_shifts(
    LocalPolyhedron<MaxP, MaxV>& cell,
    const TyphoonLBVHView& lbvh,
    const TyphoonDomainDesc& domain,
    int32_t* stack_node,
    double* stack_dist,
    int32_t global_cell_1based,
    double xi, double yi, double zi,
    double lx, double ly, double lz,
    int32_t site_filter,
    int32_t pre_lo,
    int32_t pre_hi,
    double pre_clip_sq,
    double r_cap_sq,
    double skip_below,
    int32_t max_planes,
    int32_t max_vertices
) {
    const int32_t n_sx = domain.periodic_x ? 3 : 1;
    const int32_t n_sy = domain.periodic_y ? 3 : 1;
    const int32_t n_sz = domain.periodic_z ? 3 : 1;
    for (int32_t iz = 0; iz < n_sz; ++iz) {
        const int32_t sz = iz == 0 ? 0 : (iz == 1 ? -1 : 1);
        const double qz = zi - static_cast<double>(sz) * lz;
        if (sz != 0 && lbvh.n_points >= 2) {
            const double dz_d = axis_dist_d(qz, lbvh.bbox_zmin[0], lbvh.bbox_zmax[0]);
            const double bound_z = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
            if (dz_d * dz_d > (bound_z < r_cap_sq ? bound_z : r_cap_sq)) {
                continue;
            }
        }
        for (int32_t iy = 0; iy < n_sy; ++iy) {
            const int32_t sy = iy == 0 ? 0 : (iy == 1 ? -1 : 1);
            const double qy = yi - static_cast<double>(sy) * ly;
            if (sy != 0 && lbvh.n_points >= 2) {
                const double dy_d = axis_dist_d(qy, lbvh.bbox_ymin[0], lbvh.bbox_ymax[0]);
                const double bound_y = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
                if (dy_d * dy_d > (bound_y < r_cap_sq ? bound_y : r_cap_sq)) {
                    continue;
                }
            }
            for (int32_t ix = 0; ix < n_sx; ++ix) {
                const int32_t sx = ix == 0 ? 0 : (ix == 1 ? -1 : 1);
                const double qx = xi - static_cast<double>(sx) * lx;
                if (sx != 0 && lbvh.n_points >= 2) {
                    const double dx_d = axis_dist_d(qx, lbvh.bbox_xmin[0], lbvh.bbox_xmax[0]);
                    const double bound_x = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
                    if (dx_d * dx_d > (bound_x < r_cap_sq ? bound_x : r_cap_sq)) {
                        continue;
                    }
                }
                const bool is_zero = (sx == 0) && (sy == 0) && (sz == 0);
                const int32_t code = clip_voronoi_lbvh_shift(
                    cell, lbvh, stack_node, stack_dist, global_cell_1based,
                    qx, qy, qz, is_zero, site_filter,
                    pre_lo, pre_hi, pre_clip_sq,
                    r_cap_sq, skip_below, max_planes, max_vertices
                );
                if (code != 0 || cell.is_empty) {
                    return code;
                }
            }
        }
    }
    return 0;
}

template <int32_t MaxP, int32_t MaxV>
KOKKOS_INLINE_FUNCTION int32_t clip_single_voronoi_cell(
    LocalPolyhedron<MaxP, MaxV>& cell,
    const TyphoonLBVHView& lbvh,
    const TyphoonDomainDesc& domain,
    int32_t global_cell_1based,
    int32_t my_leaf_1based,
    double xi, double yi, double zi,
    int32_t max_planes,
    int32_t max_vertices
) {
    if (!point_inside_domain_and_sdf(domain, xi, yi, zi)) {
        cell.is_empty = true;
        cell.n_planes = 0;
        cell.n_vertices = 0;
        cell.cell_scale = 1.0;
        cell.rmax_sq = 0.0;
        return 0;
    }

    const double lx = domain.unbounded_x ? 2.0 * domain.init_radius : (domain.xmax - domain.xmin);
    const double ly = domain.unbounded_y ? 2.0 * domain.init_radius : (domain.ymax - domain.ymin);
    const double lz = domain.unbounded_z ? 2.0 * domain.init_radius : (domain.zmax - domain.zmin);
    const double domain_scale = lx > ly ? (lx > lz ? lx : lz) : (ly > lz ? ly : lz);

    const double lo_x = domain.unbounded_x ? -domain.init_radius : (domain.periodic_x ? -0.5 * lx : (domain.xmin - xi));
    const double hi_x = domain.unbounded_x ?  domain.init_radius : (domain.periodic_x ?  0.5 * lx : (domain.xmax - xi));
    const double lo_y = domain.unbounded_y ? -domain.init_radius : (domain.periodic_y ? -0.5 * ly : (domain.ymin - yi));
    const double hi_y = domain.unbounded_y ?  domain.init_radius : (domain.periodic_y ?  0.5 * ly : (domain.ymax - yi));
    const double lo_z = domain.unbounded_z ? -domain.init_radius : (domain.periodic_z ? -0.5 * lz : (domain.zmin - zi));
    const double hi_z = domain.unbounded_z ?  domain.init_radius : (domain.periodic_z ?  0.5 * lz : (domain.zmax - zi));

    const int32_t nbr_x = domain.periodic_x ? global_cell_1based : 0;
    const int32_t nbr_y = domain.periodic_y ? global_cell_1based : 0;
    const int32_t nbr_z = domain.periodic_z ? global_cell_1based : 0;

    cell.init_box_bounds(
        lo_x, hi_x, lo_y, hi_y, lo_z, hi_z,
        domain.tag_xmin, domain.tag_xmax,
        domain.tag_ymin, domain.tag_ymax,
        domain.tag_zmin, domain.tag_zmax,
        nbr_x, nbr_y, nbr_z
    );

    for (int32_t i = 0; i < domain.n_extra_portals; ++i) {
        const TyphoonPortalPlane& p = domain.extra_portals[i];
        const double d_loc = p.nx * xi + p.ny * yi + p.nz * zi + p.d;
        const int32_t code = cell.clip_halfspace(p.nx, p.ny, p.nz, d_loc, 0, p.tag, max_planes, max_vertices);
        if (code != 0 || cell.is_empty) {
            return code;
        }
    }

    for (int32_t i = 0; i < domain.n_sdf_prims; ++i) {
        const TyphoonSDFPrimitive& prim = domain.sdf_prims[i];
        if (prim.kind == SDF_KIND_PLANE) {
            double phi, gx, gy, gz;
            eval_sdf_primitive(prim, xi, yi, zi, phi, gx, gy, gz);
            const int32_t code = cell.clip_halfspace(-gx, -gy, -gz, -phi, 0, FACE_SOLID_WALL, max_planes, max_vertices);
            if (code != 0 || cell.is_empty) {
                return code;
            }
        }
    }

    if (domain.mirror_band > 0.0 && domain.n_sdf_prims > 0) {
        const double band = domain.mirror_band;
        const double neg_tol = -1.0e-12 * (band > 1.0 ? band : 1.0);
        for (int32_t i = 0; i < domain.n_sdf_prims; ++i) {
            const TyphoonSDFPrimitive& prim = domain.sdf_prims[i];
            if (prim.kind < SDF_KIND_SPHERE) {
                continue;
            }
            double phi, gx, gy, gz;
            eval_sdf_primitive(prim, xi, yi, zi, phi, gx, gy, gz);
            const double cutoff = mirror_cutoff_primitive(prim, band);
            if (phi > 0.0 && phi <= cutoff) {
                const double mx = xi - 2.0 * phi * gx;
                const double my = yi - 2.0 * phi * gy;
                const double mz = zi - 2.0 * phi * gz;
                const double phi_mirror = eval_full_sdf_phi(domain, mx, my, mz);
                if (phi_mirror < neg_tol) {
                    const double rx = mx - xi;
                    const double ry = my - yi;
                    const double rz = mz - zi;
                    const double dist_sq = rx * rx + ry * ry + rz * rz;
                    if (dist_sq > 1.0e-28) {
                        const int32_t code = cell.clip_halfspace(
                            rx, ry, rz, -0.5 * dist_sq, -global_cell_1based, FACE_SOLID_WALL, max_planes, max_vertices
                        );
                        if (code != 0 || cell.is_empty) {
                            return code;
                        }
                    }
                }
            }
        }
    }

    int32_t stack_node[LBVH_STACK_CAP];
    double stack_dist[LBVH_STACK_CAP];

    const int32_t all_sites_filter = 0;
    double needed_sq = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
    double r_cap_sq = needed_sq;
    int32_t pre_lo = 1;
    int32_t pre_hi = 0;
    double pre_clip_sq = 0.0;

    const double d_seed_sq = lbvh_seed_radius_sq(lbvh, my_leaf_1based, xi, yi, zi, all_sites_filter);
    if (Kokkos::isfinite(d_seed_sq)) {
        const double seeded = 3.5 * d_seed_sq;
        r_cap_sq = seeded < needed_sq ? seeded : needed_sq;
        pre_lo = my_leaf_1based - 6 > 1 ? my_leaf_1based - 6 : 1;
        pre_hi = my_leaf_1based + 6 < lbvh.n_points ? my_leaf_1based + 6 : lbvh.n_points;
        pre_clip_sq = r_cap_sq;
        for (int32_t l1 = pre_lo; l1 <= pre_hi; ++l1) {
            if (l1 == my_leaf_1based) {
                continue;
            }
            const int32_t code = clip_lbvh_leaf(
                cell, lbvh, global_cell_1based, xi, yi, zi, true,
                all_sites_filter, l1, 1, 0, 0.0,
                pre_clip_sq, 0.0, max_planes, max_vertices
            );
            if (code != 0 || cell.is_empty) {
                return code;
            }
        }
        needed_sq = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
        if (needed_sq < r_cap_sq) {
            r_cap_sq = needed_sq;
        }
    }

    double prev_cap_sq = 0.0;
    while (true) {
        const double skip_below = prev_cap_sq * (1.0 - 1.0e-12);
        const int32_t code = clip_voronoi_lbvh_all_shifts(
            cell, lbvh, domain, stack_node, stack_dist, global_cell_1based,
            xi, yi, zi, lx, ly, lz, all_sites_filter,
            pre_lo, pre_hi, pre_clip_sq, r_cap_sq, skip_below, max_planes, max_vertices
        );
        if (code != 0 || cell.is_empty) {
            return code;
        }
        needed_sq = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
        if (r_cap_sq >= needed_sq) {
            break;
        }
        prev_cap_sq = r_cap_sq;
        const double next_grow = 4.0 * r_cap_sq > needed_sq * 1.0e-12 ? 4.0 * r_cap_sq : needed_sq * 1.0e-12;
        r_cap_sq = next_grow < needed_sq ? next_grow : needed_sq;
    }

    if (!cell.is_empty) {
        const double r_val = Kokkos::sqrt(cell.rmax_sq);
        const double floor_scale = 1.0e-12 * domain_scale;
        cell.cell_scale = r_val > floor_scale ? r_val : floor_scale;
    }
    return 0;
}

template <int32_t MaxP, int32_t MaxV>
KOKKOS_INLINE_FUNCTION void compute_metrics_and_emit_compact(
    const LocalPolyhedron<MaxP, MaxV>& cell,
    int32_t global_cell_1based,
    double gx, double gy, double gz,
    const TyphoonCompactOut& out
) {
    const int32_t g0 = global_cell_1based - 1;
    const int32_t l0 = g0 - out.cell_offset;
    if (cell.is_empty || cell.n_vertices < 4) {
        out.volume[g0] = 0.0;
        out.centroid_x[g0] = gx;
        out.centroid_y[g0] = gy;
        out.centroid_z[g0] = gz;
        out.cell_scale[g0] = cell.cell_scale;
        out.max_radius_sq[g0] = 0.0;
        if (out.extract_graph != 0) {
            out.cell_face_raw_base[l0] = 0;
            out.cell_face_count[l0] = 0;
        }
        return;
    }

    const int32_t np = cell.n_planes;
    const int32_t nv = cell.n_vertices;

    int16_t head[MaxP];
    for (int32_t p = 0; p < np; ++p) {
        head[p] = -1;
    }

    int16_t next_inc[3 * MaxV];
    uint8_t inc_v[3 * MaxV];
    uint8_t inc_q[3 * MaxV];
    uint8_t inc_r[3 * MaxV];

    int16_t edge_cursor = 0;
    for (int32_t v = nv - 1; v >= 0; --v) {
        const uint8_t p0 = cell.vp0[v];
        const uint8_t p1 = cell.vp1[v];
        const uint8_t p2 = cell.vp2[v];
        const uint8_t vu = static_cast<uint8_t>(v);

        inc_v[edge_cursor] = vu;
        inc_q[edge_cursor] = p1;
        inc_r[edge_cursor] = p2;
        next_inc[edge_cursor] = head[p0];
        head[p0] = edge_cursor++;

        inc_v[edge_cursor] = vu;
        inc_q[edge_cursor] = p2;
        inc_r[edge_cursor] = p0;
        next_inc[edge_cursor] = head[p1];
        head[p1] = edge_cursor++;

        inc_v[edge_cursor] = vu;
        inc_q[edge_cursor] = p0;
        inc_r[edge_cursor] = p1;
        next_inc[edge_cursor] = head[p2];
        head[p2] = edge_cursor++;
    }

    const double area_tol = 1.0e-14 * cell.cell_scale * cell.cell_scale;
    const double area_tol_sq = area_tol * area_tol;
    double cell_vol = 0.0;
    double cell_mx = 0.0;
    double cell_my = 0.0;
    double cell_mz = 0.0;

    uint8_t owned_p[MaxP];
    double owned_area[MaxP];
    double owned_cx[MaxP];
    double owned_cy[MaxP];
    double owned_cz[MaxP];
    int32_t owned_cnt = 0;

    for (int32_t p = 0; p < np; ++p) {
        const int16_t first_e = head[p];
        if (first_e < 0) {
            continue;
        }

        const int32_t v_start = inc_v[first_e];
        uint8_t curr_r = inc_r[first_e];

        const double v0x = cell.vx[v_start];
        const double v0y = cell.vy[v_start];
        const double v0z = cell.vz[v_start];

        const double pnx = cell.pnx[p];
        const double pny = cell.pny[p];
        const double pnz = cell.pnz[p];

        double af_x = 0.0;
        double af_y = 0.0;
        double af_z = 0.0;
        double af_signed = 0.0;
        double fm_x = 0.0;
        double fm_y = 0.0;
        double fm_z = 0.0;

        int32_t v_prev = v_start;
        for (int32_t step = 0; step < nv; ++step) {
            int32_t v_next = -1;
            uint8_t next_r = 0;
            for (int16_t e = first_e; e >= 0; e = next_inc[e]) {
                if (inc_q[e] == curr_r) {
                    v_next = inc_v[e];
                    next_r = inc_r[e];
                    break;
                }
            }
            if (v_next < 0 || v_next == v_start) {
                break;
            }

            if (v_prev != v_start) {
                const double v1x = cell.vx[v_prev];
                const double v1y = cell.vy[v_prev];
                const double v1z = cell.vz[v_prev];

                const double v2x = cell.vx[v_next];
                const double v2y = cell.vy[v_next];
                const double v2z = cell.vz[v_next];

                const double e1x = v1x - v0x;
                const double e1y = v1y - v0y;
                const double e1z = v1z - v0z;

                const double e2x = v2x - v0x;
                const double e2y = v2y - v0y;
                const double e2z = v2z - v0z;

                const double tx = 0.5 * (e1y * e2z - e1z * e2y);
                const double ty = 0.5 * (e1z * e2x - e1x * e2z);
                const double tz = 0.5 * (e1x * e2y - e1y * e2x);

                af_x += tx;
                af_y += ty;
                af_z += tz;

                const double tri_area = tx * pnx + ty * pny + tz * pnz;
                af_signed += tri_area;

                const double sum_x = v0x + v1x + v2x;
                const double sum_y = v0y + v1y + v2y;
                const double sum_z = v0z + v1z + v2z;

                fm_x += tri_area * (sum_x / 3.0);
                fm_y += tri_area * (sum_y / 3.0);
                fm_z += tri_area * (sum_z / 3.0);

                const double tet_vol = (v0x * tx + v0y * ty + v0z * tz) / 3.0;
                cell_vol += tet_vol;
                cell_mx += 0.25 * tet_vol * sum_x;
                cell_my += 0.25 * tet_vol * sum_y;
                cell_mz += 0.25 * tet_vol * sum_z;
            }

            v_prev = v_next;
            curr_r = next_r;
        }

        if (out.extract_graph != 0) {
            const double area_mag_sq = af_x * af_x + af_y * af_y + af_z * af_z;
            if (area_mag_sq > area_tol_sq && af_signed > area_tol) {
                if (is_canonical_owned_face(global_cell_1based, cell.pnbr[p], cell.ptag[p], pnx, pny, pnz)) {
                    const double inv_signed = 1.0 / af_signed;
                    owned_p[owned_cnt] = static_cast<uint8_t>(p);
                    owned_area[owned_cnt] = af_signed;
                    owned_cx[owned_cnt] = gx + fm_x * inv_signed;
                    owned_cy[owned_cnt] = gy + fm_y * inv_signed;
                    owned_cz[owned_cnt] = gz + fm_z * inv_signed;
                    ++owned_cnt;
                }
            }
        }
    }

    out.volume[g0] = cell_vol;
    if (cell_vol > 0.0) {
        const double inv_vol = 1.0 / cell_vol;
        out.centroid_x[g0] = gx + cell_mx * inv_vol;
        out.centroid_y[g0] = gy + cell_my * inv_vol;
        out.centroid_z[g0] = gz + cell_mz * inv_vol;
    } else {
        out.centroid_x[g0] = gx;
        out.centroid_y[g0] = gy;
        out.centroid_z[g0] = gz;
    }
    out.cell_scale[g0] = cell.cell_scale;
    out.max_radius_sq[g0] = cell.rmax_sq;

    if (out.extract_graph != 0) {
        out.cell_face_count[l0] = owned_cnt;
        if (owned_cnt > 0) {
            const int64_t base = Kokkos::atomic_fetch_add(out.face_cursor, static_cast<int64_t>(owned_cnt));
            out.cell_face_raw_base[l0] = base;
            if (base + static_cast<int64_t>(owned_cnt) <= out.face_capacity) {
                for (int32_t i = 0; i < owned_cnt; ++i) {
                    const int64_t slot = base + i;
                    const uint8_t p = owned_p[i];
                    const int32_t nbr = cell.pnbr[p];
                    out.face_owner[slot] = global_cell_1based;
                    out.face_neighbor[slot] = nbr;
                    out.face_owner_plane[slot] = static_cast<int32_t>(p) + 1;
                    out.face_tag[slot] = cell.ptag[p];
                    out.face_area[slot] = owned_area[i];
                    out.face_nx[slot] = cell.pnx[p];
                    out.face_ny[slot] = cell.pny[p];
                    out.face_nz[slot] = cell.pnz[p];
                    out.face_cx[slot] = owned_cx[i];
                    out.face_cy[slot] = owned_cy[i];
                    out.face_cz[slot] = owned_cz[i];
                    out.face_plane_d[slot] = cell.pd[p];
                    out.face_inc_counts[slot] = (nbr > 0 && nbr <= out.n_owned_global) ? 2 : 1;
                }
            }
        } else {
            out.cell_face_raw_base[l0] = 0;
        }
    }
}

template <int32_t MaxP, int32_t MaxV>
KOKKOS_INLINE_FUNCTION void write_workspace_and_metrics(
    const LocalPolyhedron<MaxP, MaxV>& cell,
    int32_t local_0,
    double gx, double gy, double gz,
    const TyphoonWorkspaceOut& out
) {
    const int64_t stride = static_cast<int64_t>(out.stride_cells);
    const int32_t np = cell.n_planes;
    const int32_t nv = cell.n_vertices;

    out.n_planes[local_0] = np;
    out.n_vertices[local_0] = nv;
    out.cell_scale[local_0] = cell.cell_scale;
    out.is_empty[local_0] = cell.is_empty ? uint8_t(1) : uint8_t(0);

    for (int32_t p = 0; p < np; ++p) {
        const int64_t idx = static_cast<int64_t>(p) * stride + local_0;
        out.plane_nx[idx] = cell.pnx[p];
        out.plane_ny[idx] = cell.pny[p];
        out.plane_nz[idx] = cell.pnz[p];
        out.plane_d[idx] = cell.pd[p];
        out.plane_neighbor[idx] = cell.pnbr[p];
        out.plane_tag[idx] = cell.ptag[p];
    }

    for (int32_t v = 0; v < nv; ++v) {
        const int64_t idx = static_cast<int64_t>(v) * stride + local_0;
        out.vert_x[idx] = cell.vx[v];
        out.vert_y[idx] = cell.vy[v];
        out.vert_z[idx] = cell.vz[v];
        out.vert_p1[idx] = static_cast<int32_t>(cell.vp0[v]) + 1;
        out.vert_p2[idx] = static_cast<int32_t>(cell.vp1[v]) + 1;
        out.vert_p3[idx] = static_cast<int32_t>(cell.vp2[v]) + 1;
    }

    if (out.compute_metrics == 0) {
        return;
    }

    for (int32_t p = 0; p < out.max_planes; ++p) {
        const int64_t idx = static_cast<int64_t>(p) * stride + local_0;
        out.face_area[idx] = 0.0;
        out.face_nx[idx] = 0.0;
        out.face_ny[idx] = 0.0;
        out.face_nz[idx] = 0.0;
        out.face_cx[idx] = 0.0;
        out.face_cy[idx] = 0.0;
        out.face_cz[idx] = 0.0;
        out.face_active[idx] = uint8_t(0);
    }

    if (cell.is_empty || nv < 4) {
        out.volume[local_0] = 0.0;
        out.centroid_x[local_0] = gx;
        out.centroid_y[local_0] = gy;
        out.centroid_z[local_0] = gz;
        out.surface_area[local_0] = 0.0;
        out.closure_err_x[local_0] = 0.0;
        out.closure_err_y[local_0] = 0.0;
        out.closure_err_z[local_0] = 0.0;
        out.max_radius_sq[local_0] = 0.0;
        out.n_active_faces[local_0] = 0;
        return;
    }

    int16_t head[MaxP];
    for (int32_t p = 0; p < np; ++p) {
        head[p] = -1;
    }

    int16_t next_inc[3 * MaxV];
    uint8_t inc_v[3 * MaxV];
    uint8_t inc_q[3 * MaxV];
    uint8_t inc_r[3 * MaxV];

    int16_t edge_cursor = 0;
    for (int32_t v = nv - 1; v >= 0; --v) {
        const uint8_t p0 = cell.vp0[v];
        const uint8_t p1 = cell.vp1[v];
        const uint8_t p2 = cell.vp2[v];
        const uint8_t vu = static_cast<uint8_t>(v);

        inc_v[edge_cursor] = vu;
        inc_q[edge_cursor] = p1;
        inc_r[edge_cursor] = p2;
        next_inc[edge_cursor] = head[p0];
        head[p0] = edge_cursor++;

        inc_v[edge_cursor] = vu;
        inc_q[edge_cursor] = p2;
        inc_r[edge_cursor] = p0;
        next_inc[edge_cursor] = head[p1];
        head[p1] = edge_cursor++;

        inc_v[edge_cursor] = vu;
        inc_q[edge_cursor] = p0;
        inc_r[edge_cursor] = p1;
        next_inc[edge_cursor] = head[p2];
        head[p2] = edge_cursor++;
    }

    const double area_tol = 1.0e-14 * cell.cell_scale * cell.cell_scale;
    const double area_tol_sq = area_tol * area_tol;
    double cell_vol = 0.0;
    double cell_mx = 0.0;
    double cell_my = 0.0;
    double cell_mz = 0.0;
    double total_area = 0.0;
    double cerr_x = 0.0;
    double cerr_y = 0.0;
    double cerr_z = 0.0;
    int32_t active_count = 0;

    for (int32_t p = 0; p < np; ++p) {
        const int16_t first_e = head[p];
        if (first_e < 0) {
            continue;
        }

        const int32_t v_start = inc_v[first_e];
        uint8_t curr_r = inc_r[first_e];

        const double v0x = cell.vx[v_start];
        const double v0y = cell.vy[v_start];
        const double v0z = cell.vz[v_start];

        const double pnx = cell.pnx[p];
        const double pny = cell.pny[p];
        const double pnz = cell.pnz[p];

        double af_x = 0.0;
        double af_y = 0.0;
        double af_z = 0.0;
        double af_signed = 0.0;
        double fm_x = 0.0;
        double fm_y = 0.0;
        double fm_z = 0.0;

        int32_t v_prev = v_start;
        for (int32_t step = 0; step < nv; ++step) {
            int32_t v_next = -1;
            uint8_t next_r = 0;
            for (int16_t e = first_e; e >= 0; e = next_inc[e]) {
                if (inc_q[e] == curr_r) {
                    v_next = inc_v[e];
                    next_r = inc_r[e];
                    break;
                }
            }
            if (v_next < 0 || v_next == v_start) {
                break;
            }

            if (v_prev != v_start) {
                const double v1x = cell.vx[v_prev];
                const double v1y = cell.vy[v_prev];
                const double v1z = cell.vz[v_prev];

                const double v2x = cell.vx[v_next];
                const double v2y = cell.vy[v_next];
                const double v2z = cell.vz[v_next];

                const double e1x = v1x - v0x;
                const double e1y = v1y - v0y;
                const double e1z = v1z - v0z;

                const double e2x = v2x - v0x;
                const double e2y = v2y - v0y;
                const double e2z = v2z - v0z;

                const double tx = 0.5 * (e1y * e2z - e1z * e2y);
                const double ty = 0.5 * (e1z * e2x - e1x * e2z);
                const double tz = 0.5 * (e1x * e2y - e1y * e2x);

                af_x += tx;
                af_y += ty;
                af_z += tz;

                const double tri_area = tx * pnx + ty * pny + tz * pnz;
                af_signed += tri_area;

                const double sum_x = v0x + v1x + v2x;
                const double sum_y = v0y + v1y + v2y;
                const double sum_z = v0z + v1z + v2z;

                fm_x += tri_area * (sum_x / 3.0);
                fm_y += tri_area * (sum_y / 3.0);
                fm_z += tri_area * (sum_z / 3.0);

                const double tet_vol = (v0x * tx + v0y * ty + v0z * tz) / 3.0;
                cell_vol += tet_vol;
                cell_mx += 0.25 * tet_vol * sum_x;
                cell_my += 0.25 * tet_vol * sum_y;
                cell_mz += 0.25 * tet_vol * sum_z;
            }

            v_prev = v_next;
            curr_r = next_r;
        }

        const double area_mag_sq = af_x * af_x + af_y * af_y + af_z * af_z;
        if (area_mag_sq > area_tol_sq && af_signed > area_tol) {
            const double inv_signed = 1.0 / af_signed;
            const int64_t idx = static_cast<int64_t>(p) * stride + local_0;
            out.face_active[idx] = uint8_t(1);
            out.face_area[idx] = af_signed;
            out.face_nx[idx] = pnx;
            out.face_ny[idx] = pny;
            out.face_nz[idx] = pnz;
            out.face_cx[idx] = gx + fm_x * inv_signed;
            out.face_cy[idx] = gy + fm_y * inv_signed;
            out.face_cz[idx] = gz + fm_z * inv_signed;

            total_area += af_signed;
            cerr_x += af_signed * pnx;
            cerr_y += af_signed * pny;
            cerr_z += af_signed * pnz;
            ++active_count;
        }
    }

    out.volume[local_0] = cell_vol;
    if (cell_vol > 0.0) {
        const double inv_vol = 1.0 / cell_vol;
        out.centroid_x[local_0] = gx + cell_mx * inv_vol;
        out.centroid_y[local_0] = gy + cell_my * inv_vol;
        out.centroid_z[local_0] = gz + cell_mz * inv_vol;
    } else {
        out.centroid_x[local_0] = gx;
        out.centroid_y[local_0] = gy;
        out.centroid_z[local_0] = gz;
    }
    out.surface_area[local_0] = total_area;
    out.closure_err_x[local_0] = cerr_x;
    out.closure_err_y[local_0] = cerr_y;
    out.closure_err_z[local_0] = cerr_z;
    out.max_radius_sq[local_0] = cell.rmax_sq;
    out.n_active_faces[local_0] = active_count;
}

template <typename ExecSpace>
void dispatch_clip_voronoi_compact(
    const ExecSpace& exec_space,
    const TyphoonLBVHView lbvh,
    const TyphoonDomainDesc domain,
    const TyphoonCompactOut out
) {
    Kokkos::View<int32_t, ExecSpace> d_fallback(Kokkos::view_alloc(exec_space, "typhoon_fb_compact"));
    int32_t* fb_ptr = d_fallback.data();

    Kokkos::parallel_for(
        "typhoon_kokkos_clip_voronoi_compact_fast",
        Kokkos::RangePolicy<ExecSpace>(exec_space, 0, out.n_cells),
        KOKKOS_LAMBDA(const int32_t local_0) {
            const int32_t global_0 = local_0 + out.cell_offset;
            const int32_t global_1 = global_0 + 1;
            const int32_t my_leaf_1based = lbvh.inv_leaf[global_0];
            const double xi = lbvh.all_x[global_0];
            const double yi = lbvh.all_y[global_0];
            const double zi = lbvh.all_z[global_0];

            const int32_t fast_p = out.max_planes < FAST_PLANES_CAP ? out.max_planes : FAST_PLANES_CAP;
            const int32_t fast_v = out.max_vertices < FAST_VERTICES_CAP ? out.max_vertices : FAST_VERTICES_CAP;

            LocalPolyhedron<FAST_PLANES_CAP, FAST_VERTICES_CAP> cell;
            const int32_t code = clip_single_voronoi_cell(
                cell, lbvh, domain, global_1, my_leaf_1based, xi, yi, zi,
                fast_p, fast_v
            );
            if (((out.max_planes > FAST_PLANES_CAP) || (out.max_vertices > FAST_VERTICES_CAP)) && (code == 1 || code == 2)) {
                out.status_codes[local_0] = STATUS_NEEDS_FULL_FALLBACK;
                Kokkos::atomic_inc(fb_ptr);
                return;
            }
            out.status_codes[local_0] = code;
            if (code == 0) {
                compute_metrics_and_emit_compact(cell, global_1, xi, yi, zi, out);
            }
        }
    );

    int32_t fallback_count = 0;
    Kokkos::deep_copy(exec_space, fallback_count, d_fallback);
    exec_space.fence();

    if (fallback_count > 0) {
        Kokkos::parallel_for(
            "typhoon_kokkos_clip_voronoi_compact_full",
            Kokkos::RangePolicy<ExecSpace>(exec_space, 0, out.n_cells),
            KOKKOS_LAMBDA(const int32_t local_0) {
                if (out.status_codes[local_0] != STATUS_NEEDS_FULL_FALLBACK) {
                    return;
                }
                const int32_t global_0 = local_0 + out.cell_offset;
                const int32_t global_1 = global_0 + 1;
                const int32_t my_leaf_1based = lbvh.inv_leaf[global_0];
                const double xi = lbvh.all_x[global_0];
                const double yi = lbvh.all_y[global_0];
                const double zi = lbvh.all_z[global_0];

                LocalPolyhedron<MAX_PLANES_CAP, MAX_VERTICES_CAP> cell;
                const int32_t code = clip_single_voronoi_cell(
                    cell, lbvh, domain, global_1, my_leaf_1based, xi, yi, zi,
                    out.max_planes, out.max_vertices
                );
                out.status_codes[local_0] = code;
                if (code == 0) {
                    compute_metrics_and_emit_compact(cell, global_1, xi, yi, zi, out);
                }
            }
        );
    }
}

template <typename ExecSpace>
void dispatch_clip_voronoi_workspace(
    const ExecSpace& exec_space,
    const TyphoonLBVHView lbvh,
    const TyphoonDomainDesc domain,
    const TyphoonWorkspaceOut out
) {
    Kokkos::View<int32_t, ExecSpace> d_fallback(Kokkos::view_alloc(exec_space, "typhoon_fb_ws"));
    int32_t* fb_ptr = d_fallback.data();

    Kokkos::parallel_for(
        "typhoon_kokkos_clip_voronoi_workspace_fast",
        Kokkos::RangePolicy<ExecSpace>(exec_space, 0, out.n_cells),
        KOKKOS_LAMBDA(const int32_t local_0) {
            const int32_t global_0 = local_0 + out.cell_offset;
            const int32_t global_1 = global_0 + 1;
            const int32_t my_leaf_1based = lbvh.inv_leaf[global_0];
            const double xi = lbvh.all_x[global_0];
            const double yi = lbvh.all_y[global_0];
            const double zi = lbvh.all_z[global_0];

            const int32_t fast_p = out.max_planes < FAST_PLANES_CAP ? out.max_planes : FAST_PLANES_CAP;
            const int32_t fast_v = out.max_vertices < FAST_VERTICES_CAP ? out.max_vertices : FAST_VERTICES_CAP;

            LocalPolyhedron<FAST_PLANES_CAP, FAST_VERTICES_CAP> cell;
            const int32_t code = clip_single_voronoi_cell(
                cell, lbvh, domain, global_1, my_leaf_1based, xi, yi, zi,
                fast_p, fast_v
            );
            if (((out.max_planes > FAST_PLANES_CAP) || (out.max_vertices > FAST_VERTICES_CAP)) && (code == 1 || code == 2)) {
                out.status_codes[local_0] = STATUS_NEEDS_FULL_FALLBACK;
                Kokkos::atomic_inc(fb_ptr);
                return;
            }
            out.status_codes[local_0] = code;
            write_workspace_and_metrics(cell, local_0, xi, yi, zi, out);
        }
    );

    int32_t fallback_count = 0;
    Kokkos::deep_copy(exec_space, fallback_count, d_fallback);
    exec_space.fence();

    if (fallback_count > 0) {
        Kokkos::parallel_for(
            "typhoon_kokkos_clip_voronoi_workspace_full",
            Kokkos::RangePolicy<ExecSpace>(exec_space, 0, out.n_cells),
            KOKKOS_LAMBDA(const int32_t local_0) {
                if (out.status_codes[local_0] != STATUS_NEEDS_FULL_FALLBACK) {
                    return;
                }
                const int32_t global_0 = local_0 + out.cell_offset;
                const int32_t global_1 = global_0 + 1;
                const int32_t my_leaf_1based = lbvh.inv_leaf[global_0];
                const double xi = lbvh.all_x[global_0];
                const double yi = lbvh.all_y[global_0];
                const double zi = lbvh.all_z[global_0];

                LocalPolyhedron<MAX_PLANES_CAP, MAX_VERTICES_CAP> cell;
                const int32_t code = clip_single_voronoi_cell(
                    cell, lbvh, domain, global_1, my_leaf_1based, xi, yi, zi,
                    out.max_planes, out.max_vertices
                );
                out.status_codes[local_0] = code;
                write_workspace_and_metrics(cell, local_0, xi, yi, zi, out);
            }
        );
    }
}

}

extern "C" {

int32_t typhoon_kokkos_init(int32_t device_id) {
    if (!Kokkos::is_initialized() && !Kokkos::is_finalized()) {
        Kokkos::InitializationSettings settings;
        if (device_id >= 0) {
            settings.set_device_id(device_id);
        }
        Kokkos::initialize(settings);
    }
    return Kokkos::is_initialized() ? 0 : -1;
}

void typhoon_kokkos_finalize(void) {
    if (Kokkos::is_initialized() && !Kokkos::is_finalized()) {
        Kokkos::finalize();
    }
}

int32_t typhoon_kokkos_has_cuda(void) {
#ifdef KOKKOS_ENABLE_CUDA
    return 1;
#else
    return 0;
#endif
}

int32_t typhoon_kokkos_clip_voronoi_compact(
    int32_t use_cuda,
    void* cuda_stream,
    const TyphoonLBVHView* lbvh,
    const TyphoonDomainDesc* domain,
    const TyphoonCompactOut* out
) {
    if (lbvh == nullptr || domain == nullptr || out == nullptr) {
        return -1;
    }
    if (out->n_cells <= 0) {
        return 0;
    }
    if (out->max_planes > MAX_PLANES_CAP || out->max_vertices > MAX_VERTICES_CAP) {
        return -2;
    }

    if (use_cuda != 0) {
#ifdef KOKKOS_ENABLE_CUDA
        Kokkos::Cuda exec_space = (cuda_stream != nullptr)
            ? Kokkos::Cuda(static_cast<cudaStream_t>(cuda_stream))
            : Kokkos::Cuda();
        dispatch_clip_voronoi_compact(exec_space, *lbvh, *domain, *out);
        return 0;
#else
        return -3;
#endif
    }

#ifdef KOKKOS_ENABLE_OPENMP
    Kokkos::OpenMP host_exec;
    dispatch_clip_voronoi_compact(host_exec, *lbvh, *domain, *out);
    host_exec.fence();
#else
    Kokkos::Serial host_exec;
    dispatch_clip_voronoi_compact(host_exec, *lbvh, *domain, *out);
    host_exec.fence();
#endif
    return 0;
}

int32_t typhoon_kokkos_clip_voronoi_workspace(
    int32_t use_cuda,
    void* cuda_stream,
    const TyphoonLBVHView* lbvh,
    const TyphoonDomainDesc* domain,
    const TyphoonWorkspaceOut* out
) {
    if (lbvh == nullptr || domain == nullptr || out == nullptr) {
        return -1;
    }
    if (out->n_cells <= 0) {
        return 0;
    }
    if (out->max_planes > MAX_PLANES_CAP || out->max_vertices > MAX_VERTICES_CAP) {
        return -2;
    }

    if (use_cuda != 0) {
#ifdef KOKKOS_ENABLE_CUDA
        Kokkos::Cuda exec_space = (cuda_stream != nullptr)
            ? Kokkos::Cuda(static_cast<cudaStream_t>(cuda_stream))
            : Kokkos::Cuda();
        dispatch_clip_voronoi_workspace(exec_space, *lbvh, *domain, *out);
        return 0;
#else
        return -3;
#endif
    }

#ifdef KOKKOS_ENABLE_OPENMP
    Kokkos::OpenMP host_exec;
    dispatch_clip_voronoi_workspace(host_exec, *lbvh, *domain, *out);
    host_exec.fence();
#else
    Kokkos::Serial host_exec;
    dispatch_clip_voronoi_workspace(host_exec, *lbvh, *domain, *out);
    host_exec.fence();
#endif
    return 0;
}

}
