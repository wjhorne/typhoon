#include "typhoon_kokkos_clipper.h"

#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>

namespace {

constexpr uint8_t FACE_INTERIOR = 0;
constexpr uint8_t FACE_SOLID_WALL = 1;
constexpr uint8_t FACE_PERIODIC = 2;
constexpr uint8_t FACE_OPEN = 3;

constexpr uint8_t LBVH_MASK_FLUID_OR_AMBIENT = 0x01;
constexpr uint8_t LBVH_MASK_WALL_GHOST = 0x02;

constexpr int32_t LBVH_STACK_CAP = 64;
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

KOKKOS_INLINE_FUNCTION uint32_t pack_vplanes(uint8_t p0, uint8_t p1, uint8_t p2) {
    return static_cast<uint32_t>(p0) |
           (static_cast<uint32_t>(p1) << 8) |
           (static_cast<uint32_t>(p2) << 16);
}

KOKKOS_INLINE_FUNCTION bool vplanes_has_directed_edge(
    uint32_t vp,
    uint32_t ab_packed,
    uint32_t a,
    uint32_t b
) {
    return ((vp & 0xFFFFu) == ab_packed) ||
           (((vp >> 8) & 0xFFFFu) == ab_packed) ||
           ((((vp >> 16) & 0xFFu) == a) && ((vp & 0xFFu) == b));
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

    if (Kokkos::fabs(det) < 1.0e-3) {
        const double r1 = Kokkos::fma(n1x, vx, Kokkos::fma(n1y, vy, Kokkos::fma(n1z, vz, d1)));
        const double r2 = Kokkos::fma(n2x, vx, Kokkos::fma(n2y, vy, Kokkos::fma(n2z, vz, d2)));
        const double r3 = Kokkos::fma(n3x, vx, Kokkos::fma(n3y, vy, Kokkos::fma(n3z, vz, d3)));

        vx += (r1 * c23x + r2 * c31x + r3 * c12x) * inv_det;
        vy += (r1 * c23y + r2 * c31y + r3 * c12y) * inv_det;
        vz += (r1 * c23z + r2 * c31z + r3 * c12z) * inv_det;
    }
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

struct alignas(32) LBVHNodeF32 {
    float xmin, xmax;
    float ymin, ymax;
    float zmin, zmax;
    int32_t left;
    int32_t right;
};

struct alignas(16) LBVHPointF32 {
    float x, y, z, pad;
};

struct LBVHF32Meta {
    double ox, oy, oz;
    float extent;
    float pad;
};

struct LBVHF32View {
    const LBVHNodeF32* nodes;
    const LBVHPointF32* pts;
    const LBVHF32Meta* meta;
};

KOKKOS_INLINE_FUNCTION float axis_dist_f(float q, float lo, float hi) {
    return q < lo ? (lo - q) : (q > hi ? (q - hi) : 0.0f);
}

KOKKOS_INLINE_FUNCTION float aabb_min_dist_sq_f(
    float qx, float qy, float qz,
    const LBVHNodeF32& node
) {
    const float dx = axis_dist_f(qx, node.xmin, node.xmax);
    const float dy = axis_dist_f(qy, node.ymin, node.ymax);
    const float dz = axis_dist_f(qz, node.zmin, node.zmax);
    return dx * dx + dy * dy + dz * dz;
}

KOKKOS_INLINE_FUNCTION float axis_max_clip_val_f(float a0, float a1, float b0, float b1) {
    float best = -3.4e38f;
    if (a1 >= 0.0f) {
        const float lo = a0 > 0.0f ? a0 : 0.0f;
        const float r = b1 < lo ? lo : (b1 > a1 ? a1 : b1);
        best = r * (b1 - 0.5f * r);
    }
    if (a0 <= 0.0f) {
        const float hi = a1 < 0.0f ? a1 : 0.0f;
        const float r = b0 < a0 ? a0 : (b0 > hi ? hi : b0);
        const float v = r * (b0 - 0.5f * r);
        if (v > best) {
            best = v;
        }
    }
    return best;
}

/**
 * Conservative separable AABB halfspace pruning test for an internal LBVH node.
 * Returns true iff some point in `node` can potentially clip a point inside the
 * Voronoi cell AABB `[bx0, bx1] x [by0, by1] x [bz0, bz1]` in generator-local
 * coordinates, accounting for FP32 coordinate rounding margins `delta_f`.
 */
KOKKOS_INLINE_FUNCTION bool aabb_node_can_clip_cell_f(
    float qx, float qy, float qz,
    const LBVHNodeF32& node,
    float bx0, float bx1,
    float by0, float by1,
    float bz0, float bz1,
    float rmax_f,
    float d_node_sq,
    float delta_f
) {
    const float pad_b = 2.0f * delta_f + 2.0e-5f * rmax_f;
    const float mx = axis_max_clip_val_f(node.xmin - qx - delta_f, node.xmax - qx + delta_f, bx0 - pad_b, bx1 + pad_b);
    const float my = axis_max_clip_val_f(node.ymin - qy - delta_f, node.ymax - qy + delta_f, by0 - pad_b, by1 + pad_b);
    const float mz = axis_max_clip_val_f(node.zmin - qz - delta_f, node.zmax - qz + delta_f, bz0 - pad_b, bz1 + pad_b);
    const float tol = 1.0e-5f * (rmax_f * rmax_f + d_node_sq) + 1.0e-24f;
    return (mx + my + mz + tol) > 0.0f;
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
    uint32_t vplanes[MaxV];

    static constexpr int32_t FastF32Cap = (MaxV <= 64) ? MaxV : 1;
    float fvx[FastF32Cap];
    float fvy[FastF32Cap];
    float fvz[FastF32Cap];
    float bb_xmin, bb_xmax;
    float bb_ymin, bb_ymax;
    float bb_zmin, bb_zmax;
    float rmax_f;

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

        vx[0] = lo_x; vy[0] = lo_y; vz[0] = lo_z; vplanes[0] = pack_vplanes(0, 4, 2);
        vx[1] = hi_x; vy[1] = lo_y; vz[1] = lo_z; vplanes[1] = pack_vplanes(1, 2, 4);
        vx[2] = hi_x; vy[2] = hi_y; vz[2] = lo_z; vplanes[2] = pack_vplanes(1, 4, 3);
        vx[3] = lo_x; vy[3] = hi_y; vz[3] = lo_z; vplanes[3] = pack_vplanes(0, 3, 4);
        vx[4] = lo_x; vy[4] = lo_y; vz[4] = hi_z; vplanes[4] = pack_vplanes(5, 0, 2);
        vx[5] = hi_x; vy[5] = lo_y; vz[5] = hi_z; vplanes[5] = pack_vplanes(5, 2, 1);
        vx[6] = hi_x; vy[6] = hi_y; vz[6] = hi_z; vplanes[6] = pack_vplanes(5, 1, 3);
        vx[7] = lo_x; vy[7] = hi_y; vz[7] = hi_z; vplanes[7] = pack_vplanes(5, 3, 0);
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
        rmax_f = static_cast<float>(Kokkos::sqrt(rmax_sq)) * 1.00001f;
        const float pad = 1.0e-5f * rmax_f;
        bb_xmin = static_cast<float>(lo_x) - pad;
        bb_xmax = static_cast<float>(hi_x) + pad;
        bb_ymin = static_cast<float>(lo_y) - pad;
        bb_ymax = static_cast<float>(hi_y) + pad;
        bb_zmin = static_cast<float>(lo_z) - pad;
        bb_zmax = static_cast<float>(hi_z) + pad;
        if constexpr (MaxV <= 64) {
            for (int32_t v = 0; v < 8; ++v) {
                fvx[v] = static_cast<float>(vx[v]);
                fvy[v] = static_cast<float>(vy[v]);
                fvz[v] = static_cast<float>(vz[v]);
            }
        }
    }

    KOKKOS_INLINE_FUNCTION void compact_unused_planes() {
        uint64_t used_mask = 0;
        for (int32_t v = 0; v < n_vertices; ++v) {
            const uint32_t vp = vplanes[v];
            used_mask |= (uint64_t(1) << (vp & 0xFFu));
            used_mask |= (uint64_t(1) << ((vp >> 8) & 0xFFu));
            used_mask |= (uint64_t(1) << ((vp >> 16) & 0xFFu));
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
                const uint32_t vp = vplanes[v];
                const uint32_t a = vp & 0xFFu;
                const uint32_t b = (vp >> 8) & 0xFFu;
                const uint32_t c = (vp >> 16) & 0xFFu;
                const uint8_t na = static_cast<uint8_t>(popcount64(used_mask & ((uint64_t(1) << a) - uint64_t(1))));
                const uint8_t nb = static_cast<uint8_t>(popcount64(used_mask & ((uint64_t(1) << b) - uint64_t(1))));
                const uint8_t nc = static_cast<uint8_t>(popcount64(used_mask & ((uint64_t(1) << c) - uint64_t(1))));
                vplanes[v] = pack_vplanes(na, nb, nc);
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
        int32_t max_vertices,
        uint64_t cand_hint = ~uint64_t(0)
    ) {
        if (is_empty) {
            return 0;
        }

        const int32_t eff_max_p = max_planes < MaxP ? max_planes : MaxP;
        const int32_t eff_max_v = max_vertices < MaxV ? max_vertices : MaxV;
        const int32_t nv = n_vertices;

        if constexpr (MaxV <= 64) {
            uint64_t cand = 0;
            if (cand_hint == ~uint64_t(0)) {
                for (int32_t v = 0; v < nv; ++v) {
                    if (nx_in * vx[v] + ny_in * vy[v] + nz_in * vz[v] + d_in > 0.0) {
                        cand |= (uint64_t(1) << v);
                    }
                }
            } else {
                uint64_t htmp = cand_hint;
                while (htmp != 0) {
                    const int32_t v = ctz64(htmp);
                    htmp &= (htmp - uint64_t(1));
                    if (nx_in * vx[v] + ny_in * vy[v] + nz_in * vz[v] + d_in > 0.0) {
                        cand |= (uint64_t(1) << v);
                    }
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

                const uint32_t vpv = vplanes[v];
                const uint8_t p0 = static_cast<uint8_t>(vpv & 0xFFu);
                const uint8_t p1 = static_cast<uint8_t>((vpv >> 8) & 0xFFu);
                const uint8_t p2 = static_cast<uint8_t>((vpv >> 16) & 0xFFu);
                const double vcx = vx[v];
                const double vcy = vy[v];
                const double vcz = vz[v];
                const double sc = nx * vcx + ny * vcy + nz * vcz + d;

                for (int32_t edge_slot = 0; edge_slot < 3; ++edge_slot) {
                    const uint8_t ea = edge_slot == 0 ? p0 : (edge_slot == 1 ? p1 : p2);
                    const uint8_t eb = edge_slot == 0 ? p1 : (edge_slot == 1 ? p2 : p0);
                    const uint32_t rev_ab = static_cast<uint32_t>(eb) | (static_cast<uint32_t>(ea) << 8);

                    int32_t kept_twin = -1;
                    bool has_boundary = false;

                    if (scan_clipped) {
                        bool twin_clipped = false;
                        uint64_t mb = clipped & ~(uint64_t(1) << v);
                        while (mb != 0) {
                            const int32_t c = ctz64(mb);
                            mb &= (mb - uint64_t(1));
                            if (vplanes_has_directed_edge(vplanes[c], rev_ab, eb, ea)) {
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
                            if (vplanes_has_directed_edge(vplanes[k], rev_ab, eb, ea)) {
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
                                if (vplanes_has_directed_edge(vplanes[k], rev_ab, eb, ea)) {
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
                    vplanes[slot] = pack_vplanes(ea, eb, new_plane);
                }
            }

            int32_t write_idx = 0;
            double new_rmax_sq = 0.0;
            float nx0 = std::numeric_limits<float>::infinity();
            float nx1 = -std::numeric_limits<float>::infinity();
            float ny0 = std::numeric_limits<float>::infinity();
            float ny1 = -std::numeric_limits<float>::infinity();
            float nz0 = std::numeric_limits<float>::infinity();
            float nz1 = -std::numeric_limits<float>::infinity();
            uint64_t kb = kept;
            while (kb != 0) {
                const int32_t v = ctz64(kb);
                kb &= (kb - uint64_t(1));
                const double xk = vx[v];
                const double yk = vy[v];
                const double zk = vz[v];
                const float fxk = fvx[v];
                const float fyk = fvy[v];
                const float fzk = fvz[v];
                if (write_idx != v) {
                    vx[write_idx] = xk;
                    vy[write_idx] = yk;
                    vz[write_idx] = zk;
                    vplanes[write_idx] = vplanes[v];
                    fvx[write_idx] = fxk;
                    fvy[write_idx] = fyk;
                    fvz[write_idx] = fzk;
                }
                if (fxk < nx0) nx0 = fxk;
                if (fxk > nx1) nx1 = fxk;
                if (fyk < ny0) ny0 = fyk;
                if (fyk > ny1) ny1 = fyk;
                if (fzk < nz0) nz0 = fzk;
                if (fzk > nz1) nz1 = fzk;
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
                const float fxa = static_cast<float>(xa);
                const float fya = static_cast<float>(ya);
                const float fza = static_cast<float>(za);
                vx[write_idx] = xa;
                vy[write_idx] = ya;
                vz[write_idx] = za;
                vplanes[write_idx] = vplanes[src];
                fvx[write_idx] = fxa;
                fvy[write_idx] = fya;
                fvz[write_idx] = fza;
                if (fxa < nx0) nx0 = fxa;
                if (fxa > nx1) nx1 = fxa;
                if (fya < ny0) ny0 = fya;
                if (fya > ny1) ny1 = fya;
                if (fza < nz0) nz0 = fza;
                if (fza > nz1) nz1 = fza;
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
                rmax_f = 0.0f;
            } else {
                rmax_sq = new_rmax_sq;
                const float cur_rf = Kokkos::sqrt(static_cast<float>(new_rmax_sq));
                rmax_f = cur_rf * 1.00001f;
                const float pad = 1.0e-5f * rmax_f;
                bb_xmin = nx0 - pad; bb_xmax = nx1 + pad;
                bb_ymin = ny0 - pad; bb_ymax = ny1 + pad;
                bb_zmin = nz0 - pad; bb_zmax = nz1 + pad;
                const double cur_r = static_cast<double>(cur_rf);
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

                    const uint32_t vpv = vplanes[v];
                    const uint8_t p0 = static_cast<uint8_t>(vpv & 0xFFu);
                    const uint8_t p1 = static_cast<uint8_t>((vpv >> 8) & 0xFFu);
                    const uint8_t p2 = static_cast<uint8_t>((vpv >> 16) & 0xFFu);
                    const double vcx = vx[v];
                    const double vcy = vy[v];
                    const double vcz = vz[v];
                    const double sc = nx * vcx + ny * vcy + nz * vcz + d;

                    for (int32_t edge_slot = 0; edge_slot < 3; ++edge_slot) {
                        const uint8_t ea = edge_slot == 0 ? p0 : (edge_slot == 1 ? p1 : p2);
                        const uint8_t eb = edge_slot == 0 ? p1 : (edge_slot == 1 ? p2 : p0);
                        const uint32_t rev_ab = static_cast<uint32_t>(eb) | (static_cast<uint32_t>(ea) << 8);

                        int32_t kept_twin = -1;
                        bool has_boundary = false;

                        if (scan_clipped) {
                            bool twin_clipped = false;
                            for (int32_t cw = 0; cw < 3 && !twin_clipped; ++cw) {
                                uint64_t mb = (cw == 0) ? c0 : ((cw == 1) ? c1 : c2);
                                while (mb != 0) {
                                    const int32_t c = (cw << 6) + ctz64(mb);
                                    mb &= (mb - uint64_t(1));
                                    if (c != v && vplanes_has_directed_edge(vplanes[c], rev_ab, eb, ea)) {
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
                                    if (vplanes_has_directed_edge(vplanes[k], rev_ab, eb, ea)) {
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
                                        if (vplanes_has_directed_edge(vplanes[k], rev_ab, eb, ea)) {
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
                        vplanes[slot] = pack_vplanes(ea, eb, new_plane);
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
                        vplanes[write_idx] = vplanes[v];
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
                vplanes[write_idx] = vplanes[src];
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
                rmax_f = 0.0f;
            } else {
                rmax_sq = new_rmax_sq;
                const double cur_r = Kokkos::sqrt(new_rmax_sq);
                rmax_f = static_cast<float>(cur_r) * 1.00001f;
                const double floor_s = 1.0e-12 * cell_scale;
                cell_scale = cur_r > floor_s ? cur_r : floor_s;
            }
            return 0;
        }
    }
};

KOKKOS_INLINE_FUNCTION float compute_thresh_sq_f(float rmax_f, float r_cap_f, float delta_f) {
    const float two_r = 2.0f * rmax_f;
    const float r_lim = (two_r < r_cap_f ? two_r : r_cap_f) + 4.0f * delta_f;
    return r_lim * r_lim;
}

KOKKOS_INLINE_FUNCTION double lbvh_seed_radius_sq_f(
    const LBVHF32View& lbvh_f,
    int32_t n_points,
    int32_t my_leaf_1based,
    float xi_f,
    float yi_f,
    float zi_f
) {
    float best_d2 = std::numeric_limits<float>::infinity();
    const int32_t lo = my_leaf_1based - 6 > 1 ? my_leaf_1based - 6 : 1;
    const int32_t hi = my_leaf_1based + 6 < n_points ? my_leaf_1based + 6 : n_points;

    for (int32_t l1 = lo; l1 <= hi; ++l1) {
        if (l1 == my_leaf_1based) {
            continue;
        }
        const LBVHPointF32 pt = lbvh_f.pts[l1 - 1];
        const float dx = pt.x - xi_f;
        const float dy = pt.y - yi_f;
        const float dz = pt.z - zi_f;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 1.0e-24f && d2 < best_d2) {
            best_d2 = d2;
        }
    }
    return Kokkos::isfinite(best_d2) ? static_cast<double>(best_d2) : std::numeric_limits<double>::infinity();
}

template <int32_t MaxP, int32_t MaxV>
KOKKOS_INLINE_FUNCTION int32_t clip_lbvh_leaf(
    LocalPolyhedron<MaxP, MaxV>& cell,
    const TyphoonLBVHView& lbvh,
    const LBVHF32View& lbvh_f,
    int32_t global_cell_1based,
    double qx, double qy, double qz,
    float qx_f, float qy_f, float qz_f,
    float delta_f,
    bool is_zero_shift,
    int32_t site_filter,
    int32_t leaf_1based,
    int32_t pre_lo,
    int32_t pre_hi,
    double pre_clip_sq,
    float pre_clip_f_safe,
    double r_cap_sq,
    float r_cap_f,
    double skip_below_sq,
    float skip_below_f_safe,
    int32_t max_planes,
    int32_t max_vertices
) {
    const int32_t l0 = leaf_1based - 1;
    uint64_t cand_hint = ~uint64_t(0);

    if constexpr (MaxV <= 64) {
        const LBVHPointF32 pt = lbvh_f.pts[l0];
        const float rx_f = pt.x - qx_f;
        const float ry_f = pt.y - qy_f;
        const float rz_f = pt.z - qz_f;
        const float dist_sq_f = rx_f * rx_f + ry_f * ry_f + rz_f * rz_f;

        if (is_zero_shift && pre_clip_f_safe > 0.0f && leaf_1based >= pre_lo && leaf_1based <= pre_hi && dist_sq_f < pre_clip_f_safe) {
            return 0;
        }
        const float thresh_f = compute_thresh_sq_f(cell.rmax_f, r_cap_f, delta_f);
        if (dist_sq_f > thresh_f || (skip_below_f_safe > 0.0f && dist_sq_f < skip_below_f_safe)) {
            return 0;
        }

        const float abs_sum = Kokkos::fabs(rx_f) + Kokkos::fabs(ry_f) + Kokkos::fabs(rz_f);
        const float err_f = delta_f * (3.0f * cell.rmax_f + abs_sum + 3.0f * delta_f)
                          + 1.0e-5f * (cell.rmax_f * abs_sum + dist_sq_f);
        const float half_d2_plus_err = -0.5f * dist_sq_f + err_f;
        const float aabb_max = (rx_f >= 0.0f ? rx_f * cell.bb_xmax : rx_f * cell.bb_xmin)
                             + (ry_f >= 0.0f ? ry_f * cell.bb_ymax : ry_f * cell.bb_ymin)
                             + (rz_f >= 0.0f ? rz_f * cell.bb_zmax : rz_f * cell.bb_zmin);
        if (aabb_max + half_d2_plus_err <= 0.0f) {
            return 0;
        }

        uint64_t cand = 0;
        const int32_t nv = cell.n_vertices;
        for (int32_t v = 0; v < nv; ++v) {
            if (rx_f * cell.fvx[v] + ry_f * cell.fvy[v] + rz_f * cell.fvz[v] + half_d2_plus_err > 0.0f) {
                cand |= (uint64_t(1) << v);
            }
        }
        if (cand == 0) {
            return 0;
        }
        cand_hint = cand;
    }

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

    return cell.clip_halfspace(rx, ry, rz, -0.5 * dist_sq, nbr_id, ftag, max_planes, max_vertices, cand_hint);
}

template <int32_t MaxP, int32_t MaxV>
KOKKOS_INLINE_FUNCTION int32_t clip_voronoi_lbvh_shift(
    LocalPolyhedron<MaxP, MaxV>& cell,
    const TyphoonLBVHView& lbvh,
    const LBVHF32View& lbvh_f,
    int32_t* stack_node,
    float* stack_dist,
    int32_t global_cell_1based,
    double qx, double qy, double qz,
    float qx_f, float qy_f, float qz_f,
    float delta_f,
    bool is_zero_shift,
    int32_t site_filter,
    int32_t pre_lo,
    int32_t pre_hi,
    double pre_clip_sq,
    float pre_clip_f_safe,
    double r_cap_sq,
    float r_cap_f,
    double skip_below_sq,
    float skip_below_f_safe,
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
        const float d_root = aabb_min_dist_sq_f(qx_f, qy_f, qz_f, lbvh_f.nodes[0]);
        const float thresh0 = compute_thresh_sq_f(cell.rmax_f, r_cap_f, delta_f);
        if (d_root > thresh0) {
            return 0;
        }
        curr = 1;
    }

    int32_t sp = 0;
    while (true) {
        if (curr < 0) {
            const int32_t code = clip_lbvh_leaf(
                cell, lbvh, lbvh_f, global_cell_1based, qx, qy, qz, qx_f, qy_f, qz_f, delta_f, is_zero_shift,
                site_filter, -curr, pre_lo, pre_hi, pre_clip_sq, pre_clip_f_safe,
                r_cap_sq, r_cap_f, skip_below_sq, skip_below_f_safe, max_planes, max_vertices
            );
            if (code != 0 || cell.is_empty) {
                return code;
            }
        } else {
            const float thresh = compute_thresh_sq_f(cell.rmax_f, r_cap_f, delta_f);
            const float aabb_gate = 0.25f * cell.rmax_f * cell.rmax_f;
            const LBVHNodeF32 cnode = lbvh_f.nodes[curr - 1];
            const int32_t lc = cnode.left;
            const int32_t rc = cnode.right;

            float dl = std::numeric_limits<float>::infinity();
            bool visit_l = false;
            if (lc < 0) {
                const LBVHPointF32 pt = lbvh_f.pts[-lc - 1];
                const float dx_l = pt.x - qx_f;
                const float dy_l = pt.y - qy_f;
                const float dz_l = pt.z - qz_f;
                dl = dx_l * dx_l + dy_l * dy_l + dz_l * dz_l;
                visit_l = (dl <= thresh) && (dl >= skip_below_f_safe);
            } else {
                const int32_t lc0 = lc - 1;
                if (req_mask == 0 || (lbvh.node_mask[lc0] & req_mask) != 0) {
                    const LBVHNodeF32& ln = lbvh_f.nodes[lc0];
                    dl = aabb_min_dist_sq_f(qx_f, qy_f, qz_f, ln);
                    visit_l = (dl <= thresh) && (dl <= aabb_gate || aabb_node_can_clip_cell_f(
                        qx_f, qy_f, qz_f, ln,
                        cell.bb_xmin, cell.bb_xmax, cell.bb_ymin, cell.bb_ymax, cell.bb_zmin, cell.bb_zmax,
                        cell.rmax_f, dl, delta_f
                    ));
                }
            }

            float dr = std::numeric_limits<float>::infinity();
            bool visit_r = false;
            if (rc < 0) {
                const LBVHPointF32 pt = lbvh_f.pts[-rc - 1];
                const float dx_r = pt.x - qx_f;
                const float dy_r = pt.y - qy_f;
                const float dz_r = pt.z - qz_f;
                dr = dx_r * dx_r + dy_r * dy_r + dz_r * dz_r;
                visit_r = (dr <= thresh) && (dr >= skip_below_f_safe);
            } else {
                const int32_t rc0 = rc - 1;
                if (req_mask == 0 || (lbvh.node_mask[rc0] & req_mask) != 0) {
                    const LBVHNodeF32& rn = lbvh_f.nodes[rc0];
                    dr = aabb_min_dist_sq_f(qx_f, qy_f, qz_f, rn);
                    visit_r = (dr <= thresh) && (dr <= aabb_gate || aabb_node_can_clip_cell_f(
                        qx_f, qy_f, qz_f, rn,
                        cell.bb_xmin, cell.bb_xmax, cell.bb_ymin, cell.bb_ymax, cell.bb_zmin, cell.bb_zmax,
                        cell.rmax_f, dr, delta_f
                    ));
                }
            }

            if (visit_l && visit_r) {
                int32_t near_c, far_c;
                float far_d;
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
        const float thresh_pop = compute_thresh_sq_f(cell.rmax_f, r_cap_f, delta_f);
        while (sp > 0) {
            --sp;
            const int32_t cand = stack_node[sp];
            if (stack_dist[sp] <= thresh_pop) {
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
    const LBVHF32View& lbvh_f,
    const TyphoonDomainDesc& domain,
    int32_t* stack_node,
    float* stack_dist,
    int32_t global_cell_1based,
    double xi, double yi, double zi,
    double ox, double oy, double oz,
    float domain_extent_f,
    double lx, double ly, double lz,
    int32_t site_filter,
    int32_t pre_lo,
    int32_t pre_hi,
    double pre_clip_sq,
    float pre_clip_f_safe,
    double r_cap_sq,
    float r_cap_f,
    double skip_below,
    int32_t max_planes,
    int32_t max_vertices
) {
    const int32_t n_sx = domain.periodic_x ? 3 : 1;
    const int32_t n_sy = domain.periodic_y ? 3 : 1;
    const int32_t n_sz = domain.periodic_z ? 3 : 1;
    const LBVHNodeF32 root_node = (lbvh.n_points >= 2) ? lbvh_f.nodes[0] : LBVHNodeF32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0};
    const float skip_r_raw = skip_below > 0.0 ? Kokkos::sqrt(static_cast<float>(skip_below)) : 0.0f;

    for (int32_t iz = 0; iz < n_sz; ++iz) {
        const int32_t sz = iz == 0 ? 0 : (iz == 1 ? -1 : 1);
        const double qz = zi - static_cast<double>(sz) * lz;
        const float qz_f = static_cast<float>(qz - oz);
        if (sz != 0 && lbvh.n_points >= 2) {
            const float dz_f = axis_dist_f(qz_f, root_node.zmin, root_node.zmax);
            const float df_z = 2.0e-6f * (domain_extent_f + Kokkos::fabs(qz_f)) + 1.0e-30f;
            if (dz_f * dz_f > compute_thresh_sq_f(cell.rmax_f, r_cap_f, df_z)) {
                continue;
            }
        }
        for (int32_t iy = 0; iy < n_sy; ++iy) {
            const int32_t sy = iy == 0 ? 0 : (iy == 1 ? -1 : 1);
            const double qy = yi - static_cast<double>(sy) * ly;
            const float qy_f = static_cast<float>(qy - oy);
            if (sy != 0 && lbvh.n_points >= 2) {
                const float dy_f = axis_dist_f(qy_f, root_node.ymin, root_node.ymax);
                const float df_y = 2.0e-6f * (domain_extent_f + Kokkos::fabs(qy_f)) + 1.0e-30f;
                if (dy_f * dy_f > compute_thresh_sq_f(cell.rmax_f, r_cap_f, df_y)) {
                    continue;
                }
            }
            for (int32_t ix = 0; ix < n_sx; ++ix) {
                const int32_t sx = ix == 0 ? 0 : (ix == 1 ? -1 : 1);
                const double qx = xi - static_cast<double>(sx) * lx;
                const float qx_f = static_cast<float>(qx - ox);
                const float delta_f = 2.0e-6f * (domain_extent_f + Kokkos::fabs(qx_f) + Kokkos::fabs(qy_f) + Kokkos::fabs(qz_f)) + 1.0e-30f;
                if (sx != 0 && lbvh.n_points >= 2) {
                    const float dx_f = axis_dist_f(qx_f, root_node.xmin, root_node.xmax);
                    if (dx_f * dx_f > compute_thresh_sq_f(cell.rmax_f, r_cap_f, delta_f)) {
                        continue;
                    }
                }
                const float sr_safe = skip_r_raw - 4.0f * delta_f;
                const float skip_below_f_safe = sr_safe > 0.0f ? (sr_safe * sr_safe) : 0.0f;
                const bool is_zero = (sx == 0) && (sy == 0) && (sz == 0);
                const int32_t code = clip_voronoi_lbvh_shift(
                    cell, lbvh, lbvh_f, stack_node, stack_dist, global_cell_1based,
                    qx, qy, qz, qx_f, qy_f, qz_f, delta_f, is_zero, site_filter,
                    pre_lo, pre_hi, pre_clip_sq, pre_clip_f_safe,
                    r_cap_sq, r_cap_f, skip_below, skip_below_f_safe, max_planes, max_vertices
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
    const LBVHF32View& lbvh_f,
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
        cell.rmax_f = 0.0f;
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
    float stack_dist[LBVH_STACK_CAP];

    const LBVHF32Meta meta = lbvh_f.meta[0];
    const double ox = meta.ox;
    const double oy = meta.oy;
    const double oz = meta.oz;
    const float domain_extent_f = meta.extent;
    const float xi_f = static_cast<float>(xi - ox);
    const float yi_f = static_cast<float>(yi - oy);
    const float zi_f = static_cast<float>(zi - oz);
    const float delta0_f = 2.0e-6f * (domain_extent_f + Kokkos::fabs(xi_f) + Kokkos::fabs(yi_f) + Kokkos::fabs(zi_f)) + 1.0e-30f;

    const int32_t all_sites_filter = 0;
    double needed_sq = 4.0 * cell.rmax_sq * (1.0 + 1.0e-12);
    double r_cap_sq = needed_sq;
    int32_t pre_lo = 1;
    int32_t pre_hi = 0;
    double pre_clip_sq = 0.0;
    float pre_clip_f_safe = 0.0f;

    const double d_seed_sq = lbvh_seed_radius_sq_f(lbvh_f, lbvh.n_points, my_leaf_1based, xi_f, yi_f, zi_f);
    if (Kokkos::isfinite(d_seed_sq)) {
        const double seeded = 3.5 * d_seed_sq;
        r_cap_sq = seeded < needed_sq ? seeded : needed_sq;
        pre_lo = my_leaf_1based - 6 > 1 ? my_leaf_1based - 6 : 1;
        pre_hi = my_leaf_1based + 6 < lbvh.n_points ? my_leaf_1based + 6 : lbvh.n_points;
        pre_clip_sq = r_cap_sq;
        const float pre_r_f = Kokkos::sqrt(static_cast<float>(pre_clip_sq));
        const float pre_r_safe = pre_r_f - 4.0f * delta0_f;
        pre_clip_f_safe = pre_r_safe > 0.0f ? (pre_r_safe * pre_r_safe) : 0.0f;
        for (int32_t l1 = pre_lo; l1 <= pre_hi; ++l1) {
            if (l1 == my_leaf_1based) {
                continue;
            }
            const int32_t code = clip_lbvh_leaf(
                cell, lbvh, lbvh_f, global_cell_1based, xi, yi, zi, xi_f, yi_f, zi_f, delta0_f, true,
                all_sites_filter, l1, 1, 0, 0.0, 0.0f,
                pre_clip_sq, pre_r_f, 0.0, 0.0f, max_planes, max_vertices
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
        const float r_cap_f = Kokkos::sqrt(static_cast<float>(r_cap_sq)) * 1.00001f;
        const int32_t code = clip_voronoi_lbvh_all_shifts(
            cell, lbvh, lbvh_f, domain, stack_node, stack_dist, global_cell_1based,
            xi, yi, zi, ox, oy, oz, domain_extent_f, lx, ly, lz, all_sites_filter,
            pre_lo, pre_hi, pre_clip_sq, pre_clip_f_safe, r_cap_sq, r_cap_f, skip_below, max_planes, max_vertices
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

template <int32_t MaxP, int32_t MaxV, bool ExtractGraph>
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
        if constexpr (ExtractGraph) {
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
        const uint32_t vp = cell.vplanes[v];
        const uint8_t p0 = static_cast<uint8_t>(vp & 0xFFu);
        const uint8_t p1 = static_cast<uint8_t>((vp >> 8) & 0xFFu);
        const uint8_t p2 = static_cast<uint8_t>((vp >> 16) & 0xFFu);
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

    constexpr int32_t OwnedCap = ExtractGraph ? MaxP : 1;
    uint8_t owned_p[OwnedCap];
    double owned_area[OwnedCap];
    double owned_cx[OwnedCap];
    double owned_cy[OwnedCap];
    double owned_cz[OwnedCap];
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

        const double pnx = ExtractGraph ? cell.pnx[p] : 0.0;
        const double pny = ExtractGraph ? cell.pny[p] : 0.0;
        const double pnz = ExtractGraph ? cell.pnz[p] : 0.0;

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

                const double sum_x = v0x + v1x + v2x;
                const double sum_y = v0y + v1y + v2y;
                const double sum_z = v0z + v1z + v2z;

                if constexpr (ExtractGraph) {
                    af_x += tx;
                    af_y += ty;
                    af_z += tz;
                    const double tri_area = tx * pnx + ty * pny + tz * pnz;
                    af_signed += tri_area;
                    fm_x += tri_area * (sum_x / 3.0);
                    fm_y += tri_area * (sum_y / 3.0);
                    fm_z += tri_area * (sum_z / 3.0);
                }

                const double tet_vol = (v0x * tx + v0y * ty + v0z * tz) / 3.0;
                cell_vol += tet_vol;
                cell_mx += 0.25 * tet_vol * sum_x;
                cell_my += 0.25 * tet_vol * sum_y;
                cell_mz += 0.25 * tet_vol * sum_z;
            }

            v_prev = v_next;
            curr_r = next_r;
        }

        if constexpr (ExtractGraph) {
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

    if constexpr (ExtractGraph) {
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
        const uint32_t vp = cell.vplanes[v];
        out.vert_x[idx] = cell.vx[v];
        out.vert_y[idx] = cell.vy[v];
        out.vert_z[idx] = cell.vz[v];
        out.vert_p1[idx] = static_cast<int32_t>(vp & 0xFFu) + 1;
        out.vert_p2[idx] = static_cast<int32_t>((vp >> 8) & 0xFFu) + 1;
        out.vert_p3[idx] = static_cast<int32_t>((vp >> 16) & 0xFFu) + 1;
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
        const uint32_t vp = cell.vplanes[v];
        const uint8_t p0 = static_cast<uint8_t>(vp & 0xFFu);
        const uint8_t p1 = static_cast<uint8_t>((vp >> 8) & 0xFFu);
        const uint8_t p2 = static_cast<uint8_t>((vp >> 16) & 0xFFu);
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

KOKKOS_INLINE_FUNCTION double fast_rcp_d(double a) {
    const double abs_a = Kokkos::fabs(a);
    if (abs_a < 1.0e-30 || abs_a > 1.0e30) {
        return 1.0 / a;
    }
#if defined(__CUDA_ARCH__)
    double y = static_cast<double>(__frcp_rn(static_cast<float>(a)));
#else
    double y = static_cast<double>(1.0f / static_cast<float>(a));
#endif
    y = y * (2.0 - a * y);
    y = y * (2.0 - a * y);
    return y;
}

KOKKOS_INLINE_FUNCTION double fast_rsqrt_d(double a) {
    if (a < 1.0e-30 || a > 1.0e30) {
        return 1.0 / Kokkos::sqrt(a);
    }
#if defined(__CUDA_ARCH__)
    double y = static_cast<double>(rsqrtf(static_cast<float>(a)));
#else
    double y = static_cast<double>(1.0f / Kokkos::sqrt(static_cast<float>(a)));
#endif
    const double half_a = 0.5 * a;
    y = y * (1.5 - half_a * y * y);
    y = y * (1.5 - half_a * y * y);
    return y;
}

KOKKOS_INLINE_FUNCTION uint8_t encode_periodic_shift(int32_t sx, int32_t sy, int32_t sz) {
    return static_cast<uint8_t>((sx + 1) + 3 * (sy + 1) + 9 * (sz + 1));
}

KOKKOS_INLINE_FUNCTION void decode_periodic_shift(uint8_t code, int32_t& sx, int32_t& sy, int32_t& sz) {
    const int32_t c = static_cast<int32_t>(code);
    sx = (c % 3) - 1;
    sy = ((c / 3) % 3) - 1;
    sz = (c / 9) - 1;
}

KOKKOS_INLINE_FUNCTION bool reconstruct_exact_plane_unnorm_d(
    int32_t psrc,
    uint8_t pshift,
    const TyphoonLBVHView& lbvh,
    const TyphoonDomainDesc& domain,
    double xi, double yi, double zi,
    double lx, double ly, double lz,
    double lo_x, double hi_x, double lo_y, double hi_y, double lo_z, double hi_z,
    double& nx, double& ny, double& nz, double& d
) {
    if (psrc >= 0) {
        int32_t sx, sy, sz;
        decode_periodic_shift(pshift, sx, sy, sz);
        const double qx = xi - static_cast<double>(sx) * lx;
        const double qy = yi - static_cast<double>(sy) * ly;
        const double qz = zi - static_cast<double>(sz) * lz;
        const double rx = lbvh.sorted_x[psrc] - qx;
        const double ry = lbvh.sorted_y[psrc] - qy;
        const double rz = lbvh.sorted_z[psrc] - qz;
        const double dist_sq = rx * rx + ry * ry + rz * rz;
        if (dist_sq <= 1.0e-28) {
            return false;
        }
        nx = rx;
        ny = ry;
        nz = rz;
        d = -0.5 * dist_sq;
        return true;
    }
    if (psrc >= -6) {
        const int32_t bp = -(psrc + 1);
        if (bp == 0)      { nx = -1.0; ny =  0.0; nz =  0.0; d =  lo_x; }
        else if (bp == 1) { nx =  1.0; ny =  0.0; nz =  0.0; d = -hi_x; }
        else if (bp == 2) { nx =  0.0; ny = -1.0; nz =  0.0; d =  lo_y; }
        else if (bp == 3) { nx =  0.0; ny =  1.0; nz =  0.0; d = -hi_y; }
        else if (bp == 4) { nx =  0.0; ny =  0.0; nz = -1.0; d =  lo_z; }
        else              { nx =  0.0; ny =  0.0; nz =  1.0; d = -hi_z; }
        return true;
    }
    if (psrc > -10000) {
        const int32_t idx = -(psrc + 100);
        const TyphoonPortalPlane& p = domain.extra_portals[idx];
        const double n2 = p.nx * p.nx + p.ny * p.ny + p.nz * p.nz;
        if (n2 <= 1.0e-28) {
            return false;
        }
        nx = p.nx;
        ny = p.ny;
        nz = p.nz;
        d = p.nx * xi + p.ny * yi + p.nz * zi + p.d;
        return true;
    }
    if (psrc > -20000) {
        const int32_t idx = -(psrc + 10000);
        double phi, gx, gy, gz;
        eval_sdf_primitive(domain.sdf_prims[idx], xi, yi, zi, phi, gx, gy, gz);
        const double n2 = gx * gx + gy * gy + gz * gz;
        if (n2 <= 1.0e-28) {
            return false;
        }
        nx = -gx;
        ny = -gy;
        nz = -gz;
        d = -phi;
        return true;
    }
    const int32_t idx = -(psrc + 20000);
    double phi, gx, gy, gz;
    eval_sdf_primitive(domain.sdf_prims[idx], xi, yi, zi, phi, gx, gy, gz);
    const double mx = xi - 2.0 * phi * gx;
    const double my = yi - 2.0 * phi * gy;
    const double mz = zi - 2.0 * phi * gz;
    const double rx = mx - xi;
    const double ry = my - yi;
    const double rz = mz - zi;
    const double dist_sq = rx * rx + ry * ry + rz * rz;
    if (dist_sq <= 1.0e-28) {
        return false;
    }
    nx = rx;
    ny = ry;
    nz = rz;
    d = -0.5 * dist_sq;
    return true;
}

KOKKOS_INLINE_FUNCTION bool intersect_three_planes_f32(
    float n1x, float n1y, float n1z, float d1,
    float n2x, float n2y, float n2z, float d2,
    float n3x, float n3y, float n3z, float d3,
    float& vx, float& vy, float& vz,
    float& verr_out
) {
    const float c23x = n2y * n3z - n2z * n3y;
    const float c23y = n2z * n3x - n2x * n3z;
    const float c23z = n2x * n3y - n2y * n3x;

    const float det = n1x * c23x + n1y * c23y + n1z * c23z;
    const float abs_det = Kokkos::fabs(det);
    if (abs_det < 1.0e-4f) {
        vx = 0.0f;
        vy = 0.0f;
        vz = 0.0f;
        verr_out = 0.0f;
        return false;
    }

    const float c31x = n3y * n1z - n3z * n1y;
    const float c31y = n3z * n1x - n3x * n1z;
    const float c31z = n3x * n1y - n3y * n1x;

    const float c12x = n1y * n2z - n1z * n2y;
    const float c12y = n1z * n2x - n1x * n2z;
    const float c12z = n1x * n2y - n1y * n2x;

    const float inv_det = -1.0f / det;
    vx = (d1 * c23x + d2 * c31x + d3 * c12x) * inv_det;
    vy = (d1 * c23y + d2 * c31y + d3 * c12y) * inv_det;
    vz = (d1 * c23z + d2 * c31z + d3 * c12z) * inv_det;
    const float v_mag = Kokkos::fabs(vx) + Kokkos::fabs(vy) + Kokkos::fabs(vz);
    const float d_mag = Kokkos::fabs(d1) + Kokkos::fabs(d2) + Kokkos::fabs(d3);
    verr_out = 4.0e-6f * (v_mag + d_mag) / abs_det + 1.0e-30f;
    return Kokkos::isfinite(vx) && Kokkos::isfinite(vy) && Kokkos::isfinite(vz);
}

KOKKOS_INLINE_FUNCTION bool reconstruct_exact_plane_d(
    int32_t psrc,
    uint8_t pshift,
    const TyphoonLBVHView& lbvh,
    const TyphoonDomainDesc& domain,
    double xi, double yi, double zi,
    double lx, double ly, double lz,
    double lo_x, double hi_x, double lo_y, double hi_y, double lo_z, double hi_z,
    double& nx, double& ny, double& nz, double& d
) {
    if (!reconstruct_exact_plane_unnorm_d(
            psrc, pshift, lbvh, domain, xi, yi, zi, lx, ly, lz,
            lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, nx, ny, nz, d)) {
        return false;
    }
    if (psrc >= -6 && psrc < 0) {
        return true;
    }
    const double n2 = nx * nx + ny * ny + nz * nz;
    if (n2 <= 1.0e-28) {
        return false;
    }
    const double inv_n = fast_rsqrt_d(n2);
    nx *= inv_n;
    ny *= inv_n;
    nz *= inv_n;
    d *= inv_n;
    return true;
}

KOKKOS_INLINE_FUNCTION void reconstruct_plane_nbr_tag(
    int32_t psrc,
    uint8_t pshift,
    const TyphoonLBVHView& lbvh,
    const TyphoonDomainDesc& domain,
    int32_t global_cell_1based,
    int32_t& nbr,
    uint8_t& tag
) {
    if (psrc >= 0) {
        const int32_t k1 = lbvh.sorted_indices[psrc];
        const bool is_zero_shift = (pshift == encode_periodic_shift(0, 0, 0));
        if (k1 > lbvh.n_fluid_and_wall) {
            nbr = 0;
            tag = FACE_OPEN;
        } else if (k1 > lbvh.n_fluid) {
            nbr = -k1;
            tag = FACE_SOLID_WALL;
        } else if (!is_zero_shift) {
            nbr = k1;
            tag = FACE_PERIODIC;
        } else {
            nbr = k1;
            tag = FACE_INTERIOR;
        }
        return;
    }
    if (psrc >= -6) {
        const int32_t bp = -(psrc + 1);
        if (bp == 0)      { nbr = domain.periodic_x ? global_cell_1based : 0; tag = domain.tag_xmin; }
        else if (bp == 1) { nbr = domain.periodic_x ? global_cell_1based : 0; tag = domain.tag_xmax; }
        else if (bp == 2) { nbr = domain.periodic_y ? global_cell_1based : 0; tag = domain.tag_ymin; }
        else if (bp == 3) { nbr = domain.periodic_y ? global_cell_1based : 0; tag = domain.tag_ymax; }
        else if (bp == 4) { nbr = domain.periodic_z ? global_cell_1based : 0; tag = domain.tag_zmin; }
        else              { nbr = domain.periodic_z ? global_cell_1based : 0; tag = domain.tag_zmax; }
        return;
    }
    if (psrc > -10000) {
        const int32_t idx = -(psrc + 100);
        nbr = 0;
        tag = domain.extra_portals[idx].tag;
        return;
    }
    if (psrc > -20000) {
        nbr = 0;
        tag = FACE_SOLID_WALL;
        return;
    }
    nbr = -global_cell_1based;
    tag = FACE_SOLID_WALL;
}

KOKKOS_INLINE_FUNCTION bool intersect_three_planes_fast(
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

    const double inv_det = -fast_rcp_d(det);
    vx = (d1 * c23x + d2 * c31x + d3 * c12x) * inv_det;
    vy = (d1 * c23y + d2 * c31y + d3 * c12y) * inv_det;
    vz = (d1 * c23z + d2 * c31z + d3 * c12z) * inv_det;
    return true;
}

template <typename ExecSpace>
inline void zero_fb_count(const ExecSpace& exec_space, int32_t* ptr) {
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr (std::is_same_v<ExecSpace, Kokkos::Cuda>) {
        cudaMemsetAsync(ptr, 0, sizeof(int32_t), exec_space.cuda_stream());
    } else
#endif
    {
        ptr[0] = 0;
    }
}

template <typename ExecSpace>
inline int32_t read_fb_count(const ExecSpace& exec_space, const int32_t* ptr) {
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr (std::is_same_v<ExecSpace, Kokkos::Cuda>) {
        int32_t val = 0;
        cudaMemcpyAsync(&val, ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, exec_space.cuda_stream());
        cudaStreamSynchronize(exec_space.cuda_stream());
        return val;
    } else
#endif
    {
        exec_space.fence();
        return ptr[0];
    }
}

template <typename ExecSpace>
struct PersistentFallbackPool {
    Kokkos::View<int32_t*, ExecSpace> d_count;
    Kokkos::View<int32_t*, ExecSpace> d_cells;
    Kokkos::View<int32_t*, ExecSpace> d_count2;
    Kokkos::View<int32_t*, ExecSpace> d_cells2;
    Kokkos::View<LBVHNodeF32*, ExecSpace> d_lbvh_nodes;
    Kokkos::View<LBVHPointF32*, ExecSpace> d_lbvh_pts;
    Kokkos::View<LBVHF32Meta*, ExecSpace> d_lbvh_meta;
    int32_t capacity = 0;
    int32_t capacity2 = 0;
    int32_t lbvh_pt_cap = 0;

    void ensure(const ExecSpace& exec_space, int32_t min_cap) {
        if (!d_count.is_allocated()) {
            d_count = Kokkos::View<int32_t*, ExecSpace>(Kokkos::view_alloc(exec_space, Kokkos::WithoutInitializing, "typhoon_fb_count"), 1);
        }
        if (!d_count2.is_allocated()) {
            d_count2 = Kokkos::View<int32_t*, ExecSpace>(Kokkos::view_alloc(exec_space, Kokkos::WithoutInitializing, "typhoon_fb_count2"), 1);
        }
        if (capacity < min_cap) {
            int32_t new_cap = min_cap > 4096 ? min_cap : 4096;
            d_cells = Kokkos::View<int32_t*, ExecSpace>(Kokkos::view_alloc(exec_space, Kokkos::WithoutInitializing, "typhoon_fb_cells"), new_cap);
            capacity = new_cap;
        }
        if (capacity2 < 4096) {
            d_cells2 = Kokkos::View<int32_t*, ExecSpace>(Kokkos::view_alloc(exec_space, Kokkos::WithoutInitializing, "typhoon_fb_cells2"), 4096);
            capacity2 = 4096;
        }
        zero_fb_count(exec_space, d_count.data());
    }

    LBVHF32View prepare_lbvh_f32(const ExecSpace& exec_space, const TyphoonLBVHView& lbvh) {
        const int32_t n_pts = lbvh.n_points > 0 ? lbvh.n_points : 1;
        if (!d_lbvh_meta.is_allocated()) {
            d_lbvh_meta = Kokkos::View<LBVHF32Meta*, ExecSpace>(Kokkos::view_alloc(exec_space, Kokkos::WithoutInitializing, "typhoon_lbvh_meta"), 1);
        }
        if (lbvh_pt_cap < n_pts) {
            int32_t new_cap = n_pts > 4096 ? n_pts : 4096;
            d_lbvh_pts = Kokkos::View<LBVHPointF32*, ExecSpace>(Kokkos::view_alloc(exec_space, Kokkos::WithoutInitializing, "typhoon_lbvh_pts"), new_cap);
            d_lbvh_nodes = Kokkos::View<LBVHNodeF32*, ExecSpace>(Kokkos::view_alloc(exec_space, Kokkos::WithoutInitializing, "typhoon_lbvh_nodes"), new_cap);
            lbvh_pt_cap = new_cap;
        }

        LBVHNodeF32* nodes_ptr = d_lbvh_nodes.data();
        LBVHPointF32* pts_ptr = d_lbvh_pts.data();
        LBVHF32Meta* meta_ptr = d_lbvh_meta.data();

        if (lbvh.n_points <= 0) {
            Kokkos::parallel_for(
                "typhoon_kokkos_prep_lbvh_f32_empty",
                Kokkos::RangePolicy<ExecSpace>(exec_space, 0, 1),
                KOKKOS_LAMBDA(const int32_t) {
                    meta_ptr[0] = LBVHF32Meta{0.0, 0.0, 0.0, 1.0f, 0.0f};
                }
            );
        } else {
            const int32_t n_int = lbvh.n_points - 1;
            Kokkos::parallel_for(
                "typhoon_kokkos_prep_lbvh_f32",
                Kokkos::RangePolicy<ExecSpace>(exec_space, 0, lbvh.n_points),
                KOKKOS_LAMBDA(const int32_t i) {
                    double ox = 0.0, oy = 0.0, oz = 0.0;
                    float extent = 1.0f;
                    if (n_int > 0) {
                        const double x0 = lbvh.bbox_xmin[0];
                        const double x1 = lbvh.bbox_xmax[0];
                        const double y0 = lbvh.bbox_ymin[0];
                        const double y1 = lbvh.bbox_ymax[0];
                        const double z0 = lbvh.bbox_zmin[0];
                        const double z1 = lbvh.bbox_zmax[0];
                        ox = 0.5 * (x0 + x1);
                        oy = 0.5 * (y0 + y1);
                        oz = 0.5 * (z0 + z1);
                        const double ex = x1 - x0;
                        const double ey = y1 - y0;
                        const double ez = z1 - z0;
                        const double em = ex > ey ? (ex > ez ? ex : ez) : (ey > ez ? ey : ez);
                        extent = static_cast<float>(em > 1.0 ? em : 1.0);
                    } else {
                        ox = lbvh.sorted_x[0];
                        oy = lbvh.sorted_y[0];
                        oz = lbvh.sorted_z[0];
                        extent = 1.0f;
                    }
                    if (i == 0) {
                        meta_ptr[0] = LBVHF32Meta{ox, oy, oz, extent, 0.0f};
                    }
                    pts_ptr[i] = LBVHPointF32{
                        static_cast<float>(lbvh.sorted_x[i] - ox),
                        static_cast<float>(lbvh.sorted_y[i] - oy),
                        static_cast<float>(lbvh.sorted_z[i] - oz),
                        0.0f
                    };
                    if (i < n_int) {
                        const float pad = 2.0e-6f * extent;
                        nodes_ptr[i] = LBVHNodeF32{
                            static_cast<float>(lbvh.bbox_xmin[i] - ox) - pad,
                            static_cast<float>(lbvh.bbox_xmax[i] - ox) + pad,
                            static_cast<float>(lbvh.bbox_ymin[i] - oy) - pad,
                            static_cast<float>(lbvh.bbox_ymax[i] - oy) + pad,
                            static_cast<float>(lbvh.bbox_zmin[i] - oz) - pad,
                            static_cast<float>(lbvh.bbox_zmax[i] - oz) + pad,
                            lbvh.left_child[i],
                            lbvh.right_child[i]
                        };
                    }
                }
            );
        }

        return LBVHF32View{nodes_ptr, pts_ptr, meta_ptr};
    }

    void release() {
        d_count = Kokkos::View<int32_t*, ExecSpace>();
        d_cells = Kokkos::View<int32_t*, ExecSpace>();
        d_count2 = Kokkos::View<int32_t*, ExecSpace>();
        d_cells2 = Kokkos::View<int32_t*, ExecSpace>();
        d_lbvh_nodes = Kokkos::View<LBVHNodeF32*, ExecSpace>();
        d_lbvh_pts = Kokkos::View<LBVHPointF32*, ExecSpace>();
        d_lbvh_meta = Kokkos::View<LBVHF32Meta*, ExecSpace>();
        capacity = 0;
        capacity2 = 0;
        lbvh_pt_cap = 0;
    }
};

#ifdef KOKKOS_ENABLE_CUDA
struct CachedCudaExec {
    cudaStream_t stream = nullptr;
    bool has_exec = false;
    std::unique_ptr<Kokkos::Cuda> exec;

    const Kokkos::Cuda& get(void* raw_stream) {
        cudaStream_t target = static_cast<cudaStream_t>(raw_stream);
        if (!has_exec || stream != target) {
            if (target != nullptr) {
                exec = std::make_unique<Kokkos::Cuda>(target);
            } else {
                exec = std::make_unique<Kokkos::Cuda>();
            }
            stream = target;
            has_exec = true;
        }
        return *exec;
    }

    void release() {
        exec.reset();
        stream = nullptr;
        has_exec = false;
    }
};

CachedCudaExec g_cached_cuda_exec;
PersistentFallbackPool<Kokkos::Cuda> g_cuda_fb_pool;
#endif
#ifdef KOKKOS_ENABLE_OPENMP
PersistentFallbackPool<Kokkos::OpenMP> g_host_fb_pool;
#else
PersistentFallbackPool<Kokkos::Serial> g_host_fb_pool;
#endif

template <typename ExecSpace>
struct FastRangePolicySelector {
    using type = Kokkos::RangePolicy<ExecSpace>;
};

#ifdef KOKKOS_ENABLE_CUDA
template <>
struct FastRangePolicySelector<Kokkos::Cuda> {
    using type = Kokkos::RangePolicy<Kokkos::Cuda>;
};
#endif

#ifdef KOKKOS_ENABLE_CUDA
constexpr int32_t WARPS_PER_BLOCK = 4;
constexpr int32_t WARP_LBVH_STACK_CAP = 80;
constexpr int32_t WARP_TMP_APPEND_CAP = 24;
constexpr int32_t WARP_MAX_FACE_DEG = 16;

struct WarpCellSmem {
    double pnx[FAST_PLANES_CAP];
    double pny[FAST_PLANES_CAP];
    double pnz[FAST_PLANES_CAP];
    double pd[FAST_PLANES_CAP];
    double vx[FAST_VERTICES_CAP];
    double vy[FAST_VERTICES_CAP];
    double vz[FAST_VERTICES_CAP];
    double tmp_vx[WARP_TMP_APPEND_CAP];
    double tmp_vy[WARP_TMP_APPEND_CAP];
    double tmp_vz[WARP_TMP_APPEND_CAP];
    double rmax_sq;
    double cell_scale;
    uint32_t vplanes[FAST_VERTICES_CAP];
    uint32_t tmp_vp[WARP_TMP_APPEND_CAP];
    int32_t pnbr[FAST_PLANES_CAP];
    int32_t stack_node[WARP_LBVH_STACK_CAP];
    float stack_dist[WARP_LBVH_STACK_CAP];
    float bb_xmin, bb_xmax;
    float bb_ymin, bb_ymax;
    float bb_zmin, bb_zmax;
    float rmax_f;
    int32_t n_planes;
    int32_t n_vertices;
    uint8_t ptag[FAST_PLANES_CAP];
    uint8_t c_list[FAST_VERTICES_CAP];
    bool is_empty;
};

__device__ __forceinline__ double warp_reduce_sum_d(double v) {
    for (int32_t off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_max_d(double v) {
    for (int32_t off = 16; off > 0; off >>= 1) {
        const double o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_min_f(float v) {
    for (int32_t off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o < v) v = o;
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f(float v) {
    for (int32_t off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_reduce_or_u64(uint64_t v) {
    unsigned long long ull = static_cast<unsigned long long>(v);
    for (int32_t off = 16; off > 0; off >>= 1) {
        ull |= __shfl_xor_sync(0xFFFFFFFFu, ull, off);
    }
    return static_cast<uint64_t>(ull);
}

__device__ __forceinline__ void warp_init_box_bounds(
    WarpCellSmem& sh,
    int32_t lane,
    double lo_x, double hi_x,
    double lo_y, double hi_y,
    double lo_z, double hi_z,
    uint8_t tag_xmin, uint8_t tag_xmax,
    uint8_t tag_ymin, uint8_t tag_ymax,
    uint8_t tag_zmin, uint8_t tag_zmax,
    int32_t nbr_x, int32_t nbr_y, int32_t nbr_z
) {
    if (lane == 0) {
        sh.pnx[0] = -1.0; sh.pny[0] =  0.0; sh.pnz[0] =  0.0; sh.pd[0] =  lo_x; sh.pnbr[0] = nbr_x; sh.ptag[0] = tag_xmin;
        sh.pnx[1] =  1.0; sh.pny[1] =  0.0; sh.pnz[1] =  0.0; sh.pd[1] = -hi_x; sh.pnbr[1] = nbr_x; sh.ptag[1] = tag_xmax;
        sh.pnx[2] =  0.0; sh.pny[2] = -1.0; sh.pnz[2] =  0.0; sh.pd[2] =  lo_y; sh.pnbr[2] = nbr_y; sh.ptag[2] = tag_ymin;
        sh.pnx[3] =  0.0; sh.pny[3] =  1.0; sh.pnz[3] =  0.0; sh.pd[3] = -hi_y; sh.pnbr[3] = nbr_y; sh.ptag[3] = tag_ymax;
        sh.pnx[4] =  0.0; sh.pny[4] =  0.0; sh.pnz[4] = -1.0; sh.pd[4] =  lo_z; sh.pnbr[4] = nbr_z; sh.ptag[4] = tag_zmin;
        sh.pnx[5] =  0.0; sh.pny[5] =  0.0; sh.pnz[5] =  1.0; sh.pd[5] = -hi_z; sh.pnbr[5] = nbr_z; sh.ptag[5] = tag_zmax;
        sh.n_planes = 6;

        sh.vx[0] = lo_x; sh.vy[0] = lo_y; sh.vz[0] = lo_z; sh.vplanes[0] = pack_vplanes(0, 4, 2);
        sh.vx[1] = hi_x; sh.vy[1] = lo_y; sh.vz[1] = lo_z; sh.vplanes[1] = pack_vplanes(1, 2, 4);
        sh.vx[2] = hi_x; sh.vy[2] = hi_y; sh.vz[2] = lo_z; sh.vplanes[2] = pack_vplanes(1, 4, 3);
        sh.vx[3] = lo_x; sh.vy[3] = hi_y; sh.vz[3] = lo_z; sh.vplanes[3] = pack_vplanes(0, 3, 4);
        sh.vx[4] = lo_x; sh.vy[4] = lo_y; sh.vz[4] = hi_z; sh.vplanes[4] = pack_vplanes(5, 0, 2);
        sh.vx[5] = hi_x; sh.vy[5] = lo_y; sh.vz[5] = hi_z; sh.vplanes[5] = pack_vplanes(5, 2, 1);
        sh.vx[6] = hi_x; sh.vy[6] = hi_y; sh.vz[6] = hi_z; sh.vplanes[6] = pack_vplanes(5, 1, 3);
        sh.vx[7] = lo_x; sh.vy[7] = hi_y; sh.vz[7] = hi_z; sh.vplanes[7] = pack_vplanes(5, 3, 0);
        sh.n_vertices = 8;

        const double ex = hi_x - lo_x;
        const double ey = hi_y - lo_y;
        const double ez = hi_z - lo_z;
        sh.cell_scale = ex > ey ? (ex > ez ? ex : ez) : (ey > ez ? ey : ez);
        sh.is_empty = false;

        const double mx = fabs(lo_x) > fabs(hi_x) ? lo_x : hi_x;
        const double my = fabs(lo_y) > fabs(hi_y) ? lo_y : hi_y;
        const double mz = fabs(lo_z) > fabs(hi_z) ? lo_z : hi_z;
        sh.rmax_sq = mx * mx + my * my + mz * mz;
        sh.rmax_f = sqrtf(static_cast<float>(sh.rmax_sq)) * 1.00001f;
        const float pad = 1.0e-5f * sh.rmax_f;
        sh.bb_xmin = static_cast<float>(lo_x) - pad;
        sh.bb_xmax = static_cast<float>(hi_x) + pad;
        sh.bb_ymin = static_cast<float>(lo_y) - pad;
        sh.bb_ymax = static_cast<float>(hi_y) + pad;
        sh.bb_zmin = static_cast<float>(lo_z) - pad;
        sh.bb_zmax = static_cast<float>(hi_z) + pad;
    }
    __syncwarp();
}

__device__ __forceinline__ void warp_compact_unused_planes(WarpCellSmem& sh, int32_t lane) {
    const int32_t nv = sh.n_vertices;
    const int32_t np = sh.n_planes;
    uint64_t my_used = 0;
    if (lane < nv) {
        const uint32_t vp = sh.vplanes[lane];
        my_used |= (uint64_t(1) << (vp & 0xFFu));
        my_used |= (uint64_t(1) << ((vp >> 8) & 0xFFu));
        my_used |= (uint64_t(1) << ((vp >> 16) & 0xFFu));
    }
    if (lane + 32 < nv) {
        const uint32_t vp = sh.vplanes[lane + 32];
        my_used |= (uint64_t(1) << (vp & 0xFFu));
        my_used |= (uint64_t(1) << ((vp >> 8) & 0xFFu));
        my_used |= (uint64_t(1) << ((vp >> 16) & 0xFFu));
    }
    const uint64_t used_mask = warp_reduce_or_u64(my_used);
    const int32_t new_count = __popcll(static_cast<unsigned long long>(used_mask));
    if (new_count >= np) {
        return;
    }

    const bool keep0 = (lane < np) && (((used_mask >> lane) & uint64_t(1)) != 0);
    const bool keep1 = (lane + 32 < np) && (((used_mask >> (lane + 32)) & uint64_t(1)) != 0);
    double px0 = 0.0, py0 = 0.0, pz0 = 0.0, pd0 = 0.0;
    int32_t pn0 = 0; uint8_t pt0 = 0; int32_t dst0 = 0;
    if (keep0) {
        px0 = sh.pnx[lane]; py0 = sh.pny[lane]; pz0 = sh.pnz[lane]; pd0 = sh.pd[lane];
        pn0 = sh.pnbr[lane]; pt0 = sh.ptag[lane];
        dst0 = __popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << lane) - uint64_t(1))));
    }
    double px1 = 0.0, py1 = 0.0, pz1 = 0.0, pd1 = 0.0;
    int32_t pn1 = 0; uint8_t pt1 = 0; int32_t dst1 = 0;
    if (keep1) {
        const int32_t p1 = lane + 32;
        px1 = sh.pnx[p1]; py1 = sh.pny[p1]; pz1 = sh.pnz[p1]; pd1 = sh.pd[p1];
        pn1 = sh.pnbr[p1]; pt1 = sh.ptag[p1];
        dst1 = __popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << p1) - uint64_t(1))));
    }
    __syncwarp();
    if (keep0) {
        sh.pnx[dst0] = px0; sh.pny[dst0] = py0; sh.pnz[dst0] = pz0; sh.pd[dst0] = pd0;
        sh.pnbr[dst0] = pn0; sh.ptag[dst0] = pt0;
    }
    if (keep1) {
        sh.pnx[dst1] = px1; sh.pny[dst1] = py1; sh.pnz[dst1] = pz1; sh.pd[dst1] = pd1;
        sh.pnbr[dst1] = pn1; sh.ptag[dst1] = pt1;
    }
    if (lane < nv) {
        const uint32_t vp = sh.vplanes[lane];
        const uint32_t a = vp & 0xFFu;
        const uint32_t b = (vp >> 8) & 0xFFu;
        const uint32_t c = (vp >> 16) & 0xFFu;
        const uint8_t na = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << a) - uint64_t(1)))));
        const uint8_t nb = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << b) - uint64_t(1)))));
        const uint8_t nc = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << c) - uint64_t(1)))));
        sh.vplanes[lane] = pack_vplanes(na, nb, nc);
    }
    if (lane + 32 < nv) {
        const uint32_t vp = sh.vplanes[lane + 32];
        const uint32_t a = vp & 0xFFu;
        const uint32_t b = (vp >> 8) & 0xFFu;
        const uint32_t c = (vp >> 16) & 0xFFu;
        const uint8_t na = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << a) - uint64_t(1)))));
        const uint8_t nb = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << b) - uint64_t(1)))));
        const uint8_t nc = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << c) - uint64_t(1)))));
        sh.vplanes[lane + 32] = pack_vplanes(na, nb, nc);
    }
    if (lane == 0) {
        sh.n_planes = new_count;
    }
    __syncwarp();
}

__device__ __forceinline__ int32_t warp_clip_halfspace(
    WarpCellSmem& sh,
    int32_t lane,
    double nx_in, double ny_in, double nz_in, double d_in,
    int32_t neighbor_id,
    uint8_t tag
) {
    if (sh.is_empty) {
        return 0;
    }
    const double norm_sq = nx_in * nx_in + ny_in * ny_in + nz_in * nz_in;
    if (norm_sq <= 1.0e-28) {
        return 0;
    }
    const double inv_norm = fast_rsqrt_d(norm_sq);
    const double nx = nx_in * inv_norm;
    const double ny = ny_in * inv_norm;
    const double nz = nz_in * inv_norm;
    const double d = d_in * inv_norm;
    const double tol = 1.0e-12 * sh.cell_scale;

    const int32_t nv = sh.n_vertices;
    const bool has0 = (lane < nv);
    const bool has1 = (lane + 32 < nv);
    const double sd0 = has0 ? (nx * sh.vx[lane] + ny * sh.vy[lane] + nz * sh.vz[lane] + d) : -1.0;
    const double sd1 = has1 ? (nx * sh.vx[lane + 32] + ny * sh.vy[lane + 32] + nz * sh.vz[lane + 32] + d) : -1.0;
    const uint32_t clip_lo = __ballot_sync(0xFFFFFFFFu, has0 && (sd0 > tol));
    const uint32_t clip_hi = __ballot_sync(0xFFFFFFFFu, has1 && (sd1 > tol));
    const uint64_t clipped = static_cast<uint64_t>(clip_lo) | (static_cast<uint64_t>(clip_hi) << 32);
    const int32_t n_clipped = __popcll(static_cast<unsigned long long>(clipped));

    if (n_clipped == 0) {
        return 0;
    }
    if (n_clipped == nv) {
        if (lane == 0) {
            sh.is_empty = true;
            sh.n_vertices = 0;
        }
        __syncwarp();
        return 0;
    }

    if (sh.n_planes >= FAST_PLANES_CAP) {
        warp_compact_unused_planes(sh, lane);
        if (sh.n_planes >= FAST_PLANES_CAP) {
            return 14;
        }
    }

    const uint8_t new_plane = static_cast<uint8_t>(sh.n_planes);
    if (lane == 0) {
        sh.pnx[new_plane] = nx;
        sh.pny[new_plane] = ny;
        sh.pnz[new_plane] = nz;
        sh.pd[new_plane] = d;
        sh.pnbr[new_plane] = neighbor_id;
        sh.ptag[new_plane] = tag;
        sh.n_planes = static_cast<int32_t>(new_plane) + 1;
    }

    const int32_t n_lo = __popc(clip_lo);
    if ((clip_lo >> lane) & 1u) {
        sh.c_list[__popc(clip_lo & ((1u << lane) - 1u))] = static_cast<uint8_t>(lane);
    }
    if ((clip_hi >> lane) & 1u) {
        sh.c_list[n_lo + __popc(clip_hi & ((1u << lane) - 1u))] = static_cast<uint8_t>(lane + 32);
    }
    __syncwarp();

    const uint64_t valid_mask = nv >= 64 ? ~uint64_t(0) : ((uint64_t(1) << nv) - uint64_t(1));
    const uint64_t kept = (~clipped) & valid_mask;
    const int32_t n_kept = nv - n_clipped;
    const bool scan_clipped = (n_clipped <= n_kept);

    int32_t append_count = 0;
    const int32_t total_edges = 3 * n_clipped;
    for (int32_t base_e = 0; base_e < total_edges; base_e += 32) {
        const int32_t e_idx = base_e + lane;
        bool is_boundary = false;
        double ix = 0.0, iy = 0.0, iz = 0.0;
        uint32_t ivp = 0;

        if (e_idx < total_edges) {
            const int32_t ci = e_idx / 3;
            const int32_t edge_slot = e_idx - 3 * ci;
            const int32_t v = static_cast<int32_t>(sh.c_list[ci]);
            const uint32_t vpv = sh.vplanes[v];
            const uint8_t p0 = static_cast<uint8_t>(vpv & 0xFFu);
            const uint8_t p1 = static_cast<uint8_t>((vpv >> 8) & 0xFFu);
            const uint8_t p2 = static_cast<uint8_t>((vpv >> 16) & 0xFFu);
            const uint8_t ea = edge_slot == 0 ? p0 : (edge_slot == 1 ? p1 : p2);
            const uint8_t eb = edge_slot == 0 ? p1 : (edge_slot == 1 ? p2 : p0);
            const uint32_t rev_ab = static_cast<uint32_t>(eb) | (static_cast<uint32_t>(ea) << 8);

            bool has_boundary = false;
            int32_t kept_twin = -1;
            if (scan_clipped) {
                bool twin_clipped = false;
                uint64_t mb = clipped & ~(uint64_t(1) << v);
                while (mb != 0) {
                    const int32_t c = __ffsll(static_cast<long long>(mb)) - 1;
                    mb &= (mb - uint64_t(1));
                    if (vplanes_has_directed_edge(sh.vplanes[c], rev_ab, eb, ea)) {
                        twin_clipped = true;
                        break;
                    }
                }
                has_boundary = !twin_clipped;
            } else {
                uint64_t kb = kept;
                while (kb != 0) {
                    const int32_t k = __ffsll(static_cast<long long>(kb)) - 1;
                    kb &= (kb - uint64_t(1));
                    if (vplanes_has_directed_edge(sh.vplanes[k], rev_ab, eb, ea)) {
                        has_boundary = true;
                        kept_twin = k;
                        break;
                    }
                }
            }

            if (has_boundary) {
                const bool ok = intersect_three_planes_fast(
                    sh.pnx[ea], sh.pny[ea], sh.pnz[ea], sh.pd[ea],
                    sh.pnx[eb], sh.pny[eb], sh.pnz[eb], sh.pd[eb],
                    nx, ny, nz, d,
                    ix, iy, iz
                );
                if (!ok) {
                    if (kept_twin < 0) {
                        uint64_t kb = kept;
                        while (kb != 0) {
                            const int32_t k = __ffsll(static_cast<long long>(kb)) - 1;
                            kb &= (kb - uint64_t(1));
                            if (vplanes_has_directed_edge(sh.vplanes[k], rev_ab, eb, ea)) {
                                kept_twin = k;
                                break;
                            }
                        }
                    }
                    if (kept_twin >= 0) {
                        const double vcx = sh.vx[v];
                        const double vcy = sh.vy[v];
                        const double vcz = sh.vz[v];
                        const double sc = nx * vcx + ny * vcy + nz * vcz + d;
                        const double vkx = sh.vx[kept_twin];
                        const double vky = sh.vy[kept_twin];
                        const double vkz = sh.vz[kept_twin];
                        const double sk = nx * vkx + ny * vky + nz * vkz + d;
                        const double denom = sc - sk;
                        const double alpha = denom > 0.0 ? clamp_val(-sk * fast_rcp_d(denom), 0.0, 1.0) : 0.0;
                        ix = vkx + alpha * (vcx - vkx);
                        iy = vky + alpha * (vcy - vky);
                        iz = vkz + alpha * (vcz - vkz);
                    } else {
                        has_boundary = false;
                    }
                }
                if (has_boundary) {
                    is_boundary = true;
                    ivp = pack_vplanes(ea, eb, new_plane);
                }
            }
        }

        const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, is_boundary);
        const int32_t wcnt = __popc(bmask);
        if (append_count + wcnt > WARP_TMP_APPEND_CAP || (n_kept + append_count + wcnt) > FAST_VERTICES_CAP) {
            return 15;
        }
        if (is_boundary) {
            const int32_t dst = append_count + __popc(bmask & ((1u << lane) - 1u));
            sh.tmp_vx[dst] = ix;
            sh.tmp_vy[dst] = iy;
            sh.tmp_vz[dst] = iz;
            sh.tmp_vp[dst] = ivp;
        }
        append_count += wcnt;
    }
    __syncwarp();

    const bool keep0 = ((kept >> lane) & uint64_t(1)) != 0;
    const bool keep1 = ((kept >> (lane + 32)) & uint64_t(1)) != 0;
    double kx0 = 0.0, ky0 = 0.0, kz0 = 0.0; uint32_t kp0 = 0; int32_t w0 = 0;
    if (keep0) {
        kx0 = sh.vx[lane]; ky0 = sh.vy[lane]; kz0 = sh.vz[lane]; kp0 = sh.vplanes[lane];
        w0 = __popcll(static_cast<unsigned long long>(kept & ((uint64_t(1) << lane) - uint64_t(1))));
    }
    double kx1 = 0.0, ky1 = 0.0, kz1 = 0.0; uint32_t kp1 = 0; int32_t w1 = 0;
    if (keep1) {
        const int32_t v1 = lane + 32;
        kx1 = sh.vx[v1]; ky1 = sh.vy[v1]; kz1 = sh.vz[v1]; kp1 = sh.vplanes[v1];
        w1 = __popcll(static_cast<unsigned long long>(kept & ((uint64_t(1) << v1) - uint64_t(1))));
    }
    __syncwarp();

    if (keep0) {
        sh.vx[w0] = kx0; sh.vy[w0] = ky0; sh.vz[w0] = kz0; sh.vplanes[w0] = kp0;
    }
    if (keep1) {
        sh.vx[w1] = kx1; sh.vy[w1] = ky1; sh.vz[w1] = kz1; sh.vplanes[w1] = kp1;
    }
    if (lane < append_count) {
        const int32_t dst = n_kept + lane;
        sh.vx[dst] = sh.tmp_vx[lane];
        sh.vy[dst] = sh.tmp_vy[lane];
        sh.vz[dst] = sh.tmp_vz[lane];
        sh.vplanes[dst] = sh.tmp_vp[lane];
    }
    __syncwarp();

    const int32_t new_nv = n_kept + append_count;
    if (new_nv < 4) {
        if (lane == 0) {
            sh.is_empty = true;
            sh.n_vertices = 0;
        }
        __syncwarp();
        return 0;
    }

    double my_r2 = 0.0;
    float my_x0 = 3.4e38f, my_x1 = -3.4e38f;
    float my_y0 = 3.4e38f, my_y1 = -3.4e38f;
    float my_z0 = 3.4e38f, my_z1 = -3.4e38f;
    if (lane < new_nv) {
        const double x = sh.vx[lane]; const double y = sh.vy[lane]; const double z = sh.vz[lane];
        my_r2 = x * x + y * y + z * z;
        const float fx = static_cast<float>(x); const float fy = static_cast<float>(y); const float fz = static_cast<float>(z);
        my_x0 = fx; my_x1 = fx; my_y0 = fy; my_y1 = fy; my_z0 = fz; my_z1 = fz;
    }
    if (lane + 32 < new_nv) {
        const double x = sh.vx[lane + 32]; const double y = sh.vy[lane + 32]; const double z = sh.vz[lane + 32];
        const double r2 = x * x + y * y + z * z;
        if (r2 > my_r2) my_r2 = r2;
        const float fx = static_cast<float>(x); const float fy = static_cast<float>(y); const float fz = static_cast<float>(z);
        if (fx < my_x0) my_x0 = fx; if (fx > my_x1) my_x1 = fx;
        if (fy < my_y0) my_y0 = fy; if (fy > my_y1) my_y1 = fy;
        if (fz < my_z0) my_z0 = fz; if (fz > my_z1) my_z1 = fz;
    }

    const double max_r2 = warp_reduce_max_d(my_r2);
    const float gx0 = warp_reduce_min_f(my_x0);
    const float gx1 = warp_reduce_max_f(my_x1);
    const float gy0 = warp_reduce_min_f(my_y0);
    const float gy1 = warp_reduce_max_f(my_y1);
    const float gz0 = warp_reduce_min_f(my_z0);
    const float gz1 = warp_reduce_max_f(my_z1);

    if (lane == 0) {
        sh.n_vertices = new_nv;
        sh.rmax_sq = max_r2;
        const float rf = sqrtf(static_cast<float>(max_r2)) * 1.00001f;
        sh.rmax_f = rf;
        const float pad = 1.0e-5f * rf;
        sh.bb_xmin = gx0 - pad; sh.bb_xmax = gx1 + pad;
        sh.bb_ymin = gy0 - pad; sh.bb_ymax = gy1 + pad;
        sh.bb_zmin = gz0 - pad; sh.bb_zmax = gz1 + pad;
        const double r_cur = max_r2 > 0.0 ? (max_r2 * fast_rsqrt_d(max_r2)) : 0.0;
        const double floor_s = 1.0e-12 * sh.cell_scale;
        sh.cell_scale = r_cur > floor_s ? r_cur : floor_s;
    }
    __syncwarp();
    return 0;
}

__device__ __forceinline__ int32_t warp_clip_lbvh_leaf(
    WarpCellSmem& sh,
    int32_t lane,
    const TyphoonLBVHView& lbvh,
    const LBVHF32View& lbvh_f,
    int32_t global_cell_1based,
    double qx, double qy, double qz,
    float qx_f, float qy_f, float qz_f,
    float delta_f,
    bool is_zero_shift,
    int32_t leaf_1based,
    float r_cap_f
) {
    const int32_t l0 = leaf_1based - 1;
    const LBVHPointF32 pt = lbvh_f.pts[l0];
    const float rx_f = pt.x - qx_f;
    const float ry_f = pt.y - qy_f;
    const float rz_f = pt.z - qz_f;
    const float dist_sq_f = rx_f * rx_f + ry_f * ry_f + rz_f * rz_f;
    const float thresh_f = compute_thresh_sq_f(sh.rmax_f, r_cap_f, delta_f);
    if (dist_sq_f > thresh_f) {
        return 0;
    }
    const float abs_sum = fabsf(rx_f) + fabsf(ry_f) + fabsf(rz_f);
    const float margin_f = delta_f * (3.0f * sh.rmax_f + abs_sum + 3.0f * delta_f)
                         + 4.0e-6f * (sh.rmax_f * abs_sum + dist_sq_f);
    const float half_d2_m = -0.5f * dist_sq_f + margin_f;
    const float aabb_max = (rx_f >= 0.0f ? rx_f * sh.bb_xmax : rx_f * sh.bb_xmin)
                         + (ry_f >= 0.0f ? ry_f * sh.bb_ymax : ry_f * sh.bb_ymin)
                         + (rz_f >= 0.0f ? rz_f * sh.bb_zmax : rz_f * sh.bb_zmin);
    if (aabb_max + half_d2_m <= 0.0f) {
        return 0;
    }

    const int32_t nv = sh.n_vertices;
    bool hit = false;
    if (lane < nv) {
        if (rx_f * static_cast<float>(sh.vx[lane]) + ry_f * static_cast<float>(sh.vy[lane]) + rz_f * static_cast<float>(sh.vz[lane]) + half_d2_m > 0.0f) {
            hit = true;
        }
    }
    if (!hit && (lane + 32 < nv)) {
        const int32_t v1 = lane + 32;
        if (rx_f * static_cast<float>(sh.vx[v1]) + ry_f * static_cast<float>(sh.vy[v1]) + rz_f * static_cast<float>(sh.vz[v1]) + half_d2_m > 0.0f) {
            hit = true;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, hit)) {
        return 0;
    }

    const int32_t k1 = lbvh.sorted_indices[l0];
    if (is_zero_shift && k1 == global_cell_1based) {
        return 0;
    }

    const double rx = lbvh.sorted_x[l0] - qx;
    const double ry = lbvh.sorted_y[l0] - qy;
    const double rz = lbvh.sorted_z[l0] - qz;
    const double dist_sq = rx * rx + ry * ry + rz * rz;
    if (dist_sq <= 1.0e-28) {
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
    return warp_clip_halfspace(sh, lane, rx, ry, rz, -0.5 * dist_sq, nbr_id, ftag);
}

__device__ __forceinline__ int32_t warp_clip_lbvh_shift(
    WarpCellSmem& sh,
    int32_t lane,
    const TyphoonLBVHView& lbvh,
    const LBVHF32View& lbvh_f,
    int32_t global_cell_1based,
    double qx, double qy, double qz,
    float qx_f, float qy_f, float qz_f,
    float delta_f,
    bool is_zero_shift,
    int32_t pre_lo,
    int32_t pre_hi,
    float pre_clip_f_safe,
    float r_cap_f,
    float skip_below_f_safe
) {
    if (lbvh.n_points <= 0) {
        return 0;
    }
    int32_t sp = 0;
    if (lbvh.n_points == 1) {
        if (lane == 0) {
            sh.stack_node[0] = -1;
            sh.stack_dist[0] = 0.0f;
        }
        sp = 1;
    } else {
        const float d_root = aabb_min_dist_sq_f(qx_f, qy_f, qz_f, lbvh_f.nodes[0]);
        const float thresh0 = compute_thresh_sq_f(sh.rmax_f, r_cap_f, delta_f);
        if (d_root > thresh0) {
            return 0;
        }
        if (lane == 0) {
            sh.stack_node[0] = 1;
            sh.stack_dist[0] = d_root;
        }
        sp = 1;
    }
    __syncwarp();

    while (sp > 0) {
        const float thresh = compute_thresh_sq_f(sh.rmax_f, r_cap_f, delta_f);
        const int32_t max_pop = (sp <= 32) ? 16 : 1;
        const int32_t batch = (sp < max_pop) ? sp : max_pop;
        sp -= batch;

        int32_t curr = 0;
        bool active = false;
        if (lane < batch) {
            const float d_pop = sh.stack_dist[sp + lane];
            if (d_pop <= thresh) {
                curr = sh.stack_node[sp + lane];
                active = true;
            }
        }
        __syncwarp();

        bool has_first = false, has_second = false;
        int32_t c_first = 0, c_second = 0;
        float d_first = 0.0f, d_second = 0.0f;
        bool leaf_cand = false;

        if (active) {
            if (curr < 0) {
                const int32_t leaf_1based = -curr;
                const int32_t l0 = leaf_1based - 1;
                const LBVHPointF32 pt = lbvh_f.pts[l0];
                const float rx_f = pt.x - qx_f;
                const float ry_f = pt.y - qy_f;
                const float rz_f = pt.z - qz_f;
                const float dist_sq_f = rx_f * rx_f + ry_f * ry_f + rz_f * rz_f;
                const bool skip_pre = is_zero_shift && (pre_clip_f_safe > 0.0f) && (leaf_1based >= pre_lo) && (leaf_1based <= pre_hi) && (dist_sq_f < pre_clip_f_safe);
                if (!skip_pre && dist_sq_f <= thresh && !(skip_below_f_safe > 0.0f && dist_sq_f < skip_below_f_safe)) {
                    const float abs_sum = fabsf(rx_f) + fabsf(ry_f) + fabsf(rz_f);
                    const float margin_f = delta_f * (3.0f * sh.rmax_f + abs_sum + 3.0f * delta_f)
                                         + 4.0e-6f * (sh.rmax_f * abs_sum + dist_sq_f);
                    const float aabb_max = (rx_f >= 0.0f ? rx_f * sh.bb_xmax : rx_f * sh.bb_xmin)
                                         + (ry_f >= 0.0f ? ry_f * sh.bb_ymax : ry_f * sh.bb_ymin)
                                         + (rz_f >= 0.0f ? rz_f * sh.bb_zmax : rz_f * sh.bb_zmin);
                    if (aabb_max - 0.5f * dist_sq_f + margin_f > 0.0f) {
                        leaf_cand = true;
                    }
                }
            } else {
                const LBVHNodeF32 cnode = lbvh_f.nodes[curr - 1];
                const float aabb_gate = 0.25f * sh.rmax_f * sh.rmax_f;
                const int32_t lc = cnode.left;
                const int32_t rc = cnode.right;
                float dl = 3.4e38f;
                bool visit_l = false;
                if (lc < 0) {
                    const LBVHPointF32 pt = lbvh_f.pts[-lc - 1];
                    const float dx_l = pt.x - qx_f;
                    const float dy_l = pt.y - qy_f;
                    const float dz_l = pt.z - qz_f;
                    dl = dx_l * dx_l + dy_l * dy_l + dz_l * dz_l;
                    visit_l = (dl <= thresh) && (dl >= skip_below_f_safe);
                } else {
                    const LBVHNodeF32& ln = lbvh_f.nodes[lc - 1];
                    dl = aabb_min_dist_sq_f(qx_f, qy_f, qz_f, ln);
                    visit_l = (dl <= thresh) && (dl <= aabb_gate || aabb_node_can_clip_cell_f(
                        qx_f, qy_f, qz_f, ln,
                        sh.bb_xmin, sh.bb_xmax, sh.bb_ymin, sh.bb_ymax, sh.bb_zmin, sh.bb_zmax,
                        sh.rmax_f, dl, delta_f
                    ));
                }
                float dr = 3.4e38f;
                bool visit_r = false;
                if (rc < 0) {
                    const LBVHPointF32 pt = lbvh_f.pts[-rc - 1];
                    const float dx_r = pt.x - qx_f;
                    const float dy_r = pt.y - qy_f;
                    const float dz_r = pt.z - qz_f;
                    dr = dx_r * dx_r + dy_r * dy_r + dz_r * dz_r;
                    visit_r = (dr <= thresh) && (dr >= skip_below_f_safe);
                } else {
                    const LBVHNodeF32& rn = lbvh_f.nodes[rc - 1];
                    dr = aabb_min_dist_sq_f(qx_f, qy_f, qz_f, rn);
                    visit_r = (dr <= thresh) && (dr <= aabb_gate || aabb_node_can_clip_cell_f(
                        qx_f, qy_f, qz_f, rn,
                        sh.bb_xmin, sh.bb_xmax, sh.bb_ymin, sh.bb_ymax, sh.bb_zmin, sh.bb_zmax,
                        sh.rmax_f, dr, delta_f
                    ));
                }
                if (visit_l && visit_r) {
                    if (dl <= dr) {
                        c_first = rc; d_first = dr; c_second = lc; d_second = dl;
                    } else {
                        c_first = lc; d_first = dl; c_second = rc; d_second = dr;
                    }
                    has_first = true;
                    has_second = true;
                } else if (visit_l) {
                    c_first = lc; d_first = dl; has_first = true;
                } else if (visit_r) {
                    c_first = rc; d_first = dr; has_first = true;
                }
            }
        }

        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, has_first);
        const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, has_second);
        const int32_t cnt1 = __popc(m1);
        const int32_t cnt2 = __popc(m2);
        if (sp + cnt1 + cnt2 > WARP_LBVH_STACK_CAP) {
            return 18;
        }
        if (has_first) {
            const int32_t pos = sp + __popc(m1 & ((1u << lane) - 1u));
            sh.stack_node[pos] = c_first;
            sh.stack_dist[pos] = d_first;
        }
        if (has_second) {
            const int32_t pos = sp + cnt1 + __popc(m2 & ((1u << lane) - 1u));
            sh.stack_node[pos] = c_second;
            sh.stack_dist[pos] = d_second;
        }
        sp += cnt1 + cnt2;
        __syncwarp();

        uint32_t lmask = __ballot_sync(0xFFFFFFFFu, leaf_cand);
        while (lmask != 0) {
            const int32_t src_lane = __ffs(static_cast<int>(lmask)) - 1;
            lmask &= (lmask - 1u);
            const int32_t leaf_1based = __shfl_sync(0xFFFFFFFFu, -curr, src_lane);
            const int32_t code = warp_clip_lbvh_leaf(
                sh, lane, lbvh, lbvh_f, global_cell_1based,
                qx, qy, qz, qx_f, qy_f, qz_f, delta_f, is_zero_shift, leaf_1based, r_cap_f
            );
            if (code != 0 || sh.is_empty) {
                return code;
            }
        }
    }
    return 0;
}

template <bool ExtractGraph>
__device__ __forceinline__ int32_t warp_compute_metrics_and_emit(
    WarpCellSmem& sh,
    int32_t lane,
    int32_t local_0,
    int32_t global_cell_1based,
    double xi, double yi, double zi,
    const TyphoonCompactOut& out
) {
    const int32_t g0 = global_cell_1based - 1;
    if (sh.is_empty || sh.n_vertices < 4) {
        if (lane == 0) {
            out.volume[g0] = 0.0;
            out.centroid_x[g0] = xi;
            out.centroid_y[g0] = yi;
            out.centroid_z[g0] = zi;
            out.cell_scale[g0] = sh.cell_scale;
            out.max_radius_sq[g0] = 0.0;
            if constexpr (ExtractGraph) {
                out.cell_face_raw_base[local_0] = 0;
                out.cell_face_count[local_0] = 0;
            }
        }
        return 0;
    }

    if (sh.n_planes > 32) {
        warp_compact_unused_planes(sh, lane);
    }
    const int32_t np = sh.n_planes;
    if (np > FAST_PLANES_CAP) {
        return 19;
    }
    const int32_t nv = sh.n_vertices;

    double face_vol6 = 0.0;
    double face_mx24 = 0.0;
    double face_my24 = 0.0;
    double face_mz24 = 0.0;

    bool is_owned0 = false, is_owned1 = false;
    double af_signed2_0 = 0.0, fm_x6_0 = 0.0, fm_y6_0 = 0.0, fm_z6_0 = 0.0;
    double af_signed2_1 = 0.0, fm_x6_1 = 0.0, fm_y6_1 = 0.0, fm_z6_1 = 0.0;
    const double area_tol2 = 2.0e-14 * sh.cell_scale * sh.cell_scale;
    const double area_tol2_sq = area_tol2 * area_tol2;

    const int32_t n_passes = (np > 32) ? 2 : 1;
    for (int32_t pass = 0; pass < n_passes; ++pass) {
        const int32_t p_idx = lane + (pass << 5);
        const bool active_p = (p_idx < np);

        uint8_t fv[WARP_MAX_FACE_DEG];
        uint8_t fq[WARP_MAX_FACE_DEG];
        uint8_t fr[WARP_MAX_FACE_DEG];
        int32_t fdeg = 0;
        bool face_ovf = false;

        for (int32_t v = 0; v < nv; ++v) {
            const uint32_t vp = sh.vplanes[v];
            if (active_p) {
                const uint8_t p0 = static_cast<uint8_t>(vp & 0xFFu);
                const uint8_t p1 = static_cast<uint8_t>((vp >> 8) & 0xFFu);
                const uint8_t p2 = static_cast<uint8_t>((vp >> 16) & 0xFFu);
                if (p0 == p_idx) {
                    if (fdeg < WARP_MAX_FACE_DEG) { fv[fdeg] = static_cast<uint8_t>(v); fq[fdeg] = p1; fr[fdeg] = p2; ++fdeg; }
                    else face_ovf = true;
                } else if (p1 == p_idx) {
                    if (fdeg < WARP_MAX_FACE_DEG) { fv[fdeg] = static_cast<uint8_t>(v); fq[fdeg] = p2; fr[fdeg] = p0; ++fdeg; }
                    else face_ovf = true;
                } else if (p2 == p_idx) {
                    if (fdeg < WARP_MAX_FACE_DEG) { fv[fdeg] = static_cast<uint8_t>(v); fq[fdeg] = p0; fr[fdeg] = p1; ++fdeg; }
                    else face_ovf = true;
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, face_ovf)) {
            return 25;
        }

        double af_x2 = 0.0, af_y2 = 0.0, af_z2 = 0.0;
        double af_signed2 = 0.0;
        double fm_x6 = 0.0, fm_y6 = 0.0, fm_z6 = 0.0;
        double nx_p = 0.0, ny_p = 0.0, nz_p = 0.0;

        if (active_p && fdeg >= 3) {
            const int32_t v_start = fv[0];
            uint8_t curr_r = fr[0];
            const double v0x = sh.vx[v_start];
            const double v0y = sh.vy[v_start];
            const double v0z = sh.vz[v_start];
            nx_p = sh.pnx[p_idx];
            ny_p = sh.pny[p_idx];
            nz_p = sh.pnz[p_idx];

            int32_t v_prev = v_start;
            for (int32_t step = 0; step < fdeg; ++step) {
                int32_t v_next = -1;
                uint8_t next_r = 0;
                for (int32_t j = 0; j < fdeg; ++j) {
                    if (fq[j] == curr_r) {
                        v_next = fv[j];
                        next_r = fr[j];
                        break;
                    }
                }
                if (v_next < 0 || v_next == v_start) {
                    break;
                }
                if (v_prev != v_start) {
                    const double v1x = sh.vx[v_prev];
                    const double v1y = sh.vy[v_prev];
                    const double v1z = sh.vz[v_prev];
                    const double v2x = sh.vx[v_next];
                    const double v2y = sh.vy[v_next];
                    const double v2z = sh.vz[v_next];

                    const double e1x = v1x - v0x;
                    const double e1y = v1y - v0y;
                    const double e1z = v1z - v0z;
                    const double e2x = v2x - v0x;
                    const double e2y = v2y - v0y;
                    const double e2z = v2z - v0z;

                    const double tx = e1y * e2z - e1z * e2y;
                    const double ty = e1z * e2x - e1x * e2z;
                    const double tz = e1x * e2y - e1y * e2x;

                    const double sum_x = v0x + v1x + v2x;
                    const double sum_y = v0y + v1y + v2y;
                    const double sum_z = v0z + v1z + v2z;

                    af_x2 += tx;
                    af_y2 += ty;
                    af_z2 += tz;
                    if constexpr (ExtractGraph) {
                        const double tri_area2 = tx * nx_p + ty * ny_p + tz * nz_p;
                        af_signed2 += tri_area2;
                        fm_x6 += tri_area2 * sum_x;
                        fm_y6 += tri_area2 * sum_y;
                        fm_z6 += tri_area2 * sum_z;
                    }
                    const double tet6 = v0x * tx + v0y * ty + v0z * tz;
                    face_vol6 += tet6;
                    face_mx24 += tet6 * sum_x;
                    face_my24 += tet6 * sum_y;
                    face_mz24 += tet6 * sum_z;
                }
                v_prev = v_next;
                curr_r = next_r;
            }
        }

        if constexpr (ExtractGraph) {
            bool is_owned = false;
            if (active_p && fdeg >= 3) {
                const double area_mag2_sq = af_x2 * af_x2 + af_y2 * af_y2 + af_z2 * af_z2;
                if (area_mag2_sq > area_tol2_sq && af_signed2 > area_tol2) {
                    is_owned = is_canonical_owned_face(
                        global_cell_1based, sh.pnbr[p_idx], sh.ptag[p_idx], nx_p, ny_p, nz_p
                    );
                }
            }
            if (pass == 0) {
                is_owned0 = is_owned;
                af_signed2_0 = af_signed2;
                fm_x6_0 = fm_x6; fm_y6_0 = fm_y6; fm_z6_0 = fm_z6;
            } else {
                is_owned1 = is_owned;
                af_signed2_1 = af_signed2;
                fm_x6_1 = fm_x6; fm_y6_1 = fm_y6; fm_z6_1 = fm_z6;
            }
        }
    }

    const double cell_vol6 = warp_reduce_sum_d(face_vol6);
    const double cell_mx24 = warp_reduce_sum_d(face_mx24);
    const double cell_my24 = warp_reduce_sum_d(face_my24);
    const double cell_mz24 = warp_reduce_sum_d(face_mz24);

    if (lane == 0) {
        constexpr double INV_6 = 1.0 / 6.0;
        const double cell_vol = cell_vol6 * INV_6;
        out.volume[g0] = cell_vol;
        if (cell_vol6 > 0.0) {
            const double inv_4v6 = fast_rcp_d(4.0 * cell_vol6);
            out.centroid_x[g0] = xi + cell_mx24 * inv_4v6;
            out.centroid_y[g0] = yi + cell_my24 * inv_4v6;
            out.centroid_z[g0] = zi + cell_mz24 * inv_4v6;
        } else {
            out.centroid_x[g0] = xi;
            out.centroid_y[g0] = yi;
            out.centroid_z[g0] = zi;
        }
        out.cell_scale[g0] = sh.cell_scale;
        out.max_radius_sq[g0] = sh.rmax_sq;
    }

    if constexpr (ExtractGraph) {
        const uint32_t own_mask0 = __ballot_sync(0xFFFFFFFFu, is_owned0);
        const uint32_t own_mask1 = (n_passes > 1) ? __ballot_sync(0xFFFFFFFFu, is_owned1) : 0u;
        const int32_t cnt0 = __popc(own_mask0);
        const int32_t owned_cnt = cnt0 + __popc(own_mask1);
        int64_t base = 0;
        if (lane == 0) {
            out.cell_face_count[local_0] = owned_cnt;
            if (owned_cnt > 0) {
                base = static_cast<int64_t>(atomicAdd(
                    reinterpret_cast<unsigned long long*>(out.face_cursor),
                    static_cast<unsigned long long>(owned_cnt)
                ));
            }
            out.cell_face_raw_base[local_0] = base;
        }
        base = static_cast<int64_t>(__shfl_sync(0xFFFFFFFFu, static_cast<long long>(base), 0));
        if (base + static_cast<int64_t>(owned_cnt) <= out.face_capacity) {
            if (is_owned0) {
                const int64_t slot = base + __popc(own_mask0 & ((1u << lane) - 1u));
                const int32_t nbr = sh.pnbr[lane];
                const double inv_3a2 = fast_rcp_d(3.0 * af_signed2_0);
                out.face_owner[slot] = global_cell_1based;
                out.face_neighbor[slot] = nbr;
                out.face_owner_plane[slot] = lane + 1;
                out.face_tag[slot] = sh.ptag[lane];
                out.face_area[slot] = 0.5 * af_signed2_0;
                out.face_nx[slot] = sh.pnx[lane];
                out.face_ny[slot] = sh.pny[lane];
                out.face_nz[slot] = sh.pnz[lane];
                out.face_cx[slot] = xi + fm_x6_0 * inv_3a2;
                out.face_cy[slot] = yi + fm_y6_0 * inv_3a2;
                out.face_cz[slot] = zi + fm_z6_0 * inv_3a2;
                out.face_plane_d[slot] = sh.pd[lane];
                out.face_inc_counts[slot] = (nbr > 0 && nbr <= out.n_owned_global) ? 2 : 1;
            }
            if (is_owned1) {
                const int32_t p1 = lane + 32;
                const int64_t slot = base + cnt0 + __popc(own_mask1 & ((1u << lane) - 1u));
                const int32_t nbr = sh.pnbr[p1];
                const double inv_3a2 = fast_rcp_d(3.0 * af_signed2_1);
                out.face_owner[slot] = global_cell_1based;
                out.face_neighbor[slot] = nbr;
                out.face_owner_plane[slot] = p1 + 1;
                out.face_tag[slot] = sh.ptag[p1];
                out.face_area[slot] = 0.5 * af_signed2_1;
                out.face_nx[slot] = sh.pnx[p1];
                out.face_ny[slot] = sh.pny[p1];
                out.face_nz[slot] = sh.pnz[p1];
                out.face_cx[slot] = xi + fm_x6_1 * inv_3a2;
                out.face_cy[slot] = yi + fm_y6_1 * inv_3a2;
                out.face_cz[slot] = zi + fm_z6_1 * inv_3a2;
                out.face_plane_d[slot] = sh.pd[p1];
                out.face_inc_counts[slot] = (nbr > 0 && nbr <= out.n_owned_global) ? 2 : 1;
            }
        }
    }
    return 0;
}

/**
 * Warp-cooperative exact-FP64 shared-memory Voronoi clipper kernel (CUDA Tier 2).
 * Assigns one 32-thread warp per cell, storing planes, vertices, and the 16-wide
 * LBVH traversal stack in shared memory to eliminate local-memory spills. Supports
 * both compact fallback lists (`UseMorton = false`) and Morton-ordered fallback
 * scans (`UseMorton = true`, skipping cells without `STATUS_NEEDS_FULL_FALLBACK`).
 */
template <bool ExtractGraph, bool UseMorton>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 4)
void typhoon_cuda_clip_voronoi_warp_kernel(
    const TyphoonLBVHView lbvh,
    const LBVHF32View lbvh_f,
    const TyphoonDomainDesc domain,
    const TyphoonCompactOut out,
    int32_t n_launch,
    const int32_t* cell_list,
    int32_t* fb_ptr,
    int32_t* fb_cells,
    int32_t fb_cap
) {
    const int32_t warp_in_block = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t tid = static_cast<int32_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_in_block;
    if (tid >= n_launch) {
        return;
    }

    int32_t local_0, global_0, global_1, my_leaf_1based;
    double xi, yi, zi;
    if constexpr (UseMorton) {
        global_1 = lbvh.sorted_indices[tid];
        global_0 = global_1 - 1;
        local_0 = global_0 - out.cell_offset;
        if (local_0 < 0 || local_0 >= out.n_cells) {
            return;
        }
        if (out.status_codes[local_0] != STATUS_NEEDS_FULL_FALLBACK) {
            return;
        }
        my_leaf_1based = tid + 1;
        xi = lbvh.sorted_x[tid];
        yi = lbvh.sorted_y[tid];
        zi = lbvh.sorted_z[tid];
    } else {
        local_0 = cell_list ? cell_list[tid] : tid;
        global_0 = local_0 + out.cell_offset;
        global_1 = global_0 + 1;
        my_leaf_1based = lbvh.inv_leaf[global_0];
        xi = lbvh.all_x[global_0];
        yi = lbvh.all_y[global_0];
        zi = lbvh.all_z[global_0];
    }

    __shared__ WarpCellSmem smem[WARPS_PER_BLOCK];
    WarpCellSmem& sh = smem[warp_in_block];

    int32_t box_ok = 1;
    if (lane == 0) {
        if ((!domain.unbounded_x && !domain.periodic_x && (xi <= domain.xmin || xi >= domain.xmax)) ||
            (!domain.unbounded_y && !domain.periodic_y && (yi <= domain.ymin || yi >= domain.ymax)) ||
            (!domain.unbounded_z && !domain.periodic_z && (zi <= domain.zmin || zi >= domain.zmax))) {
            box_ok = 0;
        }
        for (int32_t i = 0; i < domain.n_extra_portals && box_ok; ++i) {
            const TyphoonPortalPlane& p = domain.extra_portals[i];
            if (p.nx * xi + p.ny * yi + p.nz * zi + p.d >= 0.0) {
                box_ok = 0;
            }
        }
    }
    const bool use_par_sdf = (domain.n_sdf_prims > 0 && domain.n_sdf_prims <= 32);
    double phi_l = 1.0, gx_l = 0.0, gy_l = 0.0, gz_l = 0.0;
    int32_t kind_l = -1;
    double cutoff_l = 0.0;
    bool sdf_out = false;
    if (__shfl_sync(0xFFFFFFFFu, box_ok, 0)) {
        if (use_par_sdf) {
            if (lane < domain.n_sdf_prims) {
                const TyphoonSDFPrimitive& prim = domain.sdf_prims[lane];
                kind_l = prim.kind;
                eval_sdf_primitive(prim, xi, yi, zi, phi_l, gx_l, gy_l, gz_l);
                if (phi_l <= 0.0) {
                    sdf_out = true;
                } else if (domain.mirror_band > 0.0 && kind_l >= SDF_KIND_SPHERE) {
                    cutoff_l = mirror_cutoff_primitive(prim, domain.mirror_band);
                }
            }
        } else if (domain.n_sdf_prims > 32) {
            if (lane == 0 && eval_full_sdf_phi(domain, xi, yi, zi) <= 0.0) {
                box_ok = 0;
            }
        }
    }
    if (!__shfl_sync(0xFFFFFFFFu, box_ok, 0) || __any_sync(0xFFFFFFFFu, sdf_out)) {
        if (lane == 0) {
            sh.is_empty = true;
            sh.n_planes = 0;
            sh.n_vertices = 0;
            sh.cell_scale = 1.0;
            sh.rmax_sq = 0.0;
            sh.rmax_f = 0.0f;
            out.status_codes[local_0] = 0;
        }
        __syncwarp();
        warp_compute_metrics_and_emit<ExtractGraph>(sh, lane, local_0, global_1, xi, yi, zi, out);
        return;
    }

    const double lx = domain.unbounded_x ? 2.0 * domain.init_radius : (domain.xmax - domain.xmin);
    const double ly = domain.unbounded_y ? 2.0 * domain.init_radius : (domain.ymax - domain.ymin);
    const double lz = domain.unbounded_z ? 2.0 * domain.init_radius : (domain.zmax - domain.zmin);

    const double lo_x = domain.unbounded_x ? -domain.init_radius : (domain.periodic_x ? -0.5 * lx : (domain.xmin - xi));
    const double hi_x = domain.unbounded_x ?  domain.init_radius : (domain.periodic_x ?  0.5 * lx : (domain.xmax - xi));
    const double lo_y = domain.unbounded_y ? -domain.init_radius : (domain.periodic_y ? -0.5 * ly : (domain.ymin - yi));
    const double hi_y = domain.unbounded_y ?  domain.init_radius : (domain.periodic_y ?  0.5 * ly : (domain.ymax - yi));
    const double lo_z = domain.unbounded_z ? -domain.init_radius : (domain.periodic_z ? -0.5 * lz : (domain.zmin - zi));
    const double hi_z = domain.unbounded_z ?  domain.init_radius : (domain.periodic_z ?  0.5 * lz : (domain.zmax - zi));

    const int32_t nbr_x = domain.periodic_x ? global_1 : 0;
    const int32_t nbr_y = domain.periodic_y ? global_1 : 0;
    const int32_t nbr_z = domain.periodic_z ? global_1 : 0;

    warp_init_box_bounds(
        sh, lane, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z,
        domain.tag_xmin, domain.tag_xmax,
        domain.tag_ymin, domain.tag_ymax,
        domain.tag_zmin, domain.tag_zmax,
        nbr_x, nbr_y, nbr_z
    );

    int32_t code = 0;
    for (int32_t i = 0; i < domain.n_extra_portals; ++i) {
        const TyphoonPortalPlane& p = domain.extra_portals[i];
        const double d_loc = p.nx * xi + p.ny * yi + p.nz * zi + p.d;
        code = warp_clip_halfspace(sh, lane, p.nx, p.ny, p.nz, d_loc, 0, p.tag);
        if (code != 0 || sh.is_empty) break;
    }

    if (code == 0 && !sh.is_empty && domain.n_sdf_prims > 0) {
        if (use_par_sdf) {
            uint32_t pl_mask = __ballot_sync(0xFFFFFFFFu, lane < domain.n_sdf_prims && kind_l == SDF_KIND_PLANE);
            while (pl_mask != 0u) {
                const int32_t b = __ffs(static_cast<int>(pl_mask)) - 1;
                pl_mask &= (pl_mask - 1u);
                const double phi_b = __shfl_sync(0xFFFFFFFFu, phi_l, b);
                const double gx_b  = __shfl_sync(0xFFFFFFFFu, gx_l, b);
                const double gy_b  = __shfl_sync(0xFFFFFFFFu, gy_l, b);
                const double gz_b  = __shfl_sync(0xFFFFFFFFu, gz_l, b);
                code = warp_clip_halfspace(sh, lane, -gx_b, -gy_b, -gz_b, -phi_b, 0, FACE_SOLID_WALL);
                if (code != 0 || sh.is_empty) break;
            }
            if (code == 0 && !sh.is_empty && domain.mirror_band > 0.0) {
                const double band = domain.mirror_band;
                const double neg_tol = -1.0e-12 * (band > 1.0 ? band : 1.0);
                uint32_t mir_mask = __ballot_sync(0xFFFFFFFFu, lane < domain.n_sdf_prims && kind_l >= SDF_KIND_SPHERE && phi_l > 0.0 && phi_l <= cutoff_l);
                while (mir_mask != 0u) {
                    const int32_t b = __ffs(static_cast<int>(mir_mask)) - 1;
                    mir_mask &= (mir_mask - 1u);
                    const double phi_b = __shfl_sync(0xFFFFFFFFu, phi_l, b);
                    const double gx_b  = __shfl_sync(0xFFFFFFFFu, gx_l, b);
                    const double gy_b  = __shfl_sync(0xFFFFFFFFu, gy_l, b);
                    const double gz_b  = __shfl_sync(0xFFFFFFFFu, gz_l, b);
                    const double mx = xi - 2.0 * phi_b * gx_b;
                    const double my = yi - 2.0 * phi_b * gy_b;
                    const double mz = zi - 2.0 * phi_b * gz_b;
                    const double rx = mx - xi;
                    const double ry = my - yi;
                    const double rz = mz - zi;
                    const double dist_sq = rx * rx + ry * ry + rz * rz;
                    if (dist_sq > 1.0e-28) {
                        bool is_neg = false;
                        if (lane < domain.n_sdf_prims) {
                            double pm, gmx, gmy, gmz;
                            eval_sdf_primitive(domain.sdf_prims[lane], mx, my, mz, pm, gmx, gmy, gmz);
                            is_neg = (pm < neg_tol);
                        }
                        if (__any_sync(0xFFFFFFFFu, is_neg)) {
                            code = warp_clip_halfspace(sh, lane, rx, ry, rz, -0.5 * dist_sq, -global_1, FACE_SOLID_WALL);
                            if (code != 0 || sh.is_empty) break;
                        }
                    }
                }
            }
        } else {
            for (int32_t i = 0; i < domain.n_sdf_prims; ++i) {
                const TyphoonSDFPrimitive& prim = domain.sdf_prims[i];
                if (prim.kind == SDF_KIND_PLANE) {
                    double phi = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                    if (lane == 0) eval_sdf_primitive(prim, xi, yi, zi, phi, gx, gy, gz);
                    phi = __shfl_sync(0xFFFFFFFFu, phi, 0);
                    gx  = __shfl_sync(0xFFFFFFFFu, gx, 0);
                    gy  = __shfl_sync(0xFFFFFFFFu, gy, 0);
                    gz  = __shfl_sync(0xFFFFFFFFu, gz, 0);
                    code = warp_clip_halfspace(sh, lane, -gx, -gy, -gz, -phi, 0, FACE_SOLID_WALL);
                    if (code != 0 || sh.is_empty) break;
                }
            }
            if (code == 0 && !sh.is_empty && domain.mirror_band > 0.0) {
                const double band = domain.mirror_band;
                const double neg_tol = -1.0e-12 * (band > 1.0 ? band : 1.0);
                for (int32_t i = 0; i < domain.n_sdf_prims; ++i) {
                    const TyphoonSDFPrimitive& prim = domain.sdf_prims[i];
                    if (prim.kind < SDF_KIND_SPHERE) continue;
                    int32_t do_clip = 0;
                    double rx = 0.0, ry = 0.0, rz = 0.0, dist_sq = 0.0;
                    if (lane == 0) {
                        double phi, gx, gy, gz;
                        eval_sdf_primitive(prim, xi, yi, zi, phi, gx, gy, gz);
                        const double cutoff = mirror_cutoff_primitive(prim, band);
                        if (phi > 0.0 && phi <= cutoff) {
                            const double mx = xi - 2.0 * phi * gx;
                            const double my = yi - 2.0 * phi * gy;
                            const double mz = zi - 2.0 * phi * gz;
                            if (eval_full_sdf_phi(domain, mx, my, mz) < neg_tol) {
                                rx = mx - xi; ry = my - yi; rz = mz - zi;
                                dist_sq = rx * rx + ry * ry + rz * rz;
                                if (dist_sq > 1.0e-28) do_clip = 1;
                            }
                        }
                    }
                    if (__shfl_sync(0xFFFFFFFFu, do_clip, 0)) {
                        rx = __shfl_sync(0xFFFFFFFFu, rx, 0);
                        ry = __shfl_sync(0xFFFFFFFFu, ry, 0);
                        rz = __shfl_sync(0xFFFFFFFFu, rz, 0);
                        dist_sq = __shfl_sync(0xFFFFFFFFu, dist_sq, 0);
                        code = warp_clip_halfspace(sh, lane, rx, ry, rz, -0.5 * dist_sq, -global_1, FACE_SOLID_WALL);
                        if (code != 0 || sh.is_empty) break;
                    }
                }
            }
        }
    }

    if (code == 0 && !sh.is_empty) {
        const LBVHF32Meta meta = lbvh_f.meta[0];
        const double ox = meta.ox;
        const double oy = meta.oy;
        const double oz = meta.oz;
        const float domain_extent_f = meta.extent;
        const float xi_f = static_cast<float>(xi - ox);
        const float yi_f = static_cast<float>(yi - oy);
        const float zi_f = static_cast<float>(zi - oz);
        const float delta0_f = 2.0e-6f * (domain_extent_f + fabsf(xi_f) + fabsf(yi_f) + fabsf(zi_f)) + 1.0e-30f;

        double needed_sq = 4.0 * sh.rmax_sq * 1.000001;
        double r_cap_sq = needed_sq;
        int32_t pre_lo = 1;
        int32_t pre_hi = 0;
        float pre_clip_f_safe = 0.0f;

        if (my_leaf_1based >= 1 && my_leaf_1based <= lbvh.n_points) {
            const int32_t cand_l1 = my_leaf_1based - 16 + lane;
            const bool valid_pre = (cand_l1 >= 1) && (cand_l1 <= lbvh.n_points) && (cand_l1 != my_leaf_1based);
            float my_d2 = 3.4e38f;
            if (valid_pre) {
                const LBVHPointF32 pt = lbvh_f.pts[cand_l1 - 1];
                const float dx = pt.x - xi_f;
                const float dy = pt.y - yi_f;
                const float dz = pt.z - zi_f;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 0.0f) my_d2 = d2;
            }
            const float d_seed_sq = warp_reduce_min_f(my_d2);
            if (d_seed_sq < 1.0e37f) {
                const double seeded = 3.5 * static_cast<double>(d_seed_sq);
                r_cap_sq = seeded < needed_sq ? seeded : needed_sq;
                pre_lo = my_leaf_1based - 16 > 1 ? my_leaf_1based - 16 : 1;
                pre_hi = my_leaf_1based + 15 < lbvh.n_points ? my_leaf_1based + 15 : lbvh.n_points;
                const float pre_r_f = sqrtf(static_cast<float>(r_cap_sq));
                const float pre_r_safe = pre_r_f - 4.0f * delta0_f;
                pre_clip_f_safe = pre_r_safe > 0.0f ? (pre_r_safe * pre_r_safe) : 0.0f;

                const float r_cap_f_pre = static_cast<float>(r_cap_sq);
                const float near_sq = 1.8f * d_seed_sq;
                uint32_t m_near = __ballot_sync(0xFFFFFFFFu, valid_pre && (my_d2 <= near_sq) && (my_d2 <= r_cap_f_pre));
                uint32_t m_far = __ballot_sync(0xFFFFFFFFu, valid_pre && (my_d2 > near_sq) && (my_d2 <= r_cap_f_pre));
                while (m_near != 0) {
                    const int32_t b = __ffs(static_cast<int>(m_near)) - 1;
                    m_near &= (m_near - 1u);
                    code = warp_clip_lbvh_leaf(
                        sh, lane, lbvh, lbvh_f, global_1, xi, yi, zi, xi_f, yi_f, zi_f, delta0_f,
                        true, my_leaf_1based - 16 + b, pre_r_f
                    );
                    if (code != 0 || sh.is_empty) break;
                }
                while (code == 0 && !sh.is_empty && m_far != 0) {
                    const int32_t b = __ffs(static_cast<int>(m_far)) - 1;
                    m_far &= (m_far - 1u);
                    code = warp_clip_lbvh_leaf(
                        sh, lane, lbvh, lbvh_f, global_1, xi, yi, zi, xi_f, yi_f, zi_f, delta0_f,
                        true, my_leaf_1based - 16 + b, pre_r_f
                    );
                    if (code != 0 || sh.is_empty) break;
                }
                needed_sq = 4.0 * sh.rmax_sq * 1.000001;
                const double ds_d = static_cast<double>(d_seed_sq);
                if (needed_sq <= 6.0 * ds_d) {
                    r_cap_sq = needed_sq;
                } else if (needed_sq < r_cap_sq) {
                    r_cap_sq = needed_sq;
                }
            }
        }

        if (code == 0 && !sh.is_empty) {
            const int32_t n_sx = domain.periodic_x ? 3 : 1;
            const int32_t n_sy = domain.periodic_y ? 3 : 1;
            const int32_t n_sz = domain.periodic_z ? 3 : 1;
            const LBVHNodeF32 root_node = (lbvh.n_points >= 2) ? lbvh_f.nodes[0] : LBVHNodeF32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0};
            double prev_cap_sq = 0.0;
            while (true) {
                const float r_cap_f = sqrtf(static_cast<float>(r_cap_sq)) * 1.00001f;
                const float skip_r_raw = prev_cap_sq > 0.0 ? sqrtf(static_cast<float>(prev_cap_sq)) : 0.0f;

                for (int32_t iz = 0; iz < n_sz && code == 0 && !sh.is_empty; ++iz) {
                    const int32_t sz = iz == 0 ? 0 : (iz == 1 ? -1 : 1);
                    const double qz = zi - static_cast<double>(sz) * lz;
                    const float qz_f = static_cast<float>(qz - oz);
                    if (sz != 0 && lbvh.n_points >= 2) {
                        const float dz_f = axis_dist_f(qz_f, root_node.zmin, root_node.zmax);
                        const float df_z = 2.0e-6f * (domain_extent_f + fabsf(qz_f)) + 1.0e-30f;
                        if (dz_f * dz_f > compute_thresh_sq_f(sh.rmax_f, r_cap_f, df_z)) continue;
                    }
                    for (int32_t iy = 0; iy < n_sy && code == 0 && !sh.is_empty; ++iy) {
                        const int32_t sy = iy == 0 ? 0 : (iy == 1 ? -1 : 1);
                        const double qy = yi - static_cast<double>(sy) * ly;
                        const float qy_f = static_cast<float>(qy - oy);
                        if (sy != 0 && lbvh.n_points >= 2) {
                            const float dy_f = axis_dist_f(qy_f, root_node.ymin, root_node.ymax);
                            const float df_y = 2.0e-6f * (domain_extent_f + fabsf(qy_f)) + 1.0e-30f;
                            if (dy_f * dy_f > compute_thresh_sq_f(sh.rmax_f, r_cap_f, df_y)) continue;
                        }
                        for (int32_t ix = 0; ix < n_sx && code == 0 && !sh.is_empty; ++ix) {
                            const int32_t sx = ix == 0 ? 0 : (ix == 1 ? -1 : 1);
                            const double qx = xi - static_cast<double>(sx) * lx;
                            const float qx_f = static_cast<float>(qx - ox);
                            const float delta_f = 2.0e-6f * (domain_extent_f + fabsf(qx_f) + fabsf(qy_f) + fabsf(qz_f)) + 1.0e-30f;
                            if (sx != 0 && lbvh.n_points >= 2) {
                                const float dx_f = axis_dist_f(qx_f, root_node.xmin, root_node.xmax);
                                if (dx_f * dx_f > compute_thresh_sq_f(sh.rmax_f, r_cap_f, delta_f)) continue;
                            }
                            const float sr_safe = skip_r_raw - 4.0f * delta_f;
                            const float skip_below_f_safe = sr_safe > 0.0f ? (sr_safe * sr_safe) : 0.0f;
                            const bool is_zero = (sx == 0) && (sy == 0) && (sz == 0);
                            code = warp_clip_lbvh_shift(
                                sh, lane, lbvh, lbvh_f, global_1,
                                qx, qy, qz, qx_f, qy_f, qz_f, delta_f, is_zero,
                                pre_lo, pre_hi, pre_clip_f_safe, r_cap_f, skip_below_f_safe
                            );
                        }
                    }
                }
                if (code != 0 || sh.is_empty) {
                    break;
                }
                needed_sq = 4.0 * sh.rmax_sq * 1.000001;
                if (r_cap_sq >= needed_sq) {
                    break;
                }
                prev_cap_sq = r_cap_sq;
                const double next_grow = 4.0 * r_cap_sq > needed_sq * 1.0e-6 ? 4.0 * r_cap_sq : needed_sq * 1.0e-6;
                r_cap_sq = next_grow < needed_sq ? next_grow : needed_sq;
            }
        }
    }

    if (code == 0) {
        code = warp_compute_metrics_and_emit<ExtractGraph>(sh, lane, local_0, global_1, xi, yi, zi, out);
    }

    if (lane == 0) {
        if (code != 0) {
            out.status_codes[local_0] = STATUS_NEEDS_FULL_FALLBACK;
            const int32_t slot = atomicAdd(fb_ptr, 1);
            if (slot < fb_cap) {
                fb_cells[slot] = local_0;
            }
        } else {
            out.status_codes[local_0] = 0;
        }
    }
}

struct WarpCellSmemF32 {
    union {
        struct {
            float pnx[FAST_PLANES_CAP];
            float pny[FAST_PLANES_CAP];
            float pnz[FAST_PLANES_CAP];
            float pd[FAST_PLANES_CAP];
            float vx[FAST_VERTICES_CAP];
            float vy[FAST_VERTICES_CAP];
            float vz[FAST_VERTICES_CAP];
            float verr[FAST_VERTICES_CAP];
            float tmp_vx[WARP_TMP_APPEND_CAP];
            float tmp_vy[WARP_TMP_APPEND_CAP];
            float tmp_vz[WARP_TMP_APPEND_CAP];
            float tmp_verr[WARP_TMP_APPEND_CAP];
            uint32_t tmp_vp[WARP_TMP_APPEND_CAP];
            int32_t stack_node[WARP_LBVH_STACK_CAP];
            float stack_dist[WARP_LBVH_STACK_CAP];
            uint8_t c_list[FAST_VERTICES_CAP];
        } p1;
        struct {
            double pnx[32];
            double pny[32];
            double pnz[32];
            double pd[32];
            double vx[FAST_VERTICES_CAP];
            double vy[FAST_VERTICES_CAP];
            double vz[FAST_VERTICES_CAP];
            int32_t pnbr[32];
            uint8_t ptag[32];
        } p2;
    } u;
    int32_t psrc[FAST_PLANES_CAP];
    uint32_t vplanes[FAST_VERTICES_CAP];
    float bb_xmin, bb_xmax;
    float bb_ymin, bb_ymax;
    float bb_zmin, bb_zmax;
    float rmax_sq;
    float rmax_f;
    float max_verr;
    float cell_scale;
    int32_t n_planes;
    int32_t n_vertices;
    uint8_t pshift[FAST_PLANES_CAP];
    bool is_empty;
};

__device__ __forceinline__ void warp_f32_init_box_bounds(
    WarpCellSmemF32& sh,
    int32_t lane,
    double lo_x, double hi_x,
    double lo_y, double hi_y,
    double lo_z, double hi_z
) {
    if (lane == 0) {
        const float lx0 = static_cast<float>(lo_x);
        const float lx1 = static_cast<float>(hi_x);
        const float ly0 = static_cast<float>(lo_y);
        const float ly1 = static_cast<float>(hi_y);
        const float lz0 = static_cast<float>(lo_z);
        const float lz1 = static_cast<float>(hi_z);
        const uint8_t zero_sh = encode_periodic_shift(0, 0, 0);

        sh.u.p1.pnx[0] = -1.0f; sh.u.p1.pny[0] =  0.0f; sh.u.p1.pnz[0] =  0.0f; sh.u.p1.pd[0] =  lx0; sh.psrc[0] = -1; sh.pshift[0] = zero_sh;
        sh.u.p1.pnx[1] =  1.0f; sh.u.p1.pny[1] =  0.0f; sh.u.p1.pnz[1] =  0.0f; sh.u.p1.pd[1] = -lx1; sh.psrc[1] = -2; sh.pshift[1] = zero_sh;
        sh.u.p1.pnx[2] =  0.0f; sh.u.p1.pny[2] = -1.0f; sh.u.p1.pnz[2] =  0.0f; sh.u.p1.pd[2] =  ly0; sh.psrc[2] = -3; sh.pshift[2] = zero_sh;
        sh.u.p1.pnx[3] =  0.0f; sh.u.p1.pny[3] =  1.0f; sh.u.p1.pnz[3] =  0.0f; sh.u.p1.pd[3] = -ly1; sh.psrc[3] = -4; sh.pshift[3] = zero_sh;
        sh.u.p1.pnx[4] =  0.0f; sh.u.p1.pny[4] =  0.0f; sh.u.p1.pnz[4] = -1.0f; sh.u.p1.pd[4] =  lz0; sh.psrc[4] = -5; sh.pshift[4] = zero_sh;
        sh.u.p1.pnx[5] =  0.0f; sh.u.p1.pny[5] =  0.0f; sh.u.p1.pnz[5] =  1.0f; sh.u.p1.pd[5] = -lz1; sh.psrc[5] = -6; sh.pshift[5] = zero_sh;
        sh.n_planes = 6;

        sh.u.p1.vx[0] = lx0; sh.u.p1.vy[0] = ly0; sh.u.p1.vz[0] = lz0; sh.vplanes[0] = pack_vplanes(0, 4, 2);
        sh.u.p1.vx[1] = lx1; sh.u.p1.vy[1] = ly0; sh.u.p1.vz[1] = lz0; sh.vplanes[1] = pack_vplanes(1, 2, 4);
        sh.u.p1.vx[2] = lx1; sh.u.p1.vy[2] = ly1; sh.u.p1.vz[2] = lz0; sh.vplanes[2] = pack_vplanes(1, 4, 3);
        sh.u.p1.vx[3] = lx0; sh.u.p1.vy[3] = ly1; sh.u.p1.vz[3] = lz0; sh.vplanes[3] = pack_vplanes(0, 3, 4);
        sh.u.p1.vx[4] = lx0; sh.u.p1.vy[4] = ly0; sh.u.p1.vz[4] = lz1; sh.vplanes[4] = pack_vplanes(5, 0, 2);
        sh.u.p1.vx[5] = lx1; sh.u.p1.vy[5] = ly0; sh.u.p1.vz[5] = lz1; sh.vplanes[5] = pack_vplanes(5, 2, 1);
        sh.u.p1.vx[6] = lx1; sh.u.p1.vy[6] = ly1; sh.u.p1.vz[6] = lz1; sh.vplanes[6] = pack_vplanes(5, 1, 3);
        sh.u.p1.vx[7] = lx0; sh.u.p1.vy[7] = ly1; sh.u.p1.vz[7] = lz1; sh.vplanes[7] = pack_vplanes(5, 3, 0);
        sh.n_vertices = 8;

        const float ex = lx1 - lx0;
        const float ey = ly1 - ly0;
        const float ez = lz1 - lz0;
        sh.cell_scale = ex > ey ? (ex > ez ? ex : ez) : (ey > ez ? ey : ez);
        sh.is_empty = false;

        float mv = 0.0f;
        for (int32_t v = 0; v < 8; ++v) {
            const float ve = 1.0e-6f * (fabsf(sh.u.p1.vx[v]) + fabsf(sh.u.p1.vy[v]) + fabsf(sh.u.p1.vz[v])) + 1.0e-30f;
            sh.u.p1.verr[v] = ve;
            if (ve > mv) mv = ve;
        }
        sh.max_verr = mv;
        const float mx = fabsf(lx0) > fabsf(lx1) ? lx0 : lx1;
        const float my = fabsf(ly0) > fabsf(ly1) ? ly0 : ly1;
        const float mz = fabsf(lz0) > fabsf(lz1) ? lz0 : lz1;
        const float cur_rf = sqrtf(mx * mx + my * my + mz * mz);
        sh.rmax_f = (cur_rf + mv) * 1.00001f;
        sh.rmax_sq = sh.rmax_f * sh.rmax_f;
        const float pad = mv + 1.0e-5f * sh.rmax_f;
        sh.bb_xmin = lx0 - pad; sh.bb_xmax = lx1 + pad;
        sh.bb_ymin = ly0 - pad; sh.bb_ymax = ly1 + pad;
        sh.bb_zmin = lz0 - pad; sh.bb_zmax = lz1 + pad;
    }
    __syncwarp();
}

__device__ __forceinline__ void warp_f32_compact_unused_planes(WarpCellSmemF32& sh, int32_t lane) {
    const int32_t nv = sh.n_vertices;
    const int32_t np = sh.n_planes;
    uint64_t my_used = 0;
    if (lane < nv) {
        const uint32_t vp = sh.vplanes[lane];
        my_used |= (uint64_t(1) << (vp & 0xFFu));
        my_used |= (uint64_t(1) << ((vp >> 8) & 0xFFu));
        my_used |= (uint64_t(1) << ((vp >> 16) & 0xFFu));
    }
    if (nv > 32 && lane + 32 < nv) {
        const uint32_t vp = sh.vplanes[lane + 32];
        my_used |= (uint64_t(1) << (vp & 0xFFu));
        my_used |= (uint64_t(1) << ((vp >> 8) & 0xFFu));
        my_used |= (uint64_t(1) << ((vp >> 16) & 0xFFu));
    }
    const uint64_t used_mask = warp_reduce_or_u64(my_used);
    const int32_t new_count = __popcll(static_cast<unsigned long long>(used_mask));
    if (new_count >= np) {
        return;
    }

    const bool keep0 = (lane < np) && (((used_mask >> lane) & uint64_t(1)) != 0);
    const bool keep1 = (np > 32) && (lane + 32 < np) && (((used_mask >> (lane + 32)) & uint64_t(1)) != 0);
    float px0 = 0.0f, py0 = 0.0f, pz0 = 0.0f, pd0 = 0.0f;
    int32_t ps0 = 0; uint8_t psh0 = 0; int32_t dst0 = 0;
    if (keep0) {
        px0 = sh.u.p1.pnx[lane]; py0 = sh.u.p1.pny[lane]; pz0 = sh.u.p1.pnz[lane]; pd0 = sh.u.p1.pd[lane];
        ps0 = sh.psrc[lane]; psh0 = sh.pshift[lane];
        dst0 = __popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << lane) - uint64_t(1))));
    }
    float px1 = 0.0f, py1 = 0.0f, pz1 = 0.0f, pd1 = 0.0f;
    int32_t ps1 = 0; uint8_t psh1 = 0; int32_t dst1 = 0;
    if (keep1) {
        const int32_t p1 = lane + 32;
        px1 = sh.u.p1.pnx[p1]; py1 = sh.u.p1.pny[p1]; pz1 = sh.u.p1.pnz[p1]; pd1 = sh.u.p1.pd[p1];
        ps1 = sh.psrc[p1]; psh1 = sh.pshift[p1];
        dst1 = __popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << p1) - uint64_t(1))));
    }
    __syncwarp();
    if (keep0) {
        sh.u.p1.pnx[dst0] = px0; sh.u.p1.pny[dst0] = py0; sh.u.p1.pnz[dst0] = pz0; sh.u.p1.pd[dst0] = pd0;
        sh.psrc[dst0] = ps0; sh.pshift[dst0] = psh0;
    }
    if (keep1) {
        sh.u.p1.pnx[dst1] = px1; sh.u.p1.pny[dst1] = py1; sh.u.p1.pnz[dst1] = pz1; sh.u.p1.pd[dst1] = pd1;
        sh.psrc[dst1] = ps1; sh.pshift[dst1] = psh1;
    }
    if (lane < nv) {
        const uint32_t vp = sh.vplanes[lane];
        const uint32_t a = vp & 0xFFu;
        const uint32_t b = (vp >> 8) & 0xFFu;
        const uint32_t c = (vp >> 16) & 0xFFu;
        const uint8_t na = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << a) - uint64_t(1)))));
        const uint8_t nb = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << b) - uint64_t(1)))));
        const uint8_t nc = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << c) - uint64_t(1)))));
        sh.vplanes[lane] = pack_vplanes(na, nb, nc);
    }
    if (nv > 32 && lane + 32 < nv) {
        const uint32_t vp = sh.vplanes[lane + 32];
        const uint32_t a = vp & 0xFFu;
        const uint32_t b = (vp >> 8) & 0xFFu;
        const uint32_t c = (vp >> 16) & 0xFFu;
        const uint8_t na = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << a) - uint64_t(1)))));
        const uint8_t nb = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << b) - uint64_t(1)))));
        const uint8_t nc = static_cast<uint8_t>(__popcll(static_cast<unsigned long long>(used_mask & ((uint64_t(1) << c) - uint64_t(1)))));
        sh.vplanes[lane + 32] = pack_vplanes(na, nb, nc);
    }
    if (lane == 0) {
        sh.n_planes = new_count;
    }
    __syncwarp();
}

__device__ __forceinline__ int32_t warp_f32_clip_halfspace(
    WarpCellSmemF32& sh,
    int32_t lane,
    float nx_in, float ny_in, float nz_in, float d_in,
    int32_t plane_src,
    uint8_t shift_code
) {
    if (sh.is_empty) {
        return 0;
    }
    const float norm_sq = nx_in * nx_in + ny_in * ny_in + nz_in * nz_in;
    if (norm_sq <= 1.0e-30f) {
        return 10;
    }
    const float inv_norm = rsqrtf(norm_sq);
    const float nx = nx_in * inv_norm;
    const float ny = ny_in * inv_norm;
    const float nz = nz_in * inv_norm;
    const float d = d_in * inv_norm;
    const float abs_d = fabsf(d);

    const int32_t nv = sh.n_vertices;
    bool pos0 = false, amb0 = false;
    if (lane < nv) {
        const float vx = sh.u.p1.vx[lane];
        const float vy = sh.u.p1.vy[lane];
        const float vz = sh.u.p1.vz[lane];
        const float sd = nx * vx + ny * vy + nz * vz + d;
        const float tol = sh.u.p1.verr[lane] + 2.0e-6f * (fabsf(vx) + fabsf(vy) + fabsf(vz) + abs_d) + 1.0e-30f;
        pos0 = (sd > tol);
        amb0 = (!pos0) && (sd >= -tol);
    }
    bool pos1 = false, amb1 = false;
    if (nv > 32 && lane + 32 < nv) {
        const int32_t v1 = lane + 32;
        const float vx = sh.u.p1.vx[v1];
        const float vy = sh.u.p1.vy[v1];
        const float vz = sh.u.p1.vz[v1];
        const float sd = nx * vx + ny * vy + nz * vz + d;
        const float tol = sh.u.p1.verr[v1] + 2.0e-6f * (fabsf(vx) + fabsf(vy) + fabsf(vz) + abs_d) + 1.0e-30f;
        pos1 = (sd > tol);
        amb1 = (!pos1) && (sd >= -tol);
    }
    if (__any_sync(0xFFFFFFFFu, amb0 || amb1)) {
        return 12;
    }

    const uint32_t clip_lo = __ballot_sync(0xFFFFFFFFu, pos0);
    const uint32_t clip_hi = (nv > 32) ? __ballot_sync(0xFFFFFFFFu, pos1) : 0u;
    const uint64_t clipped = static_cast<uint64_t>(clip_lo) | (static_cast<uint64_t>(clip_hi) << 32);
    const int32_t n_clipped = __popcll(static_cast<unsigned long long>(clipped));

    if (n_clipped == 0) {
        return 0;
    }
    if (n_clipped == nv) {
        return 13;
    }

    if (sh.n_planes >= FAST_PLANES_CAP) {
        warp_f32_compact_unused_planes(sh, lane);
        if (sh.n_planes >= FAST_PLANES_CAP) {
            return 14;
        }
    }

    const uint8_t new_plane = static_cast<uint8_t>(sh.n_planes);
    if (lane == 0) {
        sh.u.p1.pnx[new_plane] = nx;
        sh.u.p1.pny[new_plane] = ny;
        sh.u.p1.pnz[new_plane] = nz;
        sh.u.p1.pd[new_plane] = d;
        sh.psrc[new_plane] = plane_src;
        sh.pshift[new_plane] = shift_code;
        sh.n_planes = static_cast<int32_t>(new_plane) + 1;
    }

    const int32_t n_lo = __popc(clip_lo);
    if ((clip_lo >> lane) & 1u) {
        sh.u.p1.c_list[__popc(clip_lo & ((1u << lane) - 1u))] = static_cast<uint8_t>(lane);
    }
    if (clip_hi != 0u && ((clip_hi >> lane) & 1u)) {
        sh.u.p1.c_list[n_lo + __popc(clip_hi & ((1u << lane) - 1u))] = static_cast<uint8_t>(lane + 32);
    }
    __syncwarp();

    const uint64_t valid_mask = nv >= 64 ? ~uint64_t(0) : ((uint64_t(1) << nv) - uint64_t(1));
    const uint64_t kept = (~clipped) & valid_mask;
    const int32_t n_kept = nv - n_clipped;
    const bool scan_clipped = (n_clipped <= n_kept);

    int32_t append_count = 0;
    const int32_t total_edges = 3 * n_clipped;
    for (int32_t base_e = 0; base_e < total_edges; base_e += 32) {
        const int32_t e_idx = base_e + lane;
        bool is_boundary = false;
        bool det_fail = false;
        float ix = 0.0f, iy = 0.0f, iz = 0.0f, ierr = 0.0f;
        uint32_t ivp = 0;

        if (e_idx < total_edges) {
            const int32_t ci = e_idx / 3;
            const int32_t edge_slot = e_idx - 3 * ci;
            const int32_t v = static_cast<int32_t>(sh.u.p1.c_list[ci]);
            const uint32_t vpv = sh.vplanes[v];
            const uint8_t p0 = static_cast<uint8_t>(vpv & 0xFFu);
            const uint8_t p1 = static_cast<uint8_t>((vpv >> 8) & 0xFFu);
            const uint8_t p2 = static_cast<uint8_t>((vpv >> 16) & 0xFFu);
            const uint8_t ea = edge_slot == 0 ? p0 : (edge_slot == 1 ? p1 : p2);
            const uint8_t eb = edge_slot == 0 ? p1 : (edge_slot == 1 ? p2 : p0);
            const uint32_t rev_ab = static_cast<uint32_t>(eb) | (static_cast<uint32_t>(ea) << 8);

            bool has_boundary = false;
            if (scan_clipped) {
                bool twin_clipped = false;
                uint64_t mb = clipped & ~(uint64_t(1) << v);
                while (mb != 0) {
                    const int32_t c = __ffsll(static_cast<long long>(mb)) - 1;
                    mb &= (mb - uint64_t(1));
                    if (vplanes_has_directed_edge(sh.vplanes[c], rev_ab, eb, ea)) {
                        twin_clipped = true;
                        break;
                    }
                }
                has_boundary = !twin_clipped;
            } else {
                uint64_t kb = kept;
                while (kb != 0) {
                    const int32_t k = __ffsll(static_cast<long long>(kb)) - 1;
                    kb &= (kb - uint64_t(1));
                    if (vplanes_has_directed_edge(sh.vplanes[k], rev_ab, eb, ea)) {
                        has_boundary = true;
                        break;
                    }
                }
            }

            if (has_boundary) {
                if (!intersect_three_planes_f32(
                        sh.u.p1.pnx[ea], sh.u.p1.pny[ea], sh.u.p1.pnz[ea], sh.u.p1.pd[ea],
                        sh.u.p1.pnx[eb], sh.u.p1.pny[eb], sh.u.p1.pnz[eb], sh.u.p1.pd[eb],
                        nx, ny, nz, d,
                        ix, iy, iz, ierr)) {
                    det_fail = true;
                } else {
                    is_boundary = true;
                    ivp = pack_vplanes(ea, eb, new_plane);
                }
            }
        }

        if (__any_sync(0xFFFFFFFFu, det_fail)) {
            return 16;
        }
        const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, is_boundary);
        const int32_t wcnt = __popc(bmask);
        if (append_count + wcnt > WARP_TMP_APPEND_CAP || (n_kept + append_count + wcnt) > FAST_VERTICES_CAP) {
            return 15;
        }
        if (is_boundary) {
            const int32_t dst = append_count + __popc(bmask & ((1u << lane) - 1u));
            sh.u.p1.tmp_vx[dst] = ix;
            sh.u.p1.tmp_vy[dst] = iy;
            sh.u.p1.tmp_vz[dst] = iz;
            sh.u.p1.tmp_verr[dst] = ierr;
            sh.u.p1.tmp_vp[dst] = ivp;
        }
        append_count += wcnt;
    }
    __syncwarp();

    const bool keep0 = ((kept >> lane) & uint64_t(1)) != 0;
    const bool keep1 = (nv > 32) && (((kept >> (lane + 32)) & uint64_t(1)) != 0);
    float kx0 = 0.0f, ky0 = 0.0f, kz0 = 0.0f, ke0 = 0.0f; uint32_t kp0 = 0; int32_t w0 = 0;
    if (keep0) {
        kx0 = sh.u.p1.vx[lane]; ky0 = sh.u.p1.vy[lane]; kz0 = sh.u.p1.vz[lane]; ke0 = sh.u.p1.verr[lane];
        kp0 = sh.vplanes[lane];
        w0 = __popcll(static_cast<unsigned long long>(kept & ((uint64_t(1) << lane) - uint64_t(1))));
    }
    float kx1 = 0.0f, ky1 = 0.0f, kz1 = 0.0f, ke1 = 0.0f; uint32_t kp1 = 0; int32_t w1 = 0;
    if (keep1) {
        const int32_t v1 = lane + 32;
        kx1 = sh.u.p1.vx[v1]; ky1 = sh.u.p1.vy[v1]; kz1 = sh.u.p1.vz[v1]; ke1 = sh.u.p1.verr[v1];
        kp1 = sh.vplanes[v1];
        w1 = __popcll(static_cast<unsigned long long>(kept & ((uint64_t(1) << v1) - uint64_t(1))));
    }
    __syncwarp();

    if (keep0) {
        sh.u.p1.vx[w0] = kx0; sh.u.p1.vy[w0] = ky0; sh.u.p1.vz[w0] = kz0; sh.u.p1.verr[w0] = ke0;
        sh.vplanes[w0] = kp0;
    }
    if (keep1) {
        sh.u.p1.vx[w1] = kx1; sh.u.p1.vy[w1] = ky1; sh.u.p1.vz[w1] = kz1; sh.u.p1.verr[w1] = ke1;
        sh.vplanes[w1] = kp1;
    }
    if (lane < append_count) {
        const int32_t dst = n_kept + lane;
        sh.u.p1.vx[dst] = sh.u.p1.tmp_vx[lane];
        sh.u.p1.vy[dst] = sh.u.p1.tmp_vy[lane];
        sh.u.p1.vz[dst] = sh.u.p1.tmp_vz[lane];
        sh.u.p1.verr[dst] = sh.u.p1.tmp_verr[lane];
        sh.vplanes[dst] = sh.u.p1.tmp_vp[lane];
    }
    __syncwarp();

    const int32_t new_nv = n_kept + append_count;
    if (new_nv < 4) {
        return 17;
    }

    float my_r2 = 0.0f;
    float my_ve = 0.0f;
    float my_x0 = 3.4e38f, my_x1 = -3.4e38f;
    float my_y0 = 3.4e38f, my_y1 = -3.4e38f;
    float my_z0 = 3.4e38f, my_z1 = -3.4e38f;
    if (lane < new_nv) {
        const float x = sh.u.p1.vx[lane]; const float y = sh.u.p1.vy[lane]; const float z = sh.u.p1.vz[lane];
        my_r2 = x * x + y * y + z * z;
        my_ve = sh.u.p1.verr[lane];
        my_x0 = x; my_x1 = x; my_y0 = y; my_y1 = y; my_z0 = z; my_z1 = z;
    }
    if (new_nv > 32 && lane + 32 < new_nv) {
        const int32_t v1 = lane + 32;
        const float x = sh.u.p1.vx[v1]; const float y = sh.u.p1.vy[v1]; const float z = sh.u.p1.vz[v1];
        const float r2 = x * x + y * y + z * z;
        if (r2 > my_r2) my_r2 = r2;
        const float ve = sh.u.p1.verr[v1];
        if (ve > my_ve) my_ve = ve;
        if (x < my_x0) my_x0 = x; if (x > my_x1) my_x1 = x;
        if (y < my_y0) my_y0 = y; if (y > my_y1) my_y1 = y;
        if (z < my_z0) my_z0 = z; if (z > my_z1) my_z1 = z;
    }

    const float max_r2 = warp_reduce_max_f(my_r2);
    const float max_ve = warp_reduce_max_f(my_ve);
    const float gx0 = warp_reduce_min_f(my_x0);
    const float gx1 = warp_reduce_max_f(my_x1);
    const float gy0 = warp_reduce_min_f(my_y0);
    const float gy1 = warp_reduce_max_f(my_y1);
    const float gz0 = warp_reduce_min_f(my_z0);
    const float gz1 = warp_reduce_max_f(my_z1);

    if (lane == 0) {
        sh.n_vertices = new_nv;
        sh.max_verr = max_ve;
        const float cur_rf = sqrtf(max_r2);
        const float rf = (cur_rf + max_ve) * 1.00001f;
        sh.rmax_f = rf;
        sh.rmax_sq = rf * rf;
        const float pad = max_ve + 1.0e-5f * rf;
        sh.bb_xmin = gx0 - pad; sh.bb_xmax = gx1 + pad;
        sh.bb_ymin = gy0 - pad; sh.bb_ymax = gy1 + pad;
        sh.bb_zmin = gz0 - pad; sh.bb_zmax = gz1 + pad;
        const float floor_s = 1.0e-6f * sh.cell_scale;
        sh.cell_scale = cur_rf > floor_s ? cur_rf : floor_s;
    }
    __syncwarp();
    return 0;
}

__device__ __forceinline__ int32_t warp_f32_clip_lbvh_leaf(
    WarpCellSmemF32& sh,
    int32_t lane,
    const TyphoonLBVHView& lbvh,
    const LBVHF32View& lbvh_f,
    int32_t global_cell_1based,
    double qx, double qy, double qz,
    float qx_f, float qy_f, float qz_f,
    float delta_f,
    bool is_zero_shift,
    uint8_t shift_code,
    int32_t leaf_1based,
    float r_cap_f
) {
    const int32_t l0 = leaf_1based - 1;
    const LBVHPointF32 pt = lbvh_f.pts[l0];
    const float rx_f = pt.x - qx_f;
    const float ry_f = pt.y - qy_f;
    const float rz_f = pt.z - qz_f;
    const float dist_sq_f = rx_f * rx_f + ry_f * ry_f + rz_f * rz_f;
    const float thresh_f = compute_thresh_sq_f(sh.rmax_f, r_cap_f, delta_f);
    if (dist_sq_f > thresh_f) {
        return 0;
    }
    const float abs_sum = fabsf(rx_f) + fabsf(ry_f) + fabsf(rz_f);
    const float dist_f = sqrtf(dist_sq_f);
    const float base_margin = delta_f * (3.0f * sh.rmax_f + abs_sum + 3.0f * delta_f)
                            + 6.0e-6f * (sh.rmax_f * abs_sum + dist_sq_f)
                            + 4.0e-6f * sh.cell_scale * dist_f;
    const float half_d2_aabb = -0.5f * dist_sq_f + base_margin + sh.max_verr * dist_f;
    const float aabb_max = (rx_f >= 0.0f ? rx_f * sh.bb_xmax : rx_f * sh.bb_xmin)
                         + (ry_f >= 0.0f ? ry_f * sh.bb_ymax : ry_f * sh.bb_ymin)
                         + (rz_f >= 0.0f ? rz_f * sh.bb_zmax : rz_f * sh.bb_zmin);
    if (aabb_max + half_d2_aabb <= 0.0f) {
        return 0;
    }

    const int32_t nv = sh.n_vertices;
    const float half_d2_base = -0.5f * dist_sq_f + base_margin;
    bool hit = false;
    if (lane < nv) {
        if (rx_f * sh.u.p1.vx[lane] + ry_f * sh.u.p1.vy[lane] + rz_f * sh.u.p1.vz[lane] + half_d2_base + sh.u.p1.verr[lane] * dist_f > 0.0f) {
            hit = true;
        }
    }
    if (!hit && nv > 32 && (lane + 32 < nv)) {
        const int32_t v1 = lane + 32;
        if (rx_f * sh.u.p1.vx[v1] + ry_f * sh.u.p1.vy[v1] + rz_f * sh.u.p1.vz[v1] + half_d2_base + sh.u.p1.verr[v1] * dist_f > 0.0f) {
            hit = true;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, hit)) {
        return 0;
    }

    const int32_t k1 = lbvh.sorted_indices[l0];
    if (is_zero_shift && k1 == global_cell_1based) {
        return 0;
    }

    const float rx = static_cast<float>(lbvh.sorted_x[l0] - qx);
    const float ry = static_cast<float>(lbvh.sorted_y[l0] - qy);
    const float rz = static_cast<float>(lbvh.sorted_z[l0] - qz);
    const float dist_sq = rx * rx + ry * ry + rz * rz;
    if (dist_sq <= 1.0e-24f) {
        return 0;
    }
    return warp_f32_clip_halfspace(sh, lane, rx, ry, rz, -0.5f * dist_sq, l0, shift_code);
}

__device__ __forceinline__ int32_t warp_f32_clip_lbvh_shift(
    WarpCellSmemF32& sh,
    int32_t lane,
    const TyphoonLBVHView& lbvh,
    const LBVHF32View& lbvh_f,
    int32_t global_cell_1based,
    double qx, double qy, double qz,
    float qx_f, float qy_f, float qz_f,
    float delta_f,
    bool is_zero_shift,
    uint8_t shift_code,
    int32_t pre_lo,
    int32_t pre_hi,
    float pre_clip_f_safe,
    float r_cap_f,
    float skip_below_f_safe
) {
    if (lbvh.n_points <= 0) {
        return 0;
    }
    int32_t sp = 0;
    if (lbvh.n_points == 1) {
        if (lane == 0) {
            sh.u.p1.stack_node[0] = -1;
            sh.u.p1.stack_dist[0] = 0.0f;
        }
        sp = 1;
    } else {
        const float d_root = aabb_min_dist_sq_f(qx_f, qy_f, qz_f, lbvh_f.nodes[0]);
        const float thresh0 = compute_thresh_sq_f(sh.rmax_f, r_cap_f, delta_f);
        if (d_root > thresh0) {
            return 0;
        }
        if (lane == 0) {
            sh.u.p1.stack_node[0] = 1;
            sh.u.p1.stack_dist[0] = d_root;
        }
        sp = 1;
    }
    __syncwarp();

    while (sp > 0) {
        const float thresh = compute_thresh_sq_f(sh.rmax_f, r_cap_f, delta_f);
        const int32_t max_pop = (sp <= 32) ? 16 : 1;
        const int32_t batch = (sp < max_pop) ? sp : max_pop;
        sp -= batch;

        int32_t curr = 0;
        bool active = false;
        if (lane < batch) {
            const float d_pop = sh.u.p1.stack_dist[sp + lane];
            if (d_pop <= thresh) {
                curr = sh.u.p1.stack_node[sp + lane];
                active = true;
            }
        }
        __syncwarp();

        bool has_first = false, has_second = false;
        int32_t c_first = 0, c_second = 0;
        float d_first = 0.0f, d_second = 0.0f;
        bool leaf_cand = false;

        if (active) {
            if (curr < 0) {
                const int32_t leaf_1based = -curr;
                const int32_t l0 = leaf_1based - 1;
                const LBVHPointF32 pt = lbvh_f.pts[l0];
                const float rx_f = pt.x - qx_f;
                const float ry_f = pt.y - qy_f;
                const float rz_f = pt.z - qz_f;
                const float dist_sq_f = rx_f * rx_f + ry_f * ry_f + rz_f * rz_f;
                const bool skip_pre = is_zero_shift && (pre_clip_f_safe > 0.0f) && (leaf_1based >= pre_lo) && (leaf_1based <= pre_hi) && (dist_sq_f < pre_clip_f_safe);
                if (!skip_pre && dist_sq_f <= thresh && !(skip_below_f_safe > 0.0f && dist_sq_f < skip_below_f_safe)) {
                    const float abs_sum = fabsf(rx_f) + fabsf(ry_f) + fabsf(rz_f);
                    const float dist_f = sqrtf(dist_sq_f);
                    const float margin_f = delta_f * (3.0f * sh.rmax_f + abs_sum + 3.0f * delta_f)
                                         + 6.0e-6f * (sh.rmax_f * abs_sum + dist_sq_f)
                                         + (sh.max_verr + 4.0e-6f * sh.cell_scale) * dist_f;
                    const float aabb_max = (rx_f >= 0.0f ? rx_f * sh.bb_xmax : rx_f * sh.bb_xmin)
                                         + (ry_f >= 0.0f ? ry_f * sh.bb_ymax : ry_f * sh.bb_ymin)
                                         + (rz_f >= 0.0f ? rz_f * sh.bb_zmax : rz_f * sh.bb_zmin);
                    if (aabb_max - 0.5f * dist_sq_f + margin_f > 0.0f) {
                        leaf_cand = true;
                    }
                }
            } else {
                const LBVHNodeF32 cnode = lbvh_f.nodes[curr - 1];
                const float aabb_gate = 0.25f * sh.rmax_f * sh.rmax_f;
                const int32_t lc = cnode.left;
                const int32_t rc = cnode.right;
                float dl = 3.4e38f;
                bool visit_l = false;
                if (lc < 0) {
                    const LBVHPointF32 pt = lbvh_f.pts[-lc - 1];
                    const float dx_l = pt.x - qx_f;
                    const float dy_l = pt.y - qy_f;
                    const float dz_l = pt.z - qz_f;
                    dl = dx_l * dx_l + dy_l * dy_l + dz_l * dz_l;
                    visit_l = (dl <= thresh) && (dl >= skip_below_f_safe);
                } else {
                    const LBVHNodeF32& ln = lbvh_f.nodes[lc - 1];
                    dl = aabb_min_dist_sq_f(qx_f, qy_f, qz_f, ln);
                    visit_l = (dl <= thresh) && (dl <= aabb_gate || aabb_node_can_clip_cell_f(
                        qx_f, qy_f, qz_f, ln,
                        sh.bb_xmin, sh.bb_xmax, sh.bb_ymin, sh.bb_ymax, sh.bb_zmin, sh.bb_zmax,
                        sh.rmax_f, dl, delta_f
                    ));
                }
                float dr = 3.4e38f;
                bool visit_r = false;
                if (rc < 0) {
                    const LBVHPointF32 pt = lbvh_f.pts[-rc - 1];
                    const float dx_r = pt.x - qx_f;
                    const float dy_r = pt.y - qy_f;
                    const float dz_r = pt.z - qz_f;
                    dr = dx_r * dx_r + dy_r * dy_r + dz_r * dz_r;
                    visit_r = (dr <= thresh) && (dr >= skip_below_f_safe);
                } else {
                    const LBVHNodeF32& rn = lbvh_f.nodes[rc - 1];
                    dr = aabb_min_dist_sq_f(qx_f, qy_f, qz_f, rn);
                    visit_r = (dr <= thresh) && (dr <= aabb_gate || aabb_node_can_clip_cell_f(
                        qx_f, qy_f, qz_f, rn,
                        sh.bb_xmin, sh.bb_xmax, sh.bb_ymin, sh.bb_ymax, sh.bb_zmin, sh.bb_zmax,
                        sh.rmax_f, dr, delta_f
                    ));
                }
                if (visit_l && visit_r) {
                    if (dl <= dr) {
                        c_first = rc; d_first = dr; c_second = lc; d_second = dl;
                    } else {
                        c_first = lc; d_first = dl; c_second = rc; d_second = dr;
                    }
                    has_first = true;
                    has_second = true;
                } else if (visit_l) {
                    c_first = lc; d_first = dl; has_first = true;
                } else if (visit_r) {
                    c_first = rc; d_first = dr; has_first = true;
                }
            }
        }

        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, has_first);
        const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, has_second);
        const int32_t cnt1 = __popc(m1);
        const int32_t cnt2 = __popc(m2);
        if (sp + cnt1 + cnt2 > WARP_LBVH_STACK_CAP) {
            return 18;
        }
        if (has_first) {
            const int32_t pos = sp + __popc(m1 & ((1u << lane) - 1u));
            sh.u.p1.stack_node[pos] = c_first;
            sh.u.p1.stack_dist[pos] = d_first;
        }
        if (has_second) {
            const int32_t pos = sp + cnt1 + __popc(m2 & ((1u << lane) - 1u));
            sh.u.p1.stack_node[pos] = c_second;
            sh.u.p1.stack_dist[pos] = d_second;
        }
        sp += cnt1 + cnt2;
        __syncwarp();

        uint32_t lmask = __ballot_sync(0xFFFFFFFFu, leaf_cand);
        while (lmask != 0) {
            const int32_t src_lane = __ffs(static_cast<int>(lmask)) - 1;
            lmask &= (lmask - 1u);
            const int32_t leaf_1based = __shfl_sync(0xFFFFFFFFu, -curr, src_lane);
            const int32_t code = warp_f32_clip_lbvh_leaf(
                sh, lane, lbvh, lbvh_f, global_cell_1based,
                qx, qy, qz, qx_f, qy_f, qz_f, delta_f, is_zero_shift, shift_code, leaf_1based, r_cap_f
            );
            if (code != 0 || sh.is_empty) {
                return code;
            }
        }
    }
    return 0;
}

template <bool ExtractGraph>
__device__ __forceinline__ int32_t warp_f32_polish_and_emit(
    WarpCellSmemF32& sh,
    int32_t lane,
    const TyphoonLBVHView& lbvh,
    const TyphoonDomainDesc& domain,
    int32_t local_0,
    int32_t global_cell_1based,
    double xi, double yi, double zi,
    double lx, double ly, double lz,
    double lo_x, double hi_x, double lo_y, double hi_y, double lo_z, double hi_z,
    const TyphoonCompactOut& out
) {
    const int32_t g0 = global_cell_1based - 1;
    if (sh.is_empty || sh.n_vertices < 4) {
        if (lane == 0) {
            out.volume[g0] = 0.0;
            out.centroid_x[g0] = xi;
            out.centroid_y[g0] = yi;
            out.centroid_z[g0] = zi;
            out.cell_scale[g0] = 1.0;
            out.max_radius_sq[g0] = 0.0;
            if constexpr (ExtractGraph) {
                out.cell_face_raw_base[local_0] = 0;
                out.cell_face_count[local_0] = 0;
            }
        }
        return 0;
    }

    warp_f32_compact_unused_planes(sh, lane);
    const int32_t np = sh.n_planes;
    const int32_t nv = sh.n_vertices;
    if (np > 32 || nv < 4) {
        return 19;
    }

    const bool active_p = (lane < np);
    double nx_p = 0.0, ny_p = 0.0, nz_p = 0.0, d_p = 0.0;
    int32_t nbr_p = 0;
    uint8_t tag_p = 0;
    bool plane_ok = true;
    if (active_p) {
        plane_ok = reconstruct_exact_plane_d(
            sh.psrc[lane], sh.pshift[lane], lbvh, domain, xi, yi, zi, lx, ly, lz,
            lo_x, hi_x, lo_y, hi_y, lo_z, hi_z,
            nx_p, ny_p, nz_p, d_p
        );
        if constexpr (ExtractGraph) {
            reconstruct_plane_nbr_tag(sh.psrc[lane], sh.pshift[lane], lbvh, domain, global_cell_1based, nbr_p, tag_p);
        }
    }
    if (__any_sync(0xFFFFFFFFu, !plane_ok)) {
        return 20;
    }

    __syncwarp();
    if (active_p) {
        sh.u.p2.pnx[lane] = nx_p;
        sh.u.p2.pny[lane] = ny_p;
        sh.u.p2.pnz[lane] = nz_p;
        sh.u.p2.pd[lane] = d_p;
        if constexpr (ExtractGraph) {
            sh.u.p2.pnbr[lane] = nbr_p;
            sh.u.p2.ptag[lane] = tag_p;
        }
    }
    __syncwarp();

    bool v_ok = true;
    double my_r2 = 0.0;
    if (lane < nv) {
        const uint32_t vp = sh.vplanes[lane];
        const uint8_t p0 = static_cast<uint8_t>(vp & 0xFFu);
        const uint8_t p1 = static_cast<uint8_t>((vp >> 8) & 0xFFu);
        const uint8_t p2 = static_cast<uint8_t>((vp >> 16) & 0xFFu);
        double vx_v, vy_v, vz_v;
        v_ok = intersect_three_planes_fast(
            sh.u.p2.pnx[p0], sh.u.p2.pny[p0], sh.u.p2.pnz[p0], sh.u.p2.pd[p0],
            sh.u.p2.pnx[p1], sh.u.p2.pny[p1], sh.u.p2.pnz[p1], sh.u.p2.pd[p1],
            sh.u.p2.pnx[p2], sh.u.p2.pny[p2], sh.u.p2.pnz[p2], sh.u.p2.pd[p2],
            vx_v, vy_v, vz_v
        );
        sh.u.p2.vx[lane] = vx_v;
        sh.u.p2.vy[lane] = vy_v;
        sh.u.p2.vz[lane] = vz_v;
        my_r2 = vx_v * vx_v + vy_v * vy_v + vz_v * vz_v;
    }
    if (nv > 32 && lane + 32 < nv) {
        const int32_t v1 = lane + 32;
        const uint32_t vp = sh.vplanes[v1];
        const uint8_t p0 = static_cast<uint8_t>(vp & 0xFFu);
        const uint8_t p1 = static_cast<uint8_t>((vp >> 8) & 0xFFu);
        const uint8_t p2 = static_cast<uint8_t>((vp >> 16) & 0xFFu);
        double vx_v, vy_v, vz_v;
        const bool ok1 = intersect_three_planes_fast(
            sh.u.p2.pnx[p0], sh.u.p2.pny[p0], sh.u.p2.pnz[p0], sh.u.p2.pd[p0],
            sh.u.p2.pnx[p1], sh.u.p2.pny[p1], sh.u.p2.pnz[p1], sh.u.p2.pd[p1],
            sh.u.p2.pnx[p2], sh.u.p2.pny[p2], sh.u.p2.pnz[p2], sh.u.p2.pd[p2],
            vx_v, vy_v, vz_v
        );
        v_ok = v_ok && ok1;
        sh.u.p2.vx[v1] = vx_v;
        sh.u.p2.vy[v1] = vy_v;
        sh.u.p2.vz[v1] = vz_v;
        const double r2 = vx_v * vx_v + vy_v * vy_v + vz_v * vz_v;
        if (r2 > my_r2) my_r2 = r2;
    }
    if (__any_sync(0xFFFFFFFFu, !v_ok)) {
        return 21;
    }
    __syncwarp();

    const double rmax_sq = warp_reduce_max_d(my_r2);
    const double r_val = rmax_sq > 0.0 ? (rmax_sq * fast_rsqrt_d(rmax_sq)) : 0.0;
    const double domain_scale = lx > ly ? (lx > lz ? lx : lz) : (ly > lz ? ly : lz);
    const double floor_scale = 1.0e-12 * domain_scale;
    const double cell_scale = r_val > floor_scale ? r_val : floor_scale;

    uint8_t fv[WARP_MAX_FACE_DEG];
    uint8_t fq[WARP_MAX_FACE_DEG];
    uint8_t fr[WARP_MAX_FACE_DEG];
    int32_t fdeg = 0;
    bool face_ovf = false;

    for (int32_t v = 0; v < nv; ++v) {
        const uint32_t vp = sh.vplanes[v];
        if (active_p) {
            const uint8_t p0 = static_cast<uint8_t>(vp & 0xFFu);
            const uint8_t p1 = static_cast<uint8_t>((vp >> 8) & 0xFFu);
            const uint8_t p2 = static_cast<uint8_t>((vp >> 16) & 0xFFu);
            if (p0 == lane) {
                if (fdeg < WARP_MAX_FACE_DEG) { fv[fdeg] = static_cast<uint8_t>(v); fq[fdeg] = p1; fr[fdeg] = p2; ++fdeg; }
                else face_ovf = true;
            } else if (p1 == lane) {
                if (fdeg < WARP_MAX_FACE_DEG) { fv[fdeg] = static_cast<uint8_t>(v); fq[fdeg] = p2; fr[fdeg] = p0; ++fdeg; }
                else face_ovf = true;
            } else if (p2 == lane) {
                if (fdeg < WARP_MAX_FACE_DEG) { fv[fdeg] = static_cast<uint8_t>(v); fq[fdeg] = p0; fr[fdeg] = p1; ++fdeg; }
                else face_ovf = true;
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, face_ovf)) {
        return 25;
    }

    double face_vol6 = 0.0;
    double face_mx24 = 0.0;
    double face_my24 = 0.0;
    double face_mz24 = 0.0;
    double af_x2 = 0.0, af_y2 = 0.0, af_z2 = 0.0;
    double af_signed2 = 0.0;
    double fm_x6 = 0.0, fm_y6 = 0.0, fm_z6 = 0.0;

    if (active_p && fdeg >= 3) {
        const int32_t v_start = fv[0];
        uint8_t curr_r = fr[0];
        const double v0x = sh.u.p2.vx[v_start];
        const double v0y = sh.u.p2.vy[v_start];
        const double v0z = sh.u.p2.vz[v_start];

        int32_t v_prev = v_start;
        for (int32_t step = 0; step < fdeg; ++step) {
            int32_t v_next = -1;
            uint8_t next_r = 0;
            for (int32_t j = 0; j < fdeg; ++j) {
                if (fq[j] == curr_r) {
                    v_next = fv[j];
                    next_r = fr[j];
                    break;
                }
            }
            if (v_next < 0 || v_next == v_start) {
                break;
            }
            if (v_prev != v_start) {
                const double v1x = sh.u.p2.vx[v_prev];
                const double v1y = sh.u.p2.vy[v_prev];
                const double v1z = sh.u.p2.vz[v_prev];
                const double v2x = sh.u.p2.vx[v_next];
                const double v2y = sh.u.p2.vy[v_next];
                const double v2z = sh.u.p2.vz[v_next];

                const double e1x = v1x - v0x;
                const double e1y = v1y - v0y;
                const double e1z = v1z - v0z;
                const double e2x = v2x - v0x;
                const double e2y = v2y - v0y;
                const double e2z = v2z - v0z;

                const double tx = e1y * e2z - e1z * e2y;
                const double ty = e1z * e2x - e1x * e2z;
                const double tz = e1x * e2y - e1y * e2x;

                const double sum_x = v0x + v1x + v2x;
                const double sum_y = v0y + v1y + v2y;
                const double sum_z = v0z + v1z + v2z;

                af_x2 += tx;
                af_y2 += ty;
                af_z2 += tz;
                if constexpr (ExtractGraph) {
                    const double tri_area2 = tx * nx_p + ty * ny_p + tz * nz_p;
                    af_signed2 += tri_area2;
                    fm_x6 += tri_area2 * sum_x;
                    fm_y6 += tri_area2 * sum_y;
                    fm_z6 += tri_area2 * sum_z;
                }
                const double tet6 = v0x * tx + v0y * ty + v0z * tz;
                face_vol6 += tet6;
                face_mx24 += tet6 * sum_x;
                face_my24 += tet6 * sum_y;
                face_mz24 += tet6 * sum_z;
            }
            v_prev = v_next;
            curr_r = next_r;
        }
        if constexpr (!ExtractGraph) {
            af_signed2 = af_x2 * nx_p + af_y2 * ny_p + af_z2 * nz_p;
        }
    }

    const double area_tol2 = 2.0e-14 * cell_scale * cell_scale;
    if (__any_sync(0xFFFFFFFFu, active_p && (af_signed2 < -area_tol2))) {
        return 23;
    }

    const double cerr_x2 = warp_reduce_sum_d(af_x2);
    const double cerr_y2 = warp_reduce_sum_d(af_y2);
    const double cerr_z2 = warp_reduce_sum_d(af_z2);
    const double total_area2 = warp_reduce_sum_d(af_signed2 > 0.0 ? af_signed2 : 0.0);
    const double cell_vol6 = warp_reduce_sum_d(face_vol6);
    const double cell_mx24 = warp_reduce_sum_d(face_mx24);
    const double cell_my24 = warp_reduce_sum_d(face_my24);
    const double cell_mz24 = warp_reduce_sum_d(face_mz24);

    const double cerr2_sq = cerr_x2 * cerr_x2 + cerr_y2 * cerr_y2 + cerr_z2 * cerr_z2;
    const double cerr2_lim = 1.0e-11 * total_area2;
    if (cell_vol6 <= 0.0 || total_area2 <= 0.0 || cerr2_sq > cerr2_lim * cerr2_lim) {
        return 24;
    }

    if (lane == 0) {
        constexpr double INV_6 = 1.0 / 6.0;
        out.volume[g0] = cell_vol6 * INV_6;
        const double inv_4v6 = fast_rcp_d(4.0 * cell_vol6);
        out.centroid_x[g0] = xi + cell_mx24 * inv_4v6;
        out.centroid_y[g0] = yi + cell_my24 * inv_4v6;
        out.centroid_z[g0] = zi + cell_mz24 * inv_4v6;
        out.cell_scale[g0] = cell_scale;
        out.max_radius_sq[g0] = rmax_sq;
    }

    if constexpr (ExtractGraph) {
        const double area_tol2_sq = area_tol2 * area_tol2;
        bool is_owned = false;
        if (active_p && fdeg >= 3) {
            const double area_mag2_sq = af_x2 * af_x2 + af_y2 * af_y2 + af_z2 * af_z2;
            if (area_mag2_sq > area_tol2_sq && af_signed2 > area_tol2) {
                is_owned = is_canonical_owned_face(global_cell_1based, nbr_p, tag_p, nx_p, ny_p, nz_p);
            }
        }
        const uint32_t own_mask = __ballot_sync(0xFFFFFFFFu, is_owned);
        const int32_t owned_cnt = __popc(own_mask);
        int64_t base = 0;
        if (lane == 0) {
            out.cell_face_count[local_0] = owned_cnt;
            if (owned_cnt > 0) {
                base = static_cast<int64_t>(atomicAdd(
                    reinterpret_cast<unsigned long long*>(out.face_cursor),
                    static_cast<unsigned long long>(owned_cnt)
                ));
            }
            out.cell_face_raw_base[local_0] = base;
        }
        base = static_cast<int64_t>(__shfl_sync(0xFFFFFFFFu, static_cast<long long>(base), 0));
        if (is_owned && (base + static_cast<int64_t>(owned_cnt) <= out.face_capacity)) {
            const int64_t slot = base + __popc(own_mask & ((1u << lane) - 1u));
            const double inv_3a2 = fast_rcp_d(3.0 * af_signed2);
            out.face_owner[slot] = global_cell_1based;
            out.face_neighbor[slot] = nbr_p;
            out.face_owner_plane[slot] = lane + 1;
            out.face_tag[slot] = tag_p;
            out.face_area[slot] = 0.5 * af_signed2;
            out.face_nx[slot] = nx_p;
            out.face_ny[slot] = ny_p;
            out.face_nz[slot] = nz_p;
            out.face_cx[slot] = xi + fm_x6 * inv_3a2;
            out.face_cy[slot] = yi + fm_y6 * inv_3a2;
            out.face_cz[slot] = zi + fm_z6 * inv_3a2;
            out.face_plane_d[slot] = d_p;
            out.face_inc_counts[slot] = (nbr_p > 0 && nbr_p <= out.n_owned_global) ? 2 : 1;
        }
    }
    return 0;
}

/**
 * Warp-cooperative FP32 shared-memory Voronoi clipper with in-shared-memory
 * exact-FP64 polish (CUDA Tier 1). Performs iterative halfspace clipping in FP32
 * with rigorous per-vertex error bounds `verr`, then reconstructs exact FP64
 * planes and vertices once in reused shared memory, verifying face areas and
 * Gauss divergence closure before emission. Any ambiguous or near-degenerate
 * cell falls back cleanly to Tier 2 (`typhoon_cuda_clip_voronoi_warp_kernel`).
 */
template <bool ExtractGraph, bool UseMorton>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 4)
void typhoon_cuda_clip_voronoi_warp_f32_kernel(
    const TyphoonLBVHView lbvh,
    const LBVHF32View lbvh_f,
    const TyphoonDomainDesc domain,
    const TyphoonCompactOut out,
    int32_t n_launch,
    int32_t* fb_ptr,
    int32_t* fb_cells,
    int32_t fb_cap
) {
    const int32_t warp_in_block = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t tid = static_cast<int32_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_in_block;
    if (tid >= n_launch) {
        return;
    }

    int32_t local_0, global_0, global_1, my_leaf_1based;
    double xi, yi, zi;
    if constexpr (UseMorton) {
        global_1 = lbvh.sorted_indices[tid];
        global_0 = global_1 - 1;
        local_0 = global_0 - out.cell_offset;
        if (local_0 < 0 || local_0 >= out.n_cells) {
            return;
        }
        my_leaf_1based = tid + 1;
        xi = lbvh.sorted_x[tid];
        yi = lbvh.sorted_y[tid];
        zi = lbvh.sorted_z[tid];
    } else {
        local_0 = tid;
        global_0 = local_0 + out.cell_offset;
        global_1 = global_0 + 1;
        my_leaf_1based = lbvh.inv_leaf[global_0];
        xi = lbvh.all_x[global_0];
        yi = lbvh.all_y[global_0];
        zi = lbvh.all_z[global_0];
    }

    __shared__ WarpCellSmemF32 smem[WARPS_PER_BLOCK];
    WarpCellSmemF32& sh = smem[warp_in_block];

    int32_t box_ok = 1;
    if (lane == 0) {
        if ((!domain.unbounded_x && !domain.periodic_x && (xi <= domain.xmin || xi >= domain.xmax)) ||
            (!domain.unbounded_y && !domain.periodic_y && (yi <= domain.ymin || yi >= domain.ymax)) ||
            (!domain.unbounded_z && !domain.periodic_z && (zi <= domain.zmin || zi >= domain.zmax))) {
            box_ok = 0;
        }
        for (int32_t i = 0; i < domain.n_extra_portals && box_ok; ++i) {
            const TyphoonPortalPlane& p = domain.extra_portals[i];
            if (p.nx * xi + p.ny * yi + p.nz * zi + p.d >= 0.0) {
                box_ok = 0;
            }
        }
    }
    const bool use_par_sdf = (domain.n_sdf_prims > 0 && domain.n_sdf_prims <= 32);
    double phi_l = 1.0, gx_l = 0.0, gy_l = 0.0, gz_l = 0.0;
    int32_t kind_l = -1;
    double cutoff_l = 0.0;
    bool sdf_out = false;
    if (__shfl_sync(0xFFFFFFFFu, box_ok, 0)) {
        if (use_par_sdf) {
            if (lane < domain.n_sdf_prims) {
                const TyphoonSDFPrimitive& prim = domain.sdf_prims[lane];
                kind_l = prim.kind;
                eval_sdf_primitive(prim, xi, yi, zi, phi_l, gx_l, gy_l, gz_l);
                if (phi_l <= 0.0) {
                    sdf_out = true;
                } else if (domain.mirror_band > 0.0 && kind_l >= SDF_KIND_SPHERE) {
                    cutoff_l = mirror_cutoff_primitive(prim, domain.mirror_band);
                }
            }
        } else if (domain.n_sdf_prims > 32) {
            if (lane == 0 && eval_full_sdf_phi(domain, xi, yi, zi) <= 0.0) {
                box_ok = 0;
            }
        }
    }
    if (!__shfl_sync(0xFFFFFFFFu, box_ok, 0) || __any_sync(0xFFFFFFFFu, sdf_out)) {
        if (lane == 0) {
            out.volume[global_0] = 0.0;
            out.centroid_x[global_0] = xi;
            out.centroid_y[global_0] = yi;
            out.centroid_z[global_0] = zi;
            out.cell_scale[global_0] = 1.0;
            out.max_radius_sq[global_0] = 0.0;
            if constexpr (ExtractGraph) {
                out.cell_face_raw_base[local_0] = 0;
                out.cell_face_count[local_0] = 0;
            }
            out.status_codes[local_0] = 0;
        }
        return;
    }

    const double lx = domain.unbounded_x ? 2.0 * domain.init_radius : (domain.xmax - domain.xmin);
    const double ly = domain.unbounded_y ? 2.0 * domain.init_radius : (domain.ymax - domain.ymin);
    const double lz = domain.unbounded_z ? 2.0 * domain.init_radius : (domain.zmax - domain.zmin);

    const double lo_x = domain.unbounded_x ? -domain.init_radius : (domain.periodic_x ? -0.5 * lx : (domain.xmin - xi));
    const double hi_x = domain.unbounded_x ?  domain.init_radius : (domain.periodic_x ?  0.5 * lx : (domain.xmax - xi));
    const double lo_y = domain.unbounded_y ? -domain.init_radius : (domain.periodic_y ? -0.5 * ly : (domain.ymin - yi));
    const double hi_y = domain.unbounded_y ?  domain.init_radius : (domain.periodic_y ?  0.5 * ly : (domain.ymax - yi));
    const double lo_z = domain.unbounded_z ? -domain.init_radius : (domain.periodic_z ? -0.5 * lz : (domain.zmin - zi));
    const double hi_z = domain.unbounded_z ?  domain.init_radius : (domain.periodic_z ?  0.5 * lz : (domain.zmax - zi));

    warp_f32_init_box_bounds(sh, lane, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z);

    const uint8_t zero_sh = encode_periodic_shift(0, 0, 0);
    int32_t code = 0;
    for (int32_t i = 0; i < domain.n_extra_portals; ++i) {
        const TyphoonPortalPlane& p = domain.extra_portals[i];
        const double d_loc = p.nx * xi + p.ny * yi + p.nz * zi + p.d;
        code = warp_f32_clip_halfspace(
            sh, lane, static_cast<float>(p.nx), static_cast<float>(p.ny), static_cast<float>(p.nz),
            static_cast<float>(d_loc), -(100 + i), zero_sh
        );
        if (code != 0 || sh.is_empty) break;
    }

    if (code == 0 && !sh.is_empty && domain.n_sdf_prims > 0) {
        if (use_par_sdf) {
            uint32_t pl_mask = __ballot_sync(0xFFFFFFFFu, lane < domain.n_sdf_prims && kind_l == SDF_KIND_PLANE);
            while (pl_mask != 0u) {
                const int32_t b = __ffs(static_cast<int>(pl_mask)) - 1;
                pl_mask &= (pl_mask - 1u);
                const float phi_b = static_cast<float>(__shfl_sync(0xFFFFFFFFu, phi_l, b));
                const float gx_b  = static_cast<float>(__shfl_sync(0xFFFFFFFFu, gx_l, b));
                const float gy_b  = static_cast<float>(__shfl_sync(0xFFFFFFFFu, gy_l, b));
                const float gz_b  = static_cast<float>(__shfl_sync(0xFFFFFFFFu, gz_l, b));
                code = warp_f32_clip_halfspace(sh, lane, -gx_b, -gy_b, -gz_b, -phi_b, -(10000 + b), zero_sh);
                if (code != 0 || sh.is_empty) break;
            }
            if (code == 0 && !sh.is_empty && domain.mirror_band > 0.0) {
                const double band = domain.mirror_band;
                const double neg_tol = -1.0e-12 * (band > 1.0 ? band : 1.0);
                uint32_t mir_mask = __ballot_sync(0xFFFFFFFFu, lane < domain.n_sdf_prims && kind_l >= SDF_KIND_SPHERE && phi_l > 0.0 && phi_l <= cutoff_l);
                while (mir_mask != 0u) {
                    const int32_t b = __ffs(static_cast<int>(mir_mask)) - 1;
                    mir_mask &= (mir_mask - 1u);
                    const double phi_b = __shfl_sync(0xFFFFFFFFu, phi_l, b);
                    const double gx_b  = __shfl_sync(0xFFFFFFFFu, gx_l, b);
                    const double gy_b  = __shfl_sync(0xFFFFFFFFu, gy_l, b);
                    const double gz_b  = __shfl_sync(0xFFFFFFFFu, gz_l, b);
                    const double mx = xi - 2.0 * phi_b * gx_b;
                    const double my = yi - 2.0 * phi_b * gy_b;
                    const double mz = zi - 2.0 * phi_b * gz_b;
                    const double rx = mx - xi;
                    const double ry = my - yi;
                    const double rz = mz - zi;
                    const double dist_sq = rx * rx + ry * ry + rz * rz;
                    if (dist_sq > 1.0e-28) {
                        bool is_neg = false;
                        if (lane < domain.n_sdf_prims) {
                            double pm, gmx, gmy, gmz;
                            eval_sdf_primitive(domain.sdf_prims[lane], mx, my, mz, pm, gmx, gmy, gmz);
                            is_neg = (pm < neg_tol);
                        }
                        if (__any_sync(0xFFFFFFFFu, is_neg)) {
                            code = warp_f32_clip_halfspace(
                                sh, lane, static_cast<float>(rx), static_cast<float>(ry), static_cast<float>(rz),
                                static_cast<float>(-0.5 * dist_sq), -(20000 + b), zero_sh
                            );
                            if (code != 0 || sh.is_empty) break;
                        }
                    }
                }
            }
        } else {
            for (int32_t i = 0; i < domain.n_sdf_prims; ++i) {
                const TyphoonSDFPrimitive& prim = domain.sdf_prims[i];
                if (prim.kind == SDF_KIND_PLANE) {
                    double phi = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                    if (lane == 0) eval_sdf_primitive(prim, xi, yi, zi, phi, gx, gy, gz);
                    const float pf = static_cast<float>(__shfl_sync(0xFFFFFFFFu, phi, 0));
                    const float gxf = static_cast<float>(__shfl_sync(0xFFFFFFFFu, gx, 0));
                    const float gyf = static_cast<float>(__shfl_sync(0xFFFFFFFFu, gy, 0));
                    const float gzf = static_cast<float>(__shfl_sync(0xFFFFFFFFu, gz, 0));
                    code = warp_f32_clip_halfspace(sh, lane, -gxf, -gyf, -gzf, -pf, -(10000 + i), zero_sh);
                    if (code != 0 || sh.is_empty) break;
                }
            }
            if (code == 0 && !sh.is_empty && domain.mirror_band > 0.0) {
                const double band = domain.mirror_band;
                const double neg_tol = -1.0e-12 * (band > 1.0 ? band : 1.0);
                for (int32_t i = 0; i < domain.n_sdf_prims; ++i) {
                    const TyphoonSDFPrimitive& prim = domain.sdf_prims[i];
                    if (prim.kind < SDF_KIND_SPHERE) continue;
                    int32_t do_clip = 0;
                    float rx_f = 0.0f, ry_f = 0.0f, rz_f = 0.0f, d_f = 0.0f;
                    if (lane == 0) {
                        double phi, gx, gy, gz;
                        eval_sdf_primitive(prim, xi, yi, zi, phi, gx, gy, gz);
                        const double cutoff = mirror_cutoff_primitive(prim, band);
                        if (phi > 0.0 && phi <= cutoff) {
                            const double mx = xi - 2.0 * phi * gx;
                            const double my = yi - 2.0 * phi * gy;
                            const double mz = zi - 2.0 * phi * gz;
                            if (eval_full_sdf_phi(domain, mx, my, mz) < neg_tol) {
                                const double rx = mx - xi, ry = my - yi, rz = mz - zi;
                                const double dist_sq = rx * rx + ry * ry + rz * rz;
                                if (dist_sq > 1.0e-28) {
                                    rx_f = static_cast<float>(rx); ry_f = static_cast<float>(ry);
                                    rz_f = static_cast<float>(rz); d_f = static_cast<float>(-0.5 * dist_sq);
                                    do_clip = 1;
                                }
                            }
                        }
                    }
                    if (__shfl_sync(0xFFFFFFFFu, do_clip, 0)) {
                        rx_f = __shfl_sync(0xFFFFFFFFu, rx_f, 0);
                        ry_f = __shfl_sync(0xFFFFFFFFu, ry_f, 0);
                        rz_f = __shfl_sync(0xFFFFFFFFu, rz_f, 0);
                        d_f  = __shfl_sync(0xFFFFFFFFu, d_f, 0);
                        code = warp_f32_clip_halfspace(sh, lane, rx_f, ry_f, rz_f, d_f, -(20000 + i), zero_sh);
                        if (code != 0 || sh.is_empty) break;
                    }
                }
            }
        }
    }

    if (code == 0 && !sh.is_empty) {
        const LBVHF32Meta meta = lbvh_f.meta[0];
        const double ox = meta.ox;
        const double oy = meta.oy;
        const double oz = meta.oz;
        const float domain_extent_f = meta.extent;
        const float xi_f = static_cast<float>(xi - ox);
        const float yi_f = static_cast<float>(yi - oy);
        const float zi_f = static_cast<float>(zi - oz);
        const float delta0_f = 2.0e-6f * (domain_extent_f + fabsf(xi_f) + fabsf(yi_f) + fabsf(zi_f)) + 1.0e-30f;

        float needed_sq = 4.0f * sh.rmax_sq * 1.0001f;
        float r_cap_sq = needed_sq;
        int32_t pre_lo = 1;
        int32_t pre_hi = 0;
        float pre_clip_f_safe = 0.0f;

        if (my_leaf_1based >= 1 && my_leaf_1based <= lbvh.n_points) {
            const int32_t cand_l1 = my_leaf_1based - 16 + lane;
            const bool valid_pre = (cand_l1 >= 1) && (cand_l1 <= lbvh.n_points) && (cand_l1 != my_leaf_1based);
            float my_d2 = 3.4e38f;
            if (valid_pre) {
                const LBVHPointF32 pt = lbvh_f.pts[cand_l1 - 1];
                const float dx = pt.x - xi_f;
                const float dy = pt.y - yi_f;
                const float dz = pt.z - zi_f;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 0.0f) my_d2 = d2;
            }
            const float d_seed_sq = warp_reduce_min_f(my_d2);
            if (d_seed_sq < 1.0e37f) {
                const float seeded = 3.5f * d_seed_sq;
                r_cap_sq = seeded < needed_sq ? seeded : needed_sq;
                pre_lo = my_leaf_1based - 16 > 1 ? my_leaf_1based - 16 : 1;
                pre_hi = my_leaf_1based + 15 < lbvh.n_points ? my_leaf_1based + 15 : lbvh.n_points;
                const float pre_r_f = sqrtf(r_cap_sq);
                const float pre_r_safe = pre_r_f - 4.0f * delta0_f;
                pre_clip_f_safe = pre_r_safe > 0.0f ? (pre_r_safe * pre_r_safe) : 0.0f;

                const float near_sq = 1.8f * d_seed_sq;
                uint32_t m_near = __ballot_sync(0xFFFFFFFFu, valid_pre && (my_d2 <= near_sq) && (my_d2 <= r_cap_sq));
                uint32_t m_far = __ballot_sync(0xFFFFFFFFu, valid_pre && (my_d2 > near_sq) && (my_d2 <= r_cap_sq));
                while (m_near != 0) {
                    const int32_t b = __ffs(static_cast<int>(m_near)) - 1;
                    m_near &= (m_near - 1u);
                    code = warp_f32_clip_lbvh_leaf(
                        sh, lane, lbvh, lbvh_f, global_1, xi, yi, zi, xi_f, yi_f, zi_f, delta0_f,
                        true, zero_sh, my_leaf_1based - 16 + b, pre_r_f
                    );
                    if (code != 0 || sh.is_empty) break;
                }
                while (code == 0 && !sh.is_empty && m_far != 0) {
                    const int32_t b = __ffs(static_cast<int>(m_far)) - 1;
                    m_far &= (m_far - 1u);
                    code = warp_f32_clip_lbvh_leaf(
                        sh, lane, lbvh, lbvh_f, global_1, xi, yi, zi, xi_f, yi_f, zi_f, delta0_f,
                        true, zero_sh, my_leaf_1based - 16 + b, pre_r_f
                    );
                    if (code != 0 || sh.is_empty) break;
                }
                needed_sq = 4.0f * sh.rmax_sq * 1.0001f;
                if (needed_sq <= 6.0f * d_seed_sq) {
                    r_cap_sq = needed_sq;
                } else if (needed_sq < r_cap_sq) {
                    r_cap_sq = needed_sq;
                }
            }
        }

        if (code == 0 && !sh.is_empty) {
            const int32_t n_sx = domain.periodic_x ? 3 : 1;
            const int32_t n_sy = domain.periodic_y ? 3 : 1;
            const int32_t n_sz = domain.periodic_z ? 3 : 1;
            const LBVHNodeF32 root_node = (lbvh.n_points >= 2) ? lbvh_f.nodes[0] : LBVHNodeF32{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0};
            float prev_cap_sq = 0.0f;
            while (true) {
                const float r_cap_f = sqrtf(r_cap_sq) * 1.0001f;
                const float skip_r_raw = prev_cap_sq > 0.0f ? sqrtf(prev_cap_sq) : 0.0f;

                for (int32_t iz = 0; iz < n_sz && code == 0 && !sh.is_empty; ++iz) {
                    const int32_t sz = iz == 0 ? 0 : (iz == 1 ? -1 : 1);
                    const double qz = zi - static_cast<double>(sz) * lz;
                    const float qz_f = static_cast<float>(qz - oz);
                    if (sz != 0 && lbvh.n_points >= 2) {
                        const float dz_f = axis_dist_f(qz_f, root_node.zmin, root_node.zmax);
                        const float df_z = 2.0e-6f * (domain_extent_f + fabsf(qz_f)) + 1.0e-30f;
                        if (dz_f * dz_f > compute_thresh_sq_f(sh.rmax_f, r_cap_f, df_z)) continue;
                    }
                    for (int32_t iy = 0; iy < n_sy && code == 0 && !sh.is_empty; ++iy) {
                        const int32_t sy = iy == 0 ? 0 : (iy == 1 ? -1 : 1);
                        const double qy = yi - static_cast<double>(sy) * ly;
                        const float qy_f = static_cast<float>(qy - oy);
                        if (sy != 0 && lbvh.n_points >= 2) {
                            const float dy_f = axis_dist_f(qy_f, root_node.ymin, root_node.ymax);
                            const float df_y = 2.0e-6f * (domain_extent_f + fabsf(qy_f)) + 1.0e-30f;
                            if (dy_f * dy_f > compute_thresh_sq_f(sh.rmax_f, r_cap_f, df_y)) continue;
                        }
                        for (int32_t ix = 0; ix < n_sx && code == 0 && !sh.is_empty; ++ix) {
                            const int32_t sx = ix == 0 ? 0 : (ix == 1 ? -1 : 1);
                            const double qx = xi - static_cast<double>(sx) * lx;
                            const float qx_f = static_cast<float>(qx - ox);
                            const float delta_f = 2.0e-6f * (domain_extent_f + fabsf(qx_f) + fabsf(qy_f) + fabsf(qz_f)) + 1.0e-30f;
                            if (sx != 0 && lbvh.n_points >= 2) {
                                const float dx_f = axis_dist_f(qx_f, root_node.xmin, root_node.xmax);
                                if (dx_f * dx_f > compute_thresh_sq_f(sh.rmax_f, r_cap_f, delta_f)) continue;
                            }
                            const float sr_safe = skip_r_raw - 4.0f * delta_f;
                            const float skip_below_f_safe = sr_safe > 0.0f ? (sr_safe * sr_safe) : 0.0f;
                            const bool is_zero = (sx == 0) && (sy == 0) && (sz == 0);
                            const uint8_t sh_code = encode_periodic_shift(sx, sy, sz);
                            code = warp_f32_clip_lbvh_shift(
                                sh, lane, lbvh, lbvh_f, global_1,
                                qx, qy, qz, qx_f, qy_f, qz_f, delta_f, is_zero, sh_code,
                                pre_lo, pre_hi, pre_clip_f_safe, r_cap_f, skip_below_f_safe
                            );
                        }
                    }
                }
                if (code != 0 || sh.is_empty) {
                    break;
                }
                needed_sq = 4.0f * sh.rmax_sq * 1.0001f;
                if (r_cap_sq >= needed_sq) {
                    break;
                }
                prev_cap_sq = r_cap_sq;
                const float next_grow = 4.0f * r_cap_sq > needed_sq * 1.0e-6f ? 4.0f * r_cap_sq : needed_sq * 1.0e-6f;
                r_cap_sq = next_grow < needed_sq ? next_grow : needed_sq;
            }
        }
    }

    if (code == 0) {
        code = warp_f32_polish_and_emit<ExtractGraph>(
            sh, lane, lbvh, domain, local_0, global_1, xi, yi, zi,
            lx, ly, lz, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, out
        );
    }

    if (lane == 0) {
        if (code != 0) {
            out.status_codes[local_0] = STATUS_NEEDS_FULL_FALLBACK;
            const int32_t slot = atomicAdd(fb_ptr, 1);
            if (slot < fb_cap) {
                fb_cells[slot] = local_0;
            }
        } else {
            out.status_codes[local_0] = 0;
        }
    }
}
#endif

/**
 * Dispatches compact Voronoi cell clipping and optional face extraction.
 * On CUDA, executes a 3-tier warp-cooperative shared-memory pipeline:
 *   Tier 1: FP32 clipping + in-smem exact-FP64 polish over all cells.
 *   Tier 2: Exact-FP64 warp-cooperative clipping over any Tier-1 fallbacks
 *           (Morton-ordered scan when fallback fraction > 25%, else compact list).
 *   Tier 3: High-capacity `<MAX_PLANES_CAP, MAX_VERTICES_CAP>` exact-FP64 fallback.
 * On CPU/OpenMP, executes single-pass exact-FP64 clipping with overflow fallback.
 */
template <typename ExecSpace, bool ExtractGraph, bool UseMorton>
void dispatch_clip_voronoi_compact_impl(
    const ExecSpace& exec_space,
    PersistentFallbackPool<ExecSpace>& fb_pool,
    const TyphoonLBVHView lbvh,
    const TyphoonDomainDesc domain,
    const TyphoonCompactOut out
) {
    const LBVHF32View lbvh_f = fb_pool.prepare_lbvh_f32(exec_space, lbvh);
    const bool allow_fallback = (out.max_planes > FAST_PLANES_CAP) || (out.max_vertices > FAST_VERTICES_CAP);
    int32_t* fb_ptr = nullptr;
    int32_t* fb_cells = nullptr;
    int32_t fb_cap = 0;
    if (allow_fallback) {
        fb_pool.ensure(exec_space, out.n_cells);
        fb_ptr = fb_pool.d_count.data();
        fb_cells = fb_pool.d_cells.data();
        fb_cap = fb_pool.capacity;
    }

    const int32_t n_launch = UseMorton ? lbvh.n_points : out.n_cells;
    using FastPolicy = typename FastRangePolicySelector<ExecSpace>::type;

    if (allow_fallback) {
#ifdef KOKKOS_ENABLE_CUDA
        if constexpr (std::is_same_v<ExecSpace, Kokkos::Cuda>) {
            if (n_launch > 0) {
                static bool carveout_set = false;
                if (!carveout_set) {
                    cudaFuncSetAttribute(
                        typhoon_cuda_clip_voronoi_warp_f32_kernel<ExtractGraph, UseMorton>,
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        65
                    );
                    cudaFuncSetAttribute(
                        typhoon_cuda_clip_voronoi_warp_kernel<ExtractGraph, false>,
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        100
                    );
                    cudaFuncSetAttribute(
                        typhoon_cuda_clip_voronoi_warp_kernel<ExtractGraph, true>,
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        100
                    );
                    carveout_set = true;
                }
                const int32_t n_blocks1 = (n_launch + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
                typhoon_cuda_clip_voronoi_warp_f32_kernel<ExtractGraph, UseMorton>
                    <<<n_blocks1, WARPS_PER_BLOCK * 32, 0, exec_space.cuda_stream()>>>(
                        lbvh, lbvh_f, domain, out, n_launch, fb_ptr, fb_cells, fb_cap
                    );

                const int32_t fb1 = read_fb_count(exec_space, fb_ptr);
                if (fb1 > 0) {
                    int32_t* fb2_ptr = fb_pool.d_count2.data();
                    int32_t* fb2_cells = fb_pool.d_cells2.data();
                    const int32_t fb2_cap = fb_pool.capacity2;
                    zero_fb_count(exec_space, fb2_ptr);

                    if (UseMorton && fb1 > (out.n_cells >> 2)) {
                        const int32_t n_blocks2 = (n_launch + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
                        typhoon_cuda_clip_voronoi_warp_kernel<ExtractGraph, true>
                            <<<n_blocks2, WARPS_PER_BLOCK * 32, 0, exec_space.cuda_stream()>>>(
                                lbvh, lbvh_f, domain, out, n_launch, nullptr, fb2_ptr, fb2_cells, fb2_cap
                            );
                    } else if (fb1 <= fb_cap) {
                        const int32_t n_blocks2 = (fb1 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
                        typhoon_cuda_clip_voronoi_warp_kernel<ExtractGraph, false>
                            <<<n_blocks2, WARPS_PER_BLOCK * 32, 0, exec_space.cuda_stream()>>>(
                                lbvh, lbvh_f, domain, out, fb1, fb_cells, fb2_ptr, fb2_cells, fb2_cap
                            );
                    } else {
                        const int32_t n_blocks2 = (out.n_cells + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
                        typhoon_cuda_clip_voronoi_warp_kernel<ExtractGraph, false>
                            <<<n_blocks2, WARPS_PER_BLOCK * 32, 0, exec_space.cuda_stream()>>>(
                                lbvh, lbvh_f, domain, out, out.n_cells, nullptr, fb2_ptr, fb2_cells, fb2_cap
                            );
                    }
                    const int32_t fb2 = read_fb_count(exec_space, fb2_ptr);
                    if (fb2 > 0) {
                        if (fb2 <= fb2_cap) {
                            Kokkos::parallel_for(
                                "typhoon_kokkos_clip_voronoi_compact_tier3_list",
                                Kokkos::RangePolicy<ExecSpace>(exec_space, 0, fb2),
                                KOKKOS_LAMBDA(const int32_t idx) {
                                    const int32_t local_0 = fb2_cells[idx];
                                    const int32_t global_0 = local_0 + out.cell_offset;
                                    const int32_t global_1 = global_0 + 1;
                                    const int32_t my_leaf_1based = lbvh.inv_leaf[global_0];
                                    const double xi = lbvh.all_x[global_0];
                                    const double yi = lbvh.all_y[global_0];
                                    const double zi = lbvh.all_z[global_0];

                                    LocalPolyhedron<MAX_PLANES_CAP, MAX_VERTICES_CAP> cell;
                                    const int32_t code = clip_single_voronoi_cell(
                                        cell, lbvh, lbvh_f, domain, global_1, my_leaf_1based, xi, yi, zi,
                                        out.max_planes, out.max_vertices
                                    );
                                    out.status_codes[local_0] = code;
                                    if (code == 0) {
                                        compute_metrics_and_emit_compact<MAX_PLANES_CAP, MAX_VERTICES_CAP, ExtractGraph>(
                                            cell, global_1, xi, yi, zi, out
                                        );
                                    }
                                }
                            );
                        } else {
                            Kokkos::parallel_for(
                                "typhoon_kokkos_clip_voronoi_compact_tier3_full",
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
                                        cell, lbvh, lbvh_f, domain, global_1, my_leaf_1based, xi, yi, zi,
                                        out.max_planes, out.max_vertices
                                    );
                                    out.status_codes[local_0] = code;
                                    if (code == 0) {
                                        compute_metrics_and_emit_compact<MAX_PLANES_CAP, MAX_VERTICES_CAP, ExtractGraph>(
                                            cell, global_1, xi, yi, zi, out
                                        );
                                    }
                                }
                            );
                        }
                    }
                }
            }
            return;
        } else
#endif
        {
            Kokkos::parallel_for(
                "typhoon_kokkos_clip_voronoi_compact_fast_host",
                FastPolicy(exec_space, 0, n_launch),
                KOKKOS_LAMBDA(const int32_t tid) {
                    const int32_t cell_offset = out.cell_offset;
                    const int32_t n_cells = out.n_cells;
                    const TyphoonLBVHView lv = lbvh;
                    int32_t local_0, global_0, global_1, my_leaf_1based;
                    double xi, yi, zi;
                    if constexpr (UseMorton) {
                        global_1 = lv.sorted_indices[tid];
                        global_0 = global_1 - 1;
                        local_0 = global_0 - cell_offset;
                        if (local_0 < 0 || local_0 >= n_cells) {
                            return;
                        }
                        my_leaf_1based = tid + 1;
                        xi = lv.sorted_x[tid];
                        yi = lv.sorted_y[tid];
                        zi = lv.sorted_z[tid];
                    } else {
                        local_0 = tid;
                        global_0 = local_0 + cell_offset;
                        global_1 = global_0 + 1;
                        my_leaf_1based = lv.inv_leaf[global_0];
                        xi = lv.all_x[global_0];
                        yi = lv.all_y[global_0];
                        zi = lv.all_z[global_0];
                    }

                    LocalPolyhedron<FAST_PLANES_CAP, FAST_VERTICES_CAP> cell;
                    const int32_t code = clip_single_voronoi_cell(
                        cell, lbvh, lbvh_f, domain, global_1, my_leaf_1based, xi, yi, zi,
                        FAST_PLANES_CAP, FAST_VERTICES_CAP
                    );
                    if (code != 0) {
                        out.status_codes[local_0] = STATUS_NEEDS_FULL_FALLBACK;
                        const int32_t slot = Kokkos::atomic_fetch_add(fb_ptr, 1);
                        if (slot < fb_cap) {
                            fb_cells[slot] = local_0;
                        }
                        return;
                    }
                    out.status_codes[local_0] = 0;
                    compute_metrics_and_emit_compact<FAST_PLANES_CAP, FAST_VERTICES_CAP, ExtractGraph>(
                        cell, global_1, xi, yi, zi, out
                    );
                }
            );
        }
    } else {
        Kokkos::parallel_for(
            "typhoon_kokkos_clip_voronoi_compact_exact_cap",
            FastPolicy(exec_space, 0, n_launch),
            KOKKOS_LAMBDA(const int32_t tid) {
                const int32_t cell_offset = out.cell_offset;
                const int32_t n_cells = out.n_cells;
                const TyphoonLBVHView lv = lbvh;
                int32_t local_0, global_0, global_1, my_leaf_1based;
                double xi, yi, zi;
                if constexpr (UseMorton) {
                    global_1 = lv.sorted_indices[tid];
                    global_0 = global_1 - 1;
                    local_0 = global_0 - cell_offset;
                    if (local_0 < 0 || local_0 >= n_cells) {
                        return;
                    }
                    my_leaf_1based = tid + 1;
                    xi = lv.sorted_x[tid];
                    yi = lv.sorted_y[tid];
                    zi = lv.sorted_z[tid];
                } else {
                    local_0 = tid;
                    global_0 = local_0 + cell_offset;
                    global_1 = global_0 + 1;
                    my_leaf_1based = lv.inv_leaf[global_0];
                    xi = lv.all_x[global_0];
                    yi = lv.all_y[global_0];
                    zi = lv.all_z[global_0];
                }

                const int32_t fast_p = out.max_planes < FAST_PLANES_CAP ? out.max_planes : FAST_PLANES_CAP;
                const int32_t fast_v = out.max_vertices < FAST_VERTICES_CAP ? out.max_vertices : FAST_VERTICES_CAP;

                LocalPolyhedron<FAST_PLANES_CAP, FAST_VERTICES_CAP> cell;
                const int32_t code = clip_single_voronoi_cell(
                    cell, lbvh, lbvh_f, domain, global_1, my_leaf_1based, xi, yi, zi,
                    fast_p, fast_v
                );
                out.status_codes[local_0] = code;
                if (code == 0) {
                    compute_metrics_and_emit_compact<FAST_PLANES_CAP, FAST_VERTICES_CAP, ExtractGraph>(
                        cell, global_1, xi, yi, zi, out
                    );
                }
            }
        );
        return;
    }

    const int32_t fallback_count = read_fb_count(exec_space, fb_ptr);

    if (fallback_count > 0) {
        if (fallback_count <= fb_cap) {
            Kokkos::parallel_for(
                "typhoon_kokkos_clip_voronoi_compact_full_list",
                Kokkos::RangePolicy<ExecSpace>(exec_space, 0, fallback_count),
                KOKKOS_LAMBDA(const int32_t idx) {
                    const int32_t local_0 = fb_cells[idx];
                    const int32_t global_0 = local_0 + out.cell_offset;
                    const int32_t global_1 = global_0 + 1;
                    const int32_t my_leaf_1based = lbvh.inv_leaf[global_0];
                    const double xi = lbvh.all_x[global_0];
                    const double yi = lbvh.all_y[global_0];
                    const double zi = lbvh.all_z[global_0];

                    LocalPolyhedron<MAX_PLANES_CAP, MAX_VERTICES_CAP> cell;
                    const int32_t code = clip_single_voronoi_cell(
                        cell, lbvh, lbvh_f, domain, global_1, my_leaf_1based, xi, yi, zi,
                        out.max_planes, out.max_vertices
                    );
                    out.status_codes[local_0] = code;
                    if (code == 0) {
                        compute_metrics_and_emit_compact<MAX_PLANES_CAP, MAX_VERTICES_CAP, ExtractGraph>(
                            cell, global_1, xi, yi, zi, out
                        );
                    }
                }
            );
        } else {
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
                        cell, lbvh, lbvh_f, domain, global_1, my_leaf_1based, xi, yi, zi,
                        out.max_planes, out.max_vertices
                    );
                    out.status_codes[local_0] = code;
                    if (code == 0) {
                        compute_metrics_and_emit_compact<MAX_PLANES_CAP, MAX_VERTICES_CAP, ExtractGraph>(
                            cell, global_1, xi, yi, zi, out
                        );
                    }
                }
            );
        }
    }
}

template <typename ExecSpace>
void dispatch_clip_voronoi_compact(
    const ExecSpace& exec_space,
    PersistentFallbackPool<ExecSpace>& fb_pool,
    const TyphoonLBVHView lbvh,
    const TyphoonDomainDesc domain,
    const TyphoonCompactOut out
) {
    const bool use_morton = (lbvh.n_points > 0) && (out.n_cells * 2 >= lbvh.n_points);
    if (out.extract_graph != 0) {
        if (use_morton) {
            dispatch_clip_voronoi_compact_impl<ExecSpace, true, true>(exec_space, fb_pool, lbvh, domain, out);
        } else {
            dispatch_clip_voronoi_compact_impl<ExecSpace, true, false>(exec_space, fb_pool, lbvh, domain, out);
        }
    } else {
        if (use_morton) {
            dispatch_clip_voronoi_compact_impl<ExecSpace, false, true>(exec_space, fb_pool, lbvh, domain, out);
        } else {
            dispatch_clip_voronoi_compact_impl<ExecSpace, false, false>(exec_space, fb_pool, lbvh, domain, out);
        }
    }
}

template <typename ExecSpace, bool UseMorton>
void dispatch_clip_voronoi_workspace_impl(
    const ExecSpace& exec_space,
    PersistentFallbackPool<ExecSpace>& fb_pool,
    const TyphoonLBVHView lbvh,
    const TyphoonDomainDesc domain,
    const TyphoonWorkspaceOut out
) {
    const LBVHF32View lbvh_f = fb_pool.prepare_lbvh_f32(exec_space, lbvh);
    const bool allow_fallback = (out.max_planes > FAST_PLANES_CAP) || (out.max_vertices > FAST_VERTICES_CAP);
    int32_t* fb_ptr = nullptr;
    int32_t* fb_cells = nullptr;
    int32_t fb_cap = 0;
    if (allow_fallback) {
        fb_pool.ensure(exec_space, out.n_cells < 65536 ? out.n_cells : 65536);
        fb_ptr = fb_pool.d_count.data();
        fb_cells = fb_pool.d_cells.data();
        fb_cap = fb_pool.capacity;
    }

    const int32_t n_launch = UseMorton ? lbvh.n_points : out.n_cells;
    using FastPolicy = typename FastRangePolicySelector<ExecSpace>::type;

    Kokkos::parallel_for(
        "typhoon_kokkos_clip_voronoi_workspace_fast",
        FastPolicy(exec_space, 0, n_launch),
        KOKKOS_LAMBDA(const int32_t tid) {
            const int32_t cell_offset = out.cell_offset;
            const int32_t n_cells = out.n_cells;
            const TyphoonLBVHView lv = lbvh;
            int32_t local_0, global_0, global_1, my_leaf_1based;
            double xi, yi, zi;
            if constexpr (UseMorton) {
                global_1 = lv.sorted_indices[tid];
                global_0 = global_1 - 1;
                local_0 = global_0 - cell_offset;
                if (local_0 < 0 || local_0 >= n_cells) {
                    return;
                }
                my_leaf_1based = tid + 1;
                xi = lv.sorted_x[tid];
                yi = lv.sorted_y[tid];
                zi = lv.sorted_z[tid];
            } else {
                local_0 = tid;
                global_0 = local_0 + cell_offset;
                global_1 = global_0 + 1;
                my_leaf_1based = lv.inv_leaf[global_0];
                xi = lv.all_x[global_0];
                yi = lv.all_y[global_0];
                zi = lv.all_z[global_0];
            }

            const int32_t fast_p = out.max_planes < FAST_PLANES_CAP ? out.max_planes : FAST_PLANES_CAP;
            const int32_t fast_v = out.max_vertices < FAST_VERTICES_CAP ? out.max_vertices : FAST_VERTICES_CAP;

            LocalPolyhedron<FAST_PLANES_CAP, FAST_VERTICES_CAP> cell;
            const int32_t code = clip_single_voronoi_cell(
                cell, lbvh, lbvh_f, domain, global_1, my_leaf_1based, xi, yi, zi,
                fast_p, fast_v
            );
            if (allow_fallback && (code == 1 || code == 2)) {
                out.status_codes[local_0] = STATUS_NEEDS_FULL_FALLBACK;
                const int32_t slot = Kokkos::atomic_fetch_add(fb_ptr, 1);
                if (slot < fb_cap) {
                    fb_cells[slot] = local_0;
                }
                return;
            }
            out.status_codes[local_0] = code;
            write_workspace_and_metrics(cell, local_0, xi, yi, zi, out);
        }
    );

    if (!allow_fallback) {
        return;
    }

    const int32_t fallback_count = read_fb_count(exec_space, fb_ptr);

    if (fallback_count > 0) {
        if (fallback_count <= fb_cap) {
            Kokkos::parallel_for(
                "typhoon_kokkos_clip_voronoi_workspace_full_list",
                Kokkos::RangePolicy<ExecSpace>(exec_space, 0, fallback_count),
                KOKKOS_LAMBDA(const int32_t idx) {
                    const int32_t local_0 = fb_cells[idx];
                    const int32_t global_0 = local_0 + out.cell_offset;
                    const int32_t global_1 = global_0 + 1;
                    const int32_t my_leaf_1based = lbvh.inv_leaf[global_0];
                    const double xi = lbvh.all_x[global_0];
                    const double yi = lbvh.all_y[global_0];
                    const double zi = lbvh.all_z[global_0];

                    LocalPolyhedron<MAX_PLANES_CAP, MAX_VERTICES_CAP> cell;
                    const int32_t code = clip_single_voronoi_cell(
                        cell, lbvh, lbvh_f, domain, global_1, my_leaf_1based, xi, yi, zi,
                        out.max_planes, out.max_vertices
                    );
                    out.status_codes[local_0] = code;
                    write_workspace_and_metrics(cell, local_0, xi, yi, zi, out);
                }
            );
        } else {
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
                        cell, lbvh, lbvh_f, domain, global_1, my_leaf_1based, xi, yi, zi,
                        out.max_planes, out.max_vertices
                    );
                    out.status_codes[local_0] = code;
                    write_workspace_and_metrics(cell, local_0, xi, yi, zi, out);
                }
            );
        }
    }
}

template <typename ExecSpace>
void dispatch_clip_voronoi_workspace(
    const ExecSpace& exec_space,
    PersistentFallbackPool<ExecSpace>& fb_pool,
    const TyphoonLBVHView lbvh,
    const TyphoonDomainDesc domain,
    const TyphoonWorkspaceOut out
) {
    const bool use_morton = (lbvh.n_points > 0) && (out.n_cells * 2 >= lbvh.n_points);
    if (use_morton) {
        dispatch_clip_voronoi_workspace_impl<ExecSpace, true>(exec_space, fb_pool, lbvh, domain, out);
    } else {
        dispatch_clip_voronoi_workspace_impl<ExecSpace, false>(exec_space, fb_pool, lbvh, domain, out);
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
#ifdef KOKKOS_ENABLE_CUDA
        g_cuda_fb_pool.release();
        g_cached_cuda_exec.release();
#endif
        g_host_fb_pool.release();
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
        const Kokkos::Cuda& exec_space = g_cached_cuda_exec.get(cuda_stream);
        dispatch_clip_voronoi_compact(exec_space, g_cuda_fb_pool, *lbvh, *domain, *out);
        return 0;
#else
        return -3;
#endif
    }

#ifdef KOKKOS_ENABLE_OPENMP
    Kokkos::OpenMP host_exec;
    dispatch_clip_voronoi_compact(host_exec, g_host_fb_pool, *lbvh, *domain, *out);
    host_exec.fence();
#else
    Kokkos::Serial host_exec;
    dispatch_clip_voronoi_compact(host_exec, g_host_fb_pool, *lbvh, *domain, *out);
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
        const Kokkos::Cuda& exec_space = g_cached_cuda_exec.get(cuda_stream);
        dispatch_clip_voronoi_workspace(exec_space, g_cuda_fb_pool, *lbvh, *domain, *out);
        return 0;
#else
        return -3;
#endif
    }

#ifdef KOKKOS_ENABLE_OPENMP
    Kokkos::OpenMP host_exec;
    dispatch_clip_voronoi_workspace(host_exec, g_host_fb_pool, *lbvh, *domain, *out);
    host_exec.fence();
#else
    Kokkos::Serial host_exec;
    dispatch_clip_voronoi_workspace(host_exec, g_host_fb_pool, *lbvh, *domain, *out);
    host_exec.fence();
#endif
    return 0;
}

}
