#ifndef TYPHOON_KOKKOS_CLIPPER_H
#define TYPHOON_KOKKOS_CLIPPER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TyphoonSDFPrimitive {
    int32_t kind;
    int32_t has_xform;
    double p0;
    double p1;
    double p2;
    double p3;
    double p4;
    double p5;
    double p6;
    double tx;
    double ty;
    double tz;
    double qw;
    double qx;
    double qy;
    double qz;
} TyphoonSDFPrimitive;

typedef struct TyphoonPortalPlane {
    double nx;
    double ny;
    double nz;
    double d;
    uint8_t tag;
    uint8_t pad0;
    uint8_t pad1;
    uint8_t pad2;
    uint8_t pad3;
    uint8_t pad4;
    uint8_t pad5;
    uint8_t pad6;
} TyphoonPortalPlane;

typedef struct TyphoonDomainDesc {
    double xmin;
    double xmax;
    double ymin;
    double ymax;
    double zmin;
    double zmax;
    double init_radius;
    double mirror_band;
    uint8_t tag_xmin;
    uint8_t tag_xmax;
    uint8_t tag_ymin;
    uint8_t tag_ymax;
    uint8_t tag_zmin;
    uint8_t tag_zmax;
    uint8_t unbounded_x;
    uint8_t unbounded_y;
    uint8_t unbounded_z;
    uint8_t periodic_x;
    uint8_t periodic_y;
    uint8_t periodic_z;
    int32_t n_extra_portals;
    int32_t n_sdf_prims;
    const TyphoonPortalPlane* extra_portals;
    const TyphoonSDFPrimitive* sdf_prims;
} TyphoonDomainDesc;

typedef struct TyphoonLBVHView {
    int32_t n_points;
    int32_t n_fluid;
    int32_t n_fluid_and_wall;
    int32_t pad0;
    const double* all_x;
    const double* all_y;
    const double* all_z;
    const int32_t* sorted_indices;
    const int32_t* inv_leaf;
    const double* sorted_x;
    const double* sorted_y;
    const double* sorted_z;
    const int32_t* left_child;
    const int32_t* right_child;
    const double* bbox_xmin;
    const double* bbox_xmax;
    const double* bbox_ymin;
    const double* bbox_ymax;
    const double* bbox_zmin;
    const double* bbox_zmax;
    const uint8_t* node_mask;
} TyphoonLBVHView;

typedef struct TyphoonCompactOut {
    int32_t n_cells;
    int32_t cell_offset;
    int32_t n_owned_global;
    int32_t max_planes;
    int32_t max_vertices;
    int32_t extract_graph;
    int64_t face_capacity;
    int32_t* status_codes;
    double* volume;
    double* centroid_x;
    double* centroid_y;
    double* centroid_z;
    double* cell_scale;
    double* max_radius_sq;
    int64_t* face_cursor;
    int32_t* face_owner;
    int32_t* face_neighbor;
    int32_t* face_owner_plane;
    uint8_t* face_tag;
    double* face_area;
    double* face_nx;
    double* face_ny;
    double* face_nz;
    double* face_cx;
    double* face_cy;
    double* face_cz;
    double* face_plane_d;
    int32_t* face_inc_counts;
    int64_t* cell_face_raw_base;
    int32_t* cell_face_count;
} TyphoonCompactOut;

typedef struct TyphoonWorkspaceOut {
    int32_t n_cells;
    int32_t stride_cells;
    int32_t cell_offset;
    int32_t max_planes;
    int32_t max_vertices;
    int32_t compute_metrics;
    double* plane_nx;
    double* plane_ny;
    double* plane_nz;
    double* plane_d;
    int32_t* plane_neighbor;
    uint8_t* plane_tag;
    int32_t* n_planes;
    double* vert_x;
    double* vert_y;
    double* vert_z;
    int32_t* vert_p1;
    int32_t* vert_p2;
    int32_t* vert_p3;
    int32_t* n_vertices;
    double* cell_scale;
    uint8_t* is_empty;
    int32_t* status_codes;
    double* volume;
    double* centroid_x;
    double* centroid_y;
    double* centroid_z;
    double* surface_area;
    double* closure_err_x;
    double* closure_err_y;
    double* closure_err_z;
    double* max_radius_sq;
    int32_t* n_active_faces;
    double* face_area;
    double* face_nx;
    double* face_ny;
    double* face_nz;
    double* face_cx;
    double* face_cy;
    double* face_cz;
    uint8_t* face_active;
} TyphoonWorkspaceOut;

int32_t typhoon_kokkos_init(int32_t device_id);
void typhoon_kokkos_finalize(void);
int32_t typhoon_kokkos_has_cuda(void);

int32_t typhoon_kokkos_clip_voronoi_compact(
    int32_t use_cuda,
    void* cuda_stream,
    const TyphoonLBVHView* lbvh,
    const TyphoonDomainDesc* domain,
    const TyphoonCompactOut* out
);

int32_t typhoon_kokkos_clip_voronoi_workspace(
    int32_t use_cuda,
    void* cuda_stream,
    const TyphoonLBVHView* lbvh,
    const TyphoonDomainDesc* domain,
    const TyphoonWorkspaceOut* out
);

#ifdef __cplusplus
}
#endif

#endif
