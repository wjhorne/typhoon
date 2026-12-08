"""
    Typhoon

Core module for the `typhoon` all-speed quasi-Lagrangian clipped Voronoi
finite-volume CFD solver. All spatial discretizations are strictly 3D and
designed for backend-portable on-device execution via `KernelAbstractions`.
"""
module Typhoon

using Adapt
using CUDA
using KernelAbstractions
using LinearAlgebra
using StaticArrays

export CPU, CUDABackend
export default_backend, allocate_device, zeros_device, to_device, to_host, synchronize_backend
export FACE_INTERIOR, FACE_SOLID_WALL, FACE_PERIODIC, FACE_OPEN
export DEFAULT_MAX_PLANES, DEFAULT_MAX_VERTICES
export PolyhedronWorkspace, PolyhedronMetrics
export init_bounding_boxes!, clip_batch_planes!, compute_polyhedron_metrics!
export AbstractFluidSDF, EmptySDF, PlaneSDF, SphereObstacleSDF, CylinderDuctSDF, CylinderObstacleSDF, CompositeSDF
export plane_sdf_from_point_normal, eval_sdf, count_curved_components
export PortalPlane, portal_plane_from_point_normal, DomainBounds
export periodic_box_domain, closed_box_domain, extruded_slab_domain, duct_domain
export domain_lengths, domain_volume, point_inside_domain_and_sdf
export morton_encode_3d, compute_morton_keys!, SpatialGrid, build_spatial_grid
export build_voronoi_cells!
export FaceGraph, extract_face_graph, check_face_reciprocity, compute_csr_closure_residuals
export compute_lloyd_velocity!, lloyd_relax_step!
export PCGResult, PCGWorkspace, solve_pcg!
export FaceTopologyStats, MovingVoronoiStep, interpolate_sdf
export advance_generators!, classify_face_topology
export reconcile_moving_voronoi_step, build_moving_voronoi_step
export compute_gcl_residuals, advance_freestream_euler_step!, verify_freestream_preservation

include("backend.jl")
include("solvers/pcg.jl")
include("geometry/polyhedron.jl")
include("geometry/metrics.jl")
include("geometry/sdf.jl")
include("geometry/spatial_hash.jl")
include("geometry/voronoi.jl")
include("geometry/csr_graph.jl")
include("geometry/lloyd.jl")
include("geometry/moving_voronoi.jl")

end
