"""
    Typhoon

Core module for the `typhoon` all-speed quasi-Lagrangian clipped Voronoi
finite-volume CFD solver. All spatial discretizations are strictly 3D and
designed for backend-portable on-device execution via `KernelAbstractions`.
"""
module Typhoon

using Adapt
using CUDA
using HDF5
using KernelAbstractions
using LinearAlgebra
using MPI
using StaticArrays
using TOML

export CPU, CUDABackend
export default_backend, allocate_device, zeros_device, to_device, to_host, synchronize_backend, free_device_array!
export FACE_INTERIOR, FACE_SOLID_WALL, FACE_PERIODIC, FACE_OPEN
export DEFAULT_MAX_PLANES, DEFAULT_MAX_VERTICES
export PolyhedronWorkspace, PolyhedronMetrics
export init_bounding_boxes!, clip_batch_planes!, compute_polyhedron_metrics!
export Quaternion64, quat_normalize, quat_from_axis_angle, quat_conj, quat_mul
export quat_rotate_vec, quat_inv_rotate_vec, quat_slerp, quat_exp_step
export AbstractFluidSDF, EmptySDF, PlaneSDF, SphereObstacleSDF, CylinderDuctSDF, CylinderObstacleSDF
export CapsuleObstacleSDF, StadiumObstacleSDF, RoundedPlateObstacleSDF, RigidBodySDF, CompositeSDF
export plane_sdf_from_point_normal, eval_sdf, count_curved_components
export PortalPlane, portal_plane_from_point_normal, AbstractDomain, DomainBounds, UnboundedDomain
export periodic_box_domain, closed_box_domain, extruded_slab_domain, duct_domain
export unbounded_domain, unbounded_slab_domain, unbounded_channel_domain
export is_unbounded_x, is_unbounded_y, is_unbounded_z, has_unbounded_axis, estimate_cloud_spacing
export domain_lengths, domain_volume, point_inside_domain_and_sdf
export morton_encode_3d, compute_morton_keys!, compute_morton_keys_bounds!, compute_morton_keys_fixed!, SpatialGrid, build_spatial_grid
export MortonLBVH, build_morton_lbvh, free_lbvh!
export kokkos_clipper_available
export DEFAULT_VORONOI_CHUNK_SIZE, build_voronoi_cells!, CompactVoronoiMesh, build_voronoi_compact, VoronoiCellCapacityError
export FaceGraph, extract_face_graph, check_face_reciprocity, compute_csr_closure_residuals
export compute_lloyd_velocity!, lloyd_relax_step!, compute_metric_lloyd_velocity!
export PCGResult, PCGWorkspace, free_pcg_workspace!, solve_pcg!, solve_distributed_pcg!
export AMGConfig, AMGLevelMatrix, AMGProlongation, AMGCoarseDirect, AMGLevel, AMGHierarchy
export build_amg_level0_from_graph, compute_pairwise_aggregates, assemble_galerkin_coarse_matrix
export build_amg_hierarchy, apply_amg_matrix!, apply_amg_preconditioner!, free_amg_hierarchy!, resolve_preconditioner_choice
export FaceTopologyStats, MovingVoronoiStep, interpolate_sdf
export advance_generators!, classify_face_topology
export reconcile_moving_voronoi_step, build_moving_voronoi_step
export compute_gcl_residuals, advance_freestream_euler_step!, verify_freestream_preservation
export IdealGasEOS, eos_cv, eos_cp, eos_kappa
export eos_pressure, eos_total_energy, eos_sound_speed, eos_temperature
export eos_specific_enthalpy, eos_total_enthalpy
export EulerState, PrimitiveState, copy_state!, initialize_uniform_state!
export set_primitive_state!, conserved_to_primitive!, compute_conserved_totals, compute_explicit_dt
export AbstractOpenBC, UniformOpenBC, ZeroGradientOpenBC
export AbstractWallBC, SlipAdiabaticWallBC, NoSlipAdiabaticWallBC, NoSlipIsothermalWallBC, CharacteristicWallBC
export AbstractTurbulenceModel, NoTurbulenceModel, WALESGSModel
export wale_eddy_viscosity, compute_wale_eddy_viscosity!
export AlgebraicWMLESWallBC, WMLESFilterState, initialize_wmles_filter!, update_wmles_filter!
export spalding_yplus, solve_spalding_utau, van_driest_velocity, eval_wmles_wall_flux
export apply_volumetric_body_force!
export hllc_lm_flux, moving_wall_hllc_lm_flux
export AbstractSlopeLimiter, FirstOrderLimiter, UnlimitedLimiter, BarthJespersenLimiter, VenkatakrishnanLimiter
export PrimitiveGradients, PrimitiveLimiters, compute_wlsq_gradients!, compute_slope_limiters!
export ExplicitFVConfig, ExplicitFVWorkspace, compute_explicit_face_fluxes!
export advance_explicit_fv_step!, advance_explicit_fv_ssprk2!
export build_static_voronoi_step, with_dt
export smoothstep01, IMEXConfig, IMEXStepResult, IMEXWorkspace
export compute_imex_sensors!, compute_imex_dt, apply_helmholtz_operator!, advance_imex_step!, advance_imex_rk2!
export RigidBody6DOF, rigid_body_omega_world, rigid_body_angular_momentum_world, rigid_body_kinetic_energy
export rigid_body_sdf, RigidBodyWallBC, advance_rigid_body_6dof, integrate_wall_forces_and_torques
export ResolutionConfig, BaseFlowState, ResolutionField
export eval_sdf_with_curvature, eval_wall_distance_and_curvature, detect_mesh_dimension
export ensure_resolution_field!, reset_resolution_hysteresis!, free_resolution_field!
export compute_existence_sensor!, compute_bl_thickness!, compute_local_length_scales!
export gradate_resolution_field!, predict_cell_count, compute_resolution_field!
export ActiveSetConfig, ActiveSetReference, ActiveSetState, ActiveSetAdaptStats
export active_collar_radius, morton_poisson_disk_filter, update_virtual_ambient_sites!
export bootstrap_active_collar, bootstrap_active_region
export build_active_static_step, build_active_moving_step, commit_active_motion!
export compute_perturbation_sensor!, cull_sliver_cells!, adapt_active_set!
export morphological_close_mask!, close_internal_pinholes!
export label_connected_components!, mark_wall_collar_cells!, mark_bridge_cells!
export cull_dangling_cells!, cull_detached_debris!
export harvest_recycle_donors!, recycle_and_insert_tier2!, split_interior_cells!
export WallLayerConfig, WallLayerState, guarded_tangential_spacing, wall_layer_config_from_resolution
export seed_sdf_isosurface_poisson, bootstrap_anisotropic_wall_layers
export tangential_lloyd_relax_step!, compute_wall_layer_generator_velocity!
export refine_wall_layers_normal!, coarsen_wall_layers_normal!, split_wall_columns_tangential!, adapt_wall_layers!
export bind_mpi_gpu_device!, detect_cuda_aware_mpi, HaloCommBuffers, DistributedHaloMap, DistributedVoronoiMesh
export exchange_packed_halos!, exchange_halo!, exchange_state_halo!, exchange_primitive_halo!, exchange_gradient_halo!, exchange_limiter_halo!
export partition_generators_morton, build_distributed_voronoi
export compute_distributed_conserved_totals, compute_distributed_recycle_budget
export advance_distributed_explicit_fv_step!, advance_distributed_imex_step!, build_distributed_moving_voronoi_step
export VTK_CELL_TYPE_POLYHEDRON, write_vtkhdf_polyhedra, write_vtkhdf_polyhedra_parallel
export PerturbationSpec, MeshInitSpec, BodySpec, ActiveSetRunSpec, SolverSpec, OutputSpec
export SimulationCase, SimulationResult, parse_case_toml, load_case_toml, run_simulation!, generate_bounded_lattice_points_distributed

include("backend.jl")
include("solvers/pcg.jl")
include("geometry/polyhedron.jl")
include("geometry/metrics.jl")
include("geometry/sdf.jl")
include("geometry/spatial_hash.jl")
include("geometry/lbvh.jl")
include("geometry/voronoi.jl")
include("geometry/csr_graph.jl")
include("solvers/amg.jl")
include("geometry/kokkos_clipper.jl")
include("geometry/lloyd.jl")
include("geometry/moving_voronoi.jl")
include("physics/eos.jl")
include("physics/boundary.jl")
include("physics/riemann.jl")
include("physics/reconstruction.jl")
include("physics/turbulence.jl")
include("physics/fluxes.jl")
include("physics/explicit_fv.jl")
include("physics/imex.jl")
include("physics/rigid_body.jl")
include("geometry/resolution.jl")
include("geometry/active_set.jl")
include("geometry/wall_layers.jl")
include("distributed/mpi_domain.jl")
include("io/vtkhdf.jl")
include("io/case_deck.jl")

end
