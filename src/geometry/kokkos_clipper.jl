const KOKKOS_MAX_PLANES_CAP = Int32(64)
const KOKKOS_MAX_VERTICES_CAP = Int32(192)

const KOKKOS_SDF_EMPTY = Int32(0)
const KOKKOS_SDF_PLANE = Int32(1)
const KOKKOS_SDF_SPHERE = Int32(2)
const KOKKOS_SDF_CYLINDER_DUCT = Int32(3)
const KOKKOS_SDF_CYLINDER_OBSTACLE = Int32(4)
const KOKKOS_SDF_CAPSULE = Int32(5)
const KOKKOS_SDF_STADIUM = Int32(6)
const KOKKOS_SDF_ROUNDED_PLATE = Int32(7)

struct KokkosSDFPrimitive
    kind::Int32
    has_xform::Int32
    p0::Float64
    p1::Float64
    p2::Float64
    p3::Float64
    p4::Float64
    p5::Float64
    p6::Float64
    tx::Float64
    ty::Float64
    tz::Float64
    qw::Float64
    qx::Float64
    qy::Float64
    qz::Float64
end

struct KokkosPortalPlane
    nx::Float64
    ny::Float64
    nz::Float64
    d::Float64
    tag::UInt8
    pad0::UInt8
    pad1::UInt8
    pad2::UInt8
    pad3::UInt8
    pad4::UInt8
    pad5::UInt8
    pad6::UInt8
end

struct KokkosDomainDesc
    xmin::Float64
    xmax::Float64
    ymin::Float64
    ymax::Float64
    zmin::Float64
    zmax::Float64
    init_radius::Float64
    mirror_band::Float64
    tag_xmin::UInt8
    tag_xmax::UInt8
    tag_ymin::UInt8
    tag_ymax::UInt8
    tag_zmin::UInt8
    tag_zmax::UInt8
    unbounded_x::UInt8
    unbounded_y::UInt8
    unbounded_z::UInt8
    periodic_x::UInt8
    periodic_y::UInt8
    periodic_z::UInt8
    n_extra_portals::Int32
    n_sdf_prims::Int32
    extra_portals::Ptr{Cvoid}
    sdf_prims::Ptr{Cvoid}
end

struct KokkosLBVHView
    n_points::Int32
    n_fluid::Int32
    n_fluid_and_wall::Int32
    pad0::Int32
    all_x::Ptr{Cvoid}
    all_y::Ptr{Cvoid}
    all_z::Ptr{Cvoid}
    sorted_indices::Ptr{Cvoid}
    inv_leaf::Ptr{Cvoid}
    sorted_x::Ptr{Cvoid}
    sorted_y::Ptr{Cvoid}
    sorted_z::Ptr{Cvoid}
    left_child::Ptr{Cvoid}
    right_child::Ptr{Cvoid}
    bbox_xmin::Ptr{Cvoid}
    bbox_xmax::Ptr{Cvoid}
    bbox_ymin::Ptr{Cvoid}
    bbox_ymax::Ptr{Cvoid}
    bbox_zmin::Ptr{Cvoid}
    bbox_zmax::Ptr{Cvoid}
    node_mask::Ptr{Cvoid}
end

struct KokkosCompactOut
    n_cells::Int32
    cell_offset::Int32
    n_owned_global::Int32
    max_planes::Int32
    max_vertices::Int32
    extract_graph::Int32
    face_capacity::Int64
    status_codes::Ptr{Cvoid}
    volume::Ptr{Cvoid}
    centroid_x::Ptr{Cvoid}
    centroid_y::Ptr{Cvoid}
    centroid_z::Ptr{Cvoid}
    cell_scale::Ptr{Cvoid}
    max_radius_sq::Ptr{Cvoid}
    face_cursor::Ptr{Cvoid}
    face_owner::Ptr{Cvoid}
    face_neighbor::Ptr{Cvoid}
    face_owner_plane::Ptr{Cvoid}
    face_tag::Ptr{Cvoid}
    face_area::Ptr{Cvoid}
    face_nx::Ptr{Cvoid}
    face_ny::Ptr{Cvoid}
    face_nz::Ptr{Cvoid}
    face_cx::Ptr{Cvoid}
    face_cy::Ptr{Cvoid}
    face_cz::Ptr{Cvoid}
    face_plane_d::Ptr{Cvoid}
    face_inc_counts::Ptr{Cvoid}
    cell_face_raw_base::Ptr{Cvoid}
    cell_face_count::Ptr{Cvoid}
end

struct KokkosWorkspaceOut
    n_cells::Int32
    stride_cells::Int32
    cell_offset::Int32
    max_planes::Int32
    max_vertices::Int32
    compute_metrics::Int32
    plane_nx::Ptr{Cvoid}
    plane_ny::Ptr{Cvoid}
    plane_nz::Ptr{Cvoid}
    plane_d::Ptr{Cvoid}
    plane_neighbor::Ptr{Cvoid}
    plane_tag::Ptr{Cvoid}
    n_planes::Ptr{Cvoid}
    vert_x::Ptr{Cvoid}
    vert_y::Ptr{Cvoid}
    vert_z::Ptr{Cvoid}
    vert_p1::Ptr{Cvoid}
    vert_p2::Ptr{Cvoid}
    vert_p3::Ptr{Cvoid}
    n_vertices::Ptr{Cvoid}
    cell_scale::Ptr{Cvoid}
    is_empty::Ptr{Cvoid}
    status_codes::Ptr{Cvoid}
    volume::Ptr{Cvoid}
    centroid_x::Ptr{Cvoid}
    centroid_y::Ptr{Cvoid}
    centroid_z::Ptr{Cvoid}
    surface_area::Ptr{Cvoid}
    closure_err_x::Ptr{Cvoid}
    closure_err_y::Ptr{Cvoid}
    closure_err_z::Ptr{Cvoid}
    max_radius_sq::Ptr{Cvoid}
    n_active_faces::Ptr{Cvoid}
    face_area::Ptr{Cvoid}
    face_nx::Ptr{Cvoid}
    face_ny::Ptr{Cvoid}
    face_nz::Ptr{Cvoid}
    face_cx::Ptr{Cvoid}
    face_cy::Ptr{Cvoid}
    face_cz::Ptr{Cvoid}
    face_active::Ptr{Cvoid}
end

mutable struct KokkosClipperRuntime
    probed::Bool
    lib_handle::Ptr{Cvoid}
    initialized::Bool
    has_cuda::Bool
    sym_init::Ptr{Cvoid}
    sym_finalize::Ptr{Cvoid}
    sym_has_cuda::Ptr{Cvoid}
    sym_clip_compact::Ptr{Cvoid}
    sym_clip_workspace::Ptr{Cvoid}
end

const _KOKKOS_RUNTIME = KokkosClipperRuntime(
    false,
    C_NULL,
    false,
    false,
    C_NULL,
    C_NULL,
    C_NULL,
    C_NULL,
    C_NULL,
)

function default_kokkos_library_path()
    env_path = get(ENV, "TYPHOON_KOKKOS_LIB", "")
    if !isempty(env_path)
        return env_path
    end
    return normpath(joinpath(@__DIR__, "..", "..", "ext", "kokkos_clipper", "build", "libtyphoon_kokkos.so"))
end

function load_kokkos_clipper_library!()
    rt = _KOKKOS_RUNTIME
    if rt.probed
        return rt.lib_handle != C_NULL
    end
    rt.probed = true
    lib_path = default_kokkos_library_path()
    if !isfile(lib_path)
        return false
    end
    handle = Base.Libc.Libdl.dlopen(lib_path, Base.Libc.Libdl.RTLD_LAZY; throw_error = false)
    if handle === nothing || handle == C_NULL
        return false
    end
    rt.lib_handle = handle
    rt.sym_init = Base.Libc.Libdl.dlsym(handle, :typhoon_kokkos_init)
    rt.sym_finalize = Base.Libc.Libdl.dlsym(handle, :typhoon_kokkos_finalize)
    rt.sym_has_cuda = Base.Libc.Libdl.dlsym(handle, :typhoon_kokkos_has_cuda)
    rt.sym_clip_compact = Base.Libc.Libdl.dlsym(handle, :typhoon_kokkos_clip_voronoi_compact)
    rt.sym_clip_workspace = Base.Libc.Libdl.dlsym(handle, :typhoon_kokkos_clip_voronoi_workspace)
    rt.has_cuda = ccall(rt.sym_has_cuda, Int32, ()) != Int32(0)
    return true
end

function finalize_kokkos_clipper!()
    rt = _KOKKOS_RUNTIME
    if rt.initialized && rt.sym_finalize != C_NULL
        ccall(rt.sym_finalize, Cvoid, ())
        rt.initialized = false
    end
    return nothing
end

function ensure_kokkos_initialized!()
    rt = _KOKKOS_RUNTIME
    load_kokkos_clipper_library!() || error("Kokkos clipper library libtyphoon_kokkos.so was not found.")
    if !rt.initialized
        dev_id = (rt.has_cuda && CUDA.functional()) ? Int32(CUDA.deviceid(CUDA.device())) : Int32(-1)
        rc = ccall(rt.sym_init, Int32, (Int32,), dev_id)
        rc == Int32(0) || error("typhoon_kokkos_init($dev_id) failed with code $rc.")
        rt.initialized = true
        atexit(finalize_kokkos_clipper!)
    end
    return rt
end

"""
    kokkos_clipper_available(backend=default_backend()) -> Bool

Return `true` when the compiled C++/Kokkos 3D polyhedron clipper shim
(`libtyphoon_kokkos.so`) is loaded and supports `backend` (`CPU()` via OpenMP
or `CUDABackend()` via CUDA).
"""
function kokkos_clipper_available(backend = default_backend())
    load_kokkos_clipper_library!() || return false
    if backend isa CUDABackend
        return _KOKKOS_RUNTIME.has_cuda && CUDA.functional()
    end
    return true
end

@inline kokkos_supports_sdf(::EmptySDF) = true
@inline kokkos_supports_sdf(::PlaneSDF) = true
@inline kokkos_supports_sdf(::SphereObstacleSDF) = true
@inline kokkos_supports_sdf(::CylinderDuctSDF) = true
@inline kokkos_supports_sdf(::CylinderObstacleSDF) = true
@inline kokkos_supports_sdf(::CapsuleObstacleSDF) = true
@inline kokkos_supports_sdf(::StadiumObstacleSDF) = true
@inline kokkos_supports_sdf(::RoundedPlateObstacleSDF) = true
@inline kokkos_supports_sdf(rb::RigidBodySDF) = kokkos_supports_sdf(rb.inner)
@inline kokkos_supports_sdf(c::CompositeSDF) = all(kokkos_supports_sdf, c.components)
@inline kokkos_supports_sdf(::AbstractFluidSDF) = false

"""
    resolve_voronoi_clipper_backend(clipper_backend, idx_mode, max_planes, max_vertices, backend, sdf=EmptySDF()) -> Symbol

Resolve the Voronoi clipping backend (`:kokkos` or `:julia`) from the requested
`clipper_backend` (`:auto`, `:kokkos`, `:julia`), optional environment override
`TYPHOON_CLIPPER_BACKEND`, spatial index mode (`:lbvh` vs `:grid`), capacity
limits, SDF support, and compiled Kokkos shim availability.
"""
function resolve_voronoi_clipper_backend(
    clipper_backend::Symbol,
    idx_mode::Symbol,
    max_planes::Integer,
    max_vertices::Integer,
    backend,
    sdf::AbstractFluidSDF = EmptySDF(),
)
    req = clipper_backend
    if req === :auto
        env_req = lowercase(strip(get(ENV, "TYPHOON_CLIPPER_BACKEND", "")))
        if env_req == "julia"
            req = :julia
        elseif env_req == "kokkos"
            req = :kokkos
        end
    end

    if req === :julia
        return :julia
    elseif req === :auto
        if idx_mode === :lbvh &&
           Int(max_planes) <= Int(KOKKOS_MAX_PLANES_CAP) &&
           Int(max_vertices) <= Int(KOKKOS_MAX_VERTICES_CAP) &&
           kokkos_supports_sdf(sdf) &&
           kokkos_clipper_available(backend)
            return :kokkos
        end
        return :julia
    elseif req === :kokkos
        idx_mode === :lbvh || error("clipper_backend=:kokkos requires spatial_index=:lbvh (or :auto).")
        Int(max_planes) <= Int(KOKKOS_MAX_PLANES_CAP) || error("clipper_backend=:kokkos requires max_planes <= $KOKKOS_MAX_PLANES_CAP.")
        Int(max_vertices) <= Int(KOKKOS_MAX_VERTICES_CAP) || error("clipper_backend=:kokkos requires max_vertices <= $KOKKOS_MAX_VERTICES_CAP.")
        kokkos_supports_sdf(sdf) || error("clipper_backend=:kokkos does not support custom SDF type $(typeof(sdf)); use :julia or :auto.")
        kokkos_clipper_available(backend) || error("clipper_backend=:kokkos requested, but libtyphoon_kokkos.so is unavailable for backend $(typeof(backend)).")
        return :kokkos
    else
        error("Unsupported clipper_backend=$(repr(clipper_backend)). Expected :auto, :kokkos, or :julia.")
    end
end

@inline raw_buffer_ptr(::Nothing) = C_NULL
@inline raw_buffer_ptr(arr::Array) = isempty(arr) ? C_NULL : Ptr{Cvoid}(pointer(arr))
@inline raw_buffer_ptr(arr::CUDA.CuArray) = isempty(arr) ? C_NULL : Ptr{Cvoid}(UInt(pointer(arr)))

@inline active_cuda_stream_ptr(::CPU) = C_NULL
@inline active_cuda_stream_ptr(::CUDABackend) = Ptr{Cvoid}(UInt(CUDA.stream().handle))

function flatten_sdf_primitives!(
    out::Vector{KokkosSDFPrimitive},
    ::EmptySDF,
    has_xform::Bool,
    tx::Float64,
    ty::Float64,
    tz::Float64,
    q::Quaternion64,
)
    return out
end

function flatten_sdf_primitives!(
    out::Vector{KokkosSDFPrimitive},
    s::PlaneSDF,
    has_xform::Bool,
    tx::Float64,
    ty::Float64,
    tz::Float64,
    q::Quaternion64,
)
    if has_xform
        wnx, wny, wnz = quat_rotate_vec(q, s.nx, s.ny, s.nz)
        wd = s.d - (wnx * tx + wny * ty + wnz * tz)
        push!(out, KokkosSDFPrimitive(
            KOKKOS_SDF_PLANE, Int32(0),
            wnx, wny, wnz, wd, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ))
    else
        push!(out, KokkosSDFPrimitive(
            KOKKOS_SDF_PLANE, Int32(0),
            s.nx, s.ny, s.nz, s.d, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ))
    end
    return out
end

function flatten_sdf_primitives!(
    out::Vector{KokkosSDFPrimitive},
    s::SphereObstacleSDF,
    has_xform::Bool,
    tx::Float64,
    ty::Float64,
    tz::Float64,
    q::Quaternion64,
)
    push!(out, KokkosSDFPrimitive(
        KOKKOS_SDF_SPHERE, has_xform ? Int32(1) : Int32(0),
        s.cx, s.cy, s.cz, s.radius, 0.0, 0.0, 0.0,
        tx, ty, tz, q.w, q.x, q.y, q.z,
    ))
    return out
end

function flatten_sdf_primitives!(
    out::Vector{KokkosSDFPrimitive},
    s::CylinderDuctSDF,
    has_xform::Bool,
    tx::Float64,
    ty::Float64,
    tz::Float64,
    q::Quaternion64,
)
    push!(out, KokkosSDFPrimitive(
        KOKKOS_SDF_CYLINDER_DUCT, has_xform ? Int32(1) : Int32(0),
        s.cx, s.cy, s.cz, s.ax, s.ay, s.az, s.radius,
        tx, ty, tz, q.w, q.x, q.y, q.z,
    ))
    return out
end

function flatten_sdf_primitives!(
    out::Vector{KokkosSDFPrimitive},
    s::CylinderObstacleSDF,
    has_xform::Bool,
    tx::Float64,
    ty::Float64,
    tz::Float64,
    q::Quaternion64,
)
    push!(out, KokkosSDFPrimitive(
        KOKKOS_SDF_CYLINDER_OBSTACLE, has_xform ? Int32(1) : Int32(0),
        s.cx, s.cy, s.cz, s.ax, s.ay, s.az, s.radius,
        tx, ty, tz, q.w, q.x, q.y, q.z,
    ))
    return out
end

function flatten_sdf_primitives!(
    out::Vector{KokkosSDFPrimitive},
    s::CapsuleObstacleSDF,
    has_xform::Bool,
    tx::Float64,
    ty::Float64,
    tz::Float64,
    q::Quaternion64,
)
    push!(out, KokkosSDFPrimitive(
        KOKKOS_SDF_CAPSULE, has_xform ? Int32(1) : Int32(0),
        s.half_length, s.radius, 0.0, 0.0, 0.0, 0.0, 0.0,
        tx, ty, tz, q.w, q.x, q.y, q.z,
    ))
    return out
end

function flatten_sdf_primitives!(
    out::Vector{KokkosSDFPrimitive},
    s::StadiumObstacleSDF,
    has_xform::Bool,
    tx::Float64,
    ty::Float64,
    tz::Float64,
    q::Quaternion64,
)
    push!(out, KokkosSDFPrimitive(
        KOKKOS_SDF_STADIUM, has_xform ? Int32(1) : Int32(0),
        s.half_length, s.radius, 0.0, 0.0, 0.0, 0.0, 0.0,
        tx, ty, tz, q.w, q.x, q.y, q.z,
    ))
    return out
end

function flatten_sdf_primitives!(
    out::Vector{KokkosSDFPrimitive},
    s::RoundedPlateObstacleSDF,
    has_xform::Bool,
    tx::Float64,
    ty::Float64,
    tz::Float64,
    q::Quaternion64,
)
    push!(out, KokkosSDFPrimitive(
        KOKKOS_SDF_ROUNDED_PLATE, has_xform ? Int32(1) : Int32(0),
        s.half_length, s.half_width, s.radius, 0.0, 0.0, 0.0, 0.0,
        tx, ty, tz, q.w, q.x, q.y, q.z,
    ))
    return out
end

function flatten_sdf_primitives!(
    out::Vector{KokkosSDFPrimitive},
    rb::RigidBodySDF,
    has_xform::Bool,
    tx::Float64,
    ty::Float64,
    tz::Float64,
    q::Quaternion64,
)
    if has_xform
        rx, ry, rz = quat_rotate_vec(q, rb.cx, rb.cy, rb.cz)
        new_q = quat_normalize(quat_mul(q, rb.quat))
        flatten_sdf_primitives!(out, rb.inner, true, tx + rx, ty + ry, tz + rz, new_q)
    else
        flatten_sdf_primitives!(out, rb.inner, true, rb.cx, rb.cy, rb.cz, rb.quat)
    end
    return out
end

function flatten_sdf_primitives!(
    out::Vector{KokkosSDFPrimitive},
    c::CompositeSDF,
    has_xform::Bool,
    tx::Float64,
    ty::Float64,
    tz::Float64,
    q::Quaternion64,
)
    for comp in c.components
        flatten_sdf_primitives!(out, comp, has_xform, tx, ty, tz, q)
    end
    return out
end

function prepare_kokkos_geometry_buffers(backend, domain::AbstractDomain, sdf::AbstractFluidSDF)
    portals_h = KokkosPortalPlane[]
    for p in domain.extra_portals
        push!(portals_h, KokkosPortalPlane(
            p.nx, p.ny, p.nz, p.d, p.tag,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ))
    end
    sdf_h = KokkosSDFPrimitive[]
    flatten_sdf_primitives!(sdf_h, sdf, false, 0.0, 0.0, 0.0, Quaternion64())

    portals_dev = isempty(portals_h) ? nothing : (backend isa CUDABackend ? to_device(backend, portals_h) : portals_h)
    sdf_dev = isempty(sdf_h) ? nothing : (backend isa CUDABackend ? to_device(backend, sdf_h) : sdf_h)
    return (
        portals_dev = portals_dev,
        n_portals = Int32(length(portals_h)),
        sdf_dev = sdf_dev,
        n_sdf = Int32(length(sdf_h)),
    )
end

function make_kokkos_domain_desc(
    domain::AbstractDomain,
    init_radius::Float64,
    mirror_band::Float64,
    geom_bufs,
)
    return KokkosDomainDesc(
        domain.xmin,
        domain.xmax,
        domain.ymin,
        domain.ymax,
        domain.zmin,
        domain.zmax,
        init_radius,
        mirror_band,
        domain.tag_xmin,
        domain.tag_xmax,
        domain.tag_ymin,
        domain.tag_ymax,
        domain.tag_zmin,
        domain.tag_zmax,
        is_unbounded_x(domain) ? 0x01 : 0x00,
        is_unbounded_y(domain) ? 0x01 : 0x00,
        is_unbounded_z(domain) ? 0x01 : 0x00,
        domain.periodic_x ? 0x01 : 0x00,
        domain.periodic_y ? 0x01 : 0x00,
        domain.periodic_z ? 0x01 : 0x00,
        geom_bufs.n_portals,
        geom_bufs.n_sdf,
        raw_buffer_ptr(geom_bufs.portals_dev),
        raw_buffer_ptr(geom_bufs.sdf_dev),
    )
end

function make_kokkos_lbvh_view(
    all_x,
    all_y,
    all_z,
    lbvh::MortonLBVH,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
)
    return KokkosLBVHView(
        lbvh.n_points,
        n_fluid,
        n_fluid_and_wall,
        Int32(0),
        raw_buffer_ptr(all_x),
        raw_buffer_ptr(all_y),
        raw_buffer_ptr(all_z),
        raw_buffer_ptr(lbvh.sorted_indices),
        raw_buffer_ptr(lbvh.inv_leaf),
        raw_buffer_ptr(lbvh.sorted_x),
        raw_buffer_ptr(lbvh.sorted_y),
        raw_buffer_ptr(lbvh.sorted_z),
        raw_buffer_ptr(lbvh.left_child),
        raw_buffer_ptr(lbvh.right_child),
        raw_buffer_ptr(lbvh.bbox_xmin),
        raw_buffer_ptr(lbvh.bbox_xmax),
        raw_buffer_ptr(lbvh.bbox_ymin),
        raw_buffer_ptr(lbvh.bbox_ymax),
        raw_buffer_ptr(lbvh.bbox_zmin),
        raw_buffer_ptr(lbvh.bbox_zmax),
        raw_buffer_ptr(lbvh.node_mask),
    )
end

@inline function compact_face_order_less(
    nbr_a::Int32, tag_a::UInt8, nx_a::Float64, ny_a::Float64, nz_a::Float64,
    nbr_b::Int32, tag_b::UInt8, nx_b::Float64, ny_b::Float64, nz_b::Float64,
)::Bool
    nbr_a != nbr_b && return nbr_a < nbr_b
    tag_a != tag_b && return tag_a < tag_b
    abs(nx_a - nx_b) > 1.0e-8 && return nx_a < nx_b
    abs(ny_a - ny_b) > 1.0e-8 && return ny_a < ny_b
    return nz_a < nz_b
end

@kernel function reorder_compact_faces_kernel!(
    dst_owner, dst_neighbor, dst_owner_plane, dst_tag,
    dst_area, dst_nx, dst_ny, dst_nz, dst_cx, dst_cy, dst_cz,
    dst_plane_d, dst_inc_counts,
    @Const(src_owner), @Const(src_neighbor), @Const(src_owner_plane), @Const(src_tag),
    @Const(src_area), @Const(src_nx), @Const(src_ny), @Const(src_nz),
    @Const(src_cx), @Const(src_cy), @Const(src_cz),
    @Const(src_plane_d), @Const(src_inc_counts),
    @Const(cell_raw_base), @Const(cell_count), @Const(cell_det_end),
)
    c = @index(Global, Linear)
    @inbounds begin
        cnt = Int(cell_count[c])
        if cnt > 0
            s0 = Int(cell_raw_base[c])
            d0 = Int(cell_det_end[c]) - cnt
            for k in 1:cnt
                src = s0 + k
                o_k = src_owner[src]
                n_k = src_neighbor[src]
                op_k = src_owner_plane[src]
                t_k = src_tag[src]
                a_k = src_area[src]
                nx_k = src_nx[src]
                ny_k = src_ny[src]
                nz_k = src_nz[src]
                cx_k = src_cx[src]
                cy_k = src_cy[src]
                cz_k = src_cz[src]
                pd_k = src_plane_d[src]
                ic_k = src_inc_counts[src]

                pos = d0 + k
                while pos > d0 + 1
                    prev = pos - 1
                    if compact_face_order_less(
                        n_k, t_k, nx_k, ny_k, nz_k,
                        dst_neighbor[prev], dst_tag[prev], dst_nx[prev], dst_ny[prev], dst_nz[prev],
                    )
                        dst_owner[pos] = dst_owner[prev]
                        dst_neighbor[pos] = dst_neighbor[prev]
                        dst_owner_plane[pos] = dst_owner_plane[prev]
                        dst_tag[pos] = dst_tag[prev]
                        dst_area[pos] = dst_area[prev]
                        dst_nx[pos] = dst_nx[prev]
                        dst_ny[pos] = dst_ny[prev]
                        dst_nz[pos] = dst_nz[prev]
                        dst_cx[pos] = dst_cx[prev]
                        dst_cy[pos] = dst_cy[prev]
                        dst_cz[pos] = dst_cz[prev]
                        dst_plane_d[pos] = dst_plane_d[prev]
                        dst_inc_counts[pos] = dst_inc_counts[prev]
                        pos = prev
                    else
                        break
                    end
                end
                dst_owner[pos] = o_k
                dst_neighbor[pos] = n_k
                dst_owner_plane[pos] = op_k
                dst_tag[pos] = t_k
                dst_area[pos] = a_k
                dst_nx[pos] = nx_k
                dst_ny[pos] = ny_k
                dst_nz[pos] = nz_k
                dst_cx[pos] = cx_k
                dst_cy[pos] = cy_k
                dst_cz[pos] = cz_k
                dst_plane_d[pos] = pd_k
                dst_inc_counts[pos] = ic_k
            end
        end
    end
end

"""
    kokkos_clip_voronoi_workspace!(backend, ws, metrics, status_codes, all_x, all_y, all_z, lbvh, n_fluid, n_fluid_and_wall, r_init, band, domain, sdf, max_planes, max_vertices, cell_offset, n_launch)

Execute the compiled C++/Kokkos 3D Voronoi clipper and metrics kernel over
`n_launch` cells starting at `cell_offset`, writing polyhedra into `ws` and
exact cell/face metrics into `metrics`. Runs on `Kokkos::Cuda` (bound to
`CUDA.stream()`) for `CUDABackend()` and `Kokkos::OpenMP` for `CPU()`.
"""
function kokkos_clip_voronoi_workspace!(
    backend,
    ws::PolyhedronWorkspace,
    metrics::PolyhedronMetrics,
    status_codes::AbstractVector{Int32},
    all_x::AbstractVector{Float64},
    all_y::AbstractVector{Float64},
    all_z::AbstractVector{Float64},
    lbvh::MortonLBVH,
    n_fluid::Int32,
    n_fluid_and_wall::Int32,
    r_init::Float64,
    band::Float64,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    max_planes::Int32,
    max_vertices::Int32,
    cell_offset::Int32,
    n_launch::Int,
)
    n_launch <= 0 && return nothing
    rt = ensure_kokkos_initialized!()
    use_cuda = backend isa CUDABackend ? Int32(1) : Int32(0)
    stream_ptr = active_cuda_stream_ptr(backend)

    geom_bufs = prepare_kokkos_geometry_buffers(backend, domain, sdf)
    dom_desc = Ref(make_kokkos_domain_desc(domain, r_init, band, geom_bufs))
    lbvh_view = Ref(make_kokkos_lbvh_view(all_x, all_y, all_z, lbvh, n_fluid, n_fluid_and_wall))
    ws_out = Ref(KokkosWorkspaceOut(
        Int32(n_launch),
        ws.n_cells,
        cell_offset,
        max_planes,
        max_vertices,
        Int32(1),
        raw_buffer_ptr(ws.plane_nx),
        raw_buffer_ptr(ws.plane_ny),
        raw_buffer_ptr(ws.plane_nz),
        raw_buffer_ptr(ws.plane_d),
        raw_buffer_ptr(ws.plane_neighbor),
        raw_buffer_ptr(ws.plane_tag),
        raw_buffer_ptr(ws.n_planes),
        raw_buffer_ptr(ws.vert_x),
        raw_buffer_ptr(ws.vert_y),
        raw_buffer_ptr(ws.vert_z),
        raw_buffer_ptr(ws.vert_p1),
        raw_buffer_ptr(ws.vert_p2),
        raw_buffer_ptr(ws.vert_p3),
        raw_buffer_ptr(ws.n_vertices),
        raw_buffer_ptr(ws.cell_scale),
        raw_buffer_ptr(ws.is_empty),
        raw_buffer_ptr(status_codes),
        raw_buffer_ptr(metrics.volume),
        raw_buffer_ptr(metrics.centroid_x),
        raw_buffer_ptr(metrics.centroid_y),
        raw_buffer_ptr(metrics.centroid_z),
        raw_buffer_ptr(metrics.surface_area),
        raw_buffer_ptr(metrics.closure_err_x),
        raw_buffer_ptr(metrics.closure_err_y),
        raw_buffer_ptr(metrics.closure_err_z),
        raw_buffer_ptr(metrics.max_radius_sq),
        raw_buffer_ptr(metrics.n_active_faces),
        raw_buffer_ptr(metrics.face_area),
        raw_buffer_ptr(metrics.face_nx),
        raw_buffer_ptr(metrics.face_ny),
        raw_buffer_ptr(metrics.face_nz),
        raw_buffer_ptr(metrics.face_cx),
        raw_buffer_ptr(metrics.face_cy),
        raw_buffer_ptr(metrics.face_cz),
        raw_buffer_ptr(metrics.face_active),
    ))

    rc = GC.@preserve all_x all_y all_z lbvh ws metrics status_codes geom_bufs dom_desc lbvh_view ws_out begin
        ccall(
            rt.sym_clip_workspace,
            Int32,
            (Int32, Ptr{Cvoid}, Ref{KokkosLBVHView}, Ref{KokkosDomainDesc}, Ref{KokkosWorkspaceOut}),
            use_cuda,
            stream_ptr,
            lbvh_view,
            dom_desc,
            ws_out,
        )
    end
    if backend isa CUDABackend
        geom_bufs.portals_dev !== nothing && free_device_array!(geom_bufs.portals_dev)
        geom_bufs.sdf_dev !== nothing && free_device_array!(geom_bufs.sdf_dev)
    end
    rc == Int32(0) || error("typhoon_kokkos_clip_voronoi_workspace failed with error code $rc.")
    return nothing
end

"""
    build_voronoi_compact_kokkos(backend, prep, nb, domain, sdf; max_planes, max_vertices, extract_graph, face_capacity_override=0) -> CompactVoronoiMesh

Construct a `CompactVoronoiMesh` in a single fused C++/Kokkos clipping,
metrics, and direct-to-CSR canonical face emission pass without allocating any
HBM `PolyhedronWorkspace` or `PolyhedronMetrics` scratchpad. Automatically
retries once with exact capacity if the initial face estimate overflows.
"""
function build_voronoi_compact_kokkos(
    backend,
    prep,
    nb::Int,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF;
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
    extract_graph::Bool = true,
    face_capacity_override::Integer = 0,
)
    rt = ensure_kokkos_initialized!()
    use_cuda = backend isa CUDABackend ? Int32(1) : Int32(0)
    stream_ptr = active_cuda_stream_ptr(backend)

    vol = zeros_device(backend, Float64, nb)
    cx = zeros_device(backend, Float64, nb)
    cy = zeros_device(backend, Float64, nb)
    cz = zeros_device(backend, Float64, nb)
    cscale = zeros_device(backend, Float64, nb)
    rmax2 = zeros_device(backend, Float64, nb)
    status = zeros_device(backend, Int32, nb)

    geom_bufs = prepare_kokkos_geometry_buffers(backend, domain, sdf)
    dom_desc = Ref(make_kokkos_domain_desc(domain, prep.r_init, prep.band, geom_bufs))
    lbvh = prep.index::MortonLBVH
    lbvh_view = Ref(make_kokkos_lbvh_view(
        prep.all_x, prep.all_y, prep.all_z,
        lbvh, prep.n_fluid, prep.n_fluid_and_wall,
    ))

    if !extract_graph
        out_desc = Ref(KokkosCompactOut(
            Int32(nb),
            Int32(0),
            Int32(nb),
            Int32(max_planes),
            Int32(max_vertices),
            Int32(0),
            Int64(0),
            raw_buffer_ptr(status),
            raw_buffer_ptr(vol),
            raw_buffer_ptr(cx),
            raw_buffer_ptr(cy),
            raw_buffer_ptr(cz),
            raw_buffer_ptr(cscale),
            raw_buffer_ptr(rmax2),
            C_NULL,
            C_NULL, C_NULL, C_NULL, C_NULL,
            C_NULL, C_NULL, C_NULL, C_NULL,
            C_NULL, C_NULL, C_NULL, C_NULL,
            C_NULL, C_NULL, C_NULL,
        ))
        rc = GC.@preserve prep lbvh geom_bufs dom_desc lbvh_view out_desc status vol cx cy cz cscale rmax2 begin
            ccall(
                rt.sym_clip_compact,
                Int32,
                (Int32, Ptr{Cvoid}, Ref{KokkosLBVHView}, Ref{KokkosDomainDesc}, Ref{KokkosCompactOut}),
                use_cuda,
                stream_ptr,
                lbvh_view,
                dom_desc,
                out_desc,
            )
        end
        rc == Int32(0) || error("typhoon_kokkos_clip_voronoi_compact failed with code $rc.")
        try
            check_voronoi_status_codes(status, "Kokkos Voronoi construction")
        finally
            free_device_array!(status)
            if backend isa CUDABackend
                geom_bufs.portals_dev !== nothing && free_device_array!(geom_bufs.portals_dev)
                geom_bufs.sdf_dev !== nothing && free_device_array!(geom_bufs.sdf_dev)
            end
        end
        g_empty = empty_face_graph(backend, nb)
        return CompactVoronoiMesh(
            Int32(nb), g_empty, zeros_device(backend, Float64, 0),
            vol, cx, cy, cz, cscale, rmax2,
        )
    end

    face_cap = if face_capacity_override > 0
        Int64(face_capacity_override)
    elseif nb <= 1024
        max(Int64(nb) * Int64(24), Int64(256))
    else
        Int64(nb) * Int64(10)
    end

    face_cursor = zeros_device(backend, Int64, 1)
    cell_face_raw_base = zeros_device(backend, Int64, nb)
    cell_face_count = zeros_device(backend, Int32, nb)
    local raw_owner, raw_neighbor, raw_owner_plane, raw_tag
    local raw_area, raw_nx, raw_ny, raw_nz, raw_cx, raw_cy, raw_cz
    local raw_plane_d, raw_inc_counts
    total_faces = 0

    for attempt in 1:2
        fill!(face_cursor, Int64(0))
        raw_owner = allocate_device(backend, Int32, Int(face_cap))
        raw_neighbor = allocate_device(backend, Int32, Int(face_cap))
        raw_owner_plane = allocate_device(backend, Int32, Int(face_cap))
        raw_tag = allocate_device(backend, UInt8, Int(face_cap))
        raw_area = allocate_device(backend, Float64, Int(face_cap))
        raw_nx = allocate_device(backend, Float64, Int(face_cap))
        raw_ny = allocate_device(backend, Float64, Int(face_cap))
        raw_nz = allocate_device(backend, Float64, Int(face_cap))
        raw_cx = allocate_device(backend, Float64, Int(face_cap))
        raw_cy = allocate_device(backend, Float64, Int(face_cap))
        raw_cz = allocate_device(backend, Float64, Int(face_cap))
        raw_plane_d = allocate_device(backend, Float64, Int(face_cap))
        raw_inc_counts = allocate_device(backend, Int32, Int(face_cap))

        out_desc = Ref(KokkosCompactOut(
            Int32(nb),
            Int32(0),
            Int32(nb),
            Int32(max_planes),
            Int32(max_vertices),
            Int32(1),
            face_cap,
            raw_buffer_ptr(status),
            raw_buffer_ptr(vol),
            raw_buffer_ptr(cx),
            raw_buffer_ptr(cy),
            raw_buffer_ptr(cz),
            raw_buffer_ptr(cscale),
            raw_buffer_ptr(rmax2),
            raw_buffer_ptr(face_cursor),
            raw_buffer_ptr(raw_owner),
            raw_buffer_ptr(raw_neighbor),
            raw_buffer_ptr(raw_owner_plane),
            raw_buffer_ptr(raw_tag),
            raw_buffer_ptr(raw_area),
            raw_buffer_ptr(raw_nx),
            raw_buffer_ptr(raw_ny),
            raw_buffer_ptr(raw_nz),
            raw_buffer_ptr(raw_cx),
            raw_buffer_ptr(raw_cy),
            raw_buffer_ptr(raw_cz),
            raw_buffer_ptr(raw_plane_d),
            raw_buffer_ptr(raw_inc_counts),
            raw_buffer_ptr(cell_face_raw_base),
            raw_buffer_ptr(cell_face_count),
        ))

        rc = GC.@preserve prep lbvh geom_bufs dom_desc lbvh_view out_desc status vol cx cy cz cscale rmax2 face_cursor cell_face_raw_base cell_face_count raw_owner raw_neighbor raw_owner_plane raw_tag raw_area raw_nx raw_ny raw_nz raw_cx raw_cy raw_cz raw_plane_d raw_inc_counts begin
            ccall(
                rt.sym_clip_compact,
                Int32,
                (Int32, Ptr{Cvoid}, Ref{KokkosLBVHView}, Ref{KokkosDomainDesc}, Ref{KokkosCompactOut}),
                use_cuda,
                stream_ptr,
                lbvh_view,
                dom_desc,
                out_desc,
            )
        end
        rc == Int32(0) || error("typhoon_kokkos_clip_voronoi_compact failed with code $rc.")

        check_voronoi_status_codes(status, "Kokkos Voronoi construction")

        total_faces = Int(Array(face_cursor)[1])
        if total_faces <= face_cap
            break
        end

        free_device_array!(raw_owner)
        free_device_array!(raw_neighbor)
        free_device_array!(raw_owner_plane)
        free_device_array!(raw_tag)
        free_device_array!(raw_area)
        free_device_array!(raw_nx)
        free_device_array!(raw_ny)
        free_device_array!(raw_nz)
        free_device_array!(raw_cx)
        free_device_array!(raw_cy)
        free_device_array!(raw_cz)
        free_device_array!(raw_plane_d)
        free_device_array!(raw_inc_counts)
        attempt == 1 || error("Kokkos Voronoi compact face capacity overflow persisted after exact resize ($total_faces).")
        face_cap = Int64(total_faces)
    end

    free_device_array!(status)
    free_device_array!(face_cursor)
    if backend isa CUDABackend
        geom_bufs.portals_dev !== nothing && free_device_array!(geom_bufs.portals_dev)
        geom_bufs.sdf_dev !== nothing && free_device_array!(geom_bufs.sdf_dev)
    end

    if total_faces == 0
        free_device_array!(cell_face_raw_base)
        free_device_array!(cell_face_count)
        free_device_array!(raw_owner)
        free_device_array!(raw_neighbor)
        free_device_array!(raw_owner_plane)
        free_device_array!(raw_tag)
        free_device_array!(raw_area)
        free_device_array!(raw_nx)
        free_device_array!(raw_ny)
        free_device_array!(raw_nz)
        free_device_array!(raw_cx)
        free_device_array!(raw_cy)
        free_device_array!(raw_cz)
        free_device_array!(raw_plane_d)
        free_device_array!(raw_inc_counts)
        g_empty = empty_face_graph(backend, nb)
        return CompactVoronoiMesh(
            Int32(nb), g_empty, zeros_device(backend, Float64, 0),
            vol, cx, cy, cz, cscale, rmax2,
        )
    end

    cell_det_end = cumsum(Int64.(cell_face_count))

    face_owner = allocate_device(backend, Int32, total_faces)
    face_neighbor = allocate_device(backend, Int32, total_faces)
    face_owner_plane = allocate_device(backend, Int32, total_faces)
    face_tag = allocate_device(backend, UInt8, total_faces)
    face_area = allocate_device(backend, Float64, total_faces)
    face_nx = allocate_device(backend, Float64, total_faces)
    face_ny = allocate_device(backend, Float64, total_faces)
    face_nz = allocate_device(backend, Float64, total_faces)
    face_cx = allocate_device(backend, Float64, total_faces)
    face_cy = allocate_device(backend, Float64, total_faces)
    face_cz = allocate_device(backend, Float64, total_faces)
    face_plane_d = allocate_device(backend, Float64, total_faces)
    face_inc_counts = allocate_device(backend, Int32, total_faces)

    reorder_compact_faces_kernel!(backend, 256)(
        face_owner, face_neighbor, face_owner_plane, face_tag,
        face_area, face_nx, face_ny, face_nz, face_cx, face_cy, face_cz,
        face_plane_d, face_inc_counts,
        raw_owner, raw_neighbor, raw_owner_plane, raw_tag,
        raw_area, raw_nx, raw_ny, raw_nz, raw_cx, raw_cy, raw_cz,
        raw_plane_d, raw_inc_counts,
        cell_face_raw_base, cell_face_count, cell_det_end;
        ndrange = nb,
    )
    synchronize_backend(backend)

    free_device_array!(cell_face_raw_base)
    free_device_array!(cell_face_count)
    free_device_array!(cell_det_end)
    free_device_array!(raw_owner)
    free_device_array!(raw_neighbor)
    free_device_array!(raw_owner_plane)
    free_device_array!(raw_tag)
    free_device_array!(raw_area)
    free_device_array!(raw_nx)
    free_device_array!(raw_ny)
    free_device_array!(raw_nz)
    free_device_array!(raw_cx)
    free_device_array!(raw_cy)
    free_device_array!(raw_cz)
    free_device_array!(raw_plane_d)
    free_device_array!(raw_inc_counts)

    face_inc_ends = cumsum(face_inc_counts)
    n_inc = Int(sum(face_inc_counts))

    graph = assemble_face_graph_from_faces(
        backend,
        nb,
        total_faces,
        face_owner,
        face_neighbor,
        face_owner_plane,
        face_tag,
        face_area,
        face_nx,
        face_ny,
        face_nz,
        face_cx,
        face_cy,
        face_cz,
        face_inc_counts,
        face_inc_ends,
        n_inc,
    )
    free_device_array!(face_inc_counts)
    free_device_array!(face_inc_ends)

    return CompactVoronoiMesh(
        Int32(nb),
        graph,
        face_plane_d,
        vol,
        cx,
        cy,
        cz,
        cscale,
        rmax2,
    )
end
