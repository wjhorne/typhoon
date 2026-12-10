const VTK_CELL_TYPE_POLYHEDRON = UInt8(42)

function write_ascii_string_attr(obj, name::AbstractString, value::AbstractString)
    dtype = HDF5.API.h5t_copy(HDF5.API.H5T_C_S1)
    HDF5.API.h5t_set_size(dtype, max(ncodeunits(value), 1))
    HDF5.API.h5t_set_strpad(dtype, HDF5.API.H5T_STR_NULLTERM)
    HDF5.API.h5t_set_cset(dtype, HDF5.API.H5T_CSET_ASCII)
    dspace = HDF5.API.h5s_create(HDF5.API.H5S_SCALAR)
    attr = HDF5.API.h5a_create(obj.id, name, dtype, dspace, HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT)
    buf = Vector{UInt8}(codeunits(value))
    isempty(buf) && push!(buf, UInt8(0))
    GC.@preserve buf begin
        HDF5.API.h5a_write(attr, dtype, pointer(buf))
    end
    HDF5.API.h5a_close(attr)
    HDF5.API.h5s_close(dspace)
    HDF5.API.h5t_close(dtype)
    return nothing
end

function extract_polyhedron_vtk_topology(
    ws::PolyhedronWorkspace,
    metrics::PolyhedronMetrics,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
)
    n_cells = Int(ws.n_cells)
    gx_h = to_host(gen_x)
    gy_h = to_host(gen_y)
    gz_h = to_host(gen_z)
    n_planes_h = to_host(ws.n_planes)
    n_verts_h = to_host(ws.n_vertices)
    is_empty_h = to_host(ws.is_empty)
    cell_scale_h = to_host(ws.cell_scale)
    vx_h = to_host(ws.vert_x)
    vy_h = to_host(ws.vert_y)
    vz_h = to_host(ws.vert_z)
    vp1_h = to_host(ws.vert_p1)
    vp2_h = to_host(ws.vert_p2)
    vp3_h = to_host(ws.vert_p3)
    face_active_h = to_host(metrics.face_active)

    points_x = Float64[]
    points_y = Float64[]
    points_z = Float64[]

    connectivity = Int64[]
    offsets = Int64[0]
    face_connectivity = Int64[]
    face_offsets = Int64[0]
    poly_to_faces = Int64[]
    poly_offsets = Int64[0]

    local_ring = Int32[]
    cell_point_ids = Int64[]

    total_faces = Int64(0)

    for c in 1:n_cells
        if is_empty_h[c] || n_verts_h[c] < Int32(4)
            push!(offsets, Int64(length(connectivity)))
            push!(poly_offsets, Int64(length(poly_to_faces)))
            continue
        end

        nv = Int(n_verts_h[c])
        np = Int(n_planes_h[c])
        gx = gx_h[c]
        gy = gy_h[c]
        gz = gz_h[c]
        dup_tol_sq = (1.0e-11 * max(cell_scale_h[c], 1.0e-12))^2

        base_pt = Int64(length(points_x))
        resize!(cell_point_ids, nv)
        for v in 1:nv
            push!(points_x, gx + vx_h[c, v])
            push!(points_y, gy + vy_h[c, v])
            push!(points_z, gz + vz_h[c, v])
            pid = base_pt + Int64(v - 1)
            cell_point_ids[v] = pid
            push!(connectivity, pid)
        end
        push!(offsets, Int64(length(connectivity)))

        for p in 1:np
            face_active_h[c, p] || continue
            p32 = Int32(p)

            v_start = Int32(0)
            curr_r = Int32(0)
            for v in Int32(1):Int32(nv)
                found, _, r_plane = next_plane_on_face(
                    vp1_h[c, v],
                    vp2_h[c, v],
                    vp3_h[c, v],
                    p32,
                )
                if found
                    v_start = v
                    curr_r = r_plane
                    break
                end
            end
            v_start == Int32(0) && continue

            empty!(local_ring)
            push!(local_ring, v_start)

            for _ in 1:nv
                v_next = Int32(0)
                next_r = Int32(0)
                for v in Int32(1):Int32(nv)
                    found, q_plane, r_plane = next_plane_on_face(
                        vp1_h[c, v],
                        vp2_h[c, v],
                        vp3_h[c, v],
                        p32,
                    )
                    if found && q_plane == curr_r
                        v_next = v
                        next_r = r_plane
                        break
                    end
                end
                if v_next == Int32(0) || v_next == v_start
                    break
                end
                v_last = local_ring[end]
                dx = vx_h[c, v_next] - vx_h[c, v_last]
                dy = vy_h[c, v_next] - vy_h[c, v_last]
                dz = vz_h[c, v_next] - vz_h[c, v_last]
                if dx * dx + dy * dy + dz * dz > dup_tol_sq
                    push!(local_ring, v_next)
                end
                curr_r = next_r
            end

            if length(local_ring) >= 3
                v_first = local_ring[1]
                v_last = local_ring[end]
                dx = vx_h[c, v_last] - vx_h[c, v_first]
                dy = vy_h[c, v_last] - vy_h[c, v_first]
                dz = vz_h[c, v_last] - vz_h[c, v_first]
                if dx * dx + dy * dy + dz * dz <= dup_tol_sq
                    pop!(local_ring)
                end
            end

            length(local_ring) >= 3 || continue

            for v_local in local_ring
                push!(face_connectivity, cell_point_ids[v_local])
            end
            push!(face_offsets, Int64(length(face_connectivity)))
            push!(poly_to_faces, total_faces)
            total_faces += Int64(1)
        end

        push!(poly_offsets, Int64(length(poly_to_faces)))
    end

    n_pts = length(points_x)
    points = Matrix{Float64}(undef, 3, n_pts)
    @inbounds for i in 1:n_pts
        points[1, i] = points_x[i]
        points[2, i] = points_y[i]
        points[3, i] = points_z[i]
    end

    return (
        points = points,
        types = fill(VTK_CELL_TYPE_POLYHEDRON, n_cells),
        connectivity = connectivity,
        offsets = offsets,
        face_connectivity = face_connectivity,
        face_offsets = face_offsets,
        poly_to_faces = poly_to_faces,
        poly_offsets = poly_offsets,
        n_points = Int64(n_pts),
        n_cells = Int64(n_cells),
        n_faces = total_faces,
    )
end

"""
    write_vtkhdf_polyhedra(filepath, ws, metrics, gen_x, gen_y, gen_z, state, eos; time=0.0, extra_cell_scalars=NamedTuple()) -> NamedTuple

Export a 3D clipped Voronoi polyhedral mesh and cell-centered flow fields in
VTK 9.3+/9.4+ VTKHDF `UnstructuredGrid` format (`VTK_POLYHEDRON` cell type 42)
using `HDF5.jl`.

Writes `/VTKHDF` with `Version = [2, 2]`, `Type = "UnstructuredGrid"`,
`Points`, `Types`, `Connectivity`, `Offsets`, `FaceConnectivity`,
`FaceOffsets`, `PolyhedronToFaces`, `PolyhedronOffsets`, partition counters
(`NumberOfPoints`, `NumberOfCells`, `NumberOfConnectivityIds`, `NumberOfFaces`,
`NumberOfFaceConnectivityIds`, `NumberOfPolyhedronToFaceIds`), `CellData`
(`rho`, `pressure`, `temperature`, `sound_speed`, `mach`, `volume`,
`velocity`), and `FieldData/Time`.

Returns a summary `NamedTuple` with mesh counts and the output path.
"""
function write_vtkhdf_polyhedra(
    filepath::AbstractString,
    ws::PolyhedronWorkspace,
    metrics::PolyhedronMetrics,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    state::EulerState,
    eos::IdealGasEOS;
    time::Float64 = 0.0,
    extra_cell_scalars::NamedTuple = NamedTuple(),
)
    topo = extract_polyhedron_vtk_topology(ws, metrics, gen_x, gen_y, gen_z)
    n_cells = Int(topo.n_cells)

    backend = KernelAbstractions.get_backend(state.rho)
    prim = PrimitiveState(backend, n_cells)
    conserved_to_primitive!(prim, state, eos)
    synchronize_backend(backend)

    rho_h = to_host(prim.rho)
    u_h = to_host(prim.u)
    v_h = to_host(prim.v)
    w_h = to_host(prim.w)
    p_h = to_host(prim.p)
    T_h = to_host(prim.T)
    c_h = to_host(prim.c)
    vol_h = to_host(metrics.volume)

    vel_mat = Matrix{Float64}(undef, 3, n_cells)
    mach_h = Vector{Float64}(undef, n_cells)
    @inbounds for i in 1:n_cells
        vel_mat[1, i] = u_h[i]
        vel_mat[2, i] = v_h[i]
        vel_mat[3, i] = w_h[i]
        mach_h[i] = sqrt(u_h[i]^2 + v_h[i]^2 + w_h[i]^2) / max(c_h[i], 1.0e-30)
    end

    dir = dirname(abspath(filepath))
    isdir(dir) || mkpath(dir)

    HDF5.h5open(filepath, "w") do file
        root = HDF5.create_group(file, "VTKHDF")
        HDF5.attributes(root)["Version"] = Int64[2, 2]
        write_ascii_string_attr(root, "Type", "UnstructuredGrid")

        root["NumberOfPoints"] = Int64[topo.n_points]
        root["NumberOfCells"] = Int64[topo.n_cells]
        root["NumberOfConnectivityIds"] = Int64[length(topo.connectivity)]
        root["NumberOfFaces"] = Int64[topo.n_faces]
        root["NumberOfFaceConnectivityIds"] = Int64[length(topo.face_connectivity)]
        root["NumberOfPolyhedronToFaceIds"] = Int64[length(topo.poly_to_faces)]

        root["Points"] = topo.points
        root["Types"] = topo.types
        root["Connectivity"] = topo.connectivity
        root["Offsets"] = topo.offsets
        root["FaceConnectivity"] = topo.face_connectivity
        root["FaceOffsets"] = topo.face_offsets
        root["PolyhedronToFaces"] = topo.poly_to_faces
        root["PolyhedronOffsets"] = topo.poly_offsets

        cell_data = HDF5.create_group(root, "CellData")
        cell_data["rho"] = rho_h
        cell_data["pressure"] = p_h
        cell_data["temperature"] = T_h
        cell_data["sound_speed"] = c_h
        cell_data["mach"] = mach_h
        cell_data["volume"] = vol_h
        cell_data["velocity"] = vel_mat

        for (k, arr) in pairs(extra_cell_scalars)
            cell_data[String(k)] = to_host(arr)
        end

        field_data = HDF5.create_group(root, "FieldData")
        field_data["Time"] = Float64[time]
    end

    return (
        filepath = String(filepath),
        n_points = topo.n_points,
        n_cells = topo.n_cells,
        n_faces = topo.n_faces,
        n_face_connectivity_ids = Int64(length(topo.face_connectivity)),
        n_polyhedron_to_face_ids = Int64(length(topo.poly_to_faces)),
    )
end

"""
    write_vtkhdf_polyhedra_parallel(filepath, ws, metrics, owned_x, owned_y, owned_z, state, eos, comm; time=0.0, extra_cell_scalars=NamedTuple()) -> NamedTuple

Collectively export a distributed multi-partition 3D clipped Voronoi polyhedral
mesh and cell-centered flow fields in VTK 9.3+/9.4+ VTKHDF `UnstructuredGrid`
format (`VTK_POLYHEDRON = 42`) using `HDF5.jl` backed by system parallel
`libhdf5` over `comm::MPI.Comm`.

Each MPI rank contributes one VTKHDF partition for its owned cells `1:ws.n_cells`,
writing its disjoint hyperslab in parallel into a single shared `.vtkhdf` file
directly readable by ParaView and PyVista.
"""
function write_vtkhdf_polyhedra_parallel(
    filepath::AbstractString,
    ws::PolyhedronWorkspace,
    metrics::PolyhedronMetrics,
    owned_x::AbstractVector{Float64},
    owned_y::AbstractVector{Float64},
    owned_z::AbstractVector{Float64},
    state::EulerState,
    eos::IdealGasEOS,
    comm::MPI.Comm;
    time::Float64 = 0.0,
    extra_cell_scalars::NamedTuple = NamedTuple(),
)
    HDF5.has_parallel() || error("Parallel HDF5 is required for write_vtkhdf_polyhedra_parallel.")
    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)

    n_owned = Int(ws.n_cells)
    ox_h = to_host(owned_x)[1:n_owned]
    oy_h = to_host(owned_y)[1:n_owned]
    oz_h = to_host(owned_z)[1:n_owned]
    topo = extract_polyhedron_vtk_topology(ws, metrics, ox_h, oy_h, oz_h)

    backend = KernelAbstractions.get_backend(state.rho)
    prim = PrimitiveState(backend, n_owned)
    if n_owned > 0
        conserved_to_primitive_kernel!(backend)(
            prim.rho, prim.u, prim.v, prim.w, prim.p, prim.T, prim.c,
            state.rho, state.rhou, state.rhov, state.rhow, state.rhoE,
            eos;
            ndrange = n_owned,
        )
        synchronize_backend(backend)
    end

    rho_h = to_host(prim.rho)
    u_h = to_host(prim.u)
    v_h = to_host(prim.v)
    w_h = to_host(prim.w)
    p_h = to_host(prim.p)
    T_h = to_host(prim.T)
    c_h = to_host(prim.c)
    vol_h = to_host(metrics.volume)

    vel_mat = Matrix{Float64}(undef, 3, n_owned)
    mach_h = Vector{Float64}(undef, n_owned)
    @inbounds for i in 1:n_owned
        vel_mat[1, i] = u_h[i]
        vel_mat[2, i] = v_h[i]
        vel_mat[3, i] = w_h[i]
        mach_h[i] = sqrt(u_h[i]^2 + v_h[i]^2 + w_h[i]^2) / max(c_h[i], 1.0e-30)
    end

    loc_counts = Int64[
        topo.n_points,
        topo.n_cells,
        Int64(length(topo.connectivity)),
        Int64(length(topo.offsets)),
        topo.n_faces,
        Int64(length(topo.face_connectivity)),
        Int64(length(topo.face_offsets)),
        Int64(length(topo.poly_to_faces)),
        Int64(length(topo.poly_offsets)),
    ]
    all_counts = reshape(MPI.Allgather(loc_counts, comm), 9, n_ranks)

    n_pts_arr = vec(all_counts[1, :])
    n_cells_arr = vec(all_counts[2, :])
    n_conn_arr = vec(all_counts[3, :])
    n_off_arr = vec(all_counts[4, :])
    n_faces_arr = vec(all_counts[5, :])
    n_fconn_arr = vec(all_counts[6, :])
    n_foff_arr = vec(all_counts[7, :])
    n_p2f_arr = vec(all_counts[8, :])
    n_poff_arr = vec(all_counts[9, :])

    off_pts = rank == 0 ? Int64(0) : sum(n_pts_arr[1:rank])
    off_cells = rank == 0 ? Int64(0) : sum(n_cells_arr[1:rank])
    off_conn = rank == 0 ? Int64(0) : sum(n_conn_arr[1:rank])
    off_off = rank == 0 ? Int64(0) : sum(n_off_arr[1:rank])
    off_fconn = rank == 0 ? Int64(0) : sum(n_fconn_arr[1:rank])
    off_foff = rank == 0 ? Int64(0) : sum(n_foff_arr[1:rank])
    off_p2f = rank == 0 ? Int64(0) : sum(n_p2f_arr[1:rank])
    off_poff = rank == 0 ? Int64(0) : sum(n_poff_arr[1:rank])

    tot_pts = sum(n_pts_arr)
    tot_cells = sum(n_cells_arr)
    tot_conn = sum(n_conn_arr)
    tot_off = sum(n_off_arr)
    tot_faces = sum(n_faces_arr)
    tot_fconn = sum(n_fconn_arr)
    tot_foff = sum(n_foff_arr)
    tot_p2f = sum(n_p2f_arr)
    tot_poff = sum(n_poff_arr)

    if rank == 0
        dir = dirname(abspath(filepath))
        isdir(dir) || mkpath(dir)
    end
    MPI.Barrier(comm)

    HDF5.h5open(filepath, "w", comm, MPI.Info()) do file
        root = HDF5.create_group(file, "VTKHDF")
        HDF5.attributes(root)["Version"] = Int64[2, 2]
        write_ascii_string_attr(root, "Type", "UnstructuredGrid")

        d_npts = HDF5.create_dataset(root, "NumberOfPoints", Int64, (n_ranks,))
        d_ncells = HDF5.create_dataset(root, "NumberOfCells", Int64, (n_ranks,))
        d_nconn = HDF5.create_dataset(root, "NumberOfConnectivityIds", Int64, (n_ranks,))
        d_nfaces = HDF5.create_dataset(root, "NumberOfFaces", Int64, (n_ranks,))
        d_nfconn = HDF5.create_dataset(root, "NumberOfFaceConnectivityIds", Int64, (n_ranks,))
        d_np2f = HDF5.create_dataset(root, "NumberOfPolyhedronToFaceIds", Int64, (n_ranks,))
        if rank == 0
            d_npts[:] = n_pts_arr
            d_ncells[:] = n_cells_arr
            d_nconn[:] = n_conn_arr
            d_nfaces[:] = n_faces_arr
            d_nfconn[:] = n_fconn_arr
            d_np2f[:] = n_p2f_arr
        end

        d_pts = HDF5.create_dataset(root, "Points", Float64, (3, tot_pts))
        d_types = HDF5.create_dataset(root, "Types", UInt8, (tot_cells,))
        d_conn = HDF5.create_dataset(root, "Connectivity", Int64, (tot_conn,))
        d_off = HDF5.create_dataset(root, "Offsets", Int64, (tot_off,))
        d_fconn = HDF5.create_dataset(root, "FaceConnectivity", Int64, (tot_fconn,))
        d_foff = HDF5.create_dataset(root, "FaceOffsets", Int64, (tot_foff,))
        d_p2f = HDF5.create_dataset(root, "PolyhedronToFaces", Int64, (tot_p2f,))
        d_poff = HDF5.create_dataset(root, "PolyhedronOffsets", Int64, (tot_poff,))

        if topo.n_points > 0
            d_pts[:, (off_pts + 1):(off_pts + topo.n_points)] = topo.points
        end
        if topo.n_cells > 0
            d_types[(off_cells + 1):(off_cells + topo.n_cells)] = topo.types
        end
        if !isempty(topo.connectivity)
            d_conn[(off_conn + 1):(off_conn + length(topo.connectivity))] = topo.connectivity
        end
        if !isempty(topo.offsets)
            d_off[(off_off + 1):(off_off + length(topo.offsets))] = topo.offsets
        end
        if !isempty(topo.face_connectivity)
            d_fconn[(off_fconn + 1):(off_fconn + length(topo.face_connectivity))] = topo.face_connectivity
        end
        if !isempty(topo.face_offsets)
            d_foff[(off_foff + 1):(off_foff + length(topo.face_offsets))] = topo.face_offsets
        end
        if !isempty(topo.poly_to_faces)
            d_p2f[(off_p2f + 1):(off_p2f + length(topo.poly_to_faces))] = topo.poly_to_faces
        end
        if !isempty(topo.poly_offsets)
            d_poff[(off_poff + 1):(off_poff + length(topo.poly_offsets))] = topo.poly_offsets
        end

        cell_data = HDF5.create_group(root, "CellData")
        d_rho = HDF5.create_dataset(cell_data, "rho", Float64, (tot_cells,))
        d_p = HDF5.create_dataset(cell_data, "pressure", Float64, (tot_cells,))
        d_T = HDF5.create_dataset(cell_data, "temperature", Float64, (tot_cells,))
        d_c = HDF5.create_dataset(cell_data, "sound_speed", Float64, (tot_cells,))
        d_mach = HDF5.create_dataset(cell_data, "mach", Float64, (tot_cells,))
        d_vol = HDF5.create_dataset(cell_data, "volume", Float64, (tot_cells,))
        d_vel = HDF5.create_dataset(cell_data, "velocity", Float64, (3, tot_cells))

        if n_owned > 0
            crng = (off_cells + 1):(off_cells + n_owned)
            d_rho[crng] = rho_h
            d_p[crng] = p_h
            d_T[crng] = T_h
            d_c[crng] = c_h
            d_mach[crng] = mach_h
            d_vol[crng] = vol_h
            d_vel[:, crng] = vel_mat
        end

        for (k, arr) in pairs(extra_cell_scalars)
            arr_h = to_host(arr)[1:n_owned]
            d_ext = HDF5.create_dataset(cell_data, String(k), Float64, (tot_cells,))
            if n_owned > 0
                d_ext[(off_cells + 1):(off_cells + n_owned)] = arr_h
            end
        end

        field_data = HDF5.create_group(root, "FieldData")
        d_time = HDF5.create_dataset(field_data, "Time", Float64, (1,))
        if rank == 0
            d_time[:] = Float64[time]
        end
    end

    MPI.Barrier(comm)
    return (
        filepath = String(filepath),
        n_points = tot_pts,
        n_cells = tot_cells,
        n_faces = tot_faces,
        n_ranks = Int64(n_ranks),
        n_face_connectivity_ids = tot_fconn,
        n_polyhedron_to_face_ids = tot_p2f,
    )
end

"""
    write_vtkhdf_polyhedra_parallel(filepath, mesh::DistributedVoronoiMesh, state, eos, domain; sdf=EmptySDF(), mirror_band=0.0, time=0.0, extra_cell_scalars=NamedTuple(), max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES)

Write a parallel multi-partition VTKHDF snapshot directly from a
`DistributedVoronoiMesh`. Reuses `mesh.ws` and `mesh.metrics` when present, or
reconstructs owned rank-local polyhedra on-the-fly and immediately frees the
temporary scratch buffers when `mesh` was built in compact streaming mode
(`keep_polyhedra = false`).
"""
function write_vtkhdf_polyhedra_parallel(
    filepath::AbstractString,
    mesh::DistributedVoronoiMesh,
    state::EulerState,
    eos::IdealGasEOS,
    domain::AbstractDomain;
    sdf::AbstractFluidSDF = EmptySDF(),
    mirror_band::Float64 = 0.0,
    time::Float64 = 0.0,
    extra_cell_scalars::NamedTuple = NamedTuple(),
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    comm = mesh.halo.comm
    if mesh.ws !== nothing && mesh.metrics !== nothing
        return write_vtkhdf_polyhedra_parallel(
            filepath, mesh.ws, mesh.metrics,
            mesh.gen_x, mesh.gen_y, mesh.gen_z,
            state, eos, comm;
            time = time,
            extra_cell_scalars = extra_cell_scalars,
        )
    end

    backend = KernelAbstractions.get_backend(mesh.gen_x)
    n_owned = Int(mesh.halo.n_owned)
    ws_tmp = PolyhedronWorkspace(backend, n_owned; max_planes = max_planes, max_vertices = max_vertices)
    metrics_tmp = PolyhedronMetrics(backend, n_owned; max_planes = max_planes)
    status_tmp = zeros_device(backend, Int32, n_owned)

    if n_owned > 0
        build_voronoi_cells!(
            ws_tmp, metrics_tmp, status_tmp,
            mesh.gen_x, mesh.gen_y, mesh.gen_z, domain;
            sdf = sdf,
            mirror_band = mirror_band,
        )
        Int(maximum(abs.(status_tmp))) == 0 || error("VTKHDF parallel polyhedron rebuild failed with non-zero status.")
    end
    free_device_array!(status_tmp)

    summary = write_vtkhdf_polyhedra_parallel(
        filepath, ws_tmp, metrics_tmp,
        mesh.gen_x, mesh.gen_y, mesh.gen_z,
        state, eos, comm;
        time = time,
        extra_cell_scalars = extra_cell_scalars,
    )
    free_polyhedron_scratch!(ws_tmp, metrics_tmp)
    return summary
end
