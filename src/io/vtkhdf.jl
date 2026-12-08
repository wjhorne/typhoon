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
