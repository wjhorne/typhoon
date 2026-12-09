"""
    DistributedHaloMap

Precomputed point-to-point MPI communication schedule synchronizing halo entries
`(n_owned+1):n_total` from owning peer ranks' `1:n_owned` arrays. All MPI calls
live strictly on the Julia side via `MPI.jl`.
"""
struct DistributedHaloMap{VI <: AbstractVector{Int32}}
    comm::MPI.Comm
    rank::Int32
    n_ranks::Int32
    n_owned::Int32
    n_halo::Int32
    n_total::Int32
    owned_global_offset::Int64
    global_n_cells::Int64
    global_ids::Vector{UInt64}
    send_ranks::Vector{Int32}
    send_counts::Vector{Int32}
    send_offsets::Vector{Int32}
    send_indices_host::Vector{Int32}
    send_indices_dev::VI
    recv_ranks::Vector{Int32}
    recv_counts::Vector{Int32}
    recv_offsets::Vector{Int32}
end

"""
    DistributedVoronoiMesh{WS, MT, FG, VF, HM}

Rank-local distributed 3D Voronoi tessellation built strictly for owned cells
`1:n_owned` against the combined `[owned; halo]` site cloud, paired with its
exact `FaceGraph` and `DistributedHaloMap`.
"""
struct DistributedVoronoiMesh{
    WS <: PolyhedronWorkspace,
    MT <: PolyhedronMetrics,
    FG <: FaceGraph,
    VF <: AbstractVector{Float64},
    HM <: DistributedHaloMap,
}
    ws::WS
    metrics::MT
    graph::FG
    gen_x::VF
    gen_y::VF
    gen_z::VF
    centroid_x::VF
    centroid_y::VF
    centroid_z::VF
    volume::VF
    face_dist::VF
    halo::HM
    halo_width::Float64
    expand_rounds::Int32
end

@kernel function gather_halo_send_kernel!(dst, @Const(src), @Const(indices))
    i = Int32(@index(Global))
    @inbounds dst[i] = src[indices[i]]
end

"""
    exchange_halo!(arr, halo::DistributedHaloMap)

Synchronize halo entries `(n_owned+1):n_total` of 1D array `arr` (CPU `Vector`
or GPU `CuVector`) from owning peer ranks using non-blocking Julia-side
`MPI.Isend` / `MPI.Irecv` / `MPI.Waitall`.
"""
function exchange_halo!(
    arr::AbstractVector{Float64},
    halo::DistributedHaloMap,
)
    n_ranks = Int(halo.n_ranks)
    (n_ranks <= 1 || (isempty(halo.send_ranks) && isempty(halo.recv_ranks))) && return arr

    n_owned = Int(halo.n_owned)
    n_halo = Int(halo.n_halo)
    n_total = Int(halo.n_total)
    length(arr) >= n_total || error("exchange_halo! array length ($(length(arr))) < n_total ($n_total).")

    backend = KernelAbstractions.get_backend(arr)
    total_send = length(halo.send_indices_host)

    send_host = if total_send == 0
        Float64[]
    elseif arr isa Vector{Float64}
        buf = Vector{Float64}(undef, total_send)
        @inbounds for i in 1:total_send
            buf[i] = arr[halo.send_indices_host[i]]
        end
        buf
    else
        send_dev = allocate_device(backend, Float64, total_send)
        gather_halo_send_kernel!(backend)(send_dev, arr, halo.send_indices_dev; ndrange = total_send)
        synchronize_backend(backend)
        to_host(send_dev)
    end

    recv_host = Vector{Float64}(undef, n_halo)
    reqs = MPI.Request[]

    for k in eachindex(halo.recv_ranks)
        cnt = Int(halo.recv_counts[k])
        cnt == 0 && continue
        off = Int(halo.recv_offsets[k])
        src_rank = Int(halo.recv_ranks[k])
        push!(reqs, MPI.Irecv!(view(recv_host, (off + 1):(off + cnt)), halo.comm; source = src_rank, tag = 701))
    end

    for k in eachindex(halo.send_ranks)
        cnt = Int(halo.send_counts[k])
        cnt == 0 && continue
        off = Int(halo.send_offsets[k])
        dst_rank = Int(halo.send_ranks[k])
        push!(reqs, MPI.Isend(view(send_host, (off + 1):(off + cnt)), halo.comm; dest = dst_rank, tag = 701))
    end

    if !isempty(reqs)
        MPI.Waitall(reqs)
    end

    if n_halo > 0
        copyto!(view(arr, (n_owned + 1):n_total), recv_host)
    end
    return arr
end

"""
    exchange_state_halo!(state::EulerState, halo::DistributedHaloMap)

Synchronize all five conserved `EulerState` fields across MPI halo slots.
"""
function exchange_state_halo!(state::EulerState, halo::DistributedHaloMap)
    exchange_halo!(state.rho, halo)
    exchange_halo!(state.rhou, halo)
    exchange_halo!(state.rhov, halo)
    exchange_halo!(state.rhow, halo)
    exchange_halo!(state.rhoE, halo)
    return state
end

"""
    exchange_primitive_halo!(prim::PrimitiveState, halo::DistributedHaloMap)

Synchronize all decoded `PrimitiveState` fields across MPI halo slots.
"""
function exchange_primitive_halo!(prim::PrimitiveState, halo::DistributedHaloMap)
    exchange_halo!(prim.rho, halo)
    exchange_halo!(prim.u, halo)
    exchange_halo!(prim.v, halo)
    exchange_halo!(prim.w, halo)
    exchange_halo!(prim.p, halo)
    exchange_halo!(prim.T, halo)
    exchange_halo!(prim.c, halo)
    return prim
end

"""
    exchange_gradient_halo!(grads::PrimitiveGradients, halo::DistributedHaloMap)

Synchronize all 18 WLSQ gradient components across MPI halo slots.
"""
function exchange_gradient_halo!(grads::PrimitiveGradients, halo::DistributedHaloMap)
    exchange_halo!(grads.drho_dx, halo); exchange_halo!(grads.drho_dy, halo); exchange_halo!(grads.drho_dz, halo)
    exchange_halo!(grads.du_dx, halo);   exchange_halo!(grads.du_dy, halo);   exchange_halo!(grads.du_dz, halo)
    exchange_halo!(grads.dv_dx, halo);   exchange_halo!(grads.dv_dy, halo);   exchange_halo!(grads.dv_dz, halo)
    exchange_halo!(grads.dw_dx, halo);   exchange_halo!(grads.dw_dy, halo);   exchange_halo!(grads.dw_dz, halo)
    exchange_halo!(grads.dp_dx, halo);   exchange_halo!(grads.dp_dy, halo);   exchange_halo!(grads.dp_dz, halo)
    exchange_halo!(grads.dT_dx, halo);   exchange_halo!(grads.dT_dy, halo);   exchange_halo!(grads.dT_dz, halo)
    return grads
end

"""
    exchange_limiter_halo!(lims::PrimitiveLimiters, halo::DistributedHaloMap)

Synchronize all five slope-limiter fields across MPI halo slots.
"""
function exchange_limiter_halo!(lims::PrimitiveLimiters, halo::DistributedHaloMap)
    exchange_halo!(lims.rho, halo)
    exchange_halo!(lims.u, halo)
    exchange_halo!(lims.v, halo)
    exchange_halo!(lims.w, halo)
    exchange_halo!(lims.p, halo)
    return lims
end

@inline function axis_point_to_box_dist(
    coord::Float64,
    lo::Float64,
    hi::Float64,
    dom_lo::Float64,
    dom_hi::Float64,
    is_periodic::Bool,
)
    d = if coord < lo
        lo - coord
    elseif coord > hi
        coord - hi
    else
        0.0
    end
    if !is_periodic
        return d
    end
    L = dom_hi - dom_lo
    for shift in (-L, L)
        c_s = coord + shift
        ds = if c_s < lo
            lo - c_s
        elseif c_s > hi
            c_s - hi
        else
            0.0
        end
        if ds < d
            d = ds
        end
    end
    return d
end

"""
    partition_generators_morton(gen_x, gen_y, gen_z, domain, comm; global_ids=nothing) -> NamedTuple

Partition a global generator cloud across MPI ranks in `comm` using a 3D Morton
space-filling curve, returning this rank's balanced owned slice
`(x, y, z, global_ids, perm, owned_offset, global_n_cells)`.
"""
function partition_generators_morton(
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    domain::AbstractDomain,
    comm::MPI.Comm;
    global_ids::Union{Nothing, AbstractVector{UInt64}} = nothing,
)
    gx_h = to_host(gen_x)
    gy_h = to_host(gen_y)
    gz_h = to_host(gen_z)
    n_global = length(gx_h)
    gids_h = global_ids === nothing ? UInt64.(1:n_global) : Vector{UInt64}(global_ids)

    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)

    if n_global == 0
        return (
            x = Float64[],
            y = Float64[],
            z = Float64[],
            global_ids = UInt64[],
            perm = Int[],
            owned_offset = Int64(0),
            global_n_cells = Int64(0),
        )
    end

    xmin = is_unbounded_x(domain) ? minimum(gx_h) : domain.xmin
    xmax = is_unbounded_x(domain) ? maximum(gx_h) : domain.xmax
    ymin = is_unbounded_y(domain) ? minimum(gy_h) : domain.ymin
    ymax = is_unbounded_y(domain) ? maximum(gy_h) : domain.ymax
    zmin = is_unbounded_z(domain) ? minimum(gz_h) : domain.zmin
    zmax = is_unbounded_z(domain) ? maximum(gz_h) : domain.zmax
    if xmax <= xmin; xmax = xmin + 1.0; end
    if ymax <= ymin; ymax = ymin + 1.0; end
    if zmax <= zmin; zmax = zmin + 1.0; end

    keys = Vector{UInt64}(undef, n_global)
    compute_morton_keys_bounds!(keys, gx_h, gy_h, gz_h, xmin, xmax, ymin, ymax, zmin, zmax)

    perm = sortperm(1:n_global; by = i -> (keys[i], gids_h[i]))
    base = div(n_global, n_ranks)
    rem = mod(n_global, n_ranks)
    n_owned = base + (rank < rem ? 1 : 0)
    owned_offset = Int64(rank * base + min(rank, rem))

    slice_idx = (Int(owned_offset) + 1):(Int(owned_offset) + n_owned)
    owned_perm = perm[slice_idx]
    return (
        x = gx_h[owned_perm],
        y = gy_h[owned_perm],
        z = gz_h[owned_perm],
        global_ids = gids_h[owned_perm],
        perm = owned_perm,
        owned_offset = owned_offset,
        global_n_cells = Int64(n_global),
    )
end

function build_distributed_voronoi_halo_exchange(
    owned_x::Vector{Float64},
    owned_y::Vector{Float64},
    owned_z::Vector{Float64},
    owned_gids::Vector{UInt64},
    domain::AbstractDomain,
    comm::MPI.Comm,
    halo_width::Float64,
)
    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)
    n_owned = length(owned_x)

    if n_owned > 0
        my_bbox = Float64[
            minimum(owned_x), maximum(owned_x),
            minimum(owned_y), maximum(owned_y),
            minimum(owned_z), maximum(owned_z),
        ]
    else
        my_bbox = Float64[Inf, -Inf, Inf, -Inf, Inf, -Inf]
    end
    all_bboxes_flat = MPI.Allgather(my_bbox, comm)
    all_bboxes = reshape(all_bboxes_flat, 6, n_ranks)

    send_lists = [Int32[] for _ in 1:n_ranks]
    w2 = halo_width * halo_width
    for peer in 0:(n_ranks - 1)
        peer == rank && continue
        bx0 = all_bboxes[1, peer + 1]
        bx1 = all_bboxes[2, peer + 1]
        by0 = all_bboxes[3, peer + 1]
        by1 = all_bboxes[4, peer + 1]
        bz0 = all_bboxes[5, peer + 1]
        bz1 = all_bboxes[6, peer + 1]
        isfinite(bx0) || continue
        lst = send_lists[peer + 1]
        @inbounds for i in 1:n_owned
            dx = axis_point_to_box_dist(owned_x[i], bx0, bx1, domain.xmin, domain.xmax, domain.periodic_x)
            if dx > halo_width
                continue
            end
            dy = axis_point_to_box_dist(owned_y[i], by0, by1, domain.ymin, domain.ymax, domain.periodic_y)
            if dy > halo_width
                continue
            end
            dz = axis_point_to_box_dist(owned_z[i], bz0, bz1, domain.zmin, domain.zmax, domain.periodic_z)
            if dx * dx + dy * dy + dz * dz <= w2
                push!(lst, Int32(i))
            end
        end
    end

    send_counts_all = Int32[length(send_lists[p]) for p in 1:n_ranks]
    recv_counts_all = MPI.Alltoall(MPI.UBuffer(send_counts_all, 1), comm)

    send_ranks = Int32[]
    send_counts = Int32[]
    send_offsets = Int32[]
    send_indices_host = Int32[]
    s_off = Int32(0)
    for peer in 0:(n_ranks - 1)
        cnt = send_counts_all[peer + 1]
        cnt == Int32(0) && continue
        push!(send_ranks, Int32(peer))
        push!(send_counts, cnt)
        push!(send_offsets, s_off)
        append!(send_indices_host, send_lists[peer + 1])
        s_off += cnt
    end

    recv_ranks = Int32[]
    recv_counts = Int32[]
    recv_offsets = Int32[]
    r_off = Int32(0)
    for peer in 0:(n_ranks - 1)
        cnt = recv_counts_all[peer + 1]
        cnt == Int32(0) && continue
        push!(recv_ranks, Int32(peer))
        push!(recv_counts, cnt)
        push!(recv_offsets, r_off)
        r_off += cnt
    end

    n_halo = Int(r_off)
    total_send = length(send_indices_host)

    send_x = Vector{Float64}(undef, total_send)
    send_y = Vector{Float64}(undef, total_send)
    send_z = Vector{Float64}(undef, total_send)
    send_g = Vector{UInt64}(undef, total_send)
    @inbounds for i in 1:total_send
        idx = send_indices_host[i]
        send_x[i] = owned_x[idx]
        send_y[i] = owned_y[idx]
        send_z[i] = owned_z[idx]
        send_g[i] = owned_gids[idx]
    end

    halo_x = Vector{Float64}(undef, n_halo)
    halo_y = Vector{Float64}(undef, n_halo)
    halo_z = Vector{Float64}(undef, n_halo)
    halo_g = Vector{UInt64}(undef, n_halo)

    reqs = MPI.Request[]
    for k in eachindex(recv_ranks)
        cnt = Int(recv_counts[k])
        off = Int(recv_offsets[k])
        src = Int(recv_ranks[k])
        rng = (off + 1):(off + cnt)
        push!(reqs, MPI.Irecv!(view(halo_x, rng), comm; source = src, tag = 711))
        push!(reqs, MPI.Irecv!(view(halo_y, rng), comm; source = src, tag = 712))
        push!(reqs, MPI.Irecv!(view(halo_z, rng), comm; source = src, tag = 713))
        push!(reqs, MPI.Irecv!(view(halo_g, rng), comm; source = src, tag = 714))
    end
    for k in eachindex(send_ranks)
        cnt = Int(send_counts[k])
        off = Int(send_offsets[k])
        dst = Int(send_ranks[k])
        rng = (off + 1):(off + cnt)
        push!(reqs, MPI.Isend(view(send_x, rng), comm; dest = dst, tag = 711))
        push!(reqs, MPI.Isend(view(send_y, rng), comm; dest = dst, tag = 712))
        push!(reqs, MPI.Isend(view(send_z, rng), comm; dest = dst, tag = 713))
        push!(reqs, MPI.Isend(view(send_g, rng), comm; dest = dst, tag = 714))
    end
    if !isempty(reqs)
        MPI.Waitall(reqs)
    end

    return (
        halo_x = halo_x,
        halo_y = halo_y,
        halo_z = halo_z,
        halo_gids = halo_g,
        send_ranks = send_ranks,
        send_counts = send_counts,
        send_offsets = send_offsets,
        send_indices_host = send_indices_host,
        recv_ranks = recv_ranks,
        recv_counts = recv_counts,
        recv_offsets = recv_offsets,
    )
end

"""
    build_distributed_voronoi(backend, owned_x, owned_y, owned_z, owned_gids, domain, comm; sdf=EmptySDF(), mirror_band=0.0, initial_halo_width=0.0, max_expand_rounds=6, target_per_cell=4.0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> DistributedVoronoiMesh

Build an exact distributed 3D clipped Voronoi tessellation on `backend`
(`CPU()` or `CUDABackend()`) across `comm`.

Uses multi-phase security-radius halo expansion (`2 * R_max <= halo_width`) so
every owned cell `1:n_owned` receives an identical Voronoi polyhedron, volume,
face area, and neighbor connectivity to a single-rank run to machine precision
(`< 1e-13`). All MPI communication runs strictly on the Julia side via `MPI.jl`.
"""
function build_distributed_voronoi(
    backend,
    owned_x::AbstractVector{Float64},
    owned_y::AbstractVector{Float64},
    owned_z::AbstractVector{Float64},
    owned_gids::AbstractVector{UInt64},
    domain::AbstractDomain,
    comm::MPI.Comm;
    sdf::AbstractFluidSDF = EmptySDF(),
    mirror_band::Float64 = 0.0,
    initial_halo_width::Float64 = 0.0,
    max_expand_rounds::Integer = 6,
    target_per_cell::Float64 = 4.0,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    ox_h = to_host(owned_x)
    oy_h = to_host(owned_y)
    oz_h = to_host(owned_z)
    og_h = Vector{UInt64}(owned_gids)

    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)
    n_owned = length(ox_h)
    global_n_cells = Int64(MPI.Allreduce(Int64(n_owned), MPI.SUM, comm))
    all_counts = MPI.Allgather(Int64(n_owned), comm)
    owned_offset = rank == 0 ? Int64(0) : sum(all_counts[1:rank])

    h_est = if !has_unbounded_axis(domain) && global_n_cells > 0
        cbrt(domain_volume(domain) / Float64(global_n_cells))
    else
        loc_min_x = n_owned > 0 ? minimum(ox_h) : Inf
        loc_max_x = n_owned > 0 ? maximum(ox_h) : -Inf
        loc_min_y = n_owned > 0 ? minimum(oy_h) : Inf
        loc_max_y = n_owned > 0 ? maximum(oy_h) : -Inf
        loc_min_z = n_owned > 0 ? minimum(oz_h) : Inf
        loc_max_z = n_owned > 0 ? maximum(oz_h) : -Inf
        lx = is_unbounded_x(domain) ? max(MPI.Allreduce(loc_max_x, MPI.MAX, comm) - MPI.Allreduce(loc_min_x, MPI.MIN, comm), 1.0e-3) : (domain.xmax - domain.xmin)
        ly = is_unbounded_y(domain) ? max(MPI.Allreduce(loc_max_y, MPI.MAX, comm) - MPI.Allreduce(loc_min_y, MPI.MIN, comm), 1.0e-3) : (domain.ymax - domain.ymin)
        lz = is_unbounded_z(domain) ? max(MPI.Allreduce(loc_max_z, MPI.MAX, comm) - MPI.Allreduce(loc_min_z, MPI.MIN, comm), 1.0e-3) : (domain.zmax - domain.zmin)
        cbrt((lx * ly * lz) / Float64(max(global_n_cells, 1)))
    end

    eff_band = count_curved_components(sdf) > Int32(0) ? (mirror_band > 0.0 ? mirror_band : 3.0 * h_est) : 0.0
    halo_width = initial_halo_width > 0.0 ? initial_halo_width : max(4.0 * h_est, 2.5 * eff_band)

    ws = PolyhedronWorkspace(backend, n_owned; max_planes = max_planes, max_vertices = max_vertices)
    metrics = PolyhedronMetrics(backend, n_owned; max_planes = max_planes)
    status = zeros_device(backend, Int32, n_owned)

    local exch
    local all_x_dev, all_y_dev, all_z_dev
    rounds_done = Int32(0)

    for r in 1:Int(max_expand_rounds)
        rounds_done = Int32(r)
        if n_ranks == 1
            exch = (
                halo_x = Float64[],
                halo_y = Float64[],
                halo_z = Float64[],
                halo_gids = UInt64[],
                send_ranks = Int32[],
                send_counts = Int32[],
                send_offsets = Int32[],
                send_indices_host = Int32[],
                recv_ranks = Int32[],
                recv_counts = Int32[],
                recv_offsets = Int32[],
            )
        else
            exch = build_distributed_voronoi_halo_exchange(
                ox_h, oy_h, oz_h, og_h, domain, comm, halo_width,
            )
        end

        all_x_h = vcat(ox_h, exch.halo_x)
        all_y_h = vcat(oy_h, exch.halo_y)
        all_z_h = vcat(oz_h, exch.halo_z)
        all_x_dev = to_device(backend, all_x_h)
        all_y_dev = to_device(backend, all_y_h)
        all_z_dev = to_device(backend, all_z_h)

        if n_owned > 0
            build_voronoi_cells!(
                ws, metrics, status,
                all_x_dev, all_y_dev, all_z_dev, domain;
                sdf = sdf,
                mirror_band = eff_band,
                target_per_cell = target_per_cell,
            )
            Int(maximum(abs.(status))) == 0 || error("Distributed Voronoi construction reported non-zero status on rank $rank.")
        end

        n_ranks == 1 && break

        loc_rmax = n_owned > 0 ? sqrt(max(Float64(maximum(metrics.max_radius_sq)), 0.0)) : 0.0
        loc_req = 2.0 * loc_rmax + 2.0 * eff_band
        glob_req = Float64(MPI.Allreduce(loc_req, MPI.MAX, comm))
        if glob_req <= halo_width * (1.0 - 1.0e-6)
            break
        end
        halo_width = max(2.0 * halo_width, 1.25 * glob_req)
    end

    graph = extract_face_graph(ws, metrics)
    n_faces = Int(graph.n_faces)
    face_dist = zeros_device(backend, Float64, n_faces)
    if n_faces > 0
        compute_static_face_dist_kernel!(backend)(
            face_dist,
            graph.face_owner,
            graph.face_owner_plane,
            graph.face_tag,
            ws.plane_d;
            ndrange = n_faces,
        )
    end

    n_halo = length(exch.halo_x)
    n_total = n_owned + n_halo
    send_idx_dev = to_device(backend, exch.send_indices_host)

    halo = DistributedHaloMap{typeof(send_idx_dev)}(
        comm,
        Int32(rank),
        Int32(n_ranks),
        Int32(n_owned),
        Int32(n_halo),
        Int32(n_total),
        owned_offset,
        global_n_cells,
        vcat(og_h, exch.halo_gids),
        exch.send_ranks,
        exch.send_counts,
        exch.send_offsets,
        exch.send_indices_host,
        send_idx_dev,
        exch.recv_ranks,
        exch.recv_counts,
        exch.recv_offsets,
    )

    cx = zeros_device(backend, Float64, n_total)
    cy = zeros_device(backend, Float64, n_total)
    cz = zeros_device(backend, Float64, n_total)
    vol = zeros_device(backend, Float64, n_total)
    if n_owned > 0
        copyto!(view(cx, 1:n_owned), metrics.centroid_x)
        copyto!(view(cy, 1:n_owned), metrics.centroid_y)
        copyto!(view(cz, 1:n_owned), metrics.centroid_z)
        copyto!(view(vol, 1:n_owned), metrics.volume)
    end
    exchange_halo!(cx, halo)
    exchange_halo!(cy, halo)
    exchange_halo!(cz, halo)
    exchange_halo!(vol, halo)

    return DistributedVoronoiMesh(
        ws, metrics, graph,
        all_x_dev, all_y_dev, all_z_dev,
        cx, cy, cz, vol, face_dist,
        halo, halo_width, rounds_done,
    )
end

"""
    compute_distributed_conserved_totals(state::EulerState, volume, n_owned, comm) -> NamedTuple

Compute exact global integrated mass, momentum, and total energy summed over
owned cells `1:n_owned` across all MPI ranks in `comm`.
"""
function compute_distributed_conserved_totals(
    state::EulerState,
    volume::AbstractVector{Float64},
    n_owned::Integer,
    comm::MPI.Comm,
)
    no = Int(n_owned)
    loc = if no > 0
        v = view(volume, 1:no)
        Float64[
            Float64(sum(v .* view(state.rho, 1:no))),
            Float64(sum(v .* view(state.rhou, 1:no))),
            Float64(sum(v .* view(state.rhov, 1:no))),
            Float64(sum(v .* view(state.rhow, 1:no))),
            Float64(sum(v .* view(state.rhoE, 1:no))),
        ]
    else
        zeros(Float64, 5)
    end
    glob = MPI.Allreduce(loc, MPI.SUM, comm)
    return (
        mass = glob[1],
        mom_x = glob[2],
        mom_y = glob[3],
        mom_z = glob[4],
        energy = glob[5],
    )
end

"""
    advance_distributed_explicit_fv_step!(state_next, state, mesh, dt, config; workspace=nothing, face_wn=nothing, vol_start=nothing, vol_end=nothing, t=0.0, wmles_filter=nothing) -> ExplicitFVWorkspace

Execute a strictly conservative distributed moving-frame explicit FV step on
`mesh::DistributedVoronoiMesh` across MPI ranks (`state` and `state_next` have
length `n_total = n_owned + n_halo`).

Exchanges primitive, gradient, limiter, and eddy-viscosity halos so every
cross-rank interface face evaluates skew-symmetric fluxes identically to a
single-rank simulation to machine precision (`< 1e-13`).
"""
function advance_distributed_explicit_fv_step!(
    state_next::EulerState,
    state::EulerState,
    mesh::DistributedVoronoiMesh,
    dt::Float64,
    config::ExplicitFVConfig;
    workspace::Union{Nothing, ExplicitFVWorkspace} = nothing,
    face_wn::Union{Nothing, AbstractVector{Float64}} = nothing,
    vol_start::Union{Nothing, AbstractVector{Float64}} = nothing,
    vol_end::Union{Nothing, AbstractVector{Float64}} = nothing,
    t::Float64 = 0.0,
    wmles_filter::Union{Nothing, WMLESFilterState} = nothing,
)
    halo = mesh.halo
    graph = mesh.graph
    n_owned = Int(halo.n_owned)
    n_total = Int(halo.n_total)
    n_faces = Int(graph.n_faces)
    backend = KernelAbstractions.get_backend(state.rho)

    ws = workspace === nothing ? ExplicitFVWorkspace(backend, n_total, n_faces) : workspace
    ensure_explicit_workspace!(ws, n_total, n_faces)

    wn_arr = face_wn === nothing ? zeros_device(backend, Float64, max(n_faces, 1)) : face_wn
    vs_arr = vol_start === nothing ? mesh.volume : vol_start
    ve_arr = vol_end === nothing ? mesh.volume : vol_end

    if n_owned > 0
        conserved_to_primitive_kernel!(backend)(
            ws.prim.rho, ws.prim.u, ws.prim.v, ws.prim.w, ws.prim.p, ws.prim.T, ws.prim.c,
            state.rho, state.rhou, state.rhov, state.rhow, state.rhoE,
            config.eos;
            ndrange = n_owned,
        )
    end
    exchange_primitive_halo!(ws.prim, halo)

    has_turb = is_turbulence_active(config.turbulence)
    need_grads = !(config.limiter isa FirstOrderLimiter) || (config.eos.mu > 0.0) || has_turb
    if need_grads
        if n_owned > 0
            compute_wlsq_gradients!(
                ws.grads,
                ws.prim,
                graph,
                mesh.gen_x, mesh.gen_y, mesh.gen_z,
                mesh.centroid_x, mesh.centroid_y, mesh.centroid_z,
                mesh.face_dist,
            )
        end
        exchange_gradient_halo!(ws.grads, halo)
    end

    if has_turb
        if n_owned > 0
            compute_wale_eddy_viscosity_kernel!(backend)(
                ws.mu_t,
                ws.prim.rho,
                mesh.volume,
                ws.grads.du_dx, ws.grads.du_dy, ws.grads.du_dz,
                ws.grads.dv_dx, ws.grads.dv_dy, ws.grads.dv_dz,
                ws.grads.dw_dx, ws.grads.dw_dy, ws.grads.dw_dz,
                config.turbulence;
                ndrange = n_owned,
            )
        end
        exchange_halo!(ws.mu_t, halo)
    else
        fill!(ws.mu_t, 0.0)
    end

    if config.limiter isa FirstOrderLimiter
        fill!(ws.lims.rho, 0.0)
        fill!(ws.lims.u, 0.0)
        fill!(ws.lims.v, 0.0)
        fill!(ws.lims.w, 0.0)
        fill!(ws.lims.p, 0.0)
    else
        if n_owned > 0
            compute_slope_limiters!(
                ws.lims,
                ws.prim,
                ws.grads,
                graph,
                mesh.volume,
                mesh.gen_x, mesh.gen_y, mesh.gen_z,
                mesh.centroid_x, mesh.centroid_y, mesh.centroid_z,
                mesh.face_dist,
                config.limiter,
            )
        end
        exchange_limiter_halo!(ws.lims, halo)
    end

    use_filt = (wmles_filter !== nothing) && wmles_filter.initialized && (length(wmles_filter.rho) >= n_total)
    filt_rho = use_filt ? wmles_filter.rho : ws.prim.rho
    filt_u = use_filt ? wmles_filter.u : ws.prim.u
    filt_v = use_filt ? wmles_filter.v : ws.prim.v
    filt_w = use_filt ? wmles_filter.w : ws.prim.w
    filt_T = use_filt ? wmles_filter.T : ws.prim.T

    if n_faces > 0
        compute_explicit_face_fluxes_kernel!(backend)(
            ws.flux_rho, ws.flux_rhou, ws.flux_rhov, ws.flux_rhow, ws.flux_rhoE, ws.face_p_fast,
            ws.prim.rho, ws.prim.u, ws.prim.v, ws.prim.w, ws.prim.p, ws.prim.T,
            ws.grads.drho_dx, ws.grads.drho_dy, ws.grads.drho_dz,
            ws.grads.du_dx, ws.grads.du_dy, ws.grads.du_dz,
            ws.grads.dv_dx, ws.grads.dv_dy, ws.grads.dv_dz,
            ws.grads.dw_dx, ws.grads.dw_dy, ws.grads.dw_dz,
            ws.grads.dp_dx, ws.grads.dp_dy, ws.grads.dp_dz,
            ws.grads.dT_dx, ws.grads.dT_dy, ws.grads.dT_dz,
            ws.lims.rho, ws.lims.u, ws.lims.v, ws.lims.w, ws.lims.p,
            mesh.gen_x, mesh.gen_y, mesh.gen_z,
            mesh.centroid_x, mesh.centroid_y, mesh.centroid_z,
            graph.face_owner, graph.face_neighbor, graph.face_tag,
            graph.face_area, graph.face_nx, graph.face_ny, graph.face_nz,
            graph.face_cx, graph.face_cy, graph.face_cz,
            wn_arr, mesh.face_dist,
            ws.mu_t,
            filt_rho, filt_u, filt_v, filt_w, filt_T,
            config.eos, config.ma_limit, config.open_bc, config.wall_bc,
            has_turb, turbulence_prandtl(config.turbulence), t;
            ndrange = n_faces,
        )
    end

    if n_owned > 0
        apply_fv_update_kernel!(backend)(
            state_next.rho, state_next.rhou, state_next.rhov, state_next.rhow, state_next.rhoE,
            state.rho, state.rhou, state.rhov, state.rhow, state.rhoE,
            vs_arr, ve_arr,
            graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
            ws.flux_rho, ws.flux_rhou, ws.flux_rhov, ws.flux_rhow, ws.flux_rhoE,
            dt;
            ndrange = n_owned,
        )
    end
    exchange_state_halo!(state_next, halo)
    return ws
end

"""
    advance_distributed_imex_step!(state_next, state, mesh, dt, config; workspace=nothing, face_wn=nothing, vol_start=nothing, vol_end=nothing, t=0.0, wmles_filter=nothing) -> IMEXStepResult

Execute a unified face-blended distributed IMEX Helmholtz step across MPI ranks
using `solve_distributed_pcg!`. Produces identical solutions to single-rank
`advance_imex_step!` to `< 1e-12` while preserving machine-precision global
conservation across all ranks.
"""
function advance_distributed_imex_step!(
    state_next::EulerState,
    state::EulerState,
    mesh::DistributedVoronoiMesh,
    dt::Float64,
    config::IMEXConfig;
    workspace::Union{Nothing, IMEXWorkspace} = nothing,
    face_wn::Union{Nothing, AbstractVector{Float64}} = nothing,
    vol_start::Union{Nothing, AbstractVector{Float64}} = nothing,
    vol_end::Union{Nothing, AbstractVector{Float64}} = nothing,
    t::Float64 = 0.0,
    wmles_filter::Union{Nothing, WMLESFilterState} = nothing,
)
    halo = mesh.halo
    comm = halo.comm
    graph = mesh.graph
    n_owned = Int(halo.n_owned)
    n_total = Int(halo.n_total)
    n_faces = Int(graph.n_faces)
    backend = KernelAbstractions.get_backend(state.rho)

    ws = workspace === nothing ? IMEXWorkspace(backend, n_total, n_faces) : workspace
    ensure_imex_workspace!(ws, n_total, n_faces)

    wn_arr = face_wn === nothing ? zeros_device(backend, Float64, max(n_faces, 1)) : face_wn
    vs_arr = vol_start === nothing ? mesh.volume : vol_start
    ve_arr = vol_end === nothing ? mesh.volume : vol_end

    advance_distributed_explicit_fv_step!(
        ws.state_star, state, mesh, dt, config.fv;
        workspace = ws.fv_ws, face_wn = wn_arr, vol_start = vs_arr, vol_end = ve_arr,
        t = t, wmles_filter = wmles_filter,
    )

    if (config.fv.limiter isa FirstOrderLimiter) && (config.fv.eos.mu <= 0.0) && !is_turbulence_active(config.fv.turbulence)
        if n_owned > 0
            compute_wlsq_gradients!(
                ws.fv_ws.grads,
                ws.fv_ws.prim,
                graph,
                mesh.gen_x, mesh.gen_y, mesh.gen_z,
                mesh.centroid_x, mesh.centroid_y, mesh.centroid_z,
                mesh.face_dist,
            )
        end
        exchange_gradient_halo!(ws.fv_ws.grads, halo)
    end

    if n_owned > 0
        compute_compressive_ducros_kernel!(backend)(
            ws.phi_duc,
            ws.fv_ws.grads.du_dx, ws.fv_ws.grads.du_dy, ws.fv_ws.grads.du_dz,
            ws.fv_ws.grads.dv_dx, ws.fv_ws.grads.dv_dy, ws.fv_ws.grads.dv_dz,
            ws.fv_ws.grads.dw_dx, ws.fv_ws.grads.dw_dy, ws.fv_ws.grads.dw_dz,
            config.eps_omega * config.eps_omega;
            ndrange = n_owned,
        )
    end
    exchange_halo!(ws.phi_duc, halo)

    if n_faces > 0
        compute_raw_imex_face_sensors_kernel!(backend)(
            ws.face_cfl_a,
            ws.theta_stiff,
            ws.psi_shock,
            ws.face_active_mask,
            ws.fv_ws.prim.rho,
            ws.fv_ws.prim.u,
            ws.fv_ws.prim.v,
            ws.fv_ws.prim.w,
            ws.fv_ws.prim.p,
            ws.fv_ws.prim.c,
            ws.phi_duc,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            graph.face_cx,
            graph.face_cy,
            graph.face_cz,
            wn_arr,
            mesh.face_dist,
            config.fv.eos,
            config.fv.open_bc,
            config.fv.wall_bc,
            dt,
            t,
            config.cfl_stiff_lo,
            config.cfl_stiff_hi,
            config.sigma_p_lo,
            config.sigma_p_hi;
            ndrange = n_faces,
        )
        for _ in 1:Int(config.shock_dilation_rings)
            if n_owned > 0
                reduce_cell_max_psi_kernel!(backend)(
                    ws.cell_psi_max,
                    ws.psi_shock,
                    graph.cell_face_offsets,
                    graph.cell_face_ids;
                    ndrange = n_owned,
                )
            end
            exchange_halo!(ws.cell_psi_max, halo)
            dilate_face_psi_kernel!(backend)(
                ws.psi_shock,
                ws.cell_psi_max,
                graph.face_owner,
                graph.face_neighbor,
                graph.face_tag;
                ndrange = n_faces,
            )
        end
        finalize_imex_theta_kernel!(backend)(
            ws.theta,
            ws.theta_stiff,
            ws.psi_shock;
            ndrange = n_faces,
        )
        damp_implicit_wall_acoustic_flux_kernel!(backend)(
            ws.fv_ws.flux_rhou,
            ws.fv_ws.flux_rhov,
            ws.fv_ws.flux_rhow,
            ws.fv_ws.flux_rhoE,
            ws.fv_ws.face_p_fast,
            ws.fv_ws.prim.p,
            ws.theta,
            graph.face_owner,
            graph.face_tag,
            graph.face_area,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            wn_arr,
            config.fv.wall_bc;
            ndrange = n_faces,
        )
    end

    if n_owned > 0
        apply_fv_update_kernel!(backend)(
            ws.state_star.rho, ws.state_star.rhou, ws.state_star.rhov, ws.state_star.rhow, ws.state_star.rhoE,
            state.rho, state.rhou, state.rhov, state.rhow, state.rhoE,
            vs_arr, ve_arr,
            graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
            ws.fv_ws.flux_rho, ws.fv_ws.flux_rhou, ws.fv_ws.flux_rhov, ws.fv_ws.flux_rhow, ws.fv_ws.flux_rhoE,
            dt;
            ndrange = n_owned,
        )
        conserved_to_primitive_kernel!(backend)(
            ws.prim_star.rho, ws.prim_star.u, ws.prim_star.v, ws.prim_star.w,
            ws.prim_star.p, ws.prim_star.T, ws.prim_star.c,
            ws.state_star.rho, ws.state_star.rhou, ws.state_star.rhov, ws.state_star.rhow, ws.state_star.rhoE,
            config.fv.eos;
            ndrange = n_owned,
        )
    end
    exchange_state_halo!(ws.state_star, halo)
    exchange_primitive_halo!(ws.prim_star, halo)

    if n_faces > 0
        assemble_imex_face_terms_kernel!(backend)(
            ws.face_h_tilde,
            ws.face_u_tilde,
            ws.face_v_tilde,
            ws.face_w_tilde,
            ws.face_H_tilde,
            ws.face_dm_star,
            ws.face_weight,
            ws.theta,
            ws.fv_ws.prim.rho,
            ws.fv_ws.prim.p,
            ws.prim_star.rho,
            ws.state_star.rhou,
            ws.state_star.rhov,
            ws.state_star.rhow,
            ws.prim_star.u,
            ws.prim_star.v,
            ws.prim_star.w,
            ws.prim_star.p,
            ws.prim_star.c,
            ws.fv_ws.flux_rho,
            ws.fv_ws.face_p_fast,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            graph.face_area,
            graph.face_nx,
            graph.face_ny,
            graph.face_nz,
            graph.face_cx,
            graph.face_cy,
            graph.face_cz,
            wn_arr,
            mesh.face_dist,
            config.fv.eos,
            config.fv.open_bc,
            config.fv.wall_bc,
            dt,
            t;
            ndrange = n_faces,
        )
    end

    if n_owned > 0
        assemble_helmholtz_cell_system_kernel!(backend)(
            ws.helmholtz_diag,
            ws.b_lin,
            ws.fv_ws.prim.p,
            ws.prim_star.p,
            ve_arr,
            graph.cell_face_offsets,
            graph.cell_face_ids,
            graph.cell_face_sign,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            graph.face_area,
            ws.theta,
            ws.face_h_tilde,
            ws.face_dm_star,
            ws.face_weight,
            config.fv.wall_bc,
            config.fv.eos.gamma,
            dt;
            ndrange = n_owned,
        )
    end

    apply_H! = (y, v) -> begin
        if n_owned > 0
            apply_helmholtz_kernel!(backend)(
                y, v, ws.helmholtz_diag,
                graph.cell_face_offsets, graph.cell_face_ids,
                graph.face_owner, graph.face_neighbor, graph.face_tag,
                ws.face_weight;
                ndrange = n_owned,
            )
        end
        return y
    end
    exch_fn! = v -> exchange_halo!(v, halo)

    if n_owned > 0
        copyto!(view(ws.rhs_total, 1:n_owned), view(ws.b_lin, 1:n_owned))
    end
    fill!(ws.delta_p, 0.0)
    b_lin_norm = sqrt(max(0.0, distributed_dot(ws.b_lin, ws.b_lin, n_owned, comm)))

    pcg_res = solve_distributed_pcg!(
        ws.delta_p,
        apply_H!,
        exch_fn!,
        ws.rhs_total,
        ws.helmholtz_diag,
        ws.pcg_ws,
        n_owned,
        comm;
        rtol = config.pcg_rtol,
        atol = config.pcg_atol,
        max_iters = config.pcg_max_iters,
        zero_mean = false,
        warm_start = false,
    )

    if n_faces > 0
        compute_imex_stage_b_fluxes_kernel!(backend)(
            ws.face_dm,
            ws.corr_rho, ws.corr_rhou, ws.corr_rhov, ws.corr_rhow, ws.corr_rhoE,
            ws.delta_p, ws.theta,
            ws.face_u_tilde, ws.face_v_tilde, ws.face_w_tilde, ws.face_H_tilde, ws.face_dm_star,
            ws.prim_star.c,
            graph.face_owner, graph.face_neighbor, graph.face_tag,
            graph.face_area, graph.face_nx, graph.face_ny, graph.face_nz,
            wn_arr, mesh.face_dist, config.fv.wall_bc, dt;
            ndrange = n_faces,
        )
    end

    if n_owned > 0
        apply_imex_stage_b_update_kernel!(backend)(
            state_next.rho, state_next.rhou, state_next.rhov, state_next.rhow, state_next.rhoE,
            ws.state_star.rho, ws.state_star.rhou, ws.state_star.rhov, ws.state_star.rhow, ws.state_star.rhoE,
            ve_arr,
            graph.cell_face_offsets, graph.cell_face_ids, graph.cell_face_sign,
            ws.corr_rho, ws.corr_rhou, ws.corr_rhov, ws.corr_rhow, ws.corr_rhoE,
            dt;
            ndrange = n_owned,
        )
    end
    exchange_state_halo!(state_next, halo)

    loc_max_theta = n_faces > 0 ? Float64(maximum(view(ws.theta, 1:n_faces))) : 0.0
    loc_sum_theta = n_faces > 0 ? Float64(sum(view(ws.theta, 1:n_faces))) : 0.0
    loc_sum_active = n_faces > 0 ? Float64(sum(view(ws.face_active_mask, 1:n_faces))) : 0.0
    loc_max_psi = n_faces > 0 ? Float64(maximum(view(ws.psi_shock, 1:n_faces))) : 0.0
    loc_max_cfl = n_faces > 0 ? Float64(maximum(view(ws.face_cfl_a, 1:n_faces))) : 0.0
    loc_dp_max = n_owned > 0 ? Float64(maximum(abs.(view(ws.delta_p, 1:n_owned)))) : 0.0

    max_theta = Float64(MPI.Allreduce(loc_max_theta, MPI.MAX, comm))
    sum_theta = Float64(MPI.Allreduce(loc_sum_theta, MPI.SUM, comm))
    sum_active = Float64(MPI.Allreduce(loc_sum_active, MPI.SUM, comm))
    max_psi = Float64(MPI.Allreduce(loc_max_psi, MPI.MAX, comm))
    max_cfl = Float64(MPI.Allreduce(loc_max_cfl, MPI.MAX, comm))
    dp_max = Float64(MPI.Allreduce(loc_dp_max, MPI.MAX, comm))

    return IMEXStepResult(
        pcg_res,
        pcg_res.iterations,
        Int32(0),
        max_theta,
        sum_active > 0.0 ? (sum_theta / sum_active) : 0.0,
        max_psi,
        max_cfl,
        b_lin_norm,
        dp_max,
    )
end

"""
    build_distributed_moving_voronoi_step(backend, owned_x, owned_y, owned_z, owned_vx, owned_vy, owned_vz, owned_gids, dt, domain, comm; sdf_start=EmptySDF(), sdf_end=sdf_start, mirror_band=0.0, pcg_rtol=1.0e-15, pcg_max_iters=0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES) -> NamedTuple

Advance owned generators over `dt` under `(owned_vx, owned_vy, owned_vz)`, build
exact start, midpoint, and end distributed 3D Voronoi tessellations across MPI
ranks, and reconcile exact skew-symmetric 3D swept volumes via
`solve_distributed_pcg!` so discrete GCL holds to `< 1e-13` on every owned cell
across all ranks.
"""
function build_distributed_moving_voronoi_step(
    backend,
    owned_x::AbstractVector{Float64},
    owned_y::AbstractVector{Float64},
    owned_z::AbstractVector{Float64},
    owned_vx::AbstractVector{Float64},
    owned_vy::AbstractVector{Float64},
    owned_vz::AbstractVector{Float64},
    owned_gids::AbstractVector{UInt64},
    dt::Float64,
    domain::AbstractDomain,
    comm::MPI.Comm;
    sdf_start::AbstractFluidSDF = EmptySDF(),
    sdf_end::AbstractFluidSDF = sdf_start,
    mirror_band::Float64 = 0.0,
    pcg_rtol::Float64 = 1.0e-15,
    pcg_max_iters::Integer = 0,
    max_planes::Integer = DEFAULT_MAX_PLANES,
    max_vertices::Integer = DEFAULT_MAX_VERTICES,
)
    dt > 0.0 || error("build_distributed_moving_voronoi_step requires dt > 0.")
    sdf_mid = interpolate_sdf(sdf_start, sdf_end, 0.5)

    ox_start_dev = to_device(backend, to_host(owned_x))
    oy_start_dev = to_device(backend, to_host(owned_y))
    oz_start_dev = to_device(backend, to_host(owned_z))
    ovx_dev = to_device(backend, to_host(owned_vx))
    ovy_dev = to_device(backend, to_host(owned_vy))
    ovz_dev = to_device(backend, to_host(owned_vz))

    n_owned = length(ox_start_dev)
    ox_end_dev = similar(ox_start_dev)
    oy_end_dev = similar(oy_start_dev)
    oz_end_dev = similar(oz_start_dev)
    ox_mid_dev = similar(ox_start_dev)
    oy_mid_dev = similar(oy_start_dev)
    oz_mid_dev = similar(oz_start_dev)
    odisp_x_dev = similar(ox_start_dev)
    odisp_y_dev = similar(oy_start_dev)
    odisp_z_dev = similar(oz_start_dev)

    if n_owned > 0
        advance_generators!(
            ox_end_dev, oy_end_dev, oz_end_dev,
            ox_mid_dev, oy_mid_dev, oz_mid_dev,
            odisp_x_dev, odisp_y_dev, odisp_z_dev,
            ox_start_dev, oy_start_dev, oz_start_dev,
            ovx_dev, ovy_dev, ovz_dev,
            dt, domain;
            sdf_end = sdf_end,
        )
    end

    mesh_start = build_distributed_voronoi(
        backend, ox_start_dev, oy_start_dev, oz_start_dev, owned_gids, domain, comm;
        sdf = sdf_start, mirror_band = mirror_band, max_planes = max_planes, max_vertices = max_vertices,
    )
    mesh_mid = build_distributed_voronoi(
        backend, ox_mid_dev, oy_mid_dev, oz_mid_dev, owned_gids, domain, comm;
        sdf = sdf_mid, mirror_band = mirror_band, max_planes = max_planes, max_vertices = max_vertices,
    )
    mesh_end = build_distributed_voronoi(
        backend, ox_end_dev, oy_end_dev, oz_end_dev, owned_gids, domain, comm;
        sdf = sdf_end, mirror_band = mirror_band, max_planes = max_planes, max_vertices = max_vertices,
    )

    halo = mesh_mid.halo
    graph_mid = mesh_mid.graph
    n_total = Int(halo.n_total)
    n_faces = Int(graph_mid.n_faces)

    disp_x = zeros_device(backend, Float64, n_total)
    disp_y = zeros_device(backend, Float64, n_total)
    disp_z = zeros_device(backend, Float64, n_total)
    if n_owned > 0
        copyto!(view(disp_x, 1:n_owned), odisp_x_dev)
        copyto!(view(disp_y, 1:n_owned), odisp_y_dev)
        copyto!(view(disp_z, 1:n_owned), odisp_z_dev)
    end
    exchange_halo!(disp_x, halo)
    exchange_halo!(disp_y, halo)
    exchange_halo!(disp_z, halo)

    vol_start = zeros_device(backend, Float64, n_total)
    vol_end = zeros_device(backend, Float64, n_total)
    if n_owned > 0
        copyto!(view(vol_start, 1:n_owned), mesh_start.metrics.volume)
        copyto!(view(vol_end, 1:n_owned), mesh_end.metrics.volume)
    end
    exchange_halo!(vol_start, halo)
    exchange_halo!(vol_end, halo)

    face_swept_vol = zeros_device(backend, Float64, max(n_faces, 1))
    face_wn = zeros_device(backend, Float64, max(n_faces, 1))
    face_dist = zeros_device(backend, Float64, max(n_faces, 1))
    lap_weight = zeros_device(backend, Float64, max(n_faces, 1))
    bnd_priority = zeros_device(backend, UInt8, max(n_faces, 1))

    if n_faces > 0
        compute_baseline_swept_volumes_kernel!(backend)(
            face_swept_vol,
            face_dist,
            lap_weight,
            bnd_priority,
            graph_mid.face_owner,
            graph_mid.face_neighbor,
            graph_mid.face_owner_plane,
            graph_mid.face_tag,
            graph_mid.face_area,
            graph_mid.face_nx,
            graph_mid.face_ny,
            graph_mid.face_nz,
            graph_mid.face_cx,
            graph_mid.face_cy,
            graph_mid.face_cz,
            mesh_mid.ws.plane_d,
            mesh_mid.ws.cell_scale,
            mesh_mid.metrics.max_radius_sq,
            mesh_mid.gen_x,
            mesh_mid.gen_y,
            mesh_mid.gen_z,
            disp_x,
            disp_y,
            disp_z,
            dt,
            sdf_start,
            sdf_mid,
            sdf_end,
            false,
            0.0, 0.0, 0.0;
            ndrange = n_faces,
        )
    end

    rhs = zeros_device(backend, Float64, max(n_total, 1))
    if n_owned > 0
        compute_cell_gcl_rhs_kernel!(backend)(
            rhs,
            vol_start,
            vol_end,
            graph_mid.cell_face_offsets,
            graph_mid.cell_face_ids,
            graph_mid.cell_face_sign,
            face_swept_vol;
            ndrange = n_owned,
        )
    end

    loc_def = n_owned > 0 ? Float64(sum(view(rhs, 1:n_owned))) : 0.0
    total_deficit = Float64(MPI.Allreduce(loc_def, MPI.SUM, comm))
    boundary_vol_correction = 0.0
    if abs(total_deficit) > 1.0e-15
        masked_area = zeros_device(backend, Float64, max(n_faces, 1))
        for target_prio in (UInt8(4), UInt8(3), UInt8(2), UInt8(1))
            loc_area = 0.0
            if n_faces > 0
                mask_priority_area_kernel!(backend)(masked_area, graph_mid.face_area, bnd_priority, target_prio; ndrange = n_faces)
                loc_area = Float64(sum(view(masked_area, 1:n_faces)))
            end
            glob_area = Float64(MPI.Allreduce(loc_area, MPI.SUM, comm))
            if glob_area > 1.0e-15
                shift = total_deficit / glob_area
                if n_faces > 0
                    adjust_boundary_swept_vol_kernel!(backend)(
                        face_swept_vol, graph_mid.face_area, bnd_priority, target_prio, shift;
                        ndrange = n_faces,
                    )
                end
                boundary_vol_correction = total_deficit
                if n_owned > 0
                    compute_cell_gcl_rhs_kernel!(backend)(
                        rhs,
                        vol_start,
                        vol_end,
                        graph_mid.cell_face_offsets,
                        graph_mid.cell_face_ids,
                        graph_mid.cell_face_sign,
                        face_swept_vol;
                        ndrange = n_owned,
                    )
                end
                break
            end
        end
    end

    diag = zeros_device(backend, Float64, max(n_total, 1))
    if n_owned > 0
        build_laplacian_diag_kernel!(backend)(
            diag,
            graph_mid.cell_face_offsets,
            graph_mid.cell_face_ids,
            lap_weight;
            ndrange = n_owned,
        )
    end

    psi = zeros_device(backend, Float64, max(n_total, 1))
    pcg_ws = PCGWorkspace(backend, max(n_total, 1))
    apply_L! = (y, v) -> begin
        if n_owned > 0
            apply_graph_laplacian_kernel!(backend)(
                y, v,
                graph_mid.cell_face_offsets, graph_mid.cell_face_ids, graph_mid.cell_face_sign,
                graph_mid.face_owner, graph_mid.face_neighbor, lap_weight;
                ndrange = n_owned,
            )
        end
        return y
    end
    exch_fn! = v -> exchange_halo!(v, halo)

    max_it = pcg_max_iters > 0 ? Int(pcg_max_iters) : max(2000, Int(halo.global_n_cells) * 4)
    pcg_res = solve_distributed_pcg!(
        psi, apply_L!, exch_fn!, rhs, diag, pcg_ws, n_owned, comm;
        rtol = pcg_rtol, atol = 1.0e-15, max_iters = max_it, zero_mean = true,
    )

    if n_faces > 0
        apply_potential_correction_kernel!(backend)(
            face_swept_vol,
            face_wn,
            psi,
            graph_mid.face_owner,
            graph_mid.face_neighbor,
            graph_mid.face_area,
            lap_weight,
            dt;
            ndrange = n_faces,
        )
    end

    gcl_res = zeros_device(backend, Float64, max(n_owned, 1))
    if n_owned > 0
        compute_cell_gcl_rhs_kernel!(backend)(
            gcl_res,
            vol_start,
            vol_end,
            graph_mid.cell_face_offsets,
            graph_mid.cell_face_ids,
            graph_mid.cell_face_sign,
            face_swept_vol;
            ndrange = n_owned,
        )
    end
    loc_gcl_max = n_owned > 0 ? Float64(maximum(abs.(view(gcl_res, 1:n_owned)))) : 0.0
    max_gcl_residual = Float64(MPI.Allreduce(loc_gcl_max, MPI.MAX, comm))

    return (
        mesh_start = mesh_start,
        mesh_mid = mesh_mid,
        mesh_end = mesh_end,
        owned_x_end = ox_end_dev,
        owned_y_end = oy_end_dev,
        owned_z_end = oz_end_dev,
        vol_start = vol_start,
        vol_end = vol_end,
        face_swept_vol = face_swept_vol,
        face_wn = face_wn,
        face_dist = face_dist,
        boundary_vol_correction = boundary_vol_correction,
        pcg_result = pcg_res,
        max_gcl_residual = max_gcl_residual,
    )
end
