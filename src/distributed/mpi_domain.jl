"""
    bind_mpi_gpu_device!(comm::MPI.Comm) -> Int

Bind each MPI rank in `comm` to its node-local CUDA GPU using a shared-memory
sub-communicator (`MPI.COMM_TYPE_SHARED`). Returns the 0-based CUDA device ID
selected on this rank, or `-1` when no functional CUDA device is available.
"""
function bind_mpi_gpu_device!(comm::MPI.Comm)
    if !CUDA.functional()
        return -1
    end
    n_dev = CUDA.ndevices()
    n_dev > 0 || return -1
    local_comm = MPI.Comm_split_type(comm, MPI.COMM_TYPE_SHARED, MPI.Comm_rank(comm))
    local_rank = MPI.Comm_rank(local_comm)
    MPI.free(local_comm)
    dev_id = mod(local_rank, n_dev)
    CUDA.device!(dev_id)
    return dev_id
end

"""
    detect_cuda_aware_mpi() -> Bool

Return `true` when CUDA-aware `MPI.jl` GPU-direct communication should be used
for device-resident `CuArray` halo exchanges. Respects the optional environment
override `TYPHOON_CUDA_AWARE_MPI=0|1`; otherwise queries `MPI.has_cuda()`.
"""
function detect_cuda_aware_mpi()
    env_val = lowercase(strip(get(ENV, "TYPHOON_CUDA_AWARE_MPI", "")))
    if env_val in ("1", "true", "yes", "on")
        return CUDA.functional()
    elseif env_val in ("0", "false", "no", "off")
        return false
    end
    return CUDA.functional() && MPI.has_cuda()
end

"""
    HaloCommBuffers{VF}

Persistent reusable send/receive communication scratch buffers attached to a
`DistributedHaloMap` so steady-state single-field and packed multi-field MPI
halo exchanges perform zero device or host buffer reallocations.
"""
mutable struct HaloCommBuffers{VF <: AbstractVector{Float64}}
    send_dev::VF
    recv_dev::VF
    send_host::Vector{Float64}
    recv_host::Vector{Float64}
    reqs::Vector{MPI.Request}
    cuda_aware::Bool
    n_exchanges::Int64
    n_reallocs::Int64
end

function HaloCommBuffers(backend, init_send::Int, init_recv::Int; cuda_aware::Bool = detect_cuda_aware_mpi())
    is_gpu = !(backend isa CPU)
    use_ca = is_gpu && cuda_aware
    s_cap = max(init_send, 1)
    r_cap = max(init_recv, 1)
    send_dev = allocate_device(backend, Float64, is_gpu ? s_cap : 1)
    recv_dev = allocate_device(backend, Float64, is_gpu ? r_cap : 1)
    send_host = use_ca ? Float64[] : Vector{Float64}(undef, s_cap)
    recv_host = use_ca ? Float64[] : Vector{Float64}(undef, r_cap)
    return HaloCommBuffers{typeof(send_dev)}(
        send_dev,
        recv_dev,
        send_host,
        recv_host,
        MPI.Request[],
        use_ca,
        Int64(0),
        Int64(0),
    )
end

function ensure_halo_buffers!(
    buf::HaloCommBuffers,
    backend,
    send_need::Int,
    recv_need::Int,
)
    is_gpu = !(backend isa CPU)
    if is_gpu
        if send_need > length(buf.send_dev)
            free_device_array!(buf.send_dev)
            buf.send_dev = allocate_device(backend, Float64, send_need)
            buf.n_reallocs += 1
        end
        if recv_need > length(buf.recv_dev)
            free_device_array!(buf.recv_dev)
            buf.recv_dev = allocate_device(backend, Float64, recv_need)
            buf.n_reallocs += 1
        end
    end
    if !is_gpu || !buf.cuda_aware
        if send_need > length(buf.send_host)
            resize!(buf.send_host, send_need)
            buf.n_reallocs += 1
        end
        if recv_need > length(buf.recv_host)
            resize!(buf.recv_host, recv_need)
            buf.n_reallocs += 1
        end
    end
    return buf
end

"""
    DistributedHaloMap

Precomputed point-to-point MPI communication schedule synchronizing halo entries
`(n_owned+1):n_total` from owning peer ranks' `1:n_owned` arrays, paired with
persistent reusable `HaloCommBuffers` for packed CUDA-aware or host-staged
exchanges. All MPI calls live strictly on the Julia side via `MPI.jl`.
"""
struct DistributedHaloMap{VI <: AbstractVector{Int32}, VF <: AbstractVector{Float64}}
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
    buffers::HaloCommBuffers{VF}
end

"""
    DistributedVoronoiMesh{WS, MT, FG, VF, HM}

Rank-local distributed 3D Voronoi tessellation built strictly for owned cells
`1:n_owned` against the combined `[owned; halo]` site cloud, paired with its
exact `FaceGraph`, compact geometric face/cell metadata, and
`DistributedHaloMap`. In chunked compact mode (`keep_polyhedra = false`), `ws`
and `metrics` are `nothing` to eliminate ~40 GB/GPU scratch memory overhead.
"""
struct DistributedVoronoiMesh{
    WS <: Union{Nothing, PolyhedronWorkspace},
    MT <: Union{Nothing, PolyhedronMetrics},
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
    face_plane_d::VF
    cell_scale::VF
    max_radius_sq::VF
    halo::HM
    halo_width::Float64
    expand_rounds::Int32
end

@inline _pack_tuple_fields!(buf, src_idx::Int32, base::Int32, ::Tuple{}) = nothing
@inline function _pack_tuple_fields!(buf, src_idx::Int32, base::Int32, arrs::Tuple)
    @inbounds buf[base] = first(arrs)[src_idx]
    _pack_tuple_fields!(buf, src_idx, base + Int32(1), Base.tail(arrs))
    return nothing
end

@inline _unpack_tuple_fields!(::Tuple{}, dst_idx::Int32, base::Int32, buf) = nothing
@inline function _unpack_tuple_fields!(arrs::Tuple, dst_idx::Int32, base::Int32, buf)
    @inbounds first(arrs)[dst_idx] = buf[base]
    _unpack_tuple_fields!(Base.tail(arrs), dst_idx, base + Int32(1), buf)
    return nothing
end

@kernel function pack_halo_fields_kernel!(buf, @Const(indices), arrs::T, stride::Int32) where {T <: Tuple}
    i = Int32(@index(Global))
    @inbounds begin
        src_idx = indices[i]
        base = (i - Int32(1)) * stride + Int32(1)
        _pack_tuple_fields!(buf, src_idx, base, arrs)
    end
end

@kernel function unpack_halo_fields_kernel!(arrs::T, @Const(buf), n_owned::Int32, stride::Int32) where {T <: Tuple}
    i = Int32(@index(Global))
    @inbounds begin
        dst_idx = n_owned + i
        base = (i - Int32(1)) * stride + Int32(1)
        _unpack_tuple_fields!(arrs, dst_idx, base, buf)
    end
end

"""
    exchange_packed_halos!(arrs::Tuple, halo::DistributedHaloMap) -> Tuple

Synchronize halo entries `(n_owned+1):n_total` for all 1D `Float64` arrays in
tuple `arrs` in a single fused non-blocking Julia-side `MPI.Isend` / `MPI.Irecv!`
/ `MPI.Waitall` round-trip using persistent `halo.buffers`.

On `CUDABackend()` with CUDA-aware MPI (`halo.buffers.cuda_aware == true`),
passes `CuArray` buffer views directly to `MPI.jl` for NVLink / GPUDirect RDMA
transfers; otherwise performs a single contiguous host-staged D2H/H2D copy for
all fields together.
"""
function exchange_packed_halos!(
    arrs::NTuple{K, AbstractVector{Float64}},
    halo::DistributedHaloMap,
) where {K}
    K == 0 && return arrs
    n_ranks = Int(halo.n_ranks)
    (n_ranks <= 1 || (isempty(halo.send_ranks) && isempty(halo.recv_ranks))) && return arrs

    n_owned = Int(halo.n_owned)
    n_halo = Int(halo.n_halo)
    n_total = Int(halo.n_total)
    for a in arrs
        length(a) >= n_total || error("exchange_packed_halos! array length ($(length(a))) < n_total ($n_total).")
    end

    backend = KernelAbstractions.get_backend(first(arrs))
    is_gpu = !(backend isa CPU)
    total_send = length(halo.send_indices_host)
    send_need = K * total_send
    recv_need = K * n_halo

    buf = halo.buffers
    ensure_halo_buffers!(buf, backend, send_need, recv_need)
    reqs = buf.reqs
    empty!(reqs)

    if !is_gpu
        sh = buf.send_host
        if total_send > 0
            s_idx = halo.send_indices_host
            @inbounds for i in 1:total_send
                src = s_idx[i]
                base = Int32((i - 1) * K + 1)
                _pack_tuple_fields!(sh, src, base, arrs)
            end
        end
        rh = buf.recv_host
        for p in eachindex(halo.recv_ranks)
            cnt = Int(halo.recv_counts[p])
            cnt == 0 && continue
            off = Int(halo.recv_offsets[p])
            rng = (K * off + 1):(K * (off + cnt))
            push!(reqs, MPI.Irecv!(view(rh, rng), halo.comm; source = Int(halo.recv_ranks[p]), tag = 701))
        end
        for p in eachindex(halo.send_ranks)
            cnt = Int(halo.send_counts[p])
            cnt == 0 && continue
            off = Int(halo.send_offsets[p])
            rng = (K * off + 1):(K * (off + cnt))
            push!(reqs, MPI.Isend(view(sh, rng), halo.comm; dest = Int(halo.send_ranks[p]), tag = 701))
        end
        if !isempty(reqs)
            MPI.Waitall(reqs)
        end
        if n_halo > 0
            @inbounds for i in 1:n_halo
                dst = Int32(n_owned + i)
                base = Int32((i - 1) * K + 1)
                _unpack_tuple_fields!(arrs, dst, base, rh)
            end
        end
    else
        if total_send > 0
            pack_halo_fields_kernel!(backend)(
                buf.send_dev,
                halo.send_indices_dev,
                arrs,
                Int32(K);
                ndrange = total_send,
            )
            synchronize_backend(backend)
        end

        if buf.cuda_aware
            for p in eachindex(halo.recv_ranks)
                cnt = Int(halo.recv_counts[p])
                cnt == 0 && continue
                off = Int(halo.recv_offsets[p])
                rng = (K * off + 1):(K * (off + cnt))
                push!(reqs, MPI.Irecv!(view(buf.recv_dev, rng), halo.comm; source = Int(halo.recv_ranks[p]), tag = 701))
            end
            for p in eachindex(halo.send_ranks)
                cnt = Int(halo.send_counts[p])
                cnt == 0 && continue
                off = Int(halo.send_offsets[p])
                rng = (K * off + 1):(K * (off + cnt))
                push!(reqs, MPI.Isend(view(buf.send_dev, rng), halo.comm; dest = Int(halo.send_ranks[p]), tag = 701))
            end
            if !isempty(reqs)
                MPI.Waitall(reqs)
            end
        else
            if send_need > 0
                copyto!(buf.send_host, 1, buf.send_dev, 1, send_need)
            end
            for p in eachindex(halo.recv_ranks)
                cnt = Int(halo.recv_counts[p])
                cnt == 0 && continue
                off = Int(halo.recv_offsets[p])
                rng = (K * off + 1):(K * (off + cnt))
                push!(reqs, MPI.Irecv!(view(buf.recv_host, rng), halo.comm; source = Int(halo.recv_ranks[p]), tag = 701))
            end
            for p in eachindex(halo.send_ranks)
                cnt = Int(halo.send_counts[p])
                cnt == 0 && continue
                off = Int(halo.send_offsets[p])
                rng = (K * off + 1):(K * (off + cnt))
                push!(reqs, MPI.Isend(view(buf.send_host, rng), halo.comm; dest = Int(halo.send_ranks[p]), tag = 701))
            end
            if !isempty(reqs)
                MPI.Waitall(reqs)
            end
            if recv_need > 0
                copyto!(buf.recv_dev, 1, buf.recv_host, 1, recv_need)
            end
        end

        if n_halo > 0
            unpack_halo_fields_kernel!(backend)(
                arrs,
                buf.recv_dev,
                Int32(n_owned),
                Int32(K);
                ndrange = n_halo,
            )
        end
    end

    buf.n_exchanges += 1
    return arrs
end

"""
    exchange_halo!(arr, halo::DistributedHaloMap)

Synchronize halo entries `(n_owned+1):n_total` of 1D array `arr` (CPU `Vector`
or GPU `CuVector`) from owning peer ranks using persistent packed Julia-side
`MPI.Isend` / `MPI.Irecv!` / `MPI.Waitall`.
"""
function exchange_halo!(
    arr::AbstractVector{Float64},
    halo::DistributedHaloMap,
)
    exchange_packed_halos!((arr,), halo)
    return arr
end

function exchange_halo_int64_host!(arr::Vector{Int64}, halo::DistributedHaloMap)
    n_ranks = Int(halo.n_ranks)
    (n_ranks <= 1 || (isempty(halo.send_ranks) && isempty(halo.recv_ranks))) && return arr

    n_owned = Int(halo.n_owned)
    n_halo = Int(halo.n_halo)
    total_send = length(halo.send_indices_host)

    send_buf = Vector{Int64}(undef, total_send)
    s_idx = halo.send_indices_host
    @inbounds for i in 1:total_send
        send_buf[i] = arr[s_idx[i]]
    end
    recv_buf = Vector{Int64}(undef, n_halo)

    reqs = MPI.Request[]
    for p in eachindex(halo.recv_ranks)
        cnt = Int(halo.recv_counts[p])
        cnt == 0 && continue
        off = Int(halo.recv_offsets[p])
        push!(reqs, MPI.Irecv!(view(recv_buf, (off + 1):(off + cnt)), halo.comm; source = Int(halo.recv_ranks[p]), tag = 710))
    end
    for p in eachindex(halo.send_ranks)
        cnt = Int(halo.send_counts[p])
        cnt == 0 && continue
        off = Int(halo.send_offsets[p])
        push!(reqs, MPI.Isend(view(send_buf, (off + 1):(off + cnt)), halo.comm; dest = Int(halo.send_ranks[p]), tag = 710))
    end
    if !isempty(reqs)
        MPI.Waitall(reqs)
    end
    @inbounds for i in 1:n_halo
        arr[n_owned + i] = recv_buf[i]
    end
    return arr
end

"""
    build_coarse_halo_map(fine_halo::DistributedHaloMap, agg_owned, n_coarse_owned, backend) -> (agg_total, coarse_halo, n_coarse_total)

Construct the coarse-level `DistributedHaloMap` and complete fine-to-coarse
aggregate index vector `agg_total[1:n_fine_total]` purely on the Julia side via
`MPI.jl` from strictly rank-local owned aggregates `agg_owned[1:n_fine_owned]`.
"""
function build_coarse_halo_map(
    fine_halo::DistributedHaloMap,
    agg_owned::AbstractVector{Int32},
    n_coarse_owned::Int,
    backend,
)
    comm = fine_halo.comm
    rank = Int(fine_halo.rank)
    n_ranks = Int(fine_halo.n_ranks)
    n_fine_owned = Int(fine_halo.n_owned)
    n_fine_total = Int(fine_halo.n_total)

    coarse_counts = MPI.Allgather(Int64(n_coarse_owned), comm)
    owned_global_offset = Int64(0)
    global_n_coarse = Int64(0)
    for r in 1:n_ranks
        if r - 1 < rank
            owned_global_offset += coarse_counts[r]
        end
        global_n_coarse += coarse_counts[r]
    end

    agg_owned_h = n_fine_owned > 0 ? to_host(agg_owned) : Int32[]
    g_agg_total = zeros(Int64, n_fine_total)
    @inbounds for i in 1:n_fine_owned
        a = agg_owned_h[i]
        g_agg_total[i] = a > Int32(0) ? (owned_global_offset + Int64(a)) : Int64(0)
    end
    exchange_halo_int64_host!(g_agg_total, fine_halo)

    coarse_global_ids = Vector{UInt64}(undef, n_coarse_owned)
    @inbounds for i in 1:n_coarse_owned
        coarse_global_ids[i] = UInt64(owned_global_offset + Int64(i))
    end

    gid_to_local = Dict{Int64, Int32}()
    recv_ranks_c = Int32[]
    recv_counts_c = Int32[]
    recv_offsets_c = Int32[]
    req_gids_per_peer = Dict{Int, Vector{Int64}}()
    req_counts_all = zeros(Int32, n_ranks)

    halo_cursor = Int32(0)
    for p in eachindex(fine_halo.recv_ranks)
        pr = Int(fine_halo.recv_ranks[p])
        cnt = Int(fine_halo.recv_counts[p])
        off = Int(fine_halo.recv_offsets[p])
        peer_gids = Int64[]
        @inbounds for k in 1:cnt
            gid = g_agg_total[n_fine_owned + off + k]
            if gid > Int64(0)
                push!(peer_gids, gid)
            end
        end
        if !isempty(peer_gids)
            sort!(peer_gids)
            unique!(peer_gids)
            push!(recv_ranks_c, Int32(pr))
            push!(recv_offsets_c, halo_cursor)
            push!(recv_counts_c, Int32(length(peer_gids)))
            req_gids_per_peer[pr] = peer_gids
            req_counts_all[pr + 1] = Int32(length(peer_gids))
            for gid in peer_gids
                halo_cursor += Int32(1)
                gid_to_local[gid] = Int32(n_coarse_owned) + halo_cursor
                push!(coarse_global_ids, UInt64(gid))
            end
        end
    end

    n_coarse_halo = Int(halo_cursor)
    n_coarse_total = n_coarse_owned + n_coarse_halo

    agg_total_h = Vector{Int32}(undef, n_fine_total)
    @inbounds for i in 1:n_fine_owned
        agg_total_h[i] = agg_owned_h[i]
    end
    @inbounds for j in (n_fine_owned + 1):n_fine_total
        gid = g_agg_total[j]
        agg_total_h[j] = gid > Int64(0) ? gid_to_local[gid] : Int32(0)
    end
    agg_total = to_device(backend, agg_total_h)

    send_counts_all = MPI.Alltoall(MPI.UBuffer(req_counts_all, 1), comm)
    send_ranks_c = Int32[]
    send_counts_c = Int32[]
    send_offsets_c = Int32[]
    send_cursor = Int32(0)
    for r in 0:(n_ranks - 1)
        sc = send_counts_all[r + 1]
        if sc > Int32(0)
            push!(send_ranks_c, Int32(r))
            push!(send_counts_c, sc)
            push!(send_offsets_c, send_cursor)
            send_cursor += sc
        end
    end

    total_send_c = Int(send_cursor)
    recv_req_gids = Vector{Int64}(undef, total_send_c)
    reqs = MPI.Request[]
    for p in eachindex(send_ranks_c)
        sr = Int(send_ranks_c[p])
        sc = Int(send_counts_c[p])
        so = Int(send_offsets_c[p])
        push!(reqs, MPI.Irecv!(view(recv_req_gids, (so + 1):(so + sc)), comm; source = sr, tag = 711))
    end
    for p in eachindex(recv_ranks_c)
        pr = Int(recv_ranks_c[p])
        push!(reqs, MPI.Isend(req_gids_per_peer[pr], comm; dest = pr, tag = 711))
    end
    if !isempty(reqs)
        MPI.Waitall(reqs)
    end

    send_indices_host_c = Vector{Int32}(undef, total_send_c)
    @inbounds for i in 1:total_send_c
        send_indices_host_c[i] = Int32(recv_req_gids[i] - owned_global_offset)
    end
    send_indices_dev_c = to_device(backend, send_indices_host_c)
    buffers_c = HaloCommBuffers(backend, total_send_c, n_coarse_halo)

    coarse_halo = DistributedHaloMap{typeof(send_indices_dev_c), typeof(buffers_c.send_dev)}(
        comm,
        Int32(rank),
        Int32(n_ranks),
        Int32(n_coarse_owned),
        Int32(n_coarse_halo),
        Int32(n_coarse_total),
        owned_global_offset,
        global_n_coarse,
        coarse_global_ids,
        send_ranks_c,
        send_counts_c,
        send_offsets_c,
        send_indices_host_c,
        send_indices_dev_c,
        recv_ranks_c,
        recv_counts_c,
        recv_offsets_c,
        buffers_c,
    )

    return (agg_total, coarse_halo, n_coarse_total)
end

"""
    exchange_state_halo!(state::EulerState, halo::DistributedHaloMap)

Synchronize all five conserved `EulerState` fields across MPI halo slots in a
single packed MPI exchange.
"""
function exchange_state_halo!(state::EulerState, halo::DistributedHaloMap)
    exchange_packed_halos!((state.rho, state.rhou, state.rhov, state.rhow, state.rhoE), halo)
    return state
end

"""
    exchange_primitive_halo!(prim::PrimitiveState, halo::DistributedHaloMap)

Synchronize all seven decoded `PrimitiveState` fields across MPI halo slots in a
single packed MPI exchange.
"""
function exchange_primitive_halo!(prim::PrimitiveState, halo::DistributedHaloMap)
    exchange_packed_halos!((prim.rho, prim.u, prim.v, prim.w, prim.p, prim.T, prim.c), halo)
    return prim
end

"""
    exchange_gradient_halo!(grads::PrimitiveGradients, halo::DistributedHaloMap)

Synchronize all 18 WLSQ gradient components across MPI halo slots in a single
packed MPI exchange.
"""
function exchange_gradient_halo!(grads::PrimitiveGradients, halo::DistributedHaloMap)
    exchange_packed_halos!(
        (
            grads.drho_dx, grads.drho_dy, grads.drho_dz,
            grads.du_dx, grads.du_dy, grads.du_dz,
            grads.dv_dx, grads.dv_dy, grads.dv_dz,
            grads.dw_dx, grads.dw_dy, grads.dw_dz,
            grads.dp_dx, grads.dp_dy, grads.dp_dz,
            grads.dT_dx, grads.dT_dy, grads.dT_dz,
        ),
        halo,
    )
    return grads
end

"""
    exchange_limiter_halo!(lims::PrimitiveLimiters, halo::DistributedHaloMap)

Synchronize all five slope-limiter fields across MPI halo slots in a single
packed MPI exchange.
"""
function exchange_limiter_halo!(lims::PrimitiveLimiters, halo::DistributedHaloMap)
    exchange_packed_halos!((lims.rho, lims.u, lims.v, lims.w, lims.p), halo)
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

@inline function axis_box_to_box_dist(
    a0::Float64,
    a1::Float64,
    b0::Float64,
    b1::Float64,
    dom_lo::Float64,
    dom_hi::Float64,
    is_periodic::Bool,
)
    d = if a1 < b0
        b0 - a1
    elseif b1 < a0
        a0 - b1
    else
        0.0
    end
    if !is_periodic
        return d
    end
    L = dom_hi - dom_lo
    for shift in (-L, L)
        bs0 = b0 + shift
        bs1 = b1 + shift
        ds = if a1 < bs0
            bs0 - a1
        elseif bs1 < a0
            a0 - bs1
        else
            0.0
        end
        if ds < d
            d = ds
        end
    end
    return d
end

@kernel function reduce_octant_subboxes_kernel!(
    partial_boxes,
    @Const(ox),
    @Const(oy),
    @Const(oz),
    xm::Float64,
    ym::Float64,
    zm::Float64,
    n_owned::Int32,
    n_workers::Int32,
)
    tid = Int32(@index(Global))
    @inbounds begin
        for b in Int32(0):Int32(7)
            base = b * Int32(6)
            partial_boxes[base + Int32(1), tid] = Inf
            partial_boxes[base + Int32(2), tid] = -Inf
            partial_boxes[base + Int32(3), tid] = Inf
            partial_boxes[base + Int32(4), tid] = -Inf
            partial_boxes[base + Int32(5), tid] = Inf
            partial_boxes[base + Int32(6), tid] = -Inf
        end
        i = tid
        while i <= n_owned
            x = ox[i]
            y = oy[i]
            z = oz[i]
            b = (x >= xm ? Int32(1) : Int32(0)) |
                ((y >= ym ? Int32(1) : Int32(0)) << Int32(1)) |
                ((z >= zm ? Int32(1) : Int32(0)) << Int32(2))
            base = b * Int32(6)
            if x < partial_boxes[base + Int32(1), tid]; partial_boxes[base + Int32(1), tid] = x; end
            if x > partial_boxes[base + Int32(2), tid]; partial_boxes[base + Int32(2), tid] = x; end
            if y < partial_boxes[base + Int32(3), tid]; partial_boxes[base + Int32(3), tid] = y; end
            if y > partial_boxes[base + Int32(4), tid]; partial_boxes[base + Int32(4), tid] = y; end
            if z < partial_boxes[base + Int32(5), tid]; partial_boxes[base + Int32(5), tid] = z; end
            if z > partial_boxes[base + Int32(6), tid]; partial_boxes[base + Int32(6), tid] = z; end
            i += n_workers
        end
    end
end

@kernel function mark_peer_subbox_halo_kernel!(
    flags,
    @Const(ox),
    @Const(oy),
    @Const(oz),
    peer_boxes::SVector{48, Float64},
    n_boxes::Int32,
    halo_width::Float64,
    w2::Float64,
    dom_xmin::Float64,
    dom_xmax::Float64,
    dom_ymin::Float64,
    dom_ymax::Float64,
    dom_zmin::Float64,
    dom_zmax::Float64,
    per_x::Bool,
    per_y::Bool,
    per_z::Bool,
)
    i = Int32(@index(Global))
    @inbounds begin
        x = ox[i]
        y = oy[i]
        z = oz[i]
        hit = Int32(0)
        for b in Int32(0):(n_boxes - Int32(1))
            base = b * Int32(6)
            dx = axis_point_to_box_dist(x, peer_boxes[base + Int32(1)], peer_boxes[base + Int32(2)], dom_xmin, dom_xmax, per_x)
            if dx > halo_width
                continue
            end
            dy = axis_point_to_box_dist(y, peer_boxes[base + Int32(3)], peer_boxes[base + Int32(4)], dom_ymin, dom_ymax, per_y)
            if dy > halo_width
                continue
            end
            dz = axis_point_to_box_dist(z, peer_boxes[base + Int32(5)], peer_boxes[base + Int32(6)], dom_zmin, dom_zmax, per_z)
            if dx * dx + dy * dy + dz * dz <= w2
                hit = Int32(1)
                break
            end
        end
        flags[i] = hit
    end
end

@kernel function scatter_flagged_indices_kernel!(dst_indices, @Const(flags), @Const(ends))
    i = Int32(@index(Global))
    @inbounds begin
        if flags[i] != Int32(0)
            dst_indices[ends[i]] = i
        end
    end
end

@kernel function extract_face_plane_d_kernel!(face_plane_d, @Const(face_owner), @Const(face_owner_plane), @Const(plane_d))
    f = Int32(@index(Global))
    @inbounds face_plane_d[f] = plane_d[face_owner[f], face_owner_plane[f]]
end

function compute_rank_octant_subboxes(
    backend,
    owned_x::AbstractVector{Float64},
    owned_y::AbstractVector{Float64},
    owned_z::AbstractVector{Float64},
)
    n_owned = length(owned_x)
    out = Vector{Float64}(undef, 54)
    if n_owned == 0
        for b in 0:8
            base = 6 * b
            out[base + 1] = Inf; out[base + 2] = -Inf
            out[base + 3] = Inf; out[base + 4] = -Inf
            out[base + 5] = Inf; out[base + 6] = -Inf
        end
        return out
    end

    x0 = Float64(minimum(owned_x)); x1 = Float64(maximum(owned_x))
    y0 = Float64(minimum(owned_y)); y1 = Float64(maximum(owned_y))
    z0 = Float64(minimum(owned_z)); z1 = Float64(maximum(owned_z))
    out[1] = x0; out[2] = x1
    out[3] = y0; out[4] = y1
    out[5] = z0; out[6] = z1

    xm = 0.5 * (x0 + x1)
    ym = 0.5 * (y0 + y1)
    zm = 0.5 * (z0 + z1)

    n_workers = min(n_owned, 256)
    partial_dev = allocate_device(backend, Float64, 48, n_workers)
    reduce_octant_subboxes_kernel!(backend)(
        partial_dev, owned_x, owned_y, owned_z,
        xm, ym, zm, Int32(n_owned), Int32(n_workers);
        ndrange = n_workers,
    )
    partial_h = to_host(partial_dev)
    free_device_array!(partial_dev)

    for b in 0:7
        base = 6 * b
        bx0 = Inf; bx1 = -Inf
        by0 = Inf; by1 = -Inf
        bz0 = Inf; bz1 = -Inf
        @inbounds for t in 1:n_workers
            v1 = partial_h[base + 1, t]; v2 = partial_h[base + 2, t]
            v3 = partial_h[base + 3, t]; v4 = partial_h[base + 4, t]
            v5 = partial_h[base + 5, t]; v6 = partial_h[base + 6, t]
            if v1 < bx0; bx0 = v1; end
            if v2 > bx1; bx1 = v2; end
            if v3 < by0; by0 = v3; end
            if v4 > by1; by1 = v4; end
            if v5 < bz0; bz0 = v5; end
            if v6 > bz1; bz1 = v6; end
        end
        out[6 + base + 1] = bx0; out[6 + base + 2] = bx1
        out[6 + base + 3] = by0; out[6 + base + 4] = by1
        out[6 + base + 5] = bz0; out[6 + base + 6] = bz1
    end
    return out
end

function build_distributed_voronoi_halo_exchange(
    backend,
    owned_x::AbstractVector{Float64},
    owned_y::AbstractVector{Float64},
    owned_z::AbstractVector{Float64},
    owned_gids::Vector{UInt64},
    domain::AbstractDomain,
    comm::MPI.Comm,
    halo_width::Float64,
)
    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)
    n_owned = length(owned_x)

    my_meta = compute_rank_octant_subboxes(backend, owned_x, owned_y, owned_z)
    all_meta_flat = MPI.Allgather(my_meta, comm)
    all_meta = reshape(all_meta_flat, 54, n_ranks)

    mx0, mx1, my0, my1, mz0, mz1 = my_meta[1], my_meta[2], my_meta[3], my_meta[4], my_meta[5], my_meta[6]
    w2 = halo_width * halo_width
    dom_xmin = is_unbounded_x(domain) ? 0.0 : domain.xmin
    dom_xmax = is_unbounded_x(domain) ? 1.0 : domain.xmax
    dom_ymin = is_unbounded_y(domain) ? 0.0 : domain.ymin
    dom_ymax = is_unbounded_y(domain) ? 1.0 : domain.ymax
    dom_zmin = is_unbounded_z(domain) ? 0.0 : domain.zmin
    dom_zmax = is_unbounded_z(domain) ? 1.0 : domain.zmax

    send_counts_all = zeros(Int32, n_ranks)
    peer_idx_devs = Vector{Any}(undef, n_ranks)
    fill!(peer_idx_devs, nothing)

    flags_dev = n_owned > 0 ? allocate_device(backend, Int32, n_owned) : nothing

    for peer in 0:(n_ranks - 1)
        peer == rank && continue
        n_owned == 0 && continue
        px0 = all_meta[1, peer + 1]; px1 = all_meta[2, peer + 1]
        py0 = all_meta[3, peer + 1]; py1 = all_meta[4, peer + 1]
        pz0 = all_meta[5, peer + 1]; pz1 = all_meta[6, peer + 1]
        isfinite(px0) || continue

        cdx = axis_box_to_box_dist(mx0, mx1, px0, px1, dom_xmin, dom_xmax, domain.periodic_x)
        cdx > halo_width && continue
        cdy = axis_box_to_box_dist(my0, my1, py0, py1, dom_ymin, dom_ymax, domain.periodic_y)
        cdy > halo_width && continue
        cdz = axis_box_to_box_dist(mz0, mz1, pz0, pz1, dom_zmin, dom_zmax, domain.periodic_z)
        (cdx * cdx + cdy * cdy + cdz * cdz <= w2) || continue

        valid_boxes = zeros(Float64, 48)
        n_valid = 0
        for b in 0:7
            src_off = 6 + 6 * b
            bx0 = all_meta[src_off + 1, peer + 1]
            bx1 = all_meta[src_off + 2, peer + 1]
            if isfinite(bx0) && bx0 <= bx1
                dst_off = 6 * n_valid
                valid_boxes[dst_off + 1] = bx0
                valid_boxes[dst_off + 2] = bx1
                valid_boxes[dst_off + 3] = all_meta[src_off + 3, peer + 1]
                valid_boxes[dst_off + 4] = all_meta[src_off + 4, peer + 1]
                valid_boxes[dst_off + 5] = all_meta[src_off + 5, peer + 1]
                valid_boxes[dst_off + 6] = all_meta[src_off + 6, peer + 1]
                n_valid += 1
            end
        end
        n_valid == 0 && continue

        sv_boxes = SVector{48, Float64}(ntuple(k -> valid_boxes[k], 48))
        mark_peer_subbox_halo_kernel!(backend)(
            flags_dev,
            owned_x, owned_y, owned_z,
            sv_boxes, Int32(n_valid),
            halo_width, w2,
            dom_xmin, dom_xmax, dom_ymin, dom_ymax, dom_zmin, dom_zmax,
            domain.periodic_x, domain.periodic_y, domain.periodic_z;
            ndrange = n_owned,
        )
        cnt = Int(sum(flags_dev))
        if cnt > 0
            ends_dev = cumsum(flags_dev)
            idx_dev = allocate_device(backend, Int32, cnt)
            scatter_flagged_indices_kernel!(backend)(idx_dev, flags_dev, ends_dev; ndrange = n_owned)
            free_device_array!(ends_dev)
            send_counts_all[peer + 1] = Int32(cnt)
            peer_idx_devs[peer + 1] = idx_dev
        end
    end
    if flags_dev !== nothing
        free_device_array!(flags_dev)
    end

    recv_counts_all = MPI.Alltoall(MPI.UBuffer(send_counts_all, 1), comm)

    send_ranks = Int32[]
    send_counts = Int32[]
    send_offsets = Int32[]
    s_off = Int32(0)
    for peer in 0:(n_ranks - 1)
        cnt = send_counts_all[peer + 1]
        cnt == Int32(0) && continue
        push!(send_ranks, Int32(peer))
        push!(send_counts, cnt)
        push!(send_offsets, s_off)
        s_off += cnt
    end
    total_send = Int(s_off)

    send_indices_dev = allocate_device(backend, Int32, total_send)
    for k in eachindex(send_ranks)
        peer = Int(send_ranks[k])
        cnt = Int(send_counts[k])
        off = Int(send_offsets[k])
        idx_dev = peer_idx_devs[peer + 1]
        copyto!(view(send_indices_dev, (off + 1):(off + cnt)), idx_dev)
        free_device_array!(idx_dev)
    end
    send_indices_host = total_send > 0 ? to_host(send_indices_dev) : Int32[]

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

    send_g = Vector{UInt64}(undef, total_send)
    @inbounds for i in 1:total_send
        send_g[i] = owned_gids[send_indices_host[i]]
    end
    halo_g = Vector{UInt64}(undef, n_halo)

    use_ca = !(backend isa CPU) && detect_cuda_aware_mpi()
    send_xyz_dev = total_send > 0 ? allocate_device(backend, Float64, 3 * total_send) : allocate_device(backend, Float64, 1)
    recv_xyz_dev = n_halo > 0 ? allocate_device(backend, Float64, 3 * n_halo) : allocate_device(backend, Float64, 1)

    if total_send > 0
        pack_halo_fields_kernel!(backend)(
            send_xyz_dev, send_indices_dev, (owned_x, owned_y, owned_z), Int32(3);
            ndrange = total_send,
        )
        synchronize_backend(backend)
    end

    reqs = MPI.Request[]
    if use_ca
        for k in eachindex(recv_ranks)
            cnt = Int(recv_counts[k]); off = Int(recv_offsets[k]); src = Int(recv_ranks[k])
            push!(reqs, MPI.Irecv!(view(recv_xyz_dev, (3 * off + 1):(3 * (off + cnt))), comm; source = src, tag = 711))
            push!(reqs, MPI.Irecv!(view(halo_g, (off + 1):(off + cnt)), comm; source = src, tag = 714))
        end
        for k in eachindex(send_ranks)
            cnt = Int(send_counts[k]); off = Int(send_offsets[k]); dst = Int(send_ranks[k])
            push!(reqs, MPI.Isend(view(send_xyz_dev, (3 * off + 1):(3 * (off + cnt))), comm; dest = dst, tag = 711))
            push!(reqs, MPI.Isend(view(send_g, (off + 1):(off + cnt)), comm; dest = dst, tag = 714))
        end
        if !isempty(reqs)
            MPI.Waitall(reqs)
        end
    else
        send_xyz_h = total_send > 0 ? to_host(send_xyz_dev) : Float64[]
        recv_xyz_h = Vector{Float64}(undef, 3 * n_halo)
        for k in eachindex(recv_ranks)
            cnt = Int(recv_counts[k]); off = Int(recv_offsets[k]); src = Int(recv_ranks[k])
            push!(reqs, MPI.Irecv!(view(recv_xyz_h, (3 * off + 1):(3 * (off + cnt))), comm; source = src, tag = 711))
            push!(reqs, MPI.Irecv!(view(halo_g, (off + 1):(off + cnt)), comm; source = src, tag = 714))
        end
        for k in eachindex(send_ranks)
            cnt = Int(send_counts[k]); off = Int(send_offsets[k]); dst = Int(send_ranks[k])
            push!(reqs, MPI.Isend(view(send_xyz_h, (3 * off + 1):(3 * (off + cnt))), comm; dest = dst, tag = 711))
            push!(reqs, MPI.Isend(view(send_g, (off + 1):(off + cnt)), comm; dest = dst, tag = 714))
        end
        if !isempty(reqs)
            MPI.Waitall(reqs)
        end
        if n_halo > 0
            copyto!(recv_xyz_dev, recv_xyz_h)
        end
    end
    free_device_array!(send_xyz_dev)

    n_total = n_owned + n_halo
    all_x_dev = allocate_device(backend, Float64, n_total)
    all_y_dev = allocate_device(backend, Float64, n_total)
    all_z_dev = allocate_device(backend, Float64, n_total)
    if n_owned > 0
        copyto!(view(all_x_dev, 1:n_owned), owned_x)
        copyto!(view(all_y_dev, 1:n_owned), owned_y)
        copyto!(view(all_z_dev, 1:n_owned), owned_z)
    end
    if n_halo > 0
        unpack_halo_fields_kernel!(backend)(
            (all_x_dev, all_y_dev, all_z_dev), recv_xyz_dev, Int32(n_owned), Int32(3);
            ndrange = n_halo,
        )
    end
    free_device_array!(recv_xyz_dev)

    return (
        all_x_dev = all_x_dev,
        all_y_dev = all_y_dev,
        all_z_dev = all_z_dev,
        n_halo = n_halo,
        halo_gids = halo_g,
        send_ranks = send_ranks,
        send_counts = send_counts,
        send_offsets = send_offsets,
        send_indices_host = send_indices_host,
        send_indices_dev = send_indices_dev,
        recv_ranks = recv_ranks,
        recv_counts = recv_counts,
        recv_offsets = recv_offsets,
    )
end

"""
    build_distributed_voronoi(backend, owned_x, owned_y, owned_z, owned_gids, domain, comm; sdf=EmptySDF(), mirror_band=0.0, initial_halo_width=0.0, max_expand_rounds=6, target_per_cell=4.0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES, chunk_size=DEFAULT_VORONOI_CHUNK_SIZE, keep_polyhedra=nothing) -> DistributedVoronoiMesh

Build an exact distributed 3D clipped Voronoi tessellation on `backend`
(`CPU()` or `CUDABackend()`) across `comm`.

Uses GPU-accelerated 2x2x2 octant sub-box halo discovery and multi-phase
security-radius halo expansion (`2 * R_max <= halo_width`) so every owned cell
`1:n_owned` receives an identical Voronoi polyhedron, volume, face area, and
neighbor connectivity to a single-rank run to machine precision (`< 1e-13`).
In compact streaming mode (`keep_polyhedra = false`, auto-enabled when
`n_owned > 16384` or `n_owned > chunk_size`), clips in chunks of `chunk_size`
cells and releases the polyhedron scratchpad immediately. All MPI communication
runs strictly on the Julia side via `MPI.jl`.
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
    chunk_size::Integer = DEFAULT_VORONOI_CHUNK_SIZE,
    keep_polyhedra::Union{Nothing, Bool} = nothing,
    extract_graph::Bool = true,
    spatial_index::Symbol = :auto,
    clipper_backend::Symbol = :auto,
)
    ox_dev = KernelAbstractions.get_backend(owned_x) == backend ? owned_x : to_device(backend, to_host(owned_x))
    oy_dev = KernelAbstractions.get_backend(owned_y) == backend ? owned_y : to_device(backend, to_host(owned_y))
    oz_dev = KernelAbstractions.get_backend(owned_z) == backend ? owned_z : to_device(backend, to_host(owned_z))
    og_h = Vector{UInt64}(owned_gids)

    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)
    n_owned = length(ox_dev)
    global_n_cells = Int64(MPI.Allreduce(Int64(n_owned), MPI.SUM, comm))
    all_counts = MPI.Allgather(Int64(n_owned), comm)
    owned_offset = rank == 0 ? Int64(0) : sum(all_counts[1:rank])

    h_est = if !has_unbounded_axis(domain) && global_n_cells > 0
        cbrt(domain_volume(domain) / Float64(global_n_cells))
    else
        loc_min_x = n_owned > 0 ? Float64(minimum(ox_dev)) : Inf
        loc_max_x = n_owned > 0 ? Float64(maximum(ox_dev)) : -Inf
        loc_min_y = n_owned > 0 ? Float64(minimum(oy_dev)) : Inf
        loc_max_y = n_owned > 0 ? Float64(maximum(oy_dev)) : -Inf
        loc_min_z = n_owned > 0 ? Float64(minimum(oz_dev)) : Inf
        loc_max_z = n_owned > 0 ? Float64(maximum(oz_dev)) : -Inf
        lx = is_unbounded_x(domain) ? max(MPI.Allreduce(loc_max_x, MPI.MAX, comm) - MPI.Allreduce(loc_min_x, MPI.MIN, comm), 1.0e-3) : (domain.xmax - domain.xmin)
        ly = is_unbounded_y(domain) ? max(MPI.Allreduce(loc_max_y, MPI.MAX, comm) - MPI.Allreduce(loc_min_y, MPI.MIN, comm), 1.0e-3) : (domain.ymax - domain.ymin)
        lz = is_unbounded_z(domain) ? max(MPI.Allreduce(loc_max_z, MPI.MAX, comm) - MPI.Allreduce(loc_min_z, MPI.MIN, comm), 1.0e-3) : (domain.zmax - domain.zmin)
        cbrt((lx * ly * lz) / Float64(max(global_n_cells, 1)))
    end

    eff_band = count_curved_components(sdf) > Int32(0) ? (mirror_band > 0.0 ? mirror_band : 3.0 * h_est) : 0.0
    halo_width = initial_halo_width > 0.0 ? initial_halo_width : max(2.75 * h_est, 2.5 * eff_band)

    eff_keep = if !extract_graph
        false
    elseif keep_polyhedra === nothing
        n_owned <= 16384 && (chunk_size <= 0 || n_owned <= Int(chunk_size))
    else
        keep_polyhedra
    end

    ws = eff_keep ? PolyhedronWorkspace(backend, n_owned; max_planes = max_planes, max_vertices = max_vertices) : nothing
    metrics = eff_keep ? PolyhedronMetrics(backend, n_owned; max_planes = max_planes) : nothing
    status = eff_keep ? zeros_device(backend, Int32, n_owned) : nothing

    local exch
    local compact_mesh
    rounds_done = Int32(0)

    for r in 1:Int(max_expand_rounds)
        rounds_done = Int32(r)
        if n_ranks == 1
            exch = (
                all_x_dev = copy(ox_dev),
                all_y_dev = copy(oy_dev),
                all_z_dev = copy(oz_dev),
                n_halo = 0,
                halo_gids = UInt64[],
                send_ranks = Int32[],
                send_counts = Int32[],
                send_offsets = Int32[],
                send_indices_host = Int32[],
                send_indices_dev = zeros_device(backend, Int32, 0),
                recv_ranks = Int32[],
                recv_counts = Int32[],
                recv_offsets = Int32[],
            )
        else
            exch = build_distributed_voronoi_halo_exchange(
                backend, ox_dev, oy_dev, oz_dev, og_h, domain, comm, halo_width,
            )
        end

        if eff_keep
            if n_owned > 0
                build_voronoi_cells!(
                    ws, metrics, status,
                    exch.all_x_dev, exch.all_y_dev, exch.all_z_dev, domain;
                    sdf = sdf,
                    mirror_band = eff_band,
                    target_per_cell = target_per_cell,
                    spatial_index = spatial_index,
                    clipper_backend = clipper_backend,
                )
                Int(maximum(abs.(status))) == 0 || error("Distributed Voronoi construction reported non-zero status on rank $rank.")
            end
            loc_rmax = n_owned > 0 ? sqrt(max(Float64(maximum(metrics.max_radius_sq)), 0.0)) : 0.0
        else
            compact_mesh = build_voronoi_compact(
                backend,
                exch.all_x_dev, exch.all_y_dev, exch.all_z_dev, domain;
                n_build = n_owned,
                sdf = sdf,
                mirror_band = eff_band,
                target_per_cell = target_per_cell,
                max_planes = max_planes,
                max_vertices = max_vertices,
                chunk_size = chunk_size,
                extract_graph = extract_graph,
                spatial_index = spatial_index,
                clipper_backend = clipper_backend,
            )
            loc_rmax = n_owned > 0 ? sqrt(max(Float64(maximum(compact_mesh.max_radius_sq)), 0.0)) : 0.0
        end

        n_ranks == 1 && break

        loc_req = 2.0 * loc_rmax + 2.0 * eff_band
        glob_req = Float64(MPI.Allreduce(loc_req, MPI.MAX, comm))
        if glob_req <= halo_width * (1.0 - 1.0e-6)
            break
        end
        halo_width = max(2.0 * halo_width, 1.25 * glob_req)
    end

    if eff_keep
        graph = extract_face_graph(ws, metrics)
        n_faces = Int(graph.n_faces)
        face_plane_d = zeros_device(backend, Float64, n_faces)
        if n_faces > 0
            extract_face_plane_d_kernel!(backend)(
                face_plane_d, graph.face_owner, graph.face_owner_plane, ws.plane_d;
                ndrange = n_faces,
            )
        end
        owned_cx = metrics.centroid_x
        owned_cy = metrics.centroid_y
        owned_cz = metrics.centroid_z
        owned_vol = metrics.volume
        cell_scale = copy(ws.cell_scale)
        max_radius_sq = copy(metrics.max_radius_sq)
        free_device_array!(status)
    else
        graph = compact_mesh.graph
        n_faces = Int(graph.n_faces)
        face_plane_d = compact_mesh.face_plane_d
        owned_cx = compact_mesh.centroid_x
        owned_cy = compact_mesh.centroid_y
        owned_cz = compact_mesh.centroid_z
        owned_vol = compact_mesh.volume
        cell_scale = compact_mesh.cell_scale
        max_radius_sq = compact_mesh.max_radius_sq
    end

    face_dist = zeros_device(backend, Float64, n_faces)
    if n_faces > 0
        compute_static_face_dist_compact_kernel!(backend)(
            face_dist,
            graph.face_tag,
            face_plane_d;
            ndrange = n_faces,
        )
    end

    n_halo = exch.n_halo
    n_total = n_owned + n_halo
    total_send = length(exch.send_indices_host)
    comm_bufs = HaloCommBuffers(backend, max(5 * total_send, 1), max(5 * n_halo, 1))

    halo = DistributedHaloMap{typeof(exch.send_indices_dev), typeof(comm_bufs.send_dev)}(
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
        exch.send_indices_dev,
        exch.recv_ranks,
        exch.recv_counts,
        exch.recv_offsets,
        comm_bufs,
    )

    cx = zeros_device(backend, Float64, n_total)
    cy = zeros_device(backend, Float64, n_total)
    cz = zeros_device(backend, Float64, n_total)
    vol = zeros_device(backend, Float64, n_total)
    if n_owned > 0
        copyto!(view(cx, 1:n_owned), owned_cx)
        copyto!(view(cy, 1:n_owned), owned_cy)
        copyto!(view(cz, 1:n_owned), owned_cz)
        copyto!(view(vol, 1:n_owned), owned_vol)
    end
    if extract_graph
        exchange_packed_halos!((cx, cy, cz, vol), halo)
    end

    return DistributedVoronoiMesh(
        ws, metrics, graph,
        exch.all_x_dev, exch.all_y_dev, exch.all_z_dev,
        cx, cy, cz, vol, face_dist,
        face_plane_d, cell_scale, max_radius_sq,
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
            ws.face_pstar_dissipation, ws.face_ma_loc, ws.face_energy_pstar_factor,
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
        blend_implicit_low_mach_dissipation!(ws, graph, config)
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
        apply_implicit_rhie_chow_coupling_kernel!(backend)(
            ws.face_dm_star, ws.face_weight, ws.face_pressure_coupling,
            ws.theta,
            ws.face_h_tilde, ws.face_u_tilde, ws.face_v_tilde, ws.face_w_tilde,
            ws.prim_star.rho, ws.prim_star.c,
            ws.fv_ws.prim.p,
            ws.fv_ws.grads.dp_dx, ws.fv_ws.grads.dp_dy, ws.fv_ws.grads.dp_dz,
            mesh.gen_x, mesh.gen_y, mesh.gen_z,
            mesh.centroid_x, mesh.centroid_y, mesh.centroid_z,
            graph.face_owner, graph.face_neighbor, graph.face_tag,
            graph.face_area, graph.face_nx, graph.face_ny, graph.face_nz,
            wn_arr, mesh.face_dist,
            config.fv.eos.mu, config.fv.ma_limit,
            config.rhie_chow_coeff, config.rhie_chow_mach_floor,
            dt, config.rhie_chow_time_scale == :acoustic;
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
    loc_max_theta, loc_max_cfl, loc_sum_theta, loc_sum_active, loc_max_psi = reduce_imex_face_stats(backend, ws, n_faces)
    loc_rr_b, _ = pcg_local_reduce_rr_sumr(backend, ws.pcg_ws, ws.b_lin, ws.helmholtz_diag, n_owned, false)
    sum_buf = Float64[loc_rr_b, loc_sum_theta, loc_sum_active]
    MPI.Allreduce!(sum_buf, MPI.SUM, comm)
    b_lin_norm = sqrt(max(0.0, sum_buf[1]))
    sum_theta = sum_buf[2]
    sum_active = sum_buf[3]

    max_buf = Float64[loc_max_theta, loc_max_cfl, loc_max_psi]
    MPI.Allreduce!(max_buf, MPI.MAX, comm)
    max_theta = max_buf[1]
    max_cfl = max_buf[2]
    max_psi = max_buf[3]

    prec_choice = resolve_preconditioner_choice(
        config.preconditioner,
        halo.global_n_cells;
        is_imex = true,
        max_theta = max_theta,
        max_cfl_a = max_cfl,
    )
    amg_prec = if prec_choice == :amg && b_lin_norm > config.pcg_atol
        cand = build_amg_hierarchy(
            graph,
            ws.face_weight,
            ws.helmholtz_diag;
            n_owned = n_owned,
            n_total = n_total,
            config = config.amg_config,
            zero_mean = false,
            halo = halo,
            comm = comm,
        )
        if amg_is_degenerate_single_level(cand)
            free_amg_hierarchy!(cand)
            nothing
        else
            cand
        end
    else
        nothing
    end
    use_flex = (amg_prec !== nothing) && (config.amg_config.cycle == :kcycle)
    apply_H_eff! = amg_prec !== nothing ? ((y, v) -> apply_amg_matrix!(y, v, amg_prec.levels[1].mat)) : apply_H!

    pcg_res = solve_distributed_pcg!(
        ws.delta_p,
        apply_H_eff!,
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
        preconditioner = amg_prec,
        flexible = use_flex,
    )
    if amg_prec !== nothing
        free_amg_hierarchy!(amg_prec)
    end

    if n_faces > 0
        compute_imex_stage_b_fluxes_kernel!(backend)(
            ws.face_dm,
            ws.corr_rho, ws.corr_rhou, ws.corr_rhov, ws.corr_rhow, ws.corr_rhoE,
            ws.delta_p, ws.theta,
            ws.face_u_tilde, ws.face_v_tilde, ws.face_w_tilde, ws.face_H_tilde, ws.face_dm_star,
            ws.prim_star.c,
            graph.face_owner, graph.face_neighbor, graph.face_tag,
            graph.face_area, graph.face_nx, graph.face_ny, graph.face_nz,
            wn_arr, ws.face_pressure_coupling, config.fv.wall_bc, dt;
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

    loc_dp_max = n_owned > 0 ? Float64(maximum(abs, view(ws.delta_p, 1:n_owned))) : 0.0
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
    build_distributed_moving_voronoi_step(backend, owned_x, owned_y, owned_z, owned_vx, owned_vy, owned_vz, owned_gids, dt, domain, comm; sdf_start=EmptySDF(), sdf_end=sdf_start, mirror_band=0.0, pcg_rtol=1.0e-15, pcg_max_iters=0, max_planes=DEFAULT_MAX_PLANES, max_vertices=DEFAULT_MAX_VERTICES, chunk_size=DEFAULT_VORONOI_CHUNK_SIZE, keep_polyhedra=false, mesh_start_cached=nothing) -> NamedTuple

Advance owned generators over `dt` under `(owned_vx, owned_vy, owned_vz)`, build
exact start (reusing `mesh_start_cached` when provided), midpoint, and end
distributed 3D Voronoi tessellations across MPI ranks using compact chunked
streaming, and reconcile exact skew-symmetric 3D swept volumes via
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
    chunk_size::Integer = DEFAULT_VORONOI_CHUNK_SIZE,
    keep_polyhedra::Bool = false,
    mesh_start_cached::Union{Nothing, DistributedVoronoiMesh} = nothing,
    spatial_index::Symbol = :auto,
    clipper_backend::Symbol = :auto,
    preconditioner::Symbol = :auto,
    amg_config::AMGConfig = AMGConfig(),
)
    dt > 0.0 || error("build_distributed_moving_voronoi_step requires dt > 0.")
    sdf_mid = interpolate_sdf(sdf_start, sdf_end, 0.5)

    ox_start_dev = KernelAbstractions.get_backend(owned_x) == backend ? owned_x : to_device(backend, to_host(owned_x))
    oy_start_dev = KernelAbstractions.get_backend(owned_y) == backend ? owned_y : to_device(backend, to_host(owned_y))
    oz_start_dev = KernelAbstractions.get_backend(owned_z) == backend ? owned_z : to_device(backend, to_host(owned_z))
    ovx_dev = KernelAbstractions.get_backend(owned_vx) == backend ? owned_vx : to_device(backend, to_host(owned_vx))
    ovy_dev = KernelAbstractions.get_backend(owned_vy) == backend ? owned_vy : to_device(backend, to_host(owned_vy))
    ovz_dev = KernelAbstractions.get_backend(owned_vz) == backend ? owned_vz : to_device(backend, to_host(owned_vz))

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
            sdf_mid = sdf_mid,
            sdf_end = sdf_end,
        )
    end

    mesh_start = if mesh_start_cached !== nothing
        mesh_start_cached
    else
        build_distributed_voronoi(
            backend, ox_start_dev, oy_start_dev, oz_start_dev, owned_gids, domain, comm;
            sdf = sdf_start, mirror_band = mirror_band, max_planes = max_planes, max_vertices = max_vertices,
            chunk_size = chunk_size, keep_polyhedra = keep_polyhedra, extract_graph = false,
            spatial_index = spatial_index, clipper_backend = clipper_backend,
        )
    end
    mesh_mid = build_distributed_voronoi(
        backend, ox_mid_dev, oy_mid_dev, oz_mid_dev, owned_gids, domain, comm;
        sdf = sdf_mid, mirror_band = mirror_band, max_planes = max_planes, max_vertices = max_vertices,
        chunk_size = chunk_size, keep_polyhedra = keep_polyhedra, extract_graph = true,
        spatial_index = spatial_index, clipper_backend = clipper_backend,
    )
    mesh_end = build_distributed_voronoi(
        backend, ox_end_dev, oy_end_dev, oz_end_dev, owned_gids, domain, comm;
        sdf = sdf_end, mirror_band = mirror_band, max_planes = max_planes, max_vertices = max_vertices,
        chunk_size = chunk_size, keep_polyhedra = keep_polyhedra, extract_graph = false,
        spatial_index = spatial_index, clipper_backend = clipper_backend,
    )

    halo = mesh_mid.halo
    graph_mid = mesh_mid.graph
    n_total = Int(halo.n_total)
    n_faces = Int(graph_mid.n_faces)

    disp_x = zeros_device(backend, Float64, n_total)
    disp_y = zeros_device(backend, Float64, n_total)
    disp_z = zeros_device(backend, Float64, n_total)
    vol_start = zeros_device(backend, Float64, n_total)
    vol_end = zeros_device(backend, Float64, n_total)
    if n_owned > 0
        copyto!(view(disp_x, 1:n_owned), odisp_x_dev)
        copyto!(view(disp_y, 1:n_owned), odisp_y_dev)
        copyto!(view(disp_z, 1:n_owned), odisp_z_dev)
        copyto!(view(vol_start, 1:n_owned), view(mesh_start.volume, 1:n_owned))
        copyto!(view(vol_end, 1:n_owned), view(mesh_end.volume, 1:n_owned))
    end
    exchange_packed_halos!((disp_x, disp_y, disp_z, vol_start, vol_end), halo)

    face_swept_vol = zeros_device(backend, Float64, max(n_faces, 1))
    face_wn = zeros_device(backend, Float64, max(n_faces, 1))
    face_dist = zeros_device(backend, Float64, max(n_faces, 1))
    lap_weight = zeros_device(backend, Float64, max(n_faces, 1))
    bnd_priority = zeros_device(backend, UInt8, max(n_faces, 1))

    if n_faces > 0
        compute_baseline_swept_volumes_compact_kernel!(backend)(
            face_swept_vol,
            face_dist,
            lap_weight,
            bnd_priority,
            graph_mid.face_owner,
            graph_mid.face_neighbor,
            graph_mid.face_tag,
            graph_mid.face_area,
            graph_mid.face_nx,
            graph_mid.face_ny,
            graph_mid.face_nz,
            graph_mid.face_cx,
            graph_mid.face_cy,
            graph_mid.face_cz,
            mesh_mid.face_plane_d,
            mesh_mid.cell_scale,
            mesh_mid.max_radius_sq,
            mesh_mid.gen_x,
            mesh_mid.gen_y,
            mesh_mid.gen_z,
            disp_x,
            disp_y,
            disp_z,
            mesh_mid.gen_x,
            mesh_mid.gen_y,
            mesh_mid.gen_z,
            mesh_mid.gen_x,
            mesh_mid.gen_y,
            mesh_mid.gen_z,
            graph_mid.cell_face_offsets,
            graph_mid.cell_face_ids,
            zeros_device(backend, Int32, n_faces),
            dt,
            sdf_start,
            sdf_mid,
            sdf_end,
            false,
            0.0, 0.0, 0.0,
            wall_ghost_periodicity(domain)...,
            false;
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
    prec_choice = resolve_preconditioner_choice(preconditioner, halo.global_n_cells; is_imex = false)
    amg_prec = if prec_choice == :amg
        build_amg_hierarchy(
            graph_mid,
            lap_weight,
            diag;
            n_owned = n_owned,
            n_total = n_total,
            config = amg_config,
            zero_mean = true,
            halo = halo,
            comm = comm,
        )
    else
        nothing
    end
    apply_L_eff! = amg_prec !== nothing ? ((y, v) -> apply_amg_matrix!(y, v, amg_prec.levels[1].mat)) : apply_L!
    pcg_res = solve_distributed_pcg!(
        psi, apply_L_eff!, exch_fn!, rhs, diag, pcg_ws, n_owned, comm;
        rtol = pcg_rtol, atol = 1.0e-15, max_iters = max_it, zero_mean = true,
        preconditioner = amg_prec,
        flexible = (amg_prec !== nothing && amg_config.cycle == :kcycle),
    )
    if amg_prec !== nothing
        free_amg_hierarchy!(amg_prec)
    end
    free_pcg_workspace!(pcg_ws)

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

"""
    compute_resolution_field!(field, state, mesh::DistributedVoronoiMesh, eos, base_flow, domain, sdf, config; prim=nothing, grads=nothing, mu_t=nothing, face_wn=nothing, wall_bc=NoSlipAdiabaticWallBC(), update_hysteresis=true, global_max_cells=nothing) -> ResolutionField

Evaluate the `L_ref`-free physics-driven resolution metric across MPI ranks on a
`DistributedVoronoiMesh`. All cross-rank exchanges (`prim`, `grads`, wall BL
sweeps, Bellman-Ford Lipschitz gradation, `U_scale`, global `N_pred`, and global
`budget_scale`) execute strictly on the Julia side via `MPI.jl`, matching single-rank
execution to machine precision.
"""
function compute_resolution_field!(
    field::ResolutionField,
    state::EulerState,
    mesh::DistributedVoronoiMesh,
    eos::IdealGasEOS,
    base_flow::BaseFlowState,
    domain::AbstractDomain,
    sdf::AbstractFluidSDF,
    config::ResolutionConfig;
    prim::Union{Nothing, PrimitiveState} = nothing,
    grads::Union{Nothing, PrimitiveGradients} = nothing,
    mu_t::Union{Nothing, AbstractVector{Float64}} = nothing,
    face_wn::Union{Nothing, AbstractVector{Float64}} = nothing,
    wall_bc::AbstractWallBC = NoSlipAdiabaticWallBC(),
    update_hysteresis::Bool = true,
    global_max_cells::Union{Nothing, Real} = nothing,
)
    halo = mesh.halo
    graph = mesh.graph
    n_faces = Int(graph.n_faces)
    backend = KernelAbstractions.get_backend(mesh.gen_x)
    wn_arr = face_wn === nothing ? zeros_device(backend, Float64, max(n_faces, 1)) : face_wn
    zero_disp = zeros_device(backend, Float64, max(Int(halo.n_total), 1))
    empty_pcg = PCGResult(true, Int32(0), 0.0, 0.0, 0.0)
    empty_topo = FaceTopologyStats(
        Int32(n_faces), Int32(n_faces), Int32(n_faces),
        Int32(n_faces), Int32(0), Int32(0), Int32(0), Int32(0),
    )
    step_view = MovingVoronoiStep(
        1.0,
        mesh.gen_x, mesh.gen_y, mesh.gen_z,
        mesh.gen_x, mesh.gen_y, mesh.gen_z,
        mesh.gen_x, mesh.gen_y, mesh.gen_z,
        zero_disp, zero_disp, zero_disp,
        mesh.volume, mesh.volume, mesh.volume,
        mesh.centroid_x, mesh.centroid_y, mesh.centroid_z,
        graph,
        wn_arr,
        wn_arr,
        mesh.face_dist,
        0.0,
        empty_pcg,
        empty_topo,
    )
    return compute_resolution_field!(
        field,
        state,
        step_view,
        eos,
        base_flow,
        domain,
        sdf,
        config;
        prim = prim,
        grads = grads,
        mu_t = mu_t,
        wall_bc = wall_bc,
        update_hysteresis = update_hysteresis,
        halo = halo,
        comm = halo.comm,
        n_owned = Int(halo.n_owned),
        global_max_cells = global_max_cells,
    )
end

"""
    compute_distributed_recycle_budget(n_owned_local, n_pred_local, max_cells_per_rank, comm; global_max_cells=nothing, rebalance_threshold=1.15) -> NamedTuple

Aggregate per-rank active cell counts and continuous predicted cell counts
`N_pred` strictly on the Julia side via `MPI.jl`, returning per-rank generator
recycling caps, global headroom, load imbalance ratio, and SFC rebalance trigger
readiness for distributed active-set execution.
"""
function compute_distributed_recycle_budget(
    n_owned_local::Integer,
    n_pred_local::Real,
    max_cells_per_rank::Integer,
    comm::MPI.Comm;
    global_max_cells::Union{Nothing, Integer} = nothing,
    rebalance_threshold::Real = 1.15,
)
    max_cells_per_rank >= 1 || throw(ArgumentError("max_cells_per_rank must be >= 1."))
    Float64(rebalance_threshold) > 1.0 || throw(ArgumentError("rebalance_threshold must be > 1."))

    n_ranks = MPI.Comm_size(comm)
    loc_i64 = Int64(n_owned_local)
    n_owned_global = Int64(MPI.Allreduce(loc_i64, MPI.SUM, comm))
    n_owned_max = Int64(MPI.Allreduce(loc_i64, MPI.MAX, comm))
    n_pred_global = Float64(MPI.Allreduce(Float64(n_pred_local), MPI.SUM, comm))

    cap_rank = Int64(max_cells_per_rank)
    cap_global = global_max_cells === nothing ? cap_rank * Int64(n_ranks) : Int64(global_max_cells)
    cap_global >= 1 || throw(ArgumentError("global_max_cells must be >= 1."))

    mean_owned = Float64(n_owned_global) / Float64(max(n_ranks, 1))
    imbalance_ratio = mean_owned > 0.0 ? Float64(n_owned_max) / mean_owned : 1.0
    local_deficit = max(Int64(0), loc_i64 - cap_rank)
    global_headroom = max(Int64(0), cap_global - n_owned_global)
    any_over_cap = n_owned_max > cap_rank
    needs_rebalance = (n_ranks > 1) && (any_over_cap || imbalance_ratio > Float64(rebalance_threshold))
    per_rank_cap = min(cap_rank, cap_global)

    return (
        n_owned_local = loc_i64,
        n_owned_global = n_owned_global,
        n_owned_max = n_owned_max,
        n_pred_local = Float64(n_pred_local),
        n_pred_global = n_pred_global,
        max_cells_per_rank = cap_rank,
        max_cells_global = cap_global,
        per_rank_cap = per_rank_cap,
        local_deficit = local_deficit,
        global_headroom = global_headroom,
        imbalance_ratio = imbalance_ratio,
        needs_rebalance = needs_rebalance,
    )
end
