const AMG_REDUCE_BLOCK_SIZE = 256
const AMG_REDUCE_MAX_BLOCKS = 64

"""
    AMGConfig

Configuration for the pure-Julia GPU-native Unsmoothed Aggregation Algebraic
Multigrid (`AMGHierarchy`) preconditioner.

Fields:
- `cycle`: `:kcycle` (Notay AGMG 2-step Krylov coarse acceleration, default) or `:vcycle`
- `smoother`: `:chebyshev` (degree-2 polynomial smoother on `[cheb_lower_ratio * lmax, lmax]`, default) or `:jacobi`
- `aggr_passes`: number of GPU heavy-edge pairwise matching passes per coarsening level (`1`, `2` double-pairwise default, or `3` triple-pairwise)
- `matching_rounds`: handshake rounds per pairwise pass (default `4`)
- `strength_theta`: strong-connection edge weight threshold relative to row maximum (default `0.25`)
- `diag_drop_factor`: drop rows with `diag_excess >= diag_drop_factor * off_diag_sum` from coarse levels (default `10.0`)
- `cheb_lower_ratio`: lower spectral bound fraction for degree-2 Chebyshev smoother (default `0.25`)
- `jacobi_omega`: relaxation weight when `smoother == :jacobi` (default `0.75`)
- `coarse_direct_threshold`: coarsest DOF threshold solved directly via dense Cholesky (default `128`)
- `cpu_coarse_threshold`: GPU-to-CPU coarse tail handoff threshold (default `4096`)
- `agglomerate_threshold`: distributed global DOF threshold agglomerated onto local CPU hierarchies via `MPI.Allgatherv` (default `512`)
- `max_levels`: maximum number of multigrid levels (default `12`)
"""
struct AMGConfig
    cycle::Symbol
    smoother::Symbol
    aggr_passes::Int32
    matching_rounds::Int32
    strength_theta::Float64
    diag_drop_factor::Float64
    cheb_lower_ratio::Float64
    jacobi_omega::Float64
    coarse_direct_threshold::Int32
    cpu_coarse_threshold::Int32
    agglomerate_threshold::Int32
    max_levels::Int32
end

function AMGConfig(;
    cycle::Symbol = :kcycle,
    smoother::Symbol = :chebyshev,
    aggr_passes::Integer = 2,
    matching_rounds::Integer = 4,
    strength_theta::Real = 0.25,
    diag_drop_factor::Real = 10.0,
    cheb_lower_ratio::Real = 0.25,
    jacobi_omega::Real = 0.75,
    coarse_direct_threshold::Integer = 128,
    cpu_coarse_threshold::Integer = 4096,
    agglomerate_threshold::Integer = 512,
    max_levels::Integer = 12,
)
    cycle in (:kcycle, :vcycle) ||
        throw(ArgumentError("Unsupported AMGConfig cycle=$(repr(cycle)). Expected :kcycle or :vcycle."))
    smoother in (:chebyshev, :jacobi) ||
        throw(ArgumentError("Unsupported AMGConfig smoother=$(repr(smoother)). Expected :chebyshev or :jacobi."))
    aggr_passes in (1, 2, 3) ||
        throw(ArgumentError("AMGConfig requires aggr_passes in (1, 2, 3)."))
    matching_rounds >= 1 ||
        throw(ArgumentError("AMGConfig requires matching_rounds >= 1."))
    0.0 <= Float64(strength_theta) < 1.0 ||
        throw(ArgumentError("AMGConfig requires 0.0 <= strength_theta < 1.0."))
    Float64(diag_drop_factor) > 0.0 ||
        throw(ArgumentError("AMGConfig requires diag_drop_factor > 0."))
    0.0 < Float64(cheb_lower_ratio) < 1.0 ||
        throw(ArgumentError("AMGConfig requires 0.0 < cheb_lower_ratio < 1.0."))
    0.0 < Float64(jacobi_omega) < 2.0 ||
        throw(ArgumentError("AMGConfig requires 0.0 < jacobi_omega < 2.0."))
    coarse_direct_threshold >= 2 ||
        throw(ArgumentError("AMGConfig requires coarse_direct_threshold >= 2."))
    cpu_coarse_threshold >= coarse_direct_threshold ||
        throw(ArgumentError("AMGConfig requires cpu_coarse_threshold >= coarse_direct_threshold."))
    agglomerate_threshold >= coarse_direct_threshold ||
        throw(ArgumentError("AMGConfig requires agglomerate_threshold >= coarse_direct_threshold."))
    max_levels >= 1 ||
        throw(ArgumentError("AMGConfig requires max_levels >= 1."))
    return AMGConfig(
        cycle,
        smoother,
        Int32(aggr_passes),
        Int32(matching_rounds),
        Float64(strength_theta),
        Float64(diag_drop_factor),
        Float64(cheb_lower_ratio),
        Float64(jacobi_omega),
        Int32(coarse_direct_threshold),
        Int32(cpu_coarse_threshold),
        Int32(agglomerate_threshold),
        Int32(max_levels),
    )
end

"""
    AMGLevelMatrix{VI, VF}

Symmetric M-matrix CSR representation on one AMG level with off-diagonal
entries `(row_ptr, col_idx, edge_weight)` spanning owned rows `1:n_owned` and
columns `1:n_total`, diagonal entries `diag`, non-negative diagonal excess
`diag_excess`, and precomputed Chebyshev smoothing weights `(omega1, omega2)`.
"""
struct AMGLevelMatrix{VI <: AbstractVector{Int32}, VF <: AbstractVector{Float64}}
    n_owned::Int32
    n_total::Int32
    nnz_off::Int32
    row_ptr::VI
    col_idx::VI
    edge_weight::VF
    diag::VF
    diag_excess::VF
    inv_diag::VF
    omega1::Float64
    omega2::Float64
end

"""
    AMGProlongation{VI}

Piecewise-constant boolean aggregation prolongation `P` storing fine-to-coarse
mapping `agg_id[1:n_fine_total]` and sorted atomic-free coarse-to-fine CSR
`(agg_ptr, agg_members)` for owned aggregates `1:n_coarse_owned`.
"""
struct AMGProlongation{VI <: AbstractVector{Int32}}
    n_fine_owned::Int32
    n_fine_total::Int32
    n_coarse_owned::Int32
    n_coarse_total::Int32
    agg_id::VI
    agg_ptr::VI
    agg_members::VI
end

"""
    AMGCoarseDirect

Host dense Cholesky (or regularized fallback) direct solver for the coarsest
AMG level (`n <= coarse_direct_threshold`).
"""
struct AMGCoarseDirect{F}
    n::Int32
    n_active::Int32
    zero_mean::Bool
    active_mask::Vector{Bool}
    factor::F
    rhs_buf::Vector{Float64}
    sol_buf::Vector{Float64}
end

"""
    AMGLevel{VI, VF, HM}

Single distributed or local level of an `AMGHierarchy`, bundling the CSR
operator `mat`, optional prolongation `prolong` to the next coarser level,
optional `DistributedHaloMap` `halo`, and preallocated Krylov/smoother buffers.
"""
struct AMGLevel{VI <: AbstractVector{Int32}, VF <: AbstractVector{Float64}, HM}
    mat::AMGLevelMatrix{VI, VF}
    prolong::Union{Nothing, AMGProlongation{VI}}
    halo::HM
    global_n::Int64
    r_buf::VF
    tmp_buf::VF
    x_buf::VF
    b_buf::VF
    c1_buf::VF
    v1_buf::VF
    c2_buf::VF
    v2_buf::VF
    t_buf::VF
end

"""
    AMGAgglomeratedTail

Replicated CPU `AMGHierarchy` invoked via `MPI.Allgatherv!` when the global
coarse DOF count falls below `AMGConfig.agglomerate_threshold`.
"""
struct AMGAgglomeratedTail{H, C}
    local_amg::H
    comm::C
    rank_offset::Int32
    n_local::Int32
    global_n::Int32
    rank_counts::Vector{Int32}
    rank_displs::Vector{Int32}
    rhs_loc_host::Vector{Float64}
    sol_loc_host::Vector{Float64}
    rhs_glob::Vector{Float64}
    sol_glob::Vector{Float64}
end

"""
    AMGCpuTail{H}

Host CPU `AMGHierarchy` tail used by single-GPU hierarchies once coarse DOFs
drop below `AMGConfig.cpu_coarse_threshold`, eliminating CUDA kernel-launch
and synchronization overhead on tiny coarse levels.
"""
struct AMGCpuTail{H}
    local_amg::H
    n::Int32
    kcycle_entry::Bool
    rhs_host::Vector{Float64}
    sol_host::Vector{Float64}
end

"""
    AMGHierarchy{VI, VF, HM, CD, CT, AT, C}

Multi-level pure-Julia GPU Aggregation AMG preconditioner supporting single-GPU
and Julia-side `MPI.jl` distributed execution for both strictly SPD (IMEX
Helmholtz, unbounded GCL) and singular zero-mean (enclosed GCL) operators.
"""
struct AMGHierarchy{
    VI <: AbstractVector{Int32},
    VF <: AbstractVector{Float64},
    HM,
    CD,
    CT,
    AT,
    C,
}
    config::AMGConfig
    zero_mean::Bool
    comm::C
    levels::Vector{AMGLevel{VI, VF, HM}}
    coarse_direct::CD
    cpu_tail::CT
    agglomerated_tail::AT
    red_dev::VF
    red_host::Vector{Float64}
    level_parity_offset::Int32
end

@inline function amg_is_degenerate_single_level(amg::AMGHierarchy)
    return length(amg.levels) <= 1 &&
           amg.coarse_direct === nothing &&
           amg.cpu_tail === nothing &&
           amg.agglomerated_tail === nothing
end

"""
    free_amg_hierarchy!(amg::AMGHierarchy)

Eagerly release all GPU device arrays owned by `amg` back to the allocator
pool, acting as a no-op on CPU host arrays.
"""
function free_amg_hierarchy!(amg::AMGHierarchy)
    for lvl in amg.levels
        m = lvl.mat
        free_device_array!(m.row_ptr)
        free_device_array!(m.col_idx)
        free_device_array!(m.edge_weight)
        free_device_array!(m.diag)
        free_device_array!(m.diag_excess)
        free_device_array!(m.inv_diag)
        if lvl.prolong !== nothing
            free_device_array!(lvl.prolong.agg_id)
            free_device_array!(lvl.prolong.agg_ptr)
            free_device_array!(lvl.prolong.agg_members)
        end
        length(lvl.r_buf) > 0 && free_device_array!(lvl.r_buf)
        length(lvl.tmp_buf) > 0 && free_device_array!(lvl.tmp_buf)
        length(lvl.x_buf) > 0 && free_device_array!(lvl.x_buf)
        length(lvl.b_buf) > 0 && free_device_array!(lvl.b_buf)
        length(lvl.c1_buf) > 0 && free_device_array!(lvl.c1_buf)
        length(lvl.v1_buf) > 0 && free_device_array!(lvl.v1_buf)
        length(lvl.c2_buf) > 0 && free_device_array!(lvl.c2_buf)
        length(lvl.v2_buf) > 0 && free_device_array!(lvl.v2_buf)
        length(lvl.t_buf) > 0 && free_device_array!(lvl.t_buf)
    end
    free_device_array!(amg.red_dev)
    return nothing
end

@inline function amg_edge_hash(u::Int32, v::Int32)
    a = u < v ? UInt32(u) : UInt32(v)
    b = u < v ? UInt32(v) : UInt32(u)
    h = (a * UInt32(0x9e3779b1)) ⊻ (b * UInt32(0x85ebca6b))
    h = (h ⊻ (h >> 16)) * UInt32(0x7feb352d)
    h = (h ⊻ (h >> 15)) * UInt32(0x846ca68b)
    return h ⊻ (h >> 16)
end

@inline function amg_is_better_edge(
    w::Float64,
    h::UInt32,
    best_w::Float64,
    best_h::UInt32,
)
    tol = 1.0e-12 * max(w, best_w)
    return (w > best_w + tol) || (abs(w - best_w) <= tol && h > best_h)
end

@inline function amg_chebyshev_weights(lmax::Float64, lower_ratio::Float64)
    lb = max(lmax, 1.0e-12)
    la = lower_ratio * lb
    mid = 0.5 * (lb + la)
    half = 0.5 * (lb - la) * 0.7071067811865476
    t1 = mid + half
    t2 = mid - half
    return (1.0 / t1, 1.0 / t2)
end

@inline function device_last_int(arr::AbstractVector{<:Integer})
    n = length(arr)
    n == 0 && return 0
    if arr isa Vector
        return @inbounds Int(arr[n])
    end
    return Int(Array(view(arr, n:n))[1])
end

@kernel function amg_count_level0_offdiag_kernel!(
    row_counts,
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_weight),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        cnt = Int32(0)
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && face_weight[f] > 0.0
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c
                    cnt += Int32(1)
                end
            end
        end
        row_counts[c] = Int64(cnt)
    end
end

@kernel function amg_fill_level0_csr_kernel!(
    col_idx,
    edge_weight,
    diag_out,
    diag_excess,
    inv_diag,
    @Const(row_ptr),
    @Const(diag_in),
    @Const(cell_face_offsets),
    @Const(cell_face_ids),
    @Const(cell_face_sign),
    @Const(face_owner),
    @Const(face_neighbor),
    @Const(face_tag),
    @Const(face_weight),
)
    c = Int32(@index(Global))
    @inbounds begin
        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        pos = row_ptr[c]
        off_sum = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            w = face_weight[f]
            if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && w > 0.0
                nbr = cell_face_sign[idx] > Int8(0) ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c
                    col_idx[pos] = nbr
                    edge_weight[pos] = w
                    pos += Int32(1)
                    off_sum += w
                end
            end
        end
        dc = diag_in[c]
        diag_out[c] = dc
        diag_excess[c] = max(0.0, dc - off_sum)
        inv_diag[c] = dc > 0.0 ? (1.0 / dc) : 0.0
    end
end

@kernel function amg_build_row_ptr_from_ends_kernel!(row_ptr, @Const(row_ends))
    c = Int32(@index(Global))
    @inbounds begin
        if c == Int32(1)
            row_ptr[1] = Int32(1)
        end
        row_ptr[c + Int32(1)] = Int32(row_ends[c]) + Int32(1)
    end
end

"""
    build_amg_level0_from_graph(graph, face_weight, diag; n_owned=Int(graph.n_cells), n_total=length(diag), config=AMGConfig()) -> AMGLevelMatrix

Extract the level-0 off-diagonal symmetric M-matrix CSR operator directly from
a `FaceGraph`, positive face weights `face_weight`, and cell diagonal `diag`.
"""
function build_amg_level0_from_graph(
    graph::FaceGraph,
    face_weight::AbstractVector{Float64},
    diag::AbstractVector{Float64};
    n_owned::Integer = Int(graph.n_cells),
    n_total::Integer = max(Int(n_owned), length(diag)),
    config::AMGConfig = AMGConfig(),
)
    backend = KernelAbstractions.get_backend(diag)
    no = Int(n_owned)
    nt = max(Int(n_total), no)
    w1, w2 = amg_chebyshev_weights(2.0, config.cheb_lower_ratio)

    if backend isa CPU
        row_ptr = Vector{Int32}(undef, no + 1)
        diag_out = zeros(Float64, max(nt, 1))
        diag_excess = Vector{Float64}(undef, max(no, 1))
        inv_diag = Vector{Float64}(undef, max(no, 1))
        row_ptr[1] = Int32(1)
        cfo = graph.cell_face_offsets
        cfi = graph.cell_face_ids
        cfs = graph.cell_face_sign
        fown = graph.face_owner
        fnbr = graph.face_neighbor
        ftag = graph.face_tag
        nnz_off = 0
        @inbounds for c in 1:no
            s = Int(cfo[c])
            e = Int(cfo[c + 1]) - 1
            cnt = 0
            for idx in s:e
                f = Int(cfi[idx])
                tag = ftag[f]
                if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && face_weight[f] > 0.0
                    nbr = cfs[idx] > Int8(0) ? Int(fnbr[f]) : Int(fown[f])
                    if nbr > 0 && nbr != c
                        cnt += 1
                    end
                end
            end
            nnz_off += cnt
            row_ptr[c + 1] = Int32(nnz_off + 1)
        end
        col_idx = Vector{Int32}(undef, max(nnz_off, 1))
        edge_weight = Vector{Float64}(undef, max(nnz_off, 1))
        if nnz_off == 0
            col_idx[1] = Int32(1)
            edge_weight[1] = 0.0
        end
        @inbounds for c in 1:no
            s = Int(cfo[c])
            e = Int(cfo[c + 1]) - 1
            pos = Int(row_ptr[c])
            off_sum = 0.0
            for idx in s:e
                f = Int(cfi[idx])
                tag = ftag[f]
                w = face_weight[f]
                if (tag == FACE_INTERIOR || tag == FACE_PERIODIC) && w > 0.0
                    nbr = cfs[idx] > Int8(0) ? Int(fnbr[f]) : Int(fown[f])
                    if nbr > 0 && nbr != c
                        col_idx[pos] = Int32(nbr)
                        edge_weight[pos] = w
                        pos += 1
                        off_sum += w
                    end
                end
            end
            dc = diag[c]
            diag_out[c] = dc
            diag_excess[c] = max(0.0, dc - off_sum)
            inv_diag[c] = dc > 0.0 ? (1.0 / dc) : 0.0
        end
        if no == 0
            diag_excess[1] = 0.0
            inv_diag[1] = 0.0
        end
        return AMGLevelMatrix{Vector{Int32}, Vector{Float64}}(
            Int32(no),
            Int32(nt),
            Int32(nnz_off),
            row_ptr,
            col_idx,
            edge_weight,
            diag_out,
            diag_excess,
            inv_diag,
            w1,
            w2,
        )
    end

    row_ptr = allocate_device(backend, Int32, no + 1)
    diag_out = nt > no ? zeros_device(backend, Float64, max(nt, 1)) : allocate_device(backend, Float64, max(nt, 1))
    diag_excess = no > 0 ? allocate_device(backend, Float64, no) : zeros_device(backend, Float64, 1)
    inv_diag = no > 0 ? allocate_device(backend, Float64, no) : zeros_device(backend, Float64, 1)

    nnz_off = 0
    if no > 0
        row_counts = allocate_device(backend, Int64, no)
        amg_count_level0_offdiag_kernel!(backend, 256)(
            row_counts,
            graph.cell_face_offsets,
            graph.cell_face_ids,
            graph.cell_face_sign,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            face_weight;
            ndrange = no,
        )
        row_ends = cumsum(row_counts)
        nnz_off = device_last_int(row_ends)
        amg_build_row_ptr_from_ends_kernel!(backend, 256)(row_ptr, row_ends; ndrange = no)
        free_device_array!(row_counts)
        free_device_array!(row_ends)
    else
        copyto!(row_ptr, 1, Int32[1], 1, 1)
    end

    col_idx = allocate_device(backend, Int32, max(nnz_off, 1))
    edge_weight = nnz_off > 0 ? allocate_device(backend, Float64, nnz_off) : zeros_device(backend, Float64, 1)

    if no > 0
        amg_fill_level0_csr_kernel!(backend, 256)(
            col_idx,
            edge_weight,
            diag_out,
            diag_excess,
            inv_diag,
            row_ptr,
            diag,
            graph.cell_face_offsets,
            graph.cell_face_ids,
            graph.cell_face_sign,
            graph.face_owner,
            graph.face_neighbor,
            graph.face_tag,
            face_weight;
            ndrange = no,
        )
    end

    return AMGLevelMatrix{typeof(row_ptr), typeof(edge_weight)}(
        Int32(no),
        Int32(nt),
        Int32(nnz_off),
        row_ptr,
        col_idx,
        edge_weight,
        diag_out,
        diag_excess,
        inv_diag,
        w1,
        w2,
    )
end

@kernel function amg_spmv_kernel!(
    y,
    @Const(x),
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    @Const(diag),
)
    c = Int32(@index(Global))
    @inbounds begin
        acc = diag[c] * x[c]
        s = row_ptr[c]
        e = row_ptr[c + Int32(1)] - Int32(1)
        for k in s:e
            acc -= edge_weight[k] * x[col_idx[k]]
        end
        y[c] = acc
    end
end

@kernel function amg_residual_kernel!(
    r,
    @Const(b),
    @Const(x),
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    @Const(diag),
)
    c = Int32(@index(Global))
    @inbounds begin
        acc = diag[c] * x[c]
        s = row_ptr[c]
        e = row_ptr[c + Int32(1)] - Int32(1)
        for k in s:e
            acc -= edge_weight[k] * x[col_idx[k]]
        end
        r[c] = b[c] - acc
    end
end

@kernel function amg_scale_inv_diag_kernel!(x, @Const(b), @Const(inv_diag), omega::Float64)
    c = Int32(@index(Global))
    @inbounds x[c] = omega * inv_diag[c] * b[c]
end

@kernel function amg_damped_jacobi_step_kernel!(
    x_out,
    @Const(x_in),
    @Const(b),
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    @Const(diag),
    @Const(inv_diag),
    omega::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        xc = x_in[c]
        acc = diag[c] * xc
        s = row_ptr[c]
        e = row_ptr[c + Int32(1)] - Int32(1)
        for k in s:e
            acc -= edge_weight[k] * x_in[col_idx[k]]
        end
        x_out[c] = xc + omega * inv_diag[c] * (b[c] - acc)
    end
end

function amg_spmv_cuda_kernel!(y, x, row_ptr, col_idx, edge_weight, diag, no::Int32)
    c = Int32((CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x)
    if c <= no
        @inbounds begin
            acc = diag[c] * x[c]
            s = row_ptr[c]
            e = row_ptr[c + Int32(1)] - Int32(1)
            for k in s:e
                acc -= edge_weight[k] * x[col_idx[k]]
            end
            y[c] = acc
        end
    end
    return nothing
end

function amg_scale_inv_diag_cuda_kernel!(x, b, inv_diag, omega::Float64, no::Int32)
    c = Int32((CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x)
    if c <= no
        @inbounds x[c] = omega * inv_diag[c] * b[c]
    end
    return nothing
end

function amg_damped_jacobi_step_cuda_kernel!(
    x_out,
    x_in,
    b,
    row_ptr,
    col_idx,
    edge_weight,
    diag,
    inv_diag,
    omega::Float64,
    no::Int32,
)
    c = Int32((CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x)
    if c <= no
        @inbounds begin
            xc = x_in[c]
            acc = diag[c] * xc
            s = row_ptr[c]
            e = row_ptr[c + Int32(1)] - Int32(1)
            for k in s:e
                acc -= edge_weight[k] * x_in[col_idx[k]]
            end
            x_out[c] = xc + omega * inv_diag[c] * (b[c] - acc)
        end
    end
    return nothing
end

function amg_residual_restrict_cuda_kernel!(
    b_coarse,
    b_fine,
    x_fine,
    row_ptr,
    col_idx,
    edge_weight,
    diag,
    agg_ptr,
    agg_members,
    nc::Int32,
)
    I = Int32((CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x)
    if I <= nc
        @inbounds begin
            sa = agg_ptr[I]
            ea = agg_ptr[I + Int32(1)] - Int32(1)
            r_sum = 0.0
            for m in sa:ea
                c = agg_members[m]
                acc = diag[c] * x_fine[c]
                sr = row_ptr[c]
                er = row_ptr[c + Int32(1)] - Int32(1)
                for k in sr:er
                    acc -= edge_weight[k] * x_fine[col_idx[k]]
                end
                r_sum += b_fine[c] - acc
            end
            b_coarse[I] = r_sum
        end
    end
    return nothing
end

function amg_prolongate_add_cuda_kernel!(x_fine, e_coarse, agg_id, no::Int32)
    i = Int32((CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x)
    if i <= no
        @inbounds begin
            I = agg_id[i]
            if I > Int32(0)
                x_fine[i] += e_coarse[I]
            end
        end
    end
    return nothing
end

function amg_axpby_cuda_kernel!(y, a, alpha::Float64, b, beta::Float64, no::Int32)
    i = Int32((CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x)
    if i <= no
        @inbounds if beta == 0.0
            y[i] = alpha * a[i]
        else
            y[i] = alpha * a[i] + beta * b[i]
        end
    end
    return nothing
end

function amg_spmv_reduce5_cuda_kernel!(
    v1,
    red_out,
    c1,
    b,
    row_ptr,
    col_idx,
    edge_weight,
    diag,
    n::Int32,
    n_groups::Int32,
)
    tid = Int32(CUDA.threadIdx().x)
    bid = Int32(CUDA.blockIdx().x)
    s1 = CUDA.CuStaticSharedArray(Float64, AMG_REDUCE_BLOCK_SIZE)
    s2 = CUDA.CuStaticSharedArray(Float64, AMG_REDUCE_BLOCK_SIZE)
    s3 = CUDA.CuStaticSharedArray(Float64, AMG_REDUCE_BLOCK_SIZE)
    s4 = CUDA.CuStaticSharedArray(Float64, AMG_REDUCE_BLOCK_SIZE)
    s5 = CUDA.CuStaticSharedArray(Float64, AMG_REDUCE_BLOCK_SIZE)

    l1 = 0.0
    l2 = 0.0
    l3 = 0.0
    l4 = 0.0
    l5 = 0.0
    stride = n_groups * Int32(AMG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(AMG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        c1i = c1[idx]
        acc = diag[idx] * c1i
        s = row_ptr[idx]
        e = row_ptr[idx + Int32(1)] - Int32(1)
        for k in s:e
            acc -= edge_weight[k] * c1[col_idx[k]]
        end
        v1[idx] = acc
        bi = b[idx]
        l1 += c1i * acc
        l2 += c1i * bi
        l3 += bi * bi
        l4 += bi * acc
        l5 += acc * acc
        idx += stride
    end

    @inbounds begin
        s1[tid] = l1
        s2[tid] = l2
        s3[tid] = l3
        s4[tid] = l4
        s5[tid] = l5
    end
    CUDA.sync_threads()

    off = Int32(AMG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s1[tid] += s1[tid + off]
                s2[tid] += s2[tid + off]
                s3[tid] += s3[tid + off]
                s4[tid] += s4[tid + off]
                s5[tid] += s5[tid + off]
            end
        end
        CUDA.sync_threads()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(5)
        @inbounds begin
            red_out[base + Int32(1)] = s1[1]
            red_out[base + Int32(2)] = s2[1]
            red_out[base + Int32(3)] = s3[1]
            red_out[base + Int32(4)] = s4[1]
            red_out[base + Int32(5)] = s5[1]
        end
    end
    return nothing
end

function amg_spmv_reduce3_cuda_kernel!(
    v2,
    red_out,
    c2,
    v1,
    t,
    row_ptr,
    col_idx,
    edge_weight,
    diag,
    n::Int32,
    n_groups::Int32,
)
    tid = Int32(CUDA.threadIdx().x)
    bid = Int32(CUDA.blockIdx().x)
    s1 = CUDA.CuStaticSharedArray(Float64, AMG_REDUCE_BLOCK_SIZE)
    s2 = CUDA.CuStaticSharedArray(Float64, AMG_REDUCE_BLOCK_SIZE)
    s3 = CUDA.CuStaticSharedArray(Float64, AMG_REDUCE_BLOCK_SIZE)

    l1 = 0.0
    l2 = 0.0
    l3 = 0.0
    stride = n_groups * Int32(AMG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(AMG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        c2i = c2[idx]
        acc = diag[idx] * c2i
        s = row_ptr[idx]
        e = row_ptr[idx + Int32(1)] - Int32(1)
        for k in s:e
            acc -= edge_weight[k] * c2[col_idx[k]]
        end
        v2[idx] = acc
        l1 += c2i * v1[idx]
        l2 += c2i * acc
        l3 += c2i * t[idx]
        idx += stride
    end

    @inbounds begin
        s1[tid] = l1
        s2[tid] = l2
        s3[tid] = l3
    end
    CUDA.sync_threads()

    off = Int32(AMG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s1[tid] += s1[tid + off]
                s2[tid] += s2[tid + off]
                s3[tid] += s3[tid + off]
            end
        end
        CUDA.sync_threads()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(3)
        @inbounds begin
            red_out[base + Int32(1)] = s1[1]
            red_out[base + Int32(2)] = s2[1]
            red_out[base + Int32(3)] = s3[1]
        end
    end
    return nothing
end

"""
    apply_amg_matrix!(y, x, mat::AMGLevelMatrix; halo=nothing)

Apply `y = A x` on owned rows `1:mat.n_owned`, synchronizing halo entries of
`x` via `exchange_halo!(x, halo)` first when `halo !== nothing`.
"""
function apply_amg_matrix!(
    y::AbstractVector{Float64},
    x::AbstractVector{Float64},
    mat::AMGLevelMatrix;
    halo = nothing,
)
    if halo !== nothing
        exchange_halo!(x, halo)
    end
    no = Int(mat.n_owned)
    no == 0 && return y
    backend = KernelAbstractions.get_backend(y)
    if backend isa CPU
        rp = mat.row_ptr
        ci = mat.col_idx
        ew = mat.edge_weight
        dg = mat.diag
        @inbounds for c in 1:no
            acc = dg[c] * x[c]
            s = Int(rp[c])
            e = Int(rp[c + 1]) - 1
            for k in s:e
                acc -= ew[k] * x[ci[k]]
            end
            y[c] = acc
        end
        return y
    elseif backend isa CUDABackend
        CUDA.@cuda threads = 256 blocks = cld(no, 256) amg_spmv_cuda_kernel!(
            y,
            x,
            mat.row_ptr,
            mat.col_idx,
            mat.edge_weight,
            mat.diag,
            Int32(no),
        )
        return y
    end
    amg_spmv_kernel!(backend, 256)(
        y,
        x,
        mat.row_ptr,
        mat.col_idx,
        mat.edge_weight,
        mat.diag;
        ndrange = no,
    )
    return y
end

@kernel function amg_init_matching_kernel!(
    partner,
    row_wmax,
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    @Const(diag),
    @Const(diag_excess),
    n_owned::Int32,
    diag_drop_factor::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        dc = diag[i]
        ex = diag_excess[i]
        off_sum = max(0.0, dc - ex)
        if dc <= 0.0 || off_sum <= 0.0 || ex >= diag_drop_factor * off_sum
            partner[i] = Int32(-1)
            row_wmax[i] = 0.0
        else
            partner[i] = Int32(0)
            s = row_ptr[i]
            e = row_ptr[i + Int32(1)] - Int32(1)
            wmax = 0.0
            for k in s:e
                j = col_idx[k]
                if j <= n_owned
                    w = edge_weight[k]
                    if w > wmax
                        wmax = w
                    end
                end
            end
            row_wmax[i] = wmax
        end
    end
end

@kernel function amg_propose_vertex_match_kernel!(
    proposal,
    @Const(partner),
    @Const(row_wmax),
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    n_owned::Int32,
    strength_theta::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        if partner[i] != Int32(0)
            proposal[i] = Int32(0)
            return
        end
        s = row_ptr[i]
        e = row_ptr[i + Int32(1)] - Int32(1)
        w_thresh = strength_theta * row_wmax[i]
        best_j = Int32(0)
        best_w = -1.0
        best_h = UInt32(0)
        for k in s:e
            j = col_idx[k]
            if j <= n_owned && j != i && partner[j] == Int32(0)
                w = edge_weight[k]
                if w >= w_thresh
                    h = amg_edge_hash(i, j)
                    if best_j == Int32(0) || amg_is_better_edge(w, h, best_w, best_h)
                        best_j = j
                        best_w = w
                        best_h = h
                    end
                end
            end
        end
        proposal[i] = best_j
    end
end

@kernel function amg_accept_vertex_match_kernel!(partner, @Const(proposal))
    i = Int32(@index(Global))
    @inbounds begin
        if partner[i] == Int32(0)
            j = proposal[i]
            if j > Int32(0) && proposal[j] == i
                partner[i] = j
            end
        end
    end
end

@kernel function amg_build_pair_rep_kernel!(pair_rep, @Const(partner))
    i = Int32(@index(Global))
    @inbounds begin
        p = partner[i]
        if p < Int32(0)
            pair_rep[i] = Int32(0)
        elseif p == Int32(0)
            pair_rep[i] = i
        else
            pair_rep[i] = i < p ? i : p
        end
    end
end

@kernel function amg_propose_pair_match_kernel!(
    proposal,
    @Const(quad_partner),
    @Const(pair_rep),
    @Const(partner),
    @Const(row_wmax),
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    n_owned::Int32,
    strength_theta::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        if pair_rep[i] != i || quad_partner[i] != Int32(0)
            proposal[i] = Int32(0)
            return
        end
        m2 = partner[i]
        wmax_pair = m2 > Int32(0) ? max(row_wmax[i], row_wmax[m2]) : row_wmax[i]
        w_thresh = strength_theta * wmax_pair
        best_r = Int32(0)
        best_w = -1.0
        best_h = UInt32(0)

        for member_slot in 1:2
            v = member_slot == 1 ? i : m2
            if v <= Int32(0)
                continue
            end
            s = row_ptr[v]
            e = row_ptr[v + Int32(1)] - Int32(1)
            for k in s:e
                nbr = col_idx[k]
                if nbr <= n_owned
                    rn = pair_rep[nbr]
                    if rn > Int32(0) && rn != i && quad_partner[rn] == Int32(0)
                        w = edge_weight[k]
                        if w >= w_thresh
                            h = amg_edge_hash(i, rn)
                            if best_r == Int32(0) || amg_is_better_edge(w, h, best_w, best_h)
                                best_r = rn
                                best_w = w
                                best_h = h
                            end
                        end
                    end
                end
            end
        end
        proposal[i] = best_r
    end
end

@kernel function amg_accept_pair_match_kernel!(quad_partner, @Const(pair_rep), @Const(proposal))
    i = Int32(@index(Global))
    @inbounds begin
        if pair_rep[i] == i && quad_partner[i] == Int32(0)
            r2 = proposal[i]
            if r2 > Int32(0) && proposal[r2] == i
                quad_partner[i] = r2
            end
        end
    end
end

@kernel function amg_build_quad_rep_kernel!(quad_rep, @Const(pair_rep), @Const(quad_partner))
    i = Int32(@index(Global))
    @inbounds begin
        r = pair_rep[i]
        if r == Int32(0)
            quad_rep[i] = Int32(0)
        else
            qp = quad_partner[r]
            if qp == Int32(0)
                quad_rep[i] = r
            else
                quad_rep[i] = r < qp ? r : qp
            end
        end
    end
end

@kernel function amg_propose_quad_match_kernel!(
    proposal,
    @Const(oct_partner),
    @Const(quad_rep),
    @Const(quad_partner),
    @Const(partner),
    @Const(row_wmax),
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    n_owned::Int32,
    strength_theta::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        if quad_rep[i] != i || oct_partner[i] != Int32(0)
            proposal[i] = Int32(0)
            return
        end
        m1 = i
        m2 = partner[m1]
        m3 = quad_partner[m1]
        m4 = m3 > Int32(0) ? partner[m3] : Int32(0)

        wmax_q = row_wmax[m1]
        if m2 > Int32(0)
            wmax_q = max(wmax_q, row_wmax[m2])
        end
        if m3 > Int32(0)
            wmax_q = max(wmax_q, row_wmax[m3])
        end
        if m4 > Int32(0)
            wmax_q = max(wmax_q, row_wmax[m4])
        end
        w_thresh = strength_theta * wmax_q

        best_q = Int32(0)
        best_w = -1.0
        best_h = UInt32(0)

        for member_slot in 1:4
            v = if member_slot == 1
                m1
            elseif member_slot == 2
                m2
            elseif member_slot == 3
                m3
            else
                m4
            end
            if v <= Int32(0)
                continue
            end
            s = row_ptr[v]
            e = row_ptr[v + Int32(1)] - Int32(1)
            for k in s:e
                nbr = col_idx[k]
                if nbr <= n_owned
                    qn = quad_rep[nbr]
                    if qn > Int32(0) && qn != i && oct_partner[qn] == Int32(0)
                        w = edge_weight[k]
                        if w >= w_thresh
                            h = amg_edge_hash(i, qn)
                            if best_q == Int32(0) || amg_is_better_edge(w, h, best_w, best_h)
                                best_q = qn
                                best_w = w
                                best_h = h
                            end
                        end
                    end
                end
            end
        end
        proposal[i] = best_q
    end
end

@kernel function amg_accept_quad_match_kernel!(oct_partner, @Const(quad_rep), @Const(proposal))
    i = Int32(@index(Global))
    @inbounds begin
        if quad_rep[i] == i && oct_partner[i] == Int32(0)
            q2 = proposal[i]
            if q2 > Int32(0) && proposal[q2] == i
                oct_partner[i] = q2
            end
        end
    end
end

@kernel function amg_build_oct_rep_kernel!(oct_rep, @Const(quad_rep), @Const(oct_partner))
    i = Int32(@index(Global))
    @inbounds begin
        q = quad_rep[i]
        if q == Int32(0)
            oct_rep[i] = Int32(0)
        else
            op = oct_partner[q]
            if op == Int32(0)
                oct_rep[i] = q
            else
                oct_rep[i] = q < op ? q : op
            end
        end
    end
end

@kernel function amg_absorb_singletons_kernel!(
    final_rep,
    @Const(rep_in),
    @Const(is_singleton),
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    n_owned::Int32,
)
    i = Int32(@index(Global))
    @inbounds begin
        r = rep_in[i]
        if r == Int32(0) || is_singleton[i] == Int8(0)
            final_rep[i] = r
            return
        end
        s = row_ptr[i]
        e = row_ptr[i + Int32(1)] - Int32(1)
        best_r = r
        best_w = -1.0
        best_h = UInt32(0)
        for k in s:e
            j = col_idx[k]
            if j <= n_owned && j != i
                rj = rep_in[j]
                if rj > Int32(0) && is_singleton[j] == Int8(0)
                    w = edge_weight[k]
                    h = amg_edge_hash(i, rj)
                    if best_w < 0.0 || amg_is_better_edge(w, h, best_w, best_h)
                        best_r = rj
                        best_w = w
                        best_h = h
                    end
                end
            end
        end
        final_rep[i] = best_r
    end
end

@kernel function amg_mark_singletons_kernel!(is_singleton, @Const(partner), @Const(quad_partner), @Const(oct_partner), aggr_passes::Int32)
    i = Int32(@index(Global))
    @inbounds begin
        p = partner[i]
        if p != Int32(0)
            is_singleton[i] = Int8(0)
        elseif aggr_passes >= Int32(2) && quad_partner[i] != Int32(0)
            is_singleton[i] = Int8(0)
        elseif aggr_passes >= Int32(3) && oct_partner[i] != Int32(0)
            is_singleton[i] = Int8(0)
        else
            is_singleton[i] = Int8(1)
        end
    end
end

@kernel function amg_mark_roots_kernel!(is_root, @Const(final_rep))
    i = Int32(@index(Global))
    @inbounds is_root[i] = final_rep[i] == i ? Int32(1) : Int32(0)
end

@kernel function amg_assign_compact_agg_ids_kernel!(agg_id, @Const(final_rep), @Const(root_ids))
    i = Int32(@index(Global))
    @inbounds begin
        r = final_rep[i]
        agg_id[i] = r > Int32(0) ? Int32(root_ids[r]) : Int32(0)
    end
end

"""
    compute_pairwise_aggregates(mat::AMGLevelMatrix, config::AMGConfig) -> (agg_id_owned, n_coarse_owned)

Run deterministic on-device GPU-parallel heavy-edge pairwise matching
(`1`, `2`, or `3` passes plus singleton absorption) strictly on owned rows
`1:mat.n_owned`, returning compact 1-based aggregate IDs (`0` for strongly
diagonally dominant dropped rows) and the owned aggregate count.
"""
function compute_pairwise_aggregates_cpu(mat::AMGLevelMatrix, config::AMGConfig)
    no = Int(mat.n_owned)
    if no == 0
        return (Vector{Int32}(undef, 0), 0)
    end
    rp = mat.row_ptr
    ci = mat.col_idx
    ew = mat.edge_weight
    dg = mat.diag
    exv = mat.diag_excess
    n_owned32 = mat.n_owned
    drop_fac = config.diag_drop_factor
    theta = config.strength_theta
    mrounds = Int(config.matching_rounds)
    apasses = Int(config.aggr_passes)

    partner = Vector{Int32}(undef, no)
    proposal = Vector{Int32}(undef, no)
    row_wmax = Vector{Float64}(undef, no)

    @inbounds for i in 1:no
        dc = dg[i]
        ex = exv[i]
        off_sum = max(0.0, dc - ex)
        if dc <= 0.0 || off_sum <= 0.0 || ex >= drop_fac * off_sum
            partner[i] = Int32(-1)
            row_wmax[i] = 0.0
        else
            partner[i] = Int32(0)
            s = Int(rp[i])
            e = Int(rp[i + 1]) - 1
            wmax = 0.0
            for k in s:e
                j = ci[k]
                if j <= n_owned32
                    w = ew[k]
                    if w > wmax
                        wmax = w
                    end
                end
            end
            row_wmax[i] = wmax
        end
    end

    for _ in 1:mrounds
        @inbounds for i in 1:no
            if partner[i] != Int32(0)
                proposal[i] = Int32(0)
                continue
            end
            s = Int(rp[i])
            e = Int(rp[i + 1]) - 1
            w_thresh = theta * row_wmax[i]
            best_j = Int32(0)
            best_w = -1.0
            best_h = UInt32(0)
            i32 = Int32(i)
            for k in s:e
                j = ci[k]
                if j <= n_owned32 && j != i32 && partner[j] == Int32(0)
                    w = ew[k]
                    if w >= w_thresh
                        h = amg_edge_hash(i32, j)
                        if best_j == Int32(0) || amg_is_better_edge(w, h, best_w, best_h)
                            best_j = j
                            best_w = w
                            best_h = h
                        end
                    end
                end
            end
            proposal[i] = best_j
        end
        @inbounds for i in 1:no
            if partner[i] == Int32(0)
                j = proposal[i]
                if j > Int32(0) && proposal[j] == Int32(i)
                    partner[i] = j
                end
            end
        end
    end

    pair_rep = Vector{Int32}(undef, no)
    @inbounds for i in 1:no
        p = partner[i]
        i32 = Int32(i)
        if p < Int32(0)
            pair_rep[i] = Int32(0)
        elseif p == Int32(0)
            pair_rep[i] = i32
        else
            pair_rep[i] = i32 < p ? i32 : p
        end
    end

    quad_partner = zeros(Int32, no)
    oct_partner = zeros(Int32, no)
    cur_rep = pair_rep

    if apasses >= 2
        for _ in 1:mrounds
            @inbounds for i in 1:no
                i32 = Int32(i)
                if pair_rep[i] != i32 || quad_partner[i] != Int32(0)
                    proposal[i] = Int32(0)
                    continue
                end
                m2 = partner[i]
                wmax_pair = m2 > Int32(0) ? max(row_wmax[i], row_wmax[m2]) : row_wmax[i]
                w_thresh = theta * wmax_pair
                best_r = Int32(0)
                best_w = -1.0
                best_h = UInt32(0)
                for member_slot in 1:2
                    v = member_slot == 1 ? i32 : m2
                    v <= Int32(0) && continue
                    s = Int(rp[v])
                    e = Int(rp[v + 1]) - 1
                    for k in s:e
                        nbr = ci[k]
                        if nbr <= n_owned32
                            rn = pair_rep[nbr]
                            if rn > Int32(0) && rn != i32 && quad_partner[rn] == Int32(0)
                                w = ew[k]
                                if w >= w_thresh
                                    h = amg_edge_hash(i32, rn)
                                    if best_r == Int32(0) || amg_is_better_edge(w, h, best_w, best_h)
                                        best_r = rn
                                        best_w = w
                                        best_h = h
                                    end
                                end
                            end
                        end
                    end
                end
                proposal[i] = best_r
            end
            @inbounds for i in 1:no
                i32 = Int32(i)
                if pair_rep[i] == i32 && quad_partner[i] == Int32(0)
                    r2 = proposal[i]
                    if r2 > Int32(0) && proposal[r2] == i32
                        quad_partner[i] = r2
                    end
                end
            end
        end
        quad_rep = Vector{Int32}(undef, no)
        @inbounds for i in 1:no
            r = pair_rep[i]
            if r == Int32(0)
                quad_rep[i] = Int32(0)
            else
                qp = quad_partner[r]
                quad_rep[i] = qp == Int32(0) ? r : (r < qp ? r : qp)
            end
        end
        cur_rep = quad_rep

        if apasses >= 3
            for _ in 1:mrounds
                @inbounds for i in 1:no
                    i32 = Int32(i)
                    if quad_rep[i] != i32 || oct_partner[i] != Int32(0)
                        proposal[i] = Int32(0)
                        continue
                    end
                    m1 = i32
                    m2 = partner[m1]
                    m3 = quad_partner[m1]
                    m4 = m3 > Int32(0) ? partner[m3] : Int32(0)
                    wmax_q = row_wmax[m1]
                    m2 > Int32(0) && (wmax_q = max(wmax_q, row_wmax[m2]))
                    m3 > Int32(0) && (wmax_q = max(wmax_q, row_wmax[m3]))
                    m4 > Int32(0) && (wmax_q = max(wmax_q, row_wmax[m4]))
                    w_thresh = theta * wmax_q
                    best_q = Int32(0)
                    best_w = -1.0
                    best_h = UInt32(0)
                    for member_slot in 1:4
                        v = member_slot == 1 ? m1 : (member_slot == 2 ? m2 : (member_slot == 3 ? m3 : m4))
                        v <= Int32(0) && continue
                        s = Int(rp[v])
                        e = Int(rp[v + 1]) - 1
                        for k in s:e
                            nbr = ci[k]
                            if nbr <= n_owned32
                                qn = quad_rep[nbr]
                                if qn > Int32(0) && qn != i32 && oct_partner[qn] == Int32(0)
                                    w = ew[k]
                                    if w >= w_thresh
                                        h = amg_edge_hash(i32, qn)
                                        if best_q == Int32(0) || amg_is_better_edge(w, h, best_w, best_h)
                                            best_q = qn
                                            best_w = w
                                            best_h = h
                                        end
                                    end
                                end
                            end
                        end
                    end
                    proposal[i] = best_q
                end
                @inbounds for i in 1:no
                    i32 = Int32(i)
                    if quad_rep[i] == i32 && oct_partner[i] == Int32(0)
                        q2 = proposal[i]
                        if q2 > Int32(0) && proposal[q2] == i32
                            oct_partner[i] = q2
                        end
                    end
                end
            end
            oct_rep = Vector{Int32}(undef, no)
            @inbounds for i in 1:no
                q = quad_rep[i]
                if q == Int32(0)
                    oct_rep[i] = Int32(0)
                else
                    op = oct_partner[q]
                    oct_rep[i] = op == Int32(0) ? q : (q < op ? q : op)
                end
            end
            cur_rep = oct_rep
        end
    end

    is_singleton = Vector{Int8}(undef, no)
    @inbounds for i in 1:no
        p = partner[i]
        if p != Int32(0)
            is_singleton[i] = Int8(0)
        elseif apasses >= 2 && quad_partner[i] != Int32(0)
            is_singleton[i] = Int8(0)
        elseif apasses >= 3 && oct_partner[i] != Int32(0)
            is_singleton[i] = Int8(0)
        else
            is_singleton[i] = Int8(1)
        end
    end

    final_rep = Vector{Int32}(undef, no)
    @inbounds for i in 1:no
        r = cur_rep[i]
        if r == Int32(0) || is_singleton[i] == Int8(0)
            final_rep[i] = r
            continue
        end
        s = Int(rp[i])
        e = Int(rp[i + 1]) - 1
        best_r = r
        best_w = -1.0
        best_h = UInt32(0)
        i32 = Int32(i)
        for k in s:e
            j = ci[k]
            if j <= n_owned32 && j != i32
                rj = cur_rep[j]
                if rj > Int32(0) && is_singleton[j] == Int8(0)
                    w = ew[k]
                    h = amg_edge_hash(i32, rj)
                    if best_w < 0.0 || amg_is_better_edge(w, h, best_w, best_h)
                        best_r = rj
                        best_w = w
                        best_h = h
                    end
                end
            end
        end
        final_rep[i] = best_r
    end

    root_ids = Vector{Int32}(undef, no)
    n_coarse_owned = Int32(0)
    @inbounds for i in 1:no
        if final_rep[i] == Int32(i)
            n_coarse_owned += Int32(1)
        end
        root_ids[i] = n_coarse_owned
    end

    agg_id_owned = Vector{Int32}(undef, no)
    @inbounds for i in 1:no
        r = final_rep[i]
        agg_id_owned[i] = r > Int32(0) ? root_ids[r] : Int32(0)
    end
    return (agg_id_owned, Int(n_coarse_owned))
end

function compute_pairwise_aggregates(mat::AMGLevelMatrix, config::AMGConfig)
    backend = KernelAbstractions.get_backend(mat.row_ptr)
    no = Int(mat.n_owned)
    if no == 0
        return (allocate_device(backend, Int32, 0), 0)
    end
    if backend isa CPU
        return compute_pairwise_aggregates_cpu(mat, config)
    end

    partner = allocate_device(backend, Int32, no)
    proposal = allocate_device(backend, Int32, no)
    row_wmax = allocate_device(backend, Float64, no)

    amg_init_matching_kernel!(backend, 256)(
        partner,
        row_wmax,
        mat.row_ptr,
        mat.col_idx,
        mat.edge_weight,
        mat.diag,
        mat.diag_excess,
        mat.n_owned,
        config.diag_drop_factor;
        ndrange = no,
    )

    for _ in Int32(1):config.matching_rounds
        amg_propose_vertex_match_kernel!(backend, 256)(
            proposal,
            partner,
            row_wmax,
            mat.row_ptr,
            mat.col_idx,
            mat.edge_weight,
            mat.n_owned,
            config.strength_theta;
            ndrange = no,
        )
        amg_accept_vertex_match_kernel!(backend, 256)(partner, proposal; ndrange = no)
    end

    pair_rep = allocate_device(backend, Int32, no)
    amg_build_pair_rep_kernel!(backend, 256)(pair_rep, partner; ndrange = no)

    quad_partner = zeros_device(backend, Int32, no)
    oct_partner = zeros_device(backend, Int32, no)
    cur_rep = pair_rep

    if config.aggr_passes >= Int32(2)
        for _ in Int32(1):config.matching_rounds
            amg_propose_pair_match_kernel!(backend, 256)(
                proposal,
                quad_partner,
                pair_rep,
                partner,
                row_wmax,
                mat.row_ptr,
                mat.col_idx,
                mat.edge_weight,
                mat.n_owned,
                config.strength_theta;
                ndrange = no,
            )
            amg_accept_pair_match_kernel!(backend, 256)(quad_partner, pair_rep, proposal; ndrange = no)
        end
        quad_rep = allocate_device(backend, Int32, no)
        amg_build_quad_rep_kernel!(backend, 256)(quad_rep, pair_rep, quad_partner; ndrange = no)
        free_device_array!(pair_rep)
        cur_rep = quad_rep

        if config.aggr_passes >= Int32(3)
            for _ in Int32(1):config.matching_rounds
                amg_propose_quad_match_kernel!(backend, 256)(
                    proposal,
                    oct_partner,
                    quad_rep,
                    quad_partner,
                    partner,
                    row_wmax,
                    mat.row_ptr,
                    mat.col_idx,
                    mat.edge_weight,
                    mat.n_owned,
                    config.strength_theta;
                    ndrange = no,
                )
                amg_accept_quad_match_kernel!(backend, 256)(oct_partner, quad_rep, proposal; ndrange = no)
            end
            oct_rep = allocate_device(backend, Int32, no)
            amg_build_oct_rep_kernel!(backend, 256)(oct_rep, quad_rep, oct_partner; ndrange = no)
            free_device_array!(quad_rep)
            cur_rep = oct_rep
        end
    end

    is_singleton = allocate_device(backend, Int8, no)
    amg_mark_singletons_kernel!(backend, 256)(
        is_singleton,
        partner,
        quad_partner,
        oct_partner,
        config.aggr_passes;
        ndrange = no,
    )
    final_rep = allocate_device(backend, Int32, no)
    amg_absorb_singletons_kernel!(backend, 256)(
        final_rep,
        cur_rep,
        is_singleton,
        mat.row_ptr,
        mat.col_idx,
        mat.edge_weight,
        mat.n_owned;
        ndrange = no,
    )

    free_device_array!(partner)
    free_device_array!(proposal)
    free_device_array!(row_wmax)
    free_device_array!(quad_partner)
    free_device_array!(oct_partner)
    free_device_array!(cur_rep)
    free_device_array!(is_singleton)

    is_root = allocate_device(backend, Int32, no)
    amg_mark_roots_kernel!(backend, 256)(is_root, final_rep; ndrange = no)
    root_ids = cumsum(is_root)
    n_coarse_owned = device_last_int(root_ids)

    agg_id_owned = allocate_device(backend, Int32, no)
    amg_assign_compact_agg_ids_kernel!(backend, 256)(agg_id_owned, final_rep, root_ids; ndrange = no)

    free_device_array!(final_rep)
    free_device_array!(is_root)
    free_device_array!(root_ids)

    return (agg_id_owned, n_coarse_owned)
end

@kernel function amg_gather_int32_kernel!(dst, @Const(src), @Const(perm))
    i = Int32(@index(Global))
    @inbounds dst[i] = src[perm[i]]
end

@kernel function amg_gather_perm_int32_kernel!(dst, @Const(perm))
    i = Int32(@index(Global))
    @inbounds dst[i] = Int32(perm[i])
end

@kernel function amg_find_agg_bounds_kernel!(agg_start, agg_end, @Const(sorted_agg), n::Int32)
    i = Int32(@index(Global))
    @inbounds begin
        a = sorted_agg[i]
        if a > Int32(0)
            if i == Int32(1) || sorted_agg[i - Int32(1)] != a
                agg_start[a] = i
            end
            if i == n || sorted_agg[i + Int32(1)] != a
                agg_end[a] = i
            end
        end
    end
end

@kernel function amg_build_agg_ptr_kernel!(agg_ptr, @Const(agg_counts))
    I = Int32(@index(Global))
    @inbounds begin
        if I == Int32(1)
            agg_ptr[1] = Int32(1)
        end
        agg_ptr[I + Int32(1)] = Int32(agg_counts[I]) + Int32(1)
    end
end

@kernel function amg_compute_agg_counts_kernel!(agg_counts, @Const(agg_start), @Const(agg_end))
    I = Int32(@index(Global))
    @inbounds begin
        s = agg_start[I]
        e = agg_end[I]
        agg_counts[I] = (s > Int32(0) && e >= s) ? (e - s + Int32(1)) : Int32(0)
    end
end

@kernel function amg_pack_agg_members_kernel!(
    agg_members,
    @Const(agg_ptr),
    @Const(agg_start),
    @Const(agg_end),
    @Const(sorted_fine),
)
    I = Int32(@index(Global))
    @inbounds begin
        s = agg_start[I]
        e = agg_end[I]
        dst = agg_ptr[I]
        if s > Int32(0) && e >= s
            for k in s:e
                agg_members[dst] = sorted_fine[k]
                dst += Int32(1)
            end
        end
    end
end

function amg_count_agg_members_cuda_kernel!(agg_counts, agg_id, n_fine::Int32)
    i = Int32((blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x)
    if i <= n_fine
        @inbounds begin
            I = agg_id[i]
            if I > Int32(0)
                CUDA.atomic_add!(pointer(agg_counts, Int(I)), Int32(1))
            end
        end
    end
    return nothing
end

@kernel function amg_build_agg_ptr_and_cursor_kernel!(agg_ptr, agg_cursor, @Const(agg_ends))
    I = Int32(@index(Global))
    @inbounds begin
        start_pos = I == Int32(1) ? Int32(1) : (Int32(agg_ends[I - Int32(1)]) + Int32(1))
        if I == Int32(1)
            agg_ptr[1] = Int32(1)
        end
        agg_ptr[I + Int32(1)] = Int32(agg_ends[I]) + Int32(1)
        agg_cursor[I] = start_pos
    end
end

function amg_scatter_agg_members_cuda_kernel!(agg_members, agg_cursor, agg_id, n_fine::Int32)
    i = Int32((blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x)
    if i <= n_fine
        @inbounds begin
            I = agg_id[i]
            if I > Int32(0)
                pos = CUDA.atomic_add!(pointer(agg_cursor, Int(I)), Int32(1))
                agg_members[pos] = i
            end
        end
    end
    return nothing
end

function build_prolongation_csr(
    backend,
    agg_id_total::AbstractVector{Int32},
    n_fine_owned::Int,
    n_fine_total::Int,
    n_coarse_owned::Int,
    n_coarse_total::Int,
)
    if backend isa CPU
        agg_ptr = Vector{Int32}(undef, n_coarse_owned + 1)
        agg_ptr[1] = Int32(1)
        if n_coarse_owned == 0 || n_fine_owned == 0
            agg_members = Vector{Int32}(undef, 0)
            return AMGProlongation{typeof(agg_id_total)}(
                Int32(n_fine_owned),
                Int32(n_fine_total),
                Int32(n_coarse_owned),
                Int32(n_coarse_total),
                agg_id_total,
                agg_ptr,
                agg_members,
            )
        end
        counts = zeros(Int32, n_coarse_owned)
        @inbounds for i in 1:n_fine_owned
            I = Int(agg_id_total[i])
            if I > 0
                counts[I] += Int32(1)
            end
        end
        total_members = Int32(0)
        @inbounds for I in 1:n_coarse_owned
            total_members += counts[I]
            agg_ptr[I + 1] = total_members + Int32(1)
        end
        agg_members = Vector{Int32}(undef, max(Int(total_members), 1))
        if total_members == Int32(0)
            agg_members[1] = Int32(1)
        else
            cursor = Vector{Int32}(undef, n_coarse_owned)
            @inbounds for I in 1:n_coarse_owned
                cursor[I] = agg_ptr[I]
            end
            @inbounds for i in 1:n_fine_owned
                I = Int(agg_id_total[i])
                if I > 0
                    pos = cursor[I]
                    agg_members[pos] = Int32(i)
                    cursor[I] = pos + Int32(1)
                end
            end
        end
        return AMGProlongation{typeof(agg_id_total)}(
            Int32(n_fine_owned),
            Int32(n_fine_total),
            Int32(n_coarse_owned),
            Int32(n_coarse_total),
            agg_id_total,
            agg_ptr,
            agg_members,
        )
    end

    agg_ptr = allocate_device(backend, Int32, n_coarse_owned + 1)
    if n_coarse_owned == 0 || n_fine_owned == 0
        copyto!(agg_ptr, 1, Int32[1], 1, 1)
        agg_members = allocate_device(backend, Int32, 0)
        return AMGProlongation{typeof(agg_id_total)}(
            Int32(n_fine_owned),
            Int32(n_fine_total),
            Int32(n_coarse_owned),
            Int32(n_coarse_total),
            agg_id_total,
            agg_ptr,
            agg_members,
        )
    end

    if backend isa CUDABackend
        agg_counts = zeros_device(backend, Int32, n_coarse_owned)
        threads = 256
        blocks = cld(n_fine_owned, threads)
        CUDA.@cuda threads = threads blocks = blocks amg_count_agg_members_cuda_kernel!(
            agg_counts,
            agg_id_total,
            Int32(n_fine_owned),
        )
        agg_ends = cumsum(agg_counts)
        total_members = device_last_int(agg_ends)
        agg_cursor = allocate_device(backend, Int32, n_coarse_owned)
        amg_build_agg_ptr_and_cursor_kernel!(backend, 256)(agg_ptr, agg_cursor, agg_ends; ndrange = n_coarse_owned)
        free_device_array!(agg_counts)
        free_device_array!(agg_ends)

        agg_members = allocate_device(backend, Int32, max(total_members, 1))
        if total_members > 0
            CUDA.@cuda threads = threads blocks = blocks amg_scatter_agg_members_cuda_kernel!(
                agg_members,
                agg_cursor,
                agg_id_total,
                Int32(n_fine_owned),
            )
        end
        free_device_array!(agg_cursor)

        return AMGProlongation{typeof(agg_id_total)}(
            Int32(n_fine_owned),
            Int32(n_fine_total),
            Int32(n_coarse_owned),
            Int32(n_coarse_total),
            agg_id_total,
            agg_ptr,
            agg_members,
        )
    end

    agg_owned_copy = allocate_device(backend, Int32, n_fine_owned)
    copyto!(agg_owned_copy, 1, agg_id_total, 1, n_fine_owned)
    perm = sortperm(agg_owned_copy)
    sorted_agg = allocate_device(backend, Int32, n_fine_owned)
    sorted_fine = allocate_device(backend, Int32, n_fine_owned)
    amg_gather_int32_kernel!(backend, 256)(sorted_agg, agg_owned_copy, perm; ndrange = n_fine_owned)
    amg_gather_perm_int32_kernel!(backend, 256)(sorted_fine, perm; ndrange = n_fine_owned)
    free_device_array!(agg_owned_copy)
    free_device_array!(perm)

    agg_start = zeros_device(backend, Int32, n_coarse_owned)
    agg_end = zeros_device(backend, Int32, n_coarse_owned)
    amg_find_agg_bounds_kernel!(backend, 256)(agg_start, agg_end, sorted_agg, Int32(n_fine_owned); ndrange = n_fine_owned)
    free_device_array!(sorted_agg)

    agg_counts = allocate_device(backend, Int32, n_coarse_owned)
    amg_compute_agg_counts_kernel!(backend, 256)(agg_counts, agg_start, agg_end; ndrange = n_coarse_owned)
    agg_ends = cumsum(agg_counts)
    total_members = device_last_int(agg_ends)
    amg_build_agg_ptr_kernel!(backend, 256)(agg_ptr, agg_ends; ndrange = n_coarse_owned)
    free_device_array!(agg_counts)
    free_device_array!(agg_ends)

    agg_members = allocate_device(backend, Int32, max(total_members, 1))
    amg_pack_agg_members_kernel!(backend, 256)(
        agg_members,
        agg_ptr,
        agg_start,
        agg_end,
        sorted_fine;
        ndrange = n_coarse_owned,
    )
    free_device_array!(agg_start)
    free_device_array!(agg_end)
    free_device_array!(sorted_fine)

    return AMGProlongation{typeof(agg_id_total)}(
        Int32(n_fine_owned),
        Int32(n_fine_total),
        Int32(n_coarse_owned),
        Int32(n_coarse_total),
        agg_id_total,
        agg_ptr,
        agg_members,
    )
end

@kernel function amg_count_coarse_edges_kernel!(
    fine_edge_counts,
    @Const(row_ptr),
    @Const(col_idx),
    @Const(agg_id),
)
    i = Int32(@index(Global))
    @inbounds begin
        I = agg_id[i]
        if I <= Int32(0)
            fine_edge_counts[i] = Int64(0)
            return
        end
        s = row_ptr[i]
        e = row_ptr[i + Int32(1)] - Int32(1)
        cnt = Int32(0)
        for k in s:e
            J = agg_id[col_idx[k]]
            if J > Int32(0) && J != I
                cnt += Int32(1)
            end
        end
        fine_edge_counts[i] = Int64(cnt)
    end
end

@kernel function amg_emit_coarse_edges_kernel!(
    raw_keys,
    raw_vals,
    @Const(fine_edge_offsets),
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    @Const(agg_id),
)
    i = Int32(@index(Global))
    @inbounds begin
        I = agg_id[i]
        if I <= Int32(0)
            return
        end
        pos = fine_edge_offsets[i]
        s = row_ptr[i]
        e = row_ptr[i + Int32(1)] - Int32(1)
        key_hi = UInt64(I) << 32
        for k in s:e
            J = agg_id[col_idx[k]]
            if J > Int32(0) && J != I
                raw_keys[pos] = key_hi | UInt64(J)
                raw_vals[pos] = edge_weight[k]
                pos += Int64(1)
            end
        end
    end
end

@kernel function amg_shift_offsets_int64_kernel!(offsets, @Const(ends))
    i = Int32(@index(Global))
    @inbounds offsets[i] = i == Int32(1) ? Int64(1) : (ends[i - Int32(1)] + Int64(1))
end

@kernel function amg_gather_keys_vals_kernel!(s_keys, s_vals, @Const(raw_keys), @Const(raw_vals), @Const(perm))
    k = Int32(@index(Global))
    @inbounds begin
        p = perm[k]
        s_keys[k] = raw_keys[p]
        s_vals[k] = raw_vals[p]
    end
end

@kernel function amg_mark_unique_keys_kernel!(is_new, @Const(s_keys))
    k = Int32(@index(Global))
    @inbounds is_new[k] = (k == Int32(1) || s_keys[k] != s_keys[k - Int32(1)]) ? Int32(1) : Int32(0)
end

@kernel function amg_find_seg_bounds_kernel!(seg_start, seg_end, @Const(s_keys), @Const(uniq_id), n_raw::Int32)
    k = Int32(@index(Global))
    @inbounds begin
        u = Int32(uniq_id[k])
        if k == Int32(1) || s_keys[k] != s_keys[k - Int32(1)]
            seg_start[u] = k
        end
        if k == n_raw || s_keys[k] != s_keys[k + Int32(1)]
            seg_end[u] = k
        end
    end
end

@kernel function amg_reduce_unique_edges_kernel!(
    u_row,
    u_col,
    u_val,
    @Const(seg_start),
    @Const(seg_end),
    @Const(s_keys),
    @Const(s_vals),
)
    u = Int32(@index(Global))
    @inbounds begin
        a = seg_start[u]
        b = seg_end[u]
        key = s_keys[a]
        u_row[u] = Int32(key >> 32)
        u_col[u] = Int32(key & UInt64(0xffffffff))
        acc = 0.0
        for k in a:b
            acc += s_vals[k]
        end
        u_val[u] = acc
    end
end

@kernel function amg_find_row_bounds_kernel!(row_start, row_end, @Const(u_row), nnz::Int32)
    u = Int32(@index(Global))
    @inbounds begin
        r = u_row[u]
        if u == Int32(1) || u_row[u - Int32(1)] != r
            row_start[r] = u
        end
        if u == nnz || u_row[u + Int32(1)] != r
            row_end[r] = u
        end
    end
end

@kernel function amg_assemble_coarse_diag_kernel!(
    diag_c,
    diag_excess_c,
    inv_diag_c,
    @Const(row_ptr_c),
    @Const(edge_weight_c),
    @Const(agg_ptr),
    @Const(agg_members),
    @Const(fine_row_ptr),
    @Const(fine_col_idx),
    @Const(fine_edge_weight),
    @Const(fine_diag_excess),
    @Const(agg_id),
)
    I = Int32(@index(Global))
    @inbounds begin
        ex_I = 0.0
        ms = agg_ptr[I]
        me = agg_ptr[I + Int32(1)] - Int32(1)
        for mk in ms:me
            fi = agg_members[mk]
            ex_I += fine_diag_excess[fi]
            fs = fine_row_ptr[fi]
            fe = fine_row_ptr[fi + Int32(1)] - Int32(1)
            for fk in fs:fe
                if agg_id[fine_col_idx[fk]] == Int32(0)
                    ex_I += fine_edge_weight[fk]
                end
            end
        end

        off_I = 0.0
        cs = row_ptr_c[I]
        ce = row_ptr_c[I + Int32(1)] - Int32(1)
        for ck in cs:ce
            off_I += edge_weight_c[ck]
        end

        d_I = ex_I + off_I
        diag_excess_c[I] = ex_I
        diag_c[I] = d_I
        inv_diag_c[I] = d_I > 0.0 ? (1.0 / d_I) : 0.0
    end
end

"""
    assemble_galerkin_coarse_matrix(mat::AMGLevelMatrix, prolong::AMGProlongation, config::AMGConfig) -> AMGLevelMatrix

Compute the exact Galerkin coarse operator `A_c = P^T A P` on-device without
atomics using edge key sorting and deterministic segmented reduction, preserving
symmetry, M-matrix sign structure, SPD property, and exact constant nullspace.
"""
function assemble_galerkin_coarse_matrix_cpu(
    mat::AMGLevelMatrix,
    prolong::AMGProlongation,
    config::AMGConfig,
)
    nc_owned = Int(prolong.n_coarse_owned)
    nc_total = Int(prolong.n_coarse_total)
    w1, w2 = amg_chebyshev_weights(2.0, config.cheb_lower_ratio)

    row_ptr_c = Vector{Int32}(undef, nc_owned + 1)
    row_ptr_c[1] = Int32(1)
    diag_c = zeros(Float64, max(nc_total, 1))
    diag_excess_c = Vector{Float64}(undef, max(nc_owned, 1))
    inv_diag_c = Vector{Float64}(undef, max(nc_owned, 1))

    if nc_owned == 0
        diag_excess_c[1] = 0.0
        inv_diag_c[1] = 0.0
        return AMGLevelMatrix{Vector{Int32}, Vector{Float64}}(
            Int32(0),
            Int32(nc_total),
            Int32(0),
            row_ptr_c,
            Int32[1],
            Float64[0.0],
            diag_c,
            diag_excess_c,
            inv_diag_c,
            w1,
            w2,
        )
    end

    ap = prolong.agg_ptr
    am = prolong.agg_members
    aid = prolong.agg_id
    rp = mat.row_ptr
    ci = mat.col_idx
    ew = mat.edge_weight
    dex = mat.diag_excess

    marker = zeros(Int32, max(nc_total, 1))
    accum = Vector{Float64}(undef, max(nc_total, 1))
    row_cols = Int32[]
    sizehint!(row_cols, 64)

    est_nnz = max(nc_owned * 16, 64)
    col_idx_c = Vector{Int32}(undef, 0)
    edge_weight_c = Vector{Float64}(undef, 0)
    sizehint!(col_idx_c, est_nnz)
    sizehint!(edge_weight_c, est_nnz)

    @inbounds for I in 1:nc_owned
        I32 = Int32(I)
        empty!(row_cols)
        d_ex = 0.0
        ms = Int(ap[I])
        me = Int(ap[I + 1]) - 1
        for m in ms:me
            fi = Int(am[m])
            d_ex += dex[fi]
            fs = Int(rp[fi])
            fe = Int(rp[fi + 1]) - 1
            for k in fs:fe
                J = aid[ci[k]]
                w = ew[k]
                if J <= Int32(0)
                    d_ex += w
                elseif J != I32
                    if marker[J] != I32
                        marker[J] = I32
                        accum[J] = w
                        push!(row_cols, J)
                    else
                        accum[J] += w
                    end
                end
            end
        end

        deg = length(row_cols)
        for a in 2:deg
            key = row_cols[a]
            b = a - 1
            while b >= 1 && row_cols[b] > key
                row_cols[b + 1] = row_cols[b]
                b -= 1
            end
            row_cols[b + 1] = key
        end

        off_sum = 0.0
        for a in 1:deg
            J = row_cols[a]
            w = accum[J]
            push!(col_idx_c, J)
            push!(edge_weight_c, w)
            off_sum += w
        end
        row_ptr_c[I + 1] = Int32(length(col_idx_c) + 1)
        dc = off_sum + d_ex
        diag_c[I] = dc
        diag_excess_c[I] = d_ex
        inv_diag_c[I] = dc > 0.0 ? (1.0 / dc) : 0.0
    end

    nnz_c = length(col_idx_c)
    if nnz_c == 0
        col_idx_c = Int32[1]
        edge_weight_c = Float64[0.0]
    end
    return AMGLevelMatrix{Vector{Int32}, Vector{Float64}}(
        Int32(nc_owned),
        Int32(nc_total),
        Int32(nnz_c),
        row_ptr_c,
        col_idx_c,
        edge_weight_c,
        diag_c,
        diag_excess_c,
        inv_diag_c,
        w1,
        w2,
    )
end

function assemble_galerkin_coarse_matrix(
    mat::AMGLevelMatrix,
    prolong::AMGProlongation,
    config::AMGConfig,
)
    backend = KernelAbstractions.get_backend(mat.row_ptr)
    if backend isa CPU
        return assemble_galerkin_coarse_matrix_cpu(mat, prolong, config)
    end
    nf_owned = Int(prolong.n_fine_owned)
    nc_owned = Int(prolong.n_coarse_owned)
    nc_total = Int(prolong.n_coarse_total)

    row_ptr_c = allocate_device(backend, Int32, nc_owned + 1)
    diag_c = nc_total > nc_owned ? zeros_device(backend, Float64, max(nc_total, 1)) : allocate_device(backend, Float64, max(nc_total, 1))
    diag_excess_c = nc_owned > 0 ? allocate_device(backend, Float64, nc_owned) : zeros_device(backend, Float64, 1)
    inv_diag_c = nc_owned > 0 ? allocate_device(backend, Float64, nc_owned) : zeros_device(backend, Float64, 1)

    if nc_owned == 0
        copyto!(row_ptr_c, 1, Int32[1], 1, 1)
        w1, w2 = amg_chebyshev_weights(2.0, config.cheb_lower_ratio)
        return AMGLevelMatrix{typeof(row_ptr_c), typeof(diag_c)}(
            Int32(0),
            Int32(nc_total),
            Int32(0),
            row_ptr_c,
            allocate_device(backend, Int32, 1),
            zeros_device(backend, Float64, 1),
            diag_c,
            diag_excess_c,
            inv_diag_c,
            w1,
            w2,
        )
    end

    fine_edge_counts = allocate_device(backend, Int64, nf_owned)
    amg_count_coarse_edges_kernel!(backend, 256)(
        fine_edge_counts,
        mat.row_ptr,
        mat.col_idx,
        prolong.agg_id;
        ndrange = nf_owned,
    )
    fine_edge_ends = cumsum(fine_edge_counts)
    n_raw = device_last_int(fine_edge_ends)
    free_device_array!(fine_edge_counts)

    nnz_c = 0
    col_idx_c = allocate_device(backend, Int32, 1)
    edge_weight_c = zeros_device(backend, Float64, 1)

    if n_raw > 0
        fine_edge_offsets = allocate_device(backend, Int64, nf_owned)
        amg_shift_offsets_int64_kernel!(backend, 256)(fine_edge_offsets, fine_edge_ends; ndrange = nf_owned)
        free_device_array!(fine_edge_ends)

        raw_keys = allocate_device(backend, UInt64, n_raw)
        raw_vals = allocate_device(backend, Float64, n_raw)
        amg_emit_coarse_edges_kernel!(backend, 256)(
            raw_keys,
            raw_vals,
            fine_edge_offsets,
            mat.row_ptr,
            mat.col_idx,
            mat.edge_weight,
            prolong.agg_id;
            ndrange = nf_owned,
        )
        free_device_array!(fine_edge_offsets)

        perm = sortperm(raw_keys)
        s_keys = allocate_device(backend, UInt64, n_raw)
        s_vals = allocate_device(backend, Float64, n_raw)
        amg_gather_keys_vals_kernel!(backend, 256)(s_keys, s_vals, raw_keys, raw_vals, perm; ndrange = n_raw)
        free_device_array!(raw_keys)
        free_device_array!(raw_vals)
        free_device_array!(perm)

        is_new = allocate_device(backend, Int32, n_raw)
        amg_mark_unique_keys_kernel!(backend, 256)(is_new, s_keys; ndrange = n_raw)
        uniq_id = cumsum(is_new)
        nnz_c = device_last_int(uniq_id)
        free_device_array!(is_new)

        seg_start = allocate_device(backend, Int32, nnz_c)
        seg_end = allocate_device(backend, Int32, nnz_c)
        amg_find_seg_bounds_kernel!(backend, 256)(seg_start, seg_end, s_keys, uniq_id, Int32(n_raw); ndrange = n_raw)
        free_device_array!(uniq_id)

        free_device_array!(col_idx_c)
        free_device_array!(edge_weight_c)
        u_row = allocate_device(backend, Int32, nnz_c)
        col_idx_c = allocate_device(backend, Int32, nnz_c)
        edge_weight_c = allocate_device(backend, Float64, nnz_c)
        amg_reduce_unique_edges_kernel!(backend, 256)(
            u_row,
            col_idx_c,
            edge_weight_c,
            seg_start,
            seg_end,
            s_keys,
            s_vals;
            ndrange = nnz_c,
        )
        free_device_array!(seg_start)
        free_device_array!(seg_end)
        free_device_array!(s_keys)
        free_device_array!(s_vals)

        row_start = zeros_device(backend, Int32, nc_owned)
        row_end = zeros_device(backend, Int32, nc_owned)
        amg_find_row_bounds_kernel!(backend, 256)(row_start, row_end, u_row, Int32(nnz_c); ndrange = nnz_c)
        free_device_array!(u_row)

        row_counts_c = allocate_device(backend, Int32, nc_owned)
        amg_compute_agg_counts_kernel!(backend, 256)(row_counts_c, row_start, row_end; ndrange = nc_owned)
        free_device_array!(row_start)
        free_device_array!(row_end)

        row_ends_c = cumsum(row_counts_c)
        amg_build_row_ptr_from_ends_kernel!(backend, 256)(row_ptr_c, row_ends_c; ndrange = nc_owned)
        free_device_array!(row_counts_c)
        free_device_array!(row_ends_c)
    else
        free_device_array!(fine_edge_ends)
        fill!(row_ptr_c, Int32(1))
    end

    amg_assemble_coarse_diag_kernel!(backend, 256)(
        diag_c,
        diag_excess_c,
        inv_diag_c,
        row_ptr_c,
        edge_weight_c,
        prolong.agg_ptr,
        prolong.agg_members,
        mat.row_ptr,
        mat.col_idx,
        mat.edge_weight,
        mat.diag_excess,
        prolong.agg_id;
        ndrange = nc_owned,
    )

    w1, w2 = amg_chebyshev_weights(2.0, config.cheb_lower_ratio)
    return AMGLevelMatrix{typeof(row_ptr_c), typeof(edge_weight_c)}(
        Int32(nc_owned),
        Int32(nc_total),
        Int32(nnz_c),
        row_ptr_c,
        col_idx_c,
        edge_weight_c,
        diag_c,
        diag_excess_c,
        inv_diag_c,
        w1,
        w2,
    )
end

@kernel function amg_restrict_kernel!(
    r_coarse,
    @Const(r_fine),
    @Const(agg_ptr),
    @Const(agg_members),
)
    I = Int32(@index(Global))
    @inbounds begin
        s = agg_ptr[I]
        e = agg_ptr[I + Int32(1)] - Int32(1)
        acc = 0.0
        for k in s:e
            acc += r_fine[agg_members[k]]
        end
        r_coarse[I] = acc
    end
end

@kernel function amg_prolongate_add_kernel!(
    x_fine,
    @Const(e_coarse),
    @Const(agg_id),
)
    i = Int32(@index(Global))
    @inbounds begin
        I = agg_id[i]
        if I > Int32(0)
            x_fine[i] += e_coarse[I]
        end
    end
end

@kernel function amg_axpby_kernel!(y, @Const(a), alpha::Float64, @Const(b), beta::Float64)
    i = Int32(@index(Global))
    @inbounds if beta == 0.0
        y[i] = alpha * a[i]
    else
        y[i] = alpha * a[i] + beta * b[i]
    end
end

@kernel function amg_reduce5_step1_kernel!(
    red_out,
    @Const(c1),
    @Const(v1),
    @Const(b),
    n::Int32,
    n_groups::Int32,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    s1 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s2 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s3 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s4 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s5 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)

    l1 = 0.0
    l2 = 0.0
    l3 = 0.0
    l4 = 0.0
    l5 = 0.0
    stride = n_groups * Int32(AMG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(AMG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        c1i = c1[idx]
        v1i = v1[idx]
        bi = b[idx]
        l1 += c1i * v1i
        l2 += c1i * bi
        l3 += bi * bi
        l4 += bi * v1i
        l5 += v1i * v1i
        idx += stride
    end

    @inbounds begin
        s1[tid] = l1
        s2[tid] = l2
        s3[tid] = l3
        s4[tid] = l4
        s5[tid] = l5
    end
    @synchronize()

    off = Int32(AMG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s1[tid] += s1[tid + off]
                s2[tid] += s2[tid + off]
                s3[tid] += s3[tid + off]
                s4[tid] += s4[tid + off]
                s5[tid] += s5[tid + off]
            end
        end
        @synchronize()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(5)
        @inbounds begin
            red_out[base + Int32(1)] = s1[1]
            red_out[base + Int32(2)] = s2[1]
            red_out[base + Int32(3)] = s3[1]
            red_out[base + Int32(4)] = s4[1]
            red_out[base + Int32(5)] = s5[1]
        end
    end
end

@kernel function amg_reduce3_kernel!(
    red_out,
    @Const(c2),
    @Const(v1),
    @Const(v2),
    @Const(t),
    n::Int32,
    n_groups::Int32,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    s1 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s2 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s3 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)

    l1 = 0.0
    l2 = 0.0
    l3 = 0.0
    stride = n_groups * Int32(AMG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(AMG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        c2i = c2[idx]
        l1 += c2i * v1[idx]
        l2 += c2i * v2[idx]
        l3 += c2i * t[idx]
        idx += stride
    end

    @inbounds begin
        s1[tid] = l1
        s2[tid] = l2
        s3[tid] = l3
    end
    @synchronize()

    off = Int32(AMG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s1[tid] += s1[tid + off]
                s2[tid] += s2[tid + off]
                s3[tid] += s3[tid + off]
            end
        end
        @synchronize()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(3)
        @inbounds begin
            red_out[base + Int32(1)] = s1[1]
            red_out[base + Int32(2)] = s2[1]
            red_out[base + Int32(3)] = s3[1]
        end
    end
end

function amg_reduce5_step1(
    backend,
    amg::AMGHierarchy,
    c1::AbstractVector{Float64},
    v1::AbstractVector{Float64},
    b::AbstractVector{Float64},
    n::Int,
)
    loc = if n <= 0
        (0.0, 0.0, 0.0, 0.0, 0.0)
    elseif backend isa CPU
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        s5 = 0.0
        @inbounds for i in 1:n
            c1i = c1[i]
            v1i = v1[i]
            bi = b[i]
            s1 += c1i * v1i
            s2 += c1i * bi
            s3 += bi * bi
            s4 += bi * v1i
            s5 += v1i * v1i
        end
        (s1, s2, s3, s4, s5)
    else
        n_groups = min(cld(n, AMG_REDUCE_BLOCK_SIZE), AMG_REDUCE_MAX_BLOCKS)
        amg_reduce5_step1_kernel!(backend, AMG_REDUCE_BLOCK_SIZE)(
            amg.red_dev,
            c1,
            v1,
            b,
            Int32(n),
            Int32(n_groups);
            ndrange = n_groups * AMG_REDUCE_BLOCK_SIZE,
        )
        n_vals = 5 * n_groups
        copyto!(amg.red_host, 1, amg.red_dev, 1, n_vals)
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        s5 = 0.0
        @inbounds for g in 0:(n_groups - 1)
            base = 5 * g
            s1 += amg.red_host[base + 1]
            s2 += amg.red_host[base + 2]
            s3 += amg.red_host[base + 3]
            s4 += amg.red_host[base + 4]
            s5 += amg.red_host[base + 5]
        end
        (s1, s2, s3, s4, s5)
    end
    return pcg_allreduce_tuple(loc, amg.comm)
end

function amg_reduce3(
    backend,
    amg::AMGHierarchy,
    c2::AbstractVector{Float64},
    v1::AbstractVector{Float64},
    v2::AbstractVector{Float64},
    t::AbstractVector{Float64},
    n::Int,
)
    loc = if n <= 0
        (0.0, 0.0, 0.0)
    elseif backend isa CPU
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        @inbounds for i in 1:n
            c2i = c2[i]
            s1 += c2i * v1[i]
            s2 += c2i * v2[i]
            s3 += c2i * t[i]
        end
        (s1, s2, s3)
    else
        n_groups = min(cld(n, AMG_REDUCE_BLOCK_SIZE), AMG_REDUCE_MAX_BLOCKS)
        amg_reduce3_kernel!(backend, AMG_REDUCE_BLOCK_SIZE)(
            amg.red_dev,
            c2,
            v1,
            v2,
            t,
            Int32(n),
            Int32(n_groups);
            ndrange = n_groups * AMG_REDUCE_BLOCK_SIZE,
        )
        n_vals = 3 * n_groups
        copyto!(amg.red_host, 1, amg.red_dev, 1, n_vals)
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        @inbounds for g in 0:(n_groups - 1)
            base = 3 * g
            s1 += amg.red_host[base + 1]
            s2 += amg.red_host[base + 2]
            s3 += amg.red_host[base + 3]
        end
        (s1, s2, s3)
    end
    return pcg_allreduce_tuple(loc, amg.comm)
end

@kernel function amg_spmv_reduce5_kernel!(
    v1,
    red_out,
    @Const(c1),
    @Const(b),
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    @Const(diag),
    n::Int32,
    n_groups::Int32,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    s1 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s2 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s3 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s4 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s5 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)

    l1 = 0.0
    l2 = 0.0
    l3 = 0.0
    l4 = 0.0
    l5 = 0.0
    stride = n_groups * Int32(AMG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(AMG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        c1i = c1[idx]
        acc = diag[idx] * c1i
        s = row_ptr[idx]
        e = row_ptr[idx + Int32(1)] - Int32(1)
        for k in s:e
            acc -= edge_weight[k] * c1[col_idx[k]]
        end
        v1[idx] = acc
        bi = b[idx]
        l1 += c1i * acc
        l2 += c1i * bi
        l3 += bi * bi
        l4 += bi * acc
        l5 += acc * acc
        idx += stride
    end

    @inbounds begin
        s1[tid] = l1
        s2[tid] = l2
        s3[tid] = l3
        s4[tid] = l4
        s5[tid] = l5
    end
    @synchronize()

    off = Int32(AMG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s1[tid] += s1[tid + off]
                s2[tid] += s2[tid + off]
                s3[tid] += s3[tid + off]
                s4[tid] += s4[tid + off]
                s5[tid] += s5[tid + off]
            end
        end
        @synchronize()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(5)
        @inbounds begin
            red_out[base + Int32(1)] = s1[1]
            red_out[base + Int32(2)] = s2[1]
            red_out[base + Int32(3)] = s3[1]
            red_out[base + Int32(4)] = s4[1]
            red_out[base + Int32(5)] = s5[1]
        end
    end
end

@kernel function amg_spmv_reduce3_kernel!(
    v2,
    red_out,
    @Const(c2),
    @Const(v1),
    @Const(t),
    @Const(row_ptr),
    @Const(col_idx),
    @Const(edge_weight),
    @Const(diag),
    n::Int32,
    n_groups::Int32,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    s1 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s2 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)
    s3 = @localmem Float64 (AMG_REDUCE_BLOCK_SIZE,)

    l1 = 0.0
    l2 = 0.0
    l3 = 0.0
    stride = n_groups * Int32(AMG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(AMG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        c2i = c2[idx]
        acc = diag[idx] * c2i
        s = row_ptr[idx]
        e = row_ptr[idx + Int32(1)] - Int32(1)
        for k in s:e
            acc -= edge_weight[k] * c2[col_idx[k]]
        end
        v2[idx] = acc
        l1 += c2i * v1[idx]
        l2 += c2i * acc
        l3 += c2i * t[idx]
        idx += stride
    end

    @inbounds begin
        s1[tid] = l1
        s2[tid] = l2
        s3[tid] = l3
    end
    @synchronize()

    off = Int32(AMG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s1[tid] += s1[tid + off]
                s2[tid] += s2[tid + off]
                s3[tid] += s3[tid + off]
            end
        end
        @synchronize()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(3)
        @inbounds begin
            red_out[base + Int32(1)] = s1[1]
            red_out[base + Int32(2)] = s2[1]
            red_out[base + Int32(3)] = s3[1]
        end
    end
end

function amg_spmv_reduce5(
    backend,
    amg::AMGHierarchy,
    v1::AbstractVector{Float64},
    c1::AbstractVector{Float64},
    b::AbstractVector{Float64},
    mat::AMGLevelMatrix,
    n::Int,
)
    loc = if n <= 0
        (0.0, 0.0, 0.0, 0.0, 0.0)
    elseif backend isa CPU
        rp = mat.row_ptr
        ci = mat.col_idx
        ew = mat.edge_weight
        dg = mat.diag
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        s5 = 0.0
        @inbounds for i in 1:n
            c1i = c1[i]
            acc = dg[i] * c1i
            s = Int(rp[i])
            e = Int(rp[i + 1]) - 1
            for k in s:e
                acc -= ew[k] * c1[ci[k]]
            end
            v1[i] = acc
            bi = b[i]
            s1 += c1i * acc
            s2 += c1i * bi
            s3 += bi * bi
            s4 += bi * acc
            s5 += acc * acc
        end
        (s1, s2, s3, s4, s5)
    else
        n_groups = min(cld(n, AMG_REDUCE_BLOCK_SIZE), AMG_REDUCE_MAX_BLOCKS)
        if backend isa CUDABackend
            CUDA.@cuda threads = AMG_REDUCE_BLOCK_SIZE blocks = n_groups amg_spmv_reduce5_cuda_kernel!(
                v1,
                amg.red_dev,
                c1,
                b,
                mat.row_ptr,
                mat.col_idx,
                mat.edge_weight,
                mat.diag,
                Int32(n),
                Int32(n_groups),
            )
        else
            amg_spmv_reduce5_kernel!(backend, AMG_REDUCE_BLOCK_SIZE)(
                v1,
                amg.red_dev,
                c1,
                b,
                mat.row_ptr,
                mat.col_idx,
                mat.edge_weight,
                mat.diag,
                Int32(n),
                Int32(n_groups);
                ndrange = n_groups * AMG_REDUCE_BLOCK_SIZE,
            )
        end
        n_vals = 5 * n_groups
        copyto!(amg.red_host, 1, amg.red_dev, 1, n_vals)
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        s5 = 0.0
        @inbounds for g in 0:(n_groups - 1)
            base = 5 * g
            s1 += amg.red_host[base + 1]
            s2 += amg.red_host[base + 2]
            s3 += amg.red_host[base + 3]
            s4 += amg.red_host[base + 4]
            s5 += amg.red_host[base + 5]
        end
        (s1, s2, s3, s4, s5)
    end
    return pcg_allreduce_tuple(loc, amg.comm)
end

function amg_spmv_reduce3(
    backend,
    amg::AMGHierarchy,
    v2::AbstractVector{Float64},
    c2::AbstractVector{Float64},
    v1::AbstractVector{Float64},
    t::AbstractVector{Float64},
    mat::AMGLevelMatrix,
    n::Int,
)
    loc = if n <= 0
        (0.0, 0.0, 0.0)
    elseif backend isa CPU
        rp = mat.row_ptr
        ci = mat.col_idx
        ew = mat.edge_weight
        dg = mat.diag
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        @inbounds for i in 1:n
            c2i = c2[i]
            acc = dg[i] * c2i
            s = Int(rp[i])
            e = Int(rp[i + 1]) - 1
            for k in s:e
                acc -= ew[k] * c2[ci[k]]
            end
            v2[i] = acc
            s1 += c2i * v1[i]
            s2 += c2i * acc
            s3 += c2i * t[i]
        end
        (s1, s2, s3)
    else
        n_groups = min(cld(n, AMG_REDUCE_BLOCK_SIZE), AMG_REDUCE_MAX_BLOCKS)
        if backend isa CUDABackend
            CUDA.@cuda threads = AMG_REDUCE_BLOCK_SIZE blocks = n_groups amg_spmv_reduce3_cuda_kernel!(
                v2,
                amg.red_dev,
                c2,
                v1,
                t,
                mat.row_ptr,
                mat.col_idx,
                mat.edge_weight,
                mat.diag,
                Int32(n),
                Int32(n_groups),
            )
        else
            amg_spmv_reduce3_kernel!(backend, AMG_REDUCE_BLOCK_SIZE)(
                v2,
                amg.red_dev,
                c2,
                v1,
                t,
                mat.row_ptr,
                mat.col_idx,
                mat.edge_weight,
                mat.diag,
                Int32(n),
                Int32(n_groups);
                ndrange = n_groups * AMG_REDUCE_BLOCK_SIZE,
            )
        end
        n_vals = 3 * n_groups
        copyto!(amg.red_host, 1, amg.red_dev, 1, n_vals)
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        @inbounds for g in 0:(n_groups - 1)
            base = 3 * g
            s1 += amg.red_host[base + 1]
            s2 += amg.red_host[base + 2]
            s3 += amg.red_host[base + 3]
        end
        (s1, s2, s3)
    end
    return pcg_allreduce_tuple(loc, amg.comm)
end

function build_coarse_direct_solver(mat::AMGLevelMatrix, zero_mean::Bool)
    n = Int(mat.n_owned)
    row_ptr_h = to_host(mat.row_ptr)
    col_idx_h = to_host(mat.col_idx)
    edge_w_h = to_host(mat.edge_weight)
    diag_h = to_host(mat.diag)

    active_mask = Vector{Bool}(undef, n)
    n_active = 0
    sum_diag = 0.0
    max_diag = 0.0
    @inbounds for i in 1:n
        d = diag_h[i]
        act = d > 0.0
        active_mask[i] = act
        if act
            n_active += 1
            sum_diag += d
            if d > max_diag
                max_diag = d
            end
        end
    end

    M = zeros(Float64, n, n)
    @inbounds for i in 1:n
        if active_mask[i]
            M[i, i] = diag_h[i]
            for k in row_ptr_h[i]:(row_ptr_h[i + 1] - Int32(1))
                j = Int(col_idx_h[k])
                if 1 <= j <= n
                    M[i, j] -= edge_w_h[k]
                end
            end
        else
            M[i, i] = 1.0
        end
    end

    if zero_mean && n_active > 0
        shift = (sum_diag / Float64(n_active)) / Float64(n_active)
        @inbounds for j in 1:n
            active_mask[j] || continue
            for i in 1:n
                active_mask[i] || continue
                M[i, j] += shift
            end
        end
    end

    factor = cholesky(Symmetric(M); check = false)
    if !issuccess(factor)
        reg = max(1.0e-11 * max(max_diag, 1.0), 1.0e-15)
        @inbounds for i in 1:n
            if active_mask[i]
                M[i, i] += reg
            end
        end
        factor = cholesky(Symmetric(M); check = false)
        if !issuccess(factor)
            factor = bunchkaufman(Symmetric(M); check = false)
        end
    end

    return AMGCoarseDirect(
        Int32(n),
        Int32(n_active),
        zero_mean,
        active_mask,
        factor,
        zeros(Float64, n),
        zeros(Float64, n),
    )
end

function apply_coarse_direct!(
    x::AbstractVector{Float64},
    b::AbstractVector{Float64},
    cd::AMGCoarseDirect,
)
    n = Int(cd.n)
    n == 0 && return x
    copyto!(cd.rhs_buf, 1, b, 1, n)
    @inbounds for i in 1:n
        if !cd.active_mask[i]
            cd.rhs_buf[i] = 0.0
        end
    end
    if cd.zero_mean && cd.n_active > 0
        s = 0.0
        @inbounds for i in 1:n
            if cd.active_mask[i]
                s += cd.rhs_buf[i]
            end
        end
        m = s / Float64(cd.n_active)
        @inbounds for i in 1:n
            if cd.active_mask[i]
                cd.rhs_buf[i] -= m
            end
        end
    end

    ldiv!(cd.sol_buf, cd.factor, cd.rhs_buf)

    @inbounds for i in 1:n
        if !cd.active_mask[i]
            cd.sol_buf[i] = 0.0
        end
    end
    if cd.zero_mean && cd.n_active > 0
        s = 0.0
        @inbounds for i in 1:n
            if cd.active_mask[i]
                s += cd.sol_buf[i]
            end
        end
        m = s / Float64(cd.n_active)
        @inbounds for i in 1:n
            if cd.active_mask[i]
                cd.sol_buf[i] -= m
            end
        end
    end

    copyto!(x, 1, cd.sol_buf, 1, n)
    return x
end

function copy_amg_matrix_to_host(gm::AMGLevelMatrix)
    return AMGLevelMatrix{Vector{Int32}, Vector{Float64}}(
        gm.n_owned,
        gm.n_total,
        gm.nnz_off,
        to_host(gm.row_ptr),
        to_host(gm.col_idx),
        to_host(gm.edge_weight),
        to_host(gm.diag),
        to_host(gm.diag_excess),
        to_host(gm.inv_diag),
        gm.omega1,
        gm.omega2,
    )
end

function build_agglomerated_cpu_tail(
    mat::AMGLevelMatrix,
    halo,
    comm,
    config::AMGConfig,
    zero_mean::Bool,
)
    n_ranks = Int(MPI.Comm_size(comm))
    rank = Int(MPI.Comm_rank(comm))
    no = Int(mat.n_owned)
    nnz = Int(mat.nnz_off)

    rank_counts = MPI.Allgather(Int32(no), comm)
    rank_nnz = MPI.Allgather(Int32(nnz), comm)

    rank_displs = Vector{Int32}(undef, n_ranks)
    nnz_displs = Vector{Int32}(undef, n_ranks)
    off_n = Int32(0)
    off_e = Int32(0)
    for r in 1:n_ranks
        rank_displs[r] = off_n
        nnz_displs[r] = off_e
        off_n += rank_counts[r]
        off_e += rank_nnz[r]
    end
    global_n = Int(off_n)
    global_nnz = Int(off_e)

    row_ptr_h = to_host(mat.row_ptr)
    col_idx_h = to_host(mat.col_idx)
    edge_w_h = to_host(mat.edge_weight)
    diag_h = no > 0 ? Array(view(mat.diag, 1:no)) : Float64[]
    excess_h = no > 0 ? Array(view(mat.diag_excess, 1:no)) : Float64[]

    local_rc = Vector{Int32}(undef, no)
    @inbounds for i in 1:no
        local_rc[i] = row_ptr_h[i + 1] - row_ptr_h[i]
    end
    local_gcol = Vector{Int32}(undef, nnz)
    gids = halo.global_ids
    @inbounds for k in 1:nnz
        local_gcol[k] = Int32(gids[col_idx_h[k]])
    end
    local_ew = nnz > 0 ? edge_w_h[1:nnz] : Float64[]

    glob_rc = Vector{Int32}(undef, global_n)
    glob_diag = Vector{Float64}(undef, global_n)
    glob_excess = Vector{Float64}(undef, global_n)
    glob_col = Vector{Int32}(undef, max(global_nnz, 1))
    glob_ew = Vector{Float64}(undef, max(global_nnz, 1))

    MPI.Allgatherv!(local_rc, VBuffer(glob_rc, rank_counts, rank_displs), comm)
    MPI.Allgatherv!(diag_h, VBuffer(glob_diag, rank_counts, rank_displs), comm)
    MPI.Allgatherv!(excess_h, VBuffer(glob_excess, rank_counts, rank_displs), comm)
    if global_nnz > 0
        MPI.Allgatherv!(local_gcol, VBuffer(view(glob_col, 1:global_nnz), rank_nnz, nnz_displs), comm)
        MPI.Allgatherv!(local_ew, VBuffer(view(glob_ew, 1:global_nnz), rank_nnz, nnz_displs), comm)
    end

    glob_row_ptr = Vector{Int32}(undef, global_n + 1)
    glob_row_ptr[1] = Int32(1)
    @inbounds for i in 1:global_n
        glob_row_ptr[i + 1] = glob_row_ptr[i] + glob_rc[i]
    end
    glob_inv_diag = Vector{Float64}(undef, max(global_n, 1))
    @inbounds for i in 1:global_n
        d = glob_diag[i]
        glob_inv_diag[i] = d > 0.0 ? (1.0 / d) : 0.0
    end

    w1, w2 = amg_chebyshev_weights(2.0, config.cheb_lower_ratio)
    mat_glob = AMGLevelMatrix{Vector{Int32}, Vector{Float64}}(
        Int32(global_n),
        Int32(global_n),
        Int32(global_nnz),
        glob_row_ptr,
        glob_col,
        glob_ew,
        glob_diag,
        glob_excess,
        glob_inv_diag,
        w1,
        w2,
    )

    local_cfg = AMGConfig(
        cycle = config.cycle,
        smoother = config.smoother,
        aggr_passes = config.aggr_passes,
        matching_rounds = config.matching_rounds,
        strength_theta = config.strength_theta,
        diag_drop_factor = config.diag_drop_factor,
        cheb_lower_ratio = config.cheb_lower_ratio,
        jacobi_omega = config.jacobi_omega,
        coarse_direct_threshold = config.coarse_direct_threshold,
        cpu_coarse_threshold = config.cpu_coarse_threshold,
        agglomerate_threshold = config.agglomerate_threshold,
        max_levels = config.max_levels,
    )
    local_amg = build_amg_hierarchy(
        mat_glob;
        config = local_cfg,
        zero_mean = zero_mean,
        halo = nothing,
        comm = nothing,
        alloc_finest_kcycle = false,
    )

    return AMGAgglomeratedTail(
        local_amg,
        comm,
        rank_displs[rank + 1],
        Int32(no),
        Int32(global_n),
        rank_counts,
        rank_displs,
        zeros(Float64, no),
        zeros(Float64, no),
        zeros(Float64, global_n),
        zeros(Float64, global_n),
    )
end

function make_amg_level(
    mat::AMGLevelMatrix{VI, VF},
    prolong::Union{Nothing, AMGProlongation{VI}},
    halo::HM,
    global_n::Int64,
    is_finest::Bool;
    alloc_kcycle_bufs::Bool = !is_finest,
    is_tail_entry::Bool = false,
) where {VI, VF, HM}
    backend = KernelAbstractions.get_backend(mat.diag)
    no = Int(mat.n_owned)
    nt = max(Int(mat.n_total), 1)
    need_halo_zero = nt > no
    alloc_vec(n) = need_halo_zero ? zeros_device(backend, Float64, n) : allocate_device(backend, Float64, n)
    empty_v = allocate_device(backend, Float64, 0)
    if is_tail_entry
        return AMGLevel{VI, VF, HM}(
            mat,
            prolong,
            halo,
            global_n,
            empty_v,
            empty_v,
            allocate_device(backend, Float64, nt),
            allocate_device(backend, Float64, nt),
            empty_v,
            empty_v,
            empty_v,
            empty_v,
            empty_v,
        )
    end
    r_buf = (backend isa CPU || backend isa CUDABackend) ? empty_v : allocate_device(backend, Float64, nt)
    tmp_buf = alloc_vec(nt)
    x_buf = is_finest ? empty_v : alloc_vec(nt)
    b_buf = is_finest ? empty_v : allocate_device(backend, Float64, nt)
    if !alloc_kcycle_bufs
        return AMGLevel{VI, VF, HM}(
            mat,
            prolong,
            halo,
            global_n,
            r_buf,
            tmp_buf,
            x_buf,
            b_buf,
            empty_v,
            empty_v,
            empty_v,
            empty_v,
            empty_v,
        )
    end
    return AMGLevel{VI, VF, HM}(
        mat,
        prolong,
        halo,
        global_n,
        r_buf,
        tmp_buf,
        x_buf,
        b_buf,
        alloc_vec(nt),
        allocate_device(backend, Float64, nt),
        alloc_vec(nt),
        allocate_device(backend, Float64, nt),
        allocate_device(backend, Float64, nt),
    )
end

"""
    build_amg_hierarchy(mat0::AMGLevelMatrix; config=AMGConfig(), zero_mean=false, halo=nothing, comm=nothing) -> AMGHierarchy

Construct a complete pure-Julia GPU/CPU Unsmoothed Aggregation AMG hierarchy
starting from level-0 CSR operator `mat0`.

When `comm !== nothing` and `halo !== nothing`, builds strictly rank-local
aggregates with lightweight global coarse halo exchanges and automatically
agglomerates onto a replicated local CPU hierarchy once global DOFs fall below
`config.agglomerate_threshold`. On single-GPU backends, transfers coarsening
directly to a host CPU tail once coarse DOFs fall at or below
`config.cpu_coarse_threshold`, preserving exact K-cycle parity without
launching tiny coarse-grid CUDA kernels.
"""
function build_amg_hierarchy(
    mat0::AMGLevelMatrix{VI, VF};
    config::AMGConfig = AMGConfig(),
    zero_mean::Bool = false,
    halo = nothing,
    comm = nothing,
    alloc_finest_kcycle::Bool = false,
    level_parity_offset::Int = 0,
) where {VI, VF}
    backend = KernelAbstractions.get_backend(mat0.diag)
    is_dist = (comm !== nothing) && (halo !== nothing) && (Int(MPI.Comm_size(comm)) > 1)
    global_n_cur = is_dist ? Int64(MPI.Allreduce(Int64(mat0.n_owned), MPI.SUM, comm)) : Int64(mat0.n_owned)

    HM = is_dist ? typeof(halo) : Nothing
    levels = Vector{AMGLevel{VI, VF, HM}}()
    coarse_direct = nothing
    cpu_tail = nothing
    agglomerated_tail = nothing
    is_gpu = !(backend isa CPU)

    cur_mat = mat0
    cur_halo = is_dist ? halo : nothing
    lvl_idx = 1

    while true
        is_finest = (lvl_idx == 1)
        global_lvl = lvl_idx + level_parity_offset
        need_kbuf = (config.cycle == :kcycle) && (is_finest ? alloc_finest_kcycle : iseven(global_lvl))

        if is_dist && (global_n_cur <= Int64(config.agglomerate_threshold) || global_lvl >= Int(config.max_levels))
            agglomerated_tail = build_agglomerated_cpu_tail(cur_mat, cur_halo, comm, config, zero_mean)
            push!(levels, make_amg_level(cur_mat, nothing, cur_halo, global_n_cur, is_finest; alloc_kcycle_bufs = need_kbuf))
            break
        end

        if !is_dist && (global_n_cur <= Int64(config.coarse_direct_threshold) || global_lvl >= Int(config.max_levels))
            coarse_direct = build_coarse_direct_solver(cur_mat, zero_mean)
            push!(levels, make_amg_level(cur_mat, nothing, nothing, global_n_cur, is_finest; alloc_kcycle_bufs = need_kbuf))
            break
        end

        if !is_dist && is_gpu && lvl_idx >= 2 && global_n_cur <= Int64(config.cpu_coarse_threshold)
            cpu_mat = copy_amg_matrix_to_host(cur_mat)
            kcycle_entry = (config.cycle == :kcycle) && iseven(global_lvl)
            local_amg = build_amg_hierarchy(
                cpu_mat;
                config = config,
                zero_mean = zero_mean,
                halo = nothing,
                comm = nothing,
                alloc_finest_kcycle = kcycle_entry,
                level_parity_offset = global_lvl - 1,
            )
            n_entry = Int(cur_mat.n_owned)
            cpu_tail = AMGCpuTail(
                local_amg,
                Int32(n_entry),
                kcycle_entry && length(local_amg.levels) > 1,
                zeros(Float64, n_entry),
                zeros(Float64, n_entry),
            )
            push!(levels, make_amg_level(cur_mat, nothing, nothing, global_n_cur, is_finest; alloc_kcycle_bufs = false, is_tail_entry = true))
            break
        end

        agg_owned, n_coarse_owned = compute_pairwise_aggregates(cur_mat, config)
        global_n_next = is_dist ? Int64(MPI.Allreduce(Int64(n_coarse_owned), MPI.SUM, comm)) : Int64(n_coarse_owned)

        stalled = (global_n_next == 0) || (global_n_next >= Int64(floor(0.85 * Float64(global_n_cur))))
        if stalled
            free_device_array!(agg_owned)
            if is_dist && global_n_cur <= Int64(config.agglomerate_threshold)
                agglomerated_tail = build_agglomerated_cpu_tail(cur_mat, cur_halo, comm, config, zero_mean)
                push!(levels, make_amg_level(cur_mat, nothing, cur_halo, global_n_cur, is_finest; alloc_kcycle_bufs = need_kbuf))
            elseif !is_dist && global_n_cur <= Int64(config.coarse_direct_threshold)
                coarse_direct = build_coarse_direct_solver(cur_mat, zero_mean)
                push!(levels, make_amg_level(cur_mat, nothing, nothing, global_n_cur, is_finest; alloc_kcycle_bufs = need_kbuf))
            else
                push!(levels, make_amg_level(cur_mat, nothing, cur_halo, global_n_cur, is_finest; alloc_kcycle_bufs = need_kbuf))
            end
            break
        end

        if is_dist
            agg_total, next_halo, n_coarse_total = build_coarse_halo_map(
                cur_halo,
                agg_owned,
                n_coarse_owned,
                backend,
            )
            free_device_array!(agg_owned)
        else
            agg_total = agg_owned
            next_halo = nothing
            n_coarse_total = n_coarse_owned
        end

        prolong = build_prolongation_csr(
            backend,
            agg_total,
            Int(cur_mat.n_owned),
            Int(cur_mat.n_total),
            n_coarse_owned,
            n_coarse_total,
        )
        next_mat = assemble_galerkin_coarse_matrix(cur_mat, prolong, config)

        push!(levels, make_amg_level(cur_mat, prolong, cur_halo, global_n_cur, is_finest; alloc_kcycle_bufs = need_kbuf))
        cur_mat = next_mat
        cur_halo = next_halo
        global_n_cur = global_n_next
        lvl_idx += 1
    end

    red_len = 5 * AMG_REDUCE_MAX_BLOCKS
    red_dev = is_gpu ? allocate_device(backend, Float64, red_len) : zeros(Float64, 0)
    red_host = is_gpu ? zeros(Float64, red_len) : zeros(Float64, 0)

    return AMGHierarchy(
        config,
        zero_mean,
        is_dist ? comm : nothing,
        levels,
        coarse_direct,
        cpu_tail,
        agglomerated_tail,
        red_dev,
        red_host,
        Int32(level_parity_offset),
    )
end

"""
    build_amg_hierarchy(graph::FaceGraph, face_weight, diag; n_owned=Int(graph.n_cells), n_total=length(diag), config=AMGConfig(), zero_mean=false, halo=nothing, comm=nothing) -> AMGHierarchy

Convenience constructor extracting the level-0 symmetric M-matrix from `graph`,
`face_weight`, and `diag` before constructing the full `AMGHierarchy`.
"""
function build_amg_hierarchy(
    graph::FaceGraph,
    face_weight::AbstractVector{Float64},
    diag::AbstractVector{Float64};
    n_owned::Integer = Int(graph.n_cells),
    n_total::Integer = max(Int(n_owned), length(diag)),
    config::AMGConfig = AMGConfig(),
    zero_mean::Bool = false,
    halo = nothing,
    comm = nothing,
)
    mat0 = build_amg_level0_from_graph(
        graph,
        face_weight,
        diag;
        n_owned = n_owned,
        n_total = n_total,
        config = config,
    )
    return build_amg_hierarchy(
        mat0;
        config = config,
        zero_mean = zero_mean,
        halo = halo,
        comm = comm,
    )
end

function amg_presmooth!(
    x::AbstractVector{Float64},
    b::AbstractVector{Float64},
    lvl::AMGLevel,
    config::AMGConfig,
)
    mat = lvl.mat
    no = Int(mat.n_owned)
    backend = KernelAbstractions.get_backend(x)
    if backend isa CPU
        inv_d = mat.inv_diag
        if config.smoother == :jacobi
            om = config.jacobi_omega
            @inbounds for c in 1:no
                x[c] = om * inv_d[c] * b[c]
            end
        else
            tmp = lvl.tmp_buf
            w1 = mat.omega1
            @inbounds for c in 1:no
                tmp[c] = w1 * inv_d[c] * b[c]
            end
            if lvl.halo !== nothing
                exchange_halo!(tmp, lvl.halo)
            end
            rp = mat.row_ptr
            ci = mat.col_idx
            ew = mat.edge_weight
            dg = mat.diag
            w2 = mat.omega2
            @inbounds for c in 1:no
                tc = tmp[c]
                acc = dg[c] * tc
                s = Int(rp[c])
                e = Int(rp[c + 1]) - 1
                for k in s:e
                    acc -= ew[k] * tmp[ci[k]]
                end
                x[c] = tc + w2 * inv_d[c] * (b[c] - acc)
            end
        end
        return x
    elseif backend isa CUDABackend
        if config.smoother == :jacobi
            if no > 0
                CUDA.@cuda threads = 256 blocks = cld(no, 256) amg_scale_inv_diag_cuda_kernel!(
                    x, b, mat.inv_diag, config.jacobi_omega, Int32(no),
                )
            end
        else
            if no > 0
                CUDA.@cuda threads = 256 blocks = cld(no, 256) amg_scale_inv_diag_cuda_kernel!(
                    lvl.tmp_buf, b, mat.inv_diag, mat.omega1, Int32(no),
                )
            end
            if lvl.halo !== nothing
                exchange_halo!(lvl.tmp_buf, lvl.halo)
            end
            if no > 0
                CUDA.@cuda threads = 256 blocks = cld(no, 256) amg_damped_jacobi_step_cuda_kernel!(
                    x,
                    lvl.tmp_buf,
                    b,
                    mat.row_ptr,
                    mat.col_idx,
                    mat.edge_weight,
                    mat.diag,
                    mat.inv_diag,
                    mat.omega2,
                    Int32(no),
                )
            end
        end
        return x
    end
    if config.smoother == :jacobi
        if no > 0
            amg_scale_inv_diag_kernel!(backend, 256)(x, b, mat.inv_diag, config.jacobi_omega; ndrange = no)
        end
    else
        if no > 0
            amg_scale_inv_diag_kernel!(backend, 256)(lvl.tmp_buf, b, mat.inv_diag, mat.omega1; ndrange = no)
        end
        if lvl.halo !== nothing
            exchange_halo!(lvl.tmp_buf, lvl.halo)
        end
        if no > 0
            amg_damped_jacobi_step_kernel!(backend, 256)(
                x,
                lvl.tmp_buf,
                b,
                mat.row_ptr,
                mat.col_idx,
                mat.edge_weight,
                mat.diag,
                mat.inv_diag,
                mat.omega2;
                ndrange = no,
            )
        end
    end
    return x
end

function amg_postsmooth!(
    x::AbstractVector{Float64},
    b::AbstractVector{Float64},
    lvl::AMGLevel,
    config::AMGConfig,
)
    mat = lvl.mat
    no = Int(mat.n_owned)
    backend = KernelAbstractions.get_backend(x)
    if backend isa CPU
        rp = mat.row_ptr
        ci = mat.col_idx
        ew = mat.edge_weight
        dg = mat.diag
        inv_d = mat.inv_diag
        tmp = lvl.tmp_buf
        if config.smoother == :jacobi
            if lvl.halo !== nothing
                exchange_halo!(x, lvl.halo)
            end
            om = config.jacobi_omega
            @inbounds for c in 1:no
                xc = x[c]
                acc = dg[c] * xc
                s = Int(rp[c])
                e = Int(rp[c + 1]) - 1
                for k in s:e
                    acc -= ew[k] * x[ci[k]]
                end
                tmp[c] = xc + om * inv_d[c] * (b[c] - acc)
            end
            @inbounds for c in 1:no
                x[c] = tmp[c]
            end
        else
            if lvl.halo !== nothing
                exchange_halo!(x, lvl.halo)
            end
            w2 = mat.omega2
            @inbounds for c in 1:no
                xc = x[c]
                acc = dg[c] * xc
                s = Int(rp[c])
                e = Int(rp[c + 1]) - 1
                for k in s:e
                    acc -= ew[k] * x[ci[k]]
                end
                tmp[c] = xc + w2 * inv_d[c] * (b[c] - acc)
            end
            if lvl.halo !== nothing
                exchange_halo!(tmp, lvl.halo)
            end
            w1 = mat.omega1
            @inbounds for c in 1:no
                tc = tmp[c]
                acc = dg[c] * tc
                s = Int(rp[c])
                e = Int(rp[c + 1]) - 1
                for k in s:e
                    acc -= ew[k] * tmp[ci[k]]
                end
                x[c] = tc + w1 * inv_d[c] * (b[c] - acc)
            end
        end
        return x
    elseif backend isa CUDABackend
        if config.smoother == :jacobi
            if lvl.halo !== nothing
                exchange_halo!(x, lvl.halo)
            end
            if no > 0
                CUDA.@cuda threads = 256 blocks = cld(no, 256) amg_damped_jacobi_step_cuda_kernel!(
                    lvl.tmp_buf,
                    x,
                    b,
                    mat.row_ptr,
                    mat.col_idx,
                    mat.edge_weight,
                    mat.diag,
                    mat.inv_diag,
                    config.jacobi_omega,
                    Int32(no),
                )
                copyto!(x, 1, lvl.tmp_buf, 1, no)
            end
        else
            if lvl.halo !== nothing
                exchange_halo!(x, lvl.halo)
            end
            if no > 0
                CUDA.@cuda threads = 256 blocks = cld(no, 256) amg_damped_jacobi_step_cuda_kernel!(
                    lvl.tmp_buf,
                    x,
                    b,
                    mat.row_ptr,
                    mat.col_idx,
                    mat.edge_weight,
                    mat.diag,
                    mat.inv_diag,
                    mat.omega2,
                    Int32(no),
                )
            end
            if lvl.halo !== nothing
                exchange_halo!(lvl.tmp_buf, lvl.halo)
            end
            if no > 0
                CUDA.@cuda threads = 256 blocks = cld(no, 256) amg_damped_jacobi_step_cuda_kernel!(
                    x,
                    lvl.tmp_buf,
                    b,
                    mat.row_ptr,
                    mat.col_idx,
                    mat.edge_weight,
                    mat.diag,
                    mat.inv_diag,
                    mat.omega1,
                    Int32(no),
                )
            end
        end
        return x
    end
    if config.smoother == :jacobi
        if lvl.halo !== nothing
            exchange_halo!(x, lvl.halo)
        end
        if no > 0
            amg_damped_jacobi_step_kernel!(backend, 256)(
                lvl.tmp_buf,
                x,
                b,
                mat.row_ptr,
                mat.col_idx,
                mat.edge_weight,
                mat.diag,
                mat.inv_diag,
                config.jacobi_omega;
                ndrange = no,
            )
            copyto!(x, 1, lvl.tmp_buf, 1, no)
        end
    else
        if lvl.halo !== nothing
            exchange_halo!(x, lvl.halo)
        end
        if no > 0
            amg_damped_jacobi_step_kernel!(backend, 256)(
                lvl.tmp_buf,
                x,
                b,
                mat.row_ptr,
                mat.col_idx,
                mat.edge_weight,
                mat.diag,
                mat.inv_diag,
                mat.omega2;
                ndrange = no,
            )
        end
        if lvl.halo !== nothing
            exchange_halo!(lvl.tmp_buf, lvl.halo)
        end
        if no > 0
            amg_damped_jacobi_step_kernel!(backend, 256)(
                x,
                lvl.tmp_buf,
                b,
                mat.row_ptr,
                mat.col_idx,
                mat.edge_weight,
                mat.diag,
                mat.inv_diag,
                mat.omega1;
                ndrange = no,
            )
        end
    end
    return x
end

function apply_agglomerated_tail!(
    x::AbstractVector{Float64},
    b::AbstractVector{Float64},
    tail::AMGAgglomeratedTail,
    use_kcycle::Bool,
)
    nl = Int(tail.n_local)
    if nl > 0
        copyto!(tail.rhs_loc_host, 1, b, 1, nl)
    end
    MPI.Allgatherv!(
        tail.rhs_loc_host,
        VBuffer(tail.rhs_glob, tail.rank_counts, tail.rank_displs),
        tail.comm,
    )
    apply_amg_preconditioner!(tail.sol_glob, tail.rhs_glob, tail.local_amg)
    if nl > 0
        off = Int(tail.rank_offset)
        @inbounds for i in 1:nl
            tail.sol_loc_host[i] = tail.sol_glob[off + i]
        end
        copyto!(x, 1, tail.sol_loc_host, 1, nl)
    end
    return x
end

function apply_cpu_tail!(
    x::AbstractVector{Float64},
    b::AbstractVector{Float64},
    tail::AMGCpuTail,
    use_kcycle::Bool,
)
    n = Int(tail.n)
    n == 0 && return x
    copyto!(tail.rhs_host, 1, b, 1, n)
    if use_kcycle && tail.kcycle_entry
        amg_kcycle!(tail.sol_host, tail.rhs_host, tail.local_amg, 1)
    else
        apply_amg_preconditioner!(tail.sol_host, tail.rhs_host, tail.local_amg)
    end
    copyto!(x, 1, tail.sol_host, 1, n)
    return x
end

function amg_bcycle!(
    x::AbstractVector{Float64},
    b::AbstractVector{Float64},
    amg::AMGHierarchy,
    lvl_idx::Int,
)
    lvl = amg.levels[lvl_idx]
    n_levels = length(amg.levels)
    global_lvl = lvl_idx + Int(amg.level_parity_offset)

    if lvl_idx == n_levels
        if amg.agglomerated_tail !== nothing
            use_k = (amg.config.cycle == :kcycle) && (lvl_idx > 1)
            return apply_agglomerated_tail!(x, b, amg.agglomerated_tail, use_k)
        elseif amg.cpu_tail !== nothing
            use_k = (amg.config.cycle == :kcycle) && iseven(global_lvl)
            return apply_cpu_tail!(x, b, amg.cpu_tail, use_k)
        elseif amg.coarse_direct !== nothing
            return apply_coarse_direct!(x, b, amg.coarse_direct)
        else
            return amg_presmooth!(x, b, lvl, amg.config)
        end
    end

    mat = lvl.mat
    no = Int(mat.n_owned)
    backend = KernelAbstractions.get_backend(x)

    amg_presmooth!(x, b, lvl, amg.config)

    if lvl.halo !== nothing
        exchange_halo!(x, lvl.halo)
    end
    prolong = lvl.prolong
    next_lvl = amg.levels[lvl_idx + 1]
    nc = Int(prolong.n_coarse_owned)
    if nc > 0
        if backend isa CPU
            rp = mat.row_ptr
            ci = mat.col_idx
            ew = mat.edge_weight
            dg = mat.diag
            ap = prolong.agg_ptr
            am = prolong.agg_members
            bc = next_lvl.b_buf
            @inbounds for I in 1:nc
                sa = Int(ap[I])
                ea = Int(ap[I + 1]) - 1
                r_sum = 0.0
                for m in sa:ea
                    c = Int(am[m])
                    acc = dg[c] * x[c]
                    sr = Int(rp[c])
                    er = Int(rp[c + 1]) - 1
                    for k in sr:er
                        acc -= ew[k] * x[ci[k]]
                    end
                    r_sum += b[c] - acc
                end
                bc[I] = r_sum
            end
        elseif backend isa CUDABackend
            CUDA.@cuda threads = 256 blocks = cld(nc, 256) amg_residual_restrict_cuda_kernel!(
                next_lvl.b_buf,
                b,
                x,
                mat.row_ptr,
                mat.col_idx,
                mat.edge_weight,
                mat.diag,
                prolong.agg_ptr,
                prolong.agg_members,
                Int32(nc),
            )
        else
            if no > 0
                amg_residual_kernel!(backend, 256)(
                    lvl.r_buf,
                    b,
                    x,
                    mat.row_ptr,
                    mat.col_idx,
                    mat.edge_weight,
                    mat.diag;
                    ndrange = no,
                )
            end
            amg_restrict_kernel!(backend, 256)(
                next_lvl.b_buf,
                lvl.r_buf,
                prolong.agg_ptr,
                prolong.agg_members;
                ndrange = nc,
            )
        end
    end

    if amg.config.cycle == :kcycle && isodd(global_lvl) && (lvl_idx + 1 < n_levels)
        amg_kcycle!(next_lvl.x_buf, next_lvl.b_buf, amg, lvl_idx + 1)
    else
        amg_bcycle!(next_lvl.x_buf, next_lvl.b_buf, amg, lvl_idx + 1)
    end

    if no > 0
        if backend isa CPU
            aid = prolong.agg_id
            xc = next_lvl.x_buf
            @inbounds for i in 1:no
                I = aid[i]
                if I > Int32(0)
                    x[i] += xc[I]
                end
            end
        elseif backend isa CUDABackend
            CUDA.@cuda threads = 256 blocks = cld(no, 256) amg_prolongate_add_cuda_kernel!(
                x,
                next_lvl.x_buf,
                prolong.agg_id,
                Int32(no),
            )
        else
            amg_prolongate_add_kernel!(backend, 256)(
                x,
                next_lvl.x_buf,
                prolong.agg_id;
                ndrange = no,
            )
        end
    end

    amg_postsmooth!(x, b, lvl, amg.config)
    return x
end

@inline function amg_axpby_dispatch!(backend, y, a, alpha::Float64, b, beta::Float64, no::Int)
    no == 0 && return y
    if backend isa CPU
        if beta == 0.0
            @inbounds for i in 1:no
                y[i] = alpha * a[i]
            end
        else
            @inbounds for i in 1:no
                y[i] = alpha * a[i] + beta * b[i]
            end
        end
    elseif backend isa CUDABackend
        CUDA.@cuda threads = 256 blocks = cld(no, 256) amg_axpby_cuda_kernel!(y, a, alpha, b, beta, Int32(no))
    else
        amg_axpby_kernel!(backend, 256)(y, a, alpha, b, beta; ndrange = no)
    end
    return y
end

function amg_kcycle!(
    x::AbstractVector{Float64},
    b::AbstractVector{Float64},
    amg::AMGHierarchy,
    lvl_idx::Int,
)
    lvl = amg.levels[lvl_idx]
    mat = lvl.mat
    no = Int(mat.n_owned)
    backend = KernelAbstractions.get_backend(x)

    amg_bcycle!(lvl.c1_buf, b, amg, lvl_idx)
    if lvl.halo !== nothing
        exchange_halo!(lvl.c1_buf, lvl.halo)
    end
    rho1, alpha1, bb, bv1, v1v1 = amg_spmv_reduce5(backend, amg, lvl.v1_buf, lvl.c1_buf, b, mat, no)

    if rho1 <= 1.0e-300
        if no > 0
            copyto!(x, 1, lvl.c1_buf, 1, no)
        end
        return x
    end

    tau = alpha1 / rho1
    tt = max(0.0, bb - 2.0 * tau * bv1 + tau * tau * v1v1)
    if tt <= 0.0625 * bb
        amg_axpby_dispatch!(backend, x, lvl.c1_buf, tau, lvl.c2_buf, 0.0, no)
        return x
    end

    amg_axpby_dispatch!(backend, lvl.t_buf, b, 1.0, lvl.v1_buf, -tau, no)

    amg_bcycle!(lvl.c2_buf, lvl.t_buf, amg, lvl_idx)
    if lvl.halo !== nothing
        exchange_halo!(lvl.c2_buf, lvl.halo)
    end
    gamma, beta, alpha2 = amg_spmv_reduce3(backend, amg, lvl.v2_buf, lvl.c2_buf, lvl.v1_buf, lvl.t_buf, mat, no)

    delta = beta - (gamma * gamma) / rho1
    if delta > 1.0e-30 * max(beta, 1.0e-300)
        xi2 = alpha2 / delta
        xi1 = tau - xi2 * (gamma / rho1)
        amg_axpby_dispatch!(backend, x, lvl.c1_buf, xi1, lvl.c2_buf, xi2, no)
    else
        amg_axpby_dispatch!(backend, x, lvl.c1_buf, tau, lvl.c2_buf, 0.0, no)
    end
    return x
end

"""
    apply_amg_preconditioner!(z, r, amg::AMGHierarchy) -> z

Apply one AMG preconditioning cycle (`:kcycle` or `:vcycle`) mapping fine-level
residual `r` to preconditioned search vector `z = M^{-1} r` on-device.
"""
function apply_amg_preconditioner!(
    z::AbstractVector{Float64},
    r::AbstractVector{Float64},
    amg::AMGHierarchy,
)
    return amg_bcycle!(z, r, amg, 1)
end

(amg::AMGHierarchy)(z::AbstractVector{Float64}, r::AbstractVector{Float64}) =
    apply_amg_preconditioner!(z, r, amg)

"""
    resolve_preconditioner_choice(requested::Symbol, global_n::Integer; is_imex::Bool=false, max_theta::Float64=1.0, max_cfl_a::Float64=10.0) -> Symbol

Resolve `:auto | :amg | :jacobi` into either `:amg` or `:jacobi` based on
problem size and acoustic stiffness.
"""
function resolve_preconditioner_choice(
    requested::Symbol,
    global_n::Integer;
    is_imex::Bool = false,
    max_theta::Float64 = 1.0,
    max_cfl_a::Float64 = 10.0,
)
    if requested == :jacobi
        return :jacobi
    elseif requested == :amg
        return global_n >= 8 ? :amg : :jacobi
    elseif requested == :auto
        if is_imex
            if max_theta <= 0.0
                return :jacobi
            end
            return (global_n >= 2048 && (max_cfl_a > 4.0 || global_n >= 16384)) ? :amg : :jacobi
        else
            return global_n >= 2048 ? :amg : :jacobi
        end
    else
        throw(ArgumentError("Unsupported preconditioner=$(repr(requested)). Expected :auto, :amg, or :jacobi."))
    end
end
