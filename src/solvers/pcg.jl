const PCG_REDUCE_BLOCK_SIZE = 256
const PCG_REDUCE_MAX_BLOCKS = 256

"""
    PCGResult

Convergence summary returned by `solve_pcg!` and `solve_distributed_pcg!`.
"""
struct PCGResult
    converged::Bool
    iterations::Int32
    initial_residual::Float64
    final_residual::Float64
    relative_residual::Float64
end

"""
    PCGWorkspace{VF}

Reusable device-resident vector and reduction workspace for matrix-free or CSR
Preconditioned / Flexible Conjugate Gradient (`solve_pcg!`, `solve_distributed_pcg!`).
"""
struct PCGWorkspace{VF <: AbstractVector{Float64}}
    n::Int32
    r::VF
    z::VF
    p::VF
    ap::VF
    red_dev::VF
    red_host::Vector{Float64}
end

"""
    PCGWorkspace(backend, n)

Allocate a `PCGWorkspace` of length `n` on `backend`, including reusable
device/host partial-sum buffers for fused inner-product reductions.
"""
function PCGWorkspace(backend, n::Integer)
    n32 = Int32(n)
    r = zeros_device(backend, Float64, n32)
    z = zeros_device(backend, Float64, n32)
    p = zeros_device(backend, Float64, n32)
    ap = zeros_device(backend, Float64, n32)
    red_len = 5 * PCG_REDUCE_MAX_BLOCKS
    red_dev = zeros_device(backend, Float64, red_len)
    red_host = zeros(Float64, red_len)
    return PCGWorkspace{typeof(r)}(n32, r, z, p, ap, red_dev, red_host)
end

"""
    free_pcg_workspace!(ws::PCGWorkspace)

Eagerly release all GPU device arrays owned by `ws` back to the allocator pool.
"""
function free_pcg_workspace!(ws::PCGWorkspace)
    free_device_array!(ws.r)
    free_device_array!(ws.z)
    free_device_array!(ws.p)
    free_device_array!(ws.ap)
    free_device_array!(ws.red_dev)
    return nothing
end

@kernel function pcg_axpy_kernel!(y, @Const(x), alpha::Float64)
    i = Int32(@index(Global))
    @inbounds y[i] += alpha * x[i]
end

@kernel function pcg_update_xr_kernel!(x, r, @Const(p), @Const(ap), alpha::Float64)
    i = Int32(@index(Global))
    @inbounds begin
        x[i] += alpha * p[i]
        r[i] -= alpha * ap[i]
    end
end

@kernel function pcg_xpay_kernel!(p, @Const(z), beta::Float64)
    i = Int32(@index(Global))
    @inbounds p[i] = z[i] + beta * p[i]
end

@kernel function pcg_xpay_zero_mean_kernel!(p, @Const(z), @Const(diag), z_mean::Float64, beta::Float64)
    i = Int32(@index(Global))
    @inbounds begin
        zi = diag[i] > 0.0 ? (z[i] - z_mean) : 0.0
        p[i] = zi + beta * p[i]
    end
end

@kernel function pcg_jacobi_precond_kernel!(z, @Const(r), @Const(diag))
    i = Int32(@index(Global))
    @inbounds begin
        d = diag[i]
        z[i] = d > 0.0 ? (r[i] / d) : 0.0
    end
end

@kernel function pcg_subtract_active_mean_kernel!(v, @Const(diag), mean_val::Float64)
    i = Int32(@index(Global))
    @inbounds begin
        if diag[i] > 0.0
            v[i] -= mean_val
        else
            v[i] = 0.0
        end
    end
end

@kernel function pcg_count_active_kernel!(flags, @Const(diag))
    i = Int32(@index(Global))
    @inbounds flags[i] = diag[i] > 0.0 ? Int32(1) : Int32(0)
end

@kernel function pcg_reduce_pap_pr_kernel!(
    red_out,
    @Const(p),
    @Const(ap),
    @Const(r),
    @Const(diag),
    n::Int32,
    n_groups::Int32,
    use_zero_mean::Bool,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    s_pap = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_pr = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_ap = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)

    l_pap = 0.0
    l_pr = 0.0
    l_ap = 0.0
    stride = n_groups * Int32(PCG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(PCG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        pi = p[idx]
        api = ap[idx]
        l_pap += pi * api
        l_pr += pi * r[idx]
        if use_zero_mean && diag[idx] > 0.0
            l_ap += api
        end
        idx += stride
    end

    @inbounds begin
        s_pap[tid] = l_pap
        s_pr[tid] = l_pr
        s_ap[tid] = l_ap
    end
    @synchronize()

    off = Int32(PCG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s_pap[tid] += s_pap[tid + off]
                s_pr[tid] += s_pr[tid + off]
                s_ap[tid] += s_ap[tid + off]
            end
        end
        @synchronize()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(3)
        @inbounds begin
            red_out[base + Int32(1)] = s_pap[1]
            red_out[base + Int32(2)] = s_pr[1]
            red_out[base + Int32(3)] = s_ap[1]
        end
    end
end

@kernel function pcg_reduce_rr_sumr_kernel!(
    red_out,
    @Const(r),
    @Const(diag),
    n::Int32,
    n_groups::Int32,
    use_zero_mean::Bool,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    s_rr = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_r = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)

    l_rr = 0.0
    l_r = 0.0
    stride = n_groups * Int32(PCG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(PCG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        ri = r[idx]
        l_rr += ri * ri
        if use_zero_mean && diag[idx] > 0.0
            l_r += ri
        end
        idx += stride
    end

    @inbounds begin
        s_rr[tid] = l_rr
        s_r[tid] = l_r
    end
    @synchronize()

    off = Int32(PCG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s_rr[tid] += s_rr[tid + off]
                s_r[tid] += s_r[tid + off]
            end
        end
        @synchronize()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(2)
        @inbounds begin
            red_out[base + Int32(1)] = s_rr[1]
            red_out[base + Int32(2)] = s_r[1]
        end
    end
end

@kernel function pcg_jacobi_fused_reduce_kernel!(
    z,
    red_out,
    @Const(r),
    @Const(diag),
    n::Int32,
    n_groups::Int32,
    use_zero_mean::Bool,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    s_rr = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_rz = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_z = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_r = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)

    l_rr = 0.0
    l_rz = 0.0
    l_z = 0.0
    l_r = 0.0
    stride = n_groups * Int32(PCG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(PCG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        ri = r[idx]
        di = diag[idx]
        zi = di > 0.0 ? (ri / di) : 0.0
        z[idx] = zi
        l_rr += ri * ri
        l_rz += ri * zi
        if use_zero_mean && di > 0.0
            l_z += zi
            l_r += ri
        end
        idx += stride
    end

    @inbounds begin
        s_rr[tid] = l_rr
        s_rz[tid] = l_rz
        s_z[tid] = l_z
        s_r[tid] = l_r
    end
    @synchronize()

    off = Int32(PCG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s_rr[tid] += s_rr[tid + off]
                s_rz[tid] += s_rz[tid + off]
                s_z[tid] += s_z[tid + off]
                s_r[tid] += s_r[tid + off]
            end
        end
        @synchronize()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(4)
        @inbounds begin
            red_out[base + Int32(1)] = s_rr[1]
            red_out[base + Int32(2)] = s_rz[1]
            red_out[base + Int32(3)] = s_z[1]
            red_out[base + Int32(4)] = s_r[1]
        end
    end
end

@kernel function pcg_reduce_rz_zap_sumz_kernel!(
    red_out,
    @Const(r),
    @Const(z),
    @Const(ap),
    @Const(diag),
    n::Int32,
    n_groups::Int32,
    use_ap::Bool,
    use_zero_mean::Bool,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    s_rz = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_zap = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)
    s_z = @localmem Float64 (PCG_REDUCE_BLOCK_SIZE,)

    l_rz = 0.0
    l_zap = 0.0
    l_z = 0.0
    stride = n_groups * Int32(PCG_REDUCE_BLOCK_SIZE)
    idx = (bid - Int32(1)) * Int32(PCG_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        zi = z[idx]
        di = diag[idx]
        if use_zero_mean && di <= 0.0
            zi = 0.0
        end
        l_rz += r[idx] * zi
        if use_ap
            l_zap += zi * ap[idx]
        end
        if use_zero_mean && di > 0.0
            l_z += zi
        end
        idx += stride
    end

    @inbounds begin
        s_rz[tid] = l_rz
        s_zap[tid] = l_zap
        s_z[tid] = l_z
    end
    @synchronize()

    off = Int32(PCG_REDUCE_BLOCK_SIZE ÷ 2)
    while off >= Int32(1)
        if tid <= off
            @inbounds begin
                s_rz[tid] += s_rz[tid + off]
                s_zap[tid] += s_zap[tid + off]
                s_z[tid] += s_z[tid + off]
            end
        end
        @synchronize()
        off >>= 1
    end

    if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(3)
        @inbounds begin
            red_out[base + Int32(1)] = s_rz[1]
            red_out[base + Int32(2)] = s_zap[1]
            red_out[base + Int32(3)] = s_z[1]
        end
    end
end

@inline function pcg_allreduce_tuple(vals::NTuple{K, Float64}, comm) where {K}
    if comm === nothing
        return vals
    end
    arr = MVector{K, Float64}(vals)
    MPI.Allreduce!(arr, MPI.SUM, comm)
    return Tuple(arr)
end

function pcg_local_reduce_pap_pr(
    backend,
    ws::PCGWorkspace,
    p::AbstractVector{Float64},
    ap::AbstractVector{Float64},
    r::AbstractVector{Float64},
    diag::AbstractVector{Float64},
    n::Int,
    use_zero_mean::Bool,
)
    if n <= 0
        return (0.0, 0.0, 0.0)
    end
    if backend isa CPU
        s_pap = 0.0
        s_pr = 0.0
        s_ap = 0.0
        @inbounds for i in 1:n
            pi = p[i]
            api = ap[i]
            s_pap += pi * api
            s_pr += pi * r[i]
            if use_zero_mean && diag[i] > 0.0
                s_ap += api
            end
        end
        return (s_pap, s_pr, s_ap)
    end
    n_groups = min(cld(n, PCG_REDUCE_BLOCK_SIZE), PCG_REDUCE_MAX_BLOCKS)
    pcg_reduce_pap_pr_kernel!(backend, PCG_REDUCE_BLOCK_SIZE)(
        ws.red_dev,
        p,
        ap,
        r,
        diag,
        Int32(n),
        Int32(n_groups),
        use_zero_mean;
        ndrange = n_groups * PCG_REDUCE_BLOCK_SIZE,
    )
    n_vals = 3 * n_groups
    copyto!(ws.red_host, 1, ws.red_dev, 1, n_vals)
    s_pap = 0.0
    s_pr = 0.0
    s_ap = 0.0
    @inbounds for g in 0:(n_groups - 1)
        base = 3 * g
        s_pap += ws.red_host[base + 1]
        s_pr += ws.red_host[base + 2]
        s_ap += ws.red_host[base + 3]
    end
    return (s_pap, s_pr, s_ap)
end

function pcg_local_reduce_rr_sumr(
    backend,
    ws::PCGWorkspace,
    r::AbstractVector{Float64},
    diag::AbstractVector{Float64},
    n::Int,
    use_zero_mean::Bool,
)
    if n <= 0
        return (0.0, 0.0)
    end
    if backend isa CPU
        s_rr = 0.0
        s_r = 0.0
        @inbounds for i in 1:n
            ri = r[i]
            s_rr += ri * ri
            if use_zero_mean && diag[i] > 0.0
                s_r += ri
            end
        end
        return (s_rr, s_r)
    end
    n_groups = min(cld(n, PCG_REDUCE_BLOCK_SIZE), PCG_REDUCE_MAX_BLOCKS)
    pcg_reduce_rr_sumr_kernel!(backend, PCG_REDUCE_BLOCK_SIZE)(
        ws.red_dev,
        r,
        diag,
        Int32(n),
        Int32(n_groups),
        use_zero_mean;
        ndrange = n_groups * PCG_REDUCE_BLOCK_SIZE,
    )
    n_vals = 2 * n_groups
    copyto!(ws.red_host, 1, ws.red_dev, 1, n_vals)
    s_rr = 0.0
    s_r = 0.0
    @inbounds for g in 0:(n_groups - 1)
        base = 2 * g
        s_rr += ws.red_host[base + 1]
        s_r += ws.red_host[base + 2]
    end
    return (s_rr, s_r)
end

function pcg_local_jacobi_fused_reduce!(
    backend,
    ws::PCGWorkspace,
    z::AbstractVector{Float64},
    r::AbstractVector{Float64},
    diag::AbstractVector{Float64},
    n::Int,
    use_zero_mean::Bool,
)
    if n <= 0
        return (0.0, 0.0, 0.0, 0.0)
    end
    if backend isa CPU
        s_rr = 0.0
        s_rz = 0.0
        s_z = 0.0
        s_r = 0.0
        @inbounds for i in 1:n
            ri = r[i]
            di = diag[i]
            zi = di > 0.0 ? (ri / di) : 0.0
            z[i] = zi
            s_rr += ri * ri
            s_rz += ri * zi
            if use_zero_mean && di > 0.0
                s_z += zi
                s_r += ri
            end
        end
        return (s_rr, s_rz, s_z, s_r)
    end
    n_groups = min(cld(n, PCG_REDUCE_BLOCK_SIZE), PCG_REDUCE_MAX_BLOCKS)
    pcg_jacobi_fused_reduce_kernel!(backend, PCG_REDUCE_BLOCK_SIZE)(
        z,
        ws.red_dev,
        r,
        diag,
        Int32(n),
        Int32(n_groups),
        use_zero_mean;
        ndrange = n_groups * PCG_REDUCE_BLOCK_SIZE,
    )
    n_vals = 4 * n_groups
    copyto!(ws.red_host, 1, ws.red_dev, 1, n_vals)
    s_rr = 0.0
    s_rz = 0.0
    s_z = 0.0
    s_r = 0.0
    @inbounds for g in 0:(n_groups - 1)
        base = 4 * g
        s_rr += ws.red_host[base + 1]
        s_rz += ws.red_host[base + 2]
        s_z += ws.red_host[base + 3]
        s_r += ws.red_host[base + 4]
    end
    return (s_rr, s_rz, s_z, s_r)
end

function pcg_local_reduce_rz_zap_sumz(
    backend,
    ws::PCGWorkspace,
    r::AbstractVector{Float64},
    z::AbstractVector{Float64},
    ap::AbstractVector{Float64},
    diag::AbstractVector{Float64},
    n::Int,
    use_ap::Bool,
    use_zero_mean::Bool,
)
    if n <= 0
        return (0.0, 0.0, 0.0)
    end
    if backend isa CPU
        s_rz = 0.0
        s_zap = 0.0
        s_z = 0.0
        @inbounds for i in 1:n
            zi = z[i]
            di = diag[i]
            if use_zero_mean && di <= 0.0
                zi = 0.0
            end
            s_rz += r[i] * zi
            if use_ap
                s_zap += zi * ap[i]
            end
            if use_zero_mean && di > 0.0
                s_z += zi
            end
        end
        return (s_rz, s_zap, s_z)
    end
    n_groups = min(cld(n, PCG_REDUCE_BLOCK_SIZE), PCG_REDUCE_MAX_BLOCKS)
    pcg_reduce_rz_zap_sumz_kernel!(backend, PCG_REDUCE_BLOCK_SIZE)(
        ws.red_dev,
        r,
        z,
        ap,
        diag,
        Int32(n),
        Int32(n_groups),
        use_ap,
        use_zero_mean;
        ndrange = n_groups * PCG_REDUCE_BLOCK_SIZE,
    )
    n_vals = 3 * n_groups
    copyto!(ws.red_host, 1, ws.red_dev, 1, n_vals)
    s_rz = 0.0
    s_zap = 0.0
    s_z = 0.0
    @inbounds for g in 0:(n_groups - 1)
        base = 3 * g
        s_rz += ws.red_host[base + 1]
        s_zap += ws.red_host[base + 2]
        s_z += ws.red_host[base + 3]
    end
    return (s_rz, s_zap, s_z)
end

@inline function project_active_zero_mean!(
    backend,
    v::AbstractVector{Float64},
    diag::AbstractVector{Float64},
    n_active::Int,
)
    if n_active <= 0
        return nothing
    end
    mean_val = Float64(sum(v)) / Float64(n_active)
    pcg_subtract_active_mean_kernel!(backend)(v, diag, mean_val; ndrange = length(v))
    return nothing
end

@inline function distributed_dot(
    a::AbstractVector{Float64},
    b::AbstractVector{Float64},
    n_owned::Int,
    comm,
)
    loc = n_owned > 0 ? Float64(dot(view(a, 1:n_owned), view(b, 1:n_owned))) : 0.0
    return comm === nothing ? loc : Float64(MPI.Allreduce(loc, MPI.SUM, comm))
end

@inline function distributed_project_active_zero_mean!(
    backend,
    v::AbstractVector{Float64},
    diag::AbstractVector{Float64},
    n_owned::Int,
    n_active_global::Int,
    comm,
)
    if n_active_global <= 0
        return nothing
    end
    loc_sum = n_owned > 0 ? Float64(sum(view(v, 1:n_owned))) : 0.0
    glob_sum = comm === nothing ? loc_sum : Float64(MPI.Allreduce(loc_sum, MPI.SUM, comm))
    mean_val = glob_sum / Float64(n_active_global)
    if n_owned > 0
        pcg_subtract_active_mean_kernel!(backend)(v, diag, mean_val; ndrange = n_owned)
    end
    return nothing
end

function _solve_pcg_core!(
    x::AbstractVector{Float64},
    apply_A!::FA,
    exchange_p!::FE,
    b::AbstractVector{Float64},
    diag::AbstractVector{Float64},
    ws::PCGWorkspace,
    n_owned::Int,
    comm;
    rtol::Float64 = 1.0e-14,
    atol::Float64 = 1.0e-15,
    max_iters::Integer = 1000,
    zero_mean::Bool = false,
    warm_start::Bool = false,
    preconditioner::FP = nothing,
    flexible::Bool = false,
) where {FA, FE, FP}
    global_n = comm === nothing ? n_owned : Int(MPI.Allreduce(n_owned, MPI.SUM, comm))
    if global_n == 0
        return PCGResult(true, Int32(0), 0.0, 0.0, 0.0)
    end
    backend = KernelAbstractions.get_backend(x)
    has_exchange = exchange_p! !== nothing

    n_active_global = global_n
    if zero_mean
        loc_active = 0
        if n_owned > 0
            active_flags = allocate_device(backend, Int32, n_owned)
            pcg_count_active_kernel!(backend)(active_flags, diag; ndrange = n_owned)
            loc_active = Int(sum(active_flags))
            free_device_array!(active_flags)
        end
        n_active_global = comm === nothing ? loc_active : Int(MPI.Allreduce(loc_active, MPI.SUM, comm))
    end

    if n_owned > 0
        copyto!(ws.r, 1, b, 1, n_owned)
    end
    if zero_mean
        distributed_project_active_zero_mean!(backend, ws.r, diag, n_owned, n_active_global, comm)
    end
    rr_b, sum_r_b = pcg_allreduce_tuple(
        pcg_local_reduce_rr_sumr(backend, ws, ws.r, diag, n_owned, zero_mean),
        comm,
    )
    b_norm = sqrt(max(0.0, rr_b))

    if warm_start
        if zero_mean
            distributed_project_active_zero_mean!(backend, x, diag, n_owned, n_active_global, comm)
        end
        if has_exchange
            exchange_p!(x)
        end
        apply_A!(ws.ap, x)
        if n_owned > 0
            pcg_axpy_kernel!(backend)(ws.r, ws.ap, -1.0; ndrange = n_owned)
        end
        if zero_mean
            distributed_project_active_zero_mean!(backend, ws.r, diag, n_owned, n_active_global, comm)
        end
        rr0, sum_r = pcg_allreduce_tuple(
            pcg_local_reduce_rr_sumr(backend, ws, ws.r, diag, n_owned, zero_mean),
            comm,
        )
    else
        fill!(x, 0.0)
        rr0 = rr_b
        sum_r = sum_r_b
    end

    r_norm0 = sqrt(max(0.0, rr0))
    ref_norm = max(b_norm, r_norm0)
    tol = max(atol, rtol * ref_norm)
    if r_norm0 <= tol
        if has_exchange
            exchange_p!(x)
        end
        rel = ref_norm > 0.0 ? (r_norm0 / ref_norm) : 0.0
        return PCGResult(true, Int32(0), r_norm0, r_norm0, rel)
    end

    if preconditioner === nothing
        _, rz_raw, sum_z, _ = pcg_allreduce_tuple(
            pcg_local_jacobi_fused_reduce!(backend, ws, ws.z, ws.r, diag, n_owned, zero_mean),
            comm,
        )
    else
        preconditioner(ws.z, ws.r)
        rz_raw, _, sum_z = pcg_allreduce_tuple(
            pcg_local_reduce_rz_zap_sumz(backend, ws, ws.r, ws.z, ws.ap, diag, n_owned, false, zero_mean),
            comm,
        )
    end

    z_mean = (zero_mean && n_active_global > 0) ? (sum_z / Float64(n_active_global)) : 0.0
    rz = zero_mean ? (rz_raw - z_mean * sum_r) : rz_raw
    if n_owned > 0
        if zero_mean
            pcg_xpay_zero_mean_kernel!(backend)(ws.p, ws.z, diag, z_mean, 0.0; ndrange = n_owned)
        else
            copyto!(ws.p, 1, ws.z, 1, n_owned)
        end
    end

    if rz <= 0.0
        if has_exchange
            exchange_p!(x)
        end
        return PCGResult(r_norm0 <= tol, Int32(0), r_norm0, r_norm0, 1.0)
    end

    r_norm = r_norm0
    iters_done = Int32(0)

    for iter in Int32(1):Int32(max_iters)
        iters_done = iter
        if has_exchange
            exchange_p!(ws.p)
        end
        apply_A!(ws.ap, ws.p)

        pAp, pr, sum_ap = pcg_allreduce_tuple(
            pcg_local_reduce_pap_pr(backend, ws, ws.p, ws.ap, ws.r, diag, n_owned, zero_mean && flexible),
            comm,
        )
        if pAp <= 1.0e-300
            break
        end

        alpha = flexible ? (pr / pAp) : (rz / pAp)
        if n_owned > 0
            pcg_update_xr_kernel!(backend)(x, ws.r, ws.p, ws.ap, alpha; ndrange = n_owned)
        end

        if zero_mean && (iter % Int32(32) == Int32(0))
            distributed_project_active_zero_mean!(backend, ws.r, diag, n_owned, n_active_global, comm)
        end

        if preconditioner === nothing
            rr_new, rz_raw_new, sum_z_new, sum_r_new = pcg_allreduce_tuple(
                pcg_local_jacobi_fused_reduce!(backend, ws, ws.z, ws.r, diag, n_owned, zero_mean),
                comm,
            )
            r_norm = sqrt(max(0.0, rr_new))
            if r_norm <= tol
                if zero_mean
                    distributed_project_active_zero_mean!(backend, x, diag, n_owned, n_active_global, comm)
                end
                if has_exchange
                    exchange_p!(x)
                end
                rel = ref_norm > 0.0 ? (r_norm / ref_norm) : 0.0
                return PCGResult(true, iters_done, r_norm0, r_norm, rel)
            end
            z_mean_new = (zero_mean && n_active_global > 0) ? (sum_z_new / Float64(n_active_global)) : 0.0
            rz_new = zero_mean ? (rz_raw_new - z_mean_new * sum_r_new) : rz_raw_new
            if rz_new <= 0.0
                break
            end
            beta = rz_new / rz
            if n_owned > 0
                if zero_mean
                    pcg_xpay_zero_mean_kernel!(backend)(ws.p, ws.z, diag, z_mean_new, beta; ndrange = n_owned)
                else
                    pcg_xpay_kernel!(backend)(ws.p, ws.z, beta; ndrange = n_owned)
                end
            end
            rz = rz_new
        else
            rr_new, sum_r_new = pcg_allreduce_tuple(
                pcg_local_reduce_rr_sumr(backend, ws, ws.r, diag, n_owned, zero_mean),
                comm,
            )
            r_norm = sqrt(max(0.0, rr_new))
            if r_norm <= tol
                if zero_mean
                    distributed_project_active_zero_mean!(backend, x, diag, n_owned, n_active_global, comm)
                end
                if has_exchange
                    exchange_p!(x)
                end
                rel = ref_norm > 0.0 ? (r_norm / ref_norm) : 0.0
                return PCGResult(true, iters_done, r_norm0, r_norm, rel)
            end

            preconditioner(ws.z, ws.r)
            rz_raw_new, zap_raw, sum_z_new = pcg_allreduce_tuple(
                pcg_local_reduce_rz_zap_sumz(backend, ws, ws.r, ws.z, ws.ap, diag, n_owned, flexible, zero_mean),
                comm,
            )
            z_mean_new = (zero_mean && n_active_global > 0) ? (sum_z_new / Float64(n_active_global)) : 0.0
            rz_new = zero_mean ? (rz_raw_new - z_mean_new * sum_r_new) : rz_raw_new
            if rz_new <= 0.0
                break
            end

            beta = if flexible
                zap_proj = zero_mean ? (zap_raw - z_mean_new * sum_ap) : zap_raw
                -zap_proj / pAp
            else
                rz_new / rz
            end
            if n_owned > 0
                if zero_mean
                    pcg_xpay_zero_mean_kernel!(backend)(ws.p, ws.z, diag, z_mean_new, beta; ndrange = n_owned)
                else
                    pcg_xpay_kernel!(backend)(ws.p, ws.z, beta; ndrange = n_owned)
                end
            end
            rz = rz_new
        end
    end

    if zero_mean
        distributed_project_active_zero_mean!(backend, x, diag, n_owned, n_active_global, comm)
    end
    if has_exchange
        exchange_p!(x)
    end
    rel = ref_norm > 0.0 ? (r_norm / ref_norm) : 0.0
    return PCGResult(r_norm <= tol, iters_done, r_norm0, r_norm, rel)
end

"""
    solve_pcg!(x, apply_A!, b, diag, ws; rtol=1.0e-14, atol=1.0e-15, max_iters=1000, zero_mean=false, warm_start=false, preconditioner=nothing, flexible=false) -> PCGResult

Solve a symmetric positive (semi-)definite linear system `A x = b` on-device
using Preconditioned or Flexible (`FCG(1)`) Conjugate Gradient with operator
callback `apply_A!(y, v)` and positive diagonal entries `diag`.

When `preconditioner === nothing`, applies fused Jacobi preconditioning with
single-pass inner-product reductions. Otherwise `preconditioner(z, r)` computes
`z = M^{-1} r`; set `flexible=true` for nonlinear preconditioners such as
K-cycle AMG. When `zero_mean=true`, projects iterates onto the active zero-mean
subspace (`diag[i] > 0`) without extra global reductions.
"""
function solve_pcg!(
    x::AbstractVector{Float64},
    apply_A!::F,
    b::AbstractVector{Float64},
    diag::AbstractVector{Float64},
    ws::PCGWorkspace;
    rtol::Float64 = 1.0e-14,
    atol::Float64 = 1.0e-15,
    max_iters::Integer = 1000,
    zero_mean::Bool = false,
    warm_start::Bool = false,
    preconditioner = nothing,
    flexible::Bool = false,
) where {F}
    return _solve_pcg_core!(
        x,
        apply_A!,
        nothing,
        b,
        diag,
        ws,
        length(x),
        nothing;
        rtol = rtol,
        atol = atol,
        max_iters = max_iters,
        zero_mean = zero_mean,
        warm_start = warm_start,
        preconditioner = preconditioner,
        flexible = flexible,
    )
end

"""
    solve_distributed_pcg!(x, apply_A!, exchange_p!, b, diag, ws, n_owned, comm; rtol=1.0e-14, atol=1.0e-15, max_iters=1000, zero_mean=false, warm_start=false, preconditioner=nothing, flexible=false) -> PCGResult

Distributed Julia-side `MPI.jl` Preconditioned / Flexible Conjugate Gradient
solver using fused multi-scalar `MPI.Allreduce` calls.

Owned entries reside in `1:n_owned` while halo slots occupy `(n_owned+1):length(x)`.
Before every matrix-vector product `apply_A!(ws.ap, v)`, `exchange_p!(v)`
synchronizes halo entries across ranks. Set `preconditioner = (z, r) -> ...`
and `flexible = true` for distributed K-cycle AMG preconditioning.
"""
function solve_distributed_pcg!(
    x::AbstractVector{Float64},
    apply_A!::FA,
    exchange_p!::FE,
    b::AbstractVector{Float64},
    diag::AbstractVector{Float64},
    ws::PCGWorkspace,
    n_owned::Integer,
    comm;
    rtol::Float64 = 1.0e-14,
    atol::Float64 = 1.0e-15,
    max_iters::Integer = 1000,
    zero_mean::Bool = false,
    warm_start::Bool = false,
    preconditioner = nothing,
    flexible::Bool = false,
) where {FA, FE}
    return _solve_pcg_core!(
        x,
        apply_A!,
        exchange_p!,
        b,
        diag,
        ws,
        Int(n_owned),
        comm;
        rtol = rtol,
        atol = atol,
        max_iters = max_iters,
        zero_mean = zero_mean,
        warm_start = warm_start,
        preconditioner = preconditioner,
        flexible = flexible,
    )
end
