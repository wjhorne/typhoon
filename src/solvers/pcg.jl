"""
    PCGResult

Convergence summary returned by `solve_pcg!`.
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

Reusable device-resident vector workspace for matrix-free or CSR
Preconditioned Conjugate Gradient (`solve_pcg!`).
"""
struct PCGWorkspace{VF <: AbstractVector{Float64}}
    n::Int32
    r::VF
    z::VF
    p::VF
    ap::VF
end

"""
    PCGWorkspace(backend, n)

Allocate a `PCGWorkspace` of length `n` on `backend`.
"""
function PCGWorkspace(backend, n::Integer)
    n32 = Int32(n)
    r = zeros_device(backend, Float64, n32)
    z = zeros_device(backend, Float64, n32)
    p = zeros_device(backend, Float64, n32)
    ap = zeros_device(backend, Float64, n32)
    return PCGWorkspace{typeof(r)}(n32, r, z, p, ap)
end

@kernel function pcg_axpy_kernel!(y, @Const(x), alpha::Float64)
    i = Int32(@index(Global))
    @inbounds y[i] += alpha * x[i]
end

@kernel function pcg_xpay_kernel!(p, @Const(z), beta::Float64)
    i = Int32(@index(Global))
    @inbounds p[i] = z[i] + beta * p[i]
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

"""
    solve_pcg!(x, apply_A!, b, diag, ws; rtol=1.0e-14, atol=1.0e-15, max_iters=1000, zero_mean=false, warm_start=false) -> PCGResult

Solve a symmetric positive (semi-)definite linear system `A x = b` on-device
using Jacobi-preconditioned Conjugate Gradient with operator callback
`apply_A!(y, v)` and positive diagonal entries `diag`.

When `zero_mean=true` (for singular graph Laplacians whose nullspace is the
constant mode on active rows with `diag[i] > 0`), the symmetric projected
preconditioner `P M^{-1} P` is applied so iterates remain orthogonal to the
constant nullspace without floating-point drift. When `warm_start=true`, the
incoming contents of `x` are used as the initial guess instead of zero.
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
) where {F}
    n = length(x)
    if n == 0
        return PCGResult(true, Int32(0), 0.0, 0.0, 0.0)
    end
    backend = KernelAbstractions.get_backend(x)

    n_active = n
    if zero_mean
        active_flags = allocate_device(backend, Int32, n)
        pcg_count_active_kernel!(backend)(active_flags, diag; ndrange = n)
        n_active = Int(sum(active_flags))
    end

    copyto!(ws.r, b)
    if zero_mean
        project_active_zero_mean!(backend, ws.r, diag, n_active)
    end
    b_norm = sqrt(max(0.0, Float64(dot(ws.r, ws.r))))

    if warm_start
        if zero_mean
            project_active_zero_mean!(backend, x, diag, n_active)
        end
        apply_A!(ws.ap, x)
        pcg_axpy_kernel!(backend)(ws.r, ws.ap, -1.0; ndrange = n)
        if zero_mean
            project_active_zero_mean!(backend, ws.r, diag, n_active)
        end
    else
        fill!(x, 0.0)
    end

    r_norm0 = sqrt(max(0.0, Float64(dot(ws.r, ws.r))))
    ref_norm = max(b_norm, r_norm0)
    tol = max(atol, rtol * ref_norm)
    if r_norm0 <= tol
        rel = ref_norm > 0.0 ? (r_norm0 / ref_norm) : 0.0
        return PCGResult(true, Int32(0), r_norm0, r_norm0, rel)
    end

    pcg_jacobi_precond_kernel!(backend)(ws.z, ws.r, diag; ndrange = n)
    if zero_mean
        project_active_zero_mean!(backend, ws.z, diag, n_active)
    end
    copyto!(ws.p, ws.z)

    rz = Float64(dot(ws.r, ws.z))
    if rz <= 0.0
        return PCGResult(r_norm0 <= tol, Int32(0), r_norm0, r_norm0, 1.0)
    end

    r_norm = r_norm0
    iters_done = Int32(0)

    for iter in Int32(1):Int32(max_iters)
        iters_done = iter
        apply_A!(ws.ap, ws.p)
        pAp = Float64(dot(ws.p, ws.ap))
        if pAp <= 1.0e-300
            break
        end

        alpha = rz / pAp
        pcg_axpy_kernel!(backend)(x, ws.p, alpha; ndrange = n)
        pcg_axpy_kernel!(backend)(ws.r, ws.ap, -alpha; ndrange = n)

        if zero_mean && (iter % Int32(32) == Int32(0))
            project_active_zero_mean!(backend, ws.r, diag, n_active)
        end

        r_norm = sqrt(max(0.0, Float64(dot(ws.r, ws.r))))
        if r_norm <= tol
            if zero_mean
                project_active_zero_mean!(backend, x, diag, n_active)
            end
            rel = ref_norm > 0.0 ? (r_norm / ref_norm) : 0.0
            return PCGResult(true, iters_done, r_norm0, r_norm, rel)
        end

        pcg_jacobi_precond_kernel!(backend)(ws.z, ws.r, diag; ndrange = n)
        if zero_mean
            project_active_zero_mean!(backend, ws.z, diag, n_active)
        end

        rz_new = Float64(dot(ws.r, ws.z))
        if rz_new <= 0.0
            break
        end
        beta = rz_new / rz
        pcg_xpay_kernel!(backend)(ws.p, ws.z, beta; ndrange = n)
        rz = rz_new
    end

    if zero_mean
        project_active_zero_mean!(backend, x, diag, n_active)
    end
    rel = ref_norm > 0.0 ? (r_norm / ref_norm) : 0.0
    return PCGResult(r_norm <= tol, iters_done, r_norm0, r_norm, rel)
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

"""
    solve_distributed_pcg!(x, apply_A!, exchange_p!, b, diag, ws, n_owned, comm; rtol=1.0e-14, atol=1.0e-15, max_iters=1000, zero_mean=false, warm_start=false) -> PCGResult

Distributed Julia-side `MPI.jl` Preconditioned Conjugate Gradient solver
matching `solve_pcg!` to machine precision across arbitrary MPI rank counts.

Owned entries reside in `1:n_owned` while halo slots occupy `(n_owned+1):length(x)`.
Before every matrix-vector product `apply_A!(ws.ap, v)`, `exchange_p!(v)`
synchronizes halo entries across ranks, and all inner products and zero-mean
projections reduce globally via `MPI.Allreduce`.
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
) where {FA, FE}
    no = Int(n_owned)
    global_n = comm === nothing ? no : Int(MPI.Allreduce(no, MPI.SUM, comm))
    if global_n == 0
        return PCGResult(true, Int32(0), 0.0, 0.0, 0.0)
    end
    backend = KernelAbstractions.get_backend(x)

    n_active_global = global_n
    if zero_mean
        loc_active = 0
        if no > 0
            active_flags = allocate_device(backend, Int32, no)
            pcg_count_active_kernel!(backend)(active_flags, diag; ndrange = no)
            loc_active = Int(sum(active_flags))
        end
        n_active_global = comm === nothing ? loc_active : Int(MPI.Allreduce(loc_active, MPI.SUM, comm))
    end

    if no > 0
        copyto!(view(ws.r, 1:no), view(b, 1:no))
    end
    if zero_mean
        distributed_project_active_zero_mean!(backend, ws.r, diag, no, n_active_global, comm)
    end
    b_norm = sqrt(max(0.0, distributed_dot(ws.r, ws.r, no, comm)))

    if warm_start
        if zero_mean
            distributed_project_active_zero_mean!(backend, x, diag, no, n_active_global, comm)
        end
        exchange_p!(x)
        apply_A!(ws.ap, x)
        if no > 0
            pcg_axpy_kernel!(backend)(ws.r, ws.ap, -1.0; ndrange = no)
        end
        if zero_mean
            distributed_project_active_zero_mean!(backend, ws.r, diag, no, n_active_global, comm)
        end
    else
        fill!(x, 0.0)
    end

    r_norm0 = sqrt(max(0.0, distributed_dot(ws.r, ws.r, no, comm)))
    ref_norm = max(b_norm, r_norm0)
    tol = max(atol, rtol * ref_norm)
    if r_norm0 <= tol
        exchange_p!(x)
        rel = ref_norm > 0.0 ? (r_norm0 / ref_norm) : 0.0
        return PCGResult(true, Int32(0), r_norm0, r_norm0, rel)
    end

    if no > 0
        pcg_jacobi_precond_kernel!(backend)(ws.z, ws.r, diag; ndrange = no)
    end
    if zero_mean
        distributed_project_active_zero_mean!(backend, ws.z, diag, no, n_active_global, comm)
    end
    if no > 0
        copyto!(view(ws.p, 1:no), view(ws.z, 1:no))
    end

    rz = distributed_dot(ws.r, ws.z, no, comm)
    if rz <= 0.0
        exchange_p!(x)
        return PCGResult(r_norm0 <= tol, Int32(0), r_norm0, r_norm0, 1.0)
    end

    r_norm = r_norm0
    iters_done = Int32(0)

    for iter in Int32(1):Int32(max_iters)
        iters_done = iter
        exchange_p!(ws.p)
        apply_A!(ws.ap, ws.p)
        pAp = distributed_dot(ws.p, ws.ap, no, comm)
        if pAp <= 1.0e-300
            break
        end

        alpha = rz / pAp
        if no > 0
            pcg_axpy_kernel!(backend)(x, ws.p, alpha; ndrange = no)
            pcg_axpy_kernel!(backend)(ws.r, ws.ap, -alpha; ndrange = no)
        end

        if zero_mean && (iter % Int32(32) == Int32(0))
            distributed_project_active_zero_mean!(backend, ws.r, diag, no, n_active_global, comm)
        end

        r_norm = sqrt(max(0.0, distributed_dot(ws.r, ws.r, no, comm)))
        if r_norm <= tol
            if zero_mean
                distributed_project_active_zero_mean!(backend, x, diag, no, n_active_global, comm)
            end
            exchange_p!(x)
            rel = ref_norm > 0.0 ? (r_norm / ref_norm) : 0.0
            return PCGResult(true, iters_done, r_norm0, r_norm, rel)
        end

        if no > 0
            pcg_jacobi_precond_kernel!(backend)(ws.z, ws.r, diag; ndrange = no)
        end
        if zero_mean
            distributed_project_active_zero_mean!(backend, ws.z, diag, no, n_active_global, comm)
        end

        rz_new = distributed_dot(ws.r, ws.z, no, comm)
        if rz_new <= 0.0
            break
        end
        beta = rz_new / rz
        if no > 0
            pcg_xpay_kernel!(backend)(ws.p, ws.z, beta; ndrange = no)
        end
        rz = rz_new
    end

    if zero_mean
        distributed_project_active_zero_mean!(backend, x, diag, no, n_active_global, comm)
    end
    exchange_p!(x)
    rel = ref_norm > 0.0 ? (r_norm / ref_norm) : 0.0
    return PCGResult(r_norm <= tol, iters_done, r_norm0, r_norm, rel)
end
