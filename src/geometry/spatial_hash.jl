@inline function split_by_two_bits_21(v::UInt32)
    x = UInt64(v & UInt32(0x001fffff))
    x = (x | (x << 32)) & UInt64(0x001f00000000ffff)
    x = (x | (x << 16)) & UInt64(0x001f0000ff0000ff)
    x = (x | (x << 8)) & UInt64(0x100f00f00f00f00f)
    x = (x | (x << 4)) & UInt64(0x10c30c30c30c30c3)
    x = (x | (x << 2)) & UInt64(0x1249249249249249)
    return x
end

"""
    morton_encode_3d(ix, iy, iz) -> UInt64

Interleave the low 21 bits of `(ix, iy, iz)` into a 63-bit 3D Morton Z-order
space-filling curve key stored in a `UInt64`.
"""
@inline function morton_encode_3d(ix::UInt32, iy::UInt32, iz::UInt32)
    return split_by_two_bits_21(ix) | (split_by_two_bits_21(iy) << 1) | (split_by_two_bits_21(iz) << 2)
end

@kernel function compute_morton_keys_kernel!(
    keys,
    @Const(px),
    @Const(py),
    @Const(pz),
    xmin::Float64,
    ymin::Float64,
    zmin::Float64,
    inv_lx::Float64,
    inv_ly::Float64,
    inv_lz::Float64,
)
    idx = Int32(@index(Global))
    @inbounds begin
        scale = 2097151.0
        fx = clamp((px[idx] - xmin) * inv_lx, 0.0, 1.0)
        fy = clamp((py[idx] - ymin) * inv_ly, 0.0, 1.0)
        fz = clamp((pz[idx] - zmin) * inv_lz, 0.0, 1.0)
        ix = UInt32(floor(Int64, fx * scale))
        iy = UInt32(floor(Int64, fy * scale))
        iz = UInt32(floor(Int64, fz * scale))
        keys[idx] = morton_encode_3d(ix, iy, iz)
    end
end

@kernel function compute_morton_keys_fixed_kernel!(
    keys,
    @Const(px),
    @Const(py),
    @Const(pz),
    inv_q::Float64,
)
    idx = Int32(@index(Global))
    @inbounds begin
        ix = UInt32(mod(floor(Int64, px[idx] * inv_q) + Int64(1048576), Int64(2097152)))
        iy = UInt32(mod(floor(Int64, py[idx] * inv_q) + Int64(1048576), Int64(2097152)))
        iz = UInt32(mod(floor(Int64, pz[idx] * inv_q) + Int64(1048576), Int64(2097152)))
        keys[idx] = morton_encode_3d(ix, iy, iz)
    end
end

"""
    compute_morton_keys_fixed!(keys, px, py, pz, quantum)

Compute translation-invariant 64-bit 3D Morton Z-order keys on-device using a
world-fixed coordinate grid spacing `quantum`, so adding or removing distant
points never shifts Morton priorities on stationary regions of an unbounded
active set.
"""
function compute_morton_keys_fixed!(
    keys::AbstractVector{UInt64},
    px::AbstractVector{Float64},
    py::AbstractVector{Float64},
    pz::AbstractVector{Float64},
    quantum::Float64,
)
    n = length(px)
    n == 0 && return nothing
    quantum > 0.0 || error("compute_morton_keys_fixed! requires quantum > 0.")
    backend = KernelAbstractions.get_backend(keys)
    compute_morton_keys_fixed_kernel!(backend)(
        keys,
        px,
        py,
        pz,
        1.0 / quantum;
        ndrange = n,
    )
    return nothing
end

"""
    compute_morton_keys_bounds!(keys, px, py, pz, xmin, ymin, zmin, lx, ly, lz)

Compute 64-bit 3D Morton Z-order keys on-device for point coordinates
`(px, py, pz)` normalized against the explicit bounding box
`[xmin, xmin + lx] x [ymin, ymin + ly] x [zmin, zmin + lz]`.
"""
function compute_morton_keys_bounds!(
    keys::AbstractVector{UInt64},
    px::AbstractVector{Float64},
    py::AbstractVector{Float64},
    pz::AbstractVector{Float64},
    xmin::Float64,
    ymin::Float64,
    zmin::Float64,
    lx::Float64,
    ly::Float64,
    lz::Float64,
)
    n = length(px)
    n == 0 && return nothing
    backend = KernelAbstractions.get_backend(keys)
    compute_morton_keys_kernel!(backend)(
        keys,
        px,
        py,
        pz,
        xmin,
        ymin,
        zmin,
        1.0 / max(lx, 1.0e-30),
        1.0 / max(ly, 1.0e-30),
        1.0 / max(lz, 1.0e-30);
        ndrange = n,
    )
    return nothing
end

"""
    compute_morton_keys!(keys, px, py, pz, domain)

Compute 64-bit 3D Morton Z-order keys on-device for point coordinates
`(px, py, pz)` normalized against `domain` (auto-fitting unbounded axes to the
point cloud bounding box).
"""
function compute_morton_keys!(
    keys::AbstractVector{UInt64},
    px::AbstractVector{Float64},
    py::AbstractVector{Float64},
    pz::AbstractVector{Float64},
    domain::AbstractDomain,
)
    n = length(px)
    n == 0 && return nothing
    xmin = is_unbounded_x(domain) ? Float64(minimum(px)) : domain.xmin
    xmax = is_unbounded_x(domain) ? Float64(maximum(px)) : domain.xmax
    ymin = is_unbounded_y(domain) ? Float64(minimum(py)) : domain.ymin
    ymax = is_unbounded_y(domain) ? Float64(maximum(py)) : domain.ymax
    zmin = is_unbounded_z(domain) ? Float64(minimum(pz)) : domain.zmin
    zmax = is_unbounded_z(domain) ? Float64(maximum(pz)) : domain.zmax
    lx = max(xmax - xmin, 1.0e-12)
    ly = max(ymax - ymin, 1.0e-12)
    lz = max(zmax - zmin, 1.0e-12)
    return compute_morton_keys_bounds!(keys, px, py, pz, xmin, ymin, zmin, lx, ly, lz)
end

"""
    SpatialGrid{VI}

Device-resident uniform 3D spatial hash / bucket acceleration structure for
exact periodic and non-periodic Voronoi neighbor queries with security-radius
termination.
"""
struct SpatialGrid{VI <: AbstractVector{Int32}}
    xmin::Float64
    ymin::Float64
    zmin::Float64
    xmax::Float64
    ymax::Float64
    zmax::Float64
    dx::Float64
    dy::Float64
    dz::Float64
    inv_dx::Float64
    inv_dy::Float64
    inv_dz::Float64
    nx::Int32
    ny::Int32
    nz::Int32
    periodic_x::Bool
    periodic_y::Bool
    periodic_z::Bool
    n_points::Int32
    sorted_indices::VI
    bucket_start::VI
    bucket_end::VI
end

@inline function grid_bucket_coord(
    val::Float64,
    lo::Float64,
    inv_step::Float64,
    n_bins::Int32,
    is_periodic::Bool,
)
    c = floor(Int32, (val - lo) * inv_step)
    if is_periodic
        return mod(c, n_bins)
    else
        return clamp(c, Int32(0), n_bins - Int32(1))
    end
end

@inline function flat_bucket_index(ix::Int32, iy::Int32, iz::Int32, nx::Int32, ny::Int32)
    return Int32(1) + ix + nx * (iy + ny * iz)
end

@kernel function assign_grid_buckets_kernel!(
    point_buckets,
    @Const(px),
    @Const(py),
    @Const(pz),
    xmin::Float64,
    ymin::Float64,
    zmin::Float64,
    inv_dx::Float64,
    inv_dy::Float64,
    inv_dz::Float64,
    nx::Int32,
    ny::Int32,
    nz::Int32,
    periodic_x::Bool,
    periodic_y::Bool,
    periodic_z::Bool,
)
    idx = Int32(@index(Global))
    @inbounds begin
        ix = grid_bucket_coord(px[idx], xmin, inv_dx, nx, periodic_x)
        iy = grid_bucket_coord(py[idx], ymin, inv_dy, ny, periodic_y)
        iz = grid_bucket_coord(pz[idx], zmin, inv_dz, nz, periodic_z)
        point_buckets[idx] = flat_bucket_index(ix, iy, iz, nx, ny)
    end
end

@kernel function fill_bucket_ranges_kernel!(
    bucket_start,
    bucket_end,
    @Const(sorted_buckets),
    n_points::Int32,
)
    k = Int32(@index(Global))
    @inbounds begin
        b = sorted_buckets[k]
        if k == Int32(1) || sorted_buckets[k - Int32(1)] != b
            bucket_start[b] = k
        end
        if k == n_points || sorted_buckets[k + Int32(1)] != b
            bucket_end[b] = k
        end
    end
end

@kernel function init_empty_ranges_kernel!(bucket_start, bucket_end)
    b = Int32(@index(Global))
    @inbounds begin
        bucket_start[b] = Int32(0)
        bucket_end[b] = Int32(-1)
    end
end

@kernel function gather_int32_kernel!(dst, @Const(src), @Const(perm))
    idx = Int32(@index(Global))
    @inbounds dst[idx] = src[perm[idx]]
end

@kernel function copy_int32_from_int_kernel!(dst, @Const(src))
    idx = Int32(@index(Global))
    @inbounds dst[idx] = Int32(src[idx])
end

const BBOX_REDUCE_BLOCK_SIZE = 256
const BBOX_REDUCE_MAX_BLOCKS = 128

@kernel function reduce_bbox3d_kernel!(
    out_buf,
    @Const(px),
    @Const(py),
    @Const(pz),
    n::Int32,
)
    tid = Int32(@index(Local))
    bid = Int32(@index(Group))
    nblocks = Int32(@ndrange()[1]) ÷ Int32(BBOX_REDUCE_BLOCK_SIZE)
    stride = nblocks * Int32(BBOX_REDUCE_BLOCK_SIZE)

    s_xmin = @localmem Float64 (BBOX_REDUCE_BLOCK_SIZE,)
    s_xmax = @localmem Float64 (BBOX_REDUCE_BLOCK_SIZE,)
    s_ymin = @localmem Float64 (BBOX_REDUCE_BLOCK_SIZE,)
    s_ymax = @localmem Float64 (BBOX_REDUCE_BLOCK_SIZE,)
    s_zmin = @localmem Float64 (BBOX_REDUCE_BLOCK_SIZE,)
    s_zmax = @localmem Float64 (BBOX_REDUCE_BLOCK_SIZE,)

    lx0 = Inf; lx1 = -Inf
    ly0 = Inf; ly1 = -Inf
    lz0 = Inf; lz1 = -Inf

    idx = (bid - Int32(1)) * Int32(BBOX_REDUCE_BLOCK_SIZE) + tid
    @inbounds while idx <= n
        x = px[idx]
        y = py[idx]
        z = pz[idx]
        if x < lx0; lx0 = x; end
        if x > lx1; lx1 = x; end
        if y < ly0; ly0 = y; end
        if y > ly1; ly1 = y; end
        if z < lz0; lz0 = z; end
        if z > lz1; lz1 = z; end
        idx += stride
    end

    @inbounds begin
        s_xmin[tid] = lx0; s_xmax[tid] = lx1
        s_ymin[tid] = ly0; s_ymax[tid] = ly1
        s_zmin[tid] = lz0; s_zmax[tid] = lz1
    end
    @synchronize()

    step = Int32(BBOX_REDUCE_BLOCK_SIZE) >> Int32(1)
    while step > Int32(0)
        @inbounds if tid <= step
            j = tid + step
            if s_xmin[j] < s_xmin[tid]; s_xmin[tid] = s_xmin[j]; end
            if s_xmax[j] > s_xmax[tid]; s_xmax[tid] = s_xmax[j]; end
            if s_ymin[j] < s_ymin[tid]; s_ymin[tid] = s_ymin[j]; end
            if s_ymax[j] > s_ymax[tid]; s_ymax[tid] = s_ymax[j]; end
            if s_zmin[j] < s_zmin[tid]; s_zmin[tid] = s_zmin[j]; end
            if s_zmax[j] > s_zmax[tid]; s_zmax[tid] = s_zmax[j]; end
        end
        @synchronize()
        step >>= Int32(1)
    end

    @inbounds if tid == Int32(1)
        base = (bid - Int32(1)) * Int32(6)
        out_buf[base + Int32(1)] = s_xmin[1]
        out_buf[base + Int32(2)] = s_xmax[1]
        out_buf[base + Int32(3)] = s_ymin[1]
        out_buf[base + Int32(4)] = s_ymax[1]
        out_buf[base + Int32(5)] = s_zmin[1]
        out_buf[base + Int32(6)] = s_zmax[1]
    end
end

"""
    reduce_bbox3d(backend, px, py, pz; n=length(px)) -> (xmin, xmax, ymin, ymax, zmin, zmax)

Compute all six coordinate extrema of `(px[1:n], py[1:n], pz[1:n])` in a single
fused reduction pass with one device-to-host transfer.
"""
function reduce_bbox3d(
    backend,
    px::AbstractVector{Float64},
    py::AbstractVector{Float64},
    pz::AbstractVector{Float64};
    n::Integer = length(px),
)
    n_eff = Int(n)
    n_eff <= 0 && return (Inf, -Inf, Inf, -Inf, Inf, -Inf)
    if backend isa CPU
        xmin = Inf; xmax = -Inf
        ymin = Inf; ymax = -Inf
        zmin = Inf; zmax = -Inf
        @inbounds for i in 1:n_eff
            x = px[i]; y = py[i]; z = pz[i]
            if x < xmin; xmin = x; end
            if x > xmax; xmax = x; end
            if y < ymin; ymin = y; end
            if y > ymax; ymax = y; end
            if z < zmin; zmin = z; end
            if z > zmax; zmax = z; end
        end
        return (xmin, xmax, ymin, ymax, zmin, zmax)
    end
    nblocks = min(BBOX_REDUCE_MAX_BLOCKS, max(1, cld(n_eff, BBOX_REDUCE_BLOCK_SIZE)))
    out_dev = allocate_device(backend, Float64, 6 * nblocks)
    reduce_bbox3d_kernel!(backend, BBOX_REDUCE_BLOCK_SIZE)(
        out_dev, px, py, pz, Int32(n_eff);
        ndrange = nblocks * BBOX_REDUCE_BLOCK_SIZE,
    )
    out_h = Array(out_dev)
    free_device_array!(out_dev)
    xmin = Inf; xmax = -Inf
    ymin = Inf; ymax = -Inf
    zmin = Inf; zmax = -Inf
    @inbounds for b in 0:(nblocks - 1)
        base = 6 * b
        v1 = out_h[base + 1]; v2 = out_h[base + 2]
        v3 = out_h[base + 3]; v4 = out_h[base + 4]
        v5 = out_h[base + 5]; v6 = out_h[base + 6]
        if v1 < xmin; xmin = v1; end
        if v2 > xmax; xmax = v2; end
        if v3 < ymin; ymin = v3; end
        if v4 > ymax; ymax = v4; end
        if v5 < zmin; zmin = v5; end
        if v6 > zmax; zmax = v6; end
    end
    return (xmin, xmax, ymin, ymax, zmin, zmax)
end

"""
    build_spatial_grid(backend, px, py, pz, domain; target_per_cell=4.0, max_buckets=0)

Construct a device-resident uniform 3D `SpatialGrid` over points `(px, py, pz)`
compatible with `domain` periodicities. Periodic axes strictly span the exact
periodic box `[amin, amax]`; non-periodic axes automatically expand to enclose
both `domain` and any exterior mirror-ghost points so bucket distance lower
bounds remain exact.
"""
function build_spatial_grid(
    backend,
    px::AbstractVector{Float64},
    py::AbstractVector{Float64},
    pz::AbstractVector{Float64},
    domain::AbstractDomain;
    target_per_cell::Float64 = 4.0,
    max_buckets::Integer = 0,
)
    n_points = length(px)

    if n_points == 0
        lx = is_unbounded_x(domain) ? 1.0 : (domain.xmax - domain.xmin)
        ly = is_unbounded_y(domain) ? 1.0 : (domain.ymax - domain.ymin)
        lz = is_unbounded_z(domain) ? 1.0 : (domain.zmax - domain.zmin)
        gxmin0 = is_unbounded_x(domain) ? 0.0 : domain.xmin
        gymin0 = is_unbounded_y(domain) ? 0.0 : domain.ymin
        gzmin0 = is_unbounded_z(domain) ? 0.0 : domain.zmin
        bucket_start = zeros_device(backend, Int32, 1)
        bucket_end = zeros_device(backend, Int32, 1)
        init_empty_ranges_kernel!(backend)(bucket_start, bucket_end; ndrange = 1)
        return SpatialGrid(
            gxmin0, gymin0, gzmin0,
            gxmin0 + lx, gymin0 + ly, gzmin0 + lz,
            lx, ly, lz,
            1.0 / lx, 1.0 / ly, 1.0 / lz,
            Int32(1), Int32(1), Int32(1),
            domain.periodic_x, domain.periodic_y, domain.periodic_z,
            Int32(0),
            zeros_device(backend, Int32, 0),
            bucket_start,
            bucket_end,
        )
    end

    need_bbox = !(domain.periodic_x && domain.periodic_y && domain.periodic_z)
    px_min = 0.0; px_max = 0.0; py_min = 0.0; py_max = 0.0; pz_min = 0.0; pz_max = 0.0
    if need_bbox
        px_min, px_max, py_min, py_max, pz_min, pz_max = reduce_bbox3d(backend, px, py, pz; n = n_points)
    end

    if domain.periodic_x
        gxmin, gxmax = domain.xmin, domain.xmax
    elseif is_unbounded_x(domain)
        span_x = px_max - px_min
        pad_x = span_x > 1.0e-12 ? 1.0e-9 * max(span_x, 1.0) : 0.5
        gxmin = px_min - pad_x
        gxmax = px_max + pad_x
    else
        gxmin = min(domain.xmin, px_min)
        gxmax = max(domain.xmax, px_max)
        pad_x = 1.0e-12 * max(gxmax - gxmin, 1.0)
        gxmin -= pad_x
        gxmax += pad_x
    end

    if domain.periodic_y
        gymin, gymax = domain.ymin, domain.ymax
    elseif is_unbounded_y(domain)
        span_y = py_max - py_min
        pad_y = span_y > 1.0e-12 ? 1.0e-9 * max(span_y, 1.0) : 0.5
        gymin = py_min - pad_y
        gymax = py_max + pad_y
    else
        gymin = min(domain.ymin, py_min)
        gymax = max(domain.ymax, py_max)
        pad_y = 1.0e-12 * max(gymax - gymin, 1.0)
        gymin -= pad_y
        gymax += pad_y
    end

    if domain.periodic_z
        gzmin, gzmax = domain.zmin, domain.zmax
    elseif is_unbounded_z(domain)
        span_z = pz_max - pz_min
        pad_z = span_z > 1.0e-12 ? 1.0e-9 * max(span_z, 1.0) : 0.5
        gzmin = pz_min - pad_z
        gzmax = pz_max + pad_z
    else
        gzmin = min(domain.zmin, pz_min)
        gzmax = max(domain.zmax, pz_max)
        pad_z = 1.0e-12 * max(gzmax - gzmin, 1.0)
        gzmin -= pad_z
        gzmax += pad_z
    end

    lx = gxmax - gxmin
    ly = gymax - gymin
    lz = gzmax - gzmin
    vol = lx * ly * lz
    target_buckets = max(1.0, Float64(n_points) / max(target_per_cell, 0.5))
    h_grid = cbrt(vol / target_buckets)

    nx_raw = max(1, round(Int, lx / h_grid))
    ny_raw = max(1, round(Int, ly / h_grid))
    nz_raw = max(1, round(Int, lz / h_grid))

    bucket_cap = max_buckets > 0 ? Int(max_buckets) : max(64, 4 * n_points)
    total_raw = nx_raw * ny_raw * nz_raw
    if total_raw > bucket_cap
        shrink = cbrt(Float64(bucket_cap) / Float64(total_raw))
        nx_raw = max(1, floor(Int, nx_raw * shrink))
        ny_raw = max(1, floor(Int, ny_raw * shrink))
        nz_raw = max(1, floor(Int, nz_raw * shrink))
    end

    nx = Int32(nx_raw)
    ny = Int32(ny_raw)
    nz = Int32(nz_raw)
    dx = lx / Float64(nx)
    dy = ly / Float64(ny)
    dz = lz / Float64(nz)
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dz = 1.0 / dz
    n_buckets = Int(nx) * Int(ny) * Int(nz)

    point_buckets = allocate_device(backend, Int32, n_points)
    assign_grid_buckets_kernel!(backend)(
        point_buckets,
        px,
        py,
        pz,
        gxmin,
        gymin,
        gzmin,
        inv_dx,
        inv_dy,
        inv_dz,
        nx,
        ny,
        nz,
        domain.periodic_x,
        domain.periodic_y,
        domain.periodic_z;
        ndrange = n_points,
    )

    perm_raw = sortperm(point_buckets)
    sorted_indices = allocate_device(backend, Int32, n_points)
    copy_int32_from_int_kernel!(backend)(sorted_indices, perm_raw; ndrange = n_points)

    sorted_buckets = allocate_device(backend, Int32, n_points)
    gather_int32_kernel!(backend)(sorted_buckets, point_buckets, sorted_indices; ndrange = n_points)

    bucket_start = allocate_device(backend, Int32, n_buckets)
    bucket_end = allocate_device(backend, Int32, n_buckets)
    init_empty_ranges_kernel!(backend)(bucket_start, bucket_end; ndrange = n_buckets)
    fill_bucket_ranges_kernel!(backend)(bucket_start, bucket_end, sorted_buckets, Int32(n_points); ndrange = n_points)

    return SpatialGrid{typeof(sorted_indices)}(
        gxmin,
        gymin,
        gzmin,
        gxmax,
        gymax,
        gzmax,
        dx,
        dy,
        dz,
        inv_dx,
        inv_dy,
        inv_dz,
        nx,
        ny,
        nz,
        domain.periodic_x,
        domain.periodic_y,
        domain.periodic_z,
        Int32(n_points),
        sorted_indices,
        bucket_start,
        bucket_end,
    )
end
