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

"""
    compute_morton_keys!(keys, px, py, pz, domain)

Compute 64-bit 3D Morton Z-order keys on-device for point coordinates
`(px, py, pz)` normalized against `domain`.
"""
function compute_morton_keys!(
    keys::AbstractVector{UInt64},
    px::AbstractVector{Float64},
    py::AbstractVector{Float64},
    pz::AbstractVector{Float64},
    domain::DomainBounds,
)
    n = length(px)
    n == 0 && return nothing
    lx, ly, lz = domain_lengths(domain)
    backend = KernelAbstractions.get_backend(keys)
    kernel = compute_morton_keys_kernel!(backend)
    kernel(
        keys,
        px,
        py,
        pz,
        domain.xmin,
        domain.ymin,
        domain.zmin,
        1.0 / lx,
        1.0 / ly,
        1.0 / lz;
        ndrange = n,
    )
    return nothing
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
    domain::DomainBounds;
    target_per_cell::Float64 = 4.0,
    max_buckets::Integer = 0,
)
    n_points = length(px)

    if n_points == 0
        lx, ly, lz = domain_lengths(domain)
        bucket_start = zeros_device(backend, Int32, 1)
        bucket_end = zeros_device(backend, Int32, 1)
        init_empty_ranges_kernel!(backend)(bucket_start, bucket_end; ndrange = 1)
        return SpatialGrid(
            domain.xmin, domain.ymin, domain.zmin,
            domain.xmax, domain.ymax, domain.zmax,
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

    if domain.periodic_x
        gxmin, gxmax = domain.xmin, domain.xmax
    else
        px_min = minimum(px)
        px_max = maximum(px)
        gxmin = min(domain.xmin, px_min)
        gxmax = max(domain.xmax, px_max)
        pad_x = 1.0e-12 * max(gxmax - gxmin, 1.0)
        gxmin -= pad_x
        gxmax += pad_x
    end

    if domain.periodic_y
        gymin, gymax = domain.ymin, domain.ymax
    else
        py_min = minimum(py)
        py_max = maximum(py)
        gymin = min(domain.ymin, py_min)
        gymax = max(domain.ymax, py_max)
        pad_y = 1.0e-12 * max(gymax - gymin, 1.0)
        gymin -= pad_y
        gymax += pad_y
    end

    if domain.periodic_z
        gzmin, gzmax = domain.zmin, domain.zmax
    else
        pz_min = minimum(pz)
        pz_max = maximum(pz)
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
