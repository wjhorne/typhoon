using CUDA
using KernelAbstractions
using LinearAlgebra
using Printf
using Typhoon
using Serialization
using HDF5

CUDA.functional() || error("Wind-turbine showcase requires a functional CUDA GPU.")
CUDA.allowscalar(false)
const BACKEND = CUDABackend()

const FONT_5X7 = Dict{Char, Vector{UInt8}}(
    ' ' => UInt8[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    '0' => UInt8[0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
    '1' => UInt8[0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
    '2' => UInt8[0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
    '3' => UInt8[0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
    '4' => UInt8[0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
    '5' => UInt8[0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
    '6' => UInt8[0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
    '7' => UInt8[0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
    '8' => UInt8[0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
    '9' => UInt8[0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
    '.' => UInt8[0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
    ',' => UInt8[0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
    ':' => UInt8[0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
    '-' => UInt8[0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
    '+' => UInt8[0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00],
    '=' => UInt8[0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00],
    '/' => UInt8[0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
    '|' => UInt8[0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
    '(' => UInt8[0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
    ')' => UInt8[0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
    '[' => UInt8[0x0e, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0e],
    ']' => UInt8[0x0e, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0e],
    '_' => UInt8[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f],
    'A' => UInt8[0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
    'B' => UInt8[0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
    'C' => UInt8[0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
    'D' => UInt8[0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c],
    'E' => UInt8[0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
    'F' => UInt8[0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
    'G' => UInt8[0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
    'H' => UInt8[0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
    'I' => UInt8[0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
    'J' => UInt8[0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c],
    'K' => UInt8[0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
    'L' => UInt8[0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
    'M' => UInt8[0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
    'N' => UInt8[0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
    'O' => UInt8[0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
    'P' => UInt8[0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
    'Q' => UInt8[0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
    'R' => UInt8[0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
    'S' => UInt8[0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
    'T' => UInt8[0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
    'U' => UInt8[0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
    'V' => UInt8[0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
    'W' => UInt8[0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0a],
    'X' => UInt8[0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
    'Y' => UInt8[0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
    'Z' => UInt8[0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
    'a' => UInt8[0x00, 0x00, 0x0e, 0x01, 0x0f, 0x11, 0x0f],
    'b' => UInt8[0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1e],
    'c' => UInt8[0x00, 0x00, 0x0e, 0x10, 0x10, 0x11, 0x0e],
    'd' => UInt8[0x01, 0x01, 0x0d, 0x13, 0x11, 0x11, 0x0f],
    'e' => UInt8[0x00, 0x00, 0x0e, 0x11, 0x1f, 0x10, 0x0e],
    'f' => UInt8[0x06, 0x09, 0x08, 0x1c, 0x08, 0x08, 0x08],
    'g' => UInt8[0x00, 0x00, 0x0d, 0x13, 0x0f, 0x01, 0x0e],
    'h' => UInt8[0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
    'i' => UInt8[0x04, 0x00, 0x0c, 0x04, 0x04, 0x04, 0x0e],
    'k' => UInt8[0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
    'l' => UInt8[0x0c, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
    'm' => UInt8[0x00, 0x00, 0x1a, 0x15, 0x15, 0x11, 0x11],
    'n' => UInt8[0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
    'o' => UInt8[0x00, 0x00, 0x0e, 0x11, 0x11, 0x11, 0x0e],
    'p' => UInt8[0x00, 0x00, 0x1e, 0x11, 0x1e, 0x10, 0x10],
    'q' => UInt8[0x00, 0x00, 0x0d, 0x13, 0x0f, 0x01, 0x01],
    'r' => UInt8[0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
    's' => UInt8[0x00, 0x00, 0x0e, 0x10, 0x0e, 0x01, 0x1e],
    't' => UInt8[0x08, 0x08, 0x1c, 0x08, 0x08, 0x09, 0x06],
    'u' => UInt8[0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0d],
    'v' => UInt8[0x00, 0x00, 0x11, 0x11, 0x11, 0x0a, 0x04],
    'w' => UInt8[0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0a],
    'x' => UInt8[0x00, 0x00, 0x11, 0x0a, 0x04, 0x0a, 0x11],
    'y' => UInt8[0x00, 0x00, 0x11, 0x11, 0x0f, 0x01, 0x0e],
    'z' => UInt8[0x00, 0x00, 0x1f, 0x02, 0x04, 0x08, 0x1f],
)


function draw_text!(img::Matrix{UInt8}, x0::Int, y0::Int, str::AbstractString, color::UInt8; scale::Int = 1)
    w, h = size(img)
    cx = x0
    for ch in str
        glyph = get(FONT_5X7, ch, FONT_5X7[' '])
        for row in 1:7
            bits = glyph[row]
            for col in 1:5
                if ((bits >> (5 - col)) & 0x01) != 0
                    for sy in 0:(scale - 1), sx in 0:(scale - 1)
                        px = cx + (col - 1) * scale + sx
                        py = y0 + (row - 1) * scale + sy
                        if 1 <= px <= w && 1 <= py <= h
                            img[px, py] = color
                        end
                    end
                end
            end
        end
        cx += 6 * scale
    end
end

function fill_rect!(img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, color::UInt8)
    w, h = size(img)
    xa = clamp(x0, 1, w); xb = clamp(x1, 1, w)
    ya = clamp(y0, 1, h); yb = clamp(y1, 1, h)
    @inbounds for y in ya:yb, x in xa:xb
        img[x, y] = color
    end
end

function draw_rect!(img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, color::UInt8)
    w, h = size(img)
    for x in clamp(x0, 1, w):clamp(x1, 1, w)
        if 1 <= y0 <= h; img[x, y0] = color; end
        if 1 <= y1 <= h; img[x, y1] = color; end
    end
    for y in clamp(y0, 1, h):clamp(y1, 1, h)
        if 1 <= x0 <= w; img[x0, y] = color; end
        if 1 <= x1 <= w; img[x1, y] = color; end
    end
end

function write_lzw_blocks(io::IO, indices::Matrix{UInt8})
    w, h = size(indices)
    min_code_size = 8
    write(io, UInt8(min_code_size))
    clear_code = 256
    eoi_code = 257
    code_size = 9
    next_code = 258
    dict = Dict{Int, Int}()
    bit_buf = UInt32(0)
    bit_cnt = 0
    block = Vector{UInt8}(undef, 255)
    block_len = 0

    flush_block!() = if block_len > 0
        write(io, UInt8(block_len))
        write(io, view(block, 1:block_len))
        block_len = 0
    end
    emit_code!(code::Int) = begin
        bit_buf |= UInt32(code) << bit_cnt
        bit_cnt += code_size
        while bit_cnt >= 8
            block_len += 1
            block[block_len] = UInt8(bit_buf & 0xff)
            bit_buf >>= 8
            bit_cnt -= 8
            if block_len == 255
                flush_block!()
            end
        end
    end

    emit_code!(clear_code)
    prefix = Int(indices[1, 1])
    @inbounds for y in 1:h, x in 1:w
        (x == 1 && y == 1) && continue
        k = Int(indices[x, y])
        key = (prefix << 8) | k
        found = get(dict, key, -1)
        if found != -1
            prefix = found
        else
            emit_code!(prefix)
            if next_code < 4096
                dict[key] = next_code
                next_code += 1
                if next_code > (1 << code_size) && code_size < 12
                    code_size += 1
                end
            else
                emit_code!(clear_code)
                empty!(dict)
                next_code = 258
                code_size = 9
            end
            prefix = k
        end
    end
    emit_code!(prefix)
    emit_code!(eoi_code)
    if bit_cnt > 0
        block_len += 1
        block[block_len] = UInt8(bit_buf & 0xff)
    end
    flush_block!()
end

function write_gif_animation(path::AbstractString, frames::Vector{Matrix{UInt8}}, palette::Vector{UInt8}; delay_cs::Int = 5)
    w, h = size(frames[1])
    open(path, "w") do io
        write(io, "GIF89a", UInt16(w), UInt16(h), UInt8(0xf7), UInt8(0x00), UInt8(0x00), palette)
        write(io, UInt8[0x21, 0xff, 0x0b], "NETSCAPE2.0", UInt8[0x03, 0x01, 0x00, 0x00, 0x00])
        for frame in frames
            write(io, UInt8[0x21, 0xf9, 0x04, 0x00], UInt16(delay_cs), UInt8[0x00, 0x00])
            write(io, UInt8(0x2c), UInt16(0), UInt16(0), UInt16(w), UInt16(h), UInt8(0x00))
            write_lzw_blocks(io, frame)
            write(io, UInt8(0x00))
        end
        write(io, UInt8(0x3b))
    end
end


FONT_5X7['>'] = UInt8[0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08]
FONT_5X7['j'] = UInt8[0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0c]
FONT_5X7['~'] = UInt8[0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00]

const PAL_BACKGROUND = UInt8(0)
const PAL_BAR = UInt8(1)
const PAL_FRAME = UInt8(2)
const PAL_TEXT = UInt8(3)
const PAL_SUBTEXT = UInt8(4)
const PAL_SOLID = UInt8(5)
const PAL_GOLD = UInt8(6)
const PAL_GREEN = UInt8(7)
const PAL_CYAN = UInt8(8)
const PAL_FRONTIER = UInt8(10)
const PAL_SOLID_RIM = UInt8(11)
const PAL_MESH_EDGE = UInt8(12)
const PAL_RIGID_EDGE = UInt8(13)
const PAL_VORT_BASE = 16
const PAL_VORT_LEVELS = 115
const PAL_SEQ_BASE = 132
const PAL_SEQ_LEVELS = 115

function _fill_ramp!(pal, base, levels, stops)
    for i in 0:levels
        t = i / levels
        k = 1
        while k < length(stops) - 1 && t > stops[k + 1][1]; k += 1; end
        t0, r0, g0, b0 = stops[k]; t1, r1, g1, b1 = stops[k + 1]
        s = clamp((t - t0) / max(t1 - t0, 1.0e-9), 0.0, 1.0)
        idx = base + i
        pal[3 * idx + 1] = UInt8(round(Int, r0 + s * (r1 - r0)))
        pal[3 * idx + 2] = UInt8(round(Int, g0 + s * (g1 - g0)))
        pal[3 * idx + 3] = UInt8(round(Int, b0 + s * (b1 - b0)))
    end
end

"""
    build_turbine_palette() -> Vector{UInt8}

256-entry GIF palette: UI colors in 0-15, a diverging signed-vorticity ramp in
16-131 and a sequential (depth-shaded) vortex-core ramp in 132-247.
"""
function build_turbine_palette()
    pal = zeros(UInt8, 256 * 3)
    set_c(idx, r, g, b) = (pal[3 * idx + 1] = UInt8(r); pal[3 * idx + 2] = UInt8(g); pal[3 * idx + 3] = UInt8(b))
    set_c(0, 6, 8, 13)
    set_c(1, 18, 24, 34)
    set_c(2, 42, 52, 70)
    set_c(3, 236, 242, 250)
    set_c(4, 148, 166, 194)
    set_c(5, 104, 112, 128)
    set_c(6, 252, 206, 86)
    set_c(7, 94, 224, 168)
    set_c(8, 108, 198, 255)
    set_c(9, 255, 255, 255)
    set_c(10, 70, 128, 210)
    set_c(11, 214, 222, 236)
    set_c(12, 52, 64, 86)
    set_c(13, 128, 104, 56)
    set_c(14, 30, 38, 52)
    _fill_ramp!(pal, PAL_VORT_BASE, PAL_VORT_LEVELS, [
        (0.00, 232, 252, 255), (0.16, 56, 212, 248), (0.34, 18, 86, 168), (0.50, 16, 21, 33),
        (0.66, 166, 30, 46), (0.84, 248, 126, 36), (1.00, 255, 246, 182),
    ])
    _fill_ramp!(pal, PAL_SEQ_BASE, PAL_SEQ_LEVELS, [
        (0.00, 36, 20, 70), (0.30, 120, 34, 120), (0.55, 214, 72, 82), (0.80, 250, 160, 50), (1.00, 255, 244, 190),
    ])
    return pal
end

"""
    blade_orientation_quat(azimuth, pitch) -> Quaternion64

Orientation of a `RoundedPlateObstacleSDF` blade for a rotor spinning about
`+x`: local `x` (span) maps to the radial direction at `azimuth`, local `y`
(chord) lies in the rotor plane tilted out of it by `pitch` toward `-x`, and
local `z` is the plate normal.
"""
function blade_orientation_quat(azimuth::Float64, pitch::Float64)
    permute_axes = quat_from_axis_angle(1.0, 1.0, 1.0, 2.0 * pi / 3.0)
    pitch_about_span = quat_from_axis_angle(0.0, 1.0, 0.0, -pitch)
    spin = quat_from_axis_angle(1.0, 0.0, 0.0, azimuth)
    return quat_normalize(quat_mul(spin, quat_mul(pitch_about_span, permute_axes)))
end

"""
    TurbineGeometry

Rigid rotor description: blade count, radial span `[root_radius, tip_radius]`,
chord half-width, plate half-thickness, pitch, and spherical hub radius.
"""
Base.@kwdef struct TurbineGeometry
    n_blades::Int = 3
    root_radius::Float64 = 0.16
    tip_radius::Float64 = 1.0
    chord_half_width::Float64 = 0.07
    half_thickness::Float64 = 0.022
    pitch::Float64 = deg2rad(4.0)
    hub_radius::Float64 = 0.13
end

"""
    build_turbine_sdf(geom, azimuth, xc) -> CompositeSDF

Hub sphere plus `geom.n_blades` flat-plate blades at rotor azimuth `azimuth`
for a rotor centered at `(xc, 0, 0)` spinning about the `x` axis.
"""
function build_turbine_sdf(g::TurbineGeometry, azimuth::Float64, xc::Float64)
    span_half = 0.5 * (g.tip_radius - g.half_thickness - g.root_radius)
    r_center = g.root_radius + span_half
    blade(a) = RigidBodySDF(
        RoundedPlateObstacleSDF(span_half, g.chord_half_width, g.half_thickness),
        xc, r_center * cos(a), r_center * sin(a),
        blade_orientation_quat(a, g.pitch),
    )
    hub = SphereObstacleSDF(xc, 0.0, 0.0, g.hub_radius)
    da = 2.0 * pi / g.n_blades
    return CompositeSDF(hub, blade(azimuth), blade(azimuth + da), blade(azimuth + 2.0 * da))
end

"""
    build_turbine_starter_cloud(sdf, xc; h0, growth_rate, h_max, radial_extent, axial_extent) -> (x, y, z, h)

Multi-level jittered lattice candidates filling only the short cylinder
`r <= radial_extent`, `|x - xc| <= axial_extent` around the rotor, each level
kept where the wall-distance target spacing `h0 + growth_rate * phi` matches
it. Poisson-disk deduplication and Lloyd smoothing happen in the active-set
bootstrap; the rest of the domain is grown during the run.
"""
function build_turbine_starter_cloud(
    sdf::AbstractFluidSDF, xc::Float64;
    h0::Float64, growth_rate::Float64, h_max::Float64,
    radial_extent::Float64, axial_extent::Float64,
)
    xs = Float64[]; ys = Float64[]; zs = Float64[]; hs = Float64[]
    target_h(phi) = min(h0 + growth_rate * max(phi, 0.0), h_max)
    jitter(i, j, k, s) = 0.18 * sin(12.9898 * i + 78.233 * j + 37.719 * k + s)
    level_h = h0
    while level_h <= h_max * 1.0001
        nx = ceil(Int, axial_extent / level_h)
        nr = ceil(Int, radial_extent / level_h)
        for k in -nr:nr, j in -nr:nr, i in -nx:nx
            x = xc + (i + jitter(i, j, k, 0.0)) * level_h
            y = (j + jitter(i, j, k, 1.3)) * level_h
            z = (k + jitter(i, j, k, 2.7)) * level_h
            (abs(x - xc) <= axial_extent && y * y + z * z <= radial_extent^2) || continue
            phi, _, _, _ = eval_sdf(sdf, x, y, z)
            phi > 0.35 * h0 || continue
            th = target_h(phi)
            (th >= level_h && (th < 2.0 * level_h || level_h * 2.0 > h_max * 1.0001)) || continue
            push!(xs, x); push!(ys, y); push!(zs, z); push!(hs, level_h)
        end
        level_h *= 2.0
    end
    return xs, ys, zs, hs
end

"""
    compute_turbine_mesh_velocity_kernel!(vx, vy, vz, gx, gy, gz, u, v, w, lloyd_dx, lloyd_dy, lloyd_dz, cell_h, ...)

Generator velocity for a rotor spinning about the `x` axis at `omega`, centered
at `rotor_xc`. Axially every generator moves with the local fluid (`u`) plus a
capped Lloyd drift, so points stream through the rotor slab instead of being
carried along with it (carrying them would pile points up inside the slab and
open a void behind it). In the rotor plane, generators inside the slab
(`r < r_rigid`, `|x - xc| < a_rigid`) follow an exact rigid rotation by
`omega * dt`, so cells next to the blades turn with them; outside `r_free` /
`a_free` they follow the fluid plus Lloyd drift. With `r_free == r_rigid` and
`a_free == a_rigid` the slab boundary is a sharp sliding interface; a finite
band blends the two with smoothsteps but shears the generators inside it (in
3D this drives cells past the 64-face clipper limit).
"""
@kernel function compute_turbine_mesh_velocity_kernel!(
    vx, vy, vz,
    @Const(gx), @Const(gy), @Const(gz),
    @Const(u), @Const(v), @Const(w),
    @Const(lloyd_dx), @Const(lloyd_dy), @Const(lloyd_dz),
    @Const(cell_h),
    rotor_xc::Float64, omega::Float64, dt::Float64,
    r_rigid::Float64, r_free::Float64, a_rigid::Float64, a_free::Float64,
    lloyd_gain::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        ax = gx[i] - rotor_xc
        ry = gy[i]
        rz = gz[i]
        r = sqrt(ry * ry + rz * rz)
        tr = clamp((r - r_rigid) / max(r_free - r_rigid, 1.0e-12), 0.0, 1.0)
        ta = clamp((abs(ax) - a_rigid) / max(a_free - a_rigid, 1.0e-12), 0.0, 1.0)
        rotation_weight = (1.0 - tr * tr * (3.0 - 2.0 * tr)) * (1.0 - ta * ta * (3.0 - 2.0 * ta))

        dtheta = omega * dt
        c_m1 = cos(dtheta) - 1.0
        s_th = sin(dtheta)
        rigid_dy = c_m1 * ry - s_th * rz
        rigid_dz = s_th * ry + c_m1 * rz

        drift_x = lloyd_gain * lloyd_dx[i]
        drift_y = lloyd_gain * lloyd_dy[i]
        drift_z = lloyd_gain * lloyd_dz[i]
        drift_mag = sqrt(drift_x * drift_x + drift_y * drift_y + drift_z * drift_z)
        drift_cap = 0.2 * cell_h[i]
        if drift_mag > drift_cap
            sc = drift_cap / drift_mag
            drift_x *= sc; drift_y *= sc; drift_z *= sc
        end

        inv_dt = 1.0 / dt
        free_weight = 1.0 - rotation_weight
        vx[i] = (u[i] * dt + drift_x) * inv_dt
        vy[i] = (rotation_weight * rigid_dy + free_weight * (v[i] * dt + drift_y)) * inv_dt
        vz[i] = (rotation_weight * rigid_dz + free_weight * (w[i] * dt + drift_z)) * inv_dt
    end
end

function draw_line!(img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, color::UInt8)
    w, h = size(img)
    dx = abs(x1 - x0); dy = -abs(y1 - y0)
    sx = x0 < x1 ? 1 : -1; sy = y0 < y1 ? 1 : -1
    err = dx + dy
    x, y = x0, y0
    while true
        (1 <= x <= w && 1 <= y <= h) && (img[x, y] = color)
        (x == x1 && y == y1) && break
        e2 = 2 * err
        if e2 >= dy; err += dy; x += sx; end
        if e2 <= dx; err += dx; y += sy; end
    end
end

"""
    PointBuckets3D

Uniform 3D bucketing of fluid generators followed by virtual ambient sites for
exact nearest-generator (Voronoi cell ownership) queries on slice planes.
"""
struct PointBuckets3D
    px::Vector{Float64}
    py::Vector{Float64}
    pz::Vector{Float64}
    n_fluid::Int
    lo::NTuple{3, Float64}
    bucket_size::Float64
    dims::NTuple{3, Int}
    offsets::Vector{Int32}
    points::Vector{Int32}
end

function PointBuckets3D(gx, gy, gz, amb_x, amb_y, amb_z, bucket_size::Float64)
    px = vcat(gx, amb_x); py = vcat(gy, amb_y); pz = vcat(gz, amb_z)
    n_tot = length(px)
    lo = (minimum(px) - bucket_size, minimum(py) - bucket_size, minimum(pz) - bucket_size)
    dims = (
        max(1, ceil(Int, (maximum(px) + bucket_size - lo[1]) / bucket_size)),
        max(1, ceil(Int, (maximum(py) + bucket_size - lo[2]) / bucket_size)),
        max(1, ceil(Int, (maximum(pz) + bucket_size - lo[3]) / bucket_size)),
    )
    nb = dims[1] * dims[2] * dims[3]
    counts = zeros(Int32, nb)
    bidx = Vector{Int32}(undef, n_tot)
    @inbounds for i in 1:n_tot
        ix = clamp(floor(Int, (px[i] - lo[1]) / bucket_size) + 1, 1, dims[1])
        iy = clamp(floor(Int, (py[i] - lo[2]) / bucket_size) + 1, 1, dims[2])
        iz = clamp(floor(Int, (pz[i] - lo[3]) / bucket_size) + 1, 1, dims[3])
        bidx[i] = Int32(((iz - 1) * dims[2] + (iy - 1)) * dims[1] + ix)
        counts[bidx[i]] += Int32(1)
    end
    offsets = Vector{Int32}(undef, nb + 1)
    offsets[1] = Int32(1)
    @inbounds for b in 1:nb
        offsets[b + 1] = offsets[b] + counts[b]
    end
    cursor = copy(offsets)
    points = Vector{Int32}(undef, n_tot)
    @inbounds for i in 1:n_tot
        b = bidx[i]
        points[cursor[b]] = Int32(i)
        cursor[b] += Int32(1)
    end
    return PointBuckets3D(px, py, pz, length(gx), lo, bucket_size, dims, offsets, points)
end

"""
    nearest_site(buckets, x, y, z; max_dist) -> Int32

Index of the nearest site (fluid generator, or ambient site if above
`buckets.n_fluid`) to `(x, y, z)`, by expanding bucket shells; `0` when no site
lies within `max_dist` (empty space far outside the active domain).
"""
function nearest_site(b::PointBuckets3D, x::Float64, y::Float64, z::Float64; max_dist::Float64 = 0.3)
    bs = b.bucket_size
    nx, ny, nz = b.dims
    ix0 = clamp(floor(Int, (x - b.lo[1]) / bs) + 1, 1, nx)
    iy0 = clamp(floor(Int, (y - b.lo[2]) / bs) + 1, 1, ny)
    iz0 = clamp(floor(Int, (z - b.lo[3]) / bs) + 1, 1, nz)
    best = Int32(0)
    best_d2 = Inf
    max_ring = ceil(Int, max_dist / bs) + 1
    @inbounds for ring in 0:max_ring
        if ring > 0 && isfinite(best_d2)
            reach = (ring - 1) * bs
            reach * reach > best_d2 && break
        end
        for kz in max(1, iz0 - ring):min(nz, iz0 + ring),
            ky in max(1, iy0 - ring):min(ny, iy0 + ring),
            kx in max(1, ix0 - ring):min(nx, ix0 + ring)
            (ring > 0 && abs(kx - ix0) < ring && abs(ky - iy0) < ring && abs(kz - iz0) < ring) && continue
            k = ((kz - 1) * ny + (ky - 1)) * nx + kx
            for p in b.offsets[k]:(b.offsets[k + 1] - Int32(1))
                ci = b.points[p]
                dx = b.px[ci] - x; dy = b.py[ci] - y; dz = b.pz[ci] - z
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < best_d2
                    best_d2 = d2
                    best = ci
                end
            end
        end
    end
    return best_d2 <= max_dist * max_dist ? best : Int32(0)
end

"""
    render_voronoi_slice!(img, x0, y0, pw, ph, u0, u1, v0, v1, to_world, buckets, field, cell_h, sdf; field_scale, min_edge_px)

Rasterize an exact planar cross-section of the 3D Voronoi tessellation: every
pixel is mapped to a world point with `to_world(u, v)`, owned by its nearest
generator and colored by the signed `field` of that cell; ambient-owned pixels
are empty space, owner changes draw cell edges (only for cells at least
`min_edge_px` pixels wide) and the fluid/ambient boundary is drawn as the open
frontier.
"""
function render_voronoi_slice!(
    img::Matrix{UInt8}, x0::Int, y0::Int, pw::Int, ph::Int,
    u0::Float64, u1::Float64, v0::Float64, v1::Float64, to_world::F,
    buckets::PointBuckets3D, field::Vector{Float64}, cell_h::Vector{Float64},
    sdf::AbstractFluidSDF; field_scale::Float64, min_edge_px::Float64,
) where {F}
    owner = zeros(Int32, pw, ph)
    du = (u1 - u0) / pw
    dv = (v1 - v0) / ph
    rim_tol = 1.2 * max(du, dv)
    n_fluid = Int32(buckets.n_fluid)
    Threads.@threads for j in 1:ph
        vv = v1 - (j - 0.5) * dv
        @inbounds for i in 1:pw
            uu = u0 + (i - 0.5) * du
            wx, wy, wz = to_world(uu, vv)
            phi, _, _, _ = eval_sdf(sdf, wx, wy, wz)
            if phi <= 0.0
                owner[i, j] = Int32(-1)
                img[x0 + i, y0 + j] = PAL_SOLID
                continue
            elseif phi <= rim_tol
                owner[i, j] = Int32(-2)
                img[x0 + i, y0 + j] = PAL_SOLID_RIM
                continue
            end
            ci = nearest_site(buckets, wx, wy, wz)
            owner[i, j] = ci
            if ci == Int32(0) || ci > n_fluid
                img[x0 + i, y0 + j] = PAL_BACKGROUND
            else
                t = 0.5 + 0.5 * tanh(field[ci] / field_scale)
                img[x0 + i, y0 + j] = UInt8(PAL_VORT_BASE + clamp(round(Int, t * PAL_VORT_LEVELS), 0, PAL_VORT_LEVELS))
            end
        end
    end
    is_fluid(c) = c > Int32(0) && c <= n_fluid
    is_ambient(c) = c > n_fluid
    @inbounds for j in 1:(ph - 1), i in 1:(pw - 1)
        a = owner[i, j]
        for b_own in (owner[i + 1, j], owner[i, j + 1])
            a == b_own && continue
            if (is_fluid(a) && is_ambient(b_own)) || (is_ambient(a) && is_fluid(b_own))
                img[x0 + i, y0 + j] = PAL_FRONTIER
                img[x0 + i + 1, y0 + j] = PAL_FRONTIER
            elseif is_fluid(a) && is_fluid(b_own) && cell_h[a] >= min_edge_px * du
                img[x0 + i, y0 + j] = PAL_MESH_EDGE
            end
        end
    end
    return owner
end

"""
    render_vortex_cloud!(img, x0, y0, pw, ph, gx, gy, gz, cell_h, vort_mag, threshold, sdf_points, cam)

Depth-sorted point-splat perspective view of every cell whose vorticity
magnitude exceeds `threshold` (the helical tip/root vortex system), shaded by
depth and strength, with the rotor surface drawn from `sdf_points`.
"""
function render_vortex_cloud!(
    img::Matrix{UInt8}, x0::Int, y0::Int, pw::Int, ph::Int,
    gx::Vector{Float64}, gy::Vector{Float64}, gz::Vector{Float64}, cell_h::Vector{Float64},
    vort_mag::Vector{Float64}, threshold::Float64,
    solid_points::Vector{NTuple{3, Float64}}, cam::NamedTuple,
)
    yaw, elev, center, dist, focal = cam.yaw, cam.elev, cam.center, cam.dist, cam.focal
    cy_, sy_ = cos(yaw), sin(yaw)
    ce, se = cos(elev), sin(elev)
    function project(x, y, z)
        px = x - center[1]; py = y - center[2]; pz = z - center[3]
        rx = cy_ * px - sy_ * pz
        rz = sy_ * px + cy_ * pz
        ry = ce * py - se * rz
        depth = se * py + ce * rz + dist
        sc = focal / max(depth, 1.0e-3)
        return (0.5 * pw + rx * sc, 0.5 * ph - ry * sc, depth, sc)
    end
    zbuf = fill(Inf, pw, ph)
    for j in 1:ph, i in 1:pw
        img[x0 + i, y0 + j] = UInt8(14)
    end
    function splat!(sx, sy, depth, rad_px, col)
        r = max(1, round(Int, rad_px))
        ci = round(Int, sx); cj = round(Int, sy)
        @inbounds for dj in -r:r, di in -r:r
            di * di + dj * dj > r * r && continue
            i = ci + di; j = cj + dj
            (1 <= i <= pw && 1 <= j <= ph) || continue
            if depth < zbuf[i, j]
                zbuf[i, j] = depth
                img[x0 + i, y0 + j] = col
            end
        end
    end
    for (x, y, z) in solid_points
        sx, sy, depth, sc = project(x, y, z)
        splat!(sx, sy, depth, 0.012 * sc, PAL_SOLID_RIM)
    end
    d_lo = cam.dist - 2.5
    d_hi = cam.dist + 2.5
    @inbounds for c in eachindex(gx)
        vort_mag[c] > threshold || continue
        sx, sy, depth, sc = project(gx[c], gy[c], gz[c])
        strength = clamp(log(vort_mag[c] / threshold) / log(6.0), 0.0, 1.0)
        nearness = clamp((d_hi - depth) / (d_hi - d_lo), 0.0, 1.0)
        t = clamp(0.25 + 0.45 * strength + 0.30 * nearness, 0.0, 1.0)
        col = UInt8(PAL_SEQ_BASE + round(Int, t * PAL_SEQ_LEVELS))
        splat!(sx, sy, depth, 0.45 * cell_h[c] * sc, col)
    end
    return img
end

"""
    sample_solid_surface(sdf, xc, radius, spacing) -> Vector{NTuple{3,Float64}}

Points on (just inside) the rotor surface, found by scanning a lattice around
the rotor for the SDF zero level, for drawing the blades in the 3D view.
"""
function sample_solid_surface(sdf::AbstractFluidSDF, xc::Float64, radius::Float64, spacing::Float64)
    pts = NTuple{3, Float64}[]
    n = ceil(Int, radius / spacing)
    na = ceil(Int, 0.2 / spacing)
    for k in -n:n, j in -n:n, i in -na:na
        x = xc + i * spacing; y = j * spacing; z = k * spacing
        phi, _, _, _ = eval_sdf(sdf, x, y, z)
        (-0.75 * spacing < phi <= 0.0) && push!(pts, (x, y, z))
    end
    return pts
end

"""
    rounded_plate_surface_mesh(half_length, half_width, radius; n_theta=8, n_phi_quadrant=4) -> (points, triangles)

Triangulated surface of a `RoundedPlateObstacleSDF` (a rectangle in the local
`z = 0` plane inflated by `radius`) in its local frame, built as a sphere of
`radius` split into quadrants whose columns are offset to the rectangle corners;
adjacent quadrant columns span the flat side strips and two triangles per side
close the flat top and bottom faces.
"""
function rounded_plate_surface_mesh(half_length::Float64, half_width::Float64, radius::Float64; n_theta::Int = 8, n_phi_quadrant::Int = 4)
    points = NTuple{3, Float64}[]
    columns_per_quadrant = n_phi_quadrant + 1
    n_columns = 4 * columns_per_quadrant
    for quadrant in 0:3
        phi_mid = (quadrant + 0.5) * pi / 2
        offset_x = sign(cos(phi_mid)) * half_length
        offset_y = sign(sin(phi_mid)) * half_width
        for col in 0:n_phi_quadrant
            phi = quadrant * pi / 2 + col * (pi / 2) / n_phi_quadrant
            for row in 0:n_theta
                theta = row * pi / n_theta
                push!(points, (offset_x + radius * sin(theta) * cos(phi), offset_y + radius * sin(theta) * sin(phi), radius * cos(theta)))
            end
        end
    end
    vertex_id(col, row) = mod(col, n_columns) * (n_theta + 1) + row + 1
    triangles = NTuple{3, Int}[]
    for col in 0:(n_columns - 1), row in 0:(n_theta - 1)
        a = vertex_id(col, row); b = vertex_id(col + 1, row)
        c = vertex_id(col + 1, row + 1); d = vertex_id(col, row + 1)
        push!(triangles, (a, c, b), (a, d, c))
    end
    top_corners = [vertex_id(q * columns_per_quadrant, 0) for q in 0:3]
    bottom_corners = [vertex_id(q * columns_per_quadrant, n_theta) for q in 0:3]
    push!(triangles, (top_corners[1], top_corners[2], top_corners[3]), (top_corners[1], top_corners[3], top_corners[4]))
    push!(triangles, (bottom_corners[1], bottom_corners[3], bottom_corners[2]), (bottom_corners[1], bottom_corners[4], bottom_corners[3]))
    return points, triangles
end

"""
    sphere_surface_mesh(radius; n_theta=12, n_phi=24) -> (points, triangles)

Latitude-longitude triangulated sphere of `radius` centred at the origin.
"""
function sphere_surface_mesh(radius::Float64; n_theta::Int = 12, n_phi::Int = 24)
    points = NTuple{3, Float64}[]
    for col in 0:(n_phi - 1), row in 0:n_theta
        theta = row * pi / n_theta
        phi = col * 2pi / n_phi
        push!(points, (radius * cos(theta), radius * sin(theta) * cos(phi), radius * sin(theta) * sin(phi)))
    end
    vertex_id(col, row) = mod(col, n_phi) * (n_theta + 1) + row + 1
    triangles = NTuple{3, Int}[]
    for col in 0:(n_phi - 1), row in 0:(n_theta - 1)
        a = vertex_id(col, row); b = vertex_id(col + 1, row)
        c = vertex_id(col + 1, row + 1); d = vertex_id(col, row + 1)
        push!(triangles, (a, c, b), (a, d, c))
    end
    return points, triangles
end

"""
    build_rotor_surface_body(geom) -> (points, triangles, part_ids)

Triangulated hub plus blades in the rotor body frame (azimuth 0, hub at the
origin), taken from the same `CompositeSDF` components the solver uses.
`part_ids` is 0 for the hub and 1..n_blades for the blades.
"""
function build_rotor_surface_body(geom::TurbineGeometry)
    sdf_body = build_turbine_sdf(geom, 0.0, 0.0)
    points = NTuple{3, Float64}[]
    triangles = NTuple{3, Int}[]
    part_ids = Int32[]
    for (part, comp) in enumerate(sdf_body.components)
        if comp isa RigidBodySDF && comp.inner isa RoundedPlateObstacleSDF
            local_points, local_tris = rounded_plate_surface_mesh(comp.inner.half_length, comp.inner.half_width, comp.inner.radius)
            world_points = [begin
                rx, ry, rz = quat_rotate_vec(comp.quat, p[1], p[2], p[3])
                (rx + comp.cx, ry + comp.cy, rz + comp.cz)
            end for p in local_points]
        elseif comp isa SphereObstacleSDF
            local_points, local_tris = sphere_surface_mesh(comp.radius)
            world_points = [(p[1] + comp.cx, p[2] + comp.cy, p[3] + comp.cz) for p in local_points]
        else
            error("build_rotor_surface_body: unsupported rotor component $(typeof(comp)).")
        end
        base = length(points)
        append!(points, world_points)
        append!(triangles, [(t[1] + base, t[2] + base, t[3] + base) for t in local_tris])
        append!(part_ids, fill(Int32(part - 1), length(local_tris)))
    end
    return points, triangles, part_ids
end

"""
    write_vtkhdf_triangle_surface(filepath, points, triangles; cell_scalars=NamedTuple(), field_data=NamedTuple())

Write a triangle surface as a VTKHDF `UnstructuredGrid` (`VTK_TRIANGLE` cells)
with optional per-triangle `CellData` and scalar `FieldData` entries.
"""
function write_vtkhdf_triangle_surface(filepath::AbstractString, points::Vector{NTuple{3, Float64}}, triangles::Vector{NTuple{3, Int}};
        cell_scalars::NamedTuple = NamedTuple(), field_data::NamedTuple = NamedTuple())
    n_points = length(points)
    n_tris = length(triangles)
    point_matrix = Matrix{Float64}(undef, 3, n_points)
    for (i, p) in enumerate(points)
        point_matrix[1, i] = p[1]; point_matrix[2, i] = p[2]; point_matrix[3, i] = p[3]
    end
    connectivity = Vector{Int64}(undef, 3 * n_tris)
    for (k, t) in enumerate(triangles)
        connectivity[3k - 2] = t[1] - 1; connectivity[3k - 1] = t[2] - 1; connectivity[3k] = t[3] - 1
    end
    HDF5.h5open(filepath, "w") do file
        root = HDF5.create_group(file, "VTKHDF")
        HDF5.attributes(root)["Version"] = Int64[2, 2]
        Typhoon.write_ascii_string_attr(root, "Type", "UnstructuredGrid")
        root["NumberOfPoints"] = Int64[n_points]
        root["NumberOfCells"] = Int64[n_tris]
        root["NumberOfConnectivityIds"] = Int64[3 * n_tris]
        root["Points"] = point_matrix
        root["Types"] = fill(UInt8(5), n_tris)
        root["Connectivity"] = connectivity
        root["Offsets"] = Int64[3 * k for k in 0:n_tris]
        cell_group = HDF5.create_group(root, "CellData")
        for (name, values) in pairs(cell_scalars)
            cell_group[String(name)] = values
        end
        field_group = HDF5.create_group(root, "FieldData")
        for (name, value) in pairs(field_data)
            field_group[String(name)] = Float64[value]
        end
    end
    return String(filepath)
end

"""
    write_vtkhdf_series(series_path, entries)

Write a ParaView `.series` JSON index listing `(file_name, time)` entries so a
numbered VTKHDF sequence loads as one time-dependent dataset.
"""
function write_vtkhdf_series(series_path::AbstractString, entries::Vector{Tuple{String, Float64}})
    open(series_path, "w") do io
        println(io, "{\n  \"file-series-version\" : \"1.0\",\n  \"files\" : [")
        for (k, (name, time_value)) in enumerate(entries)
            @printf(io, "    { \"name\" : \"%s\", \"time\" : %.9g }%s\n", name, time_value, k < length(entries) ? "," : "")
        end
        println(io, "  ]\n}")
    end
    return String(series_path)
end

"""
    write_turbine_vtkhdf_frame(dir, frame_idx, active, state, eos, grads, sdf, domain; kwargs...) -> (volume_file, surface_file)

Export one turbine frame for offline visualization: the full clipped Voronoi
polyhedral mesh with flow fields (`write_vtkhdf_polyhedra` plus vorticity,
Q-criterion, rotor-frame velocity, cell size and rotating-zone flag) and the
rotor surface placed at the current azimuth and axial position. Both carry
`Time`, `rotor_x`, `azimuth` and `body_velocity_x` as field data.
"""
function write_turbine_vtkhdf_frame(dir::AbstractString, frame_idx::Int, active, state::EulerState, eos::IdealGasEOS,
        grads::PrimitiveGradients, prim::PrimitiveState, sdf::AbstractFluidSDF, domain::AbstractDomain;
        t::Float64, rotor_x::Float64, azimuth::Float64, body_velocity_x::Float64,
        r_rigid::Float64, a_rigid::Float64, rotor_surface_body)
    n = length(active.gen_x)
    h_max_cur = Float64(maximum(active.cell_h)); h_min_cur = Float64(minimum(active.cell_h))
    ws = PolyhedronWorkspace(BACKEND, n; max_planes = 64, max_vertices = 192)
    metrics = PolyhedronMetrics(BACKEND, n; max_planes = 64)
    status = zeros_device(BACKEND, Int32, n)
    build_voronoi_cells!(ws, metrics, status, active.gen_x, active.gen_y, active.gen_z, domain;
        sdf = sdf, mirror_band = min(3.5 * h_max_cur, 5.0 * h_min_cur),
        ambient_x = active.amb_x, ambient_y = active.amb_y, ambient_z = active.amb_z,
        init_radius = max(12.0 * h_max_cur, 1.0))
    Typhoon.check_voronoi_status_codes(status, "Turbine VTKHDF snapshot build")

    g = map(to_host, (grads.du_dx, grads.du_dy, grads.du_dz, grads.dv_dx, grads.dv_dy, grads.dv_dz, grads.dw_dx, grads.dw_dy, grads.dw_dz))
    du_dx, du_dy, du_dz, dv_dx, dv_dy, dv_dz, dw_dx, dw_dy, dw_dz = g
    vorticity = Matrix{Float64}(undef, 3, n)
    vorticity_magnitude = Vector{Float64}(undef, n)
    q_criterion = Vector{Float64}(undef, n)
    u_h = to_host(prim.u); v_h = to_host(prim.v); w_h = to_host(prim.w)
    velocity_rotor_frame = Matrix{Float64}(undef, 3, n)
    gx_h = to_host(active.gen_x); gy_h = to_host(active.gen_y); gz_h = to_host(active.gen_z)
    rotating_zone = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        wx = dw_dy[i] - dv_dz[i]; wy = du_dz[i] - dw_dx[i]; wz = dv_dx[i] - du_dy[i]
        vorticity[1, i] = wx; vorticity[2, i] = wy; vorticity[3, i] = wz
        vorticity_magnitude[i] = sqrt(wx * wx + wy * wy + wz * wz)
        q_criterion[i] = -0.5 * (du_dx[i]^2 + dv_dy[i]^2 + dw_dz[i]^2 +
            2.0 * (du_dy[i] * dv_dx[i] + du_dz[i] * dw_dx[i] + dv_dz[i] * dw_dy[i]))
        velocity_rotor_frame[1, i] = u_h[i] - body_velocity_x
        velocity_rotor_frame[2, i] = v_h[i]
        velocity_rotor_frame[3, i] = w_h[i]
        radial = hypot(gy_h[i], gz_h[i])
        rotating_zone[i] = (radial < r_rigid && abs(gx_h[i] - rotor_x) < a_rigid) ? 1.0 : 0.0
    end

    stem = @sprintf("frame_%04d", frame_idx)
    volume_file = joinpath(dir, "volume", stem * ".vtkhdf")
    write_vtkhdf_polyhedra(volume_file, ws, metrics, active.gen_x, active.gen_y, active.gen_z, state, eos;
        time = t,
        extra_cell_scalars = (
            vorticity = vorticity, vorticity_magnitude = vorticity_magnitude, q_criterion = q_criterion,
            velocity_rotor_frame = velocity_rotor_frame, cell_h = to_host(active.cell_h), rotating_zone = rotating_zone,
        ))
    HDF5.h5open(volume_file, "r+") do file
        field_group = file["VTKHDF/FieldData"]
        field_group["rotor_x"] = Float64[rotor_x]
        field_group["azimuth"] = Float64[azimuth]
        field_group["body_velocity_x"] = Float64[body_velocity_x]
    end

    body_points, triangles, part_ids = rotor_surface_body
    ca, sa = cos(azimuth), sin(azimuth)
    placed_points = [(p[1] + rotor_x, ca * p[2] - sa * p[3], sa * p[2] + ca * p[3]) for p in body_points]
    surface_file = joinpath(dir, "rotor", stem * ".vtkhdf")
    mkpath(dirname(surface_file))
    write_vtkhdf_triangle_surface(surface_file, placed_points, triangles;
        cell_scalars = (part = part_ids,),
        field_data = (Time = t, rotor_x = rotor_x, azimuth = azimuth, body_velocity_x = body_velocity_x))
    return volume_file, surface_file
end

"""
    render_turbine_frame!(img, s)

Compose one 1280x860 frame from snapshot `s`: (top) meridional `z = 0` slice of
the whole grown 3D Voronoi domain in the rotor-following frame, colored by
out-of-plane vorticity; (bottom left) rotor-plane slice showing the rigidly
spinning cells; (bottom middle) 3D view of the tip-vortex helices;
(bottom right) explanation, live statistics and the cell-count history.
"""
function render_turbine_frame!(img::Matrix{UInt8}, s::NamedTuple)
    W, H = size(img)
    fill!(img, PAL_BACKGROUND)
    fill_rect!(img, 1, 1, W, 46, PAL_BAR)
    draw_text!(img, 18, 10, "typhoon: 3D wind turbine in a uniform stream, no outer box, mesh grown by the rotor", PAL_TEXT; scale = 2)
    draw_text!(img, 18, 32,
        @sprintf("t=%5.2f   rev=%4.2f   U_inf=%.2f   TSR=%.1f   Ma_tip=%.2f   Re_D=%.0f   N_cells=%d   spawned=%d   removed=%d",
            s.t, s.revs, s.u_inf, s.tsr, s.ma_tip, s.re_d, s.n_cells, s.spawned, s.removed),
        PAL_SUBTEXT; scale = 1)

    buckets = s.buckets
    xr = s.rotor_x
    sdf = s.sdf

    mx0, my0, mw, mh = 20, 54, 1240, 470
    u0, u1 = -1.7, 6.3
    v_half = 0.5 * (u1 - u0) * mh / mw
    t_slice = @elapsed render_voronoi_slice!(img, mx0, my0, mw, mh, u0, u1, -v_half, v_half,
        (uu, vv) -> (xr + uu, vv, 0.0), buckets, s.vort_z, s.cell_h, sdf;
        field_scale = s.vort_scale, min_edge_px = 3.5)
    draw_rect!(img, mx0, my0, mx0 + mw + 1, my0 + mh + 1, PAL_FRAME)
    draw_text!(img, mx0 + 10, my0 + 8, "Meridional slice through the rotor axis (rotor frame): Voronoi cells colored by vorticity, blue = open frontier, black = no mesh", PAL_TEXT)
    for vv in (-1.2, 0.0, 1.2)
        py = my0 + round(Int, (v_half - vv) / (2.0 * v_half) * mh)
        draw_text!(img, mx0 + 12, py - 3, "U >", PAL_SUBTEXT)
    end

    rx0, ry0, rw, rh = 20, 536, 300, 300
    rhalf = 1.25
    t_slice += @elapsed render_voronoi_slice!(img, rx0, ry0, rw, rh, -rhalf, rhalf, -rhalf, rhalf,
        (uu, vv) -> (xr + 0.0, uu, vv), buckets, s.vort_x, s.cell_h, sdf;
        field_scale = s.vort_scale, min_edge_px = 0.0)
    draw_rect!(img, rx0, ry0, rx0 + rw + 1, ry0 + rh + 1, PAL_FRAME)
    draw_text!(img, rx0 + 6, ry0 + 6, "Rotor plane: cells spin with the blades", PAL_TEXT)

    cx0, cy0, cw, ch = 334, 536, 520, 300
    t_cloud = @elapsed render_vortex_cloud!(img, cx0, cy0, cw, ch, s.gx, s.gy, s.gz, s.cell_h, s.vort_mag,
        s.vort_threshold, s.solid_points,
        (yaw = deg2rad(38.0), elev = deg2rad(18.0), center = (xr + 2.0, 0.0, 0.0), dist = 7.5, focal = 520.0))
    draw_rect!(img, cx0, cy0, cx0 + cw + 1, cy0 + ch + 1, PAL_FRAME)
    draw_text!(img, cx0 + 6, cy0 + 6, "3D view: high-vorticity cells = helical tip vortices", PAL_TEXT)

    tx = 868
    lines = (
        ("How the mesh is built", PAL_GOLD),
        ("- starts as a thin disk of cells around the rotor", PAL_SUBTEXT),
        ("- cells in the rotor disk spin with the blades", PAL_SUBTEXT),
        ("- other cells ride with the fluid (quasi-Lagrangian)", PAL_SUBTEXT),
        ("- new cells spawn wherever the flow is disturbed,", PAL_SUBTEXT),
        ("  and are removed once it is quiet again", PAL_SUBTEXT),
        ("- so the wake mesh is laid down by the blades", PAL_SUBTEXT),
        (@sprintf("IMEX CFL_a=%.1f  AMG it (GCL=%d, IMEX=%d)", s.cfl_a, s.gcl_it, s.imex_it), PAL_CYAN),
        (@sprintf("max GCL residual %.1e", s.max_gcl), PAL_CYAN),
    )
    for (k, (txt, col)) in enumerate(lines)
        draw_text!(img, tx, 540 + 16 * (k - 1), txt, col)
    end
    gx0, gy0, gw, gh = tx, 700, 390, 136
    draw_rect!(img, gx0, gy0, gx0 + gw, gy0 + gh, PAL_FRAME)
    draw_text!(img, gx0 + 6, gy0 - 10, "active 3D cells vs time", PAL_TEXT)
    n_max = max(maximum(s.n_hist), 1)
    mag = 10.0^floor(log10(n_max))
    n_axis = mag * ceil(n_max / mag)
    draw_text!(img, gx0 + 6, gy0 + 6, @sprintf("%d", round(Int, n_axis)), PAL_SUBTEXT)
    draw_text!(img, gx0 + 6, gy0 + gh - 12, "0", PAL_SUBTEXT)
    draw_text!(img, gx0 + gw - 48, gy0 + gh - 12, @sprintf("t=%.0f", s.t_end), PAL_SUBTEXT)
    prev = nothing
    for k in eachindex(s.n_hist)
        px = gx0 + 2 + round(Int, s.t_hist[k] / s.t_end * (gw - 4))
        py = gy0 + gh - 2 - round(Int, s.n_hist[k] / n_axis * (gh - 4))
        prev !== nothing && draw_line!(img, prev[1], prev[2], px, py, PAL_GREEN)
        prev = (px, py)
    end
    get(ENV, "TURBINE_PROFILE", "0") == "1" && @printf("[render] slices=%.2fs cloud=%.2fs\n", t_slice, t_cloud)
    draw_text!(img, 18, H - 14, "Lab frame: the rotor advances at U through still gas; shown in the rotor frame, which is the same flow as a turbine in a uniform stream U.", PAL_SUBTEXT)
    return img
end

smoothstep01(x::Float64) = (t = clamp(x, 0.0, 1.0); t * t * (3.0 - 2.0 * t))

"""
    run_wind_turbine_showcase()

3D three-blade horizontal-axis rotor advancing at uniform speed along its axis
through quiescent gas (lab frame; equivalent to a turbine in a uniform stream),
on the self-growing zero-outer-box active set with the face-blended IMEX
solver. Writes a GIF (and keeps frames for MP4). Environment knobs:
`TURBINE_T_END`, `TURBINE_MAX_STEPS`, `TURBINE_OUT`, `TURBINE_H0`, `TURBINE_HMAX`,
`TURBINE_GROWTH`, `TURBINE_FPS`, `TURBINE_SENSOR_LREF` (vorticity-sensor length scale,
default the blade chord so that only wake-strength vorticity grows the mesh), and
`TURBINE_VTKHDF_EVERY` (write every N-th video frame as VTKHDF into
`<TURBINE_OUT>_vtkhdf/`: polyhedral volume mesh with flow fields in `volume/`,
the rotor surface in `rotor/`, ParaView `.vtkhdf.series` indices and
`run_info.json`; default 0 = off).
"""
function run_wind_turbine_showcase()
    out_stem = get(ENV, "TURBINE_OUT", "docs/media/wind_turbine_3d")
    mkpath(dirname(out_stem))
    domain = unbounded_domain()
    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 2.0e-4, Pr = 0.72)
    rho_inf = 1.0
    geom = TurbineGeometry()
    omega_max = 1.0
    tip_speed = omega_max * geom.tip_radius
    tip_speed_ratio = 4.0
    u_inf = tip_speed / tip_speed_ratio
    ma_tip_target = 0.30
    c_inf = sqrt(tip_speed^2 + u_inf^2) / ma_tip_target
    p_inf = rho_inf * c_inf^2 / eos.gamma
    t_ramp = 1.5
    rotor_diameter = 2.0 * geom.tip_radius

    h0 = parse(Float64, get(ENV, "TURBINE_H0", "0.025"))
    h_max = parse(Float64, get(ENV, "TURBINE_HMAX", "0.06"))
    growth = parse(Float64, get(ENV, "TURBINE_GROWTH", "0.10"))
    r_rigid = parse(Float64, get(ENV, "TURBINE_R_RIGID", "1.25"))
    r_free = parse(Float64, get(ENV, "TURBINE_R_FREE", string(r_rigid)))
    a_rigid = parse(Float64, get(ENV, "TURBINE_A_RIGID", "0.10"))
    a_free = parse(Float64, get(ENV, "TURBINE_A_FREE", string(a_rigid)))

    cfg = ActiveSetConfig(
        h0 = h0,
        growth_rate = growth,
        h_max = h_max,
        collar_layers = parse(Int, get(ENV, "TURBINE_COLLAR_LAYERS", "12")),
        guard_hops = 2,
        prune_deadband_hops = 2,
        eps_grow = parse(Float64, get(ENV, "TURBINE_EPS_GROW", "0.03")),
        eps_prune = parse(Float64, get(ENV, "TURBINE_EPS_PRUNE", "0.01")),
        prune_hyst_steps = 4,
        far_coarsen_factor = 0.52,
        max_wake_distance = 7.0,
        lloyd_sweeps = 2,
    )
    sensor_length = parse(Float64, get(ENV, "TURBINE_SENSOR_LREF", string(2.0 * geom.chord_half_width)))
    ref = ActiveSetReference(rho_inf, 0.0, 0.0, 0.0, p_inf, eos; L_ref = sensor_length, U_ref = tip_speed)

    rotor_x = 0.0
    azimuth = 0.0
    sdf0 = build_turbine_sdf(geom, azimuth, rotor_x)
    q_check = blade_orientation_quat(0.0, geom.pitch)
    span_dir = quat_rotate_vec(q_check, 1.0, 0.0, 0.0)
    chord_dir = quat_rotate_vec(q_check, 0.0, 1.0, 0.0)
    @assert isapprox(span_dir[2], 1.0; atol = 1e-12)
    @assert isapprox(chord_dir[3], cos(geom.pitch); atol = 1e-12) && isapprox(chord_dir[1], -sin(geom.pitch); atol = 1e-12)

    sx, sy, sz, sh = build_turbine_starter_cloud(sdf0, rotor_x;
        h0 = h0, growth_rate = growth, h_max = h_max, radial_extent = 1.45, axial_extent = 0.36)
    active = Typhoon._finalize_bootstrap_active_set(BACKEND, sx, sy, sz, sh, domain, sdf0, cfg)
    n0 = length(active)
    state = EulerState(BACKEND, n0)
    initialize_uniform_state!(state, eos, rho_inf, 0.0, 0.0, 0.0, p_inf)
    re_d = rho_inf * u_inf * rotor_diameter / eos.mu
    @printf("[Turbine Init] N=%d (from %d candidates) | N_amb=%d | U_inf=%.3f | tip speed=%.3f | c=%.3f | Ma_inf=%.3f | Ma_tip=%.2f | Re_D=%.0f\n",
        n0, length(sx), length(active.amb_x), u_inf, tip_speed, c_inf, u_inf / c_inf, ma_tip_target, re_d)
    flush(stdout)

    solid_points_body = sample_solid_surface(build_turbine_sdf(geom, 0.0, 0.0), 0.0, geom.tip_radius + 0.03, 0.012)

    t_end = parse(Float64, get(ENV, "TURBINE_T_END", "30.0"))
    max_steps = parse(Int, get(ENV, "TURBINE_MAX_STEPS", "100000"))
    adapt_every = parse(Int, get(ENV, "TURBINE_ADAPT_EVERY", "4"))
    fps = parse(Int, get(ENV, "TURBINE_FPS", "20"))
    video_seconds = parse(Float64, get(ENV, "TURBINE_VIDEO_SECONDS", "15.0"))
    frame_dt = t_end / (fps * video_seconds)
    prune_after_t = t_ramp
    pal = build_turbine_palette()
    n_frames_written = 0
    img = zeros(UInt8, 1280, 860)
    t_hist = Float64[]
    n_hist = Int[]

    imex_ws = IMEXWorkspace(BACKEND, n0, max(16 * n0, 1))
    prim = PrimitiveState(BACKEND, n0)
    conserved_to_primitive!(prim, state, eos)
    lloyd_dx = zeros_device(BACKEND, Float64, n0)
    lloyd_dy = zeros_device(BACKEND, Float64, n0)
    lloyd_dz = zeros_device(BACKEND, Float64, n0)
    vol_start_cached = nothing
    dt = 2.0e-3
    t_cur = 0.0
    t_next_frame = 0.0
    step_idx = 0
    cum_spawned = 0
    cum_removed = 0
    max_gcl_all = 0.0
    t_wall0 = time()
    t_geom = 0.0; t_imex = 0.0; t_adapt = 0.0; t_render = 0.0
    last_cfl_a = 0.0; last_gcl_it = 0; last_imex_it = 0
    gif_frames = Matrix{UInt8}[]
    vtkhdf_every = parse(Int, get(ENV, "TURBINE_VTKHDF_EVERY", "0"))
    vtkhdf_dir = out_stem * "_vtkhdf"
    volume_series = Tuple{String, Float64}[]
    rotor_series = Tuple{String, Float64}[]
    rotor_surface_body = build_rotor_surface_body(geom)
    if vtkhdf_every > 0
        mkpath(joinpath(vtkhdf_dir, "volume"))
        mkpath(joinpath(vtkhdf_dir, "rotor"))
        open(joinpath(vtkhdf_dir, "run_info.json"), "w") do io
            @printf(io, "{\n  \"case\" : \"typhoon 3D wind turbine, lab frame: rotor translates at -U along x through still gas\",\n")
            @printf(io, "  \"rotor_radius\" : %.6g, \"hub_radius\" : %.6g, \"n_blades\" : %d, \"blade_pitch_rad\" : %.6g,\n", geom.tip_radius, geom.hub_radius, geom.n_blades, geom.pitch)
            @printf(io, "  \"u_inf\" : %.6g, \"omega\" : %.6g, \"tip_speed_ratio\" : %.6g, \"ramp_time\" : %.6g,\n", u_inf, omega_max, tip_speed_ratio, t_ramp)
            @printf(io, "  \"rho_inf\" : %.6g, \"p_inf\" : %.6g, \"c_inf\" : %.6g, \"mu\" : %.6g, \"gamma\" : %.6g, \"Re_D\" : %.6g,\n", rho_inf, p_inf, c_inf, eos.mu, eos.gamma, re_d)
            @printf(io, "  \"h0\" : %.6g, \"h_max\" : %.6g, \"rotating_zone_radius\" : %.6g, \"rotating_zone_half_thickness\" : %.6g,\n", h0, h_max, r_rigid, a_rigid)
            @printf(io, "  \"frame_dt\" : %.9g, \"vtkhdf_every_frames\" : %d, \"t_end\" : %.6g,\n", frame_dt, vtkhdf_every, t_end)
            @printf(io, "  \"notes\" : \"velocity is lab frame; velocity_rotor_frame = velocity - (body_velocity_x, 0, 0); rotor centre is (rotor_x, 0, 0), rotation about +x by azimuth\"\n}\n")
        end
    end
    stop_file = out_stem * ".stop"
    isfile(stop_file) && rm(stop_file)

    try
    while t_cur < t_end - 1.0e-9 && step_idx < max_steps
        if isfile(stop_file)
            @printf("[Turbine] stop file found at step %d t=%.3f, finishing early\n", step_idx, t_cur)
            break
        end
        step_idx += 1
        dt = min(dt, t_end - t_cur)
        ramp_mid = smoothstep01((t_cur + 0.5 * dt) / t_ramp)
        omega_mid = omega_max * ramp_mid
        body_u_mid = -u_inf * ramp_mid
        azimuth_end = azimuth + omega_mid * dt
        rotor_x_end = rotor_x + body_u_mid * dt
        sdf_start = build_turbine_sdf(geom, azimuth, rotor_x)
        sdf_mid = build_turbine_sdf(geom, azimuth + 0.5 * omega_mid * dt, rotor_x + 0.5 * body_u_mid * dt)
        sdf_end = build_turbine_sdf(geom, azimuth_end, rotor_x_end)

        nc = length(active)
        vel_x = zeros_device(BACKEND, Float64, nc)
        vel_y = zeros_device(BACKEND, Float64, nc)
        vel_z = zeros_device(BACKEND, Float64, nc)
        compute_turbine_mesh_velocity_kernel!(BACKEND)(
            vel_x, vel_y, vel_z, active.gen_x, active.gen_y, active.gen_z,
            prim.u, prim.v, prim.w, lloyd_dx, lloyd_dy, lloyd_dz, active.cell_h,
            rotor_x, omega_mid, dt, r_rigid, r_free, a_rigid, a_free, 0.15;
            ndrange = nc,
        )

        tg0 = time()
        h_max_cur = Float64(maximum(active.cell_h))
        h_min_cur = Float64(minimum(active.cell_h))
        step_geom = try
            build_moving_voronoi_step(
                active.gen_x, active.gen_y, active.gen_z, vel_x, vel_y, vel_z, dt, domain;
                sdf_start = sdf_start, sdf_mid = sdf_mid, sdf_end = sdf_end,
                wall_margin = 0.30 * h0,
                mirror_band = min(3.5 * h_max_cur, 5.0 * h_min_cur),
                ambient_x = active.amb_x, ambient_y = active.amb_y, ambient_z = active.amb_z,
                init_radius = max(12.0 * h_max_cur, 1.0),
                vol_start_cached = vol_start_cached,
                compute_topology_stats = false,
                pcg_rtol = 1.0e-12, pcg_max_iters = 100,
                preconditioner = :amg,
            )
        catch err
            if err isa VoronoiCellCapacityError
                dump_path = out_stem * "_overflow.jls"
                serialize(dump_path, (
                    gen_x = to_host(active.gen_x), gen_y = to_host(active.gen_y), gen_z = to_host(active.gen_z),
                    cell_h = to_host(active.cell_h), vel_x = to_host(vel_x), vel_y = to_host(vel_y), vel_z = to_host(vel_z),
                    amb_x = to_host(active.amb_x), amb_y = to_host(active.amb_y), amb_z = to_host(active.amb_z),
                    azimuth = azimuth, rotor_x = rotor_x, omega = omega_mid, body_u = body_u_mid, dt = dt,
                    h0 = h0, step_idx = step_idx, t = t_cur, start_was_cached = vol_start_cached !== nothing,
                ))
                @printf("[Turbine] clipper capacity overflow at step %d t=%.3f; generator cloud dumped to %s\n", step_idx, t_cur, dump_path)
            end
            rethrow()
        end
        gcl = compute_gcl_residuals(step_geom)
        max_gcl_all = max(max_gcl_all, gcl.max_abs)
        t_geom += time() - tg0

        ti0 = time()
        wall_bc = RigidBodyWallBC(
            NoSlipAdiabaticWallBC(),
            rotor_x + 0.5 * body_u_mid * dt, 0.0, 0.0,
            body_u_mid, 0.0, 0.0,
            omega_mid, 0.0, 0.0,
        )
        fv_cfg = ExplicitFVConfig(
            eos = eos,
            limiter = BarthJespersenLimiter(),
            open_bc = UniformOpenBC(rho_inf, 0.0, 0.0, 0.0, p_inf),
            wall_bc = wall_bc,
            turbulence = NoTurbulenceModel(),
        )
        imex_cfg = IMEXConfig(
            fv_cfg;
            sigma_p_lo = 0.50, sigma_p_hi = 1.00,
            pcg_rtol = 1.0e-9, pcg_atol = 1.0e-13, pcg_max_iters = 100,
            cfl_conv = 0.34, cfl_exp = 0.42,
            preconditioner = :amg,
        )
        nf = Int(step_geom.graph_mid.n_faces)
        Typhoon.ensure_imex_workspace!(imex_ws, nc, nf)
        state_next = EulerState(BACKEND, nc)
        res_imex = advance_imex_rk2!(state_next, state, step_geom, imex_cfg; workspace = imex_ws, t = t_cur)
        dt_next = compute_imex_dt(state_next, step_geom, imex_cfg; workspace = imex_ws, t = t_cur + dt, dt_max = 0.02)
        t_imex += time() - ti0
        last_cfl_a = res_imex.max_cfl_a
        last_gcl_it = Int(step_geom.pcg_result.iterations)
        last_imex_it = Int(res_imex.total_pcg_iters)

        copyto!(active.gen_x, step_geom.gen_x_end)
        copyto!(active.gen_y, step_geom.gen_y_end)
        copyto!(active.gen_z, step_geom.gen_z_end)
        state = state_next
        azimuth = azimuth_end
        rotor_x = rotor_x_end
        t_cur += step_geom.dt
        dt = clamp(min(dt_next, 1.12 * dt), 2.0e-4, 0.02)

        adapted = step_idx % adapt_every == 0
        if adapted
            ta0 = time()
            state, astats = try
                adapt_active_set!(
                    active, state, eos, ref, domain, sdf_end, cfg;
                    step = step_geom,
                    enable_prune = t_cur > prune_after_t,
                )
            catch err
                if err isa VoronoiCellCapacityError
                    dump_path = out_stem * "_adapt_overflow.jls"
                    serialize(dump_path, (
                        gen_x = to_host(active.gen_x), gen_y = to_host(active.gen_y), gen_z = to_host(active.gen_z),
                        cell_h = to_host(active.cell_h),
                        amb_x = to_host(active.amb_x), amb_y = to_host(active.amb_y), amb_z = to_host(active.amb_z),
                        azimuth = azimuth, rotor_x = rotor_x, h0 = h0, step_idx = step_idx, t = t_cur,
                        pre_adapt_gen_x = to_host(step_geom.gen_x_end), pre_adapt_gen_y = to_host(step_geom.gen_y_end),
                        pre_adapt_gen_z = to_host(step_geom.gen_z_end),
                    ))
                    @printf("[Turbine] clipper capacity overflow inside adapt at step %d t=%.3f; mid-adapt cloud dumped to %s\n", step_idx, t_cur, dump_path)
                end
                rethrow()
            end
            cum_spawned += Int(astats.n_spawned) + Int(astats.n_refined)
            cum_removed += Int(astats.n_pruned) + Int(astats.n_slivers_merged)
            t_adapt += time() - ta0
        end

        n_new = length(active)
        if !adapted && n_new == nc
            vol_start_cached = step_geom.vol_end
            lloyd_dx .= step_geom.centroid_x_mid .- step_geom.gen_x_mid
            lloyd_dy .= step_geom.centroid_y_mid .- step_geom.gen_y_mid
            lloyd_dz .= step_geom.centroid_z_mid .- step_geom.gen_z_mid
        else
            vol_start_cached = nothing
            lloyd_dx = zeros_device(BACKEND, Float64, n_new)
            lloyd_dy = zeros_device(BACKEND, Float64, n_new)
            lloyd_dz = zeros_device(BACKEND, Float64, n_new)
        end
        length(prim.u) != n_new && (prim = PrimitiveState(BACKEND, n_new))
        conserved_to_primitive!(prim, state, eos)

        if !isfinite(sum(state.rho))
            @printf("[Turbine] non-finite density at step %d t=%.3f, stopping\n", step_idx, t_cur)
            break
        end

        if t_cur >= t_next_frame - 1.0e-9 || t_cur >= t_end - 1.0e-9
            tr0 = time()
            grads, graph, gxm, gym, gzm, cxm, cym, czm, fdist = if n_new == nc
                (imex_ws.fv_ws.grads, step_geom.graph_mid, step_geom.gen_x_mid, step_geom.gen_y_mid, step_geom.gen_z_mid,
                 step_geom.centroid_x_mid, step_geom.centroid_y_mid, step_geom.centroid_z_mid, step_geom.face_dist)
            else
                st = build_active_static_step(active, dt, domain; sdf = sdf_end)
                (PrimitiveGradients(BACKEND, n_new), st.graph_mid, st.gen_x_mid, st.gen_y_mid, st.gen_z_mid,
                 st.centroid_x_mid, st.centroid_y_mid, st.centroid_z_mid, st.face_dist)
            end
            compute_wlsq_gradients!(grads, prim, graph, gxm, gym, gzm, cxm, cym, czm, fdist)
            synchronize_backend(BACKEND)
            wx = to_host(grads.dw_dy) .- to_host(grads.dv_dz)
            wy = to_host(grads.du_dz) .- to_host(grads.dw_dx)
            wz = to_host(grads.dv_dx) .- to_host(grads.du_dy)
            gx_h = to_host(active.gen_x); gy_h = to_host(active.gen_y); gz_h = to_host(active.gen_z)
            ch_h = to_host(active.cell_h)
            ca, sa = cos(azimuth), sin(azimuth)
            solid_pts = [(p[1] + rotor_x, ca * p[2] - sa * p[3], sa * p[2] + ca * p[3]) for p in solid_points_body]
            push!(t_hist, t_cur)
            push!(n_hist, n_new)
            snapshot = (
                t = t_cur, t_end = t_end, revs = azimuth / (2.0 * pi),
                u_inf = u_inf, tsr = tip_speed_ratio, ma_tip = ma_tip_target, re_d = re_d,
                n_cells = n_new, spawned = cum_spawned, removed = cum_removed,
                buckets = PointBuckets3D(gx_h, gy_h, gz_h, to_host(active.amb_x), to_host(active.amb_y), to_host(active.amb_z), 0.05),
                gx = gx_h, gy = gy_h, gz = gz_h, cell_h = ch_h,
                vort_x = wx, vort_z = wz, vort_mag = sqrt.(wx .^ 2 .+ wy .^ 2 .+ wz .^ 2),
                vort_scale = 1.2 * tip_speed / (2.0 * geom.chord_half_width) * 0.25,
                vort_threshold = 1.6,
                solid_points = solid_pts,
                sdf = sdf_end, rotor_x = rotor_x,
                n_hist = n_hist, t_hist = t_hist,
                cfl_a = last_cfl_a, gcl_it = last_gcl_it, imex_it = last_imex_it, max_gcl = max_gcl_all,
            )
            get(ENV, "TURBINE_PROFILE", "0") == "1" && @printf("[render] prep=%.2fs (static step=%s)\n", time() - tr0, n_new != nc)
            render_turbine_frame!(img, snapshot)
            push!(gif_frames, copy(img))
            if vtkhdf_every > 0 && n_frames_written % vtkhdf_every == 0
                tv0 = time()
                body_velocity_x = -u_inf * smoothstep01(t_cur / t_ramp)
                volume_file, surface_file = write_turbine_vtkhdf_frame(vtkhdf_dir, n_frames_written, active, state, eos, grads, prim, sdf_end, domain;
                    t = t_cur, rotor_x = rotor_x, azimuth = azimuth, body_velocity_x = body_velocity_x,
                    r_rigid = r_rigid, a_rigid = a_rigid, rotor_surface_body = rotor_surface_body)
                push!(volume_series, (joinpath("volume", basename(volume_file)), t_cur))
                push!(rotor_series, (joinpath("rotor", basename(surface_file)), t_cur))
                write_vtkhdf_series(joinpath(vtkhdf_dir, "turbine_volume.vtkhdf.series"), volume_series)
                write_vtkhdf_series(joinpath(vtkhdf_dir, "turbine_rotor.vtkhdf.series"), rotor_series)
                get(ENV, "TURBINE_PROFILE", "0") == "1" && @printf("[vtkhdf] frame %d written in %.2fs\n", n_frames_written, time() - tv0)
            end
            n_frames_written += 1
            n_frames_written % 10 == 1 && write_gif_animation(out_stem * "_preview.gif", [img], pal; delay_cs = 100)
            while t_next_frame <= t_cur + 1.0e-9
                t_next_frame += frame_dt
            end
            t_render += time() - tr0
        end

        if step_idx % 25 == 0 || step_idx == 1
            face_offsets = step_geom.graph_mid.cell_face_offsets
            max_faces_per_cell = Int(maximum(view(face_offsets, 2:(nc + 1)) .- view(face_offsets, 1:nc)))
            @printf("[Step %5d] t=%6.3f dt=%.2e rev=%.2f x_rotor=%6.2f | N=%7d amb=%6d maxF=%2d | CFL_a=%5.1f | it(GCL=%2d IMEX=%3d) | GCL=%.1e | sp=%d rm=%d | frames=%d | wall=%.0fs (g=%.0f i=%.0f a=%.0f r=%.0f)\n",
                step_idx, t_cur, step_geom.dt, azimuth / (2.0 * pi), rotor_x, n_new, length(active.amb_x), max_faces_per_cell,
                last_cfl_a, last_gcl_it, last_imex_it, max_gcl_all, cum_spawned, cum_removed, n_frames_written,
                time() - t_wall0, t_geom, t_imex, t_adapt, t_render)
            flush(stdout)
        end
    end
    finally
        isempty(gif_frames) || write_gif_animation(out_stem * ".gif", gif_frames, pal; delay_cs = round(Int, 100 / fps))
    end
    gif_path = out_stem * ".gif"
    @printf("[Turbine Done] %d frames -> %s | final N=%d | t=%.2f | wall=%.0fs\n",
        length(gif_frames), gif_path, length(active), t_cur, time() - t_wall0)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_wind_turbine_showcase()
end
