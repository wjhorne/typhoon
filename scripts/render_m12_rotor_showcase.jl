using CUDA
using KernelAbstractions
using LinearAlgebra
using Printf
using Typhoon

CUDA.functional() || error("M12 spinning rotor showcase requires a functional CUDA GPU.")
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

function build_rotor_palette()
    pal = zeros(UInt8, 256 * 3)
    set_c(idx, r, g, b) = (pal[3 * idx + 1] = UInt8(r); pal[3 * idx + 2] = UInt8(g); pal[3 * idx + 3] = UInt8(b))
    set_c(0, 8, 11, 18)
    set_c(1, 18, 24, 34)
    set_c(2, 42, 52, 70)
    set_c(3, 236, 242, 250)
    set_c(4, 148, 166, 194)
    set_c(5, 76, 86, 104)
    set_c(6, 252, 206, 86)
    set_c(7, 94, 224, 168)
    set_c(8, 108, 198, 255)
    set_c(9, 255, 255, 255)
    set_c(10, 44, 64, 92)
    set_c(11, 186, 204, 226)

    vort_stops = [
        (0.00, 232, 252, 255),
        (0.16, 56, 212, 248),
        (0.34, 18, 86, 168),
        (0.50, 12, 16, 26),
        (0.66, 166, 30, 46),
        (0.84, 248, 126, 36),
        (1.00, 255, 246, 182),
    ]
    for i in 0:115
        t = i / 115.0
        k = 1
        while k < length(vort_stops) - 1 && t > vort_stops[k + 1][1]; k += 1; end
        t0, r0, g0, b0 = vort_stops[k]; t1, r1, g1, b1 = vort_stops[k + 1]
        s = clamp((t - t0) / max(t1 - t0, 1.0e-9), 0.0, 1.0)
        set_c(16 + i, round(Int, r0 + s * (r1 - r0)), round(Int, g0 + s * (g1 - g0)), round(Int, b0 + s * (b1 - b0)))
    end

    speed_stops = [
        (0.00, 12, 16, 28),
        (0.20, 42, 26, 102),
        (0.42, 134, 38, 114),
        (0.64, 214, 78, 58),
        (0.84, 250, 166, 34),
        (1.00, 254, 248, 186),
    ]
    for i in 0:115
        t = i / 115.0
        k = 1
        while k < length(speed_stops) - 1 && t > speed_stops[k + 1][1]; k += 1; end
        t0, r0, g0, b0 = speed_stops[k]; t1, r1, g1, b1 = speed_stops[k + 1]
        s = clamp((t - t0) / max(t1 - t0, 1.0e-9), 0.0, 1.0)
        set_c(132 + i, round(Int, r0 + s * (r1 - r0)), round(Int, g0 + s * (g1 - g0)), round(Int, b0 + s * (b1 - b0)))
    end
    return pal
end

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

function build_rotor_sdf(theta::Float64)
    hub = CylinderObstacleSDF(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.075)
    r_b = 0.35
    hl = 0.155
    rad = 0.020
    pitch = 0.46
    a1 = theta
    a2 = theta + 2.0 * pi / 3.0
    a3 = theta + 4.0 * pi / 3.0
    b1 = RigidBodySDF(
        StadiumObstacleSDF(hl, rad),
        r_b * cos(a1), r_b * sin(a1), 0.0,
        quat_from_axis_angle(0.0, 0.0, 1.0, a1 + 0.5 * pi + pitch),
    )
    b2 = RigidBodySDF(
        StadiumObstacleSDF(hl, rad),
        r_b * cos(a2), r_b * sin(a2), 0.0,
        quat_from_axis_angle(0.0, 0.0, 1.0, a2 + 0.5 * pi + pitch),
    )
    b3 = RigidBodySDF(
        StadiumObstacleSDF(hl, rad),
        r_b * cos(a3), r_b * sin(a3), 0.0,
        quat_from_axis_angle(0.0, 0.0, 1.0, a3 + 0.5 * pi + pitch),
    )
    return CompositeSDF(hub, b1, b2, b3)
end

function build_polar_open_rotor_points(
    sdf::AbstractFluidSDF,
    z_mid::Float64;
    r_start::Float64 = 0.090,
    r_fine::Float64 = 0.56,
    r_max::Float64 = 1.70,
    h0::Float64 = 0.017,
    h_max::Float64 = 0.056,
    growth::Float64 = 1.045,
    min_wall_clear::Float64 = 0.50 * 0.017,
)
    gx = Float64[]
    gy = Float64[]
    gz = Float64[]
    ch = Float64[]
    r = r_start
    dr = h0
    ring_idx = 0
    while r <= r_max + 1.0e-9
        ring_idx += 1
        h_cur = r <= r_fine ? h0 : dr
        n_raw = max(12, round(Int, 2.0 * pi * r / h_cur))
        n_ring = 3 * max(4, round(Int, n_raw / 3))
        dphi = 2.0 * pi / n_ring
        phi0 = isodd(ring_idx) ? 0.0 : 0.5 * dphi
        for k in 0:(n_ring - 1)
            ang = phi0 + k * dphi
            x = r * cos(ang)
            y = r * sin(ang)
            phi_s, _, _, _ = eval_sdf(sdf, x, y, z_mid)
            if phi_s >= min_wall_clear
                push!(gx, x)
                push!(gy, y)
                push!(gz, z_mid)
                push!(ch, h_cur)
            end
        end
        if r >= r_fine
            dr = min(h_max, dr * growth)
        end
        r += dr
    end

    r_amb = r + 0.35 * dr
    n_amb = 3 * max(12, round(Int, 2.0 * pi * r_amb / (3.0 * dr)))
    amb_x = Float64[]
    amb_y = Float64[]
    amb_z = Float64[]
    for k in 0:(n_amb - 1)
        ang = 2.0 * pi * k / n_amb
        push!(amb_x, r_amb * cos(ang))
        push!(amb_y, r_amb * sin(ang))
        push!(amb_z, z_mid)
    end
    return gx, gy, gz, ch, amb_x, amb_y, amb_z
end

@kernel function compute_rotor_mesh_velocity_kernel!(
    vx,
    vy,
    vz,
    @Const(gx),
    @Const(gy),
    omega::Float64,
    dt::Float64,
    r_inner::Float64,
    r_outer::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        x = gx[i]
        y = gy[i]
        r = sqrt(x * x + y * y)
        t = clamp((r - r_inner) / (r_outer - r_inner), 0.0, 1.0)
        s = 1.0 - t * t * (3.0 - 2.0 * t)
        dtheta = s * omega * dt
        c_m1 = cos(dtheta) - 1.0
        s_th = sin(dtheta)
        inv_dt = 1.0 / dt
        vx[i] = (c_m1 * x - s_th * y) * inv_dt
        vy[i] = (s_th * x + c_m1 * y) * inv_dt
        vz[i] = 0.0
    end
end

function render_dual_rotor_frame!(
    img::Matrix{UInt8},
    cx::Vector{Float64},
    cy::Vector{Float64},
    cell_h::Vector{Float64},
    vort_z::Vector{Float64},
    speed_norm::Vector{Float64},
    amb_x::Vector{Float64},
    amb_y::Vector{Float64},
    sdf::AbstractFluidSDF,
    t::Float64,
    revs::Float64,
    n_cells::Int,
    cfl_a::Float64,
    gcl_it::Int,
    imex_it::Int,
    max_gcl::Float64,
    peak_speed::Float64,
    peak_vort::Float64;
    view_half::Float64 = 1.85,
)
    W, H = size(img)
    fill!(img, UInt8(0))
    fill_rect!(img, 1, 1, W, 56, UInt8(1))
    fill_rect!(img, 1, H - 54, W, H, UInt8(1))

    draw_text!(
        img, 18, 12,
        "typhoon M12: Open-Domain Spinning 3-Blade Rotor in Quiescent Air (Zero Outer Box)",
        UInt8(3); scale = 2,
    )
    draw_text!(
        img, 18, 36,
        @sprintf("t=%.2f  Rev=%.2f  N_active=%d  CFL_a=%.1f  AMG(GCL=%d,IMEX=%d)  maxGCL=%.1e",
            t, revs, n_cells, cfl_a, gcl_it, imex_it, max_gcl),
        UInt8(4); scale = 1,
    )

    p1x0, p1y0, p1x1, p1y1 = 22, 68, 594, 620
    p2x0, p2y0, p2x1, p2y1 = 644, 68, 1216, 620
    draw_rect!(img, p1x0, p1y0, p1x1, p1y1, UInt8(2))
    draw_rect!(img, p2x0, p2y0, p2x1, p2y1, UInt8(2))

    pw = p1x1 - p1x0 - 1
    ph = p1y1 - p1y0 - 1

    n_fluid = length(cx)
    n_amb = length(amb_x)
    n_tot = n_fluid + n_amb
    ax = Vector{Float64}(undef, n_tot)
    ay = Vector{Float64}(undef, n_tot)
    @inbounds for i in 1:n_fluid
        ax[i] = cx[i]
        ay[i] = cy[i]
    end
    @inbounds for i in 1:n_amb
        ax[n_fluid + i] = amb_x[i]
        ay[n_fluid + i] = amb_y[i]
    end

    wx0, wx1 = -view_half, view_half
    wy0, wy1 = -view_half, view_half
    cell_sz = 0.045
    xmin_g = min(wx0, minimum(ax)) - 0.05
    xmax_g = max(wx1, maximum(ax)) + 0.05
    ymin_g = min(wy0, minimum(ay)) - 0.05
    ymax_g = max(wy1, maximum(ay)) + 0.05
    gnx = max(1, ceil(Int, (xmax_g - xmin_g) / cell_sz))
    gny = max(1, ceil(Int, (ymax_g - ymin_g) / cell_sz))
    nbuck = gnx * gny

    counts = zeros(Int32, nbuck)
    bidx = Vector{Int32}(undef, n_tot)
    @inbounds for i in 1:n_tot
        ix = clamp(floor(Int, (ax[i] - xmin_g) / cell_sz) + 1, 1, gnx)
        iy = clamp(floor(Int, (ay[i] - ymin_g) / cell_sz) + 1, 1, gny)
        b = (iy - 1) * gnx + ix
        bidx[i] = Int32(b)
        counts[b] += Int32(1)
    end
    offsets = Vector{Int32}(undef, nbuck + 1)
    offsets[1] = Int32(1)
    @inbounds for b in 1:nbuck
        offsets[b + 1] = offsets[b] + counts[b]
    end
    cursor = copy(offsets)
    bucket_pts = Vector{Int32}(undef, n_tot)
    @inbounds for i in 1:n_tot
        b = Int(bidx[i])
        p = Int(cursor[b])
        bucket_pts[p] = Int32(i)
        cursor[b] = Int32(p + 1)
    end

    dx_px = (wx1 - wx0) / pw
    dy_px = (wy1 - wy0) / ph
    rim_tol = 1.25 * max(dx_px, dy_px)
    vort_scale = 3.2

    Threads.@threads for py_loc in 1:ph
        wy = wy1 - (py_loc - 0.5) * dy_px
        py1 = p1y0 + py_loc
        py2 = p2y0 + py_loc
        @inbounds for px_loc in 1:pw
            wx = wx0 + (px_loc - 0.5) * dx_px
            px1 = p1x0 + px_loc
            px2 = p2x0 + px_loc

            phi, _, _, _ = eval_sdf(sdf, wx, wy, 0.02)
            if phi <= 0.0
                img[px1, py1] = UInt8(5)
                img[px2, py2] = UInt8(5)
                continue
            elseif phi <= rim_tol
                img[px1, py1] = UInt8(11)
                img[px2, py2] = UInt8(11)
                continue
            end

            ix0 = clamp(floor(Int, (wx - xmin_g) / cell_sz) + 1, 1, gnx)
            iy0 = clamp(floor(Int, (wy - ymin_g) / cell_sz) + 1, 1, gny)

            d1 = Inf; d2 = Inf; d3 = Inf; d4 = Inf
            c1 = Int32(0); c2 = Int32(0); c3 = Int32(0); c4 = Int32(0)
            nearest_all_d2 = Inf
            nearest_is_amb = false

            for ring in 0:6
                if ring > 0 && isfinite(d4) && isfinite(nearest_all_d2)
                    min_ring_d = max(0.0, (ring - 1) * cell_sz)
                    if min_ring_d * min_ring_d > max(d4, nearest_all_d2)
                        break
                    end
                end
                rx_lo = max(1, ix0 - ring); rx_hi = min(gnx, ix0 + ring)
                ry_lo = max(1, iy0 - ring); ry_hi = min(gny, iy0 + ring)
                for by in ry_lo:ry_hi, bx in rx_lo:rx_hi
                    if ring > 0 && abs(bx - ix0) < ring && abs(by - iy0) < ring
                        continue
                    end
                    b = (by - 1) * gnx + bx
                    s_b = Int(offsets[b]); e_b = Int(offsets[b + 1]) - 1
                    for p in s_b:e_b
                        ci = bucket_pts[p]
                        dx = ax[ci] - wx
                        dy = ay[ci] - wy
                        d2_cur = dx * dx + dy * dy
                        if d2_cur < nearest_all_d2
                            nearest_all_d2 = d2_cur
                            nearest_is_amb = ci > Int32(n_fluid)
                        end
                        if ci <= Int32(n_fluid) && d2_cur < d4
                            if d2_cur < d1
                                d4 = d3; c4 = c3
                                d3 = d2; c3 = c2
                                d2 = d1; c2 = c1
                                d1 = d2_cur; c1 = ci
                            elseif d2_cur < d2
                                d4 = d3; c4 = c3
                                d3 = d2; c3 = c2
                                d2 = d2_cur; c2 = ci
                            elseif d2_cur < d3
                                d4 = d3; c4 = c3
                                d3 = d2_cur; c3 = ci
                            else
                                d4 = d2_cur; c4 = ci
                            end
                        end
                    end
                end
            end

            if c1 == Int32(0) || nearest_is_amb || d1 > (1.85 * cell_h[c1])^2
                if c1 > Int32(0) && !nearest_is_amb && d1 <= (2.15 * cell_h[c1])^2
                    img[px1, py1] = UInt8(10)
                    img[px2, py2] = UInt8(10)
                elseif c1 > Int32(0) && nearest_is_amb && d1 <= (1.35 * cell_h[c1])^2
                    img[px1, py1] = UInt8(10)
                    img[px2, py2] = UInt8(10)
                else
                    img[px1, py1] = UInt8(0)
                    img[px2, py2] = UInt8(0)
                end
                continue
            end

            eps2 = max(0.25 * d2, 1.0e-12)
            wt1 = 1.0 / (d1 + eps2)
            wt2 = c2 > Int32(0) ? (1.0 / (d2 + eps2)) : 0.0
            wt3 = c3 > Int32(0) ? (1.0 / (d3 + eps2)) : 0.0
            wt4 = c4 > Int32(0) ? (1.0 / (d4 + eps2)) : 0.0
            inv_s = 1.0 / (wt1 + wt2 + wt3 + wt4)

            vz = wt1 * vort_z[c1]
            sp = wt1 * speed_norm[c1]
            if c2 > Int32(0); vz += wt2 * vort_z[c2]; sp += wt2 * speed_norm[c2]; end
            if c3 > Int32(0); vz += wt3 * vort_z[c3]; sp += wt3 * speed_norm[c3]; end
            if c4 > Int32(0); vz += wt4 * vort_z[c4]; sp += wt4 * speed_norm[c4]; end
            vz *= inv_s
            sp *= inv_s

            vt = 0.5 + 0.5 * tanh(vz / vort_scale)
            v_idx = UInt8(16 + clamp(round(Int, vt * 115.0), 0, 115))
            st = clamp(sp / 1.15, 0.0, 1.0)^0.78
            s_idx = UInt8(132 + clamp(round(Int, st * 115.0), 0, 115))

            img[px1, py1] = v_idx
            img[px2, py2] = s_idx
        end
    end

    draw_text!(img, p1x0 + 10, p1y0 + 10, "Signed Vorticity (omega_z)", UInt8(3); scale = 1)
    draw_text!(img, p2x0 + 10, p2y0 + 10, "Velocity Magnitude |u| / U_tip", UInt8(3); scale = 1)

    cb1_x0, cb1_y0, cb1_x1, cb1_y1 = p1x1 + 8, p1y0 + 40, p1x1 + 22, p1y1 - 40
    for y in cb1_y0:cb1_y1
        frac = 1.0 - (y - cb1_y0) / max(cb1_y1 - cb1_y0, 1)
        col = UInt8(16 + clamp(round(Int, frac * 115.0), 0, 115))
        for x in cb1_x0:cb1_x1; img[x, y] = col; end
    end
    draw_rect!(img, cb1_x0, cb1_y0, cb1_x1, cb1_y1, UInt8(2))
    draw_text!(img, cb1_x0 - 2, cb1_y0 - 12, "+w", UInt8(6); scale = 1)
    draw_text!(img, cb1_x0 - 2, cb1_y1 + 6, "-w", UInt8(8); scale = 1)

    cb2_x0, cb2_y0, cb2_x1, cb2_y1 = p2x1 + 8, p2y0 + 40, p2x1 + 22, p2y1 - 40
    for y in cb2_y0:cb2_y1
        frac = 1.0 - (y - cb2_y0) / max(cb2_y1 - cb2_y0, 1)
        col = UInt8(132 + clamp(round(Int, frac * 115.0), 0, 115))
        for x in cb2_x0:cb2_x1; img[x, y] = col; end
    end
    draw_rect!(img, cb2_x0, cb2_y0, cb2_x1, cb2_y1, UInt8(2))
    draw_text!(img, cb2_x0 - 4, cb2_y0 - 12, "1.0", UInt8(6); scale = 1)
    draw_text!(img, cb2_x0 - 4, cb2_y1 + 6, "0.0", UInt8(4); scale = 1)

    draw_text!(
        img, 18, H - 38,
        @sprintf("Open-Domain Circular Ambient Frontier (blue rim, zero outer box) | Peak |u|/U_tip=%.2f | Peak |omega_z|=%.1f",
            peak_speed, peak_vort),
        UInt8(7); scale = 1,
    )
    draw_text!(
        img, 18, H - 20,
        "Solver: Kokkos 3D Clipper + Pure-Julia GPU Aggregation AMG + Face-Blended IMEX Navier-Stokes | Smooth IDW Rendering",
        UInt8(4); scale = 1,
    )
    return img
end

function run_spinning_rotor_showcase()
    mkpath("docs/media")
    Lz = 0.04
    domain = unbounded_slab_domain(0.0, Lz)
    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 2.0e-4, Pr = 0.72)

    rho_inf = 1.0
    p_inf = 18.0
    omega_max = 1.45
    r_tip = 0.52
    u_tip = omega_max * r_tip
    t_ramp = 0.65
    h0 = 0.017

    theta = 0.0
    sdf0 = build_rotor_sdf(theta)
    gx0_h, gy0_h, gz0_h, ch0_h, amb_x0_h, amb_y0_h, amb_z0_h = build_polar_open_rotor_points(
        sdf0, 0.5 * Lz;
        r_start = 0.090,
        r_fine = 0.56,
        r_max = 1.70,
        h0 = h0,
        h_max = 0.056,
        growth = 1.045,
        min_wall_clear = 0.50 * h0,
    )
    gen_x = to_device(BACKEND, gx0_h)
    gen_y = to_device(BACKEND, gy0_h)
    gen_z = to_device(BACKEND, gz0_h)
    cell_h = to_device(BACKEND, ch0_h)
    amb_x = to_device(BACKEND, amb_x0_h)
    amb_y = to_device(BACKEND, amb_y0_h)
    amb_z = to_device(BACKEND, amb_z0_h)
    n0 = length(gen_x)
    state = EulerState(BACKEND, n0)
    initialize_uniform_state!(state, eos, rho_inf, 0.0, 0.0, 0.0, p_inf)
    @printf("[Rotor Init] N_active=%d | N_ambient=%d | U_tip=%.3f | Ma_tip=%.3f | Re_tip=%.0f\n",
        n0, length(amb_x), u_tip, u_tip / sqrt(eos.gamma * p_inf / rho_inf), rho_inf * u_tip * 2.0 * r_tip / eos.mu)
    flush(stdout)

    t_end = parse(Float64, get(ENV, "ROTOR_T_END", "15.0"))
    fps = 20
    n_target_frames = round(Int, t_end * fps)
    dt_frame = t_end / n_target_frames
    dt = 0.010

    pal = build_rotor_palette()
    frames = Matrix{UInt8}[]
    img_buf = zeros(UInt8, 1260, 680)

    imex_ws = IMEXWorkspace(BACKEND, n0, max(n0 * 10, 1))
    vol_start_cached = nothing
    t_cur = 0.0
    t_next_frame = 0.0
    max_gcl_all = 0.0
    t_wall0 = time()
    t_acc_geom = 0.0
    t_acc_imex = 0.0
    t_acc_render = 0.0
    step_idx = 0
    max_steps = parse(Int, get(ENV, "ROTOR_MAX_STEPS", "8000"))

    r_shear_in = 1.12
    r_shear_out = 1.58

    while t_cur < t_end - 1.0e-9 && step_idx < max_steps
        step_idx += 1
        dt = min(dt, t_end - t_cur)
        t_mid = t_cur + 0.5 * dt
        omega_mid = omega_max * smoothstep01(t_mid / t_ramp)
        theta_mid = theta + 0.5 * omega_mid * dt
        theta_end = theta + omega_mid * dt

        sdf_start = build_rotor_sdf(theta)
        sdf_mid = build_rotor_sdf(theta_mid)
        sdf_end = build_rotor_sdf(theta_end)

        nc = length(gen_x)
        vel_x = zeros_device(BACKEND, Float64, nc)
        vel_y = zeros_device(BACKEND, Float64, nc)
        vel_z = zeros_device(BACKEND, Float64, nc)
        compute_rotor_mesh_velocity_kernel!(BACKEND)(
            vel_x, vel_y, vel_z,
            gen_x, gen_y,
            omega_mid, dt, r_shear_in, r_shear_out;
            ndrange = nc,
        )

        tg0 = time()
        h_max_cur = Float64(maximum(cell_h))
        h_min_cur = Float64(minimum(cell_h))
        mband = min(3.5 * h_max_cur, 5.0 * h_min_cur)
        r_init = max(12.0 * h_max_cur, 1.0)
        step_geom = build_moving_voronoi_step(
            gen_x, gen_y, gen_z,
            vel_x, vel_y, vel_z,
            dt, domain;
            sdf_start = sdf_start,
            sdf_mid = sdf_mid,
            sdf_end = sdf_end,
            wall_margin = 0.38 * h0,
            mirror_band = mband,
            ambient_x = amb_x,
            ambient_y = amb_y,
            ambient_z = amb_z,
            init_radius = r_init,
            vol_start_cached = vol_start_cached,
            compute_topology_stats = false,
            pcg_rtol = 1.0e-12,
            pcg_max_iters = 100,
            preconditioner = :amg,
        )
        gcl = compute_gcl_residuals(step_geom)
        max_gcl_all = max(max_gcl_all, gcl.max_abs)
        t_acc_geom += time() - tg0

        ti0 = time()
        wall_bc = RigidBodyWallBC(
            NoSlipAdiabaticWallBC(),
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, omega_mid,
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
            sigma_p_lo = 0.50,
            sigma_p_hi = 1.00,
            pcg_rtol = 1.0e-9,
            pcg_atol = 1.0e-13,
            pcg_max_iters = 100,
            cfl_conv = 0.34,
            cfl_exp = 0.42,
            preconditioner = :amg,
        )

        nf = Int(step_geom.graph_mid.n_faces)
        Typhoon.ensure_imex_workspace!(imex_ws, nc, nf)
        state_next = EulerState(BACKEND, nc)
        res_imex = advance_imex_rk2!(state_next, state, step_geom, imex_cfg; workspace = imex_ws, t = t_cur)

        dt_next = compute_imex_dt(state_next, step_geom, imex_cfg; workspace = imex_ws, t = t_cur + dt, dt_max = 0.015)
        dt = clamp(min(dt_next, 1.12 * dt), 2.0e-4, 0.015)
        t_acc_imex += time() - ti0

        copyto!(gen_x, step_geom.gen_x_end)
        copyto!(gen_y, step_geom.gen_y_end)
        copyto!(gen_z, step_geom.gen_z_end)
        vol_start_cached = step_geom.vol_end
        state = state_next
        theta = theta_end
        t_cur += step_geom.dt

        if t_cur >= t_next_frame - 1.0e-9 || step_idx == 1 || t_cur >= t_end - 1.0e-9
            tr0 = time()
            conserved_to_primitive!(imex_ws.fv_ws.prim, state, eos)
            compute_wlsq_gradients!(
                imex_ws.fv_ws.grads,
                imex_ws.fv_ws.prim,
                step_geom.graph_mid,
                step_geom.gen_x_mid,
                step_geom.gen_y_mid,
                step_geom.gen_z_mid,
                step_geom.centroid_x_mid,
                step_geom.centroid_y_mid,
                step_geom.centroid_z_mid,
                step_geom.face_dist,
            )
            synchronize_backend(BACKEND)

            cx_h = to_host(gen_x)
            cy_h = to_host(gen_y)
            ch_h = to_host(cell_h)
            u_h = to_host(imex_ws.fv_ws.prim.u)
            v_h = to_host(imex_ws.fv_ws.prim.v)
            dvdx_h = to_host(imex_ws.fv_ws.grads.dv_dx)
            dudy_h = to_host(imex_ws.fv_ws.grads.du_dy)
            vort_h = dvdx_h .- dudy_h
            spd_h = sqrt.(u_h .^ 2 .+ v_h .^ 2) ./ u_tip
            amb_x_h = to_host(amb_x)
            amb_y_h = to_host(amb_y)

            peak_spd = maximum(spd_h)
            peak_vort = maximum(abs.(vort_h))

            render_dual_rotor_frame!(
                img_buf, cx_h, cy_h, ch_h, vort_h, spd_h, amb_x_h, amb_y_h,
                sdf_end, t_cur, theta / (2.0 * pi), nc,
                res_imex.max_cfl_a, Int(step_geom.pcg_result.iterations),
                Int(res_imex.total_pcg_iters), max_gcl_all, peak_spd, peak_vort;
                view_half = 1.84,
            )
            push!(frames, copy(img_buf))
            while t_next_frame <= t_cur + 1.0e-9
                t_next_frame += dt_frame
            end
            t_acc_render += time() - tr0
        end

        if step_idx % 50 == 0 || step_idx == 1 || t_cur >= t_end - 1.0e-9
            @printf(
                "[Step %4d] t=%5.2f/%.1f (dt=%.4f) | Rev=%.2f | N=%5d (amb=%4d) | CFL_a=%4.1f | AMG=(GCL:%2d, IMEX:%2d) | maxGCL=%.1e | frames=%d | wall=%.1fs (g=%.1f i=%.1f r=%.1f)\n",
                step_idx, t_cur, t_end, step_geom.dt, theta / (2.0 * pi), nc, length(amb_x),
                res_imex.max_cfl_a, Int(step_geom.pcg_result.iterations), Int(res_imex.total_pcg_iters),
                max_gcl_all, length(frames), time() - t_wall0, t_acc_geom, t_acc_imex, t_acc_render,
            )
            flush(stdout)
        end
    end

    gif_path = "docs/media/m12_spinning_rotor.gif"
    write_gif_animation(gif_path, frames, pal; delay_cs = 5)
    @printf("[Rotor Showcase Done] %d frames (%.1fs @ %dfps) written to %s | total wall=%.1fs\n",
        length(frames), length(frames) / fps, fps, gif_path, time() - t_wall0)
end

run_spinning_rotor_showcase()
