using CUDA
using KernelAbstractions
using LinearAlgebra
using Printf
using Typhoon

CUDA.functional() || error("Ultra-high-res 2D-slab turbulent capsule LES requires a functional CUDA GPU.")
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

function build_turbulent_palette()
    pal = zeros(UInt8, 256 * 3)
    set_c(idx, r, g, b) = (pal[3 * idx + 1] = UInt8(r); pal[3 * idx + 2] = UInt8(g); pal[3 * idx + 3] = UInt8(b))
    set_c(0, 10, 13, 20)
    set_c(1, 20, 26, 36)
    set_c(2, 46, 56, 74)
    set_c(3, 238, 242, 248)
    set_c(4, 152, 168, 192)
    set_c(5, 74, 84, 102)
    set_c(6, 250, 204, 84)
    set_c(7, 94, 224, 164)
    set_c(8, 114, 196, 255)
    set_c(9, 255, 255, 255)

    vort_stops = [
        (0.00, 232, 252, 255),
        (0.16, 60, 212, 248),
        (0.35, 18, 84, 164),
        (0.50, 14, 18, 28),
        (0.65, 162, 28, 42),
        (0.84, 246, 122, 34),
        (1.00, 255, 246, 180),
    ]
    for i in 0:95
        t = i / 95.0
        k = 1
        while k < length(vort_stops) - 1 && t > vort_stops[k + 1][1]; k += 1; end
        t0, r0, g0, b0 = vort_stops[k]; t1, r1, g1, b1 = vort_stops[k + 1]
        s = clamp((t - t0) / max(t1 - t0, 1.0e-9), 0.0, 1.0)
        set_c(16 + i, round(Int, r0 + s * (r1 - r0)), round(Int, g0 + s * (g1 - g0)), round(Int, b0 + s * (b1 - b0)))
    end

    mach_stops = [
        (0.00, 14, 16, 40),
        (0.22, 62, 24, 118),
        (0.45, 148, 38, 106),
        (0.66, 218, 80, 56),
        (0.85, 250, 168, 34),
        (1.00, 254, 248, 184),
    ]
    for i in 0:69
        t = i / 69.0
        k = 1
        while k < length(mach_stops) - 1 && t > mach_stops[k + 1][1]; k += 1; end
        t0, r0, g0, b0 = mach_stops[k]; t1, r1, g1, b1 = mach_stops[k + 1]
        s = clamp((t - t0) / max(t1 - t0, 1.0e-9), 0.0, 1.0)
        set_c(112 + i, round(Int, r0 + s * (r1 - r0)), round(Int, g0 + s * (g1 - g0)), round(Int, b0 + s * (b1 - b0)))
    end

    wale_stops = [
        (0.00, 12, 16, 28),
        (0.25, 24, 68, 114),
        (0.50, 28, 146, 138),
        (0.76, 118, 210, 88),
        (1.00, 252, 244, 84),
    ]
    for i in 0:69
        t = i / 69.0
        k = 1
        while k < length(wale_stops) - 1 && t > wale_stops[k + 1][1]; k += 1; end
        t0, r0, g0, b0 = wale_stops[k]; t1, r1, g1, b1 = wale_stops[k + 1]
        s = clamp((t - t0) / max(t1 - t0, 1.0e-9), 0.0, 1.0)
        set_c(182 + i, round(Int, r0 + s * (r1 - r0)), round(Int, g0 + s * (g1 - g0)), round(Int, b0 + s * (b1 - b0)))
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

function draw_line!(img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, color::UInt8)
    w, h = size(img)
    dx = abs(x1 - x0); sx = x0 < x1 ? 1 : -1
    dy = -abs(y1 - y0); sy = y0 < y1 ? 1 : -1
    err = dx + dy
    x, y = x0, y0
    while true
        if 1 <= x <= w && 1 <= y <= h
            img[x, y] = color
        end
        (x == x1 && y == y1) && break
        e2 = 2 * err
        if e2 >= dy; err += dy; x += sx; end
        if e2 <= dx; err += dx; y += sy; end
    end
end

function fill_rect!(img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, color::UInt8)
    w, h = size(img)
    @inbounds for y in max(1, y0):min(h, y1), x in max(1, x0):min(w, x1)
        img[x, y] = color
    end
end

function draw_rect!(img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, color::UInt8)
    draw_line!(img, x0, y0, x1, y0, color)
    draw_line!(img, x0, y1, x1, y1, color)
    draw_line!(img, x0, y0, x0, y1, color)
    draw_line!(img, x1, y0, x1, y1, color)
end

function write_lzw_blocks(io::IO, frame::Matrix{UInt8})
    w, h = size(frame)
    clear_code = 256; eoi_code = 257
    dict = Dict{UInt32, Int}(); sizehint!(dict, 4096)
    next_code = 258; code_size = 9
    bit_buf = UInt32(0); bit_cnt = 0
    block = Vector{UInt8}(undef, 255); block_len = 0

    @inline function flush_block!()
        if block_len > 0
            write(io, UInt8(block_len))
            write(io, @view block[1:block_len])
            block_len = 0
        end
    end
    @inline function emit_code!(code::Int)
        bit_buf |= (UInt32(code) << bit_cnt)
        bit_cnt += code_size
        while bit_cnt >= 8
            block_len += 1
            block[block_len] = UInt8(bit_buf & 0xff)
            bit_buf >>= 8
            bit_cnt -= 8
            block_len == 255 && flush_block!()
        end
    end

    emit_code!(clear_code)
    prefix = Int(frame[1, 1])
    first_px = true
    @inbounds for y in 1:h, x in 1:w
        if first_px; first_px = false; continue; end
        k = Int(frame[x, y])
        key = (UInt32(prefix) << 8) | UInt32(k)
        found = get(dict, key, -1)
        if found != -1
            prefix = found
        else
            emit_code!(prefix)
            if next_code < 4096
                dict[key] = next_code; next_code += 1
                if next_code > (1 << code_size) && code_size < 12; code_size += 1; end
            else
                emit_code!(clear_code); empty!(dict); next_code = 258; code_size = 9
            end
            prefix = k
        end
    end
    emit_code!(prefix); emit_code!(eoi_code)
    if bit_cnt > 0
        block_len += 1; block[block_len] = UInt8(bit_buf & 0xff)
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
            write(io, UInt8(0x2c), UInt16(0), UInt16(0), UInt16(w), UInt16(h), UInt8(0x00), UInt8(8))
            write_lzw_blocks(io, frame)
            write(io, UInt8(0x00))
        end
        write(io, UInt8(0x3b))
    end
end

struct PanelInterpTable
    x0::Int
    y0::Int
    pw::Int
    ph::Int
    mask::Vector{UInt8}
    i1::Vector{Int32}
    i2::Vector{Int32}
    i3::Vector{Int32}
    i4::Vector{Int32}
    w1::Vector{Float32}
    w2::Vector{Float32}
    w3::Vector{Float32}
    w4::Vector{Float32}
end

function build_panel_interp_table(
    cx::Vector{Float64},
    cy::Vector{Float64},
    sdf::AbstractFluidSDF,
    x0::Int, y0::Int, x1::Int, y1::Int,
    wx0::Float64, wx1::Float64,
    wy0::Float64, wy1::Float64,
)
    pw = x1 - x0 - 1
    ph = y1 - y0 - 1
    n_pix = pw * ph

    xmin_g = minimum(cx) - 1.0e-3
    xmax_g = maximum(cx) + 1.0e-3
    ymin_g = minimum(cy) - 1.0e-3
    ymax_g = maximum(cy) + 1.0e-3
    cell_sz = 0.012
    gnx = max(1, ceil(Int, (xmax_g - xmin_g) / cell_sz))
    gny = max(1, ceil(Int, (ymax_g - ymin_g) / cell_sz))
    nbuck = gnx * gny

    counts = zeros(Int32, nbuck)
    n_pts = length(cx)
    bidx = Vector{Int32}(undef, n_pts)
    @inbounds for i in 1:n_pts
        ix = clamp(floor(Int, (cx[i] - xmin_g) / cell_sz) + 1, 1, gnx)
        iy = clamp(floor(Int, (cy[i] - ymin_g) / cell_sz) + 1, 1, gny)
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
    bucket_pts = Vector{Int32}(undef, n_pts)
    @inbounds for i in 1:n_pts
        b = Int(bidx[i])
        p = Int(cursor[b])
        bucket_pts[p] = Int32(i)
        cursor[b] = Int32(p + 1)
    end

    mask = zeros(UInt8, n_pix)
    i1 = ones(Int32, n_pix); i2 = ones(Int32, n_pix); i3 = ones(Int32, n_pix); i4 = ones(Int32, n_pix)
    w1 = zeros(Float32, n_pix); w2 = zeros(Float32, n_pix); w3 = zeros(Float32, n_pix); w4 = zeros(Float32, n_pix)

    dx_px = (wx1 - wx0) / pw
    dy_px = (wy1 - wy0) / ph
    rim_tol = 1.15 * max(dx_px, dy_px)

    @inbounds for py_loc in 1:ph
        wy = wy1 - (py_loc - 0.5) * dy_px
        row_off = (py_loc - 1) * pw
        for px_loc in 1:pw
            wx = wx0 + (px_loc - 0.5) * dx_px
            idx = row_off + px_loc
            phi, _, _, _ = eval_sdf(sdf, wx, wy, 0.0)
            if phi <= 0.0
                mask[idx] = UInt8(1)
                continue
            elseif phi <= rim_tol
                mask[idx] = UInt8(2)
                continue
            end

            ix0 = clamp(floor(Int, (wx - xmin_g) / cell_sz) + 1, 1, gnx)
            iy0 = clamp(floor(Int, (wy - ymin_g) / cell_sz) + 1, 1, gny)

            d1 = Inf; d2 = Inf; d3 = Inf; d4 = Inf
            c1 = Int32(1); c2 = Int32(1); c3 = Int32(1); c4 = Int32(1)

            for ring in 0:8
                if ring > 0 && isfinite(d4)
                    min_ring_d = max(0.0, (ring - 1) * cell_sz)
                    if min_ring_d * min_ring_d > d4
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
                        dx = cx[ci] - wx
                        dy = cy[ci] - wy
                        d2_cur = dx * dx + dy * dy
                        if d2_cur < d4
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

            eps2 = max(0.20 * d2, 1.0e-12)
            wt1 = 1.0 / (d1 + eps2)
            wt2 = 1.0 / (d2 + eps2)
            wt3 = 1.0 / (d3 + eps2)
            wt4 = 1.0 / (d4 + eps2)
            inv_s = 1.0 / (wt1 + wt2 + wt3 + wt4)

            i1[idx] = c1; i2[idx] = c2; i3[idx] = c3; i4[idx] = c4
            w1[idx] = Float32(wt1 * inv_s)
            w2[idx] = Float32(wt2 * inv_s)
            w3[idx] = Float32(wt3 * inv_s)
            w4[idx] = Float32(wt4 * inv_s)
        end
    end

    return PanelInterpTable(x0, y0, pw, ph, mask, i1, i2, i3, i4, w1, w2, w3, w4)
end

function render_smooth_panel_vort!(
    img::Matrix{UInt8},
    tbl::PanelInterpTable,
    vort::Vector{Float64},
    vort_scale::Float64,
)
    inv_sc = 1.0 / vort_scale
    @inbounds for py_loc in 1:tbl.ph
        y = tbl.y0 + py_loc
        row_off = (py_loc - 1) * tbl.pw
        for px_loc in 1:tbl.pw
            x = tbl.x0 + px_loc
            idx = row_off + px_loc
            m = tbl.mask[idx]
            if m == UInt8(1)
                img[x, y] = UInt8(5)
            elseif m == UInt8(2)
                img[x, y] = UInt8(3)
            else
                val = tbl.w1[idx] * vort[tbl.i1[idx]] +
                      tbl.w2[idx] * vort[tbl.i2[idx]] +
                      tbl.w3[idx] * vort[tbl.i3[idx]] +
                      tbl.w4[idx] * vort[tbl.i4[idx]]
                vn = tanh(val * inv_sc)
                img[x, y] = UInt8(16 + clamp(round(Int, 0.5 * (vn + 1.0) * 95.0), 0, 95))
            end
        end
    end
end

function render_smooth_panel_mach!(
    img::Matrix{UInt8},
    tbl::PanelInterpTable,
    mach::Vector{Float64},
    mach_max::Float64,
)
    inv_m = 1.0 / mach_max
    @inbounds for py_loc in 1:tbl.ph
        y = tbl.y0 + py_loc
        row_off = (py_loc - 1) * tbl.pw
        for px_loc in 1:tbl.pw
            x = tbl.x0 + px_loc
            idx = row_off + px_loc
            m = tbl.mask[idx]
            if m == UInt8(1)
                img[x, y] = UInt8(5)
            elseif m == UInt8(2)
                img[x, y] = UInt8(3)
            else
                val = tbl.w1[idx] * mach[tbl.i1[idx]] +
                      tbl.w2[idx] * mach[tbl.i2[idx]] +
                      tbl.w3[idx] * mach[tbl.i3[idx]] +
                      tbl.w4[idx] * mach[tbl.i4[idx]]
                t_ma = clamp(val * inv_m, 0.0, 1.0)
                img[x, y] = UInt8(112 + round(Int, t_ma * 69.0))
            end
        end
    end
end

function render_smooth_panel_wale!(
    img::Matrix{UInt8},
    tbl::PanelInterpTable,
    mut::Vector{Float64},
    mu_lam::Float64,
)
    inv_mu = 1.0 / max(mu_lam, 1.0e-12)
    @inbounds for py_loc in 1:tbl.ph
        y = tbl.y0 + py_loc
        row_off = (py_loc - 1) * tbl.pw
        for px_loc in 1:tbl.pw
            x = tbl.x0 + px_loc
            idx = row_off + px_loc
            m = tbl.mask[idx]
            if m == UInt8(1)
                img[x, y] = UInt8(5)
            elseif m == UInt8(2)
                img[x, y] = UInt8(3)
            else
                val = tbl.w1[idx] * mut[tbl.i1[idx]] +
                      tbl.w2[idx] * mut[tbl.i2[idx]] +
                      tbl.w3[idx] * mut[tbl.i3[idx]] +
                      tbl.w4[idx] * mut[tbl.i4[idx]]
                l_mut = log10(1.0 + max(val, 0.0) * inv_mu)
                t_mut = clamp(l_mut / 1.85, 0.0, 1.0)
                img[x, y] = UInt8(182 + round(Int, t_mut * 69.0))
            end
        end
    end
end

function render_turbulent_frame_smooth(
    tbl_top::PanelInterpTable,
    tbl_b1::PanelInterpTable,
    tbl_b2::PanelInterpTable,
    vort_h::Vector{Float64},
    mach_h::Vector{Float64},
    mut_h::Vector{Float64},
    n_cells::Int,
    mu_lam::Float64,
    frame_idx::Int,
    n_frames::Int,
    t_sim::Float64,
    flow_lengths::Float64,
    re_L::Float64,
    cd::Float64,
    cl::Float64,
    max_vort::Float64,
    peak_mut_ratio::Float64,
)
    W, H = 1160, 700
    img = fill(UInt8(0), W, H)

    fill_rect!(img, 1, 1, W, 34, UInt8(1))
    draw_line!(img, 1, 34, W, 34, UInt8(2))
    header = @sprintf("typhoon M7 | Ultra-Fine 2D-Slab Capsule LES (Ma=0.80, alpha=32 deg, Re_L=%.0f, WALE+WMLES) | N=%d",
                      re_L, n_cells)
    draw_text!(img, 14, 12, header, UInt8(3); scale = 1)

    t1x0, t1y0, t1x1, t1y1 = 16, 52, 1144, 396
    b1x0, b1y0, b1x1, b1y1 = 16, 418, 572, 654
    b2x0, b2y0, b2x1, b2y1 = 588, 418, 1144, 654

    draw_text!(img, t1x0, 40, "Spanwise Vorticity omega_z (smooth interpolated) | Kelvin-Helmholtz + Multi-Scale Turbulent Wake", UInt8(6); scale = 1)
    draw_text!(img, b1x0, 406, "Local Mach Number [0.0..1.45] (Transonic Shocks + Shocklets)", UInt8(8); scale = 1)
    draw_text!(img, b2x0, 406, "WALE SGS Eddy Viscosity log10(1 + mu_t/mu)", UInt8(7); scale = 1)

    render_smooth_panel_vort!(img, tbl_top, vort_h, 48.0)
    render_smooth_panel_mach!(img, tbl_b1, mach_h, 1.45)
    render_smooth_panel_wale!(img, tbl_b2, mut_h, mu_lam)

    draw_rect!(img, t1x0, t1y0, t1x1, t1y1, UInt8(2))
    draw_rect!(img, b1x0, b1y0, b1x1, b1y1, UInt8(2))
    draw_rect!(img, b2x0, b2y0, b2x1, b2y1, UInt8(2))

    fill_rect!(img, 16, 662, 1144, 692, UInt8(1))
    draw_rect!(img, 16, 662, 1144, 692, UInt8(2))
    foot = @sprintf("t=%.3f (%.1f L) | Cd=%+.3f  Cl=%+.3f | max|omega_z|=%.1f | peak mu_t/mu=%.1f | SSP-RK2 + Venkatakrishnan | frame %3d/%d",
                    t_sim, flow_lengths, cd, cl, max_vort, peak_mut_ratio, frame_idx, n_frames)
    draw_text!(img, 28, 673, foot, UInt8(4); scale = 1)
    return img
end

println("Starting ultra-fine (~160k cell) smooth-rendered 2D-slab turbulent capsule LES on $(CUDA.name(CUDA.device()))...")
t_wall0 = time()

lz = 0.0024
domain = DomainBounds(
    -0.85, 2.35, -0.95, 0.95, -0.5 * lz, 0.5 * lz;
    tag_xmin = FACE_OPEN, tag_xmax = FACE_OPEN,
    tag_ymin = FACE_OPEN, tag_ymax = FACE_OPEN,
    tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC,
)

cap = StadiumObstacleSDF(0.12, 0.075)
L_body = 2.0 * (cap.half_length + cap.radius)
alpha_rad = deg2rad(32.0)
q_body = quat_from_axis_angle(0.0, 0.0, 1.0, alpha_rad)
sdf = RigidBodySDF(cap, 0.0, 0.0, 0.0, q_body)

rho_inf = 1.0
p_inf = 1.0
gamma = 1.4
c_inf = sqrt(gamma * p_inf / rho_inf)
ma_inf = 0.80
u_inf = ma_inf * c_inf
mu_lam = 1.2e-6
re_L = rho_inf * u_inf * L_body / mu_lam
eos = IdealGasEOS(gamma = gamma, R_gas = 1.0, mu = mu_lam, Pr = 0.72)
open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf)
wall_bc = AlgebraicWMLESWallBC(kappa_vk = 0.41, B_log = 5.2, Pr_t = 0.85)
fv_cfg = ExplicitFVConfig(
    eos = eos,
    ma_limit = 0.3,
    limiter = VenkatakrishnanLimiter(15.0),
    open_bc = open_bc,
    wall_bc = wall_bc,
    turbulence = WALESGSModel(Cw = 0.22, Pr_t = 0.85),
)

const SLAB_MAX_P = Int32(64)
const SLAB_MAX_V = Int32(192)

function build_ultra_fine_voronoi_cloud(domain::DomainBounds, sdf::AbstractFluidSDF)
    xs = Float64[]; ys = Float64[]; zs = Float64[]; hs = Float64[]

    cfg_collar = ActiveSetConfig(h0 = 0.0022, growth_rate = 0.12, h_max = 0.0040, collar_layers = 5, lloyd_sweeps = 0)
    collar = bootstrap_active_collar(CPU(), sdf, domain, cfg_collar; max_planes = SLAB_MAX_P, max_vertices = SLAB_MAX_V)
    append!(xs, collar.gen_x); append!(ys, collar.gen_y); append!(zs, collar.gen_z); append!(hs, collar.cell_h)
    r_col = active_collar_radius(cfg_collar)

    @inline function target_spacing(x::Float64, y::Float64, phi::Float64)
        h_wall = 0.0024 + 0.045 * phi
        dx_wake = x < -0.42 ? (-0.42 - x) : (x > 1.92 ? (x - 1.92) : 0.0)
        dy_wake = max(abs(y) - 0.40, 0.0)
        d_wake = sqrt(dx_wake * dx_wake + dy_wake * dy_wake)
        h_wake = 0.0039 + 0.055 * d_wake
        return clamp(min(h_wall, h_wake), 0.0024, 0.024)
    end

    y = domain.ymin + 0.012
    row = 0
    while y < domain.ymax - 0.008
        row += 1
        h_row_min = 0.024
        x = domain.xmin + 0.012
        while x < domain.xmax - 0.008
            phi, _, _, _ = eval_sdf(sdf, x, y, 0.0)
            h_loc = target_spacing(x, y, max(phi, 0.0))
            h_row_min = min(h_row_min, h_loc)
            x += 0.9 * h_loc
        end
        dy_step = 0.866 * h_row_min
        x = domain.xmin + (isodd(row) ? 0.5 * h_row_min : h_row_min)
        while x < domain.xmax - 0.004
            phi, _, _, _ = eval_sdf(sdf, x, y, 0.0)
            h_loc = target_spacing(x, y, max(phi, 0.0))
            if phi > r_col + 0.25 * h_loc
                push!(xs, x); push!(ys, y); push!(zs, 0.0); push!(hs, h_loc)
            end
            x += h_loc
        end
        y += dy_step
    end

    fx, fy, fz, _ = morton_poisson_disk_filter(xs, ys, zs, hs, domain; min_spacing_factor = 0.80)
    gx = to_device(BACKEND, fx)
    gy = to_device(BACKEND, fy)
    gz = to_device(BACKEND, fz)

    n = length(gx)
    @printf("  Filtered cloud N = %d cells (running 6 GPU Lloyd sweeps)...\n", n)
    ws = PolyhedronWorkspace(BACKEND, n; max_planes = SLAB_MAX_P, max_vertices = SLAB_MAX_V)
    metrics = PolyhedronMetrics(BACKEND, n; max_planes = SLAB_MAX_P)
    status = zeros_device(BACKEND, Int32, n)
    for sw in 1:6
        build_voronoi_cells!(ws, metrics, status, gx, gy, gz, domain; sdf = sdf, mirror_band = 0.011)
        st_max = Int(maximum(abs.(status)))
        st_max == 0 || error("Lloyd Voronoi build failed on sweep $sw with status code $st_max.")
        lloyd_relax_step!(gx, gy, gz, metrics, domain; sdf = sdf, beta = 0.45)
    end
    build_voronoi_cells!(ws, metrics, status, gx, gy, gz, domain; sdf = sdf, mirror_band = 0.011)
    st_max = Int(maximum(abs.(status)))
    st_max == 0 || error("Final Voronoi build failed with status code $st_max.")
    @printf("  Min cell volume = %.3e (max = %.3e)\n", Float64(minimum(metrics.volume)), Float64(maximum(metrics.volume)))
    graph = extract_face_graph(ws, metrics)
    n_faces = Int(graph.n_faces)
    face_dist = zeros_device(BACKEND, Float64, max(n_faces, 1))
    if n_faces > 0
        Typhoon.compute_static_face_dist_kernel!(BACKEND)(
            face_dist, graph.face_owner, graph.face_owner_plane, graph.face_tag, ws.plane_d;
            ndrange = n_faces,
        )
    end
    zero_c = zeros_device(BACKEND, Float64, n)
    zero_f = zeros_device(BACKEND, Float64, max(n_faces, 1))
    step = MovingVoronoiStep{typeof(graph), typeof(metrics.volume)}(
        1.0e-3,
        copy(gx), copy(gy), copy(gz),
        copy(gx), copy(gy), copy(gz),
        copy(gx), copy(gy), copy(gz),
        zero_c, zero_c, zero_c,
        copy(metrics.volume), copy(metrics.volume), copy(metrics.volume),
        copy(metrics.centroid_x), copy(metrics.centroid_y), copy(metrics.centroid_z),
        graph, zero_f, zero_f, face_dist, 0.0,
        PCGResult(true, Int32(0), 0.0, 0.0, 0.0),
        FaceTopologyStats(graph.n_faces, graph.n_faces, graph.n_faces, graph.n_faces, Int32(0), Int32(0), Int32(0), Int32(0)),
    )
    return gx, gy, gz, ws, metrics, step
end

gx_d, gy_d, gz_d, ws_mesh, metrics_mesh, step_base = build_ultra_fine_voronoi_cloud(domain, sdf)
n_cells = length(gx_d)
@printf("Built ultra-fine isotropic Lloyd-regularized Voronoi mesh: N = %d cells in %.1fs\n", n_cells, time() - t_wall0)

t_interp0 = time()
cx_h = to_host(step_base.centroid_x_mid)
cy_h = to_host(step_base.centroid_y_mid)
tbl_top = build_panel_interp_table(cx_h, cy_h, sdf, 16, 52, 1144, 396, -0.35, 1.85, -0.44, 0.44)
tbl_b1 = build_panel_interp_table(cx_h, cy_h, sdf, 16, 418, 572, 654, -0.35, 1.70, -0.48, 0.48)
tbl_b2 = build_panel_interp_table(cx_h, cy_h, sdf, 588, 418, 1144, 654, -0.35, 1.70, -0.48, 0.48)
@printf("Built smooth k=4 IDW pixel interpolation tables in %.2fs\n", time() - t_interp0)

state = EulerState(BACKEND, n_cells)
state_next = EulerState(BACKEND, n_cells)
initialize_uniform_state!(state, eos, rho_inf, u_inf, 0.0, 0.0, p_inf)
wmles_filter = WMLESFilterState(BACKEND, n_cells; T_filter = 0.015)
fv_ws = ExplicitFVWorkspace(BACKEND, n_cells, Int(step_base.graph_mid.n_faces))

n_frames = 200
warmup_steps = 3200
steps_per_frame = 125
total_steps = warmup_steps + n_frames * steps_per_frame
palette = build_turbulent_palette()
frames = Matrix{UInt8}[]
t_sim = 0.0
q_dyn = 0.5 * rho_inf * u_inf^2 * L_body * lz
peak_vort_all = 0.0
peak_mut_all = 0.0

for step_i in 1:total_steps
    conserved_to_primitive!(fv_ws.prim, state, eos)
    dt = compute_explicit_dt(
        fv_ws.prim, eos, step_base.graph_mid, step_base.vol_mid, step_base.face_dist;
        mu_t = fv_ws.mu_t, Pr_t = 0.85, cfl = 0.45,
    )
    dt = min(dt, 0.0010)
    step_cur = with_dt(step_base, dt)

    advance_explicit_fv_ssprk2!(state_next, state, step_cur, fv_cfg; workspace = fv_ws, t = t_sim, wmles_filter = wmles_filter)
    copy_state!(state, state_next)
    conserved_to_primitive!(fv_ws.prim, state, eos)
    update_wmles_filter!(wmles_filter, fv_ws.prim, dt)
    global t_sim += dt

    if step_i > warmup_steps && (step_i - warmup_steps) % steps_per_frame == 0
        frame_idx = div(step_i - warmup_steps, steps_per_frame)
        compute_explicit_face_fluxes!(fv_ws, state, step_cur, fv_cfg; t = t_sim, wmles_filter = wmles_filter)
        synchronize_backend(BACKEND)

        u_h = to_host(fv_ws.prim.u)
        v_h = to_host(fv_ws.prim.v)
        c_h = to_host(fv_ws.prim.c)
        dvdx_h = to_host(fv_ws.grads.dv_dx)
        dudy_h = to_host(fv_ws.grads.du_dy)
        mut_h = to_host(fv_ws.mu_t)

        vort_h = dvdx_h .- dudy_h
        mach_h = sqrt.(u_h.^2 .+ v_h.^2) ./ max.(c_h, 1.0e-30)
        max_v = maximum(abs.(vort_h))
        mut_r = maximum(mut_h) / eos.mu
        global peak_vort_all = max(peak_vort_all, max_v)
        global peak_mut_all = max(peak_mut_all, mut_r)

        tr = integrate_wall_forces_and_torques(step_cur.graph_mid, fv_ws, (0.0, 0.0, 0.0))
        cd = tr.force[1] / q_dyn
        cl = tr.force[2] / q_dyn

        frame = render_turbulent_frame_smooth(
            tbl_top, tbl_b1, tbl_b2,
            vort_h, mach_h, mut_h,
            n_cells, eos.mu,
            frame_idx, n_frames, t_sim, t_sim * u_inf / L_body, re_L,
            cd, cl, max_v, mut_r,
        )
        push!(frames, frame)

        if frame_idx % 20 == 0 || frame_idx == 1
            @printf("  frame %3d/%d (step %5d) | t=%.3f (%.1f L) | N=%d | Cd=%+.3f Cl=%+.3f | max|w_z|=%.1f | mu_t/mu=%.1f | wall=%.1fs\n",
                    frame_idx, n_frames, step_i, t_sim, t_sim * u_inf / L_body, n_cells, cd, cl, max_v, mut_r, time() - t_wall0)
        end
    end
end

mkpath("docs/media")
gif_path = "docs/media/m7_capsule2d_turbulent.gif"
write_gif_animation(gif_path, frames, palette; delay_cs = 5)

vtk_path = "docs/media/m7_capsule2d_turbulent_final.vtkhdf"
conserved_to_primitive!(fv_ws.prim, state, eos)
compute_explicit_face_fluxes!(fv_ws, state, step_base, fv_cfg; t = t_sim, wmles_filter = wmles_filter)
vort_final = to_device(BACKEND, to_host(fv_ws.grads.dv_dx) .- to_host(fv_ws.grads.du_dy))
write_vtkhdf_polyhedra(
    vtk_path, ws_mesh, metrics_mesh,
    gx_d, gy_d, gz_d,
    state, eos;
    time = t_sim,
    extra_cell_scalars = (mu_t = fv_ws.mu_t, vorticity_z = vort_final),
)

@printf("Done in %.1f s! Wrote %s (%d frames @ 20 fps) and %s | N_final=%d | flow=%.1f L | peak|w_z|=%.1f | peak mu_t/mu=%.1f\n",
        time() - t_wall0, gif_path, length(frames), vtk_path, n_cells, t_sim * u_inf / L_body, peak_vort_all, peak_mut_all)
