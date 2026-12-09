using CUDA
using KernelAbstractions
using LinearAlgebra
using Printf
using Typhoon

CUDA.functional() || error("M7 showcase requires a functional CUDA GPU.")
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
    '%' => UInt8[0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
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

function build_dual_palette()
    pal = zeros(UInt8, 256 * 3)
    set_c(idx, r, g, b) = (pal[3 * idx + 1] = UInt8(r); pal[3 * idx + 2] = UInt8(g); pal[3 * idx + 3] = UInt8(b))
    set_c(0, 14, 18, 26)
    set_c(1, 24, 30, 42)
    set_c(2, 46, 56, 74)
    set_c(3, 232, 238, 246)
    set_c(4, 152, 168, 192)
    set_c(5, 84, 96, 114)
    set_c(6, 246, 200, 82)
    set_c(7, 94, 214, 152)
    set_c(8, 242, 96, 96)
    set_c(9, 108, 188, 252)

    inferno = [
        (0.0, 12, 14, 36), (0.2, 68, 20, 104), (0.4, 148, 38, 102),
        (0.6, 214, 78, 56), (0.8, 248, 156, 28), (1.0, 252, 246, 178),
    ]
    for i in 0:119
        t = i / 119.0
        k = 1
        while k < length(inferno) - 1 && t > inferno[k + 1][1]; k += 1; end
        t0, r0, g0, b0 = inferno[k]
        t1, r1, g1, b1 = inferno[k + 1]
        s = clamp((t - t0) / max(t1 - t0, 1.0e-9), 0.0, 1.0)
        set_c(16 + i, round(Int, r0 + s * (r1 - r0)), round(Int, g0 + s * (g1 - g0)), round(Int, b0 + s * (b1 - b0)))
    end

    viridis = [
        (0.0, 16, 24, 42), (0.25, 36, 86, 126), (0.5, 34, 148, 138),
        (0.75, 118, 204, 92), (1.0, 248, 236, 62),
    ]
    for i in 0:119
        t = i / 119.0
        k = 1
        while k < length(viridis) - 1 && t > viridis[k + 1][1]; k += 1; end
        t0, r0, g0, b0 = viridis[k]
        t1, r1, g1, b1 = viridis[k + 1]
        s = clamp((t - t0) / max(t1 - t0, 1.0e-9), 0.0, 1.0)
        set_c(136 + i, round(Int, r0 + s * (r1 - r0)), round(Int, g0 + s * (g1 - g0)), round(Int, b0 + s * (b1 - b0)))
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
    for y in max(1, y0):min(h, y1), x in max(1, x0):min(w, x1)
        img[x, y] = color
    end
end

function draw_rect!(img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, color::UInt8)
    draw_line!(img, x0, y0, x1, y0, color)
    draw_line!(img, x0, y1, x1, y1, color)
    draw_line!(img, x0, y0, x0, y1, color)
    draw_line!(img, x1, y0, x1, y1, color)
end

function fill_convex_poly!(img::Matrix{UInt8}, px::Vector{Float64}, py::Vector{Float64},
                           xmin_clip::Int, ymin_clip::Int, xmax_clip::Int, ymax_clip::Int, color::UInt8)
    nv = length(px)
    nv < 3 && return
    y_lo = max(ymin_clip, floor(Int, minimum(py)))
    y_hi = min(ymax_clip, ceil(Int, maximum(py)))
    for y in y_lo:y_hi
        yf = y + 0.5
        x_lo = Inf
        x_hi = -Inf
        j = nv
        for i in 1:nv
            yi = py[i]; yj = py[j]
            if (yi <= yf < yj) || (yj <= yf < yi)
                xi = px[i] + (yf - yi) / (yj - yi) * (px[j] - px[i])
                x_lo = min(x_lo, xi)
                x_hi = max(x_hi, xi)
            end
            j = i
        end
        if x_hi >= x_lo
            ix0 = max(xmin_clip, floor(Int, x_lo))
            ix1 = min(xmax_clip, ceil(Int, x_hi))
            @inbounds for x in ix0:ix1
                img[x, y] = color
            end
        end
    end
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

function extract_equatorial_slice_polygons(
    ws::PolyhedronWorkspace,
    gx_h::Vector{Float64}, gy_h::Vector{Float64}, gz_h::Vector{Float64},
    p_h::Vector{Float64}, mut_h::Vector{Float64},
)
    n_cells = Int(ws.n_cells)
    nv_h = to_host(ws.n_vertices)
    empty_h = to_host(ws.is_empty)
    vx_h = to_host(ws.vert_x)
    vy_h = to_host(ws.vert_y)
    vz_h = to_host(ws.vert_z)
    vp1_h = to_host(ws.vert_p1)
    vp2_h = to_host(ws.vert_p2)
    vp3_h = to_host(ws.vert_p3)

    polys = NamedTuple{(:xs, :ys, :p, :mut), Tuple{Vector{Float64}, Vector{Float64}, Float64, Float64}}[]
    for c in 1:n_cells
        empty_h[c] && continue
        nv = Int(nv_h[c])
        nv < 4 && continue
        gz = gz_h[c]
        zmin = Inf; zmax = -Inf
        @inbounds for v in 1:nv
            zw = gz + vz_h[c, v]
            zmin = min(zmin, zw); zmax = max(zmax, zw)
        end
        (zmin > 0.0 || zmax < 0.0) && continue

        gx = gx_h[c]; gy = gy_h[c]
        pts_x = Float64[]; pts_y = Float64[]
        @inbounds for v1 in 1:nv
            z1 = gz + vz_h[c, v1]
            if abs(z1) <= 1.0e-11
                push!(pts_x, gx + vx_h[c, v1]); push!(pts_y, gy + vy_h[c, v1])
            end
            a1, a2, a3 = vp1_h[c, v1], vp2_h[c, v1], vp3_h[c, v1]
            for v2 in (v1 + 1):nv
                z2 = gz + vz_h[c, v2]
                if (z1 < 0.0 && z2 > 0.0) || (z1 > 0.0 && z2 < 0.0)
                    b1, b2, b3 = vp1_h[c, v2], vp2_h[c, v2], vp3_h[c, v2]
                    shared = (a1 == b1 || a1 == b2 || a1 == b3) +
                             (a2 == b1 || a2 == b2 || a2 == b3) +
                             (a3 == b1 || a3 == b2 || a3 == b3)
                    if shared >= 2
                        t = -z1 / (z2 - z1)
                        push!(pts_x, gx + vx_h[c, v1] + t * (vx_h[c, v2] - vx_h[c, v1]))
                        push!(pts_y, gy + vy_h[c, v1] + t * (vy_h[c, v2] - vy_h[c, v1]))
                    end
                end
            end
        end
        length(pts_x) < 3 && continue
        cx = sum(pts_x) / length(pts_x)
        cy = sum(pts_y) / length(pts_y)
        ord = sortperm(eachindex(pts_x); by = i -> atan(pts_y[i] - cy, pts_x[i] - cx))
        push!(polys, (xs = pts_x[ord], ys = pts_y[ord], p = p_h[c], mut = mut_h[c]))
    end
    return polys
end

function draw_capsule_outline!(
    img::Matrix{UInt8},
    rb::RigidBody6DOF,
    cap::CapsuleObstacleSDF,
    w2px::Function,
    w2py::Function,
    xmin_c::Int, ymin_c::Int, xmax_c::Int, ymax_c::Int,
)
    n_arc = 28
    px = Float64[]; py = Float64[]
    for i in 0:n_arc
        ang = -0.5 * π + π * (i / n_arc)
        lx = cap.half_length + cap.radius * cos(ang)
        ly = cap.radius * sin(ang)
        wx, wy, _ = quat_rotate_vec(rb.quat, lx, ly, 0.0)
        push!(px, w2px(rb.pos[1] + wx)); push!(py, w2py(rb.pos[2] + wy))
    end
    for i in 0:n_arc
        ang = 0.5 * π + π * (i / n_arc)
        lx = -cap.half_length + cap.radius * cos(ang)
        ly = cap.radius * sin(ang)
        wx, wy, _ = quat_rotate_vec(rb.quat, lx, ly, 0.0)
        push!(px, w2px(rb.pos[1] + wx)); push!(py, w2py(rb.pos[2] + wy))
    end
    fill_convex_poly!(img, px, py, xmin_c, ymin_c, xmax_c, ymax_c, UInt8(5))
    nv = length(px)
    for i in 1:nv
        j = i == nv ? 1 : i + 1
        draw_line!(img, round(Int, px[i]), round(Int, py[i]), round(Int, px[j]), round(Int, py[j]), UInt8(3))
    end
    ax, ay, _ = quat_rotate_vec(rb.quat, cap.half_length + 0.75 * cap.radius, 0.0, 0.0)
    cx0 = round(Int, w2px(rb.pos[1])); cy0 = round(Int, w2py(rb.pos[2]))
    cx1 = round(Int, w2px(rb.pos[1] + ax)); cy1 = round(Int, w2py(rb.pos[2] + ay))
    draw_line!(img, cx0, cy0, cx1, cy1, UInt8(6))
end

function render_frame(
    polys,
    rb::RigidBody6DOF,
    cap::CapsuleObstacleSDF,
    p_inf::Float64,
    mu_lam::Float64,
    step_idx::Int,
    n_steps::Int,
    n_active::Int,
    t_sim::Float64,
    fx::Float64,
    fy::Float64,
    mz::Float64,
    mut_max_ratio::Float64,
    alpha_hist::Vector{Float64},
    mz_hist::Vector{Float64},
)
    W, H = 1040, 560
    img = fill(UInt8(0), W, H)

    fill_rect!(img, 1, 1, W, 38, UInt8(1))
    draw_line!(img, 1, 38, W, 38, UInt8(2))
    ax_x, ax_y, _ = quat_rotate_vec(rb.quat, 1.0, 0.0, 0.0)
    alpha_deg = rad2deg(atan(ax_y, ax_x))
    title = @sprintf("typhoon M7 | Full-3D Unbounded 6-DOF Capsule (Ma=2.0, WALE+WMLES) | t=%.3f | N_3D=%d",
                     t_sim, n_active)
    draw_text!(img, 14, 14, title, UInt8(3); scale = 1)

    p1x0, p1y0, p1x1, p1y1 = 16, 56, 506, 400
    p2x0, p2y0, p2x1, p2y1 = 534, 56, 1024, 400
    fill_rect!(img, p1x0, p1y0, p1x1, p1y1, UInt8(0))
    fill_rect!(img, p2x0, p2y0, p2x1, p2y1, UInt8(0))

    draw_text!(img, p1x0, 44, "Equatorial z=0: Pressure p/p_inf [0.4..5.5] + Voronoi", UInt8(6); scale = 1)
    draw_text!(img, p2x0, 44, "Equatorial z=0: WALE Eddy Viscosity log10(1 + mu_t/mu)", UInt8(7); scale = 1)

    wx0, wx1 = rb.pos[1] - 0.55, rb.pos[1] + 1.05
    wy0, wy1 = rb.pos[2] - 0.56, rb.pos[2] + 0.56
    w2px1(x) = p1x0 + (x - wx0) / (wx1 - wx0) * (p1x1 - p1x0)
    w2py1(y) = p1y1 - (y - wy0) / (wy1 - wy0) * (p1y1 - p1y0)
    w2px2(x) = p2x0 + (x - wx0) / (wx1 - wx0) * (p2x1 - p2x0)
    w2py2(y) = p2y1 - (y - wy0) / (wy1 - wy0) * (p2y1 - p2y0)

    for poly in polys
        px1 = [w2px1(x) for x in poly.xs]
        py1 = [w2py1(y) for y in poly.ys]
        t_p = clamp((poly.p / p_inf - 0.4) / 5.1, 0.0, 1.0)
        c_p = UInt8(16 + round(Int, t_p * 119))
        fill_convex_poly!(img, px1, py1, p1x0 + 1, p1y0 + 1, p1x1 - 1, p1y1 - 1, c_p)

        px2 = [w2px2(x) for x in poly.xs]
        py2 = [w2py2(y) for y in poly.ys]
        ratio = log10(1.0 + max(poly.mut, 0.0) / max(mu_lam, 1.0e-12))
        t_m = clamp(ratio / 2.2, 0.0, 1.0)
        c_m = UInt8(136 + round(Int, t_m * 119))
        fill_convex_poly!(img, px2, py2, p2x0 + 1, p2y0 + 1, p2x1 - 1, p2y1 - 1, c_m)
    end

    draw_capsule_outline!(img, rb, cap, w2px1, w2py1, p1x0 + 1, p1y0 + 1, p1x1 - 1, p1y1 - 1)
    draw_capsule_outline!(img, rb, cap, w2px2, w2py2, p2x0 + 1, p2y0 + 1, p2x1 - 1, p2y1 - 1)
    draw_rect!(img, p1x0, p1y0, p1x1, p1y1, UInt8(2))
    draw_rect!(img, p2x0, p2y0, p2x1, p2y1, UInt8(2))

    tx0, ty0, tx1, ty1 = 16, 414, 1024, 548
    fill_rect!(img, tx0, ty0, tx1, ty1, UInt8(1))
    draw_rect!(img, tx0, ty0, tx1, ty1, UInt8(2))

    info1 = @sprintf("6-DOF Pose: x=%+.3f  y=%+.3f  pitch=%+.1f deg  omega_z=%+.2f rad/s",
                     rb.pos[1], rb.pos[2], alpha_deg, rb.omega_body[3])
    info2 = @sprintf("Aero Loads: Fx=%+.3f  Fy=%+.3f  Mz=%+.4f  |  peak mu_t/mu=%.1f  |  step %d/%d",
                     fx, fy, mz, mut_max_ratio, step_idx, n_steps)
    draw_text!(img, tx0 + 12, ty0 + 10, info1, UInt8(3); scale = 1)
    draw_text!(img, tx0 + 12, ty0 + 24, info2, UInt8(4); scale = 1)

    gx0, gy0, gx1, gy1 = tx0 + 14, ty0 + 44, tx0 + 490, ty1 - 12
    fill_rect!(img, gx0, gy0, gx1, gy1, UInt8(0))
    draw_rect!(img, gx0, gy0, gx1, gy1, UInt8(2))
    draw_text!(img, gx0 + 6, gy0 + 4, "Pitch Angle alpha(t) [deg]", UInt8(6); scale = 1)
    if length(alpha_hist) >= 2
        a_lo = min(-45.0, minimum(alpha_hist) - 5.0)
        a_hi = max(45.0, maximum(alpha_hist) + 5.0)
        y_zero = gy1 - round(Int, (0.0 - a_lo) / (a_hi - a_lo) * (gy1 - gy0 - 16))
        draw_line!(img, gx0 + 1, y_zero, gx1 - 1, y_zero, UInt8(2))
        for k in 2:length(alpha_hist)
            x_a = gx0 + 2 + round(Int, (k - 2) / max(n_steps - 1, 1) * (gx1 - gx0 - 4))
            x_b = gx0 + 2 + round(Int, (k - 1) / max(n_steps - 1, 1) * (gx1 - gx0 - 4))
            y_a = gy1 - 2 - round(Int, (alpha_hist[k - 1] - a_lo) / (a_hi - a_lo) * (gy1 - gy0 - 18))
            y_b = gy1 - 2 - round(Int, (alpha_hist[k] - a_lo) / (a_hi - a_lo) * (gy1 - gy0 - 18))
            draw_line!(img, x_a, y_a, x_b, y_b, UInt8(6))
        end
    end

    mx0, my0, mx1, my1 = tx0 + 514, ty0 + 44, tx1 - 14, ty1 - 12
    fill_rect!(img, mx0, my0, mx1, my1, UInt8(0))
    draw_rect!(img, mx0, my0, mx1, my1, UInt8(2))
    draw_text!(img, mx0 + 6, my0 + 4, "Pitching Torque Mz(t)", UInt8(9); scale = 1)
    if length(mz_hist) >= 2
        m_abs = max(maximum(abs.(mz_hist)) * 1.2, 0.01)
        y_zero = div(my0 + my1, 2) + 4
        draw_line!(img, mx0 + 1, y_zero, mx1 - 1, y_zero, UInt8(2))
        for k in 2:length(mz_hist)
            x_a = mx0 + 2 + round(Int, (k - 2) / max(n_steps - 1, 1) * (mx1 - mx0 - 4))
            x_b = mx0 + 2 + round(Int, (k - 1) / max(n_steps - 1, 1) * (mx1 - mx0 - 4))
            y_a = y_zero - round(Int, (mz_hist[k - 1] / m_abs) * (div(my1 - my0, 2) - 12))
            y_b = y_zero - round(Int, (mz_hist[k] / m_abs) * (div(my1 - my0, 2) - 12))
            draw_line!(img, x_a, y_a, x_b, y_b, UInt8(9))
        end
    end

    return img
end

println("Starting M7 full-3D unbounded 6-DOF WALE+WMLES capsule showcase on $(CUDA.name(CUDA.device()))...")
t_wall0 = time()

domain = unbounded_domain()
eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 2.0e-4, Pr = 0.72)
rho_inf = 1.0
p_inf = 1.0
c_inf = eos_sound_speed(eos, rho_inf, p_inf)
u_inf = 2.0 * c_inf
ref = ActiveSetReference(rho_inf, u_inf, 0.0, 0.0, p_inf, eos)
open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf)

inner_cap = CapsuleObstacleSDF(0.13, 0.08)
q0 = quat_from_axis_angle(0.0, 0.0, 1.0, deg2rad(28.0))
rb = RigidBody6DOF(
    mass = 1.2,
    inertia_body = (0.007, 0.009, 0.009),
    pos = (0.0, 0.0, 0.0),
    vel = (0.0, 0.0, 0.0),
    quat = q0,
    omega_body = (0.0, 0.0, -0.75),
    lock_translation = (false, false, true),
    lock_rotation = (true, true, false),
)
sdf_cur = rigid_body_sdf(rb, inner_cap)

cfg_as = ActiveSetConfig(
    h0 = 0.030,
    growth_rate = 0.25,
    h_max = 0.22,
    collar_layers = 4,
    guard_hops = 2,
    prune_deadband_hops = 3,
    eps_grow = 5.0e-3,
    eps_prune = 1.0e-3,
    prune_hyst_steps = 4,
    far_coarsen_factor = 4.0,
    max_wake_distance = 1.05,
    lloyd_sweeps = 2,
)

const MAX_P = Int32(64)
const MAX_V = Int32(256)

active = bootstrap_active_collar(BACKEND, sdf_cur, domain, cfg_as; max_planes = MAX_P, max_vertices = MAX_V)
state = EulerState(BACKEND, length(active.gen_x))
initialize_uniform_state!(state, eos, rho_inf, u_inf, 0.0, 0.0, p_inf)
wmles_filter = WMLESFilterState(BACKEND, length(active.gen_x); T_filter = 0.02)

n_steps = 200
dt = 0.005
palette = build_dual_palette()
frames = Matrix{UInt8}[]
alpha_hist = Float64[]
mz_hist = Float64[]
last_force = (0.0, 0.0, 0.0)
last_torque = (0.0, 0.0, 0.0)
max_gcl_all = 0.0
peak_mut_ratio = 0.0

local last_ws, last_metrics, last_mut
for step_i in 1:n_steps
    n = length(active.gen_x)
    sdf_start = rigid_body_sdf(rb, inner_cap)
    rb_pred = advance_rigid_body_6dof(rb, last_force, last_torque, dt)
    sdf_end = rigid_body_sdf(rb_pred, inner_cap)
    sdf_mid = interpolate_sdf(sdf_start, sdf_end, 0.5)

    gx_h_cur = to_host(active.gen_x)
    gy_h_cur = to_host(active.gen_y)
    gz_h_cur = to_host(active.gen_z)
    vx_h = Vector{Float64}(undef, n)
    vy_h = Vector{Float64}(undef, n)
    vz_h = zeros(Float64, n)
    wz_cur = rb.omega_body[3]
    @inbounds for i in 1:n
        rx = gx_h_cur[i] - rb.pos[1]
        ry = gy_h_cur[i] - rb.pos[2]
        rz = gz_h_cur[i] - rb.pos[3]
        r_dist = sqrt(rx * rx + ry * ry + rz * rz)
        blend = exp(-((r_dist / 0.30)^2))
        vx_h[i] = blend * (rb.vel[1] - wz_cur * ry) + (1.0 - blend) * (0.4 * rb.vel[1])
        vy_h[i] = blend * (rb.vel[2] + wz_cur * rx) + (1.0 - blend) * (0.4 * rb.vel[2])
    end
    vel_x = to_device(BACKEND, vx_h)
    vel_y = to_device(BACKEND, vy_h)
    vel_z = to_device(BACKEND, vz_h)

    step = build_active_moving_step(
        active, vel_x, vel_y, vel_z, dt, domain;
        sdf_start = sdf_start, sdf_end = sdf_end, sdf_mid = sdf_mid,
        ambient_velocity = (u_inf, 0.0, 0.0),
        max_planes = MAX_P, max_vertices = MAX_V,
    )
    gcl = compute_gcl_residuals(step)
    global max_gcl_all = max(max_gcl_all, gcl.max_abs)

    rb_mid = RigidBody6DOF(
        mass = rb.mass, inertia_body = rb.inertia_body,
        pos = (0.5 * (rb.pos[1] + rb_pred.pos[1]), 0.5 * (rb.pos[2] + rb_pred.pos[2]), 0.0),
        vel = (0.5 * (rb.vel[1] + rb_pred.vel[1]), 0.5 * (rb.vel[2] + rb_pred.vel[2]), 0.0),
        quat = quat_slerp(rb.quat, rb_pred.quat, 0.5),
        omega_body = rb.omega_body,
        lock_translation = rb.lock_translation, lock_rotation = rb.lock_rotation,
    )
    wall_bc = RigidBodyWallBC(rb_mid, AlgebraicWMLESWallBC())
    fv_cfg = ExplicitFVConfig(
        eos = eos,
        limiter = BarthJespersenLimiter(),
        open_bc = open_bc,
        wall_bc = wall_bc,
        turbulence = WALESGSModel(),
    )
    imex_cfg = IMEXConfig(fv_cfg; pcg_rtol = 1.0e-8, pcg_atol = 1.0e-12, pcg_max_iters = 200)
    imex_ws = IMEXWorkspace(BACKEND, n, Int(step.graph_mid.n_faces))
    state_next = EulerState(BACKEND, n)
    advance_imex_step!(state_next, state, step, imex_cfg; workspace = imex_ws, t = (step_i - 1) * dt, wmles_filter = wmles_filter)

    tr = integrate_wall_forces_and_torques(step.graph_mid, imex_ws, rb_mid.pos)
    global last_force = tr.force
    global last_torque = tr.torque
    global rb = advance_rigid_body_6dof(rb, tr.force, tr.torque, dt)
    sdf_next = rigid_body_sdf(rb, inner_cap)

    commit_active_motion!(active, step; ambient_velocity = (u_inf, 0.0, 0.0))
    copy_state!(state, state_next)
    conserved_to_primitive!(imex_ws.fv_ws.prim, state, eos)
    update_wmles_filter!(wmles_filter, imex_ws.fv_ws.prim, dt)

    p_h_frame = to_host(imex_ws.fv_ws.prim.p)
    mut_h_frame = to_host(imex_ws.fv_ws.mu_t)
    mut_ratio = maximum(mut_h_frame) / eos.mu
    global peak_mut_ratio = max(peak_mut_ratio, mut_ratio)
    ax_x, ax_y, _ = quat_rotate_vec(rb.quat, 1.0, 0.0, 0.0)
    push!(alpha_hist, rad2deg(atan(ax_y, ax_x)))
    push!(mz_hist, tr.torque[3])

    ws_viz = PolyhedronWorkspace(BACKEND, n; max_planes = MAX_P, max_vertices = MAX_V)
    m_viz = PolyhedronMetrics(BACKEND, n; max_planes = MAX_P)
    st_viz = zeros_device(BACKEND, Int32, n)
    h_max_v = Float64(maximum(active.cell_h))
    h_min_v = Float64(minimum(active.cell_h))
    build_voronoi_cells!(
        ws_viz, m_viz, st_viz,
        active.gen_x, active.gen_y, active.gen_z, domain;
        sdf = sdf_next,
        mirror_band = min(3.5 * h_max_v, 5.0 * h_min_v),
        ambient_x = active.amb_x, ambient_y = active.amb_y, ambient_z = active.amb_z,
        init_radius = max(12.0 * h_max_v, 1.0),
    )
    synchronize_backend(BACKEND)

    polys = extract_equatorial_slice_polygons(
        ws_viz, to_host(active.gen_x), to_host(active.gen_y), to_host(active.gen_z),
        p_h_frame, mut_h_frame,
    )
    frame = render_frame(
        polys, rb, inner_cap, p_inf, eos.mu,
        step_i, n_steps, n, step_i * dt,
        tr.force[1], tr.force[2], tr.torque[3], mut_ratio,
        alpha_hist, mz_hist,
    )
    push!(frames, frame)

    global last_ws = ws_viz
    global last_metrics = m_viz
    global last_mut = copy(imex_ws.fv_ws.mu_t)

    if step_i < n_steps
        if step_i % 4 == 0
            global state, _ = adapt_active_set!(
                active, state, eos, ref, domain, sdf_next, cfg_as;
                step = step, max_planes = MAX_P, max_vertices = MAX_V,
            )
        else
            update_virtual_ambient_sites!(active, domain, sdf_next, cfg_as)
        end
    end

    if step_i % 25 == 0 || step_i == 1
        @printf("  step %3d/%d | t=%.3f | N_3D=%d | pitch=%+.1f deg | Fx=%+.3f Mz=%+.4f | mu_t/mu=%.1f | GCL=%.1e | wall=%.1fs\n",
                step_i, n_steps, step_i * dt, n, alpha_hist[end], tr.force[1], tr.torque[3], mut_ratio, gcl.max_abs, time() - t_wall0)
    end
end

mkpath("docs/media")
gif_path = "docs/media/m7_6dof_capsule.gif"
write_gif_animation(gif_path, frames, palette; delay_cs = 5)

vtk_path = "docs/media/m7_6dof_capsule_final.vtkhdf"
write_vtkhdf_polyhedra(
    vtk_path, last_ws, last_metrics,
    active.gen_x, active.gen_y, active.gen_z,
    state, eos;
    time = n_steps * dt,
    extra_cell_scalars = (mu_t = last_mut,),
)

@printf("Done in %.1f s! Wrote %s (%d frames @ 20 fps) and %s | max_GCL=%.2e | peak mu_t/mu=%.1f\n",
        time() - t_wall0, gif_path, length(frames), vtk_path, max_gcl_all, peak_mut_ratio)
