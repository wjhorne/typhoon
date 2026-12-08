using CUDA
using LinearAlgebra
using Printf
using Typhoon

if CUDA.functional()
    CUDA.allowscalar(false)
end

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
    '[' => UInt8[0x0e, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0e],
    ']' => UInt8[0x0e, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0e],
    '(' => UInt8[0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
    ')' => UInt8[0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
    '<' => UInt8[0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
    '>' => UInt8[0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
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

function lerp_rgb_stops(t::Float64, stops::Vector{NTuple{4, Float64}})
    tc = clamp(t, 0.0, 1.0)
    for i in 1:(length(stops) - 1)
        t0, r0, g0, b0 = stops[i]
        t1, r1, g1, b1 = stops[i + 1]
        if tc <= t1 || i == length(stops) - 1
            s = t1 > t0 ? clamp((tc - t0) / (t1 - t0), 0.0, 1.0) : 0.0
            return (
                round(UInt8, clamp(r0 + s * (r1 - r0), 0.0, 255.0)),
                round(UInt8, clamp(g0 + s * (g1 - g0), 0.0, 255.0)),
                round(UInt8, clamp(b0 + s * (b1 - b0), 0.0, 255.0)),
            )
        end
    end
    return (UInt8(0), UInt8(0), UInt8(0))
end

function build_dual_palette()
    inferno = NTuple{4, Float64}[
        (0.00, 12.0, 10.0, 32.0),
        (0.18, 66.0, 14.0, 104.0),
        (0.38, 147.0, 38.0, 103.0),
        (0.58, 214.0, 74.0, 62.0),
        (0.78, 248.0, 149.0, 33.0),
        (0.92, 252.0, 214.0, 88.0),
        (1.00, 252.0, 255.0, 180.0),
    ]
    ocean_fire = NTuple{4, Float64}[
        (0.00, 11.0, 18.0, 42.0),
        (0.22, 18.0, 62.0, 118.0),
        (0.45, 22.0, 134.0, 168.0),
        (0.68, 72.0, 196.0, 152.0),
        (0.86, 216.0, 228.0, 82.0),
        (1.00, 255.0, 252.0, 210.0),
    ]

    pal = Vector{UInt8}(undef, 256 * 3)
    for i in 0:119
        r, g, b = lerp_rgb_stops(i / 119.0, inferno)
        pal[3 * i + 1] = r
        pal[3 * i + 2] = g
        pal[3 * i + 3] = b
    end
    for i in 0:119
        r, g, b = lerp_rgb_stops(i / 119.0, ocean_fire)
        idx = 120 + i
        pal[3 * idx + 1] = r
        pal[3 * idx + 2] = g
        pal[3 * idx + 3] = b
    end

    ui_colors = NTuple{3, UInt8}[
        (0x0d, 0x11, 0x17), # 240: background
        (0x16, 0x1b, 0x22), # 241: header panel
        (0x30, 0x36, 0x3d), # 242: border
        (0x1b, 0x20, 0x2a), # 243: subtle dark Voronoi edge
        (0x23, 0x2b, 0x38), # 244: solid cylinder interior
        (0x94, 0xa3, 0xb8), # 245: solid cylinder rim
        (0xe6, 0xed, 0xf3), # 246: bright HUD text
        (0x58, 0xa6, 0xff), # 247: accent cyan text
        (0x8b, 0x94, 0x9e), # 248: muted HUD text
        (0x3f, 0xb9, 0x50), # 249: green conserved badge
        (0xff, 0xff, 0xff), # 250: white
        (0x00, 0x00, 0x00), # 251: black
        (0x28, 0x31, 0x42), # 252: mid edge
        (0x44, 0x4c, 0x56), # 253: light edge
        (0xf0, 0x88, 0x3e), # 254: orange accent
        (0xd2, 0x99, 0x22), # 255: gold accent
    ]
    for (k, (r, g, b)) in enumerate(ui_colors)
        idx = 239 + k
        pal[3 * idx + 1] = r
        pal[3 * idx + 2] = g
        pal[3 * idx + 3] = b
    end
    return pal
end

const COL_BG = UInt8(240)
const COL_HDR = UInt8(241)
const COL_BORDER = UInt8(242)
const COL_EDGE = UInt8(243)
const COL_CYL_FILL = UInt8(244)
const COL_CYL_RIM = UInt8(245)
const COL_TEXT = UInt8(246)
const COL_ACCENT = UInt8(247)
const COL_MUTED = UInt8(248)
const COL_GREEN = UInt8(249)

@inline function set_px!(img::Matrix{UInt8}, x::Int, y::Int, col::UInt8)
    w, h = size(img)
    if 1 <= x <= w && 1 <= y <= h
        @inbounds img[x, y] = col
    end
end

function fill_rect!(img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, col::UInt8)
    w, h = size(img)
    xa = max(1, x0); xb = min(w, x1)
    ya = max(1, y0); yb = min(h, y1)
    @inbounds for y in ya:yb, x in xa:xb
        img[x, y] = col
    end
end

function draw_rect_border!(img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, col::UInt8)
    for x in x0:x1
        set_px!(img, x, y0, col)
        set_px!(img, x, y1, col)
    end
    for y in y0:y1
        set_px!(img, x0, y, col)
        set_px!(img, x1, y, col)
    end
end

function draw_line!(img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, col::UInt8)
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = x0 < x1 ? 1 : -1
    sy = y0 < y1 ? 1 : -1
    err = dx + dy
    x = x0
    y = y0
    while true
        set_px!(img, x, y, col)
        if x == x1 && y == y1
            break
        end
        e2 = 2 * err
        if e2 >= dy
            err += dy
            x += sx
        end
        if e2 <= dx
            err += dx
            y += sy
        end
    end
end

function draw_text!(img::Matrix{UInt8}, x0::Int, y0::Int, text::AbstractString, col::UInt8; scale::Int = 1)
    cx = x0
    for ch in text
        glyph = get(FONT_5X7, ch, FONT_5X7[' '])
        for row in 1:7
            bits = glyph[row]
            for c in 1:5
                if (bits >> (5 - c)) & 0x01 == 0x01
                    for sy in 0:(scale - 1), sx in 0:(scale - 1)
                        set_px!(img, cx + (c - 1) * scale + sx, y0 + (row - 1) * scale + sy, col)
                    end
                end
            end
        end
        cx += 6 * scale
    end
end

function fill_convex_poly!(
    img::Matrix{UInt8},
    px::Vector{Float64},
    py::Vector{Float64},
    n::Int,
    col::UInt8,
    clip_x0::Int,
    clip_y0::Int,
    clip_x1::Int,
    clip_y1::Int,
)
    n < 3 && return
    ymin = floor(Int, minimum(@view py[1:n]))
    ymax = ceil(Int, maximum(@view py[1:n]))
    ya = max(clip_y0, ymin)
    yb = min(clip_y1, ymax)
    ya > yb && return

    @inbounds for y in ya:yb
        yf = Float64(y) + 0.5
        x_lo = 1.0e18
        x_hi = -1.0e18
        hits = 0
        for i in 1:n
            j = i == n ? 1 : i + 1
            y1 = py[i]; y2 = py[j]
            if (y1 <= yf && y2 > yf) || (y2 <= yf && y1 > yf)
                t = (yf - y1) / (y2 - y1)
                xi = px[i] + t * (px[j] - px[i])
                x_lo = min(x_lo, xi)
                x_hi = max(x_hi, xi)
                hits += 1
            end
        end
        if hits >= 2
            xa = max(clip_x0, floor(Int, x_lo))
            xb = min(clip_x1, ceil(Int, x_hi))
            for x in xa:xb
                img[x, y] = col
            end
        end
    end
end

function draw_circle_filled!(img::Matrix{UInt8}, cx::Float64, cy::Float64, rad::Float64, fill_col::UInt8, rim_col::UInt8)
    x0 = floor(Int, cx - rad - 2)
    x1 = ceil(Int, cx + rad + 2)
    y0 = floor(Int, cy - rad - 2)
    y1 = ceil(Int, cy + rad + 2)
    r_in_sq = max(rad - 1.4, 0.0)^2
    r_out_sq = (rad + 0.6)^2
    for y in y0:y1, x in x0:x1
        dx = Float64(x) + 0.5 - cx
        dy = Float64(y) + 0.5 - cy
        d2 = dx * dx + dy * dy
        if d2 <= r_in_sq
            set_px!(img, x, y, fill_col)
        elseif d2 <= r_out_sq
            set_px!(img, x, y, rim_col)
        end
    end
end

function extract_top_face_polygons(
    ws::PolyhedronWorkspace,
    metrics::PolyhedronMetrics,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
)
    n_cells = Int(ws.n_cells)
    gx_h = to_host(gen_x)
    gy_h = to_host(gen_y)
    n_planes_h = to_host(ws.n_planes)
    n_verts_h = to_host(ws.n_vertices)
    pnz_h = to_host(ws.plane_nz)
    vx_h = to_host(ws.vert_x)
    vy_h = to_host(ws.vert_y)
    vp1_h = to_host(ws.vert_p1)
    vp2_h = to_host(ws.vert_p2)
    vp3_h = to_host(ws.vert_p3)
    fa_h = to_host(metrics.face_active)

    polys_x = Vector{Vector{Float64}}(undef, n_cells)
    polys_y = Vector{Vector{Float64}}(undef, n_cells)

    for c in 1:n_cells
        np = Int(n_planes_h[c])
        nv = Int(n_verts_h[c])
        top_p = Int32(0)
        best_nz = 0.5
        for p in 1:np
            if fa_h[c, p] && pnz_h[c, p] > best_nz
                best_nz = pnz_h[c, p]
                top_p = Int32(p)
            end
        end
        px = Float64[]
        py = Float64[]
        if top_p > Int32(0) && nv >= 3
            v_start = Int32(0)
            curr_r = Int32(0)
            for v in Int32(1):Int32(nv)
                found, _, r_plane = Typhoon.next_plane_on_face(vp1_h[c, v], vp2_h[c, v], vp3_h[c, v], top_p)
                if found
                    v_start = v
                    curr_r = r_plane
                    break
                end
            end
            if v_start > Int32(0)
                gx = gx_h[c]
                gy = gy_h[c]
                push!(px, gx + vx_h[c, v_start])
                push!(py, gy + vy_h[c, v_start])
                for _ in 1:nv
                    v_next = Int32(0)
                    next_r = Int32(0)
                    for v in Int32(1):Int32(nv)
                        found, q_plane, r_plane = Typhoon.next_plane_on_face(vp1_h[c, v], vp2_h[c, v], vp3_h[c, v], top_p)
                        if found && q_plane == curr_r
                            v_next = v
                            next_r = r_plane
                            break
                        end
                    end
                    (v_next == Int32(0) || v_next == v_start) && break
                    push!(px, gx + vx_h[c, v_next])
                    push!(py, gy + vy_h[c, v_next])
                    curr_r = next_r
                end
            end
        end
        polys_x[c] = px
        polys_y[c] = py
    end
    return polys_x, polys_y
end

function lzw_encode_gif(pixels::Vector{UInt8}, min_code_size::Int = 8)
    clear_code = 1 << min_code_size
    eoi_code = clear_code + 1

    out = UInt8[]
    bit_buf = UInt32(0)
    bit_count = 0

    @inline function emit_code!(code::Int, code_size::Int)
        bit_buf |= UInt32(code) << bit_count
        bit_count += code_size
        while bit_count >= 8
            push!(out, UInt8(bit_buf & 0xff))
            bit_buf >>= 8
            bit_count -= 8
        end
    end

    dict = Dict{Int32, Int}()
    sizehint!(dict, 4096)

    code_size = min_code_size + 1
    next_code = eoi_code + 1
    max_code_for_size = (1 << code_size) - 1

    emit_code!(clear_code, code_size)
    isempty(pixels) && begin
        emit_code!(eoi_code, code_size)
        bit_count > 0 && push!(out, UInt8(bit_buf & 0xff))
        return out
    end

    prefix = Int(pixels[1])
    @inbounds for idx in 2:length(pixels)
        k = Int(pixels[idx])
        key = Int32((prefix << 8) | k)
        found = get(dict, key, 0)
        if found != 0
            prefix = found
        else
            emit_code!(prefix, code_size)
            if next_code <= 4095
                dict[key] = next_code
                next_code += 1
                if next_code > max_code_for_size + 1 && code_size < 12
                    code_size += 1
                    max_code_for_size = (1 << code_size) - 1
                end
            else
                emit_code!(clear_code, code_size)
                empty!(dict)
                code_size = min_code_size + 1
                next_code = eoi_code + 1
                max_code_for_size = (1 << code_size) - 1
            end
            prefix = k
        end
    end

    emit_code!(prefix, code_size)
    emit_code!(eoi_code, code_size)
    if bit_count > 0
        push!(out, UInt8(bit_buf & 0xff))
    end
    return out
end

function write_gif_animation(
    filepath::AbstractString,
    frames::Vector{Matrix{UInt8}},
    palette::Vector{UInt8};
    delay_cs::Int = 5,
)
    isempty(frames) && error("No frames to write.")
    w, h = size(frames[1])
    dir = dirname(abspath(filepath))
    isdir(dir) || mkpath(dir)

    open(filepath, "w") do io
        write(io, b"GIF89a")
        write(io, UInt16(w))
        write(io, UInt16(h))
        write(io, UInt8(0xf7)) # Global color table, 8-bit, 256 colors
        write(io, UInt8(240))  # Background color index
        write(io, UInt8(0))    # Pixel aspect ratio
        write(io, palette)

        # Netscape 2.0 infinite loop extension
        write(io, UInt8[0x21, 0xff, 0x0b])
        write(io, b"NETSCAPE2.0")
        write(io, UInt8[0x03, 0x01, 0x00, 0x00, 0x00])

        row_major = Vector{UInt8}(undef, w * h)
        for frame in frames
            # Graphic Control Extension
            write(io, UInt8[0x21, 0xf9, 0x04, 0x04])
            write(io, UInt16(delay_cs))
            write(io, UInt8[0x00, 0x00])

            # Image Descriptor
            write(io, UInt8(0x2c))
            write(io, UInt16(0), UInt16(0), UInt16(w), UInt16(h))
            write(io, UInt8(0x00))

            idx = 0
            @inbounds for y in 1:h, x in 1:w
                idx += 1
                row_major[idx] = frame[x, y]
            end

            write(io, UInt8(8)) # LZW minimum code size
            encoded = lzw_encode_gif(row_major, 8)
            pos = 1
            n_enc = length(encoded)
            while pos <= n_enc
                chunk = min(255, n_enc - pos + 1)
                write(io, UInt8(chunk))
                write(io, @view encoded[pos:(pos + chunk - 1)])
                pos += chunk
            end
            write(io, UInt8(0x00))
        end

        write(io, UInt8(0x3b)) # GIF trailer
    end
    return filepath
end

function render_frame(
    polys_x::Vector{Vector{Float64}},
    polys_y::Vector{Vector{Float64}},
    rho_h::Vector{Float64},
    p_h::Vector{Float64},
    domain::DomainBounds,
    cyl::CylinderObstacleSDF,
    t::Float64,
    total_flips::Int,
    rel_mass_err::Float64,
    rel_energy_err::Float64,
    n_cells::Int,
)
    W = 920
    H = 420
    img = fill(COL_BG, W, H)

    fill_rect!(img, 1, 1, W, 44, COL_HDR)
    fill_rect!(img, 1, 45, W, 45, COL_BORDER)

    draw_text!(img, 16, 10, "typhoon M4  |  Quasi-Lagrangian 3D Moving Voronoi + HLLC-LM", COL_TEXT; scale = 1)
    hud_line = @sprintf(
        "t = %.3f   cells = %d   flips = %d   dM/M = %.1e   dE/E = %.1e",
        t, n_cells, total_flips, rel_mass_err, rel_energy_err
    )
    draw_text!(img, 16, 26, hud_line, COL_ACCENT; scale = 1)

    pw = 420
    ph = 280
    lx0, ly0 = 24, 74
    rx0, ry0 = 476, 74

    draw_text!(img, lx0, 56, "DENSITY rho + MOVING VORONOI CELLS", COL_TEXT)
    draw_text!(img, rx0, 56, "PRESSURE log10(p)  [SHOCK-CYLINDER INTERACTION]", COL_TEXT)

    fill_rect!(img, lx0, ly0, lx0 + pw - 1, ly0 + ph - 1, COL_BG)
    fill_rect!(img, rx0, ry0, rx0 + pw - 1, ry0 + ph - 1, COL_BG)

    dx_dom = domain.xmax - domain.xmin
    dy_dom = domain.ymax - domain.ymin
    sx = Float64(pw) / dx_dom
    sy = Float64(ph) / dy_dom

    px_buf = Vector{Float64}(undef, 32)
    py_buf = Vector{Float64}(undef, 32)

    rho_min, rho_max = 0.25, 2.85
    logp_min, logp_max = log10(0.45), log10(14.0)

    for c in 1:n_cells
        vx = polys_x[c]
        vy = polys_y[c]
        nv = length(vx)
        nv < 3 && continue
        if nv > length(px_buf)
            resize!(px_buf, nv)
            resize!(py_buf, nv)
        end

        tr = clamp((rho_h[c] - rho_min) / (rho_max - rho_min), 0.0, 1.0)
        col_rho = UInt8(round(Int, tr * 119.0))

        tp = clamp((log10(max(p_h[c], 1.0e-6)) - logp_min) / (logp_max - logp_min), 0.0, 1.0)
        col_p = UInt8(120 + round(Int, tp * 119.0))

        @inbounds for i in 1:nv
            px_buf[i] = lx0 + (vx[i] - domain.xmin) * sx
            py_buf[i] = ly0 + ph - (vy[i] - domain.ymin) * sy
        end
        fill_convex_poly!(img, px_buf, py_buf, nv, col_rho, lx0, ly0, lx0 + pw - 1, ly0 + ph - 1)

        @inbounds for i in 1:nv
            px_buf[i] = rx0 + (vx[i] - domain.xmin) * sx
        end
        fill_convex_poly!(img, px_buf, py_buf, nv, col_p, rx0, ry0, rx0 + pw - 1, ry0 + ph - 1)
    end

    # Draw crisp moving Voronoi edges on left panel
    for c in 1:n_cells
        vx = polys_x[c]
        vy = polys_y[c]
        nv = length(vx)
        nv < 3 && continue
        @inbounds for i in 1:nv
            j = i == nv ? 1 : i + 1
            x1 = clamp(round(Int, lx0 + (vx[i] - domain.xmin) * sx), lx0, lx0 + pw - 1)
            y1 = clamp(round(Int, ly0 + ph - (vy[i] - domain.ymin) * sy), ly0, ly0 + ph - 1)
            x2 = clamp(round(Int, lx0 + (vx[j] - domain.xmin) * sx), lx0, lx0 + pw - 1)
            y2 = clamp(round(Int, ly0 + ph - (vy[j] - domain.ymin) * sy), ly0, ly0 + ph - 1)
            draw_line!(img, x1, y1, x2, y2, COL_EDGE)
        end
    end

    # Draw curved CylinderObstacleSDF on both panels
    cyl_cx_l = lx0 + (cyl.cx - domain.xmin) * sx
    cyl_cx_r = rx0 + (cyl.cx - domain.xmin) * sx
    cyl_cy = ly0 + ph - (cyl.cy - domain.ymin) * sy
    cyl_rad = cyl.radius * 0.5 * (sx + sy)
    draw_circle_filled!(img, cyl_cx_l, cyl_cy, cyl_rad, COL_CYL_FILL, COL_CYL_RIM)
    draw_circle_filled!(img, cyl_cx_r, cyl_cy, cyl_rad, COL_CYL_FILL, COL_CYL_RIM)

    draw_rect_border!(img, lx0 - 1, ly0 - 1, lx0 + pw, ly0 + ph, COL_BORDER)
    draw_rect_border!(img, rx0 - 1, ry0 - 1, rx0 + pw, ry0 + ph, COL_BORDER)

    # Colorbars
    cb_y0 = ly0 + ph + 16
    cb_h = 12
    for i in 0:(pw - 1)
        c1 = UInt8(round(Int, (i / (pw - 1)) * 119.0))
        c2 = UInt8(120 + round(Int, (i / (pw - 1)) * 119.0))
        fill_rect!(img, lx0 + i, cb_y0, lx0 + i, cb_y0 + cb_h, c1)
        fill_rect!(img, rx0 + i, cb_y0, rx0 + i, cb_y0 + cb_h, c2)
    end
    draw_rect_border!(img, lx0 - 1, cb_y0 - 1, lx0 + pw, cb_y0 + cb_h + 1, COL_BORDER)
    draw_rect_border!(img, rx0 - 1, cb_y0 - 1, rx0 + pw, cb_y0 + cb_h + 1, COL_BORDER)

    draw_text!(img, lx0, cb_y0 + cb_h + 7, "0.25", COL_MUTED)
    draw_text!(img, lx0 + pw ÷ 2 - 20, cb_y0 + cb_h + 7, "rho=1.5", COL_MUTED)
    draw_text!(img, lx0 + pw - 24, cb_y0 + cb_h + 7, "2.85", COL_MUTED)

    draw_text!(img, rx0, cb_y0 + cb_h + 7, "p=0.5", COL_MUTED)
    draw_text!(img, rx0 + pw ÷ 2 - 18, cb_y0 + cb_h + 7, "p=2.5", COL_MUTED)
    draw_text!(img, rx0 + pw - 26, cb_y0 + cb_h + 7, "14.0", COL_MUTED)

    return img
end

function main()
    backend = default_backend()
    println("Running M4 quasi-Lagrangian showcase on backend: ", backend)

    Lx, Ly, Lz = 1.5, 1.0, 0.03
    domain = DomainBounds(
        0.0, Lx,
        0.0, Ly,
        0.0, Lz;
        tag_xmin = FACE_SOLID_WALL, tag_xmax = FACE_SOLID_WALL,
        tag_ymin = FACE_SOLID_WALL, tag_ymax = FACE_SOLID_WALL,
        tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC,
    )
    cyl = CylinderObstacleSDF(0.95, 0.50, 0.5 * Lz, 0.0, 0.0, 1.0, 0.14)

    nx, ny = 54, 36
    dx = Lx / nx
    dy = Ly / ny
    gx_vec = Float64[]
    gy_vec = Float64[]
    gz_vec = Float64[]

    for j in 0:(ny - 1), i in 0:(nx - 1)
        x = (i + 0.5 + (isodd(j) ? 0.25 : -0.25)) * dx
        y = (j + 0.5) * dy
        z = 0.5 * Lz
        if x > 0.01 && x < Lx - 0.01 && y > 0.01 && y < Ly - 0.01
            phi, _, _, _ = eval_sdf(cyl, x, y, z)
            if phi > 0.012
                push!(gx_vec, x)
                push!(gy_vec, y)
                push!(gz_vec, z)
            end
        end
    end

    n_cells = length(gx_vec)
    println("Initialized $n_cells 3D Voronoi generators around CylinderObstacleSDF")

    gx = to_device(backend, gx_vec)
    gy = to_device(backend, gy_vec)
    gz = to_device(backend, gz_vec)

    ws_geom = PolyhedronWorkspace(backend, n_cells)
    metrics = PolyhedronMetrics(backend, n_cells)
    status = zeros_device(backend, Int32, n_cells)

    # 3 gentle Lloyd passes so initial cells are smooth honeycombs around the cylinder
    for _ in 1:3
        build_voronoi_cells!(ws_geom, metrics, status, gx, gy, gz, domain; sdf = cyl)
        lloyd_relax_step!(gx, gy, gz, metrics, domain; sdf = cyl, beta = 0.6, max_step_fraction = 0.4)
        fill!(gz, 0.5 * Lz)
    end
    build_voronoi_cells!(ws_geom, metrics, status, gx, gy, gz, domain; sdf = cyl)
    Int(maximum(abs.(status))) == 0 || error("Initial Voronoi build failed.")
    synchronize_backend(backend)

    eos = IdealGasEOS(; gamma = 1.4, mu = 0.0)
    cx_h = to_host(metrics.centroid_x)
    cy_h = to_host(metrics.centroid_y)
    bx, by, r_blast = 0.36, 0.50, 0.11
    rho_init = [1.0 + 1.4 * exp(-((cx_h[i] - bx)^2 + (cy_h[i] - by)^2) / (r_blast^2)) for i in 1:n_cells]
    p_init = [1.0 + 18.0 * exp(-((cx_h[i] - bx)^2 + (cy_h[i] - by)^2) / (r_blast^2)) for i in 1:n_cells]
    z_init = zeros(n_cells)

    state = EulerState(backend, n_cells)
    state_next = EulerState(backend, n_cells)
    set_primitive_state!(
        state, eos,
        to_device(backend, rho_init),
        to_device(backend, z_init),
        to_device(backend, z_init),
        to_device(backend, z_init),
        to_device(backend, p_init),
    )

    tot0 = compute_conserved_totals(state, metrics.volume)
    cfg = ExplicitFVConfig(;
        eos = eos,
        ma_limit = 0.3,
        limiter = BarthJespersenLimiter(),
        wall_bc = SlipAdiabaticWallBC(),
    )
    ws_fv = ExplicitFVWorkspace(backend, n_cells, 12 * n_cells)

    n_frames = 200
    t_end = 0.56
    frame_times = range(0.0, t_end; length = n_frames)
    frames = Vector{Matrix{UInt8}}(undef, n_frames)

    t = 0.0
    total_flips = 0
    wall_margin = 0.008

    # Capture frame 1 (t = 0)
    conserved_to_primitive!(ws_fv.prim, state, eos)
    synchronize_backend(backend)
    polys_x, polys_y = extract_top_face_polygons(ws_geom, metrics, gx, gy)
    frames[1] = render_frame(
        polys_x, polys_y,
        to_host(ws_fv.prim.rho), to_host(ws_fv.prim.p),
        domain, cyl, 0.0, 0, 0.0, 0.0, n_cells,
    )

    t0_wall = time()
    for fidx in 2:n_frames
        t_target = frame_times[fidx]
        while t < t_target - 1.0e-12
            build_voronoi_cells!(ws_geom, metrics, status, gx, gy, gz, domain; sdf = cyl)
            graph_cur = extract_face_graph(ws_geom, metrics)
            face_dist_cur = zeros_device(backend, Float64, Int(graph_cur.n_faces))
            Typhoon.compute_static_face_dist_kernel!(backend)(
                face_dist_cur,
                graph_cur.face_owner,
                graph_cur.face_owner_plane,
                graph_cur.face_tag,
                ws_geom.plane_d;
                ndrange = Int(graph_cur.n_faces),
            )
            conserved_to_primitive!(ws_fv.prim, state, eos)
            dt_cfl = compute_explicit_dt(ws_fv.prim, eos, graph_cur, metrics.volume, face_dist_cur; cfl = 0.38)
            dt = min(dt_cfl, t_target - t)

            # Quasi-Lagrangian generator velocity: 0.55 * u_fluid + bounded Lloyd regularization
            u_h = to_host(ws_fv.prim.u)
            v_h = to_host(ws_fv.prim.v)
            gxh = to_host(gx)
            gyh = to_host(gy)
            uf_x = Vector{Float64}(undef, n_cells)
            uf_y = Vector{Float64}(undef, n_cells)
            for i in 1:n_cells
                phi_c, _, _, _ = eval_sdf(cyl, gxh[i], gyh[i], 0.5 * Lz)
                d_wall = min(gxh[i], Lx - gxh[i], gyh[i], Ly - gyh[i], phi_c)
                ramp = clamp((d_wall - wall_margin) / 0.04, 0.0, 1.0)
                uf_x[i] = 0.55 * ramp * u_h[i]
                uf_y[i] = 0.55 * ramp * v_h[i]
            end

            ugen_x = allocate_device(backend, Float64, n_cells)
            ugen_y = allocate_device(backend, Float64, n_cells)
            ugen_z = zeros_device(backend, Float64, n_cells)
            compute_lloyd_velocity!(
                ugen_x, ugen_y, ugen_z,
                to_device(backend, uf_x),
                to_device(backend, uf_y),
                zeros_device(backend, Float64, n_cells),
                gx, gy, gz,
                metrics, dt;
                beta_max = 0.25,
                max_step_fraction = 0.25,
            )
            fill!(ugen_z, 0.0)

            step = build_moving_voronoi_step(
                gx, gy, gz,
                ugen_x, ugen_y, ugen_z,
                dt,
                domain;
                sdf_start = cyl,
                sdf_end = cyl,
                wall_margin = wall_margin,
                pcg_rtol = 1.0e-14,
            )
            advance_explicit_fv_ssprk2!(state_next, state, step, cfg; workspace = ws_fv, t = t)
            copy_state!(state, state_next)
            gx = step.gen_x_end
            gy = step.gen_y_end
            gz = step.gen_z_end
            fill!(gz, 0.5 * Lz)
            total_flips += Int(step.topology_stats.n_flipped_faces)
            t += dt
        end

        build_voronoi_cells!(ws_geom, metrics, status, gx, gy, gz, domain; sdf = cyl)
        conserved_to_primitive!(ws_fv.prim, state, eos)
        synchronize_backend(backend)
        tot = compute_conserved_totals(state, metrics.volume)
        rel_m = abs(tot.mass - tot0.mass) / tot0.mass
        rel_e = abs(tot.energy - tot0.energy) / tot0.energy

        polys_x, polys_y = extract_top_face_polygons(ws_geom, metrics, gx, gy)
        frames[fidx] = render_frame(
            polys_x, polys_y,
            to_host(ws_fv.prim.rho), to_host(ws_fv.prim.p),
            domain, cyl, t, total_flips, rel_m, rel_e, n_cells,
        )

        if fidx % 40 == 0 || fidx == n_frames
            @printf("Frame %3d/%d  t=%.3f  flips=%d  dM/M=%.2e  dE/E=%.2e  elapsed=%.1fs\n",
                fidx, n_frames, t, total_flips, rel_m, rel_e, time() - t0_wall)
        end
    end

    palette = build_dual_palette()
    gif_path = joinpath("docs", "media", "m4_blast_cylinder.gif")
    write_gif_animation(gif_path, frames, palette; delay_cs = 5)
    println("Saved 10.0s animation (200 frames @ 20 fps) to: ", gif_path)

    write_gif_animation(joinpath("docs", "media", "m4_keyframe_mid.gif"), [frames[95]], palette; delay_cs = 100)
    write_gif_animation(joinpath("docs", "media", "m4_keyframe_late.gif"), [frames[170]], palette; delay_cs = 100)

    vtk_path = joinpath("docs", "media", "m4_blast_cylinder_final.vtkhdf")
    info = write_vtkhdf_polyhedra(vtk_path, ws_geom, metrics, gx, gy, gz, state, eos; time = t)
    println("Saved final 3D VTKHDF polyhedra (", info.n_cells, " cells, ", info.n_faces, " faces) to: ", vtk_path)
end

main()
