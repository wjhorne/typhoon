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

function build_m5_palette()
    inferno = NTuple{4, Float64}[
        (0.00, 10.0, 12.0, 30.0),
        (0.18, 60.0, 15.0, 105.0),
        (0.38, 145.0, 38.0, 102.0),
        (0.58, 214.0, 74.0, 62.0),
        (0.78, 248.0, 149.0, 33.0),
        (0.92, 252.0, 214.0, 88.0),
        (1.00, 254.0, 255.0, 195.0),
    ]
    theta_cyan = NTuple{4, Float64}[
        (0.00, 14.0, 20.0, 36.0),
        (0.25, 16.0, 64.0, 112.0),
        (0.55, 18.0, 155.0, 196.0),
        (0.82, 68.0, 226.0, 224.0),
        (1.00, 196.0, 255.0, 248.0),
    ]
    shock_fire = NTuple{4, Float64}[
        (0.00, 14.0, 20.0, 36.0),
        (0.25, 122.0, 26.0, 36.0),
        (0.55, 224.0, 68.0, 36.0),
        (0.82, 252.0, 154.0, 42.0),
        (1.00, 255.0, 236.0, 128.0),
    ]

    pal = Vector{UInt8}(undef, 256 * 3)
    for i in 0:119
        r, g, b = lerp_rgb_stops(i / 119.0, inferno)
        pal[3 * i + 1] = r
        pal[3 * i + 2] = g
        pal[3 * i + 3] = b
    end
    for i in 0:59
        r, g, b = lerp_rgb_stops(i / 59.0, theta_cyan)
        idx = 120 + i
        pal[3 * idx + 1] = r
        pal[3 * idx + 2] = g
        pal[3 * idx + 3] = b
    end
    for i in 0:59
        r, g, b = lerp_rgb_stops(i / 59.0, shock_fire)
        idx = 180 + i
        pal[3 * idx + 1] = r
        pal[3 * idx + 2] = g
        pal[3 * idx + 3] = b
    end

    ui_colors = NTuple{3, UInt8}[
        (0x0d, 0x11, 0x17),
        (0x16, 0x1b, 0x22),
        (0x30, 0x36, 0x3d),
        (0x1d, 0x24, 0x32),
        (0x23, 0x2b, 0x38),
        (0xa8, 0xb6, 0xc8),
        (0xe6, 0xed, 0xf3),
        (0x46, 0xd9, 0xf0),
        (0x8b, 0x94, 0x9e),
        (0x3f, 0xb9, 0x50),
        (0xff, 0xff, 0xff),
        (0x00, 0x00, 0x00),
        (0x28, 0x31, 0x42),
        (0x44, 0x4c, 0x56),
        (0xf7, 0x81, 0x3a),
        (0xff, 0xd8, 0x66),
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
const COL_CYAN = UInt8(247)
const COL_MUTED = UInt8(248)
const COL_GREEN = UInt8(249)
const COL_WHITE = UInt8(250)
const COL_ORANGE = UInt8(254)
const COL_GOLD = UInt8(255)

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
    r_in_sq = max(rad - 1.5, 0.0)^2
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
    if isempty(pixels)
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
        write(io, UInt8(0xf7))
        write(io, UInt8(240))
        write(io, UInt8(0))
        write(io, palette)

        write(io, UInt8[0x21, 0xff, 0x0b])
        write(io, b"NETSCAPE2.0")
        write(io, UInt8[0x03, 0x01, 0x00, 0x00, 0x00])

        row_major = Vector{UInt8}(undef, w * h)
        for frame in frames
            write(io, UInt8[0x21, 0xf9, 0x04, 0x04])
            write(io, UInt16(delay_cs))
            write(io, UInt8[0x00, 0x00])

            write(io, UInt8(0x2c))
            write(io, UInt16(0), UInt16(0), UInt16(w), UInt16(h))
            write(io, UInt8(0x00))

            idx = 0
            @inbounds for y in 1:h, x in 1:w
                idx += 1
                row_major[idx] = frame[x, y]
            end

            write(io, UInt8(8))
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

        write(io, UInt8(0x3b))
    end
end

function build_showcase_generators(domain::DomainBounds, cyl::CylinderObstacleSDF)
    nx_bg = 44
    ny_bg = 36
    lx, ly, _ = domain_lengths(domain)
    hx = lx / nx_bg
    hy = ly / ny_bg
    zc = 0.5 * (domain.zmin + domain.zmax)
    R = cyl.radius

    gx = Float64[]
    gy = Float64[]
    gz = Float64[]

    for j in 1:ny_bg, i in 1:nx_bg
        x = domain.xmin + (i - 0.5) * hx
        y = domain.ymin + (j - 0.5) * hy
        r = hypot(x - cyl.cx, y - cyl.cy)
        ang = abs(atan(y - cyl.cy, -(x - cyl.cx)))
        in_nose_pocket = (r < R + 0.042) && (ang < 0.40)
        if r > R + 0.015 && !in_nose_pocket
            push!(gx, x)
            push!(gy, y)
            push!(gz, zc)
        end
    end

    nose_layers = (
        (R + 0.0013, 15, 0.21),
        (R + 0.0033, 15, 0.22),
        (R + 0.0063, 15, 0.23),
        (R + 0.0108, 13, 0.25),
        (R + 0.0175, 13, 0.27),
    )
    for (rr, nc, ha) in nose_layers
        for m in 0:(nc - 1)
            ang = pi - ha + (2.0 * ha) * (m / max(nc - 1, 1))
            x = cyl.cx + rr * cos(ang)
            y = cyl.cy + rr * sin(ang)
            if point_inside_domain_and_sdf(domain, cyl, x, y, zc)
                push!(gx, x)
                push!(gy, y)
                push!(gz, zc)
            end
        end
    end
    return gx, gy, gz
end

function compute_cell_sensor_projections(
    graph::FaceGraph,
    theta_h::Vector{Float64},
    psi_h::Vector{Float64},
)
    n_cells = Int(graph.n_cells)
    offsets = to_host(graph.cell_face_offsets)
    fids = to_host(graph.cell_face_ids)
    fo = to_host(graph.face_owner)
    fn = to_host(graph.face_neighbor)
    ftag = to_host(graph.face_tag)

    cell_theta = zeros(Float64, n_cells)
    cell_psi = zeros(Float64, n_cells)
    @inbounds for c in 1:n_cells
        s = Int(offsets[c])
        e = Int(offsets[c + 1]) - 1
        mt = 0.0
        mp = 0.0
        for idx in s:e
            f = Int(fids[idx])
            if ftag[f] == FACE_PERIODIC && fo[f] == fn[f]
                continue
            end
            tv = theta_h[f]
            pv = psi_h[f]
            if tv > mt
                mt = tv
            end
            if pv > mp
                mp = pv
            end
        end
        cell_theta[c] = mt
        cell_psi[c] = mp
    end
    return cell_theta, cell_psi
end

function render_m5_frame(
    polys_x::Vector{Vector{Float64}},
    polys_y::Vector{Vector{Float64}},
    p_h::Vector{Float64},
    cell_theta::Vector{Float64},
    cell_psi::Vector{Float64},
    domain::DomainBounds,
    cyl::CylinderObstacleSDF,
    t_cur::Float64,
    step_idx::Int,
    dt_val::Float64,
    max_cfl_a::Float64,
    max_theta::Float64,
    max_psi::Float64,
    p_stag::Float64,
    pcg_iters::Int,
    energy_bal_err::Float64,
)
    W = 920
    H = 490
    img = fill(COL_BG, W, H)

    fill_rect!(img, 1, 1, W, 56, COL_HDR)
    draw_line!(img, 1, 56, W, 56, COL_BORDER)
    draw_text!(img, 14, 10, "typhoon M5 | Unified Face-Blended IMEX Helmholtz (Mach 2.5 Bow Shock + Stagnation)", COL_TEXT; scale = 1)
    hud = @sprintf(
        "t=%.3f  step=%03d  dt=%.4f  CFL_a=%.2f  max_theta=%.2f  max_psi=%.2f  p_stag=%.2f  PCG=%d",
        t_cur, step_idx, dt_val, max_cfl_a, max_theta, max_psi, p_stag, pcg_iters,
    )
    draw_text!(img, 14, 28, hud, COL_CYAN; scale = 1)
    bal_str = @sprintf("dE/E=%.1e", energy_bal_err)
    draw_text!(img, W - 108, 28, bal_str, COL_GREEN; scale = 1)
    draw_text!(img, 14, 42, "3D Voronoi Slab (RTX 4080) | Explicit HLLC-LM Shock Foot (psi->1, theta=0) + Implicit Stagnation Nose (theta->1)", COL_MUTED; scale = 1)

    pw = 436
    ph = 354
    py0 = 78
    py1 = py0 + ph - 1
    lx0 = 16
    lx1 = lx0 + pw - 1
    rx0 = lx1 + 16
    rx1 = rx0 + pw - 1

    draw_text!(img, lx0, 64, "Pressure Field p / p_inf  [Billig standoff tick]", COL_TEXT; scale = 1)
    draw_text!(img, rx0, 64, "IMEX Sensor: theta_f (cyan=implicit) vs psi_shock (red=explicit shock)", COL_TEXT; scale = 1)

    fill_rect!(img, lx0, py0, lx1, py1, UInt8(0))
    fill_rect!(img, rx0, py0, rx1, py1, UInt8(120))

    dom_lx, dom_ly, _ = domain_lengths(domain)
    sx = (pw - 1) / dom_lx
    sy = (ph - 1) / dom_ly

    buf_x = Vector{Float64}(undef, 32)
    buf_y = Vector{Float64}(undef, 32)
    n_cells = length(polys_x)

    for panel in 1:2
        x_off = panel == 1 ? lx0 : rx0
        x_end = panel == 1 ? lx1 : rx1

        for c in 1:n_cells
            px = polys_x[c]
            py = polys_y[c]
            nv = length(px)
            nv < 3 && continue
            if nv > length(buf_x)
                resize!(buf_x, nv)
                resize!(buf_y, nv)
            end
            @inbounds for k in 1:nv
                buf_x[k] = x_off + (px[k] - domain.xmin) * sx
                buf_y[k] = py1 - (py[k] - domain.ymin) * sy
            end

            col = if panel == 1
                val = clamp((log10(max(p_h[c], 0.12)) - log10(0.15)) / (log10(9.2) - log10(0.15)), 0.0, 1.0)
                UInt8(clamp(round(Int, val * 119.0), 0, 119))
            else
                pv = cell_psi[c]
                tv = cell_theta[c]
                if pv >= tv && pv > 0.02
                    UInt8(180 + clamp(round(Int, clamp(pv, 0.0, 1.0) * 59.0), 0, 59))
                else
                    UInt8(120 + clamp(round(Int, clamp(tv, 0.0, 1.0) * 59.0), 0, 59))
                end
            end
            fill_convex_poly!(img, buf_x, buf_y, nv, col, x_off, py0, x_end, py1)

            draw_edges = (panel == 1) || (cell_theta[c] < 0.08)
            if draw_edges
                edge_col = panel == 1 ? COL_EDGE : UInt8(252)
                @inbounds for k in 1:nv
                    kn = k == nv ? 1 : k + 1
                    draw_line!(
                        img,
                        clamp(round(Int, buf_x[k]), x_off, x_end),
                        clamp(round(Int, buf_y[k]), py0, py1),
                        clamp(round(Int, buf_x[kn]), x_off, x_end),
                        clamp(round(Int, buf_y[kn]), py0, py1),
                        edge_col,
                    )
                end
            end
        end

        cyl_px = x_off + (cyl.cx - domain.xmin) * sx
        cyl_py = py1 - (cyl.cy - domain.ymin) * sy
        draw_circle_filled!(img, cyl_px, cyl_py, cyl.radius * 0.5 * (sx + sy), COL_CYL_FILL, COL_CYL_RIM)

        if panel == 1
            billig_x = cyl.cx - cyl.radius - 0.386 * exp(4.67 / 6.25) * cyl.radius
            bx_px = round(Int, x_off + (billig_x - domain.xmin) * sx)
            by_px = round(Int, cyl_py)
            draw_line!(img, bx_px, by_px - 18, bx_px, by_px + 18, COL_WHITE)
            draw_line!(img, bx_px - 3, by_px - 18, bx_px + 3, by_px - 18, COL_WHITE)
            draw_line!(img, bx_px - 3, by_px + 18, bx_px + 3, by_px + 18, COL_WHITE)
        end

        draw_rect_border!(img, x_off, py0, x_end, py1, COL_BORDER)
    end

    cb_y0 = py1 + 14
    cb_y1 = cb_y0 + 12
    for x in lx0:lx1
        s = (x - lx0) / max(lx1 - lx0, 1)
        col = UInt8(clamp(round(Int, s * 119.0), 0, 119))
        for y in cb_y0:cb_y1
            set_px!(img, x, y, col)
        end
    end
    draw_rect_border!(img, lx0, cb_y0, lx1, cb_y1, COL_BORDER)
    draw_text!(img, lx0, cb_y1 + 5, "0.15", COL_MUTED)
    draw_text!(img, lx0 + div(pw, 2) - 24, cb_y1 + 5, "p / p_inf", COL_TEXT)
    draw_text!(img, lx1 - 24, cb_y1 + 5, "9.2", COL_GOLD)

    rmid = rx0 + div(pw, 2)
    for x in rx0:rx1
        col = if x <= rmid
            s = 1.0 - (x - rx0) / max(rmid - rx0, 1)
            UInt8(120 + clamp(round(Int, s * 59.0), 0, 59))
        else
            s = (x - rmid) / max(rx1 - rmid, 1)
            UInt8(180 + clamp(round(Int, s * 59.0), 0, 59))
        end
        for y in cb_y0:cb_y1
            set_px!(img, x, y, col)
        end
    end
    draw_rect_border!(img, rx0, cb_y0, rx1, cb_y1, COL_BORDER)
    draw_text!(img, rx0, cb_y1 + 5, "theta=1 (implicit)", COL_CYAN)
    draw_text!(img, rmid - 24, cb_y1 + 5, "explicit", COL_MUTED)
    draw_text!(img, rx1 - 90, cb_y1 + 5, "psi=1 (shock)", COL_ORANGE)

    return img
end

function main()
    t_wall0 = time()
    backend = default_backend()
    println("Running M5 Mach 2.5 bow-shock showcase on backend: ", backend)

    domain = DomainBounds(-0.78, 0.78, -0.64, 0.64, 0.0, 0.04;
        tag_xmin = FACE_OPEN, tag_xmax = FACE_OPEN,
        tag_ymin = FACE_OPEN, tag_ymax = FACE_OPEN,
        tag_zmin = FACE_PERIODIC, tag_zmax = FACE_PERIODIC)
    R = 0.16
    cyl = CylinderObstacleSDF(0.0, 0.0, 0.02, 0.0, 0.0, 1.0, R)

    gx_h, gy_h, gz_h = build_showcase_generators(domain, cyl)
    n = length(gx_h)
    gx = to_device(backend, gx_h)
    gy = to_device(backend, gy_h)
    gz = to_device(backend, gz_h)

    poly_ws = PolyhedronWorkspace(backend, n; max_vertices = 128)
    poly_m = PolyhedronMetrics(backend, n)
    poly_st = zeros_device(backend, Int32, n)
    build_voronoi_cells!(poly_ws, poly_m, poly_st, gx, gy, gz, domain; sdf = cyl, mirror_band = 0.08, target_per_cell = 8.0)
    st_h = to_host(poly_st)
    if maximum(abs.(st_h)) != 0
        bad = findall(x -> x != 0, st_h)
        error("Voronoi construction failed in showcase: $(length(bad)) bad cells, codes=$(unique(st_h[bad])).")
    end
    polys_x, polys_y = extract_top_face_polygons(poly_ws, poly_m, gx, gy)

    step_base = build_static_voronoi_step(gx, gy, gz, 0.002, domain; sdf = cyl, mirror_band = 0.08, target_per_cell = 8.0, max_vertices = 128)
    n_faces = Int(step_base.graph_mid.n_faces)
    println("Tessellation ready: $n 3D Voronoi polyhedra, $n_faces faces.")

    M_inf = 2.5
    gamma = 1.4
    rho_inf = 1.0
    p_inf = 1.0
    c_inf = sqrt(gamma * p_inf / rho_inf)
    u_inf = M_inf * c_inf
    eos = IdealGasEOS(gamma = gamma, mu = 0.0)
    fv_cfg = ExplicitFVConfig(
        eos = eos,
        ma_limit = 0.3,
        limiter = BarthJespersenLimiter(),
        open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf),
        wall_bc = SlipAdiabaticWallBC(),
    )
    imex_cfg = IMEXConfig(
        fv_cfg;
        shock_dilation_rings = 1,
        picard_iters = 0,
        pcg_rtol = 1.0e-8,
        pcg_atol = 1.0e-13,
        cfl_conv = 0.42,
        cfl_exp = 0.38,
    )

    ws = IMEXWorkspace(backend, n, n_faces)
    state = EulerState(backend, n)
    state_next = EulerState(backend, n)
    prim = PrimitiveState(backend, n)
    initialize_uniform_state!(state, eos, rho_inf, u_inf, 0.0, 0.0, p_inf)

    cx_h = to_host(step_base.centroid_x_mid)
    cy_h = to_host(step_base.centroid_y_mid)
    nose_idx = findall(i -> abs(cy_h[i]) < 0.04 && cx_h[i] < -R && cx_h[i] > -R - 0.04, 1:n)
    ftag_h = to_host(step_base.graph_mid.face_tag)

    n_frames = 200
    t_end = 0.72
    frame_times = [t_end * (k / (n_frames - 1)) for k in 0:(n_frames - 1)]
    frames = Vector{Matrix{UInt8}}(undef, n_frames)

    t_cur = 0.0
    step_idx = 0
    next_frame = 1
    last_dt = 0.0
    last_cfl_a = 0.0
    last_max_th = 0.0
    last_max_psi = 0.0
    last_pcg = 0
    last_bal_err = 0.0

    function capture_frame!(fidx::Int)
        conserved_to_primitive!(prim, state, eos)
        synchronize_backend(backend)
        p_h = to_host(prim.p)
        th_h = to_host(view(ws.theta, 1:n_faces))
        ps_h = to_host(view(ws.psi_shock, 1:n_faces))
        cell_th, cell_ps = compute_cell_sensor_projections(step_base.graph_mid, th_h, ps_h)
        p_stag = isempty(nose_idx) ? maximum(p_h) : maximum(p_h[nose_idx])
        frames[fidx] = render_m5_frame(
            polys_x, polys_y, p_h, cell_th, cell_ps,
            domain, cyl,
            t_cur, step_idx, last_dt, last_cfl_a, last_max_th, last_max_psi,
            p_stag, last_pcg, last_bal_err,
        )
    end

    capture_frame!(1)
    next_frame = 2

    while next_frame <= n_frames && step_idx < 1200
        dt_step = compute_imex_dt(state, step_base, imex_cfg; workspace = ws, t = t_cur, dt_max = 0.02)
        step_cur = with_dt(step_base, dt_step)
        tot0 = compute_conserved_totals(state, step_cur.vol_start)
        res = advance_imex_step!(state_next, state, step_cur, imex_cfg; workspace = ws, t = t_cur)
        tot1 = compute_conserved_totals(state_next, step_cur.vol_end)

        fE_a = to_host(view(ws.fv_ws.flux_rhoE, 1:n_faces))
        fE_b = to_host(view(ws.corr_rhoE, 1:n_faces))
        open_flux_E = 0.0
        @inbounds for f in 1:n_faces
            if ftag_h[f] == FACE_OPEN
                open_flux_E += fE_a[f] + fE_b[f]
            end
        end
        last_bal_err = abs((tot1.energy - tot0.energy) + dt_step * open_flux_E) / abs(tot0.energy)

        copy_state!(state, state_next)
        t_cur += dt_step
        step_idx += 1
        last_dt = dt_step
        last_cfl_a = res.max_cfl_a
        last_max_th = res.max_theta
        last_max_psi = res.max_psi_shock
        last_pcg = Int(res.total_pcg_iters)

        while next_frame <= n_frames && t_cur >= frame_times[next_frame] - 1.0e-12
            capture_frame!(next_frame)
            if next_frame % 40 == 0 || next_frame == n_frames
                @printf(
                    "Frame %3d/%3d | t=%.3f step=%3d dt=%.4f CFL_a=%.2f max_theta=%.2f max_psi=%.2f PCG=%d dE/E=%.1e\n",
                    next_frame, n_frames, t_cur, step_idx, last_dt, last_cfl_a, last_max_th, last_max_psi, last_pcg, last_bal_err,
                )
            end
            next_frame += 1
        end
    end

    while next_frame <= n_frames
        capture_frame!(next_frame)
        next_frame += 1
    end

    out_gif = joinpath(@__DIR__, "..", "docs", "media", "m5_bow_shock_imex.gif")
    out_vtk = joinpath(@__DIR__, "..", "docs", "media", "m5_bow_shock_final.vtkhdf")
    pal = build_m5_palette()
    write_gif_animation(out_gif, frames, pal; delay_cs = 5)

    conserved_to_primitive!(prim, state, eos)
    synchronize_backend(backend)
    th_h = to_host(view(ws.theta, 1:n_faces))
    ps_h = to_host(view(ws.psi_shock, 1:n_faces))
    cell_th, cell_ps = compute_cell_sensor_projections(step_base.graph_mid, th_h, ps_h)
    write_vtkhdf_polyhedra(
        out_vtk,
        poly_ws,
        poly_m,
        gx,
        gy,
        gz,
        state,
        eos;
        time = t_cur,
        extra_cell_scalars = (
            theta_imex = cell_th,
            psi_shock = cell_ps,
        ),
    )

    elapsed = time() - t_wall0
    @printf("Done in %.1fs! Wrote %s (%.2f MB) and %s\n", elapsed, out_gif, filesize(out_gif) / 1.0e6, out_vtk)
end

main()
