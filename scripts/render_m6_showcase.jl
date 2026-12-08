using CUDA
using KernelAbstractions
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
    '%' => UInt8[0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
    '_' => UInt8[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f],
    '&' => UInt8[0x0c, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0d],
    '~' => UInt8[0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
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

function build_m6_palette()
    pressure_map = NTuple{4, Float64}[
        (0.00, 14.0, 22.0, 48.0),
        (0.14, 24.0, 40.0, 96.0),
        (0.32, 68.0, 32.0, 128.0),
        (0.50, 152.0, 42.0, 102.0),
        (0.68, 220.0, 82.0, 56.0),
        (0.84, 250.0, 158.0, 36.0),
        (0.95, 254.0, 220.0, 98.0),
        (1.00, 255.0, 255.0, 212.0),
    ]

    pal = Vector{UInt8}(undef, 256 * 3)
    for i in 0:229
        r, g, b = lerp_rgb_stops(i / 229.0, pressure_map)
        pal[3 * i + 1] = r
        pal[3 * i + 2] = g
        pal[3 * i + 3] = b
    end

    ui_colors = NTuple{3, UInt8}[
        (0x09, 0x0d, 0x14), # 230 COL_VOID
        (0x11, 0x16, 0x20), # 231 COL_BG
        (0x16, 0x1c, 0x28), # 232 COL_HDR
        (0x28, 0x32, 0x42), # 233 COL_BORDER
        (0x1c, 0x26, 0x38), # 234 COL_GRID
        (0x24, 0x33, 0x4d), # 235 COL_EDGE
        (0x3a, 0x44, 0x54), # 236 COL_CYL_FILL
        (0xc8, 0xd4, 0xe4), # 237 COL_CYL_RIM
        (0xe6, 0xed, 0xf3), # 238 COL_TEXT
        (0x42, 0xe3, 0xff), # 239 COL_CYAN (virtual-ambient frontier)
        (0x88, 0x95, 0xa8), # 240 COL_MUTED
        (0x46, 0xd4, 0x6b), # 241 COL_GREEN (spawn / DOF curve)
        (0xff, 0xff, 0xff), # 242 COL_WHITE
        (0xff, 0x9d, 0x3b), # 243 COL_ORANGE
        (0xff, 0xd8, 0x66), # 244 COL_GOLD
        (0x18, 0x23, 0x36), # 245 COL_PLOT_BG
    ]
    for (k, (r, g, b)) in enumerate(ui_colors)
        idx = 229 + k
        pal[3 * idx + 1] = r
        pal[3 * idx + 2] = g
        pal[3 * idx + 3] = b
    end
    for idx in 246:255
        pal[3 * idx + 1] = 0x00
        pal[3 * idx + 2] = 0x00
        pal[3 * idx + 3] = 0x00
    end
    return pal
end

const COL_VOID     = UInt8(230)
const COL_BG       = UInt8(231)
const COL_HDR      = UInt8(232)
const COL_BORDER   = UInt8(233)
const COL_GRID     = UInt8(234)
const COL_EDGE     = UInt8(235)
const COL_CYL_FILL = UInt8(236)
const COL_CYL_RIM  = UInt8(237)
const COL_TEXT     = UInt8(238)
const COL_CYAN     = UInt8(239)
const COL_MUTED    = UInt8(240)
const COL_GREEN    = UInt8(241)
const COL_WHITE    = UInt8(242)
const COL_ORANGE   = UInt8(243)
const COL_GOLD     = UInt8(244)
const COL_PLOT_BG  = UInt8(245)

@inline function set_px!(img::Matrix{UInt8}, x::Int, y::Int, col::UInt8)
    w, h = size(img)
    if 1 <= x <= w && 1 <= y <= h
        @inbounds img[x, y] = col
    end
end

@inline function set_px_clipped!(
    img::Matrix{UInt8},
    x::Int,
    y::Int,
    col::UInt8,
    cx0::Int,
    cy0::Int,
    cx1::Int,
    cy1::Int,
)
    if cx0 <= x <= cx1 && cy0 <= y <= cy1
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

function draw_line_clipped!(
    img::Matrix{UInt8},
    x0::Int,
    y0::Int,
    x1::Int,
    y1::Int,
    col::UInt8,
    cx0::Int,
    cy0::Int,
    cx1::Int,
    cy1::Int;
    thick::Bool = false,
)
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = x0 < x1 ? 1 : -1
    sy = y0 < y1 ? 1 : -1
    err = dx + dy
    x = x0
    y = y0
    while true
        set_px_clipped!(img, x, y, col, cx0, cy0, cx1, cy1)
        if thick
            set_px_clipped!(img, x + 1, y, col, cx0, cy0, cx1, cy1)
            set_px_clipped!(img, x, y + 1, col, cx0, cy0, cx1, cy1)
        end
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

function draw_circle_filled_clipped!(
    img::Matrix{UInt8},
    cx::Float64,
    cy::Float64,
    rad::Float64,
    fill_col::UInt8,
    rim_col::UInt8,
    clip_x0::Int,
    clip_y0::Int,
    clip_x1::Int,
    clip_y1::Int,
)
    x0 = max(clip_x0, floor(Int, cx - rad - 2))
    x1 = min(clip_x1, ceil(Int, cx + rad + 2))
    y0 = max(clip_y0, floor(Int, cy - rad - 2))
    y1 = min(clip_y1, ceil(Int, cy + rad + 2))
    r_in_sq = max(rad - 1.5, 0.0)^2
    r_out_sq = (rad + 0.7)^2
    for y in y0:y1, x in x0:x1
        dx = Float64(x) + 0.5 - cx
        dy = Float64(y) + 0.5 - cy
        d2 = dx * dx + dy * dy
        if d2 <= r_in_sq
            @inbounds img[x, y] = fill_col
        elseif d2 <= r_out_sq
            @inbounds img[x, y] = rim_col
        end
    end
end

function draw_dashed_circle_clipped!(
    img::Matrix{UInt8},
    cx::Float64,
    cy::Float64,
    rad::Float64,
    col::UInt8,
    clip_x0::Int,
    clip_y0::Int,
    clip_x1::Int,
    clip_y1::Int,
)
    n_seg = 72
    for k in 0:(n_seg - 1)
        isodd(k) && continue
        th0 = 2.0 * pi * k / n_seg
        th1 = 2.0 * pi * (k + 0.65) / n_seg
        x0 = round(Int, cx + rad * cos(th0))
        y0 = round(Int, cy + rad * sin(th0))
        x1 = round(Int, cx + rad * cos(th1))
        y1 = round(Int, cy + rad * sin(th1))
        draw_line_clipped!(img, x0, y0, x1, y1, col, clip_x0, clip_y0, clip_x1, clip_y1)
    end
end

function extract_top_face_polygons_and_tags(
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
    ptag_h = to_host(ws.plane_tag)
    vx_h = to_host(ws.vert_x)
    vy_h = to_host(ws.vert_y)
    vp1_h = to_host(ws.vert_p1)
    vp2_h = to_host(ws.vert_p2)
    vp3_h = to_host(ws.vert_p3)
    fa_h = to_host(metrics.face_active)

    polys_x = Vector{Vector{Float64}}(undef, n_cells)
    polys_y = Vector{Vector{Float64}}(undef, n_cells)
    edge_tags = Vector{Vector{UInt8}}(undef, n_cells)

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
        et = UInt8[]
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
                push!(et, ptag_h[c, curr_r])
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
                    push!(et, ptag_h[c, next_r])
                    curr_r = next_r
                end
            end
        end
        polys_x[c] = px
        polys_y[c] = py
        edge_tags[c] = et
    end
    return polys_x, polys_y, edge_tags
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
        write(io, UInt8(230))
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

function render_voronoi_panel!(
    img::Matrix{UInt8},
    polys_x::Vector{Vector{Float64}},
    polys_y::Vector{Vector{Float64}},
    edge_tags::Vector{Vector{UInt8}},
    p_vals::Vector{Float64},
    p_inf::Float64,
    x_cyl::Float64,
    R_cyl::Float64,
    r_init_collar::Float64,
    wx0::Float64,
    wx1::Float64,
    wy0::Float64,
    wy1::Float64,
    px0::Int,
    py0::Int,
    px1::Int,
    py1::Int;
    draw_init_collar::Bool = false,
    draw_grid::Bool = true,
    thick_frontier::Bool = false,
    min_edge_px::Float64 = 0.0,
)
    fill_rect!(img, px0, py0, px1, py1, COL_VOID)
    pw = Float64(px1 - px0)
    ph = Float64(py1 - py0)
    sx = pw / (wx1 - wx0)
    sy = ph / (wy1 - wy0)

    to_px_x(x) = px0 + (x - wx0) * sx
    to_px_y(y) = py1 - (y - wy0) * sy

    if draw_grid
        d_step = 2.0 * R_cyl
        xg = ceil(wx0 / d_step) * d_step
        while xg < wx1
            ix = round(Int, to_px_x(xg))
            for y in py0:4:py1
                set_px_clipped!(img, ix, y, COL_GRID, px0, py0, px1, py1)
            end
            xg += d_step
        end
        yg = ceil(wy0 / d_step) * d_step
        while yg < wy1
            iy = round(Int, to_px_y(yg))
            for x in px0:4:px1
                set_px_clipped!(img, x, iy, COL_GRID, px0, py0, px1, py1)
            end
            yg += d_step
        end
    end

    if draw_init_collar
        draw_dashed_circle_clipped!(
            img,
            to_px_x(0.0),
            to_px_y(0.0),
            r_init_collar * sx,
            COL_MUTED,
            px0, py0, px1, py1,
        )
    end

    buf_x = Float64[]
    buf_y = Float64[]
    n_cells = length(polys_x)

    for c in 1:n_cells
        xs = polys_x[c]
        ys = polys_y[c]
        nv = length(xs)
        nv < 3 && continue
        resize!(buf_x, nv)
        resize!(buf_y, nv)
        x_lo = 1.0e18; x_hi = -1.0e18; y_lo = 1.0e18; y_hi = -1.0e18
        for k in 1:nv
            bx = to_px_x(xs[k])
            by = to_px_y(ys[k])
            buf_x[k] = bx
            buf_y[k] = by
            x_lo = min(x_lo, bx); x_hi = max(x_hi, bx)
            y_lo = min(y_lo, by); y_hi = max(y_hi, by)
        end
        if x_hi < px0 || x_lo > px1 || y_hi < py0 || y_lo > py1
            continue
        end
        p_norm = clamp((log(max(p_vals[c] / p_inf, 0.30)) - log(0.30)) / (log(8.0) - log(0.30)), 0.0, 1.0)
        col = UInt8(round(Int, p_norm * 229.0))
        fill_convex_poly!(img, buf_x, buf_y, nv, col, px0, py0, px1, py1)
        if (x_hi - x_lo) >= min_edge_px || (y_hi - y_lo) >= min_edge_px
            for k in 1:nv
                kn = k == nv ? 1 : k + 1
                draw_line_clipped!(
                    img,
                    round(Int, buf_x[k]), round(Int, buf_y[k]),
                    round(Int, buf_x[kn]), round(Int, buf_y[kn]),
                    COL_EDGE,
                    px0, py0, px1, py1,
                )
            end
        end
    end

    for c in 1:n_cells
        xs = polys_x[c]
        ys = polys_y[c]
        et = edge_tags[c]
        nv = length(xs)
        nv < 3 && continue
        for k in 1:nv
            if et[k] == FACE_OPEN
                kn = k == nv ? 1 : k + 1
                draw_line_clipped!(
                    img,
                    round(Int, to_px_x(xs[k])), round(Int, to_px_y(ys[k])),
                    round(Int, to_px_x(xs[kn])), round(Int, to_px_y(ys[kn])),
                    COL_CYAN,
                    px0, py0, px1, py1;
                    thick = thick_frontier,
                )
            end
        end
    end

    draw_circle_filled_clipped!(
        img,
        to_px_x(x_cyl),
        to_px_y(0.0),
        R_cyl * sx,
        COL_CYL_FILL,
        COL_CYL_RIM,
        px0, py0, px1, py1,
    )
    draw_rect_border!(img, px0, py0, px1, py1, COL_BORDER)
end

function render_frame(
    polys_x::Vector{Vector{Float64}},
    polys_y::Vector{Vector{Float64}},
    edge_tags::Vector{Vector{UInt8}},
    p_vals::Vector{Float64},
    p_inf::Float64,
    x_cyl::Float64,
    R_cyl::Float64,
    r_init_collar::Float64,
    t_cur::Float64,
    frame_idx::Int,
    n_frames::Int,
    dof_hist::Vector{Int},
    cum_spawned::Int,
    cum_pruned::Int,
    cum_merged::Int,
    max_front_err::Float64,
)
    W = 960
    H = 472
    img = fill(COL_BG, W, H)

    fill_rect!(img, 1, 1, W, 38, COL_HDR)
    draw_line_clipped!(img, 1, 39, W, 39, COL_BORDER, 1, 1, W, H)
    draw_text!(img, 14, 9, "typhoon M6: ZERO-OUTER-BOX FLIGHT (Ma=2.2, h0=0.016, DEADBAND + WAKE COARSEN)", COL_TEXT; scale = 1)
    draw_text!(img, 14, 23, @sprintf("t=%.3f  flight=%4.1f D  N=%d  spawn=%d  prune=%d  merge=%d  lead_dp/p=%.1e", t_cur, x_cyl / (2.0 * R_cyl), length(p_vals), cum_spawned, cum_pruned, cum_merged, max_front_err), COL_CYAN; scale = 1)

    # Left: Fixed World-Frame Unbounded Void Panel (620 x 360)
    wx_p0, wy_p0, wx_p1, wy_p1 = 12, 56, 632, 416
    draw_text!(img, wx_p0, 44, "FIXED WORLD CAMERA (UNBOUNDED VOID - ZERO OUTER BOX)  [grid = 1 D]", COL_MUTED; scale = 1)
    render_voronoi_panel!(
        img, polys_x, polys_y, edge_tags, p_vals, p_inf,
        x_cyl, R_cyl, r_init_collar,
        -1.35, 5.25, -1.91, 1.91,
        wx_p0, wy_p0, wx_p1, wy_p1;
        draw_init_collar = true,
        draw_grid = true,
        thick_frontier = true,
        min_edge_px = 5.5,
    )
    draw_text!(img, wx_p0 + 8, wy_p1 - 14, "CYAN = FACE_OPEN VIRTUAL-AMBIENT FRONTIER   DASHED = t=0 STARTER COLLAR", COL_MUTED; scale = 1)

    # Top-Right: Body-Tracking Close-Up Panel (304 x 216)
    zx_p0, zy_p0, zx_p1, zy_p1 = 644, 56, 948, 272
    draw_text!(img, zx_p0, 44, "SURFACE ZOOM (h0=0.016, ~70 CELLS/CIRC)", COL_MUTED; scale = 1)
    render_voronoi_panel!(
        img, polys_x, polys_y, edge_tags, p_vals, p_inf,
        x_cyl, R_cyl, r_init_collar,
        x_cyl - 0.50, x_cyl + 0.36, -0.305, 0.305,
        zx_p0, zy_p0, zx_p1, zy_p1;
        draw_init_collar = false,
        draw_grid = false,
        thick_frontier = false,
        min_edge_px = 0.0,
    )

    # Bottom-Right: Live DOF Sparkline + Colorbar (304 x 130)
    px_p0, py_p0, px_p1, py_p1 = 644, 286, 948, 416
    fill_rect!(img, px_p0, py_p0, px_p1, py_p1, COL_PLOT_BG)
    draw_rect_border!(img, px_p0, py_p0, px_p1, py_p1, COL_BORDER)
    draw_text!(img, px_p0 + 8, py_p0 + 7, "BOUNDED ACTIVE DOFs vs TIME (15:1 GRADED)", COL_TEXT; scale = 1)
    draw_text!(img, px_p0 + 8, py_p0 + 19, @sprintf("NOW: %d cells (UNIFORM BOX ~ 98000)", dof_hist[end]), COL_GREEN; scale = 1)

    plot_x0, plot_y0, plot_x1, plot_y1 = px_p0 + 10, py_p0 + 34, px_p1 - 10, py_p1 - 12
    draw_rect_border!(img, plot_x0, plot_y0, plot_x1, plot_y1, COL_GRID)
    y_max_dof = max(1400, maximum(dof_hist) + 150)
    for k in 2:length(dof_hist)
        xa = plot_x0 + round(Int, (k - 2) / max(1, n_frames - 1) * (plot_x1 - plot_x0))
        xb = plot_x0 + round(Int, (k - 1) / max(1, n_frames - 1) * (plot_x1 - plot_x0))
        ya = plot_y1 - round(Int, clamp(dof_hist[k - 1] / y_max_dof, 0.0, 1.0) * (plot_y1 - plot_y0))
        yb = plot_y1 - round(Int, clamp(dof_hist[k] / y_max_dof, 0.0, 1.0) * (plot_y1 - plot_y0))
        draw_line_clipped!(img, xa, ya, xb, yb, COL_GREEN, plot_x0, plot_y0, plot_x1, plot_y1; thick = true)
    end

    # Footer Colorbar (Pressure p / p_inf)
    cb_x0, cb_y0, cb_x1, cb_y1 = 12, 434, 632, 450
    draw_text!(img, 12, 422, "NORMALIZED PRESSURE p / p_inf (LOG SCALE: 0.30 -> 8.0)", COL_MUTED; scale = 1)
    for x in cb_x0:cb_x1
        t = (x - cb_x0) / max(1, cb_x1 - cb_x0)
        c = UInt8(round(Int, t * 229.0))
        for y in cb_y0:cb_y1
            @inbounds img[x, y] = c
        end
    end
    draw_rect_border!(img, cb_x0, cb_y0, cb_x1, cb_y1, COL_BORDER)
    draw_text!(img, cb_x0, 455, "0.30", COL_MUTED; scale = 1)
    draw_text!(img, cb_x0 + 215, 455, "1.00 (p_inf)", COL_MUTED; scale = 1)
    draw_text!(img, cb_x0 + 445, 455, "4.0", COL_MUTED; scale = 1)
    draw_text!(img, cb_x1 - 24, 455, "8.0+", COL_GOLD; scale = 1)
    draw_text!(img, 644, 436, "RTX 4080 | PURE JULIA KA", COL_MUTED; scale = 1)
    draw_text!(img, 644, 450, @sprintf("FRAME %03d / %03d (20 FPS, 10.0s)", frame_idx, n_frames), COL_TEXT; scale = 1)

    return img
end

function run_m6_showcase()
    t0_wall = time()
    backend = default_backend()
    println("Running M6 unbounded flight showcase on backend: $(typeof(backend))")

    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.0, Pr = 0.72)
    rho_inf = 1.0
    p_inf = 1.0
    c_inf = eos_sound_speed(eos, rho_inf, p_inf)
    Ma_flight = 2.2
    U_body = Ma_flight * c_inf
    R_cyl = 0.18
    dom = unbounded_slab_domain(0.0, 0.04; z_tag = FACE_PERIODIC)

    cfg = ActiveSetConfig(
        h0 = 0.016,
        growth_rate = 0.22,
        h_max = 0.24,
        collar_layers = 5,
        guard_hops = 2,
        prune_deadband_hops = 2,
        eps_grow = 4.0e-3,
        eps_prune = 1.6e-3,
        prune_hyst_steps = 3,
        far_coarsen_factor = 0.52,
        max_wake_distance = 4.8 * (2.0 * R_cyl),
        lloyd_sweeps = 2,
    )
    ref = ActiveSetReference(rho_inf, 0.0, 0.0, 0.0, p_inf, eos; L_ref = 2.0 * R_cyl, U_ref = U_body)

    x_cyl = 0.0
    sdf_cur = CylinderObstacleSDF(x_cyl, 0.0, 0.02, 0.0, 0.0, 1.0, R_cyl)
    active = bootstrap_active_collar(backend, sdf_cur, dom, cfg)
    r_init_collar = maximum(hypot.(to_host(active.gen_x), to_host(active.gen_y)))
    state = EulerState(backend, length(active))
    initialize_uniform_state!(state, eos, rho_inf, 0.0, 0.0, 0.0, p_inf)

    fv_cfg = ExplicitFVConfig(
        eos = eos,
        limiter = BarthJespersenLimiter(),
        open_bc = UniformOpenBC(rho_inf, 0.0, 0.0, 0.0, p_inf),
        wall_bc = SlipAdiabaticWallBC(),
    )

    n_frames = 200
    substeps_per_frame = 4
    dt = 0.0020
    t_cur = 0.0
    palette = build_m6_palette()
    frames = Vector{Matrix{UInt8}}(undef, n_frames)
    dof_hist = Int[]
    cum_spawned = 0
    cum_pruned = 0
    cum_merged = 0
    max_front_err_all = 0.0

    for f_idx in 1:n_frames
        if f_idx > 1
            for sub in 1:substeps_per_frame
                x_next = x_cyl + U_body * dt
                sdf_next = CylinderObstacleSDF(x_next, 0.0, 0.02, 0.0, 0.0, 1.0, R_cyl)
                n = length(active)

                step_ref = build_active_static_step(active, dt, dom; sdf = sdf_cur)
                prim = PrimitiveState(backend, n)
                conserved_to_primitive!(prim, state, eos)

                cx_h = to_host(step_ref.centroid_x_mid)
                cy_h = to_host(step_ref.centroid_y_mid)
                cz_h = to_host(step_ref.centroid_z_mid)
                gx_h = to_host(active.gen_x)
                gy_h = to_host(active.gen_y)
                gz_h = to_host(active.gen_z)
                ch_h = to_host(active.cell_h)
                u_h = to_host(prim.u)
                v_h = to_host(prim.v)
                w_h = to_host(prim.w)

                vx_h = Vector{Float64}(undef, n)
                vy_h = Vector{Float64}(undef, n)
                vz_h = Vector{Float64}(undef, n)
                inv_dt = 1.0 / dt
                for i in 1:n
                    dx = 0.22 * (cx_h[i] - gx_h[i])
                    dy = 0.22 * (cy_h[i] - gy_h[i])
                    dz = 0.22 * (cz_h[i] - gz_h[i])
                    dmag = sqrt(dx * dx + dy * dy + dz * dz)
                    dcap = 0.22 * ch_h[i]
                    if dmag > dcap && dmag > 0.0
                        sc = dcap / dmag
                        dx *= sc; dy *= sc; dz *= sc
                    end
                    vx_h[i] = u_h[i] + dx * inv_dt
                    vy_h[i] = v_h[i] + dy * inv_dt
                    vz_h[i] = w_h[i] + dz * inv_dt
                end

                step = build_active_moving_step(
                    active,
                    to_device(backend, vx_h),
                    to_device(backend, vy_h),
                    to_device(backend, vz_h),
                    dt, dom;
                    sdf_start = sdf_cur,
                    sdf_end = sdf_next,
                    wall_margin = 0.25 * cfg.h0,
                )
                state_next = EulerState(backend, n)
                advance_explicit_fv_step!(state_next, state, step, fv_cfg)
                commit_active_motion!(active, step)

                if sub == substeps_per_frame
                    state, astats = adapt_active_set!(
                        active, state_next, eos, ref, dom, sdf_next, cfg;
                        step = step,
                        enable_spawn = true,
                        enable_prune = true,
                        enable_sliver_cull = true,
                        enable_body_refine = true,
                        enable_far_coarsen = true,
                    )
                    cum_spawned += Int(astats.n_spawned)
                    cum_pruned += Int(astats.n_pruned)
                    cum_merged += Int(astats.n_slivers_merged)
                else
                    state = state_next
                end
                x_cyl = x_next
                sdf_cur = sdf_next
                t_cur += dt
            end
        end

        n_now = length(active)
        push!(dof_hist, n_now)
        ws = PolyhedronWorkspace(backend, n_now; max_planes = DEFAULT_MAX_PLANES, max_vertices = 128)
        metrics = PolyhedronMetrics(backend, n_now; max_planes = DEFAULT_MAX_PLANES)
        status = zeros_device(backend, Int32, n_now)
        h_max_cur = Float64(maximum(active.cell_h))
        build_voronoi_cells!(
            ws, metrics, status,
            active.gen_x, active.gen_y, active.gen_z, dom;
            sdf = sdf_cur,
            mirror_band = 3.5 * h_max_cur,
            ambient_x = active.amb_x,
            ambient_y = active.amb_y,
            ambient_z = active.amb_z,
            init_radius = max(12.0 * h_max_cur, 1.0),
        )
        synchronize_backend(backend)

        prim_now = PrimitiveState(backend, n_now)
        conserved_to_primitive!(prim_now, state, eos)
        p_h = to_host(prim_now.p)
        polys_x, polys_y, edge_tags = extract_top_face_polygons_and_tags(ws, metrics, active.gen_x, active.gen_y)

        gx_now_h = to_host(active.gen_x)
        front_err = 0.0
        for c in 1:n_now
            gx_now_h[c] < x_cyl && continue
            et = edge_tags[c]
            has_open = false
            for tag in et
                if tag == FACE_OPEN
                    has_open = true
                    break
                end
            end
            if has_open
                front_err = max(front_err, abs(p_h[c] - p_inf) / p_inf)
            end
        end
        max_front_err_all = max(max_front_err_all, front_err)

        frames[f_idx] = render_frame(
            polys_x, polys_y, edge_tags, p_h, p_inf,
            x_cyl, R_cyl, r_init_collar,
            t_cur, f_idx, n_frames, dof_hist,
            cum_spawned, cum_pruned, cum_merged, front_err,
        )

        if f_idx == 1 || f_idx % 25 == 0 || f_idx == n_frames
            @printf(
                "Frame %3d/%d | t=%.3f | x/D=%4.1f | N=%4d | sp=%4d | pr=%4d | mg=%4d | xmin=%5.2f | max_p=%.2f | lead_err=%.2e\n",
                f_idx, n_frames, t_cur, x_cyl / (2.0 * R_cyl), n_now,
                cum_spawned, cum_pruned, cum_merged, minimum(gx_now_h), maximum(p_h), front_err,
            )
        end

        if f_idx == n_frames
            is_front_f = Float64[any(==(FACE_OPEN), edge_tags[c]) ? 1.0 : 0.0 for c in 1:n_now]
            vtk_path = joinpath(@__DIR__, "..", "docs", "media", "m6_unbounded_flight_final.vtkhdf")
            write_vtkhdf_polyhedra(
                vtk_path, ws, metrics, active.gen_x, active.gen_y, active.gen_z, state, eos;
                time = t_cur,
                extra_cell_scalars = (cell_h = to_host(active.cell_h), is_frontier = is_front_f),
            )
            println("Saved VTKHDF: $vtk_path")
        end
    end

    gif_path = joinpath(@__DIR__, "..", "docs", "media", "m6_unbounded_flight.gif")
    write_gif_animation(gif_path, frames, palette; delay_cs = 5)
    println("Saved 10s GIF: $gif_path ($(round(filesize(gif_path)/1024, digits=1)) KB)")

    mid_path = joinpath(@__DIR__, "..", "docs", "media", "m6_keyframe_mid.gif")
    late_path = joinpath(@__DIR__, "..", "docs", "media", "m6_keyframe_late.gif")
    write_gif_animation(mid_path, [frames[100]], palette; delay_cs = 100)
    write_gif_animation(late_path, [frames[n_frames]], palette; delay_cs = 100)

    elapsed = time() - t0_wall
    @printf("Completed M6 showcase in %.1fs | max_front_err=%.2e | final N=%d | spawned=%d | pruned=%d\n",
        elapsed, max_front_err_all, dof_hist[end], cum_spawned, cum_pruned)
end

run_m6_showcase()
