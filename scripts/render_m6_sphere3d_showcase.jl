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

const P_CMAP_COUNT = 200
const SPHERE_RAMP_START = 200
const SPHERE_RAMP_COUNT = 24

const COL_VOID       = UInt8(224)
const COL_BG         = UInt8(225)
const COL_HDR        = UInt8(226)
const COL_BORDER     = UInt8(227)
const COL_GRID       = UInt8(228)
const COL_FLOOR_GRID = UInt8(229)
const COL_EDGE       = UInt8(230)
const COL_EDGE_V     = UInt8(231)
const COL_BODY_FILL  = UInt8(232)
const COL_BODY_RIM   = UInt8(233)
const COL_TEXT       = UInt8(234)
const COL_CYAN       = UInt8(235)
const COL_MUTED      = UInt8(236)
const COL_GREEN      = UInt8(237)
const COL_WHITE      = UInt8(238)
const COL_ORANGE     = UInt8(239)
const COL_GOLD       = UInt8(240)
const COL_PLOT_BG    = UInt8(241)
const COL_MAGENTA    = UInt8(242)
const COL_SLICE_RING = UInt8(243)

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

function build_sphere3d_palette()
    pressure_map = NTuple{4, Float64}[
        (0.00, 10.0, 16.0, 42.0),
        (0.14, 18.0, 34.0, 86.0),
        (0.30, 32.0, 50.0, 124.0),
        (0.46, 86.0, 38.0, 134.0),
        (0.62, 166.0, 46.0, 102.0),
        (0.76, 228.0, 88.0, 52.0),
        (0.89, 252.0, 168.0, 40.0),
        (0.96, 255.0, 226.0, 108.0),
        (1.00, 255.0, 255.0, 224.0),
    ]
    sphere_ramp = NTuple{4, Float64}[
        (0.00, 28.0, 36.0, 48.0),
        (0.28, 62.0, 76.0, 96.0),
        (0.60, 122.0, 140.0, 162.0),
        (0.84, 194.0, 208.0, 224.0),
        (1.00, 248.0, 252.0, 255.0),
    ]

    pal = zeros(UInt8, 256 * 3)
    for i in 0:(P_CMAP_COUNT - 1)
        r, g, b = lerp_rgb_stops(i / Float64(P_CMAP_COUNT - 1), pressure_map)
        pal[3 * i + 1] = r
        pal[3 * i + 2] = g
        pal[3 * i + 3] = b
    end
    for i in 0:(SPHERE_RAMP_COUNT - 1)
        idx = SPHERE_RAMP_START + i
        r, g, b = lerp_rgb_stops(i / Float64(SPHERE_RAMP_COUNT - 1), sphere_ramp)
        pal[3 * idx + 1] = r
        pal[3 * idx + 2] = g
        pal[3 * idx + 3] = b
    end

    ui_colors = NTuple{3, UInt8}[
        (0x08, 0x0c, 0x13),
        (0x10, 0x15, 0x1f),
        (0x15, 0x1b, 0x27),
        (0x2a, 0x35, 0x47),
        (0x1b, 0x25, 0x36),
        (0x1f, 0x2b, 0x40),
        (0x1e, 0x2c, 0x44),
        (0x28, 0x39, 0x56),
        (0x3e, 0x4a, 0x5c),
        (0xd0, 0xdc, 0xec),
        (0xe6, 0xed, 0xf3),
        (0x42, 0xe3, 0xff),
        (0x88, 0x95, 0xa8),
        (0x46, 0xd4, 0x6b),
        (0xff, 0xff, 0xff),
        (0xff, 0x9d, 0x3b),
        (0xff, 0xd8, 0x66),
        (0x16, 0x20, 0x32),
        (0xe8, 0x5d, 0xc8),
        (0x52, 0xc4, 0x9a),
    ]
    for (k, (r, g, b)) in enumerate(ui_colors)
        idx = 223 + k
        pal[3 * idx + 1] = r
        pal[3 * idx + 2] = g
        pal[3 * idx + 3] = b
    end
    return pal
end

@inline function pressure_to_color(p_val::Float64, p_inf::Float64)
    p_lo = 0.16
    p_hi = 7.20
    t = clamp((log(max(p_val / p_inf, p_lo)) - log(p_lo)) / (log(p_hi) - log(p_lo)), 0.0, 1.0)
    return UInt8(round(Int, t * Float64(P_CMAP_COUNT - 1)))
end

@inline function set_px!(img::Matrix{UInt8}, x::Int, y::Int, col::UInt8)
    w, h = size(img)
    if 1 <= x <= w && 1 <= y <= h
        @inbounds img[x, y] = col
    end
end

@inline function set_px_clipped!(
    img::Matrix{UInt8}, x::Int, y::Int, col::UInt8,
    cx0::Int, cy0::Int, cx1::Int, cy1::Int,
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
    img::Matrix{UInt8}, x0::Int, y0::Int, x1::Int, y1::Int, col::UInt8,
    cx0::Int, cy0::Int, cx1::Int, cy1::Int; thick::Bool = false,
)
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = x0 < x1 ? 1 : -1
    sy = y0 < y1 ? 1 : -1
    err = dx + dy
    x = x0; y = y0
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

function fill_convex_poly_2d!(
    img::Matrix{UInt8}, px::Vector{Float64}, py::Vector{Float64}, n::Int, col::UInt8,
    clip_x0::Int, clip_y0::Int, clip_x1::Int, clip_y1::Int,
)
    n < 3 && return
    ymin = floor(Int, minimum(@view py[1:n]))
    ymax = ceil(Int, maximum(@view py[1:n]))
    ya = max(clip_y0, ymin); yb = min(clip_y1, ymax)
    ya > yb && return

    @inbounds for y in ya:yb
        yf = Float64(y) + 0.5
        x_lo = 1.0e18; x_hi = -1.0e18; hits = 0
        for i in 1:n
            j = i == n ? 1 : i + 1
            y1 = py[i]; y2 = py[j]
            if (y1 <= yf && y2 > yf) || (y2 <= yf && y1 > yf)
                t = (yf - y1) / (y2 - y1)
                xi = px[i] + t * (px[j] - px[i])
                x_lo = min(x_lo, xi); x_hi = max(x_hi, xi)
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
    img::Matrix{UInt8}, cx::Float64, cy::Float64, rad::Float64,
    fill_col::UInt8, rim_col::UInt8,
    clip_x0::Int, clip_y0::Int, clip_x1::Int, clip_y1::Int,
)
    x0 = max(clip_x0, floor(Int, cx - rad - 2))
    x1 = min(clip_x1, ceil(Int, cx + rad + 2))
    y0 = max(clip_y0, floor(Int, cy - rad - 2))
    y1 = min(clip_y1, ceil(Int, cy + rad + 2))
    r_in_sq = max(rad - 1.5, 0.0)^2
    r_out_sq = (rad + 0.7)^2
    @inbounds for y in y0:y1, x in x0:x1
        dx = Float64(x) + 0.5 - cx
        dy = Float64(y) + 0.5 - cy
        d2 = dx * dx + dy * dy
        if d2 <= r_in_sq
            img[x, y] = fill_col
        elseif d2 <= r_out_sq
            img[x, y] = rim_col
        end
    end
end

function draw_dashed_circle_clipped!(
    img::Matrix{UInt8}, cx::Float64, cy::Float64, rad::Float64, col::UInt8,
    clip_x0::Int, clip_y0::Int, clip_x1::Int, clip_y1::Int,
)
    n_seg = 64
    for k in 0:(n_seg - 1)
        isodd(k) && continue
        th0 = 2.0 * pi * k / n_seg
        th1 = 2.0 * pi * (k + 0.65) / n_seg
        draw_line_clipped!(
            img,
            round(Int, cx + rad * cos(th0)), round(Int, cy + rad * sin(th0)),
            round(Int, cx + rad * cos(th1)), round(Int, cy + rad * sin(th1)),
            col, clip_x0, clip_y0, clip_x1, clip_y1,
        )
    end
end

struct HostVoronoiSnapshot
    n_cells::Int
    gx::Vector{Float64}
    gy::Vector{Float64}
    gz::Vector{Float64}
    n_planes::Vector{Int32}
    n_vertices::Vector{Int32}
    pnx::Matrix{Float64}
    pny::Matrix{Float64}
    pnz::Matrix{Float64}
    ptag::Matrix{UInt8}
    vx::Matrix{Float64}
    vy::Matrix{Float64}
    vz::Matrix{Float64}
    vp1::Matrix{Int32}
    vp2::Matrix{Int32}
    vp3::Matrix{Int32}
    face_active::Matrix{Int32}
    p::Vector{Float64}
end

function capture_host_voronoi_snapshot(
    ws::PolyhedronWorkspace,
    metrics::PolyhedronMetrics,
    gen_x::AbstractVector{Float64},
    gen_y::AbstractVector{Float64},
    gen_z::AbstractVector{Float64},
    p_dev::AbstractVector{Float64},
)
    return HostVoronoiSnapshot(
        Int(ws.n_cells),
        to_host(gen_x),
        to_host(gen_y),
        to_host(gen_z),
        to_host(ws.n_planes),
        to_host(ws.n_vertices),
        to_host(ws.plane_nx),
        to_host(ws.plane_ny),
        to_host(ws.plane_nz),
        to_host(ws.plane_tag),
        to_host(ws.vert_x),
        to_host(ws.vert_y),
        to_host(ws.vert_z),
        to_host(ws.vert_p1),
        to_host(ws.vert_p2),
        to_host(ws.vert_p3),
        to_host(metrics.face_active),
        to_host(p_dev),
    )
end

struct SlicePolygon2D
    cell_idx::Int
    u::Vector{Float64}
    v::Vector{Float64}
    edge_tags::Vector{UInt8}
    p::Float64
end

function clip_polygon_halfplane_2d(
    u_in::Vector{Float64},
    v_in::Vector{Float64},
    tags_in::Vector{UInt8},
    a::Float64,
    b::Float64,
    c_val::Float64,
)
    n = length(u_in)
    n < 3 && return (Float64[], Float64[], UInt8[])
    u_out = Float64[]
    v_out = Float64[]
    tags_out = UInt8[]
    for i in 1:n
        j = i == n ? 1 : i + 1
        ui = u_in[i]; vi = v_in[i]; ti = tags_in[i]
        uj = u_in[j]; vj = v_in[j]
        si = a * ui + b * vi + c_val
        sj = a * uj + b * vj + c_val
        in_i = si >= -1.0e-12
        in_j = sj >= -1.0e-12
        if in_i && in_j
            push!(u_out, ui); push!(v_out, vi); push!(tags_out, ti)
        elseif in_i && !in_j
            push!(u_out, ui); push!(v_out, vi); push!(tags_out, ti)
            t = si / (si - sj)
            push!(u_out, ui + t * (uj - ui))
            push!(v_out, vi + t * (vj - vi))
            push!(tags_out, FACE_INTERIOR)
        elseif !in_i && in_j
            t = si / (si - sj)
            push!(u_out, ui + t * (uj - ui))
            push!(v_out, vi + t * (vj - vi))
            push!(tags_out, ti)
        end
    end
    return (u_out, v_out, tags_out)
end

function slice_voronoi_mesh_plane(
    snap::HostVoronoiSnapshot,
    origin::NTuple{3, Float64},
    axis_u::NTuple{3, Float64},
    axis_v::NTuple{3, Float64},
    normal::NTuple{3, Float64};
    min_v::Float64 = -Inf,
)
    ox, oy, oz = origin
    ux, uy, uz = axis_u
    vx_a, vy_a, vz_a = axis_v
    nx, ny, nz = normal

    polys = SlicePolygon2D[]
    sv = Vector{Float64}(undef, 128)
    face_vs = Int[]
    face_ang = Float64[]
    seg_u1 = Float64[]; seg_v1 = Float64[]
    seg_u2 = Float64[]; seg_v2 = Float64[]
    seg_tag = UInt8[]

    @inbounds for c in 1:snap.n_cells
        nv = Int(snap.n_vertices[c])
        nv < 4 && continue
        gxc = snap.gx[c]; gyc = snap.gy[c]; gzc = snap.gz[c]
        s_min = 1.0e30; s_max = -1.0e30
        for v in 1:nv
            wx = gxc + snap.vx[c, v] - ox
            wy = gyc + snap.vy[c, v] - oy
            wz = gzc + snap.vz[c, v] - oz
            s = wx * nx + wy * ny + wz * nz
            sv[v] = s
            s_min = min(s_min, s)
            s_max = max(s_max, s)
        end
        if s_min > 1.0e-11 || s_max < -1.0e-11
            continue
        end

        empty!(seg_u1); empty!(seg_v1); empty!(seg_u2); empty!(seg_v2); empty!(seg_tag)
        np = Int(snap.n_planes[c])

        for p in 1:np
            snap.face_active[c, p] == Int32(0) && continue
            empty!(face_vs)
            sp_min = 1.0e30; sp_max = -1.0e30
            for v in 1:nv
                if snap.vp1[c, v] == Int32(p) || snap.vp2[c, v] == Int32(p) || snap.vp3[c, v] == Int32(p)
                    push!(face_vs, v)
                    sp_min = min(sp_min, sv[v])
                    sp_max = max(sp_max, sv[v])
                end
            end
            nfv = length(face_vs)
            if nfv < 3 || sp_min > 1.0e-11 || sp_max < -1.0e-11
                continue
            end

            fnx = snap.pnx[c, p]; fny = snap.pny[c, p]; fnz = snap.pnz[c, p]
            tx, ty, tz = abs(fnx) < 0.85 ? (1.0, 0.0, 0.0) : (0.0, 1.0, 0.0)
            b1x = fny * tz - fnz * ty
            b1y = fnz * tx - fnx * tz
            b1z = fnx * ty - fny * tx
            inv_b1 = 1.0 / sqrt(b1x * b1x + b1y * b1y + b1z * b1z)
            b1x *= inv_b1; b1y *= inv_b1; b1z *= inv_b1
            b2x = fny * b1z - fnz * b1y
            b2y = fnz * b1x - fnx * b1z
            b2z = fnx * b1y - fny * b1x

            fcx = 0.0; fcy = 0.0; fcz = 0.0
            for v in face_vs
                fcx += snap.vx[c, v]; fcy += snap.vy[c, v]; fcz += snap.vz[c, v]
            end
            inv_nfv = 1.0 / Float64(nfv)
            fcx *= inv_nfv; fcy *= inv_nfv; fcz *= inv_nfv

            resize!(face_ang, nfv)
            for k in 1:nfv
                v = face_vs[k]
                rx = snap.vx[c, v] - fcx
                ry = snap.vy[c, v] - fcy
                rz = snap.vz[c, v] - fcz
                face_ang[k] = atan(rx * b2x + ry * b2y + rz * b2z, rx * b1x + ry * b1y + rz * b1z)
            end
            for i in 2:nfv
                ai = face_ang[i]; vi = face_vs[i]
                j = i - 1
                while j >= 1 && face_ang[j] > ai
                    face_ang[j + 1] = face_ang[j]
                    face_vs[j + 1] = face_vs[j]
                    j -= 1
                end
                face_ang[j + 1] = ai
                face_vs[j + 1] = vi
            end

            hit_count = 0
            hu1 = 0.0; hv1 = 0.0; hu2 = 0.0; hv2 = 0.0
            for k in 1:nfv
                va = face_vs[k]
                vb = face_vs[k == nfv ? 1 : k + 1]
                sa = sv[va]; sb = sv[vb]
                if (sa <= 0.0 && sb > 0.0) || (sb <= 0.0 && sa > 0.0)
                    t = -sa / (sb - sa)
                    qx = gxc + snap.vx[c, va] + t * (snap.vx[c, vb] - snap.vx[c, va]) - ox
                    qy = gyc + snap.vy[c, va] + t * (snap.vy[c, vb] - snap.vy[c, va]) - oy
                    qz = gzc + snap.vz[c, va] + t * (snap.vz[c, vb] - snap.vz[c, va]) - oz
                    qu = qx * ux + qy * uy + qz * uz
                    qv = qx * vx_a + qy * vy_a + qz * vz_a
                    if hit_count == 0
                        hu1 = qu; hv1 = qv; hit_count = 1
                    elseif hypot(qu - hu1, qv - hv1) > 1.0e-10
                        hu2 = qu; hv2 = qv; hit_count = 2
                        break
                    end
                end
            end
            if hit_count == 2
                push!(seg_u1, hu1); push!(seg_v1, hv1)
                push!(seg_u2, hu2); push!(seg_v2, hv2)
                push!(seg_tag, snap.ptag[c, p])
            end
        end

        n_seg = length(seg_u1)
        n_seg < 3 && continue

        pu = Float64[]; pv = Float64[]
        for k in 1:n_seg
            for (qu, qv) in ((seg_u1[k], seg_v1[k]), (seg_u2[k], seg_v2[k]))
                dup = false
                for m in 1:length(pu)
                    if hypot(qu - pu[m], qv - pv[m]) < 1.0e-9
                        dup = true
                        break
                    end
                end
                if !dup
                    push!(pu, qu); push!(pv, qv)
                end
            end
        end
        npv = length(pu)
        npv < 3 && continue

        uc = sum(pu) / Float64(npv)
        vc = sum(pv) / Float64(npv)
        ord = sortperm(1:npv; by = i -> atan(pv[i] - vc, pu[i] - uc))
        pu_s = pu[ord]
        pv_s = pv[ord]
        etags = Vector{UInt8}(undef, npv)
        for k in 1:npv
            kn = k == npv ? 1 : k + 1
            mu = 0.5 * (pu_s[k] + pu_s[kn])
            mv = 0.5 * (pv_s[k] + pv_s[kn])
            best_d = 1.0e30
            best_t = FACE_INTERIOR
            for s in 1:n_seg
                msu = 0.5 * (seg_u1[s] + seg_u2[s])
                msv = 0.5 * (seg_v1[s] + seg_v2[s])
                d = hypot(mu - msu, mv - msv)
                if d < best_d
                    best_d = d
                    best_t = seg_tag[s]
                end
            end
            etags[k] = best_t
        end

        if isfinite(min_v)
            pu_s, pv_s, etags = clip_polygon_halfplane_2d(pu_s, pv_s, etags, 0.0, 1.0, -min_v)
            length(pu_s) < 3 && continue
        end

        push!(polys, SlicePolygon2D(c, pu_s, pv_s, etags, snap.p[c]))
    end
    return polys
end

struct Camera3D
    pos::NTuple{3, Float64}
    right::NTuple{3, Float64}
    up::NTuple{3, Float64}
    fwd::NTuple{3, Float64}
    focal::Float64
    cx::Float64
    cy::Float64
end

function build_orbit_camera(
    target::NTuple{3, Float64},
    dist::Float64,
    azim::Float64,
    elev::Float64,
    fov_y_rad::Float64,
    px0::Int,
    py0::Int,
    px1::Int,
    py1::Int,
)
    tx, ty, tz = target
    ce = cos(elev); se = sin(elev)
    ca = cos(azim); sa = sin(azim)
    px = tx + dist * ce * ca
    py = ty + dist * ce * sa
    pz = tz + dist * se

    fx = tx - px; fy = ty - py; fz = tz - pz
    inv_f = 1.0 / sqrt(fx * fx + fy * fy + fz * fz)
    fx *= inv_f; fy *= inv_f; fz *= inv_f

    rx = fy * 1.0 - fz * 0.0
    ry = fz * 0.0 - fx * 1.0
    rz = 0.0
    inv_r = 1.0 / sqrt(rx * rx + ry * ry + rz * rz)
    rx *= inv_r; ry *= inv_r; rz *= inv_r

    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx

    ph = Float64(py1 - py0 + 1)
    focal = 0.5 * ph / tan(0.5 * fov_y_rad)
    cx = 0.5 * Float64(px0 + px1)
    cy = 0.5 * Float64(py0 + py1)
    return Camera3D((px, py, pz), (rx, ry, rz), (ux, uy, uz), (fx, fy, fz), focal, cx, cy)
end

@inline function project_3d(cam::Camera3D, x::Float64, y::Float64, z::Float64)
    dx = x - cam.pos[1]
    dy = y - cam.pos[2]
    dz = z - cam.pos[3]
    depth = dx * cam.fwd[1] + dy * cam.fwd[2] + dz * cam.fwd[3]
    if depth <= 0.05
        return (false, 0.0, 0.0, depth)
    end
    rx = dx * cam.right[1] + dy * cam.right[2] + dz * cam.right[3]
    ry = dx * cam.up[1] + dy * cam.up[2] + dz * cam.up[3]
    sx = cam.cx + cam.focal * (rx / depth)
    sy = cam.cy - cam.focal * (ry / depth)
    return (true, sx, sy, depth)
end

function rasterize_zbuf_triangle!(
    img::Matrix{UInt8},
    zbuf::Matrix{Float64},
    x0::Float64, y0::Float64, z0::Float64,
    x1::Float64, y1::Float64, z1::Float64,
    x2::Float64, y2::Float64, z2::Float64,
    col::UInt8,
    cx0::Int, cy0::Int, cx1::Int, cy1::Int,
)
    area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    abs(area) < 1.0e-6 && return
    if area < 0.0
        x1, x2 = x2, x1
        y1, y2 = y2, y1
        z1, z2 = z2, z1
        area = -area
    end
    inv_area = 1.0 / area
    iz0 = 1.0 / z0; iz1 = 1.0 / z1; iz2 = 1.0 / z2

    xa = max(cx0, floor(Int, min(x0, min(x1, x2))))
    xb = min(cx1, ceil(Int, max(x0, max(x1, x2))))
    ya = max(cy0, floor(Int, min(y0, min(y1, y2))))
    yb = min(cy1, ceil(Int, max(y0, max(y1, y2))))
    (xa > xb || ya > yb) && return

    @inbounds for py in ya:yb
        fy = Float64(py) + 0.5
        for px in xa:xb
            fx = Float64(px) + 0.5
            w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_area
            w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_area
            w2 = 1.0 - w0 - w1
            if w0 >= -1.0e-6 && w1 >= -1.0e-6 && w2 >= -1.0e-6
                depth = 1.0 / (w0 * iz0 + w1 * iz1 + w2 * iz2)
                if depth < zbuf[px, py]
                    zbuf[px, py] = depth
                    img[px, py] = col
                end
            end
        end
    end
end

function draw_zbuf_line_3d!(
    img::Matrix{UInt8},
    zbuf::Matrix{Float64},
    cam::Camera3D,
    p0::NTuple{3, Float64},
    p1::NTuple{3, Float64},
    col::UInt8,
    cx0::Int, cy0::Int, cx1::Int, cy1::Int;
    depth_bias::Float64 = 0.004,
    thick::Bool = false,
)
    ok0, sx0, sy0, d0 = project_3d(cam, p0[1], p0[2], p0[3])
    ok1, sx1, sy1, d1 = project_3d(cam, p1[1], p1[2], p1[3])
    (!ok0 || !ok1) && return
    steps = max(1, ceil(Int, max(abs(sx1 - sx0), abs(sy1 - sy0))))
    steps > 2000 && return
    iz0 = 1.0 / d0; iz1 = 1.0 / d1
    @inbounds for s in 0:steps
        t = Float64(s) / Float64(steps)
        px = round(Int, sx0 + t * (sx1 - sx0))
        py = round(Int, sy0 + t * (sy1 - sy0))
        depth = 1.0 / (iz0 + t * (iz1 - iz0)) - depth_bias
        if cx0 <= px <= cx1 && cy0 <= py <= cy1 && depth < zbuf[px, py]
            zbuf[px, py] = depth
            img[px, py] = col
        end
        if thick
            for (ox, oy) in ((1, 0), (0, 1))
                qx = px + ox; qy = py + oy
                if cx0 <= qx <= cx1 && cy0 <= qy <= cy1 && depth < zbuf[qx, qy]
                    zbuf[qx, qy] = depth
                    img[qx, qy] = col
                end
            end
        end
    end
end

function render_3d_slice_polys!(
    img::Matrix{UInt8},
    zbuf::Matrix{Float64},
    cam::Camera3D,
    polys::Vector{SlicePolygon2D},
    origin::NTuple{3, Float64},
    axis_u::NTuple{3, Float64},
    axis_v::NTuple{3, Float64},
    p_inf::Float64,
    edge_col::UInt8,
    cx0::Int, cy0::Int, cx1::Int, cy1::Int;
    draw_edges::Bool = true,
)
    ox, oy, oz = origin
    ux, uy, uz = axis_u
    vx, vy, vz = axis_v
    sx_buf = Float64[]; sy_buf = Float64[]; sd_buf = Float64[]
    wx_buf = Float64[]; wy_buf = Float64[]; wz_buf = Float64[]

    for poly in polys
        nv = length(poly.u)
        nv < 3 && continue
        resize!(sx_buf, nv); resize!(sy_buf, nv); resize!(sd_buf, nv)
        resize!(wx_buf, nv); resize!(wy_buf, nv); resize!(wz_buf, nv)
        all_ok = true
        for k in 1:nv
            u = poly.u[k]; v = poly.v[k]
            wx = ox + u * ux + v * vx
            wy = oy + u * uy + v * vy
            wz = oz + u * uz + v * vz
            wx_buf[k] = wx; wy_buf[k] = wy; wz_buf[k] = wz
            ok, sx, sy, sd = project_3d(cam, wx, wy, wz)
            if !ok
                all_ok = false
                break
            end
            sx_buf[k] = sx; sy_buf[k] = sy; sd_buf[k] = sd
        end
        !all_ok && continue

        col = pressure_to_color(poly.p, p_inf)
        for k in 2:(nv - 1)
            rasterize_zbuf_triangle!(
                img, zbuf,
                sx_buf[1], sy_buf[1], sd_buf[1],
                sx_buf[k], sy_buf[k], sd_buf[k],
                sx_buf[k + 1], sy_buf[k + 1], sd_buf[k + 1],
                col, cx0, cy0, cx1, cy1,
            )
        end

        if draw_edges
            for k in 1:nv
                kn = k == nv ? 1 : k + 1
                is_open = poly.edge_tags[k] == FACE_OPEN
                draw_zbuf_line_3d!(
                    img, zbuf, cam,
                    (wx_buf[k], wy_buf[k], wz_buf[k]),
                    (wx_buf[kn], wy_buf[kn], wz_buf[kn]),
                    is_open ? COL_CYAN : edge_col,
                    cx0, cy0, cx1, cy1;
                    depth_bias = is_open ? 0.008 : 0.003,
                    thick = is_open,
                )
            end
        end
    end
end

function render_shaded_sphere_3d!(
    img::Matrix{UInt8},
    zbuf::Matrix{Float64},
    cam::Camera3D,
    center::NTuple{3, Float64},
    radius::Float64,
    cx0::Int, cy0::Int, cx1::Int, cy1::Int,
)
    ok_c, scx, scy, dc = project_3d(cam, center[1], center[2], center[3])
    !ok_c && return
    r_px = cam.focal * radius / max(dc - radius, 0.1) + 4.0
    xa = max(cx0, floor(Int, scx - r_px))
    xb = min(cx1, ceil(Int, scx + r_px))
    ya = max(cy0, floor(Int, scy - r_px))
    yb = min(cy1, ceil(Int, scy + r_px))

    ocx = cam.pos[1] - center[1]
    ocy = cam.pos[2] - center[2]
    ocz = cam.pos[3] - center[3]
    c_term = ocx * ocx + ocy * ocy + ocz * ocz - radius * radius

    lx, ly, lz = 0.55, -0.52, 0.65
    inv_l = 1.0 / sqrt(lx * lx + ly * ly + lz * lz)
    lx *= inv_l; ly *= inv_l; lz *= inv_l

    inv_f = 1.0 / cam.focal
    @inbounds for py in ya:yb
        ndc_y = (cam.cy - (Float64(py) + 0.5)) * inv_f
        for px in xa:xb
            ndc_x = ((Float64(px) + 0.5) - cam.cx) * inv_f
            dx = cam.fwd[1] + ndc_x * cam.right[1] + ndc_y * cam.up[1]
            dy = cam.fwd[2] + ndc_x * cam.right[2] + ndc_y * cam.up[2]
            dz = cam.fwd[3] + ndc_x * cam.right[3] + ndc_y * cam.up[3]
            inv_d = 1.0 / sqrt(dx * dx + dy * dy + dz * dz)
            dx *= inv_d; dy *= inv_d; dz *= inv_d

            b_half = ocx * dx + ocy * dy + ocz * dz
            disc = b_half * b_half - c_term
            disc < 0.0 && continue
            t_hit = -b_half - sqrt(disc)
            t_hit <= 0.0 && continue

            hx = cam.pos[1] + t_hit * dx
            hy = cam.pos[2] + t_hit * dy
            hz = cam.pos[3] + t_hit * dz
            depth = (hx - cam.pos[1]) * cam.fwd[1] + (hy - cam.pos[2]) * cam.fwd[2] + (hz - cam.pos[3]) * cam.fwd[3]
            if depth < zbuf[px, py]
                zbuf[px, py] = depth
                nx = (hx - center[1]) / radius
                ny = (hy - center[2]) / radius
                nz = (hz - center[3]) / radius

                vx = -dx; vy = -dy; vz = -dz
                ndotl = max(0.0, nx * lx + ny * ly + nz * lz)
                ndotv = max(0.0, nx * vx + ny * vy + nz * vz)
                hx_v = lx + vx; hy_v = ly + vy; hz_v = lz + vz
                inv_h = 1.0 / max(sqrt(hx_v * hx_v + hy_v * hy_v + hz_v * hz_v), 1.0e-12)
                ndoth = max(0.0, (nx * hx_v + ny * hy_v + nz * hz_v) * inv_h)

                rim = (1.0 - ndotv)^2.2
                spec = ndoth^22.0
                shade = clamp(0.16 + 0.62 * ndotl + 0.18 * rim + 0.48 * spec, 0.0, 1.0)
                if abs(nz) < 0.025 || (abs(ny) < 0.025 && nz > 0.0)
                    shade = clamp(shade * 0.78, 0.0, 1.0)
                end
                idx = SPHERE_RAMP_START + round(Int, shade * Float64(SPHERE_RAMP_COUNT - 1))
                img[px, py] = UInt8(idx)
            end
        end
    end
end

function render_world_floor_grid_3d!(
    img::Matrix{UInt8},
    zbuf::Matrix{Float64},
    cam::Camera3D,
    x_center::Float64,
    z_floor::Float64,
    grid_step::Float64,
    cx0::Int, cy0::Int, cx1::Int, cy1::Int,
)
    gx_lo = floor(Int, (x_center - 1.8) / grid_step)
    gx_hi = ceil(Int, (x_center + 1.4) / grid_step)
    y_min = -1.2; y_max = 1.2
    for ix in gx_lo:gx_hi
        xv = Float64(ix) * grid_step
        draw_zbuf_line_3d!(
            img, zbuf, cam, (xv, y_min, z_floor), (xv, y_max, z_floor),
            COL_FLOOR_GRID, cx0, cy0, cx1, cy1; depth_bias = 0.0,
        )
    end
    for iy in -3:3
        yv = Float64(iy) * grid_step
        draw_zbuf_line_3d!(
            img, zbuf, cam, (Float64(gx_lo) * grid_step, yv, z_floor), (Float64(gx_hi) * grid_step, yv, z_floor),
            COL_FLOOR_GRID, cx0, cy0, cx1, cy1; depth_bias = 0.0,
        )
    end
end

function render_2d_slice_panel!(
    img::Matrix{UInt8},
    polys::Vector{SlicePolygon2D},
    p_inf::Float64,
    u_min::Float64,
    u_max::Float64,
    v_min::Float64,
    v_max::Float64,
    px0::Int,
    py0::Int,
    px1::Int,
    py1::Int;
    grid_step::Float64 = 0.40,
    draw_grid::Bool = true,
    min_edge_px::Float64 = 4.0,
    thick_frontier::Bool = true,
)
    fill_rect!(img, px0, py0, px1, py1, COL_VOID)
    pw = Float64(px1 - px0)
    ph = Float64(py1 - py0)
    su = pw / (u_max - u_min)
    sv = ph / (v_max - v_min)
    to_px_u(u) = Float64(px0) + (u - u_min) * su
    to_px_v(v) = Float64(py1) - (v - v_min) * sv

    if draw_grid && grid_step > 0.0
        iu0 = ceil(Int, u_min / grid_step)
        iu1 = floor(Int, u_max / grid_step)
        for iu in iu0:iu1
            xp = round(Int, to_px_u(Float64(iu) * grid_step))
            draw_line_clipped!(img, xp, py0, xp, py1, COL_GRID, px0, py0, px1, py1)
        end
        iv0 = ceil(Int, v_min / grid_step)
        iv1 = floor(Int, v_max / grid_step)
        for iv in iv0:iv1
            yp = round(Int, to_px_v(Float64(iv) * grid_step))
            draw_line_clipped!(img, px0, yp, px1, yp, COL_GRID, px0, py0, px1, py1)
        end
    end

    buf_x = Float64[]; buf_y = Float64[]
    for poly in polys
        nv = length(poly.u)
        nv < 3 && continue
        resize!(buf_x, nv); resize!(buf_y, nv)
        x_lo = 1.0e18; x_hi = -1.0e18; y_lo = 1.0e18; y_hi = -1.0e18
        for k in 1:nv
            bx = to_px_u(poly.u[k])
            by = to_px_v(poly.v[k])
            buf_x[k] = bx; buf_y[k] = by
            x_lo = min(x_lo, bx); x_hi = max(x_hi, bx)
            y_lo = min(y_lo, by); y_hi = max(y_hi, by)
        end
        (x_hi < px0 || x_lo > px1 || y_hi < py0 || y_lo > py1) && continue
        col = pressure_to_color(poly.p, p_inf)
        fill_convex_poly_2d!(img, buf_x, buf_y, nv, col, px0, py0, px1, py1)
        if (x_hi - x_lo) >= min_edge_px || (y_hi - y_lo) >= min_edge_px
            for k in 1:nv
                kn = k == nv ? 1 : k + 1
                draw_line_clipped!(
                    img, round(Int, buf_x[k]), round(Int, buf_y[k]),
                    round(Int, buf_x[kn]), round(Int, buf_y[kn]),
                    COL_EDGE, px0, py0, px1, py1,
                )
            end
        end
    end

    for poly in polys
        nv = length(poly.u)
        nv < 3 && continue
        for k in 1:nv
            if poly.edge_tags[k] == FACE_OPEN
                kn = k == nv ? 1 : k + 1
                draw_line_clipped!(
                    img,
                    round(Int, to_px_u(poly.u[k])), round(Int, to_px_v(poly.v[k])),
                    round(Int, to_px_u(poly.u[kn])), round(Int, to_px_v(poly.v[kn])),
                    COL_CYAN, px0, py0, px1, py1;
                    thick = thick_frontier,
                )
            end
        end
    end

    return (to_px_u, to_px_v, su, sv)
end

function measure_shock_standoff_ratio(
    snap::HostVoronoiSnapshot,
    x_sphere::Float64,
    R_sphere::Float64,
    p_inf::Float64,
)
    max_x = x_sphere + R_sphere
    for c in 1:snap.n_cells
        snap.p[c] > 2.2 * p_inf || continue
        dx = snap.gx[c] - x_sphere
        dx > R_sphere || continue
        r_perp = hypot(snap.gy[c], snap.gz[c])
        if r_perp < 0.35 * R_sphere
            max_x = max(max_x, snap.gx[c])
        end
    end
    return max(0.0, (max_x - (x_sphere + R_sphere)) / R_sphere)
end

function compute_leading_frontier_error(
    snap::HostVoronoiSnapshot,
    x_sphere::Float64,
    p_inf::Float64,
)
    err = 0.0
    @inbounds for c in 1:snap.n_cells
        snap.gx[c] < x_sphere && continue
        np = Int(snap.n_planes[c])
        has_open = false
        for p in 1:np
            if snap.face_active[c, p] != Int32(0) && snap.ptag[c, p] == FACE_OPEN
                has_open = true
                break
            end
        end
        if has_open
            err = max(err, abs(snap.p[c] - p_inf) / p_inf)
        end
    end
    return err
end

function write_gif_animation(path::AbstractString, frames::Vector{Matrix{UInt8}}, palette::Vector{UInt8}; delay_cs::Int = 5)
    isempty(frames) && error("No frames to write.")
    w, h = size(frames[1])
    open(path, "w") do io
        write(io, "GIF89a")
        write(io, UInt16(w))
        write(io, UInt16(h))
        write(io, UInt8(0xf7))
        write(io, UInt8(0x00))
        write(io, UInt8(0x00))
        write(io, palette)
        write(io, UInt8[0x21, 0xff, 0x0b])
        write(io, "NETSCAPE2.0")
        write(io, UInt8[0x03, 0x01, 0x00, 0x00, 0x00])
        for frame in frames
            write(io, UInt8[0x21, 0xf9, 0x04, 0x00])
            write(io, UInt16(delay_cs))
            write(io, UInt8[0x00, 0x00])
            write(io, UInt8(0x2c))
            write(io, UInt16(0)); write(io, UInt16(0))
            write(io, UInt16(w)); write(io, UInt16(h))
            write(io, UInt8(0x00))
            write(io, UInt8(8))
            write_lzw_blocks(io, frame)
            write(io, UInt8(0x00))
        end
        write(io, UInt8(0x3b))
    end
end

function write_lzw_blocks(io::IO, frame::Matrix{UInt8})
    w, h = size(frame)
    clear_code = 256
    eoi_code = 257
    dict = Dict{UInt32, Int}()
    sizehint!(dict, 4096)
    next_code = 258
    code_size = 9

    bit_buf = UInt32(0)
    bit_cnt = 0
    block = Vector{UInt8}(undef, 255)
    block_len = 0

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
            if block_len == 255
                flush_block!()
            end
        end
    end

    emit_code!(clear_code)
    prefix = Int(frame[1, 1])
    first_px = true
    @inbounds for y in 1:h, x in 1:w
        if first_px
            first_px = false
            continue
        end
        k = Int(frame[x, y])
        key = (UInt32(prefix) << 8) | UInt32(k)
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

function render_sphere3d_frame(
    snap::HostVoronoiSnapshot,
    eq_polys::Vector{SlicePolygon2D},
    mer_polys::Vector{SlicePolygon2D},
    wake_polys::Vector{SlicePolygon2D},
    p_inf::Float64,
    x_sphere::Float64,
    R_sphere::Float64,
    r_init_collar::Float64,
    x_wake_plane::Float64,
    t_cur::Float64,
    frame_idx::Int,
    n_frames::Int,
    dof_hist::Vector{Int},
    n_amb::Int,
    cum_spawned::Int,
    cum_pruned::Int,
    cum_merged::Int,
    p_stag_ratio::Float64,
    standoff_ratio::Float64,
    lead_err::Float64,
)
    W = 1080
    H = 540
    img = fill(COL_BG, W, H)
    zbuf = fill(1.0e30, W, H)
    D_sphere = 2.0 * R_sphere

    fill_rect!(img, 1, 1, W, 40, COL_HDR)
    draw_line_clipped!(img, 1, 41, W, 41, COL_BORDER, 1, 1, W, H)
    draw_text!(img, 14, 9, "typhoon M6 3D: UNBOUNDED MACH 2.2 SPHERE (ZERO OUTER BOX | FULL 3D CLIPPED VORONOI)", COL_TEXT; scale = 1)
    draw_text!(
        img, 14, 24,
        @sprintf("t=%.3f  flight=%4.2f D  N_3D=%d  amb=%d  p_stag=%.2f (6.72)  d/R=%.2f (0.28)  lead_dp/p=%.1e",
            t_cur, x_sphere / D_sphere, snap.n_cells, n_amb, p_stag_ratio, standoff_ratio, lead_err),
        COL_CYAN; scale = 1,
    )

    p3_x0, p3_y0, p3_x1, p3_y1 = 12, 58, 568, 488
    draw_text!(img, p3_x0, 46, "3D PERSPECTIVE QUARTER-CUTAWAY (z=0 EQUATOR + y=0,z>=0 MERIDIAN | TRACKING CAM)", COL_MUTED; scale = 1)
    fill_rect!(img, p3_x0, p3_y0, p3_x1, p3_y1, COL_VOID)

    frac = Float64(frame_idx - 1) / Float64(max(1, n_frames - 1))
    azim = -0.98 + 0.34 * sin(pi * frac)
    elev = 0.43 + 0.06 * sin(2.0 * pi * frac)
    cam = build_orbit_camera((x_sphere - 0.22, 0.0, 0.04), 2.15, azim, elev, 0.72, p3_x0, p3_y0, p3_x1, p3_y1)

    render_world_floor_grid_3d!(img, zbuf, cam, x_sphere - 0.20, -0.68, D_sphere, p3_x0, p3_y0, p3_x1, p3_y1)
    render_3d_slice_polys!(
        img, zbuf, cam, eq_polys,
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
        p_inf, COL_EDGE, p3_x0, p3_y0, p3_x1, p3_y1,
    )
    render_3d_slice_polys!(
        img, zbuf, cam, mer_polys,
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        p_inf, COL_EDGE_V, p3_x0, p3_y0, p3_x1, p3_y1,
    )
    render_shaded_sphere_3d!(img, zbuf, cam, (x_sphere, 0.0, 0.0), R_sphere, p3_x0, p3_y0, p3_x1, p3_y1)

    n_ring = 48
    ring_r = 0.52
    for k in 0:(n_ring - 1)
        isodd(k) && continue
        th0 = 2.0 * pi * k / n_ring
        th1 = 2.0 * pi * (k + 0.65) / n_ring
        draw_zbuf_line_3d!(
            img, zbuf, cam,
            (x_wake_plane, ring_r * cos(th0), ring_r * sin(th0)),
            (x_wake_plane, ring_r * cos(th1), ring_r * sin(th1)),
            COL_SLICE_RING, p3_x0, p3_y0, p3_x1, p3_y1;
            depth_bias = 0.012,
        )
    end

    draw_rect_border!(img, p3_x0, p3_y0, p3_x1, p3_y1, COL_BORDER)
    draw_text!(img, p3_x0 + 8, p3_y1 - 14, "CYAN=FACE_OPEN 3D FRONTIER   MINT RING=TRANSVERSE WAKE SLICE (x-0.55D)", COL_MUTED; scale = 1)

    eq_x0, eq_y0, eq_x1, eq_y1 = 580, 58, 1068, 280
    draw_text!(img, eq_x0, 46, "FIXED WORLD EQUATORIAL SLICE (z=0, UNBOUNDED VOID | grid = 1 D)", COL_MUTED; scale = 1)
    to_eq_u, to_eq_v, su_eq, _ = render_2d_slice_panel!(
        img, eq_polys, p_inf,
        -0.70, 3.10, -0.87, 0.87,
        eq_x0, eq_y0, eq_x1, eq_y1;
        grid_step = D_sphere,
        draw_grid = true,
        min_edge_px = 4.5,
        thick_frontier = true,
    )
    draw_dashed_circle_clipped!(img, to_eq_u(0.0), to_eq_v(0.0), r_init_collar * su_eq, COL_MUTED, eq_x0, eq_y0, eq_x1, eq_y1)
    xp_wake = round(Int, to_eq_u(x_wake_plane))
    for y_dash in (eq_y0 + 4):10:(eq_y1 - 4)
        draw_line_clipped!(img, xp_wake, y_dash, xp_wake, min(y_dash + 5, eq_y1 - 2), COL_SLICE_RING, eq_x0, eq_y0, eq_x1, eq_y1)
    end
    draw_circle_filled_clipped!(img, to_eq_u(x_sphere), to_eq_v(0.0), R_sphere * su_eq, COL_BODY_FILL, COL_BODY_RIM, eq_x0, eq_y0, eq_x1, eq_y1)
    draw_rect_border!(img, eq_x0, eq_y0, eq_x1, eq_y1, COL_BORDER)
    draw_text!(img, eq_x0 + 8, eq_y1 - 14, "DASHED CIRCLE = t=0 STARTER COLLAR   MINT LINE = WAKE PLANE", COL_MUTED; scale = 1)

    wk_x0, wk_y0, wk_x1, wk_y1 = 580, 298, 816, 488
    draw_text!(img, wk_x0, 286, "TRANSVERSE (y,z) AT x-0.55D", COL_SLICE_RING; scale = 1)
    to_wk_u, to_wk_v, su_wk, _ = render_2d_slice_panel!(
        img, wake_polys, p_inf,
        -0.78, 0.78, -0.63, 0.63,
        wk_x0, wk_y0, wk_x1, wk_y1;
        grid_step = D_sphere,
        draw_grid = true,
        min_edge_px = 4.0,
        thick_frontier = true,
    )
    draw_dashed_circle_clipped!(img, to_wk_u(0.0), to_wk_v(0.0), R_sphere * su_wk, COL_BODY_RIM, wk_x0, wk_y0, wk_x1, wk_y1)
    draw_rect_border!(img, wk_x0, wk_y0, wk_x1, wk_y1, COL_BORDER)
    draw_text!(img, wk_x0 + 6, wk_y1 - 13, "3D SHOCK RING & WAKE CORE", COL_MUTED; scale = 1)

    st_x0, st_y0, st_x1, st_y1 = 828, 298, 1068, 488
    draw_text!(img, st_x0, 286, "3D ACTIVE DOFs & PHYSICS", COL_MUTED; scale = 1)
    fill_rect!(img, st_x0, st_y0, st_x1, st_y1, COL_PLOT_BG)
    draw_rect_border!(img, st_x0, st_y0, st_x1, st_y1, COL_BORDER)
    draw_text!(img, st_x0 + 8, st_y0 + 7, @sprintf("ACTIVE 3D CELLS: %d", dof_hist[end]), COL_GREEN; scale = 1)
    draw_text!(img, st_x0 + 8, st_y0 + 19, "UNIFORM 3D BOX: ~1.08M CELLS", COL_MUTED; scale = 1)

    pl_x0, pl_y0, pl_x1, pl_y1 = st_x0 + 10, st_y0 + 32, st_x1 - 10, st_y0 + 114
    draw_rect_border!(img, pl_x0, pl_y0, pl_x1, pl_y1, COL_GRID)
    y_max_dof = max(12000, maximum(dof_hist) + 1500)
    for k in 2:length(dof_hist)
        xa = pl_x0 + round(Int, (k - 2) / max(1, n_frames - 1) * (pl_x1 - pl_x0))
        xb = pl_x0 + round(Int, (k - 1) / max(1, n_frames - 1) * (pl_x1 - pl_x0))
        ya = pl_y1 - round(Int, clamp(dof_hist[k - 1] / y_max_dof, 0.0, 1.0) * (pl_y1 - pl_y0))
        yb = pl_y1 - round(Int, clamp(dof_hist[k] / y_max_dof, 0.0, 1.0) * (pl_y1 - pl_y0))
        draw_line_clipped!(img, xa, ya, xb, yb, COL_GREEN, pl_x0, pl_y0, pl_x1, pl_y1; thick = true)
    end
    draw_text!(img, pl_x0 + 4, pl_y0 + 4, @sprintf("%dk", round(Int, y_max_dof / 1000)), COL_MUTED; scale = 1)

    draw_text!(img, st_x0 + 8, st_y0 + 122, @sprintf("STAG p/p0: %4.2f (THEORY 6.72)", p_stag_ratio), COL_GOLD; scale = 1)
    draw_text!(img, st_x0 + 8, st_y0 + 136, @sprintf("SHOCK d/R: %4.2f (BILLIG 0.28)", standoff_ratio), COL_ORANGE; scale = 1)
    draw_text!(img, st_x0 + 8, st_y0 + 150, @sprintf("SPAWN:%5d  PRUNE:%5d", cum_spawned, cum_pruned), COL_TEXT; scale = 1)
    draw_text!(img, st_x0 + 8, st_y0 + 164, @sprintf("MERGE:%5d  SAVINGS: ~%dx", cum_merged, round(Int, 1080000 / max(1, dof_hist[end]))), COL_CYAN; scale = 1)
    draw_text!(img, st_x0 + 8, st_y0 + 178, "h0=0.022 (~57 CELLS/EQUATOR)", COL_MUTED; scale = 1)

    cb_x0, cb_y0, cb_x1, cb_y1 = 12, 506, 680, 520
    draw_text!(img, 12, 494, "NORMALIZED PRESSURE p / p_inf (LOG SCALE: 0.16 -> 7.2)", COL_MUTED; scale = 1)
    for x in cb_x0:cb_x1
        t = (x - cb_x0) / max(1, cb_x1 - cb_x0)
        c = UInt8(round(Int, t * Float64(P_CMAP_COUNT - 1)))
        for y in cb_y0:cb_y1
            @inbounds img[x, y] = c
        end
    end
    draw_rect_border!(img, cb_x0, cb_y0, cb_x1, cb_y1, COL_BORDER)
    draw_text!(img, cb_x0, 525, "0.16", COL_MUTED; scale = 1)
    draw_text!(img, cb_x0 + 275, 525, "1.00 (p_inf)", COL_MUTED; scale = 1)
    draw_text!(img, cb_x0 + 500, 525, "4.0", COL_MUTED; scale = 1)
    draw_text!(img, cb_x1 - 24, 525, "7.2+", COL_GOLD; scale = 1)
    draw_text!(img, 706, 504, "RTX 4080 | PURE JULIA KA | 3D VORONOI", COL_MUTED; scale = 1)
    draw_text!(img, 706, 519, @sprintf("FRAME %03d / %03d (20 FPS, 10.0s)", frame_idx, n_frames), COL_TEXT; scale = 1)

    return img
end

function run_m6_sphere3d_showcase()
    t0_wall = time()
    backend = default_backend()
    println("Running M6 3D unbounded supersonic sphere showcase on backend: $(typeof(backend))")

    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 0.0, Pr = 0.72)
    rho_inf = 1.0
    p_inf = 1.0
    c_inf = eos_sound_speed(eos, rho_inf, p_inf)
    Ma_flight = 2.2
    U_body = Ma_flight * c_inf
    R_sphere = 0.20
    D_sphere = 2.0 * R_sphere
    dom = unbounded_domain()

    cfg = ActiveSetConfig(
        h0 = 0.022,
        growth_rate = 0.24,
        h_max = 0.14,
        collar_layers = 4,
        guard_hops = 2,
        prune_deadband_hops = 2,
        eps_grow = 6.0e-3,
        eps_prune = 2.4e-3,
        prune_hyst_steps = 3,
        far_coarsen_factor = 0.52,
        max_wake_distance = 2.8 * D_sphere,
        lloyd_sweeps = 2,
    )
    ref = ActiveSetReference(rho_inf, 0.0, 0.0, 0.0, p_inf, eos; L_ref = D_sphere, U_ref = U_body)

    x_sphere = 0.0
    sdf_cur = SphereObstacleSDF(x_sphere, 0.0, 0.0, R_sphere)
    active = bootstrap_active_collar(backend, sdf_cur, dom, cfg)
    gx_init = to_host(active.gen_x)
    gy_init = to_host(active.gen_y)
    gz_init = to_host(active.gen_z)
    r_init_collar = maximum(sqrt.(gx_init .^ 2 .+ gy_init .^ 2 .+ gz_init .^ 2))
    @printf("Bootstrapped 3D sphere collar: N=%d, amb=%d, r_collar=%.3f (%.2f D)\n",
        length(active), length(active.amb_x), r_init_collar, r_init_collar / D_sphere)

    state = EulerState(backend, length(active))
    initialize_uniform_state!(state, eos, rho_inf, 0.0, 0.0, 0.0, p_inf)

    fv_cfg = ExplicitFVConfig(
        eos = eos,
        limiter = BarthJespersenLimiter(),
        open_bc = UniformOpenBC(rho_inf, 0.0, 0.0, 0.0, p_inf),
        wall_bc = SlipAdiabaticWallBC(),
    )

    n_frames = 200
    substeps_per_frame = 2
    dt = 0.0024
    mband = 5.0 * cfg.h0
    t_cur = 0.0
    palette = build_sphere3d_palette()
    frames = Vector{Matrix{UInt8}}(undef, n_frames)
    dof_hist = Int[]
    cum_spawned = 0
    cum_pruned = 0
    cum_merged = 0
    max_lead_err_all = 0.0

    cx_prev = copy(active.gen_x)
    cy_prev = copy(active.gen_y)
    cz_prev = copy(active.gen_z)
    step_count = 0

    for f_idx in 1:n_frames
        if f_idx > 1
            for _ in 1:substeps_per_frame
                step_count += 1
                x_next = x_sphere + U_body * dt
                sdf_next = SphereObstacleSDF(x_next, 0.0, 0.0, R_sphere)
                n = length(active)

                prim = PrimitiveState(backend, n)
                conserved_to_primitive!(prim, state, eos)
                dx = 0.22 .* (cx_prev .- active.gen_x)
                dy = 0.22 .* (cy_prev .- active.gen_y)
                dz = 0.22 .* (cz_prev .- active.gen_z)
                dmag = sqrt.(dx .* dx .+ dy .* dy .+ dz .* dz)
                dcap = 0.22 .* active.cell_h
                sc = ifelse.(dmag .> dcap, dcap ./ max.(dmag, 1.0e-30), 1.0)
                inv_dt = 1.0 / dt
                vx = prim.u .+ (dx .* sc) .* inv_dt
                vy = prim.v .+ (dy .* sc) .* inv_dt
                vz = prim.w .+ (dz .* sc) .* inv_dt

                step = build_active_moving_step(
                    active, vx, vy, vz, dt, dom;
                    sdf_start = sdf_cur,
                    sdf_end = sdf_next,
                    wall_margin = 0.25 * cfg.h0,
                    mirror_band = mband,
                )
                state_next = EulerState(backend, n)
                advance_explicit_fv_step!(state_next, state, step, fv_cfg)
                commit_active_motion!(active, step)

                if step_count % 4 == 0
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
                    cx_prev = copy(active.gen_x)
                    cy_prev = copy(active.gen_y)
                    cz_prev = copy(active.gen_z)
                else
                    state = state_next
                    cx_prev = step.centroid_x_mid
                    cy_prev = step.centroid_y_mid
                    cz_prev = step.centroid_z_mid
                end

                x_sphere = x_next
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
            mirror_band = mband,
            ambient_x = active.amb_x,
            ambient_y = active.amb_y,
            ambient_z = active.amb_z,
            init_radius = max(12.0 * h_max_cur, 1.0),
        )
        synchronize_backend(backend)

        prim_now = PrimitiveState(backend, n_now)
        conserved_to_primitive!(prim_now, state, eos)
        snap = capture_host_voronoi_snapshot(ws, metrics, active.gen_x, active.gen_y, active.gen_z, prim_now.p)

        x_wake_plane = x_sphere - 0.55 * D_sphere
        eq_polys = slice_voronoi_mesh_plane(snap, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        mer_polys = slice_voronoi_mesh_plane(snap, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0); min_v = 0.0)
        wake_polys = slice_voronoi_mesh_plane(snap, (x_wake_plane, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))

        p_stag_ratio = maximum(snap.p) / p_inf
        standoff_ratio = measure_shock_standoff_ratio(snap, x_sphere, R_sphere, p_inf)
        lead_err = compute_leading_frontier_error(snap, x_sphere, p_inf)
        max_lead_err_all = max(max_lead_err_all, lead_err)

        frames[f_idx] = render_sphere3d_frame(
            snap, eq_polys, mer_polys, wake_polys,
            p_inf, x_sphere, R_sphere, r_init_collar, x_wake_plane,
            t_cur, f_idx, n_frames, dof_hist, length(active.amb_x),
            cum_spawned, cum_pruned, cum_merged,
            p_stag_ratio, standoff_ratio, lead_err,
        )

        if f_idx == 1 || f_idx % 20 == 0 || f_idx == n_frames
            @printf(
                "Frame %3d/%d | t=%.3f | x/D=%4.2f | N=%5d | amb=%4d | sp=%5d | pr=%5d | mg=%5d | xmin=%5.2f | p=[%.2f,%.2f] | d/R=%.2f | lead=%.1e | wall=%.0fs\n",
                f_idx, n_frames, t_cur, x_sphere / D_sphere, n_now, length(active.amb_x),
                cum_spawned, cum_pruned, cum_merged, minimum(snap.gx),
                minimum(snap.p), maximum(snap.p), standoff_ratio, lead_err, time() - t0_wall,
            )
            flush(stdout)
        end

        if f_idx == n_frames
            is_front_f = zeros(Float64, n_now)
            for c in 1:n_now
                for p in 1:Int(snap.n_planes[c])
                    if snap.face_active[c, p] != Int32(0) && snap.ptag[c, p] == FACE_OPEN
                        is_front_f[c] = 1.0
                        break
                    end
                end
            end
            vtk_path = joinpath(@__DIR__, "..", "docs", "media", "m6_sphere3d_final.vtkhdf")
            write_vtkhdf_polyhedra(
                vtk_path, ws, metrics, active.gen_x, active.gen_y, active.gen_z, state, eos;
                time = t_cur,
                extra_cell_scalars = (cell_h = to_host(active.cell_h), is_frontier = is_front_f),
            )
            println("Saved 3D VTKHDF: $vtk_path")
        end
    end

    gif_path = joinpath(@__DIR__, "..", "docs", "media", "m6_sphere3d_flight.gif")
    write_gif_animation(gif_path, frames, palette; delay_cs = 5)
    println("Saved 10s 3D GIF: $gif_path ($(round(filesize(gif_path) / 1024, digits = 1)) KB)")

    mid_path = joinpath(@__DIR__, "..", "docs", "media", "m6_sphere3d_keyframe_mid.gif")
    late_path = joinpath(@__DIR__, "..", "docs", "media", "m6_sphere3d_keyframe_late.gif")
    write_gif_animation(mid_path, [frames[div(n_frames, 2)]], palette; delay_cs = 100)
    write_gif_animation(late_path, [frames[n_frames]], palette; delay_cs = 100)

    elapsed = time() - t0_wall
    @printf("Completed M6 3D sphere showcase in %.1fs | max_lead_err=%.2e | final N=%d | spawned=%d | pruned=%d | merged=%d\n",
        elapsed, max_lead_err_all, dof_hist[end], cum_spawned, cum_pruned, cum_merged)
end

run_m6_sphere3d_showcase()
