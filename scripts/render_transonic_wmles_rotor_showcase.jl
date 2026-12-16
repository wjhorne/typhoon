using CUDA
using KernelAbstractions
using LinearAlgebra
using Printf
using Typhoon

CUDA.functional() || error("Transonic WMLES rotor showcase requires a functional CUDA GPU.")
CUDA.allowscalar(false)
const BACKEND = CUDABackend()

struct RGB24Canvas
    w::Int
    h::Int
    data::Vector{UInt8}
end

RGB24Canvas(w::Int, h::Int) = RGB24Canvas(w, h, Vector{UInt8}(undef, 3 * w * h))

@inline function set_pixel!(c::RGB24Canvas, x::Int, y::Int, r::UInt8, g::UInt8, b::UInt8)
    (1 <= x <= c.w && 1 <= y <= c.h) || return
    idx = 3 * ((y - 1) * c.w + (x - 1))
    @inbounds begin
        c.data[idx + 1] = r
        c.data[idx + 2] = g
        c.data[idx + 3] = b
    end
end

@inline function blend_pixel!(c::RGB24Canvas, x::Int, y::Int, r::Float32, g::Float32, b::Float32, alpha::Float32)
    (1 <= x <= c.w && 1 <= y <= c.h && alpha > 1.0f-4) || return
    a = clamp(alpha, 0.0f0, 1.0f0)
    ia = 1.0f0 - a
    idx = 3 * ((y - 1) * c.w + (x - 1))
    @inbounds begin
        br = Float32(c.data[idx + 1])
        bg = Float32(c.data[idx + 2])
        bb = Float32(c.data[idx + 3])
        c.data[idx + 1] = UInt8(clamp(round(Int, a * r + ia * br), 0, 255))
        c.data[idx + 2] = UInt8(clamp(round(Int, a * g + ia * bg), 0, 255))
        c.data[idx + 3] = UInt8(clamp(round(Int, a * b + ia * bb), 0, 255))
    end
end

@inline function fill_rect_rgb!(c::RGB24Canvas, x0::Int, y0::Int, x1::Int, y1::Int, col::NTuple{3, UInt8})
    xa = clamp(x0, 1, c.w); xb = clamp(x1, 1, c.w)
    ya = clamp(y0, 1, c.h); yb = clamp(y1, 1, c.h)
    r, g, b = col
    @inbounds for y in ya:yb
        row_off = 3 * (y - 1) * c.w
        for x in xa:xb
            idx = row_off + 3 * (x - 1)
            c.data[idx + 1] = r
            c.data[idx + 2] = g
            c.data[idx + 3] = b
        end
    end
end

function fill_rect_blend!(c::RGB24Canvas, x0::Int, y0::Int, x1::Int, y1::Int, col::NTuple{3, Float32}, alpha::Float32)
    xa = clamp(x0, 1, c.w); xb = clamp(x1, 1, c.w)
    ya = clamp(y0, 1, c.h); yb = clamp(y1, 1, c.h)
    r, g, b = col
    for y in ya:yb, x in xa:xb
        blend_pixel!(c, x, y, r, g, b, alpha)
    end
end

function draw_rect_rgb!(c::RGB24Canvas, x0::Int, y0::Int, x1::Int, y1::Int, col::NTuple{3, UInt8})
    r, g, b = col
    for x in max(1, x0):min(c.w, x1)
        set_pixel!(c, x, y0, r, g, b)
        set_pixel!(c, x, y1, r, g, b)
    end
    for y in max(1, y0):min(c.h, y1)
        set_pixel!(c, x0, y, r, g, b)
        set_pixel!(c, x1, y, r, g, b)
    end
end

@inline function dist_point_to_seg(px::Float32, py::Float32, x0::Float32, y0::Float32, x1::Float32, y1::Float32)
    dx = x1 - x0
    dy = y1 - y0
    l2 = dx * dx + dy * dy
    if l2 <= 1.0f-12
        return hypot(px - x0, py - y0)
    end
    t = clamp(((px - x0) * dx + (py - y0) * dy) / l2, 0.0f0, 1.0f0)
    return hypot(px - (x0 + t * dx), py - (y0 + t * dy))
end

"""
    draw_line_aa!(canvas, x0, y0, x1, y1, col; thickness=1.5, alpha=1.0, dashed=false, dash_len=8.0)

Draw an anti-aliased line segment onto `canvas` using exact capsule SDF coverage.
"""
function draw_line_aa!(
    c::RGB24Canvas,
    x0::Float64, y0::Float64, x1::Float64, y1::Float64,
    col::NTuple{3, Float32};
    thickness::Float64 = 1.5,
    alpha::Float64 = 1.0,
    dashed::Bool = false,
    dash_len::Float64 = 8.0,
)
    rad = Float32(0.5 * thickness)
    pad = ceil(Int, rad + 1.5f0)
    ix0 = max(1, floor(Int, min(x0, x1)) - pad)
    ix1 = min(c.w, ceil(Int, max(x0, x1)) + pad)
    iy0 = max(1, floor(Int, min(y0, y1)) - pad)
    iy1 = min(c.h, ceil(Int, max(y0, y1)) + pad)
    (ix0 > ix1 || iy0 > iy1) && return
    fx0 = Float32(x0); fy0 = Float32(y0); fx1 = Float32(x1); fy1 = Float32(y1)
    dx = fx1 - fx0; dy = fy1 - fy0
    len = hypot(dx, dy)
    inv_l2 = len > 1.0f-6 ? 1.0f0 / (len * len) : 0.0f0
    r, g, b = col
    af = Float32(alpha)
    dl = Float32(dash_len)
    @inbounds for y in iy0:iy1
        py = Float32(y)
        for x in ix0:ix1
            px = Float32(x)
            t = len > 1.0f-6 ? clamp(((px - fx0) * dx + (py - fy0) * dy) * inv_l2, 0.0f0, 1.0f0) : 0.0f0
            if dashed
                s_pos = t * len
                mod(s_pos, 2.0f0 * dl) > dl && continue
            end
            d = hypot(px - (fx0 + t * dx), py - (fy0 + t * dy))
            cov = clamp(rad + 0.65f0 - d, 0.0f0, 1.0f0)
            cov > 1.0f-3 && blend_pixel!(c, x, y, r, g, b, cov * af)
        end
    end
end

function build_vector_glyph_strokes()
    seg(x0, y0, x1, y1) = (Float32(x0), Float32(y0), Float32(x1), Float32(y1))
    poly(pts...) = [seg(pts[i][1], pts[i][2], pts[i + 1][1], pts[i + 1][2]) for i in 1:(length(pts) - 1)]
    arc(cx, cy, rx, ry, a0, a1; n = 8) = [
        seg(
            cx + rx * cos(a0 + (a1 - a0) * (i - 1) / n),
            cy + ry * sin(a0 + (a1 - a0) * (i - 1) / n),
            cx + rx * cos(a0 + (a1 - a0) * i / n),
            cy + ry * sin(a0 + (a1 - a0) * i / n),
        ) for i in 1:n
    ]

    g = Dict{Char, Tuple{Float32, Vector{NTuple{4, Float32}}}}()
    g[' '] = (0.42f0, NTuple{4, Float32}[])
    g['.'] = (0.28f0, [seg(0.14, 0.94, 0.14, 0.99)])
    g[','] = (0.30f0, [seg(0.16, 0.94, 0.10, 1.08)])
    g[':'] = (0.30f0, [seg(0.15, 0.42, 0.15, 0.46), seg(0.15, 0.92, 0.15, 0.96)])
    g['-'] = (0.48f0, [seg(0.10, 0.56, 0.38, 0.56)])
    g['+'] = (0.58f0, [seg(0.10, 0.56, 0.48, 0.56), seg(0.29, 0.36, 0.29, 0.76)])
    g['='] = (0.58f0, [seg(0.10, 0.46, 0.48, 0.46), seg(0.10, 0.66, 0.48, 0.66)])
    g['/'] = (0.46f0, [seg(0.08, 1.00, 0.38, 0.08)])
    g['|'] = (0.30f0, [seg(0.15, 0.06, 0.15, 1.02)])
    g['('] = (0.36f0, arc(0.42, 0.54, 0.28, 0.50, 2.25, 4.03; n = 8))
    g[')'] = (0.36f0, arc(-0.06, 0.54, 0.28, 0.50, -0.89, 0.89; n = 8))
    g['['] = (0.36f0, poly((0.28, 0.08), (0.12, 0.08), (0.12, 1.00), (0.28, 1.00)))
    g[']'] = (0.36f0, poly((0.08, 0.08), (0.24, 0.08), (0.24, 1.00), (0.08, 1.00)))
    g['_'] = (0.56f0, [seg(0.06, 1.04, 0.50, 1.04)])
    g['%'] = (0.76f0, vcat([seg(0.12, 0.96, 0.64, 0.12)], arc(0.20, 0.24, 0.10, 0.12, 0, 2pi; n = 8), arc(0.56, 0.84, 0.10, 0.12, 0, 2pi; n = 8)))
    g['>'] = (0.56f0, poly((0.12, 0.32), (0.44, 0.56), (0.12, 0.80)))
    g['<'] = (0.56f0, poly((0.44, 0.32), (0.12, 0.56), (0.44, 0.80)))
    g['&'] = (0.72f0, vcat(arc(0.32, 0.28, 0.14, 0.16, 0.4, 2pi - 0.1; n = 10), [seg(0.22, 0.40, 0.58, 0.98)], arc(0.28, 0.74, 0.18, 0.24, 0.35, 1.45 * pi; n = 9), [seg(0.45, 0.88, 0.60, 0.56)]))
    g['·'] = (0.36f0, [seg(0.18, 0.54, 0.18, 0.58)])

    g['0'] = (0.64f0, arc(0.32, 0.54, 0.22, 0.44, 0.0, 2pi; n = 14))
    g['1'] = (0.56f0, vcat(poly((0.16, 0.24), (0.30, 0.10), (0.30, 0.98)), [seg(0.14, 0.98, 0.46, 0.98)]))
    g['2'] = (0.62f0, vcat(arc(0.31, 0.31, 0.21, 0.21, pi, 2pi + 0.25; n = 10), poly((0.51, 0.36), (0.10, 0.98), (0.52, 0.98))))
    g['3'] = (0.62f0, vcat(arc(0.30, 0.31, 0.20, 0.21, -2.55, 1.57; n = 9), arc(0.30, 0.75, 0.22, 0.23, -1.57, 2.55; n = 9)))
    g['4'] = (0.64f0, vcat(poly((0.44, 0.98), (0.44, 0.10), (0.08, 0.68), (0.54, 0.68))))
    g['5'] = (0.62f0, vcat(poly((0.50, 0.10), (0.14, 0.10), (0.12, 0.48)), arc(0.31, 0.72, 0.22, 0.26, -2.15, 2.45; n = 10)))
    g['6'] = (0.64f0, vcat(arc(0.34, 0.54, 0.24, 0.44, 2.55, 5.65; n = 9), arc(0.32, 0.72, 0.22, 0.26, 0.0, 2pi; n = 12)))
    g['7'] = (0.60f0, poly((0.10, 0.10), (0.52, 0.10), (0.24, 0.98)))
    g['8'] = (0.64f0, vcat(arc(0.32, 0.31, 0.19, 0.21, 0.0, 2pi; n = 10), arc(0.32, 0.75, 0.22, 0.23, 0.0, 2pi; n = 12)))
    g['9'] = (0.64f0, vcat(arc(0.32, 0.36, 0.22, 0.26, 0.0, 2pi; n = 12), arc(0.30, 0.54, 0.24, 0.44, -0.55, 2.45; n = 9)))

    g['A'] = (0.70f0, vcat(poly((0.08, 0.98), (0.35, 0.10), (0.62, 0.98)), [seg(0.18, 0.68, 0.52, 0.68)]))
    g['B'] = (0.68f0, vcat(poly((0.12, 0.98), (0.12, 0.10), (0.36, 0.10)), arc(0.36, 0.31, 0.20, 0.21, -pi/2, pi/2; n = 7), [seg(0.12, 0.52, 0.38, 0.52)], arc(0.38, 0.75, 0.22, 0.23, -pi/2, pi/2; n = 7), [seg(0.12, 0.98, 0.38, 0.98)]))
    g['C'] = (0.68f0, arc(0.38, 0.54, 0.28, 0.44, 0.65, 2pi - 0.65; n = 12))
    g['D'] = (0.70f0, vcat(poly((0.12, 0.98), (0.12, 0.10), (0.32, 0.10)), arc(0.32, 0.54, 0.28, 0.44, -pi/2, pi/2; n = 10), [seg(0.12, 0.98, 0.32, 0.98)]))
    g['E'] = (0.62f0, vcat(poly((0.52, 0.10), (0.12, 0.10), (0.12, 0.98), (0.52, 0.98)), [seg(0.12, 0.52, 0.46, 0.52)]))
    g['F'] = (0.58f0, vcat(poly((0.50, 0.10), (0.12, 0.10), (0.12, 0.98)), [seg(0.12, 0.52, 0.44, 0.52)]))
    g['G'] = (0.72f0, vcat(arc(0.38, 0.54, 0.28, 0.44, 0.15, 2pi - 0.60; n = 12), poly((0.40, 0.56), (0.64, 0.56), (0.64, 0.98))))
    g['H'] = (0.70f0, [seg(0.12, 0.10, 0.12, 0.98), seg(0.58, 0.10, 0.58, 0.98), seg(0.12, 0.52, 0.58, 0.52)])
    g['I'] = (0.32f0, [seg(0.16, 0.10, 0.16, 0.98)])
    g['J'] = (0.54f0, vcat([seg(0.42, 0.10, 0.42, 0.76)], arc(0.24, 0.76, 0.18, 0.22, 0.0, 2.7; n = 7)))
    g['K'] = (0.66f0, [seg(0.12, 0.10, 0.12, 0.98), seg(0.56, 0.10, 0.12, 0.58), seg(0.26, 0.44, 0.58, 0.98)])
    g['L'] = (0.58f0, poly((0.12, 0.10), (0.12, 0.98), (0.50, 0.98)))
    g['M'] = (0.84f0, poly((0.12, 0.98), (0.12, 0.10), (0.42, 0.68), (0.72, 0.10), (0.72, 0.98)))
    g['N'] = (0.70f0, poly((0.12, 0.98), (0.12, 0.10), (0.58, 0.98), (0.58, 0.10)))
    g['O'] = (0.74f0, arc(0.37, 0.54, 0.27, 0.44, 0.0, 2pi; n = 14))
    g['P'] = (0.66f0, vcat(poly((0.12, 0.98), (0.12, 0.10), (0.36, 0.10)), arc(0.36, 0.33, 0.22, 0.23, -pi/2, pi/2; n = 8), [seg(0.12, 0.56, 0.36, 0.56)]))
    g['Q'] = (0.76f0, vcat(arc(0.37, 0.54, 0.27, 0.44, 0.0, 2pi; n = 14), [seg(0.44, 0.76, 0.66, 1.02)]))
    g['R'] = (0.68f0, vcat(poly((0.12, 0.98), (0.12, 0.10), (0.36, 0.10)), arc(0.36, 0.33, 0.22, 0.23, -pi/2, pi/2; n = 8), [seg(0.12, 0.56, 0.36, 0.56), seg(0.36, 0.56, 0.58, 0.98)]))
    g['S'] = (0.64f0, vcat(arc(0.32, 0.31, 0.20, 0.21, 1.57, 5.75; n = 9), arc(0.32, 0.75, 0.22, 0.23, -1.57, 2.65; n = 9)))
    g['T'] = (0.64f0, [seg(0.06, 0.10, 0.58, 0.10), seg(0.32, 0.10, 0.32, 0.98)])
    g['U'] = (0.70f0, vcat([seg(0.12, 0.10, 0.12, 0.70)], arc(0.35, 0.70, 0.23, 0.28, 0.0, pi; n = 8), [seg(0.58, 0.70, 0.58, 0.10)]))
    g['V'] = (0.68f0, poly((0.08, 0.10), (0.34, 0.98), (0.60, 0.10)))
    g['W'] = (0.90f0, poly((0.08, 0.10), (0.24, 0.98), (0.45, 0.34), (0.66, 0.98), (0.82, 0.10)))
    g['X'] = (0.66f0, [seg(0.10, 0.10, 0.56, 0.98), seg(0.56, 0.10, 0.10, 0.98)])
    g['Y'] = (0.66f0, [seg(0.08, 0.10, 0.33, 0.54), seg(0.58, 0.10, 0.33, 0.54), seg(0.33, 0.54, 0.33, 0.98)])
    g['Z'] = (0.64f0, poly((0.10, 0.10), (0.54, 0.10), (0.10, 0.98), (0.54, 0.98)))

    g['a'] = (0.58f0, vcat(arc(0.28, 0.72, 0.20, 0.26, 0.0, 2pi; n = 10), [seg(0.48, 0.46, 0.48, 0.98)]))
    g['b'] = (0.60f0, vcat([seg(0.12, 0.08, 0.12, 0.98)], arc(0.32, 0.72, 0.20, 0.26, 0.0, 2pi; n = 10)))
    g['c'] = (0.54f0, arc(0.30, 0.72, 0.20, 0.26, 0.65, 2pi - 0.65; n = 10))
    g['d'] = (0.60f0, vcat(arc(0.28, 0.72, 0.20, 0.26, 0.0, 2pi; n = 10), [seg(0.48, 0.08, 0.48, 0.98)]))
    g['e'] = (0.58f0, vcat([seg(0.10, 0.70, 0.48, 0.70)], arc(0.29, 0.72, 0.20, 0.26, 0.72, 2pi - 0.08; n = 10)))
    g['f'] = (0.38f0, vcat(arc(0.28, 0.24, 0.12, 0.16, pi, 1.85 * pi; n = 6), [seg(0.16, 0.24, 0.16, 0.98), seg(0.06, 0.46, 0.34, 0.46)]))
    g['g'] = (0.60f0, vcat(arc(0.28, 0.72, 0.20, 0.25, 0.0, 2pi; n = 10), [seg(0.48, 0.46, 0.48, 1.06)], arc(0.29, 1.06, 0.19, 0.18, 0.0, 2.75; n = 7)))
    g['h'] = (0.58f0, vcat([seg(0.12, 0.08, 0.12, 0.98)], arc(0.30, 0.64, 0.18, 0.18, pi, 2pi; n = 6), [seg(0.48, 0.64, 0.48, 0.98)]))
    g['i'] = (0.28f0, [seg(0.14, 0.46, 0.14, 0.98), seg(0.14, 0.22, 0.14, 0.26)])
    g['j'] = (0.30f0, vcat([seg(0.18, 0.46, 0.18, 1.06), seg(0.18, 0.22, 0.18, 0.26)], arc(0.06, 1.06, 0.12, 0.14, 0.0, 2.3; n = 5)))
    g['k'] = (0.54f0, [seg(0.12, 0.08, 0.12, 0.98), seg(0.46, 0.46, 0.12, 0.78), seg(0.24, 0.68, 0.48, 0.98)])
    g['l'] = (0.28f0, [seg(0.14, 0.08, 0.14, 0.98)])
    g['m'] = (0.86f0, vcat([seg(0.12, 0.46, 0.12, 0.98)], arc(0.28, 0.62, 0.16, 0.16, pi, 2pi; n = 5), [seg(0.44, 0.62, 0.44, 0.98)], arc(0.60, 0.62, 0.16, 0.16, pi, 2pi; n = 5), [seg(0.76, 0.62, 0.76, 0.98)]))
    g['n'] = (0.58f0, vcat([seg(0.12, 0.46, 0.12, 0.98)], arc(0.30, 0.64, 0.18, 0.18, pi, 2pi; n = 6), [seg(0.48, 0.64, 0.48, 0.98)]))
    g['o'] = (0.60f0, arc(0.30, 0.72, 0.20, 0.26, 0.0, 2pi; n = 12))
    g['p'] = (0.60f0, vcat([seg(0.12, 0.46, 0.12, 1.24)], arc(0.32, 0.72, 0.20, 0.26, 0.0, 2pi; n = 10)))
    g['q'] = (0.60f0, vcat(arc(0.28, 0.72, 0.20, 0.26, 0.0, 2pi; n = 10), [seg(0.48, 0.46, 0.48, 1.24)]))
    g['r'] = (0.40f0, vcat([seg(0.12, 0.46, 0.12, 0.98)], arc(0.28, 0.62, 0.16, 0.16, pi, 1.72 * pi; n = 5)))
    g['s'] = (0.54f0, vcat(arc(0.27, 0.58, 0.16, 0.13, 1.57, 5.7; n = 7), arc(0.27, 0.85, 0.17, 0.13, -1.57, 2.7; n = 7)))
    g['t'] = (0.40f0, vcat([seg(0.16, 0.20, 0.16, 0.86), seg(0.06, 0.46, 0.34, 0.46)], arc(0.28, 0.86, 0.12, 0.12, 0.65 * pi, pi; n = 4)))
    g['u'] = (0.58f0, vcat([seg(0.12, 0.46, 0.12, 0.80)], arc(0.30, 0.80, 0.18, 0.18, 0.0, pi; n = 6), [seg(0.48, 0.46, 0.48, 0.98)]))
    g['v'] = (0.54f0, poly((0.08, 0.46), (0.27, 0.98), (0.46, 0.46)))
    g['w'] = (0.78f0, poly((0.08, 0.46), (0.22, 0.98), (0.39, 0.58), (0.56, 0.98), (0.70, 0.46)))
    g['x'] = (0.54f0, [seg(0.10, 0.46, 0.44, 0.98), seg(0.44, 0.46, 0.10, 0.98)])
    g['y'] = (0.54f0, [seg(0.08, 0.46, 0.27, 0.96), seg(0.46, 0.46, 0.18, 1.24)])
    g['z'] = (0.54f0, poly((0.10, 0.46), (0.44, 0.46), (0.10, 0.98), (0.44, 0.98)))
    return g
end

struct RasterizedFont
    px_height::Float32
    glyphs::Dict{Char, Tuple{Int, Matrix{Float32}}}
    pad_y_top::Int
end

"""
    build_rasterized_font(strokes, px_height; stroke_width=1.45) -> RasterizedFont

Pre-rasterize anti-aliased vector stroke glyphs at `px_height` using 2x2
supersampled analytical capsule SDF coverage for crisp light-theme typography.
"""
function build_rasterized_font(strokes, px_height::Float64; stroke_width::Float64 = 1.45)
    h = Float32(px_height)
    rad = Float32(0.5 * stroke_width)
    pad_top = ceil(Int, rad + 2.0f0)
    pad_bot = ceil(Int, 0.30f0 * h + rad + 2.0f0)
    mh = ceil(Int, h) + pad_top + pad_bot
    glyphs = Dict{Char, Tuple{Int, Matrix{Float32}}}()
    for (ch, (adv_norm, segs)) in strokes
        adv = max(2, round(Int, adv_norm * h))
        mw = adv + ceil(Int, 2.0f0 * rad + 4.0f0)
        mask = zeros(Float32, mw, mh)
        if !isempty(segs)
            ox = Float32(ceil(Int, rad + 1.0f0))
            oy = Float32(pad_top)
            @inbounds for y in 1:mh, x in 1:mw
                acc = 0.0f0
                for sj in (-0.25f0, 0.25f0), si in (-0.25f0, 0.25f0)
                    px = Float32(x) + si - ox
                    py = Float32(y) + sj - oy
                    dmin = 1.0f9
                    for (x0, y0, x1, y1) in segs
                        d = dist_point_to_seg(px, py, x0 * h, y0 * h, x1 * h, y1 * h)
                        d < dmin && (dmin = d)
                    end
                    acc += clamp(rad + 0.55f0 - dmin, 0.0f0, 1.0f0)
                end
                mask[x, y] = 0.25f0 * acc
            end
        end
        glyphs[ch] = (adv, mask)
    end
    return RasterizedFont(h, glyphs, pad_top)
end

function text_width_px(font::RasterizedFont, str::AbstractString)
    w = 0
    for ch in str
        adv, _ = get(font.glyphs, ch, font.glyphs[' '])
        w += adv
    end
    return w
end

function draw_text_aa!(c::RGB24Canvas, font::RasterizedFont, x0::Int, y0::Int, str::AbstractString, col::NTuple{3, Float32}; align::Symbol = :left)
    cx = if align === :right
        x0 - text_width_px(font, str)
    elseif align === :center
        x0 - div(text_width_px(font, str), 2)
    else
        x0
    end
    r, g, b = col
    for ch in str
        adv, mask = get(font.glyphs, ch, font.glyphs[' '])
        mw, mh = size(mask)
        @inbounds for j in 1:mh
            py = y0 + j - font.pad_y_top
            (1 <= py <= c.h) || continue
            for i in 1:mw
                a = mask[i, j]
                a <= 1.0f-3 && continue
                px = cx + i - 2
                blend_pixel!(c, px, py, r, g, b, a)
            end
        end
        cx += adv
    end
end

function crc32_bytes(data::AbstractVector{UInt8})
    crc = UInt32(0xffffffff)
    @inbounds for b in data
        crc = xor(crc, UInt32(b))
        for _ in 1:8
            crc = isodd(crc) ? xor(crc >> 1, UInt32(0xedb88320)) : (crc >> 1)
        end
    end
    return xor(crc, UInt32(0xffffffff))
end

function adler32_bytes(data::AbstractVector{UInt8})
    a = UInt32(1)
    b = UInt32(0)
    @inbounds for byte in data
        a = (a + UInt32(byte)) % UInt32(65521)
        b = (b + a) % UInt32(65521)
    end
    return (b << 16) | a
end

"""
    write_rgb24_png(path, canvas)

Write a truecolor 24-bit RGB PNG file from `RGB24Canvas` with zero external
dependencies.
"""
function write_rgb24_png(path::AbstractString, c::RGB24Canvas)
    w, h = c.w, c.h
    row_bytes = 3 * w
    raw = Vector{UInt8}(undef, h * (1 + row_bytes))
    @inbounds for y in 1:h
        dst = (y - 1) * (1 + row_bytes) + 1
        src = (y - 1) * row_bytes + 1
        raw[dst] = UInt8(0)
        copyto!(raw, dst + 1, c.data, src, row_bytes)
    end

    zbuf = UInt8[0x78, 0x01]
    n_raw = length(raw)
    i = 1
    while i <= n_raw
        len = min(65535, n_raw - i + 1)
        final_flag = (i + len - 1 == n_raw) ? UInt8(0x01) : UInt8(0x00)
        push!(zbuf, final_flag)
        push!(zbuf, UInt8(len & 0xff), UInt8((len >> 8) & 0xff))
        nlen = xor(UInt16(len), UInt16(0xffff))
        push!(zbuf, UInt8(nlen & 0xff), UInt8((nlen >> 8) & 0xff))
        append!(zbuf, view(raw, i:(i + len - 1)))
        i += len
    end
    ad = adler32_bytes(raw)
    push!(zbuf, UInt8((ad >> 24) & 0xff), UInt8((ad >> 16) & 0xff), UInt8((ad >> 8) & 0xff), UInt8(ad & 0xff))

    function write_chunk(io::IO, tag::String, payload::Vector{UInt8})
        write(io, hton(UInt32(length(payload))))
        chunk_body = vcat(Vector{UInt8}(codeunits(tag)), payload)
        write(io, chunk_body)
        write(io, hton(crc32_bytes(chunk_body)))
    end

    ihdr = UInt8[]
    for val in (UInt32(w), UInt32(h))
        push!(ihdr, UInt8((val >> 24) & 0xff), UInt8((val >> 16) & 0xff), UInt8((val >> 8) & 0xff), UInt8(val & 0xff))
    end
    append!(ihdr, UInt8[0x08, 0x02, 0x00, 0x00, 0x00])

    open(path, "w") do io
        write(io, UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
        write_chunk(io, "IHDR", ihdr)
        write_chunk(io, "IDAT", zbuf)
        write_chunk(io, "IEND", UInt8[])
    end
    return String(path)
end

function blade_orientation_quat(azimuth::Float64, pitch::Float64)
    permute_axes = quat_from_axis_angle(1.0, 1.0, 1.0, 2.0 * pi / 3.0)
    pitch_about_span = quat_from_axis_angle(0.0, 1.0, 0.0, -pitch)
    spin = quat_from_axis_angle(1.0, 0.0, 0.0, azimuth)
    return quat_normalize(quat_mul(spin, quat_mul(pitch_about_span, permute_axes)))
end

Base.@kwdef struct TransonicRotorGeometry
    n_blades::Int = 3
    hub_radius::Float64 = 0.16
    root_radius::Float64 = 0.16
    tip_radius::Float64 = 1.0
    chord_half_width::Float64 = 0.075
    half_thickness::Float64 = 0.018
    pitch::Float64 = deg2rad(15.5)
end

function build_rotor_sdf(g::TransonicRotorGeometry, azimuth::Float64)
    span_half = 0.5 * (g.tip_radius - g.half_thickness - g.root_radius)
    r_center = g.root_radius + span_half
    blade(a) = RigidBodySDF(
        RoundedPlateObstacleSDF(span_half, g.chord_half_width, g.half_thickness),
        0.0, r_center * cos(a), r_center * sin(a),
        blade_orientation_quat(a, g.pitch),
    )
    hub = SphereObstacleSDF(0.0, 0.0, 0.0, g.hub_radius)
    da = 2.0 * pi / g.n_blades
    return CompositeSDF(hub, blade(azimuth), blade(azimuth + da), blade(azimuth + 2.0 * da))
end

@inline function smoothstep_f64(t::Float64)
    x = clamp(t, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)
end

"""
    compute_rotor_mesh_velocity_kernel!(...)

Compute smooth 3D generator velocities for the spinning rotor:
- Inside the inner blade/wall-layer core (`r <= r_inner && |x| <= a_inner`),
  generators follow exact `SO(3)` rigid rotation keeping anisotropic wall layers
  orthogonal and locked to the blades.
- Across the smooth transition shell (`r_inner -> r_outer`, `a_inner -> a_outer`),
  rigid rotation blends continuously (`smoothstep`) into quasi-Lagrangian
  perturbation advection `(u - u_inf, v, w)` plus capped metric-weighted Lloyd
  drift, eliminating any artificial shear discontinuity outside the blade tip.
"""
@kernel function compute_rotor_mesh_velocity_kernel!(
    vx, vy, vz,
    @Const(gx), @Const(gy), @Const(gz),
    @Const(u), @Const(v), @Const(w),
    @Const(lloyd_dx), @Const(lloyd_dy), @Const(lloyd_dz),
    @Const(cell_h),
    u_inf::Float64,
    omega::Float64,
    dt::Float64,
    r_inner::Float64,
    r_outer::Float64,
    a_inner::Float64,
    a_outer::Float64,
    lloyd_gain::Float64,
)
    i = Int32(@index(Global))
    @inbounds begin
        ax = gx[i]
        ry = gy[i]
        rz = gz[i]
        r = sqrt(ry * ry + rz * rz)
        wr = 1.0 - smoothstep_f64((r - r_inner) / max(r_outer - r_inner, 1.0e-6))
        wa = 1.0 - smoothstep_f64((abs(ax) - a_inner) / max(a_outer - a_inner, 1.0e-6))
        alpha_rigid = wr * wa

        inv_dt = 1.0 / dt
        dtheta = omega * dt
        c_m1 = cos(dtheta) - 1.0
        s_th = sin(dtheta)
        vx_rig = 0.0
        vy_rig = (c_m1 * ry - s_th * rz) * inv_dt
        vz_rig = (s_th * ry + c_m1 * rz) * inv_dt

        if alpha_rigid >= 1.0 - 1.0e-12
            vx[i] = vx_rig
            vy[i] = vy_rig
            vz[i] = vz_rig
        else
            drift_x = lloyd_gain * lloyd_dx[i]
            drift_y = lloyd_gain * lloyd_dy[i]
            drift_z = lloyd_gain * lloyd_dz[i]
            drift_mag = sqrt(drift_x * drift_x + drift_y * drift_y + drift_z * drift_z)
            drift_cap = 0.18 * cell_h[i]
            if drift_mag > drift_cap && drift_mag > 1.0e-30
                sc = drift_cap / drift_mag
                drift_x *= sc; drift_y *= sc; drift_z *= sc
            end
            vx_out = (u[i] - u_inf) + drift_x * inv_dt
            vy_out = v[i] + drift_y * inv_dt
            vz_out = w[i] + drift_z * inv_dt
            w_out = 1.0 - alpha_rigid
            vx[i] = alpha_rigid * vx_rig + w_out * vx_out
            vy[i] = alpha_rigid * vy_rig + w_out * vy_out
            vz[i] = alpha_rigid * vz_rig + w_out * vz_out
        end
    end
end

@kernel function compute_metric_lloyd_drift_kernel!(
    dx_out, dy_out, dz_out,
    @Const(gen_x), @Const(gen_y), @Const(gen_z),
    @Const(centroid_x), @Const(centroid_y), @Const(centroid_z),
    @Const(h_target),
    @Const(cell_face_offsets), @Const(cell_face_ids), @Const(cell_face_sign),
    @Const(face_owner), @Const(face_neighbor), @Const(face_tag),
    @Const(face_area), @Const(face_nx), @Const(face_ny), @Const(face_nz),
    @Const(face_dist),
    metric_weight::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        dx_c = centroid_x[c] - gen_x[c]
        dy_c = centroid_y[c] - gen_y[c]
        dz_c = centroid_z[c] - gen_z[c]

        s = cell_face_offsets[c]
        e = cell_face_offsets[c + Int32(1)] - Int32(1)
        hc = max(h_target[c], 1.0e-12)
        mx = 0.0; my = 0.0; mz = 0.0
        w_sum = 0.0
        for idx in s:e
            f = cell_face_ids[idx]
            tag = face_tag[f]
            if tag == FACE_INTERIOR || tag == FACE_PERIODIC
                sgn = Float64(cell_face_sign[idx])
                nbr = sgn > 0.0 ? face_neighbor[f] : face_owner[f]
                if nbr > Int32(0) && nbr != c
                    hn = max(h_target[nbr], 1.0e-12)
                    pull = clamp((hc - hn) / max(hc, hn), -0.5, 0.5)
                    wt = face_area[f]
                    d_step = pull * 0.25 * face_dist[f]
                    mx += wt * d_step * (sgn * face_nx[f])
                    my += wt * d_step * (sgn * face_ny[f])
                    mz += wt * d_step * (sgn * face_nz[f])
                    w_sum += wt
                end
            end
        end
        if w_sum > 1.0e-30
            inv_w = metric_weight / w_sum
            dx_c += mx * inv_w
            dy_c += my * inv_w
            dz_c += mz * inv_w
        end
        dx_out[c] = dx_c
        dy_out[c] = dy_c
        dz_out[c] = dz_c
    end
end

struct Camera3D
    eye_x::Float64
    eye_y::Float64
    eye_z::Float64
    rx::Float64; ry::Float64; rz::Float64
    ux::Float64; uy::Float64; uz::Float64
    fx::Float64; fy::Float64; fz::Float64
    focal::Float64
    pw::Int32
    ph::Int32
end

function make_orbit_camera(pw::Int, ph::Int, center::NTuple{3, Float64}, dist::Float64, yaw::Float64, elev::Float64, focal::Float64)
    ce, se = cos(elev), sin(elev)
    cy, sy = cos(yaw), sin(yaw)
    eye_x = center[1] - dist * ce * sin(yaw)
    eye_y = center[2] + dist * se
    eye_z = center[3] + dist * ce * cos(yaw)

    fx = center[1] - eye_x
    fy = center[2] - eye_y
    fz = center[3] - eye_z
    fn = sqrt(fx * fx + fy * fy + fz * fz)
    fx /= fn; fy /= fn; fz /= fn

    rx = -fz
    ry = 0.0
    rz = fx
    rn = sqrt(rx * rx + rz * rz)
    if rn < 1.0e-8
        rx = 1.0; ry = 0.0; rz = 0.0
    else
        rx /= rn; rz /= rn
    end

    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx
    return Camera3D(eye_x, eye_y, eye_z, rx, ry, rz, ux, uy, uz, fx, fy, fz, focal, Int32(pw), Int32(ph))
end

@inline function project_point(cam::Camera3D, x::Float64, y::Float64, z::Float64)
    dx = x - cam.eye_x
    dy = y - cam.eye_y
    dz = z - cam.eye_z
    depth = dx * cam.fx + dy * cam.fy + dz * cam.fz
    if depth <= 0.05
        return (0.0, 0.0, depth, false)
    end
    cx = dx * cam.rx + dy * cam.ry + dz * cam.rz
    cy = dx * cam.ux + dy * cam.uy + dz * cam.uz
    inv_d = cam.focal / depth
    sx = 0.5 * Float64(cam.pw) + cx * inv_d
    sy = 0.5 * Float64(cam.ph) - cy * inv_d
    return (sx, sy, depth, true)
end

@inline function camera_ray(cam::Camera3D, px::Int32, py::Int32)
    u = (Float64(px) - 0.5 - 0.5 * Float64(cam.pw)) / cam.focal
    v = (0.5 * Float64(cam.ph) - (Float64(py) - 0.5)) / cam.focal
    dx = cam.fx + u * cam.rx + v * cam.ux
    dy = cam.fy + u * cam.ry + v * cam.uy
    dz = cam.fz + u * cam.rz + v * cam.uz
    inv_n = 1.0 / sqrt(dx * dx + dy * dy + dz * dz)
    return (dx * inv_n, dy * inv_n, dz * inv_n)
end

@inline function ray_sphere_intersect(ox::Float64, oy::Float64, oz::Float64, dx::Float64, dy::Float64, dz::Float64, radius::Float64)
    b = ox * dx + oy * dy + oz * dz
    c = ox * ox + oy * oy + oz * oz - radius * radius
    disc = b * b - c
    disc < 0.0 && return (1.0e9, -1.0e9)
    sd = sqrt(disc)
    return (max(0.05, -b - sd), -b + sd)
end

@inline function raymarch_rotor_sdf(
    ox::Float64, oy::Float64, oz::Float64,
    dx::Float64, dy::Float64, dz::Float64,
    sdf::AbstractFluidSDF,
)
    t0, t1 = ray_sphere_intersect(ox, oy, oz, dx, dy, dz, 1.08)
    t0 >= t1 && return (1.0e9, 0.0, 0.0, 0.0)
    t = t0
    for _ in 1:72
        px = ox + t * dx
        py = oy + t * dy
        pz = oz + t * dz
        phi, nx, ny, nz = eval_sdf(sdf, px, py, pz)
        if phi <= 1.2e-4
            return (t, nx, ny, nz)
        end
        t += max(phi, 1.5e-3)
        t > t1 && break
    end
    return (1.0e9, 0.0, 0.0, 0.0)
end

@inline function shade_metallic_rotor(nx::Float64, ny::Float64, nz::Float64, dx::Float64, dy::Float64, dz::Float64)
    l1x, l1y, l1z = 0.44, 0.76, 0.48
    l2x, l2y, l2z = -0.58, 0.48, -0.66
    vx, vy, vz = -dx, -dy, -dz

    nd1 = max(0.0, nx * l1x + ny * l1y + nz * l1z)
    nd2 = max(0.0, nx * l2x + ny * l2y + nz * l2z)

    hx = l1x + vx; hy = l1y + vy; hz = l1z + vz
    hn = 1.0 / max(sqrt(hx * hx + hy * hy + hz * hz), 1.0e-12)
    spec = max(0.0, nx * hx * hn + ny * hy * hn + nz * hz * hn)^28
    fres = (1.0 - max(0.0, nx * vx + ny * vy + nz * vz))^3

    base_r = 0.25 + 0.42 * nd1 + 0.14 * nd2 + 0.34 * spec + 0.12 * fres
    base_g = 0.29 + 0.44 * nd1 + 0.16 * nd2 + 0.35 * spec + 0.14 * fres
    base_b = 0.35 + 0.46 * nd1 + 0.20 * nd2 + 0.38 * spec + 0.18 * fres
    return (
        Float32(clamp(base_r * 255.0, 0.0, 255.0)),
        Float32(clamp(base_g * 255.0, 0.0, 255.0)),
        Float32(clamp(base_b * 255.0, 0.0, 255.0)),
    )
end

@inline function studio_backdrop_rgb(py::Int32, ph::Int32)
    t = Float32(py - 1) / Float32(max(ph - Int32(1), Int32(1)))
    r = 250.0f0 - 14.0f0 * t
    g = 252.0f0 - 11.0f0 * t
    b = 255.0f0 - 7.0f0 * t
    return (r, g, b)
end

@inline function spacing_colormap_light(t_in::Float32)
    t = clamp(t_in, 0.0f0, 1.0f0)
    if t < 0.33f0
        s = t / 0.33f0
        return (240.0f0 - 38.0f0 * s, 245.0f0 - 15.0f0 * s, 250.0f0 - 5.0f0 * s)
    elseif t < 0.68f0
        s = (t - 0.33f0) / 0.35f0
        return (202.0f0 - 110.0f0 * s, 230.0f0 - 32.0f0 * s, 245.0f0 - 18.0f0 * s)
    else
        s = (t - 0.68f0) / 0.32f0
        return (92.0f0 - 74.0f0 * s, 198.0f0 - 68.0f0 * s, 227.0f0 - 44.0f0 * s)
    end
end

@inline function vortex_colormap_light(t_in::Float32)
    t = clamp(t_in, 0.0f0, 1.0f0)
    if t < 0.35f0
        s = t / 0.35f0
        return (29.0f0 - 16.0f0 * s, 78.0f0 + 70.0f0 * s, 216.0f0 - 26.0f0 * s)
    elseif t < 0.68f0
        s = (t - 0.35f0) / 0.33f0
        return (13.0f0 + 221.0f0 * s, 148.0f0 - 36.0f0 * s, 190.0f0 - 162.0f0 * s)
    else
        s = (t - 0.68f0) / 0.32f0
        return (234.0f0 - 14.0f0 * s, 112.0f0 - 74.0f0 * s, 28.0f0 + 10.0f0 * s)
    end
end

@kernel function compute_cell_h_and_shock_kernel!(
    sh_out, cell_h_out,
    @Const(vol), @Const(gx), @Const(gy), @Const(gz),
    @Const(u), @Const(v), @Const(w), @Const(p), @Const(c_snd),
    @Const(psi_shock),
    p_inf::Float64,
    inv_q_dyn::Float64,
    omega_mid::Float64,
    a_rigid::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        cell_h_out[c] = cbrt(max(vol[c], 1.0e-18))
        cp = (p[c] - p_inf) * inv_q_dyn
        rxy = hypot(gy[c], gz[c])
        vry = v[c] + omega_mid * gz[c]
        vrz = w[c] - omega_mid * gy[c]
        m_rel = sqrt(u[c] * u[c] + vry * vry + vrz * vrz) / max(c_snd[c], 1.0e-12)
        is_tip_shock = (m_rel > 0.95) && (psi_shock[c] > 0.16) && (abs(cp) > 0.05) && (rxy <= 1.08) && (abs(gx[c]) <= a_rigid)
        sh_out[c] = is_tip_shock ? Float32(psi_shock[c]) : 0.0f0
    end
end

@kernel function compute_tip_gradation_ratios_kernel!(
    ratio_out, in_tip_band,
    @Const(gx), @Const(gy), @Const(gz), @Const(cell_h),
    @Const(cell_face_offsets), @Const(cell_face_ids), @Const(cell_face_sign),
    @Const(face_owner), @Const(face_neighbor), @Const(face_tag),
)
    c = Int32(@index(Global))
    @inbounds begin
        r = hypot(gy[c], gz[c])
        if r >= 0.94 && r <= 1.32 && abs(gx[c]) <= 0.30
            hc = max(cell_h[c], 1.0e-12)
            s = cell_face_offsets[c]
            e = cell_face_offsets[c + Int32(1)] - Int32(1)
            rmax = 1.0
            for idx in s:e
                f = cell_face_ids[idx]
                if face_tag[f] == FACE_INTERIOR
                    nb = cell_face_sign[idx] == Int8(1) ? face_neighbor[f] : face_owner[f]
                    if nb > Int32(0) && nb != c
                        hn = max(cell_h[nb], 1.0e-12)
                        rat = hn > hc ? (hn / hc) : (hc / hn)
                        rat > rmax && (rmax = rat)
                    end
                end
            end
            ratio_out[c] = rmax
            in_tip_band[c] = Int32(1)
        else
            ratio_out[c] = 0.0
            in_tip_band[c] = Int32(0)
        end
    end
end

"""
    reconstruct_velocity_volume_kernel!(...)

Second-order WLSQ linear reconstruction of the 3D velocity field `(u, v, w)`
and tip-shock field from all unstructured Voronoi cells onto the visualization
voxel grid using a smooth C2 Wendland partition-of-unity kernel (including all
background/zero-vorticity cells so zero metaball lumpiness occurs).
"""
@kernel function reconstruct_velocity_volume_kernel!(
    vol_u, vol_v, vol_w, vol_sh, vol_wt,
    @Const(cx), @Const(cy), @Const(cz), @Const(cell_h),
    @Const(u), @Const(v), @Const(w),
    @Const(du_dx), @Const(du_dy), @Const(du_dz),
    @Const(dv_dx), @Const(dv_dy), @Const(dv_dz),
    @Const(dw_dx), @Const(dw_dy), @Const(dw_dz),
    @Const(sh_in),
    xmin::Float64, ymin::Float64, zmin::Float64,
    xmax::Float64, ymax::Float64, zmax::Float64,
    dx::Float64, inv_dx::Float64,
    nx::Int32, ny::Int32, nz::Int32,
    du_cap::Float64,
)
    c = Int32(@index(Global))
    @inbounds begin
        x = cx[c]; y = cy[c]; z = cz[c]
        rad = clamp(1.60 * cell_h[c], 1.85 * dx, 4.2 * dx)
        if x + rad < xmin || x - rad > xmax || y + rad < ymin || y - rad > ymax || z + rad < zmin || z - rad > zmax
            return
        end
        inv_r = 1.0 / rad
        ix0 = max(Int32(1), Int32(floor((x - rad - xmin) * inv_dx)) + Int32(1))
        ix1 = min(nx, Int32(ceil((x + rad - xmin) * inv_dx)) + Int32(1))
        iy0 = max(Int32(1), Int32(floor((y - rad - ymin) * inv_dx)) + Int32(1))
        iy1 = min(ny, Int32(ceil((y + rad - ymin) * inv_dx)) + Int32(1))
        iz0 = max(Int32(1), Int32(floor((z - rad - zmin) * inv_dx)) + Int32(1))
        iz1 = min(nz, Int32(ceil((z + rad - zmin) * inv_dx)) + Int32(1))
        (ix0 > ix1 || iy0 > iy1 || iz0 > iz1) && return

        uc = u[c]; vc = v[c]; wc = w[c]
        ux = du_dx[c]; uy = du_dy[c]; uz = du_dz[c]
        vx_g = dv_dx[c]; vy_g = dv_dy[c]; vz_g = dv_dz[c]
        wx_g = dw_dx[c]; wy_g = dw_dy[c]; wz_g = dw_dz[c]
        sv = sh_in[c]

        for kz in iz0:iz1
            vz = zmin + (Float64(kz) - 0.5) * dx
            ddz = vz - z
            dz_n = ddz * inv_r
            dz2 = dz_n * dz_n
            dz2 >= 1.0 && continue
            for ky in iy0:iy1
                vy = ymin + (Float64(ky) - 0.5) * dx
                ddy = vy - y
                dy_n = ddy * inv_r
                dyz2 = dy_n * dy_n + dz2
                dyz2 >= 1.0 && continue
                base = ((kz - Int32(1)) * ny + (ky - Int32(1))) * nx
                for kx in ix0:ix1
                    vx = xmin + (Float64(kx) - 0.5) * dx
                    ddx = vx - x
                    dx_n = ddx * inv_r
                    r2 = dx_n * dx_n + dyz2
                    r2 >= 1.0 && continue
                    r = sqrt(r2)
                    omr = 1.0 - r
                    omr2 = omr * omr
                    wt = Float32(omr2 * omr2 * (4.0 * r + 1.0))

                    du_val = clamp(ux * ddx + uy * ddy + uz * ddz, -du_cap, du_cap)
                    dv_val = clamp(vx_g * ddx + vy_g * ddy + vz_g * ddz, -du_cap, du_cap)
                    dw_val = clamp(wx_g * ddx + wy_g * ddy + wz_g * ddz, -du_cap, du_cap)

                    idx = base + kx
                    CUDA.@atomic vol_wt[idx] += wt
                    CUDA.@atomic vol_u[idx] += wt * Float32(uc + du_val)
                    CUDA.@atomic vol_v[idx] += wt * Float32(vc + dv_val)
                    CUDA.@atomic vol_w[idx] += wt * Float32(wc + dw_val)
                    if sv > 0.0f0
                        CUDA.@atomic vol_sh[idx] += wt * sv
                    end
                end
            end
        end
    end
end

@kernel function normalize_velocity_volume_kernel!(vol_u, vol_v, vol_w, vol_sh, @Const(vol_wt), u_inf::Float32)
    i = Int32(@index(Global))
    @inbounds begin
        w = vol_wt[i]
        if w > 1.0f-5
            inv_w = 1.0f0 / w
            vol_u[i] *= inv_w
            vol_v[i] *= inv_w
            vol_w[i] *= inv_w
            vol_sh[i] *= inv_w
        else
            vol_u[i] = u_inf
            vol_v[i] = 0.0f0
            vol_w[i] = 0.0f0
            vol_sh[i] = 0.0f0
        end
    end
end

"""
    compute_volume_q_omega_kernel!(...)

Compute smooth 2nd-order central-difference `Q`-criterion and vorticity
magnitude `|omega|` directly from the continuously reconstructed 3D velocity
volume, masking solid interiors and open-frontier boundaries.
"""
@kernel function compute_volume_q_omega_kernel!(
    vol_q, vol_om,
    @Const(vol_u), @Const(vol_v), @Const(vol_w), @Const(vol_wt),
    sdf::AbstractFluidSDF,
    xmin::Float64, ymin::Float64, zmin::Float64,
    dx::Float64,
    nx::Int32, ny::Int32, nz::Int32,
)
    idx = Int32(@index(Global))
    @inbounds begin
        ix = ((idx - Int32(1)) % nx) + Int32(1)
        rem = div(idx - Int32(1), nx)
        iy = (rem % ny) + Int32(1)
        iz = div(rem, ny) + Int32(1)
        if ix <= Int32(1) || ix >= nx || iy <= Int32(1) || iy >= ny || iz <= Int32(1) || iz >= nz || vol_wt[idx] <= 1.0f-5
            vol_q[idx] = 0.0f0
            vol_om[idx] = 0.0f0
            return
        end
        lin(a, b, c) = ((c - Int32(1)) * ny + (b - Int32(1))) * nx + a
        im_x = lin(ix - Int32(1), iy, iz); ip_x = lin(ix + Int32(1), iy, iz)
        im_y = lin(ix, iy - Int32(1), iz); ip_y = lin(ix, iy + Int32(1), iz)
        im_z = lin(ix, iy, iz - Int32(1)); ip_z = lin(ix, iy, iz + Int32(1))
        if vol_wt[im_x] <= 1.0f-5 || vol_wt[ip_x] <= 1.0f-5 ||
           vol_wt[im_y] <= 1.0f-5 || vol_wt[ip_y] <= 1.0f-5 ||
           vol_wt[im_z] <= 1.0f-5 || vol_wt[ip_z] <= 1.0f-5
            vol_q[idx] = 0.0f0
            vol_om[idx] = 0.0f0
            return
        end

        wx = xmin + (Float64(ix) - 0.5) * dx
        wy = ymin + (Float64(iy) - 0.5) * dx
        wz = zmin + (Float64(iz) - 0.5) * dx
        phi_v, _, _, _ = eval_sdf(sdf, wx, wy, wz)
        if phi_v <= 0.016
            vol_q[idx] = 0.0f0
            vol_om[idx] = 0.0f0
            return
        end

        inv_2dx = Float32(0.5 / dx)
        ux = (vol_u[ip_x] - vol_u[im_x]) * inv_2dx
        uy = (vol_u[ip_y] - vol_u[im_y]) * inv_2dx
        uz = (vol_u[ip_z] - vol_u[im_z]) * inv_2dx
        vx = (vol_v[ip_x] - vol_v[im_x]) * inv_2dx
        vy = (vol_v[ip_y] - vol_v[im_y]) * inv_2dx
        vz = (vol_v[ip_z] - vol_v[im_z]) * inv_2dx
        wx_d = (vol_w[ip_x] - vol_w[im_x]) * inv_2dx
        wy_d = (vol_w[ip_y] - vol_w[im_y]) * inv_2dx
        wz_d = (vol_w[ip_z] - vol_w[im_z]) * inv_2dx

        omx = wy_d - vz
        omy = uz - wx_d
        omz = vx - uy
        om_mag = sqrt(omx * omx + omy * omy + omz * omz)
        q_val = -0.5f0 * (ux * ux + vy * vy + wz_d * wz_d + 2.0f0 * (uy * vx + uz * wx_d + vz * wy_d))
        vol_q[idx] = q_val > 0.0f0 ? q_val : 0.0f0
        vol_om[idx] = om_mag
    end
end

@inline function sample_trilinear_f32(
    vol, x::Float64, y::Float64, z::Float64,
    xmin::Float64, ymin::Float64, zmin::Float64, inv_dx::Float64,
    nx::Int32, ny::Int32, nz::Int32,
)
    fx = (x - xmin) * inv_dx + 0.5
    fy = (y - ymin) * inv_dx + 0.5
    fz = (z - zmin) * inv_dx + 0.5
    if fx < 1.0 || fy < 1.0 || fz < 1.0 || fx >= Float64(nx) || fy >= Float64(ny) || fz >= Float64(nz)
        return 0.0f0
    end
    ix0 = Int32(floor(fx)); iy0 = Int32(floor(fy)); iz0 = Int32(floor(fz))
    tx = Float32(fx - Float64(ix0)); ty = Float32(fy - Float64(iy0)); tz = Float32(fz - Float64(iz0))
    ix1 = ix0 + Int32(1); iy1 = iy0 + Int32(1); iz1 = iz0 + Int32(1)
    lin(a, b, c) = ((c - Int32(1)) * ny + (b - Int32(1))) * nx + a
    @inbounds begin
        c000 = vol[lin(ix0, iy0, iz0)]; c100 = vol[lin(ix1, iy0, iz0)]
        c010 = vol[lin(ix0, iy1, iz0)]; c110 = vol[lin(ix1, iy1, iz0)]
        c001 = vol[lin(ix0, iy0, iz1)]; c101 = vol[lin(ix1, iy0, iz1)]
        c011 = vol[lin(ix0, iy1, iz1)]; c111 = vol[lin(ix1, iy1, iz1)]
    end
    c00 = c000 + tx * (c100 - c000)
    c10 = c010 + tx * (c110 - c010)
    c01 = c001 + tx * (c101 - c001)
    c11 = c011 + tx * (c111 - c011)
    c0 = c00 + ty * (c10 - c00)
    c1 = c01 + ty * (c11 - c01)
    return c0 + tz * (c1 - c0)
end

@inline function ray_box_intersect(
    ox::Float64, oy::Float64, oz::Float64,
    dx::Float64, dy::Float64, dz::Float64,
    xmin::Float64, xmax::Float64, ymin::Float64, ymax::Float64, zmin::Float64, zmax::Float64,
)
    tx1 = (xmin - ox) / (abs(dx) > 1.0e-12 ? dx : 1.0e-12)
    tx2 = (xmax - ox) / (abs(dx) > 1.0e-12 ? dx : 1.0e-12)
    tmin = min(tx1, tx2); tmax = max(tx1, tx2)
    ty1 = (ymin - oy) / (abs(dy) > 1.0e-12 ? dy : 1.0e-12)
    ty2 = (ymax - oy) / (abs(dy) > 1.0e-12 ? dy : 1.0e-12)
    tmin = max(tmin, min(ty1, ty2)); tmax = min(tmax, max(ty1, ty2))
    tz1 = (zmin - oz) / (abs(dz) > 1.0e-12 ? dz : 1.0e-12)
    tz2 = (zmax - oz) / (abs(dz) > 1.0e-12 ? dz : 1.0e-12)
    tmin = max(tmin, min(tz1, tz2)); tmax = min(tmax, max(tz1, tz2))
    return (max(0.05, tmin), tmax)
end

"""
    render_right_vortex_raymarch_kernel!(...)

GPU pixel raymarcher for the Right Hero Panel: renders the analytical brushed
metallic 3D rotor, glossy 3D Q-criterion helical wingtip vortex isosurfaces
(with bisection root refinement and central-difference studio Phong normals),
soft outer volumetric shear veil, and translucent transonic tip shock shells.
"""
@kernel function render_right_vortex_raymarch_kernel!(
    out_r, out_g, out_b,
    @Const(vol_q), @Const(vol_om), @Const(vol_sh),
    cam::Camera3D,
    sdf::AbstractFluidSDF,
    xmin::Float64, xmax::Float64,
    ymin::Float64, ymax::Float64,
    zmin::Float64, zmax::Float64,
    dx_v::Float64, inv_dx_v::Float64,
    nx::Int32, ny::Int32, nz::Int32,
    q_iso::Float32,
    q_veil::Float32,
)
    idx = Int32(@index(Global))
    @inbounds begin
        px = ((idx - Int32(1)) % cam.pw) + Int32(1)
        py = div(idx - Int32(1), cam.pw) + Int32(1)
        dx, dy, dz = camera_ray(cam, px, py)
        ox, oy, oz = cam.eye_x, cam.eye_y, cam.eye_z

        bg_r, bg_g, bg_b = studio_backdrop_rgb(py, cam.ph)
        t_sol, snx, sny, snz = raymarch_rotor_sdf(ox, oy, oz, dx, dy, dz, sdf)
        has_sol = t_sol < 1.0e8

        t0, t1 = ray_box_intersect(ox, oy, oz, dx, dy, dz, xmin, xmax, ymin, ymax, zmin, zmax)
        t_end = has_sol ? min(t1, t_sol) : t1

        acc_r = 0.0f0; acc_g = 0.0f0; acc_b = 0.0f0
        trans = 1.0f0

        if t0 < t_end
            ds = 0.007
            t = t0 + 0.5 * ds
            prev_t = t0
            hit_iso = false

            while t < t_end && trans > 0.04f0
                wx = ox + t * dx
                wy = oy + t * dy
                wz = oz + t * dz
                qv = sample_trilinear_f32(vol_q, wx, wy, wz, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)
                shv = sample_trilinear_f32(vol_sh, wx, wy, wz, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)

                if shv > 0.16f0
                    sa = clamp((shv - 0.16f0) * 0.45f0, 0.0f0, 0.22f0)
                    sr = 225.0f0; sg = 29.0f0; sb = 72.0f0
                    acc_r += trans * sa * sr
                    acc_g += trans * sa * sg
                    acc_b += trans * sa * sb
                    trans *= (1.0f0 - sa)
                end

                if !hit_iso && qv >= q_iso
                    ta = prev_t; tb = t
                    for _ in 1:6
                        tm = 0.5 * (ta + tb)
                        qm = sample_trilinear_f32(vol_q, ox + tm * dx, oy + tm * dy, oz + tm * dz, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)
                        if qm >= q_iso
                            tb = tm
                        else
                            ta = tm
                        end
                    end
                    th = 0.5 * (ta + tb)
                    hx = ox + th * dx; hy = oy + th * dy; hz = oz + th * dz
                    eps_g = 0.85 * dx_v
                    gqx = sample_trilinear_f32(vol_q, hx + eps_g, hy, hz, xmin, ymin, zmin, inv_dx_v, nx, ny, nz) -
                          sample_trilinear_f32(vol_q, hx - eps_g, hy, hz, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)
                    gqy = sample_trilinear_f32(vol_q, hx, hy + eps_g, hz, xmin, ymin, zmin, inv_dx_v, nx, ny, nz) -
                          sample_trilinear_f32(vol_q, hx, hy - eps_g, hz, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)
                    gqz = sample_trilinear_f32(vol_q, hx, hy, hz + eps_g, xmin, ymin, zmin, inv_dx_v, nx, ny, nz) -
                          sample_trilinear_f32(vol_q, hx, hy, hz - eps_g, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)
                    gn = sqrt(Float64(gqx)^2 + Float64(gqy)^2 + Float64(gqz)^2)
                    if gn > 1.0e-8
                        nx_i = -Float64(gqx) / gn
                        ny_i = -Float64(gqy) / gn
                        nz_i = -Float64(gqz) / gn
                    else
                        nx_i, ny_i, nz_i = -dx, -dy, -dz
                    end
                    if nx_i * (-dx) + ny_i * (-dy) + nz_i * (-dz) < 0.0
                        nx_i = -nx_i; ny_i = -ny_i; nz_i = -nz_i
                    end

                    om_hit = sample_trilinear_f32(vol_om, hx, hy, hz, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)
                    ct = clamp(log(max(om_hit, 1.2f0) / 1.2f0) / log(8.5f0), 0.0f0, 1.0f0)
                    cr, cg, cb = vortex_colormap_light(ct)

                    l1x, l1y, l1z = 0.44, 0.76, 0.48
                    l2x, l2y, l2z = -0.58, 0.48, -0.66
                    qs1 = sample_trilinear_f32(vol_q, hx + 0.030 * l1x, hy + 0.030 * l1y, hz + 0.030 * l1z, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)
                    qs2 = sample_trilinear_f32(vol_q, hx + 0.085 * l1x, hy + 0.085 * l1y, hz + 0.085 * l1z, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)
                    qa1 = sample_trilinear_f32(vol_q, hx + 0.024 * nx_i, hy + 0.024 * ny_i, hz + 0.024 * nz_i, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)
                    qa2 = sample_trilinear_f32(vol_q, hx + 0.055 * nx_i, hy + 0.055 * ny_i, hz + 0.055 * nz_i, xmin, ymin, zmin, inv_dx_v, nx, ny, nz)
                    occ_l = clamp((qs1 + 0.7f0 * qs2) / max(2.2f0 * q_iso, 0.5f0), 0.0f0, 1.0f0)
                    occ_a = clamp((qa1 + 0.6f0 * qa2) / max(2.4f0 * q_iso, 0.5f0), 0.0f0, 1.0f0)
                    shadow = 1.0f0 - 0.58f0 * occ_l
                    ao = 1.0f0 - 0.42f0 * occ_a

                    nd1 = Float32(max(0.0, nx_i * l1x + ny_i * l1y + nz_i * l1z))
                    nd2 = Float32(max(0.0, nx_i * l2x + ny_i * l2y + nz_i * l2z))
                    hv_x = l1x - dx; hv_y = l1y - dy; hv_z = l1z - dz
                    hv_n = 1.0 / max(sqrt(hv_x^2 + hv_y^2 + hv_z^2), 1.0e-12)
                    spec = Float32(max(0.0, nx_i * hv_x * hv_n + ny_i * hv_y * hv_n + nz_i * hv_z * hv_n)^32)
                    fres = Float32((1.0 - max(0.0, nx_i * (-dx) + ny_i * (-dy) + nz_i * (-dz)))^3.0)

                    lit = (0.30f0 * ao + 0.62f0 * nd1 * shadow + 0.16f0 * nd2 * ao)
                    sr = clamp(cr * lit + 108.0f0 * spec * shadow + 26.0f0 * fres, 0.0f0, 255.0f0)
                    sg = clamp(cg * lit + 108.0f0 * spec * shadow + 32.0f0 * fres, 0.0f0, 255.0f0)
                    sb = clamp(cb * lit + 112.0f0 * spec * shadow + 40.0f0 * fres, 0.0f0, 255.0f0)

                    iso_a = 0.94f0
                    acc_r += trans * iso_a * sr
                    acc_g += trans * iso_a * sg
                    acc_b += trans * iso_a * sb
                    trans *= (1.0f0 - iso_a)
                    hit_iso = true
                end

                prev_t = t
                t += ds
            end
        end

        if has_sol
            mr, mg, mb = shade_metallic_rotor(snx, sny, snz, dx, dy, dz)
            fr = acc_r + trans * mr
            fg = acc_g + trans * mg
            fb = acc_b + trans * mb
        else
            fr = acc_r + trans * bg_r
            fg = acc_g + trans * bg_g
            fb = acc_b + trans * bg_b
        end
        out_r[idx] = UInt8(clamp(round(Int, fr), 0, 255))
        out_g[idx] = UInt8(clamp(round(Int, fg), 0, 255))
        out_b[idx] = UInt8(clamp(round(Int, fb), 0, 255))
    end
end

@inline function nearest_site_in_grid_gpu(
    x::Float64, y::Float64, z::Float64,
    px, py, pz,
    sorted_indices, bucket_start, bucket_end,
    xmin::Float64, ymin::Float64, zmin::Float64,
    inv_dx::Float64, inv_dy::Float64, inv_dz::Float64,
    nx::Int32, ny::Int32, nz::Int32,
    max_dist::Float64,
)
    ix0 = clamp(Int32(floor((x - xmin) * inv_dx)) + Int32(1), Int32(1), nx)
    iy0 = clamp(Int32(floor((y - ymin) * inv_dy)) + Int32(1), Int32(1), ny)
    iz0 = clamp(Int32(floor((z - zmin) * inv_dz)) + Int32(1), Int32(1), nz)
    best = Int32(0)
    best_d2 = max_dist * max_dist
    dx_b = 1.0 / inv_dx
    dy_b = 1.0 / inv_dy
    dz_b = 1.0 / inv_dz
    bmin = min(dx_b, min(dy_b, dz_b))
    max_ring = min(Int32(4), Int32(ceil(max_dist / max(bmin, 1.0e-6))) + Int32(1))
    @inbounds for ring in Int32(0):max_ring
        if ring > Int32(0) && best > Int32(0)
            reach = Float64(ring - Int32(1)) * bmin
            reach * reach > best_d2 && break
        end
        kz0 = max(Int32(1), iz0 - ring); kz1 = min(nz, iz0 + ring)
        ky0 = max(Int32(1), iy0 - ring); ky1 = min(ny, iy0 + ring)
        kx0 = max(Int32(1), ix0 - ring); kx1 = min(nx, ix0 + ring)
        for kz in kz0:kz1, ky in ky0:ky1, kx in kx0:kx1
            if ring > Int32(0) && abs(kx - ix0) < ring && abs(ky - iy0) < ring && abs(kz - iz0) < ring
                continue
            end
            b = ((kz - Int32(1)) * ny + (ky - Int32(1))) * nx + kx
            bs = bucket_start[b]
            be = bucket_end[b]
            for p in bs:be
                ci = sorted_indices[p]
                ddx = px[ci] - x; ddy = py[ci] - y; ddz = pz[ci] - z
                d2 = ddx * ddx + ddy * ddy + ddz * ddz
                if d2 < best_d2
                    best_d2 = d2
                    best = ci
                end
            end
        end
    end
    return best
end

"""
    render_left_cutaway_base_kernel!(...)

GPU pixel shader for the Left Hero Panel: evaluates the analytical metallic 3D
rotor and the exact 3D perspective Voronoi cutaway on `z = 0` (`owner` + cell
spacing tint + depth buffer for subsequent 3D open-frontier wireframe overlay).
"""
@kernel function render_left_cutaway_base_kernel!(
    out_r, out_g, out_b, out_depth, out_owner,
    @Const(sx), @Const(sy), @Const(sz), @Const(s_h),
    n_fluid_slice::Int32,
    @Const(sorted_indices), @Const(bucket_start), @Const(bucket_end),
    gxmin::Float64, gymin::Float64, gzmin::Float64,
    ginv_dx::Float64, ginv_dy::Float64, ginv_dz::Float64,
    gnx::Int32, gny::Int32, gnz::Int32,
    cam::Camera3D,
    sdf::AbstractFluidSDF,
    h_min_vis::Float64,
    h_max_vis::Float64,
    max_search::Float64,
)
    idx = Int32(@index(Global))
    @inbounds begin
        px = ((idx - Int32(1)) % cam.pw) + Int32(1)
        py = div(idx - Int32(1), cam.pw) + Int32(1)
        dx, dy, dz = camera_ray(cam, px, py)
        ox, oy, oz = cam.eye_x, cam.eye_y, cam.eye_z

        r, g, b = studio_backdrop_rgb(py, cam.ph)
        depth_out = 1.0f9
        own_out = Int32(0)

        t_sol, snx, sny, snz = raymarch_rotor_sdf(ox, oy, oz, dx, dy, dz, sdf)
        has_sol = t_sol < 1.0e8

        t_plane = abs(dz) > 1.0e-8 ? (-oz / dz) : 1.0e9
        hit_plane = t_plane > 0.1 && t_plane < 30.0 && (!has_sol || t_plane < t_sol)

        if hit_plane
            wx = ox + t_plane * dx
            wy = oy + t_plane * dy
            if wx >= -3.5 && wx <= 6.0 && wy >= -3.5 && wy <= 3.5
                phi_s, _, _, _ = eval_sdf(sdf, wx, wy, 0.0)
                if phi_s > 0.0
                    ci = nearest_site_in_grid_gpu(
                        wx, wy, 0.0, sx, sy, sz,
                        sorted_indices, bucket_start, bucket_end,
                        gxmin, gymin, gzmin, ginv_dx, ginv_dy, ginv_dz, gnx, gny, gnz, max_search,
                    )
                    own_out = ci
                    if ci > Int32(0) && ci <= n_fluid_slice
                        hc = clamp(s_h[ci], h_min_vis, h_max_vis)
                        lv = Float32((log(h_max_vis) - log(hc)) / max(log(h_max_vis) - log(h_min_vis), 1.0e-6))
                        cr, cg, cb = spacing_colormap_light(lv)
                        r = 0.88f0 * cr + 0.12f0 * r
                        g = 0.88f0 * cg + 0.12f0 * g
                        b = 0.88f0 * cb + 0.12f0 * b
                        depth_out = Float32(t_plane)
                    end
                end
            end
        end

        if has_sol && (!hit_plane || t_sol <= t_plane || own_out <= Int32(0) || own_out > n_fluid_slice)
            r, g, b = shade_metallic_rotor(snx, sny, snz, dx, dy, dz)
            depth_out = Float32(t_sol)
            own_out = Int32(-1)
        end

        out_r[idx] = UInt8(clamp(round(Int, r), 0, 255))
        out_g[idx] = UInt8(clamp(round(Int, g), 0, 255))
        out_b[idx] = UInt8(clamp(round(Int, b), 0, 255))
        out_depth[idx] = depth_out
        out_owner[idx] = own_out
    end
end

@kernel function apply_cutaway_edges_kernel!(
    out_r, out_g, out_b,
    @Const(owner), @Const(s_h),
    n_fluid_slice::Int32,
    pw::Int32, ph::Int32,
)
    idx = Int32(@index(Global))
    @inbounds begin
        px = ((idx - Int32(1)) % pw) + Int32(1)
        py = div(idx - Int32(1), pw) + Int32(1)
        (px >= pw || py >= ph) && return
        a = owner[idx]
        b1 = owner[idx + Int32(1)]
        b2 = owner[idx + pw]

        is_f(c) = c > Int32(0) && c <= n_fluid_slice
        is_amb(c) = c > n_fluid_slice || c == Int32(0)

        fa = is_f(a)
        is_front = (fa && (is_amb(b1) || is_amb(b2))) ||
                   (is_amb(a) && (is_f(b1) || is_f(b2)))
        if is_front
            out_r[idx] = UInt8(37)
            out_g[idx] = UInt8(99)
            out_b[idx] = UInt8(235)
            return
        end

        if fa && ((is_f(b1) && b1 != a) || (is_f(b2) && b2 != a))
            hc = Float32(s_h[a])
            edge_a = clamp((hc - 0.010f0) / 0.032f0, 0.16f0, 0.42f0)
            er = 30.0f0; eg = 58.0f0; eb = 95.0f0
            ia = 1.0f0 - edge_a
            out_r[idx] = UInt8(clamp(round(Int, edge_a * er + ia * Float32(out_r[idx])), 0, 255))
            out_g[idx] = UInt8(clamp(round(Int, edge_a * eg + ia * Float32(out_g[idx])), 0, 255))
            out_b[idx] = UInt8(clamp(round(Int, edge_a * eb + ia * Float32(out_b[idx])), 0, 255))
        end
    end
end

@kernel function mark_frontier_cells_kernel!(
    is_front, fnx, fny, fnz,
    @Const(face_owner), @Const(face_tag),
    @Const(face_nx), @Const(face_ny), @Const(face_nz),
)
    f = Int32(@index(Global))
    @inbounds begin
        if face_tag[f] == FACE_OPEN
            c = face_owner[f]
            is_front[c] = Int32(1)
            CUDA.@atomic fnx[c] += Float32(face_nx[f])
            CUDA.@atomic fny[c] += Float32(face_ny[f])
            CUDA.@atomic fnz[c] += Float32(face_nz[f])
        end
    end
end

@kernel function flag_frontier_edges_kernel!(
    edge_flag,
    @Const(face_owner), @Const(face_neighbor), @Const(face_tag),
    @Const(is_front),
)
    f = Int32(@index(Global))
    @inbounds begin
        if face_tag[f] == FACE_INTERIOR
            o = face_owner[f]
            nb = face_neighbor[f]
            if nb > Int32(0) && o != nb && is_front[o] == Int32(1) && is_front[nb] == Int32(1)
                edge_flag[f] = Int32(1)
                return
            end
        end
        edge_flag[f] = Int32(0)
    end
end

@kernel function gather_frontier_edges_kernel!(
    ex0, ey0, ez0, ex1, ey1, ez1, enx, eny, enz,
    @Const(edge_flag), @Const(edge_pref),
    @Const(face_owner), @Const(face_neighbor),
    @Const(gx), @Const(gy), @Const(gz),
    @Const(fnx), @Const(fny), @Const(fnz),
)
    f = Int32(@index(Global))
    @inbounds begin
        if edge_flag[f] == Int32(1)
            k = edge_pref[f]
            o = face_owner[f]
            nb = face_neighbor[f]
            ex0[k] = Float32(gx[o]); ey0[k] = Float32(gy[o]); ez0[k] = Float32(gz[o])
            ex1[k] = Float32(gx[nb]); ey1[k] = Float32(gy[nb]); ez1[k] = Float32(gz[nb])
            nx = fnx[o] + fnx[nb]; ny = fny[o] + fny[nb]; nz = fnz[o] + fnz[nb]
            nn = sqrt(nx * nx + ny * ny + nz * nz)
            if nn > 1.0f-6
                enx[k] = nx / nn; eny[k] = ny / nn; enz[k] = nz / nn
            else
                enx[k] = 0.0f0; eny[k] = 1.0f0; enz[k] = 0.0f0
            end
        end
    end
end

@kernel function mark_slice_band_kernel!(mask, @Const(gz), z_band::Float64)
    i = Int32(@index(Global))
    @inbounds mask[i] = abs(gz[i]) <= z_band ? Int32(1) : Int32(0)
end

@kernel function gather_slice_band_4_kernel!(ox, oy, oz, oh, @Const(ix), @Const(iy), @Const(iz), @Const(ih), @Const(mask), @Const(pref))
    i = Int32(@index(Global))
    @inbounds if mask[i] == Int32(1)
        k = pref[i]
        ox[k] = ix[i]; oy[k] = iy[i]; oz[k] = iz[i]; oh[k] = ih[i]
    end
end

@kernel function gather_slice_band_3_kernel!(ox, oy, oz, @Const(ix), @Const(iy), @Const(iz), @Const(mask), @Const(pref), offset::Int32)
    i = Int32(@index(Global))
    @inbounds if mask[i] == Int32(1)
        k = offset + pref[i]
        ox[k] = ix[i]; oy[k] = iy[i]; oz[k] = iz[i]
    end
end

"""
    overlay_3d_frontier_wireframe!(canvas, x0, y0, pw, ph, depth_buf, cam, edges)

Depth-tested, anti-aliased 3D open-frontier Voronoi wireframe hull overlay on
the Left Hero Panel: draws the rear half-shell (`z <= 0.04`) as a crisp
architectural steel-blue 3D envelope cradling the rotor and wake, plus delicate
silhouette horizon edges on the front half-shell so the cutaway stays unobstructed.
"""
function overlay_3d_frontier_wireframe!(
    c::RGB24Canvas, x0::Int, y0::Int, pw::Int, ph::Int,
    depth_buf::Vector{Float32}, cam::Camera3D,
    ex0::Vector{Float32}, ey0::Vector{Float32}, ez0::Vector{Float32},
    ex1::Vector{Float32}, ey1::Vector{Float32}, ez1::Vector{Float32},
    enx::Vector{Float32}, eny::Vector{Float32}, enz::Vector{Float32},
)
    n_edges = length(ex0)
    col_rear = (37.0f0, 99.0f0, 235.0f0)
    col_front = (96.0f0, 165.0f0, 250.0f0)
    @inbounds for k in 1:n_edges
        z_mid = 0.5f0 * (ez0[k] + ez1[k])
        x_mid = 0.5f0 * (ex0[k] + ex1[k])
        y_mid = 0.5f0 * (ey0[k] + ey1[k])
        vx = Float32(cam.eye_x) - x_mid
        vy = Float32(cam.eye_y) - y_mid
        vz = Float32(cam.eye_z) - z_mid
        vn = sqrt(vx * vx + vy * vy + vz * vz)
        ndotv = vn > 1.0f-5 ? (enx[k] * vx + eny[k] * vy + enz[k] * vz) / vn : 0.0f0

        is_rear = z_mid <= 0.04f0
        is_silhouette = !is_rear && abs(ndotv) < 0.28f0
        (is_rear || is_silhouette) || continue

        sx0, sy0, d0, ok0 = project_point(cam, Float64(ex0[k]), Float64(ey0[k]), Float64(ez0[k]))
        sx1, sy1, d1, ok1 = project_point(cam, Float64(ex1[k]), Float64(ey1[k]), Float64(ez1[k]))
        (ok0 && ok1) || continue
        (sx0 < -20 && sx1 < -20) && continue
        (sx0 > pw + 20 && sx1 > pw + 20) && continue
        (sy0 < -20 && sy1 < -20) && continue
        (sy0 > ph + 20 && sy1 > ph + 20) && continue

        seg_px = hypot(sx1 - sx0, sy1 - sy0)
        seg_px < 1.2 && continue
        steps = max(2, ceil(Int, seg_px))
        base_alpha = is_rear ? Float32(clamp(0.30 - 0.03 * (0.5 * (d0 + d1) - 4.0), 0.10, 0.30)) :
                               Float32(0.18 * (1.0 - abs(ndotv) / 0.28))
        r, g, b = is_rear ? col_rear : col_front

        for s in 0:steps
            t = s / steps
            px_f = sx0 + t * (sx1 - sx0)
            py_f = sy0 + t * (sy1 - sy0)
            dp = Float32(d0 + t * (d1 - d0))
            ix = round(Int, px_f)
            iy = round(Int, py_f)
            (1 <= ix <= pw && 1 <= iy <= ph) || continue
            d_scene = depth_buf[(iy - 1) * pw + ix]
            if dp <= d_scene + 0.03f0
                blend_pixel!(c, x0 + ix, y0 + iy, r, g, b, base_alpha)
            end
        end
    end
end

function draw_3d_axes_triad!(c::RGB24Canvas, font::RasterizedFont, cx::Int, cy::Int, cam::Camera3D)
    len = 28.0
    axes = (
        ("x (flow)", (1.0, 0.0, 0.0), (220.0f0, 38.0f0, 38.0f0)),
        ("y",        (0.0, 1.0, 0.0), (13.0f0, 148.0f0, 136.0f0)),
        ("z",        (0.0, 0.0, 1.0), (37.0f0, 99.0f0, 235.0f0)),
    )
    for (lbl, (ax, ay, az), col) in axes
        px = ax * cam.rx + ay * cam.ry + az * cam.rz
        py = ax * cam.ux + ay * cam.uy + az * cam.uz
        ex = cx + px * len
        ey = cy - py * len
        draw_line_aa!(c, Float64(cx), Float64(cy), ex, ey, col; thickness = 1.8)
        draw_text_aa!(c, font, round(Int, ex + 4 * sign(px)), round(Int, ey - 5), lbl, col)
    end
end

function draw_horizontal_colorbar!(
    c::RGB24Canvas, font::RasterizedFont,
    x0::Int, y0::Int, bw::Int, bh::Int,
    cmap_fn, title::AbstractString, lo_lbl::AbstractString, hi_lbl::AbstractString,
)
    fill_rect_blend!(c, x0 - 10, y0 - 20, x0 + bw + 10, y0 + bh + 20, (255.0f0, 255.0f0, 255.0f0), 0.88f0)
    draw_rect_rgb!(c, x0 - 10, y0 - 20, x0 + bw + 10, y0 + bh + 20, (UInt8(203), UInt8(213), UInt8(225)))
    draw_text_aa!(c, font, x0, y0 - 16, title, (30.0f0, 41.0f0, 59.0f0))
    for ix in 0:(bw - 1)
        t = Float32(ix) / Float32(max(bw - 1, 1))
        r, g, b = cmap_fn(t)
        ru = UInt8(clamp(round(Int, r), 0, 255))
        gu = UInt8(clamp(round(Int, g), 0, 255))
        bu = UInt8(clamp(round(Int, b), 0, 255))
        for iy in 0:(bh - 1)
            set_pixel!(c, x0 + ix, y0 + iy, ru, gu, bu)
        end
    end
    draw_rect_rgb!(c, x0 - 1, y0 - 1, x0 + bw, y0 + bh, (UInt8(148), UInt8(163), UInt8(184)))
    draw_text_aa!(c, font, x0, y0 + bh + 4, lo_lbl, (71.0f0, 85.0f0, 105.0f0))
    draw_text_aa!(c, font, x0 + bw, y0 + bh + 4, hi_lbl, (71.0f0, 85.0f0, 105.0f0); align = :right)
end

function draw_line_chart_card!(
    c::RGB24Canvas, font_head::RasterizedFont, font_body::RasterizedFont, font_small::RasterizedFont,
    x0::Int, y0::Int, cw::Int, ch::Int,
    title::AbstractString, subtitle::AbstractString, callout::AbstractString,
    t_hist::Vector{Float64}, t_end::Float64,
    series::AbstractVector,
    y_min::Float64, y_max::Float64,
    y_ticks::Vector{Tuple{Float64, String}};
    ref_line::Union{Nothing, Tuple{Float64, String, NTuple{3, Float32}}} = nothing,
)
    fill_rect_rgb!(c, x0, y0, x0 + cw, y0 + ch, (UInt8(255), UInt8(255), UInt8(255)))
    draw_rect_rgb!(c, x0, y0, x0 + cw, y0 + ch, (UInt8(203), UInt8(213), UInt8(225)))

    draw_text_aa!(c, font_head, x0 + 16, y0 + 10, title, (15.0f0, 23.0f0, 42.0f0))
    draw_text_aa!(c, font_head, x0 + cw - 16, y0 + 10, callout, (13.0f0, 148.0f0, 136.0f0); align = :right)
    draw_text_aa!(c, font_small, x0 + 16, y0 + 30, subtitle, (100.0f0, 116.0f0, 139.0f0))

    gx0 = x0 + 56
    gy0 = y0 + 50
    gx1 = x0 + cw - 18
    gy1 = y0 + ch - 26
    gw = max(gx1 - gx0, 10)
    gh = max(gy1 - gy0, 10)

    fill_rect_rgb!(c, gx0, gy0, gx1, gy1, (UInt8(248), UInt8(250), UInt8(252)))

    map_x(tv) = gx0 + clamp(tv / max(t_end, 1.0e-6), 0.0, 1.0) * gw
    map_y(yv) = gy1 - clamp((yv - y_min) / max(y_max - y_min, 1.0e-9), 0.0, 1.0) * gh

    for (yv, lbl) in y_ticks
        py = map_y(yv)
        draw_line_aa!(c, Float64(gx0), py, Float64(gx1), py, (226.0f0, 232.0f0, 240.0f0); thickness = 1.0)
        draw_text_aa!(c, font_small, gx0 - 6, round(Int, py) - 5, lbl, (100.0f0, 116.0f0, 139.0f0); align = :right)
    end
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
        tv = frac * t_end
        px = map_x(tv)
        draw_line_aa!(c, px, Float64(gy0), px, Float64(gy1), (236.0f0, 241.0f0, 247.0f0); thickness = 1.0)
        draw_text_aa!(c, font_small, round(Int, px), gy1 + 6, @sprintf("%.1f", tv), (100.0f0, 116.0f0, 139.0f0); align = :center)
    end

    if ref_line !== nothing
        ry_val, r_lbl, r_col = ref_line
        ry = map_y(ry_val)
        draw_line_aa!(c, Float64(gx0), ry, Float64(gx1), ry, r_col; thickness = 1.4, dashed = true, dash_len = 6.0)
        draw_text_aa!(c, font_small, gx1 - 4, round(Int, ry) - 14, r_lbl, r_col; align = :right)
    end

    for ser in series
        vals = ser.values
        col = ser.color
        n = length(vals)
        n < 2 && continue
        if ser.fill_area
            for k in 1:(n - 1)
                x_a = round(Int, map_x(t_hist[k]))
                x_b = round(Int, map_x(t_hist[k + 1]))
                y_a = map_y(vals[k])
                y_b = map_y(vals[k + 1])
                span = max(x_b - x_a, 1)
                for px in max(gx0, x_a):min(gx1, x_b)
                    s = clamp((px - x_a) / span, 0.0, 1.0)
                    yt = round(Int, y_a + s * (y_b - y_a))
                    for py in max(gy0, yt):gy1
                        blend_pixel!(c, px, py, col[1], col[2], col[3], 0.11f0)
                    end
                end
            end
        end
        for k in 1:(n - 1)
            draw_line_aa!(c, map_x(t_hist[k]), map_y(vals[k]), map_x(t_hist[k + 1]), map_y(vals[k + 1]), col; thickness = ser.width)
        end
    end

    draw_rect_rgb!(c, gx0, gy0, gx1, gy1, (UInt8(203), UInt8(213), UInt8(225)))
end

function copy_panel_to_canvas!(
    c::RGB24Canvas, x0::Int, y0::Int, pw::Int, ph::Int,
    r_buf::Vector{UInt8}, g_buf::Vector{UInt8}, b_buf::Vector{UInt8},
)
    @inbounds for j in 1:ph
        row_src = (j - 1) * pw
        row_dst = 3 * (y0 + j - 1) * c.w + 3 * x0
        for i in 1:pw
            sidx = row_src + i
            didx = row_dst + 3 * (i - 1)
            c.data[didx + 1] = r_buf[sidx]
            c.data[didx + 2] = g_buf[sidx]
            c.data[didx + 3] = b_buf[sidx]
        end
    end
end

"""
    run_transonic_wmles_rotor_showcase()

Run a high-resolution (~1,000,000-cell target) 3D wall-modeled LES transonic
open-rotor simulation on `unbounded_domain()` demonstrating smooth blade-tip
mesh gradation under the refined `ResolutionConfig(:wmles)` defaults and render
a Full-HD (1920x1080) light-theme dual-3D visualization:
- Left 3D Hero: Growing unbounded Voronoi mesh cutaway (`z = 0`) + 3D
  open-frontier wireframe shell around the spinning brushed-titanium rotor.
- Right 3D Hero: Synchronized 3D raymarched smooth-shaded Q-criterion helical
  wingtip vortex isovolumes and translucent transonic tip shock shells.
- Bottom Strip: Three clean anti-aliased telemetry line graphs tracking active
  3D cell growth toward 1M, transonic tip Mach + WMLES wall-model metrics, and
  blade-tip gradation smoothness (`h_nbr / h_i` & `s_budget`).
"""
function run_transonic_wmles_rotor_showcase()
    out_stem = get(ENV, "ROTOR_OUT", "docs/media/transonic_wmles_rotor_3d")
    mkpath(dirname(out_stem))
    domain = unbounded_domain()
    eos = IdealGasEOS(gamma = 1.4, R_gas = 1.0, mu = 1.2e-6, Pr = 0.72)

    geom = TransonicRotorGeometry()
    rho_inf = 1.0
    c_inf = 1.0
    p_inf = rho_inf * c_inf^2 / eos.gamma
    u_inf = parse(Float64, get(ENV, "ROTOR_U_INF", "0.34"))
    omega_max = parse(Float64, get(ENV, "ROTOR_OMEGA", "0.88"))
    tip_speed = omega_max * geom.tip_radius
    m_tip_target = sqrt(tip_speed^2 + u_inf^2) / c_inf
    re_d = rho_inf * tip_speed * (2.0 * geom.tip_radius) / eos.mu
    t_ramp = parse(Float64, get(ENV, "ROTOR_T_RAMP", "0.42"))

    dn_first = parse(Float64, get(ENV, "ROTOR_DN_FIRST", "0.0060"))
    dt_wall = parse(Float64, get(ENV, "ROTOR_DT_WALL", "0.0135"))
    h_min = parse(Float64, get(ENV, "ROTOR_H_MIN", "0.0062"))
    h_max = parse(Float64, get(ENV, "ROTOR_H_MAX", "0.068"))
    max_cells = parse(Int64, get(ENV, "ROTOR_MAX_CELLS", "2200000"))
    base_flow_tol = parse(Float64, get(ENV, "ROTOR_TOL", "1.8e-3"))

    res_cfg = ResolutionConfig(
        :wmles;
        base_flow_tol = base_flow_tol,
        bl_cells = 14,
        feature_cells = 14,
        wake_decay = 0.004,
        coarsen_ratio = 0.45,
        max_cells = max_cells,
        h_min = h_min,
        h_max = h_max,
    )

    acfg = ActiveSetConfig(
        h0 = h_min,
        growth_rate = res_cfg.gradation_rate,
        h_max = h_max,
        collar_layers = 12,
        guard_hops = Int(res_cfg.guard_hops),
        prune_deadband_hops = 2,
        eps_grow = res_cfg.base_flow_tol,
        eps_prune = 0.40 * res_cfg.base_flow_tol,
        prune_hyst_steps = 4,
        far_coarsen_factor = 0.50,
        max_wake_distance = 4.6,
        lloyd_sweeps = 1,
    )

    wall_cfg = WallLayerConfig(
        dn_first = dn_first,
        dt_target = dt_wall,
        growth_rate = res_cfg.gradation_rate,
        ar_max = 6.0,
        max_layers = 10,
        outer_isotropic_layers = 2,
        blend_layers = 2,
        surface_relax_sweeps = 3,
        lloyd_sweeps = 2,
        lloyd_beta = 0.30,
        seed_domain_walls = false,
    )

    r_inner = parse(Float64, get(ENV, "ROTOR_R_INNER", "1.18"))
    r_outer = parse(Float64, get(ENV, "ROTOR_R_OUTER", "1.42"))
    a_inner = parse(Float64, get(ENV, "ROTOR_A_INNER", "0.22"))
    a_outer = parse(Float64, get(ENV, "ROTOR_A_OUTER", "0.36"))
    chunk_size = parse(Int, get(ENV, "ROTOR_CHUNK_SIZE", "65536"))

    azimuth = 0.0
    sdf0 = build_rotor_sdf(geom, azimuth)
    t_boot = @elapsed active, wall_state = bootstrap_anisotropic_wall_layers(
        BACKEND, sdf0, domain, wall_cfg;
        active_cfg = acfg,
        search_bounds = (-0.30, 0.30, -1.16, 1.16, -1.16, 1.16),
    )
    n0 = length(active)
    l1_mask = to_host(wall_state.layer_index) .== Int32(1)
    dn1_mean = sum(to_host(wall_state.wall_dn)[l1_mask]) / max(count(l1_mask), 1)
    dt1_mean = sum(to_host(wall_state.wall_dt)[l1_mask]) / max(count(l1_mask), 1)
    ar1_mean = dt1_mean / max(dn1_mean, 1.0e-12)

    state = EulerState(BACKEND, n0)
    initialize_uniform_state!(state, eos, rho_inf, u_inf, 0.0, 0.0, p_inf)
    ref = ActiveSetReference(rho_inf, u_inf, 0.0, 0.0, p_inf, eos; L_ref = 2.0 * geom.chord_half_width, U_ref = tip_speed)

    @printf("[Rotor 1M Init] N0=%d (boot %.1fs, cols=%d, dn1=%.4f, dt1=%.4f, AR=%.2f) | grad=%.2f split=%.2f feat=%d wake=%.3f | M_tip=%.3f | Re_D=%.2e | cap=%d | VRAM free=%.2f GB\n",
        n0, t_boot, Int(wall_state.n_columns), dn1_mean, dt1_mean, ar1_mean,
        res_cfg.gradation_rate, res_cfg.split_ratio, Int(res_cfg.feature_cells), res_cfg.wake_decay,
        m_tip_target, re_d, Int(max_cells), CUDA.free_memory() / 1.0e9)
    flush(stdout)

    t_end = parse(Float64, get(ENV, "ROTOR_T_END", "5.4"))
    max_steps = parse(Int, get(ENV, "ROTOR_MAX_STEPS", "100000"))
    adapt_every = parse(Int, get(ENV, "ROTOR_ADAPT_EVERY", "12"))
    fps = parse(Int, get(ENV, "ROTOR_FPS", "20"))
    video_seconds = parse(Float64, get(ENV, "ROTOR_VIDEO_SECONDS", "24.0"))
    frame_dt = t_end / (fps * video_seconds)
    prune_after_t = t_ramp
    write_stream = get(ENV, "ROTOR_WRITE_STREAM", "1") == "1"

    W, H = 1920, 1080
    PW, PH = 936, 760
    canvas = RGB24Canvas(W, H)

    strokes = build_vector_glyph_strokes()
    font_title = build_rasterized_font(strokes, 21.0; stroke_width = 2.0)
    font_head = build_rasterized_font(strokes, 15.0; stroke_width = 1.6)
    font_body = build_rasterized_font(strokes, 13.0; stroke_width = 1.35)
    font_small = build_rasterized_font(strokes, 11.0; stroke_width = 1.15)

    p_r_d = allocate_device(BACKEND, UInt8, PW * PH)
    p_g_d = allocate_device(BACKEND, UInt8, PW * PH)
    p_b_d = allocate_device(BACKEND, UInt8, PW * PH)
    p_depth_d = allocate_device(BACKEND, Float32, PW * PH)
    p_owner_d = allocate_device(BACKEND, Int32, PW * PH)

    vnx, vny, vnz = Int32(448), Int32(288), Int32(288)
    v_dx = 0.0094
    v_inv_dx = 1.0 / v_dx
    v_xmin, v_ymin, v_zmin = -0.85, -1.3536, -1.3536
    v_xmax = v_xmin + Float64(vnx) * v_dx
    v_ymax = v_ymin + Float64(vny) * v_dx
    v_zmax = v_zmin + Float64(vnz) * v_dx
    n_vox = Int(vnx) * Int(vny) * Int(vnz)
    vol_u = allocate_device(BACKEND, Float32, n_vox)
    vol_v = allocate_device(BACKEND, Float32, n_vox)
    vol_w = allocate_device(BACKEND, Float32, n_vox)
    vol_q = allocate_device(BACKEND, Float32, n_vox)
    vol_om = allocate_device(BACKEND, Float32, n_vox)
    vol_sh = allocate_device(BACKEND, Float32, n_vox)
    vol_wt = allocate_device(BACKEND, Float32, n_vox)

    imex_ws = IMEXWorkspace(BACKEND, n0, max(16 * n0, 1))
    prim = PrimitiveState(BACKEND, n0)
    conserved_to_primitive!(prim, state, eos)
    res_field = ResolutionField(BACKEND, n0)
    wmles_filter = WMLESFilterState(BACKEND, n0; T_filter = 0.04)
    initialize_wmles_filter!(wmles_filter, prim)

    lloyd_dx = zeros_device(BACKEND, Float64, n0)
    lloyd_dy = zeros_device(BACKEND, Float64, n0)
    lloyd_dz = zeros_device(BACKEND, Float64, n0)
    vol_start_cached = nothing

    t_hist = Float64[]
    n_hist = Float64[]
    m_hist = Float64[]
    tip_rat_hist = Float64[]
    sbud_hist = Float64[]

    dt = 2.0e-3
    t_cur = 0.0
    t_next_frame = 0.0
    step_idx = 0
    n_frames_written = 0
    cum_spawned = 0
    cum_split = 0
    cum_coarsened = 0
    cum_recycled = 0
    cum_pruned = 0
    max_gcl_all = 0.0
    last_cfl_a = 0.0
    last_gcl_it = 0
    last_imex_it = 0
    last_max_faces = 0
    last_budget_scale = 1.0
    last_peak_mut_ratio = 0.0
    last_m_max = u_inf / c_inf
    last_y1_plus = 0.0
    last_tip_med_ratio = 1.12

    t_wall0 = time()
    t_geom = 0.0; t_imex = 0.0; t_adapt = 0.0; t_render = 0.0

    stop_file = out_stem * ".stop"
    isfile(stop_file) && rm(stop_file)
    stream_path = out_stem * ".rgb24"
    stream_io = write_stream ? open(stream_path, "w") : nothing

    try
        while t_cur < t_end - 1.0e-9 && step_idx < max_steps
            if isfile(stop_file)
                @printf("[Rotor 1M] stop file detected at step %d t=%.3f\n", step_idx, t_cur)
                break
            end
            step_idx += 1
            dt = min(dt, t_end - t_cur)
            ramp_mid = smoothstep_f64((t_cur + 0.5 * dt) / t_ramp)
            omega_mid = omega_max * ramp_mid
            azimuth_end = azimuth + omega_mid * dt
            sdf_start = build_rotor_sdf(geom, azimuth)
            sdf_mid = build_rotor_sdf(geom, azimuth + 0.5 * omega_mid * dt)
            sdf_end = build_rotor_sdf(geom, azimuth_end)

            nc = length(active)
            vel_x = zeros_device(BACKEND, Float64, nc)
            vel_y = zeros_device(BACKEND, Float64, nc)
            vel_z = zeros_device(BACKEND, Float64, nc)
            compute_rotor_mesh_velocity_kernel!(BACKEND)(
                vel_x, vel_y, vel_z, active.gen_x, active.gen_y, active.gen_z,
                prim.u, prim.v, prim.w, lloyd_dx, lloyd_dy, lloyd_dz, active.cell_h,
                u_inf, omega_mid, dt, r_inner, r_outer, a_inner, a_outer, 0.16;
                ndrange = nc,
            )

            tg0 = time()
            h_max_cur = Float64(maximum(active.cell_h))
            h_min_cur = Float64(minimum(active.cell_h))
            step_geom = build_moving_voronoi_step(
                active.gen_x, active.gen_y, active.gen_z, vel_x, vel_y, vel_z, dt, domain;
                sdf_start = sdf_start, sdf_mid = sdf_mid, sdf_end = sdf_end,
                wall_margin = 0.25 * dn_first,
                mirror_band = min(3.5 * h_max_cur, 5.0 * max(h_min_cur, dn_first)),
                ambient_x = active.amb_x, ambient_y = active.amb_y, ambient_z = active.amb_z,
                init_radius = max(12.0 * h_max_cur, 1.0),
                vol_start_cached = vol_start_cached,
                compute_topology_stats = false,
                pcg_rtol = 1.0e-12, pcg_max_iters = 100,
                preconditioner = :amg,
                chunk_size = chunk_size,
            )
            free_device_array!(vel_x)
            free_device_array!(vel_y)
            free_device_array!(vel_z)

            gcl = compute_gcl_residuals(step_geom)
            max_gcl_all = max(max_gcl_all, gcl.max_abs)
            face_offsets = step_geom.graph_mid.cell_face_offsets
            last_max_faces = Int(maximum(view(face_offsets, 2:(nc + 1)) .- view(face_offsets, 1:nc)))
            t_geom += time() - tg0

            ti0 = time()
            wall_bc = RigidBodyWallBC(
                AlgebraicWMLESWallBC(),
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                omega_mid, 0.0, 0.0,
            )
            fv_cfg = ExplicitFVConfig(
                eos = eos,
                limiter = BarthJespersenLimiter(),
                open_bc = UniformOpenBC(rho_inf, u_inf, 0.0, 0.0, p_inf),
                wall_bc = wall_bc,
                turbulence = WALESGSModel(),
            )
            imex_cfg = IMEXConfig(
                fv_cfg;
                sigma_p_lo = 0.25, sigma_p_hi = 0.75,
                pcg_rtol = 1.0e-9, pcg_atol = 1.0e-13, pcg_max_iters = 100,
                cfl_conv = 0.36, cfl_exp = 0.40,
                preconditioner = :amg,
            )
            nf = Int(step_geom.graph_mid.n_faces)
            Typhoon.ensure_imex_workspace!(imex_ws, nc, nf)
            state_next = EulerState(BACKEND, nc)
            res_imex = advance_imex_rk2!(
                state_next, state, step_geom, imex_cfg;
                workspace = imex_ws, t = t_cur, wmles_filter = wmles_filter,
            )
            dt_next = compute_imex_dt(state_next, step_geom, imex_cfg; workspace = imex_ws, t = t_cur + dt, dt_max = 0.015)
            t_imex += time() - ti0

            last_cfl_a = res_imex.max_cfl_a
            last_gcl_it = Int(step_geom.pcg_result.iterations)
            last_imex_it = Int(res_imex.total_pcg_iters)
            last_peak_mut_ratio = Float64(maximum(view(imex_ws.fv_ws.mu_t, 1:nc))) / eos.mu

            copyto!(active.gen_x, step_geom.gen_x_end)
            copyto!(active.gen_y, step_geom.gen_y_end)
            copyto!(active.gen_z, step_geom.gen_z_end)
            state = state_next
            azimuth = azimuth_end
            t_cur += step_geom.dt
            dt = clamp(min(dt_next, 1.12 * dt), 2.0e-4, 0.015)

            conserved_to_primitive!(prim, state, eos)
            update_wmles_filter!(wmles_filter, prim, step_geom.dt)

            if step_idx % 4 == 0 || CUDA.free_memory() < 6_500_000_000
                GC.gc(false)
                CUDA.reclaim()
                if CUDA.free_memory() < 5_500_000_000
                    GC.gc(true)
                    CUDA.reclaim()
                end
            end

            eff_adapt_every = nc < 500_000 ? 10 : (nc < 850_000 ? 14 : 18)
            adapted = step_idx % eff_adapt_every == 0
            adapt_step = nothing
            if adapted
                ta0 = time()
                base_flow_cur = BaseFlowState(rho_inf, u_inf, 0.0, 0.0, p_inf; max_body_speed = max(omega_mid * geom.tip_radius, u_inf))
                compute_resolution_field!(
                    res_field, state, step_geom, eos, base_flow_cur, domain, sdf_end, res_cfg;
                    prim = prim,
                    mu_t = view(imex_ws.fv_ws.mu_t, 1:nc),
                    wall_bc = wall_bc,
                )
                last_budget_scale = res_field.budget_scale

                l_nu_h = to_host(res_field.l_nu)
                phi_h = to_host(res_field.phi_wall)
                yp_sum = 0.0; yp_cnt = 0
                @inbounds for i in 1:nc
                    if phi_h[i] > 0.0 && phi_h[i] < 0.018 && isfinite(l_nu_h[i]) && l_nu_h[i] > 1.0e-12
                        yp_sum += phi_h[i] / l_nu_h[i]
                        yp_cnt += 1
                    end
                end
                if yp_cnt > 0
                    last_y1_plus = yp_sum / yp_cnt
                end

                mband_adapt = min(3.5 * h_max_cur, 5.0 * max(h_min_cur, dn_first))
                state, astats, adapt_step = adapt_active_set!(
                    active, state, eos, ref, domain, sdf_end, acfg;
                    step = step_geom,
                    res_config = res_cfg,
                    res_field = res_field,
                    max_cells = res_cfg.max_cells,
                    enable_prune = t_cur > prune_after_t,
                    enable_body_refine = false,
                    enable_interior_split = t_cur > 0.12,
                    split_max_passes = 1,
                    mirror_band = mband_adapt,
                    return_step = true,
                )
                cum_spawned += Int(astats.n_spawned)
                cum_split += Int(astats.n_refined)
                cum_coarsened += Int(astats.n_slivers_merged)
                cum_recycled += Int(astats.n_recycled)
                cum_pruned += Int(astats.n_pruned)
                t_adapt += time() - ta0
                GC.gc(false)
                CUDA.reclaim()
                if CUDA.free_memory() < 4_500_000_000
                    GC.gc(true)
                    CUDA.reclaim()
                end
            end

            n_new = length(active)
            if !adapted && n_new == nc
                vol_start_cached = step_geom.vol_end
                if length(res_field.h_target) == nc
                    compute_metric_lloyd_drift_kernel!(BACKEND)(
                        lloyd_dx, lloyd_dy, lloyd_dz,
                        step_geom.gen_x_mid, step_geom.gen_y_mid, step_geom.gen_z_mid,
                        step_geom.centroid_x_mid, step_geom.centroid_y_mid, step_geom.centroid_z_mid,
                        res_field.h_target,
                        step_geom.graph_mid.cell_face_offsets,
                        step_geom.graph_mid.cell_face_ids,
                        step_geom.graph_mid.cell_face_sign,
                        step_geom.graph_mid.face_owner,
                        step_geom.graph_mid.face_neighbor,
                        step_geom.graph_mid.face_tag,
                        step_geom.graph_mid.face_area,
                        step_geom.graph_mid.face_nx,
                        step_geom.graph_mid.face_ny,
                        step_geom.graph_mid.face_nz,
                        step_geom.face_dist,
                        0.45;
                        ndrange = nc,
                    )
                else
                    lloyd_dx .= step_geom.centroid_x_mid .- step_geom.gen_x_mid
                    lloyd_dy .= step_geom.centroid_y_mid .- step_geom.gen_y_mid
                    lloyd_dz .= step_geom.centroid_z_mid .- step_geom.gen_z_mid
                end
            else
                vol_start_cached = (adapt_step !== nothing && length(adapt_step.vol_end) == n_new) ? adapt_step.vol_end : nothing
                lloyd_dx = zeros_device(BACKEND, Float64, n_new)
                lloyd_dy = zeros_device(BACKEND, Float64, n_new)
                lloyd_dz = zeros_device(BACKEND, Float64, n_new)
            end

            if length(prim.u) != n_new
                prim = PrimitiveState(BACKEND, n_new)
                conserved_to_primitive!(prim, state, eos)
                wmles_filter = WMLESFilterState(BACKEND, n_new; T_filter = 0.04)
                initialize_wmles_filter!(wmles_filter, prim)
            end

            if !isfinite(sum(state.rho))
                @printf("[Rotor 1M] non-finite density at step %d t=%.3f, stopping\n", step_idx, t_cur)
                break
            end

            if t_cur >= t_next_frame - 1.0e-9 || t_cur >= t_end - 1.0e-9
                tr0 = time()
                step_vis = (n_new == nc) ? step_geom : build_active_static_step(active, dt, domain; sdf = sdf_end)
                grads_vis = PrimitiveGradients(BACKEND, n_new)
                compute_wlsq_gradients!(
                    grads_vis, prim, step_vis.graph_mid,
                    step_vis.gen_x_mid, step_vis.gen_y_mid, step_vis.gen_z_mid,
                    step_vis.centroid_x_mid, step_vis.centroid_y_mid, step_vis.centroid_z_mid,
                    step_vis.face_dist,
                )
                base_vis = BaseFlowState(rho_inf, u_inf, 0.0, 0.0, p_inf; max_body_speed = max(omega_mid * geom.tip_radius, u_inf))
                compute_resolution_field!(
                    res_field, state, step_vis, eos, base_vis, domain, sdf_end, res_cfg;
                    prim = prim, grads = grads_vis, wall_bc = wall_bc, update_hysteresis = false,
                )

                sh_dev = allocate_device(BACKEND, Float32, n_new)
                ch_dev = allocate_device(BACKEND, Float64, n_new)
                q_dyn_tip = max(0.5 * rho_inf * (tip_speed^2 + u_inf^2), 1.0e-12)
                compute_cell_h_and_shock_kernel!(BACKEND)(
                    sh_dev, ch_dev,
                    step_vis.vol_mid, active.gen_x, active.gen_y, active.gen_z,
                    prim.u, prim.v, prim.w, prim.p, prim.c,
                    res_field.psi_shock,
                    p_inf, 1.0 / q_dyn_tip, omega_mid, a_outer;
                    ndrange = n_new,
                )

                rat_dev = allocate_device(BACKEND, Float64, n_new)
                band_dev = allocate_device(BACKEND, Int32, n_new)
                compute_tip_gradation_ratios_kernel!(BACKEND)(
                    rat_dev, band_dev,
                    active.gen_x, active.gen_y, active.gen_z, ch_dev,
                    step_vis.graph_mid.cell_face_offsets,
                    step_vis.graph_mid.cell_face_ids,
                    step_vis.graph_mid.cell_face_sign,
                    step_vis.graph_mid.face_owner,
                    step_vis.graph_mid.face_neighbor,
                    step_vis.graph_mid.face_tag;
                    ndrange = n_new,
                )
                n_band = Int(sum(band_dev))
                if n_band > 0
                    last_tip_med_ratio = Float64(sum(rat_dev)) / Float64(n_band)
                end

                gx_h = to_host(active.gen_x); gy_h = to_host(active.gen_y); gz_h = to_host(active.gen_z)
                u_h = to_host(prim.u); v_h = to_host(prim.v); w_h = to_host(prim.w); c_h = to_host(prim.c)
                m_peak = 0.0
                @inbounds for i in 1:n_new
                    r_xy = hypot(gy_h[i], gz_h[i])
                    if r_xy <= 1.02 * geom.tip_radius && abs(gx_h[i]) < a_outer
                        vr_y = v_h[i] + omega_mid * gz_h[i]
                        vr_z = w_h[i] - omega_mid * gy_h[i]
                        ml = sqrt(u_h[i]^2 + vr_y^2 + vr_z^2) / max(c_h[i], 1.0e-12)
                        ml > m_peak && (m_peak = ml)
                    end
                end
                last_m_max = max(m_peak, u_inf / c_inf)

                push!(t_hist, t_cur)
                push!(n_hist, Float64(n_new))
                push!(m_hist, last_m_max)
                push!(tip_rat_hist, last_tip_med_ratio)
                push!(sbud_hist, last_budget_scale)

                orbit_frac = clamp(t_cur / max(t_end, 1.0e-6), 0.0, 1.0)
                cam_yaw = deg2rad(34.0 - 56.0 * orbit_frac)
                cam_elev = deg2rad(16.0 + 6.0 * sin(pi * orbit_frac))
                cam_dist = 5.15 + 1.35 * smoothstep_f64(orbit_frac)
                cam = make_orbit_camera(PW, PH, (0.65, 0.0, 0.0), cam_dist, cam_yaw, cam_elev, 780.0)

                fill!(vol_u, 0.0f0); fill!(vol_v, 0.0f0); fill!(vol_w, 0.0f0)
                fill!(vol_sh, 0.0f0); fill!(vol_wt, 0.0f0)
                reconstruct_velocity_volume_kernel!(BACKEND)(
                    vol_u, vol_v, vol_w, vol_sh, vol_wt,
                    step_vis.centroid_x_mid, step_vis.centroid_y_mid, step_vis.centroid_z_mid, ch_dev,
                    prim.u, prim.v, prim.w,
                    grads_vis.du_dx, grads_vis.du_dy, grads_vis.du_dz,
                    grads_vis.dv_dx, grads_vis.dv_dy, grads_vis.dv_dz,
                    grads_vis.dw_dx, grads_vis.dw_dy, grads_vis.dw_dz,
                    sh_dev,
                    v_xmin, v_ymin, v_zmin, v_xmax, v_ymax, v_zmax,
                    v_dx, v_inv_dx, vnx, vny, vnz,
                    0.65 * max(tip_speed, u_inf);
                    ndrange = n_new,
                )
                normalize_velocity_volume_kernel!(BACKEND)(vol_u, vol_v, vol_w, vol_sh, vol_wt, Float32(u_inf); ndrange = n_vox)
                compute_volume_q_omega_kernel!(BACKEND)(
                    vol_q, vol_om, vol_u, vol_v, vol_w, vol_wt,
                    sdf_end, v_xmin, v_ymin, v_zmin, v_dx, vnx, vny, vnz;
                    ndrange = n_vox,
                )

                render_right_vortex_raymarch_kernel!(BACKEND)(
                    p_r_d, p_g_d, p_b_d,
                    vol_q, vol_om, vol_sh,
                    cam, sdf_end,
                    v_xmin, v_xmax, v_ymin, v_ymax, v_zmin, v_zmax,
                    v_dx, v_inv_dx, vnx, vny, vnz,
                    1.05f0, 0.25f0;
                    ndrange = PW * PH,
                )
                right_r = to_host(p_r_d); right_g = to_host(p_g_d); right_b = to_host(p_b_d)

                z_band = max(2.6 * h_max, 0.25)
                f_mask = allocate_device(BACKEND, Int32, n_new)
                mark_slice_band_kernel!(BACKEND)(f_mask, active.gen_z, z_band; ndrange = n_new)
                f_pref = cumsum(f_mask)
                n_sf = Int(sum(f_mask))

                n_amb = length(active.amb_x)
                a_mask = allocate_device(BACKEND, Int32, max(n_amb, 1))
                n_sa = 0
                if n_amb > 0
                    mark_slice_band_kernel!(BACKEND)(a_mask, active.amb_z, z_band; ndrange = n_amb)
                    a_pref = cumsum(a_mask)
                    n_sa = Int(sum(a_mask))
                else
                    a_pref = a_mask
                end

                n_st = max(n_sf + n_sa, 1)
                sx_d = allocate_device(BACKEND, Float64, n_st)
                sy_d = allocate_device(BACKEND, Float64, n_st)
                sz_d = allocate_device(BACKEND, Float64, n_st)
                sh_sl_d = zeros_device(BACKEND, Float64, n_st)
                if n_sf > 0
                    gather_slice_band_4_kernel!(BACKEND)(sx_d, sy_d, sz_d, sh_sl_d, active.gen_x, active.gen_y, active.gen_z, ch_dev, f_mask, f_pref; ndrange = n_new)
                end
                if n_sa > 0
                    gather_slice_band_3_kernel!(BACKEND)(sx_d, sy_d, sz_d, active.amb_x, active.amb_y, active.amb_z, a_mask, a_pref, Int32(n_sf); ndrange = n_amb)
                end
                s_grid = build_spatial_grid(BACKEND, sx_d, sy_d, sz_d, domain; target_per_cell = 4.0)

                render_left_cutaway_base_kernel!(BACKEND)(
                    p_r_d, p_g_d, p_b_d, p_depth_d, p_owner_d,
                    sx_d, sy_d, sz_d, sh_sl_d, Int32(n_sf),
                    s_grid.sorted_indices, s_grid.bucket_start, s_grid.bucket_end,
                    s_grid.xmin, s_grid.ymin, s_grid.zmin,
                    s_grid.inv_dx, s_grid.inv_dy, s_grid.inv_dz,
                    s_grid.nx, s_grid.ny, s_grid.nz,
                    cam, sdf_end, h_min, h_max, max(3.2 * h_max, 0.30);
                    ndrange = PW * PH,
                )
                apply_cutaway_edges_kernel!(BACKEND)(
                    p_r_d, p_g_d, p_b_d, p_owner_d, sh_sl_d, Int32(n_sf), Int32(PW), Int32(PH);
                    ndrange = PW * PH,
                )
                left_r = to_host(p_r_d); left_g = to_host(p_g_d); left_b = to_host(p_b_d)
                left_depth = to_host(p_depth_d)

                nf_vis = Int(step_vis.graph_mid.n_faces)
                is_front_d = zeros_device(BACKEND, Int32, n_new)
                fnx_d = zeros_device(BACKEND, Float32, n_new)
                fny_d = zeros_device(BACKEND, Float32, n_new)
                fnz_d = zeros_device(BACKEND, Float32, n_new)
                mark_frontier_cells_kernel!(BACKEND)(
                    is_front_d, fnx_d, fny_d, fnz_d,
                    step_vis.graph_mid.face_owner, step_vis.graph_mid.face_tag,
                    step_vis.graph_mid.face_nx, step_vis.graph_mid.face_ny, step_vis.graph_mid.face_nz;
                    ndrange = nf_vis,
                )
                edge_flag_d = allocate_device(BACKEND, Int32, nf_vis)
                flag_frontier_edges_kernel!(BACKEND)(
                    edge_flag_d,
                    step_vis.graph_mid.face_owner, step_vis.graph_mid.face_neighbor, step_vis.graph_mid.face_tag,
                    is_front_d;
                    ndrange = nf_vis,
                )
                edge_pref_d = cumsum(edge_flag_d)
                n_fe = Int(sum(edge_flag_d))
                ex0_h = Float32[]; ey0_h = Float32[]; ez0_h = Float32[]
                ex1_h = Float32[]; ey1_h = Float32[]; ez1_h = Float32[]
                enx_h = Float32[]; eny_h = Float32[]; enz_h = Float32[]
                if n_fe > 0
                    ex0_d = allocate_device(BACKEND, Float32, n_fe); ey0_d = allocate_device(BACKEND, Float32, n_fe); ez0_d = allocate_device(BACKEND, Float32, n_fe)
                    ex1_d = allocate_device(BACKEND, Float32, n_fe); ey1_d = allocate_device(BACKEND, Float32, n_fe); ez1_d = allocate_device(BACKEND, Float32, n_fe)
                    enx_d = allocate_device(BACKEND, Float32, n_fe); eny_d = allocate_device(BACKEND, Float32, n_fe); enz_d = allocate_device(BACKEND, Float32, n_fe)
                    gather_frontier_edges_kernel!(BACKEND)(
                        ex0_d, ey0_d, ez0_d, ex1_d, ey1_d, ez1_d, enx_d, eny_d, enz_d,
                        edge_flag_d, edge_pref_d,
                        step_vis.graph_mid.face_owner, step_vis.graph_mid.face_neighbor,
                        active.gen_x, active.gen_y, active.gen_z,
                        fnx_d, fny_d, fnz_d;
                        ndrange = nf_vis,
                    )
                    ex0_h = to_host(ex0_d); ey0_h = to_host(ey0_d); ez0_h = to_host(ez0_d)
                    ex1_h = to_host(ex1_d); ey1_h = to_host(ey1_d); ez1_h = to_host(ez1_d)
                    enx_h = to_host(enx_d); eny_h = to_host(eny_d); enz_h = to_host(enz_d)
                end

                fill_rect_rgb!(canvas, 1, 1, W, H, (UInt8(241), UInt8(245), UInt8(249)))

                fill_rect_rgb!(canvas, 16, 12, W - 16, 62, (UInt8(255), UInt8(255), UInt8(255)))
                draw_rect_rgb!(canvas, 16, 12, W - 16, 62, (UInt8(203), UInt8(213), UInt8(225)))
                draw_text_aa!(canvas, font_title, 32, 26, "typhoon", (15.0f0, 23.0f0, 42.0f0))
                draw_line_aa!(canvas, 134.0, 22.0, 134.0, 52.0, (203.0f0, 213.0f0, 225.0f0); thickness = 1.5)
                draw_text_aa!(canvas, font_head, 150, 28, "3D Transonic WMLES Rotor · Physics-Driven Adaptive Voronoi Meshing", (51.0f0, 65.0f0, 85.0f0))
                header_stats = @sprintf("t = %4.2f   |   rev = %4.2f   |   N = %d   |   M_tip = %.2f   |   M_max = %.2f   |   y1+ = %3.0f   |   s_bud = %.2f",
                    t_cur, azimuth / (2.0 * pi), n_new,
                    sqrt((omega_mid * geom.tip_radius)^2 + u_inf^2) / c_inf,
                    last_m_max, last_y1_plus, last_budget_scale)
                draw_text_aa!(canvas, font_body, W - 32, 30, header_stats, (15.0f0, 118.0f0, 110.0f0); align = :right)

                lx0, ly0 = 16, 74
                copy_panel_to_canvas!(canvas, lx0, ly0, PW, PH, left_r, left_g, left_b)
                overlay_3d_frontier_wireframe!(canvas, lx0, ly0, PW, PH, left_depth, cam, ex0_h, ey0_h, ez0_h, ex1_h, ey1_h, ez1_h, enx_h, eny_h, enz_h)
                draw_rect_rgb!(canvas, lx0, ly0, lx0 + PW, ly0 + PH, (UInt8(203), UInt8(213), UInt8(225)))
                fill_rect_blend!(canvas, lx0 + 14, ly0 + 12, lx0 + 566, ly0 + 48, (255.0f0, 255.0f0, 255.0f0), 0.90f0)
                draw_rect_rgb!(canvas, lx0 + 14, ly0 + 12, lx0 + 566, ly0 + 48, (UInt8(203), UInt8(213), UInt8(225)))
                draw_text_aa!(canvas, font_head, lx0 + 24, ly0 + 17, "Dynamic Unbounded Voronoi Mesh Generation", (15.0f0, 23.0f0, 42.0f0))
                draw_text_aa!(canvas, font_small, lx0 + 24, ly0 + 34, "z=0 exact clipped Voronoi cutaway + 3D blue open-frontier wireframe shell (zero outer box)", (71.0f0, 85.0f0, 105.0f0))
                draw_3d_axes_triad!(canvas, font_small, lx0 + 48, ly0 + PH - 44, cam)
                draw_horizontal_colorbar!(canvas, font_small, lx0 + PW - 210, ly0 + PH - 36, 186, 10, spacing_colormap_light,
                    "Adaptive Cell Spacing h_i", @sprintf("%.3f coarse", h_max), @sprintf("%.3f fine", h_min))

                rx0, ry0 = 968, 74
                copy_panel_to_canvas!(canvas, rx0, ry0, PW, PH, right_r, right_g, right_b)
                draw_rect_rgb!(canvas, rx0, ry0, rx0 + PW, ry0 + PH, (UInt8(203), UInt8(213), UInt8(225)))
                fill_rect_blend!(canvas, rx0 + 14, ry0 + 12, rx0 + 514, ry0 + 48, (255.0f0, 255.0f0, 255.0f0), 0.90f0)
                draw_rect_rgb!(canvas, rx0 + 14, ry0 + 12, rx0 + 514, ry0 + 48, (UInt8(203), UInt8(213), UInt8(225)))
                draw_text_aa!(canvas, font_head, rx0 + 24, ry0 + 17, "3D Helical Wingtip Vortices & Tip Shocks", (15.0f0, 23.0f0, 42.0f0))
                draw_text_aa!(canvas, font_small, rx0 + 24, ry0 + 34, "Smooth Q-criterion 3D isovolume (colored by |w|) + translucent rose transonic tip shocks", (71.0f0, 85.0f0, 105.0f0))
                draw_3d_axes_triad!(canvas, font_small, rx0 + 48, ry0 + PH - 44, cam)
                draw_horizontal_colorbar!(canvas, font_small, rx0 + PW - 210, ry0 + PH - 36, 186, 10, vortex_colormap_light,
                    "Vortex Core Vorticity |w|", "low", "high")

                cy0, cw_card, ch_card = 846, 620, 222
                n_axis = max(1.25e6, maximum(n_hist) * 1.10)
                draw_line_chart_card!(
                    canvas, font_head, font_body, font_small,
                    16, cy0, cw_card, ch_card,
                    "Active 3D Voronoi Cells",
                    @sprintf("spawn=%d   split=%d   coarse=%d   prune=%d", cum_spawned, cum_split, cum_coarsened, cum_pruned),
                    @sprintf("%.2fM cells", Float64(n_new) / 1.0e6),
                    t_hist, t_end,
                    [(values = n_hist, color = (13.0f0, 148.0f0, 136.0f0), width = 2.4, fill_area = true)],
                    0.0, n_axis,
                    [(0.0, "0"), (0.5e6, "0.5M"), (1.0e6, "1.0M")];
                    ref_line = (1.0e6, "1.0M target", (217.0f0, 119.0f0, 6.0f0)),
                )

                draw_line_chart_card!(
                    canvas, font_head, font_body, font_small,
                    650, cy0, cw_card, ch_card,
                    "Peak Relative Mach & WMLES Wall-Model",
                    @sprintf("Re_D=%.1e   y1+=%.0f   mut/mu=%.0f   CFL_a=%.1f", re_d, last_y1_plus, last_peak_mut_ratio, last_cfl_a),
                    @sprintf("M_max = %.2f", last_m_max),
                    t_hist, t_end,
                    [(values = m_hist, color = (37.0f0, 99.0f0, 235.0f0), width = 2.4, fill_area = true)],
                    0.0, 1.65,
                    [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0"), (1.5, "1.5")];
                    ref_line = (1.0, "Sonic M=1.0", (225.0f0, 29.0f0, 72.0f0)),
                )

                draw_line_chart_card!(
                    canvas, font_head, font_body, font_small,
                    1284, cy0, cw_card, ch_card,
                    "Tip Gradation Smoothness & Metric Budget",
                    @sprintf("wmles: grad=%.2f  split=%.2f  feat=%d  wake=%.3f  GCL=%.1e",
                        res_cfg.gradation_rate, res_cfg.split_ratio, Int(res_cfg.feature_cells), res_cfg.wake_decay, max_gcl_all),
                    @sprintf("ratio = %.2fx  s = %.2f", last_tip_med_ratio, last_budget_scale),
                    t_hist, t_end,
                    [
                        (values = tip_rat_hist, color = (14.0f0, 116.0f0, 144.0f0), width = 2.2, fill_area = false),
                        (values = sbud_hist, color = (99.0f0, 102.0f0, 241.0f0), width = 2.0, fill_area = false),
                    ],
                    0.95, 2.25,
                    [(1.0, "1.0"), (1.4, "1.4"), (1.8, "1.8"), (2.2, "2.2")];
                    ref_line = (1.35, "split_ratio=1.35", (100.0f0, 116.0f0, 139.0f0)),
                )

                if stream_io !== nothing
                    write(stream_io, canvas.data)
                    flush(stream_io)
                end
                n_frames_written += 1

                if n_frames_written == 1 || n_frames_written % 15 == 0
                    write_rgb24_png(out_stem * "_latest.png", canvas)
                end
                if abs(t_cur - 0.15 * t_end) < frame_dt
                    write_rgb24_png(out_stem * "_early.png", canvas)
                elseif abs(t_cur - 0.55 * t_end) < frame_dt
                    write_rgb24_png(out_stem * "_mid.png", canvas)
                end

                while t_next_frame <= t_cur + 1.0e-9
                    t_next_frame += frame_dt
                end
                GC.gc(false)
                CUDA.reclaim()
                t_render += time() - tr0
            end

            if step_idx % 20 == 0 || step_idx == 1
                if CUDA.free_memory() < 5_000_000_000
                    GC.gc(false)
                    CUDA.reclaim()
                end
                @printf("[Step %5d] t=%6.3f dt=%.2e rev=%.2f | N=%7d/%7d amb=%6d maxF=%2d | M=%.2f y1+=%3.0f tipR=%.2f s_b=%.2f | sp=%d spl=%d pr=%d | fr=%d | VRAM=%.1fGB | wall=%.0fs (g=%.0f i=%.0f a=%.0f r=%.0f)\n",
                    step_idx, t_cur, step_geom.dt, azimuth / (2.0 * pi),
                    n_new, Int(max_cells), length(active.amb_x), last_max_faces,
                    last_m_max, last_y1_plus, last_tip_med_ratio, last_budget_scale,
                    cum_spawned, cum_split, cum_pruned,
                    n_frames_written, CUDA.free_memory() / 1.0e9,
                    time() - t_wall0, t_geom, t_imex, t_adapt, t_render)
                flush(stdout)
            end
        end
    finally
        if stream_io !== nothing
            close(stream_io)
        end
        if n_frames_written > 0
            write_rgb24_png(out_stem * "_final.png", canvas)
        end
    end

    @printf("[Rotor 1M Done] %d frames -> %s.rgb24 | final N=%d | M_max=%.2f | tipR=%.2f | t=%.2f | wall=%.0fs\n",
        n_frames_written, out_stem, length(active), last_m_max, last_tip_med_ratio, t_cur, time() - t_wall0)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_transonic_wmles_rotor_showcase()
end
