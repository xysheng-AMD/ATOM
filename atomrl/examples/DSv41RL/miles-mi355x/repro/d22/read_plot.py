# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Kept as close as possible to the pinned script that produced the report (black formatting and the
# changes its docstring lists only), so these lint rules are not applied.
# ruff: noqa: PIE808, RUF015, RUF059, SIM103, SIM115, UP031
"""Read Miles' per-step reward M_k (k=0..80) from panel (a) of dsv41-rl-training.png.

Pre-registered read-out (before the runs).  Python standard library only (own PNG decoder).
Same as the pinned original (sha256 12b5e5b9...) apart from this header; the output's script_sha256 is this file's.

Usage:  python3 -I read_plot.py <png> <out.json>

Method (all coordinates are pixel indices; pixel (c, r) covers [c-0.5, c+0.5] x [r-0.5, r+0.5]):

1. Decode the PNG (8-bit, non-interlaced; colour type / depth / interlace asserted), composite alpha on white.
2. Unmix every pixel of the left panel into  W + aD*(D-W) + bL*(L-W) + g*(K-W)  with the three ink colours
   found in the image: light blue L=(158,202,225) (#9ecae1, per-step line), dark blue D=(8,81,156)
   (#08519c, 5-step mean, drawn on top), black K (spines, ticks, legend text; light-grey gridlines (221)
   come out as g=0.133).  3 channels, 3 unknowns -> exact solve.  This also handles dark-over-light and
   light-over-gridline antialiasing exactly.
3. Axis calibration from tick pixels: the left spine / bottom spine are the longest black column / row;
   y ticks are the black marks left of the spine, x ticks the marks below the bottom spine.  Each tick's
   centre is the darkness-weighted centroid of its mark.  Tick labels (read off the image by eye and
   fixed here): y = 0.4, 0.5, ..., 0.9 bottom to top; x = 0, 20, 40, 60, 80 left to right.  Linear
   least squares gives pixel = a + b*value for each axis; residuals are printed.  Gridline centroids are
   printed as a cross-check (they sit ~0.5 px from the tick marks: matplotlib snaps both to the pixel grid,
   differently).  The data lines are not snapped, so x is then refined from the data: the light polyline's
   kinks (intersection of the straight-line fits of two adjacent segments, only at vertices with a slope
   change >= 1 px/px) give the true x of the vertices; a Theil-Sen line (offset + scale vs k) through the
   kink offsets is added to the tick calibration (iterated 3 times, because the column bands depend on x).
   The y calibration stays the tick fit; the gridline fit is used only as a robustness check of the snapped
   values.
4. Stroke widths are measured from the legend handles (sum of coverage across a horizontal handle).
5. Polyline reading.  For a line of width w, a pixel column whose strip lies at least w/2 from both
   vertices of a segment contains only that segment's stroke (round joins / end corners reach at most w/2
   horizontally).  In such a column each free stroke edge (top / bottom) is located exactly by summing the
   coverage over its antialiased ramp (50% boundary at the column centre).  An edge is free when it does not
   touch other ink (the dark line, drawn on top, for the light line; black text/spines; the axes clip; the
   legend box).  Observation: both edges free -> centreline = their mean; one edge free -> centreline =
   edge +- T/2 with T = w*sqrt(1+s^2) the vertical stroke thickness for the segment slope s (from the
   previous iterate).  The 81 vertex rows are the weighted least-squares solution of
   obs(c) = (1-t)*y_k + t*y_{k+1}  over all kept columns of all segments (piecewise-linear model with known
   knots, weight 1/(1+s^2) = perpendicular distance), iterated 6 times for s.  The light (per-step) and
   dark (5-step mean) lines are read independently in exactly the same way.
6. Snap: raw per-step value to nearest k/128 when within 0.0039 (raw and snapped both kept).
7. Censoring: a vertex whose stroke reaches the axis floor (value <= 0.4 + half stroke width) is flagged
   censored (excluded from G1-G3 point values by compare.py).
8. Self-checks (pre-registered): (a) 5-step moving mean recomputed from the snapped per-step values vs the
   independently read dark line, max |diff| <= 0.01 (window definition decided from the data: candidates
   are evaluated and the one with the smallest max diff is used, all candidates reported; windows that
   contain a censored point are excluded and the implied censored value is reported); (b) mean of steps
   0-4 and 76-80 vs 0.51 / 0.78 within 0.01 (dark-line endpoints reported too); (c) censored count.
"""

import hashlib
import json
import os
import struct
import sys
import zlib

EXPECTED_SHA256 = "1bac526e496fa690b381b36c310aa051fa14b9949942069d4120d044af0039e6"
NSTEP = 81  # k = 0..80
Y_TICK_VALUES = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # bottom to top (read off the figure)
X_TICK_VALUES = [0, 20, 40, 60, 80]  # left to right
Y_FLOOR = 0.4
SNAP_TOL = 0.0039
CHECK_A_TOL = 0.01
CHECK_B_TOL = 0.01
TEXT_START = 0.51
TEXT_END = 0.78
COLOR_W = (255.0, 255.0, 255.0)
COLOR_L = (158.0, 202.0, 225.0)
COLOR_D = (8.0, 81.0, 156.0)
COLOR_K = (0.0, 0.0, 0.0)
INK_EPS = 0.08  # coverage threshold for "ink present" (8-bit quantisation gives |noise| <~ 0.05)
OCCL_EPS = 0.08  # dark coverage that counts as occluding the light line
EDGE_START = 0.04  # first row of a stroke edge ramp
FULL_COV = 0.95  # fully covered row inside a stroke
BLACK_EPS = 0.25  # g above gridline grey (0.133) -> black ink
LEFT_PANEL_MAX_X = 1000  # panel (a) lies in x < 1000 (panel (b) starts at ~1170)


# ----------------------------------------------------------------------------------------------- PNG
class PNGError(Exception):
    pass


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def png_decode(data):
    """Return (w, h, info, rows); rows[y] = bytes RGB (alpha composited on white).

    Supports bit depth 8, colour types 0/2/3/4/6, no interlace; all five filter types.
    """
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise PNGError("not a PNG")
    pos, ihdr, plte, idat = 8, None, None, []
    while pos < len(data):
        (ln,) = struct.unpack(">I", data[pos : pos + 4])
        typ = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + ln]
        (crc,) = struct.unpack(">I", data[pos + 8 + ln : pos + 12 + ln])
        if zlib.crc32(typ + body) & 0xFFFFFFFF != crc:
            raise PNGError("CRC mismatch in chunk %r" % typ)
        pos += 12 + ln
        if typ == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif typ == b"PLTE":
            plte = body
        elif typ == b"IDAT":
            idat.append(body)
        elif typ == b"IEND":
            break
    if ihdr is None:
        raise PNGError("no IHDR")
    w, h, depth, ctype, comp, filt, interlace = ihdr
    assert depth == 8, "unsupported bit depth %d (only 8)" % depth
    assert comp == 0 and filt == 0, "unsupported compression/filter method"
    assert interlace == 0, "interlaced PNG not supported"
    chans = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(ctype)
    assert chans is not None, "unsupported colour type %d" % ctype
    assert ctype != 3 or plte is not None, "palette image without PLTE"
    raw = zlib.decompress(b"".join(idat))
    bpp, stride = chans, w * chans
    if len(raw) != h * (stride + 1):
        raise PNGError("bad decompressed size %d != %d" % (len(raw), h * (stride + 1)))
    prev = bytearray(stride)
    rows = []
    for y in range(h):
        off = y * (stride + 1)
        ft = raw[off]
        line = bytearray(raw[off + 1 : off + 1 + stride])
        if ft == 0:
            pass
        elif ft == 1:  # Sub
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif ft == 2:  # Up
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ft == 3:  # Average
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ft == 4:  # Paeth
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                c = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + _paeth(a, prev[i], c)) & 0xFF
        else:
            raise PNGError("bad filter type %d in row %d" % (ft, y))
        rows.append(_to_rgb(line, w, ctype, plte))
        prev = line
    return (
        w,
        h,
        {"bit_depth": depth, "colour_type": ctype, "interlace": interlace},
        rows,
    )


def _to_rgb(line, w, ctype, plte):
    if ctype == 2:
        return bytes(line)
    out = bytearray(3 * w)
    for x in range(w):
        if ctype == 6:
            r, g, b, a = line[4 * x : 4 * x + 4]
        elif ctype == 0:
            r = g = b = line[x]
            a = 255
        elif ctype == 4:
            r = g = b = line[2 * x]
            a = line[2 * x + 1]
        else:
            i = line[x]
            r, g, b = plte[3 * i : 3 * i + 3]
            a = 255
        if a != 255:
            r = (r * a + 255 * (255 - a) + 127) // 255
            g = (g * a + 255 * (255 - a) + 127) // 255
            b = (b * a + 255 * (255 - a) + 127) // 255
        out[3 * x : 3 * x + 3] = bytes((r, g, b))
    return bytes(out)


# ----------------------------------------------------------------------------------------- linear alg
def solve(mat, vec):
    """Gaussian elimination with partial pivoting; returns None if singular."""
    n = len(vec)
    a = [list(mat[i]) + [vec[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        for r in range(n):
            if r != col and a[r][col] != 0.0:
                f = a[r][col] / a[col][col]
                for cc in range(col, n + 1):
                    a[r][cc] -= f * a[col][cc]
    return [a[i][n] / a[i][i] for i in range(n)]


def linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return my - b * mx, b


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# ------------------------------------------------------------------------------------------- unmixing
def make_unmixer():
    cols = [
        [COLOR_D[i] - COLOR_W[i], COLOR_L[i] - COLOR_W[i], COLOR_K[i] - COLOR_W[i]]
        for i in range(3)
    ]
    # invert 3x3
    (a, b, c), (d, e, f), (g, h, i) = cols
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    inv = [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]
    return inv


class Panel:
    """Unmixed coverages aD (dark), bL (light, as visible), g (black/grey) on panel (a)."""

    def __init__(self, rows, w, h):
        self.w = min(w, LEFT_PANEL_MAX_X)
        self.h = h
        inv = make_unmixer()
        self.aD = []
        self.bL = []
        self.g = []
        for y in range(h):
            row = rows[y]
            rd, rl, rg = [], [], []
            for x in range(self.w):
                r = row[3 * x] - 255.0
                gg = row[3 * x + 1] - 255.0
                b = row[3 * x + 2] - 255.0
                if r == 0.0 and gg == 0.0 and b == 0.0:
                    rd.append(0.0)
                    rl.append(0.0)
                    rg.append(0.0)
                    continue
                rd.append(inv[0][0] * r + inv[0][1] * gg + inv[0][2] * b)
                rl.append(inv[1][0] * r + inv[1][1] * gg + inv[1][2] * b)
                rg.append(inv[2][0] * r + inv[2][1] * gg + inv[2][2] * b)
            self.aD.append(rd)
            self.bL.append(rl)
            self.g.append(rg)


# ---------------------------------------------------------------------------------------- calibration
def find_spines(p):
    # left spine: column (x < 400) with most black pixels; bottom spine: row with most black pixels
    best_x, best_nx = None, -1
    for x in range(0, 400):
        n = sum(1 for y in range(p.h) if p.g[y][x] > 0.9)
        if n > best_nx:
            best_x, best_nx = x, n
    best_y, best_ny = None, -1
    for y in range(p.h // 2, p.h):
        n = sum(1 for x in range(p.w) if p.g[y][x] > 0.9)
        if n > best_ny:
            best_y, best_ny = y, n
    # spine extents: contiguous columns/rows with black coverage along the line
    xs = [
        x
        for x in range(best_x - 4, best_x + 5)
        if sum(1 for y in range(p.h) if p.g[y][x] > 0.9) > 0.8 * best_nx
    ]
    ys = [
        y
        for y in range(best_y - 4, best_y + 5)
        if sum(1 for x in range(p.w) if p.g[y][x] > 0.9) > 0.8 * best_ny
    ]
    sx_lo, sx_hi = min(xs), max(xs)
    sy_lo, sy_hi = min(ys), max(ys)
    # vertical extent of the left spine (top of axes) and horizontal extent of the bottom spine (right end)
    col = sx_lo
    top = min(y for y in range(p.h) if p.g[y][col] > 0.9)
    right = max(x for x in range(p.w) if p.g[sy_lo][x] > 0.9)
    return {
        "left_cols": [sx_lo, sx_hi],
        "bottom_rows": [sy_lo, sy_hi],
        "top_row": top,
        "right_col": right,
    }


def groups(profile, lo):
    """Contiguous index groups with positive weight -> list of weighted centroids."""
    out, cur = [], []
    for i, wv in enumerate(profile):
        if wv > 0.02:
            cur.append((lo + i, wv))
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [sum(i * wv for i, wv in grp) / sum(wv for _, wv in grp) for grp in out]


def calibrate(p, sp):
    sx_lo, sx_hi = sp["left_cols"]
    sy_lo, sy_hi = sp["bottom_rows"]
    # y ticks: black marks in the columns just left of the spine (exclude its antialiased edge column)
    tick_cols = range(sx_lo - 12, sx_lo - 1)
    prof = [
        sum(max(0.0, p.g[y][x]) for x in tick_cols) / len(tick_cols) for y in range(p.h)
    ]
    prof = [v if v > 0.5 else 0.0 for v in prof]
    yt = groups(prof[sp["top_row"] - 5 : sy_hi + 6], sp["top_row"] - 5)
    # x ticks: black marks in the rows just below the bottom spine
    tick_rows = range(sy_hi + 2, sy_hi + 13)
    profx = [
        sum(max(0.0, p.g[y][x]) for y in tick_rows) / len(tick_rows) for x in range(p.w)
    ]
    profx = [v if v > 0.5 else 0.0 for v in profx]
    xt = groups(profx[sx_lo - 5 : sp["right_col"] + 6], sx_lo - 5)
    assert len(yt) == len(Y_TICK_VALUES), "found %d y ticks %r" % (len(yt), yt)
    assert len(xt) == len(X_TICK_VALUES), "found %d x ticks %r" % (len(xt), xt)
    yt_sorted = sorted(yt, reverse=True)  # bottom (largest row) first = 0.4
    xt_sorted = sorted(xt)
    ay, by = linfit(Y_TICK_VALUES, yt_sorted)
    ax, bx = linfit(X_TICK_VALUES, xt_sorted)
    yres = [r - (ay + by * v) for v, r in zip(Y_TICK_VALUES, yt_sorted)]
    xres = [c - (ax + bx * v) for v, c in zip(X_TICK_VALUES, xt_sorted)]
    # gridline cross-check (light grey, g ~ 0.133) at a column far from data ink is not guaranteed; use
    # the median over columns of the grey centroid near each tick row
    grid = []
    for v, r0 in zip(Y_TICK_VALUES[1:], yt_sorted[1:]):
        cents = []
        for x in range(sx_hi + 3, sp["right_col"] - 2):
            ws = [
                (y, p.g[y][x])
                for y in range(int(r0) - 3, int(r0) + 4)
                if 0.05 < p.g[y][x] < 0.2
                and abs(p.bL[y][x]) < INK_EPS
                and abs(p.aD[y][x]) < INK_EPS
            ]
            if ws and len(ws) >= 2:
                cents.append(sum(y * wv for y, wv in ws) / sum(wv for _, wv in ws))
        grid.append(
            {
                "value": v,
                "tick_row": r0,
                "grid_row_median": median(cents) if cents else None,
            }
        )
    return {
        "y_ticks_px": yt_sorted,
        "y_tick_values": Y_TICK_VALUES,
        "y_a": ay,
        "y_b": by,
        "y_resid_px": yres,
        "x_ticks_px": xt_sorted,
        "x_tick_values": X_TICK_VALUES,
        "x_a": ax,
        "x_b": bx,
        "x_resid_px": xres,
        "gridline_crosscheck": grid,
        "value_per_px": -1.0 / by,
    }


# ---------------------------------------------------------------------------------------- legend box
def legend_box(p, sp):
    sx_hi = sp["left_cols"][1]
    sy_lo = sp["bottom_rows"][0]
    pts = [
        (x, y)
        for y in range(sp["top_row"] + 2, sy_lo - 3)
        for x in range(sx_hi + 3, sp["right_col"] - 2)
        if p.g[y][x] > 0.5
    ]
    if not pts:
        return None
    x0 = min(x for x, _ in pts)
    x1 = max(x for x, _ in pts)
    y0 = min(y for _, y in pts)
    y1 = max(y for _, y in pts)
    # the handles sit left of the text; extend the box left to the spine side of the handles
    hx0, seen, gap = x0, False, 0
    for x in range(x0 - 1, sx_hi + 2, -1):
        if any(p.bL[y][x] > 0.5 or p.aD[y][x] > 0.5 for y in range(y0, y1 + 1)):
            hx0, seen, gap = x, True, 0
        else:
            gap += 1
            if seen and gap > 15:  # past the left end of the handles
                break
    return [hx0 - 2, y0 - 3, x1 + 2, y1 + 3]


def stroke_widths(p, box):
    """Measured stroke widths (px) from the legend handles: coverage summed across a horizontal handle
    (runs of 2..8 px not touching black ink, inside the legend box)."""
    x0, y0, x1, y1 = box
    res = {}
    for name, cov in (("L", p.bL), ("D", p.aD)):
        sums = []
        for x in range(x0, x1 + 1):
            run = []
            for y in range(y0, y1 + 2):
                if y <= y1 and cov[y][x] > INK_EPS:
                    run.append(y)
                elif run:
                    ctx = range(run[0] - 2, run[-1] + 3)
                    if 2 <= len(run) <= 8 and not any(
                        p.g[yy][x] > BLACK_EPS for yy in ctx
                    ):
                        sums.append(sum(cov[yy][x] for yy in run))
                    run = []
        res[name] = (median(sums), len(sums))
    return res["L"][0], res["D"][0], res["L"][1], res["D"][1]


# ------------------------------------------------------------------------------------ column centroids
def column_edges(p, sp, box, which, c):
    """Free stroke edges of line `which` ('L' light or 'D' dark) in pixel column c.

    Returns (e_top, e_bot, status): each edge is the 50%-coverage boundary of the stroke at the column centre
    (exact for a straight stroke: sum of coverage over the antialiased ramp), or None when that edge is not
    free (touches the other line drawn on top, black ink, the legend box or the axes clip, or the ramp does
    not reach full coverage before such ink)."""
    top = sp["top_row"] + 2
    floor_row = sp["bottom_rows"][0] - 1
    cov = p.bL if which == "L" else p.aD
    occl = p.aD if which == "L" else None  # dark line is drawn over the light line
    in_box = box is not None and box[0] <= c <= box[2]

    def blocked(y):
        if y < top or y >= floor_row:
            return True
        if in_box and box[1] <= y <= box[3]:
            return True
        if p.g[y][c] > BLACK_EPS:
            return True
        if occl is not None and occl[y][c] > OCCL_EPS:
            return True
        return False

    ink = [
        y
        for y in range(top, floor_row)
        if cov[y][c] > EDGE_START and not (in_box and box[1] <= y <= box[3])
    ]
    if not ink:
        return None, None, "empty"
    edges = []
    for direction in (1, -1):
        y0 = ink[0] if direction == 1 else ink[-1]
        # rows just outside the edge must be clean
        if any(blocked(y0 - direction * j) for j in (1, 2)):
            edges.append(None)
            continue
        y, acc, ok = y0, 0.0, False
        while True:
            if blocked(y):
                break
            if cov[y][c] >= FULL_COV:
                ok = True
                break
            acc += max(0.0, cov[y][c])
            y += direction
        if not ok:
            edges.append(None)
            continue
        # include the small residual coverage of the two clean rows outside the edge
        acc += sum(max(0.0, cov[y0 - direction * j][c]) for j in (1, 2))
        edges.append((y - 0.5 - acc) if direction == 1 else (y + 0.5 + acc))
    e_top, e_bot = edges
    st = (
        "both"
        if (e_top is not None and e_bot is not None)
        else ("top" if e_top is not None else ("bot" if e_bot is not None else "none"))
    )
    return e_top, e_bot, st


def read_line(p, sp, box, which, width, xk, n_iter=6):
    """Least-squares vertex rows of a polyline with knots xk from free stroke edges.

    Observation per kept column c of segment k (t = (c - x_k)/(x_{k+1} - x_k), y(c) = (1-t) y_k + t y_{k+1}):
      both edges free: (e_top + e_bot)/2 = y(c)
      only top free  : e_top + T_k/2   = y(c),   T_k = width*sqrt(1+s_k^2) vertical stroke thickness,
      only bottom    : e_bot - T_k/2   = y(c),   s_k = (y_{k+1}-y_k)/(x_{k+1}-x_k) from the previous iterate.
    """
    hw = width / 2.0
    cols = []  # (c, k, e_top, e_bot)
    status_count = {}
    for k in range(NSTEP - 1):
        lo = xk[k] + hw + 0.5
        hi = xk[k + 1] - hw - 0.5
        c = int(lo) if lo == int(lo) else int(lo) + 1
        while c <= hi:
            if sp["left_cols"][1] + 1 < c < sp["right_col"]:
                et, eb, st = column_edges(p, sp, box, which, c)
                status_count[st] = status_count.get(st, 0) + 1
                if et is not None or eb is not None:
                    cols.append((c, k, et, eb))
            c += 1
    n = NSTEP
    have = [0] * n
    for c, k, et, eb in cols:
        have[k] += 1
        have[k + 1] += 1
    empty = [k for k in range(n) if have[k] == 0]
    assert not empty, "no column observations for vertices %r of line %s" % (
        empty,
        which,
    )
    # initial slopes from the edge positions within each segment
    slope = [0.0] * (n - 1)
    for k in range(n - 1):
        pts = [(c, et) for c, kk, et, eb in cols if kk == k and et is not None]
        ptsb = [(c, eb) for c, kk, et, eb in cols if kk == k and eb is not None]
        ss = []
        if len(pts) >= 2:
            ss.append(linfit([a for a, _ in pts], [b for _, b in pts])[1])
        if len(ptsb) >= 2:
            ss.append(linfit([a for a, _ in ptsb], [b for _, b in ptsb])[1])
        if ss:
            slope[k] = sum(ss) / len(ss)
    sol = None
    for _ in range(n_iter):
        ata = [[0.0] * n for _ in range(n)]
        atb = [0.0] * n
        obs = []
        for c, k, et, eb in cols:
            T = width * (1.0 + slope[k] ** 2) ** 0.5
            if et is not None and eb is not None:
                row = 0.5 * (et + eb)
            elif et is not None:
                row = et + T / 2.0
            else:
                row = eb - T / 2.0
            t = (c - xk[k]) / (xk[k + 1] - xk[k])
            obs.append((c, k, row, t))
            wt = 1.0 / (1.0 + slope[k] ** 2)  # perpendicular-distance weighting
            w0, w1 = 1.0 - t, t
            ata[k][k] += wt * w0 * w0
            ata[k][k + 1] += wt * w0 * w1
            ata[k + 1][k] += wt * w0 * w1
            ata[k + 1][k + 1] += wt * w1 * w1
            atb[k] += wt * w0 * row
            atb[k + 1] += wt * w1 * row
        sol = solve(ata, atb)
        assert sol is not None, "singular least-squares system for line %s" % which
        slope = [(sol[k + 1] - sol[k]) / (xk[k + 1] - xk[k]) for k in range(n - 1)]
    resid = [0.0] * n
    nres = [0] * n
    allres = []
    for c, k, row, t in obs:
        r = row - ((1 - t) * sol[k] + t * sol[k + 1])
        allres.append(r)
        for kk in (k, k + 1):
            resid[kk] = max(resid[kk], abs(r))
            nres[kk] += 1
    # stroke-width model check on columns with both edges free
    wdev = [
        (eb - et) - width * (1.0 + slope[k] ** 2) ** 0.5
        for c, k, et, eb in cols
        if et is not None and eb is not None
    ]
    segfit = {}
    for k in range(n - 1):
        cs = [(c, row) for c, kk, row, t in obs if kk == k]
        if len(cs) >= 2:
            segfit[k] = linfit([c for c, _ in cs], [r for _, r in cs])
    rms = (sum(r * r for r in allres) / len(allres)) ** 0.5
    return (
        sol,
        {
            "n_obs": len(obs),
            "status_count": status_count,
            "vertex_obs": nres,
            "vertex_max_abs_resid_px": resid,
            "rms_resid_px": rms,
            "max_abs_resid_px": max(abs(r) for r in allres),
            "width_model_check_px": {
                "n": len(wdev),
                "mean": sum(wdev) / len(wdev) if wdev else None,
                "max_abs": max(abs(d) for d in wdev) if wdev else None,
            },
        },
        segfit,
    )


def x_refine(segfit, xk):
    offs = []
    for k in range(1, NSTEP - 1):
        if k - 1 in segfit and k in segfit:
            a1, b1 = segfit[k - 1]
            a2, b2 = segfit[k]
            if abs(b1 - b2) >= 1.0:
                xi = (a2 - a1) / (b1 - b2)
                offs.append((k, xi - xk[k]))
    return offs


def theil_sen(pts):
    sl = [
        (y2 - y1) / (x2 - x1)
        for i, (x1, y1) in enumerate(pts)
        for (x2, y2) in pts[i + 1 :]
        if x2 != x1
    ]
    b = median(sl)
    a = median([y - b * x for x, y in pts])
    return a, b


# ------------------------------------------------------------------------------------------- checks
def moving_means(v, kind):
    out = []
    n = len(v)
    for k in range(n):
        if (
            kind == "trailing_minp1"
        ):  # pandas rolling(5, min_periods=1): first 4 = expanding mean
            idx = list(range(max(0, k - 4), k + 1))
        elif kind == "trailing_full_only":  # defined only from k=4
            idx = list(range(k - 4, k + 1)) if k >= 4 else None
        elif kind == "centered_shrink":  # centred, window shrinks at both ends
            idx = list(range(max(0, k - 2), min(n - 1, k + 2) + 1))
        elif kind == "centered_full_only":
            idx = list(range(k - 2, k + 3)) if 2 <= k <= n - 3 else None
        elif kind == "convolve_same_zero_pad":  # np.convolve(v, ones(5)/5, 'same')
            idx = ("zp", list(range(k - 2, k + 3)))
        else:
            raise ValueError(kind)
        out.append(idx)
    return out


WINDOW_KINDS = [
    "trailing_minp1",
    "trailing_full_only",
    "centered_shrink",
    "centered_full_only",
    "convolve_same_zero_pad",
]


def window_value(vals, idx):
    if idx is None:
        return None
    if isinstance(idx, tuple):
        ids = idx[1]
        return sum(vals[i] for i in ids if 0 <= i < len(vals)) / 5.0
    return sum(vals[i] for i in idx) / len(idx)


def window_ids(idx):
    if idx is None:
        return []
    if isinstance(idx, tuple):
        return [i for i in idx[1] if 0 <= i < NSTEP]
    return idx


def main():
    if len(sys.argv) != 3:
        print("usage: read_plot.py <png> <out.json>", file=sys.stderr)
        sys.exit(2)
    png_path, out_path = sys.argv[1], sys.argv[2]
    data = open(png_path, "rb").read()
    sha = hashlib.sha256(data).hexdigest()
    print("png sha256 %s" % sha)
    assert sha == EXPECTED_SHA256, "PNG sha256 mismatch: %s" % sha
    w, h, info, rows = png_decode(data)
    print("png %dx%d %r" % (w, h, info))
    assert (w, h) == (2078, 759), "unexpected size"
    p = Panel(rows, w, h)
    sp = find_spines(p)
    print("spines %r" % sp)
    cal = calibrate(p, sp)
    print(
        "y ticks px (0.4..0.9): %s  fit row = %.4f + %.4f*v  resid px %s  (%.6f value/px)"
        % (
            ["%.3f" % r for r in cal["y_ticks_px"]],
            cal["y_a"],
            cal["y_b"],
            ["%+.3f" % r for r in cal["y_resid_px"]],
            cal["value_per_px"],
        )
    )
    print(
        "x ticks px (0..80): %s  fit col = %.4f + %.5f*step  resid px %s"
        % (
            ["%.3f" % c for c in cal["x_ticks_px"]],
            cal["x_a"],
            cal["x_b"],
            ["%+.3f" % r for r in cal["x_resid_px"]],
        )
    )
    for g in cal["gridline_crosscheck"]:
        print(
            "gridline %.1f: tick row %.3f, gridline centroid median %s"
            % (
                g["value"],
                g["tick_row"],
                (
                    "%.3f" % g["grid_row_median"]
                    if g["grid_row_median"] is not None
                    else "NA"
                ),
            )
        )
    box = legend_box(p, sp)
    print("legend box (x0,y0,x1,y1) %r" % box)
    wl, wd, nwl, nwd = stroke_widths(p, box)
    print(
        "stroke widths from legend handles: light %.3f px (n=%d), dark %.3f px (n=%d)"
        % (wl, nwl, wd, nwd)
    )
    hwl = wl / 2.0

    def row2val(r):
        return (r - cal["y_a"]) / cal["y_b"]

    # light line: pass 1 with tick x calibration, refine x offset from kinks, pass 2
    xk0 = [cal["x_a"] + cal["x_b"] * k for k in range(NSTEP)]
    # x_k = tick fit + (ra + rb*k); (ra, rb) = Theil-Sen fit of kink offsets vs k, iterated (the column
    # bands depend on x_k).  Tick snapping allows |offset| <= 0.5 px at each tick.
    ra, rb = 0.0, 0.0
    xk = list(xk0)
    for it in range(3):
        _, _, segfit = read_line(p, sp, box, "L", wl, xk)
        offs = x_refine(segfit, xk)
        da, db = theil_sen(offs)
        ra, rb = ra + da, rb + db
        xk = [xk0[k] + ra + rb * k for k in range(NSTEP)]
        res = sorted(o for _, o in offs)
        print(
            "x refinement iter %d: %d light-line kinks, offset fit %+.4f %+.5f*k (cumulative %+.4f %+.5f*k);"
            " kink offsets median %+.3f IQR %+.3f..%+.3f px"
            % (
                it,
                len(offs),
                da,
                db,
                ra,
                rb,
                median(res),
                res[len(res) // 4],
                res[(3 * len(res)) // 4],
            )
        )
    _, _, segfit2 = read_line(p, sp, box, "L", wl, xk)
    offs2 = [o for _, o in x_refine(segfit2, xk)]
    dx = ra
    srt = sorted(offs2)
    q1, q3 = srt[len(srt) // 4], srt[(3 * len(srt)) // 4]
    print(
        "  after refinement: x_0 = %.3f px, %.5f px/step; residual kink offsets median %+.3f IQR %+.3f..%+.3f px (n=%d)"
        % (xk[0], (xk[-1] - xk[0]) / (NSTEP - 1), median(offs2), q1, q3, len(offs2))
    )
    lrows, ldiag, _ = read_line(p, sp, box, "L", wl, xk)
    drows, ddiag, _ = read_line(p, sp, box, "D", wd, xk)
    print(
        "light: %d column obs, status %r, rms resid %.3f px, max %.3f px"
        % (
            ldiag["n_obs"],
            ldiag["status_count"],
            ldiag["rms_resid_px"],
            ldiag["max_abs_resid_px"],
        )
    )
    print(
        "dark : %d column obs, status %r, rms resid %.3f px, max %.3f px"
        % (
            ddiag["n_obs"],
            ddiag["status_count"],
            ddiag["rms_resid_px"],
            ddiag["max_abs_resid_px"],
        )
    )
    for nm, dg in (("light", ldiag), ("dark", ddiag)):
        wm = dg["width_model_check_px"]
        print(
            "%s stroke-width model check (both edges free): n=%d, mean (measured - w*sqrt(1+s^2)) %s px, max|.| %s px"
            % (
                nm,
                wm["n"],
                "%.3f" % wm["mean"] if wm["n"] else "NA",
                "%.3f" % wm["max_abs"] if wm["n"] else "NA",
            )
        )

    raw = [row2val(r) for r in lrows]
    dark = [row2val(r) for r in drows]
    vpp = cal["value_per_px"]
    floor_tol = hwl * vpp
    steps = []
    for k in range(NSTEP):
        kk = round(raw[k] * 128)
        sn = kk / 128.0
        snapped = sn if abs(raw[k] - sn) <= SNAP_TOL else raw[k]
        censored = raw[k] <= Y_FLOOR + floor_tol
        steps.append(
            {
                "k": k,
                "x_px": xk[k],
                "raw": raw[k],
                "snapped": snapped,
                "snap_k128": kk if snapped == sn else None,
                "snap_dist": raw[k] - sn,
                "censored": censored,
                "dark": dark[k],
                "light_vertex_obs": ldiag["vertex_obs"][k],
                "light_vertex_max_resid_px": ldiag["vertex_max_abs_resid_px"][k],
                "dark_vertex_obs": ddiag["vertex_obs"][k],
            }
        )
    cens = [s["k"] for s in steps if s["censored"]]
    sd = [abs(s["snap_dist"]) for s in steps if not s["censored"]]
    sgn = [s["snap_dist"] for s in steps if not s["censored"]]
    # robustness: y calibration from the gridline centroids instead of the tick marks (they differ by ~0.5 px
    # because matplotlib snaps 2-px gridlines and the tick marks differently)
    gl = [
        (g["value"], g["grid_row_median"])
        for g in cal["gridline_crosscheck"]
        if g["grid_row_median"] is not None
    ]
    gya, gyb = linfit([v for v, _ in gl], [r for _, r in gl])
    alt_changed = []
    for k in range(NSTEP):
        rv = (lrows[k] - gya) / gyb
        sn = round(rv * 128) / 128.0
        alt = sn if abs(rv - sn) <= SNAP_TOL else rv
        if alt != steps[k]["snapped"]:
            alt_changed.append(k)
    snap_diag = {
        "signed_mean_dist": sum(sgn) / len(sgn),
        "gridline_calibration_row": [gya, gyb],
        "gridline_calibration_snapped_changes": alt_changed,
        "mean_abs_dist": sum(sd) / len(sd),
        "n_lt_0.001": sum(1 for d in sd if d < 0.001),
        "n_gt_0.0025": sum(1 for d in sd if d > 0.0025),
        "n": len(sd),
        "uniform_expectation_mean": 0.5 / 128 / 2,
    }
    print(
        "snap diagnostic: mean |raw - nearest k/128| = %.5f (uniform-random reads would give %.5f); "
        "%d of %d within 0.001, %d beyond 0.0025"
        % (
            snap_diag["mean_abs_dist"],
            snap_diag["uniform_expectation_mean"],
            snap_diag["n_lt_0.001"],
            snap_diag["n"],
            snap_diag["n_gt_0.0025"],
        )
    )
    print(
        "  signed mean %+.5f (a ~0.5 px y offset of the tick calibration would show here); y calibration from"
        " gridline centroids instead (row = %.3f %+.3f*v) changes the snapped value at %d step(s): %s"
        % (snap_diag["signed_mean_dist"], gya, gyb, len(alt_changed), alt_changed)
    )
    vals = [s["snapped"] for s in steps]
    print("\n k   raw     snap   k/128  cens  dark    nobsL resL(px)")
    for s in steps:
        print(
            "%2d %.4f %.4f %5s %5s %.4f %3d %6.3f"
            % (
                s["k"],
                s["raw"],
                s["snapped"],
                s["snap_k128"],
                "C" if s["censored"] else "",
                s["dark"],
                s["light_vertex_obs"],
                s["light_vertex_max_resid_px"],
            )
        )

    # (a) window definition and check
    cand = {}
    for kind in WINDOW_KINDS:
        wins = moving_means(vals, kind)
        diffs = []
        for k in range(NSTEP):
            ids = window_ids(wins[k])
            if not ids or any(i in cens for i in ids):
                continue
            diffs.append((k, window_value(vals, wins[k]) - dark[k]))
        cand[kind] = {
            "n": len(diffs),
            "max_abs_diff": max(abs(d) for _, d in diffs),
            "mean_abs_diff": sum(abs(d) for _, d in diffs) / len(diffs),
            "argmax_k": max(diffs, key=lambda t: abs(t[1]))[0],
        }
    print(
        "\n(a) window candidates (snapped per-step values vs read dark line, windows with censored points excluded):"
    )
    for kind in WINDOW_KINDS:
        c = cand[kind]
        print(
            "  %-24s n=%2d max|diff|=%.4f (k=%d) mean|diff|=%.4f"
            % (kind, c["n"], c["max_abs_diff"], c["argmax_k"], c["mean_abs_diff"])
        )
    # a window that is undefined at k<4 cannot draw the dark line from k=0; require full coverage 0..80
    full = [
        kd for kd in WINDOW_KINDS if all(window_ids(x) for x in moving_means(vals, kd))
    ]
    chosen = min(full, key=lambda kd: cand[kd]["max_abs_diff"])
    wins = moving_means(vals, chosen)
    per_k_a = []
    implied = []
    for k in range(NSTEP):
        ids = window_ids(wins[k])
        recomputed = window_value(vals, wins[k])
        has_c = any(i in cens for i in ids)
        per_k_a.append(
            {
                "k": k,
                "recomputed": recomputed,
                "dark": dark[k],
                "diff": recomputed - dark[k],
                "contains_censored": has_c,
            }
        )
        if has_c and sum(1 for i in ids if i in cens) == 1:
            ci = [i for i in ids if i in cens][0]
            others = sum(vals[i] for i in ids if i != ci)
            implied.append(
                {
                    "k_window": k,
                    "censored_k": ci,
                    "implied_value": dark[k] * len(ids) - others,
                }
            )
    a_max = cand[chosen]["max_abs_diff"]
    a_pass = a_max <= CHECK_A_TOL
    raw_wins = moving_means(raw, chosen)
    a_max_raw = max(
        abs(window_value(raw, raw_wins[k]) - dark[k])
        for k in range(NSTEP)
        if not any(i in cens for i in window_ids(raw_wins[k]))
    )
    print(
        "  chosen window: %s (dark line drawn from k=0, so windows undefined at k<4 are not admissible;"
        " smallest max|diff| among the rest)" % chosen
    )
    print(
        "  (a) max|recomputed - dark| = %.4f (raw values: %.4f) over %d windows -> %s (tol %.2f)"
        % (
            a_max,
            a_max_raw,
            cand[chosen]["n"],
            "PASS" if a_pass else "FAIL",
            CHECK_A_TOL,
        )
    )
    for im in implied:
        print(
            "  implied censored value: M_%d = %.4f from dark line at k=%d"
            % (im["censored_k"], im["implied_value"], im["k_window"])
        )

    # (b)
    def mean_nc(ks):
        v = [vals[k] for k in ks if k not in cens]
        return sum(v) / len(v), len(v)

    m0, n0 = mean_nc(range(0, 5))
    m1, n1 = mean_nc(range(76, 81))
    b_pass = (
        abs(m0 - TEXT_START) <= CHECK_B_TOL
        and abs(m1 - TEXT_END) <= CHECK_B_TOL
        and n0 == 5
        and n1 == 5
    )
    print(
        "\n(b) mean per-step k=0-4: %.4f (n=%d) vs %.2f diff %+.4f; k=76-80: %.4f (n=%d) vs %.2f diff %+.4f -> %s"
        % (
            m0,
            n0,
            TEXT_START,
            m0 - TEXT_START,
            m1,
            n1,
            TEXT_END,
            m1 - TEXT_END,
            "PASS" if b_pass else "FAIL",
        )
    )
    print(
        "    dark line: k=0 %.4f, k=4 %.4f, k=80 %.4f (info)"
        % (dark[0], dark[4], dark[80])
    )
    # (c)
    print(
        "\n(c) censored (raw <= %.4f, i.e. stroke reaches the 0.4 floor): %d point(s): %s"
        % (Y_FLOOR + floor_tol, len(cens), cens)
    )
    overall = a_pass and b_pass
    print(
        "\nSELF-CHECK (a) %s max|diff|=%.4f; (b) %s %.4f/%.4f; (c) censored=%d %s -> %s"
        % (
            "PASS" if a_pass else "FAIL",
            a_max,
            "PASS" if b_pass else "FAIL",
            m0,
            m1,
            len(cens),
            cens,
            "PASS" if overall else "FAIL",
        )
    )

    out = {
        "source_png": os.path.basename(png_path),
        "png_sha256": sha,
        "png_info": info,
        "script_sha256": hashlib.sha256(
            open(os.path.abspath(__file__), "rb").read()
        ).hexdigest(),
        "convention": "k = Miles step 0..80; value = per-step mean reward over 128 samples",
        "calibration": {
            "spines": sp,
            **cal,
            "x_refine_offset_px": dx,
            "x_refine_slope_px_per_step": rb,
            "x_k0_px": xk[0],
            "x_k80_px": xk[-1],
            "x_refine_n": len(offs),
            "x_refine_iqr_px": [q1, q3],
            "x_px_per_step": cal["x_b"],
            "legend_box": box,
            "stroke_width_light_px": wl,
            "stroke_width_dark_px": wd,
        },
        "diagnostics": {"light": ldiag, "dark": ddiag},
        "steps": steps,
        "censored_k": cens,
        "snap_diagnostic": snap_diag,
        "self_checks": {
            "a": {
                "window_candidates": cand,
                "chosen_window": chosen,
                "max_abs_diff": a_max,
                "max_abs_diff_raw_values": a_max_raw,
                "tol": CHECK_A_TOL,
                "pass": a_pass,
                "per_k": per_k_a,
                "implied_censored": implied,
            },
            "b": {
                "mean_0_4": m0,
                "n_0_4": n0,
                "mean_76_80": m1,
                "n_76_80": n1,
                "text": [TEXT_START, TEXT_END],
                "tol": CHECK_B_TOL,
                "pass": b_pass,
                "dark_k0": dark[0],
                "dark_k4": dark[4],
                "dark_k80": dark[80],
            },
            "c": {
                "censored_count": len(cens),
                "censored_k": cens,
                "floor": Y_FLOOR,
                "rule": "raw <= floor + half light stroke width (%.4f)" % floor_tol,
            },
        },
        "verdict": "PASS" if overall else "FAIL",
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote %s" % out_path)


if __name__ == "__main__":
    main()
