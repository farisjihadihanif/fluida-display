import math
import time
import numpy as np
from skimage.measure import find_contours
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.affinity import translate
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.cu2qu import curve_to_quadratic

# ==============================================================================
# FLUIDA DISPLAY — Organic Liquid / Melted Chrome Display Typeface
# Terinspirasi dari tipografi running text "FARIS JIHADI HANIF LUBIS"
# Dibangun secara prosedural dengan Smooth-Min SDF + Cubic/Quadratic Bezier
# ==============================================================================

UPM = 1000
ASC = 800
DESC = -200
CAP = 740
XH = 500

def eval_catmull_rom(ctrl_pts, samples_per_seg=12):
    """Evaluasi kurva spline Catmull-Rom dengan variasi radius (x, y, r)."""
    pts = np.asarray(ctrl_pts, dtype=np.float64)
    if len(pts) == 1:
        return pts
    if len(pts) == 2:
        t = np.linspace(0, 1, max(2, samples_per_seg))[:, None]
        return pts[0] * (1 - t) + pts[1] * t

    p_start = 2 * pts[0] - pts[1]
    p_end = 2 * pts[-1] - pts[-2]
    ext = np.vstack([p_start, pts, p_end])

    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        n = samples_per_seg if i < len(ext) - 3 else samples_per_seg + 1
        t = np.linspace(0, 1, n, endpoint=(i == len(ext) - 3))[:, None]
        t2 = t * t
        t3 = t2 * t
        c = 0.5 * (
            (2 * p1)
            + (-p0 + p2) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
            + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
        )
        out.append(c)
    res = np.vstack(out)
    res[:, 2] = np.clip(res[:, 2], 12.0, 120.0)
    return res

def smin_poly(a, b, k):
    """Smooth minimum polinomial kubik untuk efek leburan cair (metaball)."""
    if k <= 0.1:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * h * k * (1.0 / 6.0)

def stroke_sdf(X, Y, pts):
    """Signed Distance Field (SDF) rantai kapsul berjari-jari variabel."""
    if len(pts) == 1:
        x0, y0, r0 = pts[0]
        return np.hypot(X - x0, Y - y0) - r0

    d = np.full_like(X, 1e6, dtype=np.float64)
    for i in range(len(pts) - 1):
        x0, y0, r0 = pts[i]
        x1, y1, r1 = pts[i + 1]
        dx = x1 - x0
        dy = y1 - y0
        l2 = dx * dx + dy * dy
        if l2 < 1e-6:
            seg_d = np.hypot(X - x0, Y - y0) - max(r0, r1)
        else:
            t = np.clip(((X - x0) * dx + (Y - y0) * dy) / l2, 0.0, 1.0)
            px = x0 + t * dx
            py = y0 + t * dy
            pr = r0 + t * (r1 - r0)
            seg_d = np.hypot(X - px, Y - py) - pr
        d = np.minimum(d, seg_d)
    return d

def render_liquid_glyph(strokes, k_blend=34.0, step=4.0, pad=100.0):
    """Menghasilkan poligon kontur (eksterior + lubang counter) dari daftar goresan."""
    if not strokes:
        return []

    sampled = []
    min_x, max_x = 1e9, -1e9
    min_y, max_y = 1e9, -1e9

    for st in strokes:
        if isinstance(st, tuple) and st[0] == 'blob':
            _, cx, cy, r = st
            arr = np.array([[cx, cy, r]], dtype=np.float64)
        elif isinstance(st, tuple) and st[0] == 'loop':
            p = np.asarray(st[1], dtype=np.float64)
            ext = np.vstack([p[-1:], p, p[:2]])
            out = []
            for i in range(1, len(ext) - 2):
                p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
                t = np.linspace(0, 1, 10, endpoint=False)[:, None]
                t2, t3 = t * t, t * t * t
                c = 0.5 * ((2*p1) + (-p0+p2)*t + (2*p0-5*p1+4*p2-p3)*t2 + (-p0+3*p1-3*p2+p3)*t3)
                out.append(c)
            arr = np.vstack(out + [out[0][:1]])
            arr[:, 2] = np.clip(arr[:, 2], 12.0, 120.0)
        else:
            arr = eval_catmull_rom(st, samples_per_seg=10)
        sampled.append(arr)
        rmax = float(np.max(arr[:, 2]))
        min_x = min(min_x, float(np.min(arr[:, 0])) - rmax)
        max_x = max(max_x, float(np.max(arr[:, 0])) + rmax)
        min_y = min(min_y, float(np.min(arr[:, 1])) - rmax)
        max_y = max(max_y, float(np.max(arr[:, 1])) + rmax)

    xs = np.arange(min_x - pad, max_x + pad + step, step)
    ys = np.arange(min_y - pad, max_y + pad + step, step)
    X, Y = np.meshgrid(xs, ys)

    field = None
    for arr in sampled:
        d = stroke_sdf(X, Y, arr)
        field = d if field is None else smin_poly(field, d, k_blend)

    raw_contours = find_contours(field, 0.0)
    polys = []
    for c in raw_contours:
        if len(c) < 6:
            continue
        world_x = xs[0] + c[:, 1] * step
        world_y = ys[0] + c[:, 0] * step
        coords = list(zip(world_x, world_y))
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        p = Polygon(coords).buffer(0)
        if not p.is_empty and p.area > 350:
            p = p.simplify(3.0, preserve_topology=True)
            if isinstance(p, Polygon) and p.area > 350:
                polys.append(p)

    if not polys:
        return []
    polys.sort(key=lambda g: g.area, reverse=True)
    depths = [0] * len(polys)
    parents = [-1] * len(polys)
    for i in range(len(polys)):
        pt = polys[i].representative_point()
        for j in range(i):
            if polys[j].contains(pt):
                depths[i] += 1
                parents[i] = j

    shells = {}
    for i, p in enumerate(polys):
        if depths[i] % 2 == 0:
            shells[i] = [list(p.exterior.coords), []]
    for i, p in enumerate(polys):
        if depths[i] % 2 == 1 and parents[i] in shells:
            shells[parents[i]][1].append(list(p.exterior.coords))

    result = []
    for ext_coords, hole_list in shells.values():
        poly = Polygon(ext_coords, hole_list).buffer(0)
        if not poly.is_empty:
            if isinstance(poly, Polygon):
                result.append(orient(poly, sign=1.0))
            else:
                for g in poly.geoms:
                    if isinstance(g, Polygon) and g.area > 350:
                        result.append(orient(g, sign=1.0))
    return result

def ring_to_cubic_beziers(coords):
    """Konversi poligon tertutup menjadi segmen Kurva Cubic Bezier halus (C1)."""
    pts = np.asarray(coords[:-1], dtype=np.float64)
    keep = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - keep[-1][0], p[1] - keep[-1][1]) >= 2.5:
            keep.append(p)
    if len(keep) >= 2 and math.hypot(keep[0][0] - keep[-1][0], keep[0][1] - keep[-1][1]) < 2.5:
        keep.pop()
    pts = np.asarray(keep, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return None, []
    start = (round(pts[0][0]), round(pts[0][1]))
    segs = []
    tau = 1.0 / 6.0
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]
        c1 = p1 + (p2 - p0) * tau
        c2 = p2 - (p3 - p1) * tau
        segs.append((
            (round(c1[0]), round(c1[1])),
            (round(c2[0]), round(c2[1])),
            (round(p2[0]), round(p2[1])),
        ))
    return start, segs

def draw_polys_to_t2(polys, width):
    pen = T2CharStringPen(width, None)
    for poly in polys:
        p_ord = orient(poly, sign=1.0)
        rings = [list(p_ord.exterior.coords)] + [list(h.coords) for h in p_ord.interiors]
        for r_coords in rings:
            start, segs = ring_to_cubic_beziers(r_coords)
            if not segs:
                continue
            pen.moveTo(start)
            for c1, c2, p2 in segs:
                pen.curveTo(c1, c2, p2)
            pen.closePath()
    return pen.getCharString()

def draw_polys_to_tt(polys):
    pen = TTGlyphPen(None)
    for poly in polys:
        p_ord = orient(poly, sign=-1.0)
        rings = [list(p_ord.exterior.coords)] + [list(h.coords) for h in p_ord.interiors]
        for r_coords in rings:
            start, segs = ring_to_cubic_beziers(r_coords)
            if not segs:
                continue
            pen.moveTo(start)
            cur = start
            for c1, c2, p2 in segs:
                quad = curve_to_quadratic((cur, c1, c2, p2), max_err=1.5)
                q_int = [(int(round(x)), int(round(y))) for x, y in quad]
                pen.qCurveTo(*q_int)
                cur = p2
            pen.closePath()
    return pen.glyph()

def get_all_glyph_specs():
    """Definisi 95 karakter ASCII cetak dengan gaya cair (liquid droplet & pinched waist)."""
    S = {}
    S[' '] = ([], 0, 270)

    # ---------- HURUF KAPITAL A-Z ----------
    S['A'] = ([
        [(90, 56, 58), (112, 235, 30), (150, 525, 28), (260, 702, 42), (370, 525, 28), (408, 235, 30), (430, 56, 58)],
        [(132, 345, 28), (260, 368, 24), (388, 345, 28)],
    ], 38, 520)

    S['B'] = ([
        [(112, 58, 54), (118, 265, 30), (110, 485, 30), (118, 686, 54)],
        [(122, 688, 40), (298, 704, 44), (404, 595, 42), (355, 425, 30), (132, 405, 24)],
        [(132, 405, 24), (368, 390, 36), (432, 208, 52), (318, 46, 50), (122, 54, 46)],
    ], 30, 535)

    S['C'] = ([
        [(415, 615, 60), (332, 704, 34), (175, 645, 30), (96, 370, 34), (175, 86, 34), (338, 42, 40), (425, 138, 58)],
    ], 30, 515)

    S['D'] = ([
        [(98, 658, 56), (135, 495, 30), (125, 225, 34), (115, 56, 54)],
        [(120, 682, 38), (302, 710, 40), (428, 535, 38), (432, 225, 52), (292, 46, 52), (120, 54, 44)],
    ], 34, 540)

    S['E'] = ([
        [(116, 56, 56), (110, 270, 28), (118, 490, 28), (112, 686, 56)],
        [(120, 686, 36), (265, 702, 30), (402, 662, 58)],
        [(118, 395, 28), (248, 410, 24), (350, 388, 48)],
        [(120, 56, 38), (270, 42, 32), (412, 78, 58)],
    ], 36, 515)

    S['F'] = ([
        [(108, 56, 58), (132, 228, 30), (144, 442, 30), (118, 610, 34), (218, 706, 42), (372, 618, 64)],
        [(148, 395, 28), (270, 404, 24), (354, 378, 48)],
    ], 40, 480)

    S['G'] = ([
        [(422, 610, 60), (332, 704, 34), (170, 642, 30), (96, 370, 34), (178, 82, 36), (342, 46, 44), (432, 188, 42), (428, 348, 34), (288, 358, 46)],
    ], 30, 540)

    S['H'] = ([
        [(98, 72, 62), (148, 242, 28), (176, 425, 30), (132, 678, 62)],
        [(405, 678, 60), (362, 430, 30), (385, 238, 30), (428, 64, 62)],
        [(168, 375, 26), (270, 390, 22), (368, 375, 26)],
    ], 44, 545)

    S['I'] = ([
        [(148, 688, 46), (162, 515, 24), (150, 280, 28), (118, 62, 64)],
    ], 28, 285)

    S['J'] = ([
        [(322, 688, 50), (330, 440, 30), (316, 178, 34), (228, 48, 46), (102, 152, 64)],
    ], 34, 445)

    S['K'] = ([
        [(112, 56, 58), (120, 360, 28), (112, 684, 56)],
        [(132, 365, 26), (270, 520, 28), (408, 674, 60)],
        [(188, 415, 26), (310, 235, 30), (425, 60, 60)],
    ], 38, 530)

    S['L'] = ([
        [(178, 684, 58), (122, 480, 34), (108, 212, 34), (188, 52, 46), (342, 142, 64)],
    ], 34, 460)

    S['M'] = ([
        [(98, 56, 58), (115, 365, 28), (135, 680, 54)],
        [(148, 672, 36), (252, 455, 28), (320, 262, 42), (388, 455, 28), (492, 672, 36)],
        [(505, 680, 54), (525, 365, 28), (542, 56, 58)],
    ], 38, 645)

    S['N'] = ([
        [(112, 58, 56), (122, 380, 28), (130, 680, 54)],
        [(138, 666, 34), (272, 390, 28), (402, 72, 38)],
        [(406, 58, 56), (414, 375, 28), (410, 682, 54)],
    ], 36, 540)

    S['O'] = ([
        ('loop', [
            (268, 700, 42), (408, 595, 42), (432, 360, 36), (395, 115, 48),
            (268, 46, 48), (128, 138, 44), (104, 380, 36), (142, 618, 42)
        ]),
    ], 28, 540)

    S['P'] = ([
        [(112, 56, 58), (120, 355, 30), (114, 686, 54)],
        [(125, 686, 38), (312, 704, 44), (422, 572, 46), (355, 392, 38), (128, 382, 28)],
    ], 34, 520)

    S['Q'] = ([
        ('loop', [
            (268, 700, 42), (408, 595, 42), (432, 360, 36), (395, 115, 48),
            (268, 46, 48), (128, 138, 44), (104, 380, 36), (142, 618, 42)
        ]),
        [(305, 200, 28), (408, 82, 32), (485, -32, 52)],
    ], 34, 565)

    S['R'] = ([
        [(112, 56, 58), (120, 355, 30), (114, 686, 54)],
        [(125, 686, 38), (312, 704, 44), (412, 572, 44), (342, 402, 34), (128, 390, 28)],
        [(220, 392, 28), (332, 240, 30), (425, 58, 62)],
    ], 36, 525)

    S['S'] = ([
        [(405, 602, 62), (312, 698, 36), (148, 642, 34), (128, 495, 34), (270, 360, 32), (415, 222, 42), (362, 62, 46), (198, 52, 44), (102, 160, 62)],
    ], 28, 525)

    S['T'] = ([
        [(78, 652, 58), (265, 702, 36), (452, 652, 58)],
        [(265, 692, 38), (256, 400, 28), (268, 58, 62)],
    ], 42, 530)

    S['U'] = ([
        [(138, 682, 56), (106, 435, 34), (128, 132, 44), (272, 48, 50), (405, 138, 44), (428, 430, 34), (402, 682, 56)],
    ], 32, 545)

    S['V'] = ([
        [(98, 680, 58), (178, 370, 28), (265, 56, 46), (352, 370, 28), (432, 680, 58)],
    ], 36, 530)

    S['W'] = ([
        [(88, 680, 56), (146, 360, 28), (202, 60, 44), (274, 355, 28), (332, 538, 40), (390, 355, 28), (462, 60, 44), (518, 360, 28), (576, 680, 56)],
    ], 34, 665)

    S['X'] = ([
        [(102, 678, 58), (265, 370, 28), (428, 60, 60)],
        [(428, 678, 58), (265, 370, 28), (102, 60, 60)],
    ], 42, 530)

    S['Y'] = ([
        [(98, 680, 58), (180, 492, 28), (265, 342, 34)],
        [(432, 680, 58), (350, 492, 28), (265, 342, 34)],
        [(265, 352, 30), (258, 195, 28), (265, 56, 62)],
    ], 42, 530)

    S['Z'] = ([
        [(98, 666, 56), (265, 700, 34), (418, 682, 44)],
        [(414, 678, 36), (265, 375, 28), (112, 60, 38)],
        [(108, 60, 44), (265, 46, 36), (428, 78, 58)],
    ], 36, 530)

    # ---------- HURUF KECIL a-z ----------
    S['a'] = ([
        [(112, 424, 48), (242, 476, 32), (366, 402, 34), (368, 195, 30), (380, 52, 52)],
        [(360, 275, 26), (218, 298, 28), (98, 196, 40), (168, 46, 42), (358, 98, 34)],
    ], 28, 475)

    S['b'] = ([
        [(112, 690, 54), (120, 415, 28), (112, 56, 48)],
        [(124, 415, 28), (272, 478, 36), (396, 345, 40), (386, 130, 44), (252, 46, 42), (124, 88, 34)],
    ], 28, 495)

    S['c'] = ([
        [(382, 408, 52), (272, 476, 32), (135, 414, 32), (98, 255, 34), (148, 84, 34), (282, 44, 38), (388, 118, 52)],
    ], 28, 475)

    S['d'] = ([
        [(376, 690, 54), (368, 415, 28), (376, 56, 50)],
        [(364, 415, 28), (216, 478, 36), (96, 345, 40), (106, 130, 44), (238, 46, 42), (364, 88, 34)],
    ], 28, 495)

    S['e'] = ([
        [(120, 278, 26), (272, 285, 26), (388, 298, 34), (356, 438, 36), (232, 476, 34), (114, 395, 32), (98, 225, 34), (158, 72, 36), (292, 44, 42), (385, 114, 50)],
    ], 24, 485)

    S['f'] = ([
        [(325, 662, 54), (225, 704, 34), (158, 608, 30), (154, 340, 28), (146, 54, 56)],
        [(75, 440, 42), (202, 452, 28), (318, 436, 46)],
    ], 34, 405)

    S['g'] = ([
        ('loop', [
            (238, 476, 34), (362, 395, 34), (366, 245, 32), (344, 96, 36),
            (232, 50, 36), (118, 122, 36), (102, 275, 34), (130, 415, 34)
        ]),
        [(370, 445, 42), (366, 185, 28), (355, -55, 34), (250, -162, 42), (115, -108, 54)],
    ], 26, 490)

    S['h'] = ([
        [(112, 690, 54), (120, 390, 28), (112, 54, 56)],
        [(128, 385, 28), (262, 476, 36), (378, 380, 34), (378, 215, 28), (386, 54, 56)],
    ], 32, 500)

    S['i'] = ([
        [(138, 452, 42), (146, 250, 26), (132, 56, 56)],
        ('blob', 142, 632, 58),
    ], 24, 280)

    S['j'] = ([
        [(245, 452, 42), (252, 210, 28), (238, -55, 34), (170, -162, 42), (82, -102, 56)],
        ('blob', 248, 632, 58),
    ], 24, 350)

    S['k'] = ([
        [(112, 690, 54), (120, 370, 28), (112, 54, 56)],
        [(132, 235, 26), (252, 355, 26), (368, 452, 52)],
        [(188, 280, 26), (290, 165, 28), (382, 54, 56)],
    ], 34, 480)

    S['l'] = ([
        [(138, 690, 48), (150, 385, 26), (128, 58, 58)],
    ], 26, 280)

    S['m'] = ([
        [(102, 452, 46), (110, 245, 26), (100, 54, 54)],
        [(114, 385, 26), (225, 475, 34), (324, 385, 30), (324, 225, 26), (324, 54, 50)],
        [(336, 385, 26), (448, 475, 34), (546, 385, 30), (546, 225, 26), (554, 54, 54)],
    ], 28, 650)

    S['n'] = ([
        [(112, 452, 46), (120, 245, 28), (110, 54, 56)],
        [(128, 385, 28), (262, 476, 36), (378, 380, 34), (378, 215, 28), (386, 54, 56)],
    ], 32, 500)

    S['o'] = ([
        ('loop', [
            (245, 476, 36), (368, 398, 36), (390, 255, 34), (362, 102, 42),
            (245, 46, 42), (125, 110, 40), (102, 260, 34), (130, 404, 36)
        ]),
    ], 26, 495)

    S['p'] = ([
        [(112, 452, 46), (120, 175, 28), (110, -152, 56)],
        [(124, 415, 28), (272, 478, 36), (396, 345, 40), (386, 130, 44), (252, 46, 42), (124, 88, 34)],
    ], 28, 495)

    S['q'] = ([
        [(376, 452, 46), (368, 175, 28), (378, -152, 56)],
        [(364, 415, 28), (216, 478, 36), (96, 345, 40), (106, 130, 44), (238, 46, 42), (364, 88, 34)],
    ], 28, 495)

    S['r'] = ([
        [(116, 452, 46), (124, 245, 28), (114, 54, 56)],
        [(128, 375, 28), (228, 472, 36), (338, 424, 56)],
    ], 32, 420)

    S['s'] = ([
        [(362, 408, 52), (272, 474, 32), (135, 430, 32), (124, 330, 28), (252, 255, 28), (376, 176, 38), (336, 62, 42), (190, 46, 40), (102, 122, 52)],
    ], 24, 475)

    S['t'] = ([
        [(166, 622, 50), (162, 355, 28), (172, 110, 34), (252, 48, 38), (344, 92, 52)],
        [(78, 446, 42), (202, 456, 28), (324, 440, 44)],
    ], 34, 425)

    S['u'] = ([
        [(116, 452, 50), (108, 240, 28), (135, 94, 40), (248, 46, 42), (360, 118, 34)],
        [(376, 452, 50), (370, 245, 28), (380, 54, 54)],
    ], 32, 500)

    S['v'] = ([
        [(98, 454, 52), (172, 245, 28), (242, 54, 42), (312, 245, 28), (386, 454, 52)],
    ], 32, 485)

    S['w'] = ([
        [(88, 454, 50), (138, 240, 26), (188, 56, 40), (250, 245, 26), (305, 368, 34), (360, 245, 26), (422, 56, 40), (472, 240, 26), (522, 454, 50)],
    ], 28, 610)

    S['x'] = ([
        [(100, 452, 52), (242, 250, 26), (384, 54, 54)],
        [(384, 452, 52), (242, 250, 26), (100, 54, 54)],
    ], 36, 485)

    S['y'] = ([
        [(98, 454, 52), (166, 255, 28), (242, 68, 36)],
        [(386, 454, 52), (312, 235, 28), (224, 28, 32), (146, -146, 56)],
    ], 34, 485)

    S['z'] = ([
        [(102, 440, 50), (242, 466, 32), (374, 454, 38)],
        [(370, 450, 32), (242, 255, 26), (114, 58, 34)],
        [(110, 58, 38), (242, 44, 34), (380, 70, 52)],
    ], 32, 485)

    # ---------- ANGKA 0-9 ----------
    S['0'] = ([
        ('loop', [
            (262, 700, 40), (394, 598, 38), (418, 365, 34), (384, 118, 44),
            (262, 46, 44), (135, 130, 42), (106, 375, 34), (142, 612, 38)
        ]),
        ('blob', 262, 372, 52),
    ], 20, 530)

    S['1'] = ([
        [(135, 572, 48), (225, 650, 30), (282, 690, 46)],
        [(282, 685, 40), (290, 375, 28), (282, 60, 44)],
        [(135, 56, 50), (282, 46, 36), (425, 60, 50)],
    ], 34, 530)

    S['2'] = ([
        [(112, 588, 56), (232, 702, 36), (390, 638, 42), (404, 482, 38), (272, 295, 30), (120, 68, 42)],
        [(120, 62, 44), (272, 46, 36), (428, 80, 58)],
    ], 34, 530)

    S['3'] = ([
        [(118, 608, 54), (252, 702, 36), (398, 618, 42), (365, 452, 34), (210, 405, 34)],
        [(210, 405, 32), (376, 375, 38), (424, 195, 48), (292, 46, 46), (112, 124, 58)],
    ], 30, 530)

    S['4'] = ([
        [(342, 688, 52), (346, 365, 30), (342, 54, 58)],
        [(334, 678, 38), (210, 460, 30), (92, 255, 42)],
        [(96, 255, 38), (272, 264, 28), (438, 252, 50)],
    ], 34, 530)

    S['5'] = ([
        [(408, 674, 54), (262, 700, 34), (126, 684, 42)],
        [(126, 680, 36), (118, 525, 28), (118, 392, 36)],
        [(124, 395, 32), (282, 438, 36), (420, 325, 44), (392, 120, 48), (252, 46, 46), (105, 118, 58)],
    ], 30, 530)

    S['6'] = ([
        [(390, 650, 56), (252, 702, 34), (124, 545, 30), (106, 245, 38), (224, 46, 46), (398, 130, 46), (404, 322, 40), (255, 415, 36), (120, 325, 30)],
    ], 26, 530)

    S['7'] = ([
        [(98, 662, 58), (262, 702, 34), (420, 682, 46)],
        [(414, 678, 38), (312, 385, 30), (208, 58, 60)],
    ], 36, 530)

    S['8'] = ([
        ('loop', [
            (262, 702, 38), (378, 626, 38), (376, 495, 32), (262, 405, 30),
            (148, 495, 32), (146, 626, 38)
        ]),
        ('loop', [
            (262, 405, 30), (404, 315, 42), (414, 145, 46), (262, 46, 46),
            (110, 145, 46), (120, 315, 42)
        ]),
    ], 26, 530)

    S['9'] = ([
        [(134, 90, 56), (272, 44, 34), (398, 198, 30), (418, 498, 38), (300, 700, 44), (124, 614, 44), (120, 424, 40), (268, 330, 36), (402, 420, 30)],
    ], 26, 530)

    # ---------- SIMBOL & TANDA BACA (32 Karakter ASCII) ----------
    S['!'] = ([
        [(142, 686, 56), (148, 440, 28), (142, 225, 36)],
        ('blob', 142, 66, 60),
    ], 24, 285)

    S['"'] = ([
        [(106, 690, 46), (98, 530, 28)],
        [(242, 690, 46), (234, 530, 28)],
    ], 22, 350)

    S['#'] = ([
        [(178, 660, 44), (156, 365, 26), (134, 68, 44)],
        [(392, 660, 44), (370, 365, 26), (348, 68, 44)],
        [(74, 475, 42), (274, 490, 26), (474, 475, 42)],
        [(52, 245, 42), (252, 260, 26), (452, 245, 42)],
    ], 28, 540)

    S['$'] = ([
        [(400, 574, 52), (302, 660, 34), (148, 610, 30), (130, 478, 30), (262, 365, 28), (404, 252, 36), (366, 108, 40), (210, 82, 38), (108, 178, 52)],
        [(262, 742, 38), (262, 370, 22), (262, -25, 40)],
    ], 24, 525)

    S['%'] = ([
        [(120, 54, 46), (305, 372, 28), (490, 690, 46)],
        ('loop', [(158, 678, 30), (242, 610, 30), (232, 495, 32), (148, 465, 32), (76, 535, 30), (84, 645, 30)]),
        ('loop', [(452, 275, 30), (536, 205, 30), (526, 92, 32), (442, 62, 32), (370, 132, 30), (378, 242, 30)]),
    ], 22, 615)

    S['&'] = ([
        [(448, 76, 54), (314, 228, 28), (172, 455, 30), (158, 625, 36), (272, 698, 36), (368, 608, 36), (272, 435, 28), (108, 265, 38), (140, 78, 46), (296, 50, 44), (440, 255, 46)],
    ], 26, 545)

    S["'"] = ([
        [(122, 690, 48), (110, 525, 28)],
    ], 22, 245)

    S['('] = ([
        [(255, 735, 46), (150, 555, 30), (114, 320, 30), (150, 85, 30), (255, -95, 46)],
    ], 24, 330)

    S[')'] = ([
        [(75, 735, 46), (180, 555, 30), (216, 320, 30), (180, 85, 30), (75, -95, 46)],
    ], 24, 330)

    cx, cy, rad = 235, 535, 142
    S['*'] = ([
        [(cx, cy + rad, 42), (cx, cy, 24), (cx, cy - rad, 42)],
        [(cx - rad*0.87, cy + rad*0.5, 42), (cx, cy, 24), (cx + rad*0.87, cy - rad*0.5, 42)],
        [(cx - rad*0.87, cy - rad*0.5, 42), (cx, cy, 24), (cx + rad*0.87, cy + rad*0.5, 42)],
    ], 32, 470)

    S['+'] = ([
        [(85, 345, 46), (255, 345, 28), (425, 345, 46)],
        [(255, 515, 46), (255, 345, 28), (255, 175, 46)],
    ], 36, 510)

    S[','] = ([
        [(150, 76, 56), (136, -25, 32), (86, -112, 28)],
    ], 22, 275)

    S['-'] = ([
        [(85, 345, 46), (215, 358, 28), (345, 345, 46)],
    ], 28, 430)

    S['.'] = ([
        ('blob', 142, 66, 60),
    ], 22, 285)

    S['/'] = ([
        [(94, -80, 48), (215, 320, 28), (336, 720, 48)],
    ], 26, 430)

    S[':'] = ([
        ('blob', 142, 435, 56),
        ('blob', 142, 66, 60),
    ], 22, 285)

    S[';'] = ([
        ('blob', 148, 435, 56),
        [(150, 76, 56), (136, -25, 32), (86, -112, 28)],
    ], 22, 285)

    S['<'] = ([
        [(410, 515, 48), (255, 425, 28), (98, 345, 38), (255, 265, 28), (410, 175, 48)],
    ], 30, 510)

    S['='] = ([
        [(85, 438, 44), (255, 450, 28), (425, 438, 44)],
        [(85, 252, 44), (255, 264, 28), (425, 252, 44)],
    ], 26, 510)

    S['>'] = ([
        [(100, 515, 48), (255, 425, 28), (412, 345, 38), (255, 265, 28), (100, 175, 48)],
    ], 30, 510)

    S['?'] = ([
        [(105, 584, 54), (225, 702, 36), (380, 632, 44), (380, 486, 38), (252, 365, 30), (242, 225, 38)],
        ('blob', 242, 66, 60),
    ], 28, 490)

    S['@'] = ([
        [(515, 84, 48), (348, -32, 34), (150, 68, 32), (90, 345, 32), (174, 635, 32), (378, 702, 34), (562, 555, 34), (572, 275, 32), (468, 165, 32), (432, 275, 28)],
        ('loop', [
            (328, 485, 28), (426, 420, 28), (426, 265, 28), (328, 185, 30),
            (224, 245, 30), (224, 415, 30)
        ]),
    ], 22, 670)

    S['['] = ([
        [(278, 732, 44), (138, 732, 38), (130, 320, 28), (138, -92, 38), (278, -92, 44)],
    ], 30, 350)

    S['\\'] = ([
        [(94, 720, 48), (215, 320, 28), (336, -80, 48)],
    ], 26, 430)

    S[']'] = ([
        [(72, 732, 44), (212, 732, 38), (220, 320, 28), (212, -92, 38), (72, -92, 44)],
    ], 30, 350)

    S['^'] = ([
        [(95, 472, 48), (245, 700, 42), (395, 472, 48)],
    ], 32, 490)

    S['_'] = ([
        [(55, -112, 44), (255, -100, 28), (455, -112, 44)],
    ], 26, 510)

    S['`'] = ([
        [(105, 698, 48), (200, 560, 28)],
    ], 22, 295)

    S['{'] = ([
        [(288, 732, 44), (176, 665, 32), (170, 445, 28), (84, 320, 38), (170, 195, 28), (176, -25, 32), (288, -92, 44)],
    ], 28, 360)

    S['|'] = ([
        [(142, 745, 46), (150, 320, 26), (142, -105, 46)],
    ], 26, 285)

    S['}'] = ([
        [(72, 732, 44), (184, 665, 32), (190, 445, 28), (276, 320, 38), (190, 195, 28), (184, -25, 32), (72, -92, 44)],
    ], 28, 360)

    S['~'] = ([
        [(68, 335, 46), (174, 430, 30), (336, 280, 30), (442, 375, 46)],
    ], 28, 510)

    return S

def build_fonts(otf_path="FluidaDisplay-Regular.otf", ttf_path="FluidaDisplay-Regular.ttf"):
    t0 = time.time()
    specs = get_all_glyph_specs()
    name_map = {
        ' ': 'space', '!': 'exclam', '"': 'quotedbl', '#': 'numbersign',
        '$': 'dollar', '%': 'percent', '&': 'ampersand', "'": 'quotesingle',
        '(': 'parenleft', ')': 'parenright', '*': 'asterisk', '+': 'plus',
        ',': 'comma', '-': 'hyphen', '.': 'period', '/': 'slash',
        ':': 'colon', ';': 'semicolon', '<': 'less', '=': 'equal',
        '>': 'greater', '?': 'question', '@': 'at', '[': 'bracketleft',
        '\\': 'backslash', ']': 'bracketright', '^': 'asciicircum',
        '_': 'underscore', '`': 'grave', '{': 'braceleft', '|': 'bar',
        '}': 'braceright', '~': 'asciitilde',
        '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
        '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine',
    }
    gname = lambda ch: name_map.get(ch, ch)
    glyph_order = ['.notdef'] + [gname(ch) for ch in specs.keys()]
    cmap = {ord(ch): gname(ch) for ch in specs.keys()}

    polys_map = {}
    metrics = {}

    notdef_strokes = [('loop', [(90, 690, 30), (390, 690, 30), (390, 50, 30), (90, 50, 30)])]
    polys_map['.notdef'] = render_liquid_glyph(notdef_strokes, k_blend=20, step=5.0)
    metrics['.notdef'] = (480, 60)

    for ch, (strokes, kb, width) in specs.items():
        gn = gname(ch)
        w = int(round(width))
        if not strokes:
            polys_map[gn] = []
            metrics[gn] = (w, 0)
            continue
        polys = render_liquid_glyph(strokes, k_blend=kb, step=4.0)
        if polys:
            minx = min(p.bounds[0] for p in polys)
            maxx = max(p.bounds[2] for p in polys)
            gw = maxx - minx
            target_w = max(w, int(round(gw + 76)))
            shift_x = (target_w - gw) / 2.0 - minx
            polys = [translate(p, xoff=shift_x, yoff=0.0) for p in polys]
            lsb = int(round(min(p.bounds[0] for p in polys)))
            metrics[gn] = (target_w, lsb)
        else:
            metrics[gn] = (w, 0)
        polys_map[gn] = polys

    name_table = {
        "familyName": "Fluida Display",
        "styleName": "Regular",
        "uniqueFontIdentifier": "1.000;FLDA;FluidaDisplay-Regular",
        "fullName": "Fluida Display Regular",
        "version": "Version 1.000",
        "psName": "FluidaDisplay-Regular",
        "designer": "Faris Jihadi Hanif Lubis",
        "description": "Organic liquid display typeface inspired by the blue liquid-chrome running text on Section 1 of Faris Jihadi Hanif Lubis portfolio website.",
    }

    # 1. OpenType (.otf) — CFF Cubic Bezier
    fb_otf = FontBuilder(UPM, isTTF=False)
    fb_otf.setupGlyphOrder(glyph_order)
    fb_otf.setupCharacterMap(cmap)
    charstrings = {gn: draw_polys_to_t2(polys_map[gn], metrics[gn][0]) for gn in glyph_order}
    fb_otf.setupCFF(
        psName="FluidaDisplay-Regular",
        fontInfo={
            "FamilyName": "Fluida Display",
            "FullName": "Fluida Display Regular",
            "Weight": "Regular",
            "ItalicAngle": 0,
            "UnderlinePosition": -100,
            "UnderlineThickness": 50,
        },
        charStringsDict=charstrings,
        privateDict={"defaultWidthX": 0, "nominalWidthX": 0},
    )
    fb_otf.setupHorizontalMetrics(metrics)
    fb_otf.setupHorizontalHeader(ascent=ASC, descent=DESC)
    fb_otf.setupNameTable(name_table)
    fb_otf.setupOS2(
        sTypoAscender=ASC, sTypoDescender=DESC, sTypoLineGap=100,
        usWinAscent=ASC + 60, usWinDescent=abs(DESC) + 40,
        sxHeight=XH, sCapHeight=CAP, usWeightClass=400,
    )
    fb_otf.setupPost()
    fb_otf.save(otf_path)

    # 2. TrueType (.ttf) — Quadratic Bezier
    fb_ttf = FontBuilder(UPM, isTTF=True)
    fb_ttf.setupGlyphOrder(glyph_order)
    fb_ttf.setupCharacterMap(cmap)
    tt_glyphs = {gn: draw_polys_to_tt(polys_map[gn]) for gn in glyph_order}
    fb_ttf.setupGlyf(tt_glyphs)
    fb_ttf.setupHorizontalMetrics(metrics)
    fb_ttf.setupHorizontalHeader(ascent=ASC, descent=DESC)
    fb_ttf.setupNameTable(name_table)
    fb_ttf.setupOS2(
        sTypoAscender=ASC, sTypoDescender=DESC, sTypoLineGap=100,
        usWinAscent=ASC + 60, usWinDescent=abs(DESC) + 40,
        sxHeight=XH, sCapHeight=CAP, usWeightClass=400,
    )
    fb_ttf.setupPost()
    fb_ttf.save(ttf_path)

    print(f"Berhasil membuat {otf_path} & {ttf_path} ({len(glyph_order)} glyph) dalam {time.time()-t0:.1f} detik!")

if __name__ == "__main__":
    build_fonts()
