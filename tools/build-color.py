"""Build Missing Nuts Color from the plain font.

Every glyph gets a second layer behind it: the letter grown by a thick outline
and pulled straight down into a drop shadow. The color font draws that back
layer in near-black and the letter itself in white (COLR/CPAL), so typed text
comes out as white letters with a black outline and a black drop shadow, with
no styling in the app. Extra palettes swap the colors.
"""
from pathlib import Path
import math
import numpy as np, cv2
from skimage.measure import find_contours
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.colorLib.builder import buildCOLR, buildCPAL

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'fonts/ttf/MissingNuts-Regular.ttf'
FAMILY, PS = 'Missing Nuts Color', 'MissingNutsColor-Regular'
OUTLINE = 52        # units of black around each letter
DROP = 196          # how far the black extrudes straight down
PX = 1.0            # raster pixels per unit
HULL = 150          # outline dips narrower than about twice this fill in smoothly
POCKET = 360        # pockets under an overhang up to this wide fill solid
ROOF = 800          # ...when the overhang is no more than this far above

# (face, back) colors as RGBA 0..1. Palette 0 is the default look.
PALETTES = [
    [(1, 1, 1, 1), (0.05, 0.05, 0.06, 1)],           # white on black
    [(1.0, 0.84, 0.16, 1), (0.05, 0.05, 0.06, 1)],   # yellow on black
    [(0.05, 0.05, 0.06, 1), (1, 1, 1, 1)],           # black on white
]


def flatten(rec, step=4.0):
    polys, cur, at = [], [], None
    for op, args in rec.value:
        if op == 'moveTo':
            if cur: polys.append(cur)
            at = args[0]; cur = [at]
        elif op == 'lineTo':
            at = args[0]; cur.append(at)
        elif op == 'qCurveTo':
            pts = [at] + list(args)
            # TrueType implied on-curve points between consecutive off-curves
            offs, end = pts[1:-1], pts[-1]
            segs = []
            p0 = at
            for i, c in enumerate(offs):
                p1 = end if i == len(offs) - 1 else ((c[0] + offs[i + 1][0]) / 2, (c[1] + offs[i + 1][1]) / 2)
                segs.append((p0, c, p1)); p0 = p1
            for a, c, b in segs:
                n = max(2, int(math.dist(a, b) / step))
                for k in range(1, n + 1):
                    t = k / n
                    cur.append(((1 - t) ** 2 * a[0] + 2 * (1 - t) * t * c[0] + t * t * b[0],
                                (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * c[1] + t * t * b[1]))
            at = end
        elif op == 'curveTo':
            c1, c2, e = args
            n = max(3, int((math.dist(at, c1) + math.dist(c1, c2) + math.dist(c2, e)) / step))
            for k in range(1, n + 1):
                t = k / n; u = 1 - t
                cur.append((u ** 3 * at[0] + 3 * u * u * t * c1[0] + 3 * u * t * t * c2[0] + t ** 3 * e[0],
                            u ** 3 * at[1] + 3 * u * u * t * c1[1] + 3 * u * t * t * c2[1] + t ** 3 * e[1]))
            at = e
        elif op in ('closePath', 'endPath'):
            if cur: polys.append(cur)
            cur = []
    if cur: polys.append(cur)
    return polys


def close_round(mask, r):
    """Morphological closing by a disk of radius r pixels, exact and fast at any
    radius (two distance transforms). Outside the image counts as empty, so a
    shape cut off at the edge is not closed against the edge."""
    p = int(math.ceil(r)) + 2
    m = cv2.copyMakeBorder((mask > 0).astype(np.uint8), p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    grown = cv2.distanceTransform(1 - m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= r
    shrunk = cv2.distanceTransform(grown.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > r
    return (shrunk | (m > 0))[p:-p, p:-p].astype(np.uint8)


def fill_pockets(mask, wmax, hup):
    """Fill blue pockets that have black above them (within hup pixels) and walls
    on both sides (a gap no wider than wmax): the space under T's arms, between
    A's feet, under a T arm reaching over the next letter. The shadow pours down
    and pools there instead of leaving an arch. Valleys open to the sky (L's
    corner, the top of a U or V) have no roof and stay open. Row 0 is the top."""
    m = mask > 0
    H, W = m.shape
    xs = np.arange(W)[None, :]
    left = np.maximum.accumulate(np.where(m, xs, -10 ** 7), axis=1)
    right = np.minimum.accumulate(np.where(m, xs, 10 ** 7)[:, ::-1], axis=1)[:, ::-1]
    ys = np.arange(H)[:, None]
    roof = np.maximum.accumulate(np.where(m, ys, -10 ** 7), axis=0)
    pocket = ~m & (right - left <= wmax) & (ys - roof <= hup)
    return (m | pocket).astype(np.uint8)


def area(p):
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(p, p[1:] + p[:1])) / 2


def back_layer(polys):
    xs = [x for p in polys for x, _ in p]; ys = [y for p in polys for _, y in p]
    pad = OUTLINE + 8 + 80       # room for the outline and the rounding step
    x0, x1 = min(xs) - pad, max(xs) + pad
    y0, y1 = min(ys) - pad - DROP, max(ys) + pad
    W, H = int((x1 - x0) * PX) + 2, int((y1 - y0) * PX) + 2
    img = np.zeros((H, W), np.uint8)
    cv2.fillPoly(img, [np.round(np.array([((x - x0) * PX, (y1 - y) * PX) for x, y in p]) * 16).astype(np.int32) for p in polys],
                 255, cv2.LINE_AA, shift=4)
    r = int(round(OUTLINE * PX))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    grown = cv2.dilate(img, k)
    d = int(DROP * PX)
    spread = int(round(14 * PX))
    # sweep straight down, a touch wider than the letter, so neighbours' shadows overlap into one shape
    back = cv2.dilate(grown, np.ones((d + 1, 2 * spread + 1), np.uint8), anchor=(spread, d))
    # Round the outline over with a big rolling ball: notches and dips (the 3's
    # mouth, the M's top, the dent under A's feet) fill into one smooth sweep,
    # the way a hand-cut sticker outline runs, instead of leaving small bites.
    back = np.maximum(back, close_round(fill_pockets(back > 127, POCKET * PX, ROOF * PX), HULL * PX) * 255)
    # fill every enclosed hole: counters read solid black behind the white letter,
    # with no specks of background showing through
    flood = (back > 127).astype(np.uint8) * 255
    mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8)
    outside = flood.copy()
    cv2.floodFill(outside, mask, (0, 0), 255)
    back = np.maximum(back, 255 - outside)
    field = cv2.GaussianBlur(back.astype(np.float32) / 255, (0, 0), 1.2 * PX)
    out = []
    for c in find_contours(field, .5):
        xy = np.stack([x0 + c[:, 1] / PX, y1 - c[:, 0] / PX], 1)[:-1]
        if len(xy) < 8: continue
        simp = cv2.approxPolyDP(xy.astype(np.float32).reshape(-1, 1, 2), .8, True).reshape(-1, 2)
        poly = [(int(round(a)), int(round(b))) for a, b in simp]
        poly = [p for i, p in enumerate(poly) if p != poly[i - 1]]
        if len(poly) >= 3 and abs(area(poly)) > 40: out.append(poly)
    # outer contours clockwise, holes counter-clockwise (TrueType)
    fixed = []
    for i, c in enumerate(out):
        inside = sum(1 for j, o in enumerate(out) if j != i and
                     cv2.pointPolygonTest(np.array(o, np.float32), (float(c[0][0]), float(c[0][1])), False) > 0)
        cwise = area(c) < 0
        if (inside % 2 == 0) != cwise: c = c[::-1]
        fixed.append(c)
    return fixed


def main():
    f = TTFont(SRC)
    gs = f.getGlyphSet()
    order = list(f.getGlyphOrder())   # copy: adding glyphs to glyf appends to the live order
    glyf, hmtx = f['glyf'], f['hmtx']
    layers = {}
    new_order = list(order)
    for name in order:
        rec = DecomposingRecordingPen(gs)
        gs[name].draw(rec)
        polys = flatten(rec)
        if not polys or name == '.notdef':
            continue
        back = back_layer(polys)
        pen = TTGlyphPen(None)
        for c in back:
            pen.moveTo(c[0])
            for p in c[1:]: pen.lineTo(p)
            pen.closePath()
        bname = name + '.back'
        glyf[bname] = pen.glyph()
        glyf[bname].recalcBounds(glyf)
        hmtx[bname] = (hmtx[name][0], glyf[bname].xMin)
        new_order.append(bname)
        layers[name] = [(bname, 1), (name, 0)]
    f.setGlyphOrder(new_order)
    f['maxp'].numGlyphs = len(new_order)
    f['COLR'] = buildCOLR(layers, version=0)
    f['CPAL'] = buildCPAL(PALETTES)
    # Taller line box: the drop shadow hangs below the baseline.
    f['hhea'].descent = -(260 + DROP)
    f['OS/2'].sTypoDescender = -(260 + DROP)
    f['OS/2'].usWinDescent = 260 + DROP
    name = f['name']
    for rec in list(name.names):
        if rec.nameID in (1, 16): rec.string = FAMILY
        elif rec.nameID == 4: rec.string = FAMILY + ' Regular'
        elif rec.nameID == 6: rec.string = PS
        elif rec.nameID == 3: rec.string = rec.toUnicode().replace('MissingNuts-Regular', PS)
    out = ROOT / 'fonts/ttf' / f'{PS}.ttf'
    f.recalcTimestamp = False
    f.save(out)
    w = TTFont(out); w.recalcTimestamp = False; w.flavor = 'woff2'
    w.save(ROOT / 'fonts/woff2' / f'{PS}.woff2')
    print(f'{FAMILY}: {len(layers)} color glyphs, {len(new_order)} glyphs -> {out.name}')


if __name__ == '__main__':
    main()
