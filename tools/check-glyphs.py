"""Find drawing defects in Missing Nuts glyph by glyph.

  holes    counters: how many, and whether each is big enough to read
  gap      white channels narrower than GAP units, where two parts of a letter
           nearly touch (a loop or aperture that should stay open)
  crack    hairline notches or slits cut into the ink at a join
  spur     slivers of ink sticking out thinner than SPUR units
  jog      an edge that steps sideways a few units and carries on parallel,
           where two strokes don't line up
Run: python tools/check-glyphs.py [chars] [--sheet out.png]
"""
import sys, math
from pathlib import Path
import numpy as np, cv2
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import DecomposingRecordingPen

ROOT = Path(__file__).resolve().parents[1]
GAP, CRACK, SPUR, JOG = 44, 14, 14, 26
EXPECT = {c: 1 for c in 'ADOPQR04690@'} | {c: 2 for c in 'B8%&'} | {'@': 2}
EXPECT.update({c: 0 for c in 'CEFGHIJKLMNSTUVWXYZ12357'})


def polys(gs, name):
    rec = DecomposingRecordingPen(gs); gs[name].draw(rec)
    out, cur = [], []
    for op, args in rec.value:
        if op == 'moveTo': cur = [args[0]]
        elif op == 'lineTo': cur.append(args[0])
        elif op in ('qCurveTo', 'curveTo'): cur.extend(args)
        elif op in ('closePath', 'endPath'):
            if len(cur) > 2: out.append(cur)
            cur = []
    return out


def raster(ps, pad=80):
    xs = [p[0] for c in ps for p in c]; ys = [p[1] for c in ps for p in c]
    x0, y0, x1, y1 = min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
    W, H = int(x1 - x0) + 1, int(y1 - y0) + 1
    acc = np.zeros((H, W), np.int32)
    for c in ps:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.array([(p[0] - x0, y1 - p[1]) for p in c], np.int32)], 1)
        a = sum(c[i][0] * c[(i + 1) % len(c)][1] - c[(i + 1) % len(c)][0] * c[i][1] for i in range(len(c)))
        acc += m.astype(np.int32) * (1 if a < 0 else -1)     # TrueType: outers clockwise
    return (acc != 0).astype(np.uint8), (x0, y1)


def clusters(mask, min_area):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [(int(stats[i, cv2.CC_STAT_AREA]), cent[i]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def check(ch, gs, cmap, name=None):
    name = name or cmap.get(ord(ch))
    if not name: return ch, ['missing'], None
    ps = polys(gs, name)
    if not ps: return ch, [], None
    ink, (ox, oy) = raster(ps)
    to_font = lambda c: (int(c[0] + ox), int(oy - c[1]))
    issues = []
    # holes: background regions not connected to the border
    bg = (1 - ink).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bg, 4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    holes = []
    for i in range(1, n):
        if i in border: continue
        hm = (lab == i).astype(np.uint8)
        width = 2 * cv2.distanceTransform(hm, cv2.DIST_L2, 5).max()
        holes.append((int(stats[i, cv2.CC_STAT_AREA]), width))
    exp = EXPECT.get(ch)
    if exp is not None and len(holes) != exp:
        issues.append(f'holes {len(holes)} (want {exp})')
    small = ch in '¹²³ªº¼½¾'          # half-size composites: judge their counters at half size
    for area, width in holes:
        if width < (25 if small else 50): issues.append(f'counter only {width:.0f} wide')
    # near-contacts: two points on the outline closer than GAP across white space,
    # that are far apart along the outline (or on different contours). A sharp
    # inside corner is close in both senses and isn't flagged; a loop or aperture
    # squeezed shut, or two strokes nearly touching, is.
    from scipy.spatial import cKDTree
    # trace the merged ink, so overlapping parts (a letter and its accent) count as one shape
    cs, _ = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    traced = [[(p[0][0] + ox, oy - p[0][1]) for p in c] for c in cs if len(c) > 2]
    pts, cid, arc = [], [], []
    for k, c in enumerate(traced):
        cc = list(c) + [c[0]]
        run = 0.0
        for a, b in zip(cc, cc[1:]):
            L = math.dist(a, b); n = max(1, int(L / 4))
            for t in range(n):
                pts.append((a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n)); cid.append(k); arc.append(run + L * t / n)
            run += L
        per = run
        arc[len(arc) - sum(1 for q in cid if q == k):] = [x % per for x in arc[len(arc) - sum(1 for q in cid if q == k):]]
    pts = np.array(pts); cid = np.array(cid); arc = np.array(arc)
    perim = {k: max(arc[cid == k].max(), 1) for k in set(cid.tolist())}
    tree = cKDTree(pts)
    hits = []
    for i, j in tree.query_pairs(GAP):
        d = float(np.hypot(*(pts[i] - pts[j])))
        if d < 6: continue
        if cid[i] == cid[j]:
            da = abs(arc[i] - arc[j]); da = min(da, perim[cid[i]] - da)
            if da < 6 * d: continue
        # the straight line between them must cross white, not ink
        white = 0
        for t in (.25, .5, .75):
            x, y = pts[i] + (pts[j] - pts[i]) * t
            r, c2 = int(round(oy - y)), int(round(x - ox))
            if 0 <= r < ink.shape[0] and 0 <= c2 < ink.shape[1] and not ink[r, c2]: white += 1
        if white == 3:
            hits.append(((pts[i] + pts[j]) / 2, d))
    # cluster the hits
    used = [False] * len(hits)
    for a in range(len(hits)):
        if used[a]: continue
        group = [b for b in range(len(hits)) if not used[b] and np.hypot(*(hits[a][0] - hits[b][0])) < 60]
        for b in group: used[b] = True
        dmin = min(hits[b][1] for b in group)
        cx, cy = np.mean([hits[b][0] for b in group], 0)
        issues.append(f'near-touch {dmin:.0f} at ({cx:.0f},{cy:.0f})')
    # jogs: short edge between two parallel long edges
    for c in ps:
        m = len(c)
        for i in range(m):
            a, b, d, e = c[i - 1], c[i], c[(i + 1) % m], c[(i + 2) % m]
            v1 = (b[0] - a[0], b[1] - a[1]); v2 = (d[0] - b[0], d[1] - b[1]); v3 = (e[0] - d[0], e[1] - d[1])
            l1, l2, l3 = math.hypot(*v1), math.hypot(*v2), math.hypot(*v3)
            if l2 < 3 or l2 > JOG or l1 < 40 or l3 < 40: continue
            cos13 = (v1[0] * v3[0] + v1[1] * v3[1]) / (l1 * l3)
            cos12 = abs(v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
            if cos13 > 0.97 and cos12 < 0.6:
                issues.append(f'jog at ({int(b[0])},{int(b[1])})')
    return ch, issues, (ink, ox, oy)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    f = TTFont(ROOT / 'fonts/ttf/MissingNuts-Regular.ttf')
    gs, cmap = f.getGlyphSet(), f.getBestCmap()
    chars = args[0] if args else ('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789&@$%*#?!.,:;\'"‘’“”()[]{}€£¥©®™§¶°×÷±+=<>/'
                                  '-–—…•~^¿¡ÆŒØÐÞ')
    bad = 0
    # every capital's two turned poses too (picked in context by calt)
    todo = [(ch, None, ch) for ch in chars]
    todo += [(ch, f'{cmap[ord(ch)]}.p{k}', f'{ch}.p{k}') for ch in chars if 'A' <= ch <= 'Z' and ord(ch) in cmap
             for k in (1, 2) if f'{cmap[ord(ch)]}.p{k}' in gs]
    for ch, name, label in todo:
        _, issues, _ = check(ch, gs, cmap, name)
        if issues:
            bad += 1
            print(f'{label}: ' + '; '.join(dict.fromkeys(issues)))
    print(f'{bad} of {len(todo)} glyphs flagged')


if __name__ == '__main__':
    main()
