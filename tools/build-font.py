"""Build Missing Nuts from the pen skeletons in tools/skeletons.py.

Each glyph's centerlines are stamped with a rounded-square nib, tilted and bounced a
little per letter, nudged by a gentle fixed-seed wobble field, softened into round
corners, and traced back to TrueType outlines. Every capital is also drawn in two
more poses, and a calt rule picks each capital's pose from the glyph before it, so
neighbours fit together and a letter turns differently from word to word. Builds are
reproducible: seeds come from glyph names and font timestamps are fixed.
"""
from pathlib import Path
import json, math, sys, unicodedata, zlib
import numpy as np, cv2
from skimage.measure import find_contours
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.ttLib import TTFont

sys.path.insert(0, str(Path(__file__).parent))
from skeletons import CAPS, DIGITS, PUNCT, ACCENTS, EXTRA, st  # noqa: E402
UNICASE = {}

ROOT = Path(__file__).resolve().parents[1]
FAMILY, PS, VERSION = 'Missing Nuts', 'MissingNuts-Regular', '1.000'
CAP, RX, RY, NIB_EXP, ROUND_EXP = 700, 118, 100, 10.0, 2.3
# Wobble: (wavelength sigma in units, amplitude in units) layers, then the softening blur.
WOBBLE = [(320, 4)]              # a whisper of hand-cut irregularity; edges stay straight
BLEND = 45                       # units over which the nib turns from square to round
NOCLIP = set('QØ')               # letters that reach past the baseline or cap height on purpose
SOFTEN = 1.0                     # takes the sharpness off every corner
SLANT = 0.0
TILT = 8.0          # each letter turns by up to +/-4 degrees
BOUNCE = 34         # and sits up to +/-17 units off the baseline
# Hand-set turn (degrees, + is anticlockwise) and lift for a few letters. Everything
# else comes from the glyph-name seed.
POSE = {'uni0045': (3.0, -18), 'uni004C': (-2.5, 14), 'uni0057': (0.5, 4), 'uni0041': (-3.0, -2)}
# Every capital also comes in two more poses: turned TURN degrees either way from its
# own (folded back the other way past TURN_MAX, and never past it) and lifted a little. A calt rule picks
# one for each letter from the letter before it (see "turns in context" below).
POSED = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
TURN, TURN_MAX, LIFT = 3.0, 4.0, 14
EVEN_CAP = 200      # gaps wider than this count as open space when judging a pair's fit
REPEAT = 25         # a doubled letter (LL, MM) never repeats the pose of the one before it
NOISE = 3.0         # where poses fit about the same, a fixed per-pair pick keeps them varied
AFTER = '.,!?\'"‘’“”:;-&()/%$@#*'   # besides letters and figures, a pose is picked after these
GRAVITY = 0.0
FLARE_GAIN = 0.0
PX = 2.0            # raster pixels per font unit while shaping
FLARE = 55          # how far a terminal swell reaches along the stroke, in units
SPACE, TAB = 250, 800
MIN_SB = 30         # half of the 60-unit gap the 52-unit outline needs
KERN_STRENGTH = .4

# ---------------------------------------------------------------- skeleton sampling

def polylines(svg, step=5.0):
    rec = RecordingPen(); parse_path(svg, rec)
    lines, cur, at, start = [], None, None, None
    def flush():
        if cur and len(cur) > 1: lines.append(cur)
    for op, args in rec.value:
        if op == 'moveTo':
            flush(); at = start = args[0]; cur = [(*at, 0)]
        elif op == 'lineTo':
            e = args[0]; n = max(1, math.ceil(math.dist(at, e) / step))
            cur += [(at[0] + (e[0] - at[0]) * i / n, at[1] + (e[1] - at[1]) * i / n, 0) for i in range(1, n + 1)]; at = e
        elif op == 'qCurveTo':
            c, e = args[-2], args[-1]; n = max(4, math.ceil((math.dist(at, c) + math.dist(c, e)) / step))
            for i in range(1, n + 1):
                t = i / n; cur.append(tuple((1 - t) ** 2 * at[k] + 2 * (1 - t) * t * c[k] + t * t * e[k] for k in (0, 1)) + (1,))
            at = e
        elif op == 'curveTo':
            c1, c2, e = args; n = max(4, math.ceil((math.dist(at, c1) + math.dist(c1, c2) + math.dist(c2, e)) / step))
            for i in range(1, n + 1):
                t = i / n; u = 1 - t
                cur.append(tuple(u ** 3 * at[k] + 3 * u * u * t * c1[k] + 3 * u * t * t * c2[k] + t ** 3 * e[k] for k in (0, 1)) + (1,))
            at = e
        elif op == 'closePath':
            if cur and len(cur) > 1: cur[0] = cur[0][:2] + (cur[1][2],)
            if math.dist(at, start) > .5:
                n = max(1, math.ceil(math.dist(at, start) / step))
                cur += [(at[0] + (start[0] - at[0]) * i / n, at[1] + (start[1] - at[1]) * i / n, 0) for i in range(1, n + 1)]
            flush(); cur = None
        elif op == 'endPath':
            flush(); cur = None
    flush()
    return [[l[0][:2] + (l[1][2],)] + l[1:] if len(l) > 1 else l for l in lines]


EXT = 150           # how far a cut stroke runs on past its end before the cut trims it
ZONE = 260          # length of stroke behind a cut end that the cut is allowed to trim


def _ext(line, at_end):
    """Straight run past one end of a sampled stroke, along its tangent."""
    a, b = (line[-2], line[-1]) if at_end else (line[1], line[0])
    tx, ty = b[0] - a[0], b[1] - a[1]
    n = math.hypot(tx, ty) or 1.0
    tx, ty = tx / n, ty / n
    # the run-on keeps the end sample's nib shape, so the cut face doesn't bulge
    pts = [(b[0] + tx * d, b[1] + ty * d, b[2]) for d in range(5, EXT + 1, 5)]
    return pts, (b[0], b[1]), (tx, ty)


def _cut_normal(spec, tout):
    if spec == 'p':
        return tout
    a = math.radians(spec)
    nx, ny = -math.sin(a), math.cos(a)
    if nx * tout[0] + ny * tout[1] < 0:
        nx, ny = -nx, -ny
    return nx, ny


def stamps(strokes):
    """Sample every stroke into nib stamps. Returns one group per stroke line:
    (stamps, cuts) where cuts are half-planes (point, outward normal) that trim
    the stroke's ends flat."""
    groups = []
    for s in strokes:
        for line in polylines(s['svg']):
            cuts = [None, None]
            npre = npost = 0
            if s.get('c0') is not None and len(line) > 1:
                pre, E, t = _ext(line, False)
                line = pre[::-1] + line
                npre = len(pre)
                cuts[0] = (E, _cut_normal(s['c0'], t))
            if s.get('c1') is not None and len(line) > 1:
                post, E, t = _ext(line, True)
                line = line + post
                npost = len(post)
                cuts[1] = (E, _cut_normal(s['c1'], t))
            d = [0.0]
            for p, q in zip(line, line[1:]): d.append(d[-1] + math.dist(p[:2], q[:2]))
            total = max(d[-1], 1e-6)
            # Blend the nib from square (straight runs) to round (curves) over BLEND units,
            # so a stroke never steps where a straight run turns into a curve.
            flags = np.array([c for *_, c in line], float)
            dd = np.array(d)
            blend = [float(flags[np.abs(dd - di) <= BLEND].mean()) for di in d]
            # which end zone each stamp belongs to: a cut only trims its own end's stamps,
            # so it can never nick another part of the same stroke
            d_start = d[npre] if npre else None
            d_end = d[len(d) - 1 - npost] if npost else None
            # every stamp takes every cut whose zone it falls in; on a short stroke
            # both ends' zones overlap and those stamps get both cuts
            zones = {}
            for (x, y, _), di, curved in zip(line, d, blend):
                t = di / total
                k = (s['a'] + (s['b'] - s['a']) * t) * (1 + FLARE_GAIN * (s['f'] * math.exp(-di / FLARE) + s['g'] * math.exp(-(total - di) / FLARE)))
                k *= 1 + GRAVITY * (CAP / 2 - y) / CAP
                key = (d_start is not None and di <= d_start + ZONE, d_end is not None and di >= d_end - ZONE)
                zones.setdefault(key, []).append((x, y, k, curved))
            for (in0, in1), st_ in zones.items():
                cs = ([cuts[0]] if in0 else []) + ([cuts[1]] if in1 else [])
                groups.append((st_, cs))
    return groups


def nib(exp, n=56):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / exp), np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / exp)], 1)
# Straight pulls use a squarish nib (blunt ends, crisp corners); curves use a rounder one (oval counters).
NIBS = [nib(NIB_EXP), nib(ROUND_EXP)]

# ---------------------------------------------------------------- shaping

def smooth_field(rng, h, w, sigma_px):
    f = max(1, int(sigma_px / 4))
    small = rng.standard_normal((h // f + 4, w // f + 4)).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), sigma_px / f)
    small /= small.std() + 1e-6
    return cv2.resize(small, ((w // f + 4) * f, (h // f + 4) * f), interpolation=cv2.INTER_CUBIC)[:h, :w]


def base_pose(name):
    """A letter's own turn (degrees) and lift (units)."""
    seed = zlib.crc32(name.encode())
    return POSE.get(name, (((seed % 97) / 96 - .5) * TILT, (((seed // 97) % 89) / 88 - .5) * BOUNCE))


def alt_poses(name):
    """The two extra poses of a letter: turned TURN degrees each way from its own
    turn (a turn past TURN_MAX folds back the other way instead, and no pose turns
    further than TURN_MAX), each with a small fixed change of lift."""
    deg, lift = base_pose(name)
    out = []
    for k, s in ((1, -1), (2, 1)):
        d = deg + s * TURN
        if abs(d) > TURN_MAX:
            d = deg - 2 * s * TURN
        d = max(-TURN_MAX, min(TURN_MAX, d))
        h = zlib.crc32(f'{name}.p{k}'.encode())
        out.append((d, lift + ((h % 41) / 40 - .5) * 2 * LIFT))
    return out


def shape(name, strokes, wobble=1.0, tilt=True, clip=False, pose=None):
    """Stamp the strokes upright, optionally trim them flat at the baseline and
    cap height (so diagonals meet those lines in clean corners), then turn and
    lift the whole letter as one piece (by its own pose, or the one given)."""
    seed = zlib.crc32(name.encode())
    groups = stamps(strokes)
    st_ = [p for g, _ in groups for p in g]
    pts = np.array([(x, y) for x, y, *_ in st_], float)
    deg, bounce = (pose or base_pose(name)) if tilt else (0, 0)
    ang = math.radians(deg)
    cx = (pts[:, 0].min() + pts[:, 0].max()) / 2
    pad = RX * 1.4 + 120
    x0, x1 = pts[:, 0].min() - pad, pts[:, 0].max() + pad
    y0, y1 = pts[:, 1].min() - pad, pts[:, 1].max() + pad
    W, H = int((x1 - x0) * PX) + 2, int((y1 - y0) * PX) + 2
    img = np.zeros((H, W), np.uint8)
    gx = x0 + (np.arange(W) + .5) / PX
    gy = y1 - (np.arange(H) + .5) / PX
    for g, cuts in groups:
        layer = np.zeros((H, W), np.uint8) if cuts else img
        for px, py, k, r in g:
            N = NIBS[0] * (1 - r) + NIBS[1] * r
            poly = np.stack([(px + N[:, 0] * RX * k - x0) * PX, (y1 - (py + N[:, 1] * RY * k)) * PX], 1)
            cv2.fillPoly(layer, [np.round(poly * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
        if cuts:
            for (ex, ey), (nx, ny) in cuts:
                along = (gx[None, :] - ex) * nx + (gy[:, None] - ey) * ny
                layer[along > 0] = 0
            np.maximum(img, layer, out=img)
    if clip:
        top = int(round((y1 - CAP) * PX)); bot = int(round((y1 - 0) * PX))
        img[:max(top, 0), :] = 0
        img[max(bot, 0):, :] = 0
    if ang or bounce:
        centre = ((cx - x0) * PX, (y1 - CAP / 2) * PX)
        M = cv2.getRotationMatrix2D(centre, math.degrees(ang), 1.0)
        M[1, 2] -= bounce * PX
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    field = img.astype(np.float32) / 255
    if wobble:
        rng = np.random.default_rng(seed)
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        dx = sum(smooth_field(rng, H, W, sg * PX) * amp for sg, amp in WOBBLE) * PX * wobble
        dy = sum(smooth_field(rng, H, W, sg * PX) * amp for sg, amp in WOBBLE) * PX * wobble
        field = cv2.remap(field, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    field = cv2.GaussianBlur(field, (0, 0), SOFTEN * PX)
    contours = []
    for c in find_contours(field, .5):
        xy = np.stack([x0 + c[:, 1] / PX, y1 - c[:, 0] / PX], 1)[:-1]
        if len(xy) < 8: continue
        simp = cv2.approxPolyDP(xy.astype(np.float32).reshape(-1, 1, 2), .7, True).reshape(-1, 2)
        poly = [(int(round(a)), int(round(b))) for a, b in simp]
        poly = [p for i, p in enumerate(poly) if p != poly[i - 1]]
        if len(poly) >= 3 and abs(area(poly)) > 40: contours.append(poly)
    return orient(contours)


def area(p):
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(p, p[1:] + p[:1])) / 2


def orient(contours):
    out = []
    for i, c in enumerate(contours):
        arr = np.array(c, np.float32)
        depth = sum(1 for j, o in enumerate(contours) if j != i and
                    cv2.pointPolygonTest(np.array(o, np.float32), (float(c[0][0]), float(c[0][1])), False) > 0)
        clockwise = area(c) < 0
        if (depth % 2 == 0) != clockwise: c = c[::-1]   # TrueType: outer clockwise, holes counter-clockwise
        out.append(c)
    return out


def bounds(contours):
    pts = [p for c in contours for p in c]
    return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)) if pts else (0, 0, 0, 0)


def shift(contours, dx, dy=0):
    return [[(x + dx, y + dy) for x, y in c] for c in contours]

# ---------------------------------------------------------------- spacing and kerning

def profile(contours, step=10):
    """Left and right ink edges per 10-unit band from the baseline to cap height."""
    x0, y0, x1, y1 = bounds(contours)
    off = 300
    mask = np.zeros((1300 // step, (x1 + 2 * off) // step + 2), np.uint8)
    polys = [np.array([((x + off) / step * 16, (1000 - y) / step * 16) for x, y in c], np.int32) for c in contours]
    cv2.fillPoly(mask, polys, 1, cv2.LINE_8, shift=4)
    rows = [(1000 - yb) // step for yb in range(0, CAP, step)]
    left, right = [], []
    for r in rows:
        xs = np.nonzero(mask[r])[0]
        if len(xs): left.append(xs[0] * step - off); right.append(xs[-1] * step - off + step)
        else: left.append(None); right.append(None)
    return left, right


def side_depth(edges, extreme, sign):
    vals = [min(160, abs(e - extreme)) if e is not None else 160 for e in edges[5:-5]]
    return sum(vals) / len(vals)

# ---------------------------------------------------------------- glyph set

def uni(c): return f'uni{ord(c):04X}'

def main():
    outlines, adv, comp = {}, {}, {}
    def add(name, contours, lsb_r=None, width=None, centre_in=None):
        x0, _, x1, _ = bounds(contours) if contours else (0, 0, 0, 0)
        if centre_in:
            ink = x1 - x0; contours = shift(contours, (centre_in - ink) // 2 - x0); adv[name] = centre_in
        else:
            l, r = lsb_r; contours = shift(contours, l - x0); adv[name] = l + (x1 - x0) + r
        outlines[name] = contours

    drawn, forms = {}, {}           # forms: capital -> its two extra poses
    for c, s in {**CAPS, **{k: v for k, v in UNICASE.items()}}.items():
        drawn[uni(c)] = shape(uni(c), s, clip=c not in NOCLIP)
        if c in POSED:
            forms[uni(c)] = []
            for k, pose in enumerate(alt_poses(uni(c)), 1):
                drawn[f'{uni(c)}.p{k}'] = shape(uni(c), s, clip=c not in NOCLIP, pose=pose)
                forms[uni(c)].append(f'{uni(c)}.p{k}')
    for c, s in PUNCT.items():
        drawn[uni(c)] = shape(uni(c), s, tilt=False)
    # Extra letters drawn as their own skeletons.
    extra = EXTRA
    _unused = {
        'Æ': [st('M 100 86 L 470 614 L 1100 614', .96, f=.12), st('M 480 614 L 480 86 L 1110 86', g=.14),
                   st('M 480 352 L 1010 352', g=.14), st('M 250 290 L 480 290', .9)],
        'Œ': [st('M 520 614 C 265 614 108 505 108 350 C 108 180 265 86 520 86 L 1140 86', g=.14),
                   st('M 1120 614 L 520 614 L 520 86'), st('M 520 352 L 1030 352', g=.14)],
        'Ø': CAPS['O'] + [st('M 160 -30 L 850 730', .62, f=.1)],
        'Ð': [st('M 108 86 L 108 614 L 530 614 C 790 614 900 505 900 350 C 900 185 790 86 530 86 Z'), st('M -40 350 L 260 350', .8, f=.1)],
        'Þ': [st('M 108 86 L 108 614', f=.08), st('M 108 500 L 560 500 C 770 500 850 450 850 350 C 850 250 770 200 560 200 L 120 200')],
        'æ': [st('M 760 450 C 720 585 600 614 460 614 C 250 614 108 505 108 350 C 108 180 235 86 440 86 C 600 86 720 170 760 320'),
                   st('M 770 600 L 780 100'),
                   st('M 780 355 L 1500 355 C 1500 530 1370 614 1150 614 C 940 614 830 520 790 420 M 790 260 C 840 150 960 86 1150 86 C 1320 86 1440 95 1510 150', g=.14)],
    }
    for c, s in extra.items(): drawn[uni(c)] = shape(uni(c), s, clip=c not in NOCLIP)
    for c, s in DIGITS.items(): drawn[uni(c)] = shape(uni(c), s, clip=True)
    marks = {k: shape('mark.' + k, s, tilt=False) for k, s in ACCENTS.items()}

    # Sidebearings from each side's shape: flat sides get more room, rounds and diagonals less.
    BASE = 36
    for name, cs in drawn.items():
        ch = chr(int(name.split('.')[0][3:], 16))
        x0, _, x1, _ = bounds(cs)
        left, right = profile(cs)
        if ch.isalpha() or ch.isdigit():      # figures are spaced like letters (proportional)
            dl = side_depth(left, x0, 1); dr = side_depth(right, x1, -1)
            # never below MIN_SB: the color font's outline needs that much room between letters
            l = round(max(MIN_SB, BASE - .3 * dl)); r = round(max(MIN_SB, BASE - .3 * dr))
        else:
            l = r = 40
        add(name, cs, (l, r))
    for k, cs in marks.items(): add('mark.' + k, cs, (0, 0))
    outlines['space'] = []; adv['space'] = SPACE

    # Composite accented letters from the drawn bases.
    base_for = {}
    for code in range(0xC0, 0x180):
        ch = chr(code)
        if uni(ch) in outlines: continue
        dec = unicodedata.normalize('NFD', ch)
        if len(dec) != 2: continue
        b, m = dec
        markname = {'̀': 'grave', '́': 'acute', '̂': 'circumflex', '̃': 'tilde', '̈': 'dieresis',
                    '̊': 'ring', '̌': 'caron', '̧': 'cedilla', '̄': 'macron'}.get(m)
        if not markname: continue
        bname = uni(b) if uni(b) in outlines else uni(b.upper()) if b.islower() and uni(b.upper()) in outlines else None
        if not bname: continue
        if b.islower() and b not in UNICASE:
            base_for[ch] = ch.upper()   # lowercase accented shows the capital accented glyph
            continue
        comp[uni(ch)] = (bname, 'mark.' + markname)
    # accented letters come in every pose of their base letter
    for n, (b, m) in list(comp.items()):
        for k, fb in enumerate(forms.get(b, []), 1):
            comp[f'{n}.p{k}'] = (fb, m)

    def place(bname, mname):
        bc, mc = outlines[bname], outlines['mark.' + mname] if not mname.startswith('mark.') else outlines[mname]
        mx0, my0, mx1, my1 = bounds(mc)
        below = 'cedilla' in mname
        band = [p for c in bc for p in c if (p[1] < 140 if below else p[1] > CAP - 140)]
        bx = (min(p[0] for p in band) + max(p[0] for p in band)) / 2
        if below and bname.split('.')[0] in ('uni004B', 'uni004C', 'uni004E', 'uni0052'):
            bx = min(p[0] for p in band) + RX        # hang it from the stem, where there's ink to join
        by = 60 if below else CAP - 70
        mcx, mcy = (mx0 + mx1) / 2, (my0 + my1) / 2
        dx = bx + SLANT * (mcy - by) - mcx
        return round(dx)
    glyph_order = ['.notdef', 'space'] + sorted(n for n in outlines if n not in ('space',)) + sorted(comp)

    # ---------------------------------------------------------------- kerning
    letters = [uni(c) for c in CAPS] + [uni('Æ'), uni('Œ')]
    letters += [f for n in list(letters) for f in forms.get(n, [])]
    punct = [uni(c) for c in '.,-’”\'"…']
    others = [uni(c) for c in DIGITS] + [uni(c) for c in AFTER if uni(c) not in punct]
    prof = {n: profile(outlines[n]) for n in letters + punct + others}
    def gaps(a, b):
        ra = prof[a][1]; lb = prof[b][0]; res = []
        for e1, e2 in zip(ra, lb):
            if e1 is None or e2 is None: res.append(None)
            else: res.append(adv[a] - e1 + e2)
        return res
    ref = [g for g in gaps(uni('H'), uni('H')) if g is not None]
    ref_mean = sum(ref) / len(ref)
    kern = {}
    for a in letters + punct:
        for b in letters + punct:
            if a in punct and b in punct: continue
            g = gaps(a, b)
            real = [v for v in g if v is not None]
            if not real: continue
            if a in punct or b in punct:
                # Punctuation only tucks in where a letter leaves a big hole (T. P, L' and so on).
                k = 80 - min(real) if min(real) > 130 else 0
                k = max(k, -180)
            else:
                capped = [min(v, 230) if v is not None else 230 for v in g]
                k = (ref_mean - sum(capped) / len(capped)) * KERN_STRENGTH
                k = max(k, 62 - min(real), -220)        # keep 62 units of gap so the color font's outlines never cover a neighbour
            k = int(round(k / 5) * 5)
            if k <= -20 or k >= 10: kern[(a, b)] = k

    # Punctuation can tuck into the letters on both sides (L’ and ’A, F. and .V).
    # Where both tucks together would bring those two letters closer than the
    # pair floor, open the punctuation up in that context only.
    triples = []          # (left letter, punctuation, right letter, extra advance)
    for m in punct:
        for t in letters:
            for r in letters:
                if kern.get((t, m), 0) >= 0 and kern.get((m, r), 0) >= 0: continue
                reach = adv[t] + kern.get((t, m), 0) + adv[m] + kern.get((m, r), 0)
                real = [reach - e1 + e2 for e1, e2 in zip(prof[t][1], prof[r][0]) if e1 is not None and e2 is not None]
                if real and min(real) < 62:
                    triples.append((t, m, r, int(math.ceil((62 - min(real)) / 5) * 5)))
    (ROOT / 'build').mkdir(exist_ok=True)
    (ROOT / 'build/kern-triples.json').write_text(json.dumps(triples))

    # ---------------------------------------------------------------- turns in context
    # For every glyph that can come before a capital, in every pose it can be in,
    # pick the pose of each capital that fits it best: the one whose left side runs
    # most evenly alongside that glyph's right side at their kerned spacing, so the
    # gap between them reads as one even channel instead of a wedge. A doubled
    # letter never repeats the pose before it, and close calls are settled by a
    # fixed per-pair draw, so the same letter turns differently in different words.
    def form_index(g):
        return int(g.rsplit('.p', 1)[1]) if '.p' in g else 0
    def evenness(P, R):
        s = adv[P] + kern.get((P, R), 0)
        g = [s - a + b for a, b in zip(prof[P][1], prof[R][0]) if a is not None and b is not None]
        return float(np.minimum(np.array(g, float), EVEN_CAP).std()) if len(g) >= 10 else 0.0
    targets = [n for n in forms]
    contexts = letters + punct + others
    pick, fit_pick, fit_any = {}, [], []
    for P in contexts:
        row = {}
        for R in targets:
            costs, evens = [], []
            for k, F in enumerate([R] + forms[R]):
                e = evenness(P, F)
                c = e + (zlib.crc32(f'{P}>{F}'.encode()) % 1000) / 1000 * NOISE
                if P.split('.')[0] == R and form_index(P) == k: c += REPEAT
                costs.append(c); evens.append(e)
            row[R] = int(np.argmin(costs))
            if P in letters: fit_pick.append(evens[row[R]]); fit_any.append(np.mean(evens))
        pick[P] = row
    use = np.bincount([k for row in pick.values() for k in row.values()], minlength=3)
    print(f'turns in context: {len(contexts)} glyphs before {len(targets)} capitals; poses used {use.tolist()}; '
          f'letter-pair gap unevenness {np.mean(fit_pick):.1f} units picked vs {np.mean(fit_any):.1f} at random')

    # ---------------------------------------------------------------- font assembly
    glyphs, metrics = {}, {}
    def ttglyph(contours):
        pen = TTGlyphPen(None)
        for c in contours:
            pen.moveTo(c[0])
            for p in c[1:]: pen.lineTo(p)
            pen.closePath()
        return pen.glyph()
    nd = [[(50, 0), (50, 700), (550, 700), (550, 0)], [(130, 80), (470, 80), (470, 620), (130, 620)]]
    glyphs['.notdef'] = ttglyph(orient(nd)); metrics['.notdef'] = (600, 50)
    for n, cs in outlines.items():
        glyphs[n] = ttglyph(cs); metrics[n] = (adv[n], bounds(cs)[0] if cs else 0)
    for n, (b, m) in comp.items():
        pen = TTGlyphPen(glyphs)
        pen.addComponent(b, (1, 0, 0, 1, 0, 0))
        if b.split('.')[0] == uni('I'):
            # I is narrow: squeeze its accent to the letter's width so neighbouring
            # accents (ÎÏ) never crowd each other
            sx = .66
            mx0, _, mx1, _ = bounds(outlines[m])
            bx0, _, bx1, _ = bounds(outlines[b])
            dx = round((bx0 + bx1) / 2 - (mx0 + mx1) / 2 * sx)
            pen.addComponent(m, (sx, 0, 0, 1, dx, 0))
        else:
            pen.addComponent(m, (1, 0, 0, 1, place(b, m), 0))
        glyphs[n] = pen.glyph(); metrics[n] = (adv[b], 0)
    # Sharp s shows as SS (two S components); œ ø ð þ fall through to their capitals below.
    for n, parts in {uni('\u00DF'): [uni('S'), uni('S')]}.items():
        pen = TTGlyphPen(glyphs); cursor = 0
        for p in parts: pen.addComponent(p, (1, 0, 0, 1, cursor, 0)); cursor += adv[p]
        glyphs[n] = pen.glyph(); metrics[n] = (cursor, 0); glyph_order.append(n)
    caron_like = {}
    for n in ['Š', 'Ž', 'Ÿ']:
        b = {'Š': 'S', 'Ž': 'Z', 'Ÿ': 'Y'}[n]; m = {'Š': 'caron', 'Ž': 'caron', 'Ÿ': 'dieresis'}[n]
        for sfx, bb in [('', uni(b))] + [(f'.p{k}', f) for k, f in enumerate(forms.get(uni(b), []), 1)]:
            pen = TTGlyphPen(glyphs); pen.addComponent(bb, (1, 0, 0, 1, 0, 0)); pen.addComponent('mark.' + m, (1, 0, 0, 1, place(bb, 'mark.' + m), 0))
            glyphs[uni(n) + sfx] = pen.glyph(); metrics[uni(n) + sfx] = (adv[bb], 0); glyph_order.append(uni(n) + sfx)
            caron_like[uni(n) + sfx] = bb

    # Spacing accents, ordinals, superscripts and fractions as composites of drawn glyphs.
    def composite(name, parts, width):
        pen = TTGlyphPen(glyphs)
        for g, (sx, dx, dy) in parts: pen.addComponent(g, (sx, 0, 0, sx, dx, dy))
        glyphs[name] = pen.glyph(); metrics[name] = (round(width), 0); glyph_order.append(name)
    for ch, m in {'\u00A8': 'dieresis', '\u00B4': 'acute', '\u00B8': 'cedilla'}.items():
        w = bounds(outlines['mark.' + m])[2]
        composite(uni(ch), [('mark.' + m, (1, 40, -130 if m != 'cedilla' else 0))], w + 80)
    SUP = .56
    for ch, d in {'\u00B9': '1', '\u00B2': '2', '\u00B3': '3'}.items():
        composite(uni(ch), [(uni(d), (SUP, 0, 310))], TAB * SUP)
    for ch, base in {'\u00AA': 'A', '\u00BA': 'O'}.items():
        composite(uni(ch), [(uni(base), (.5, 20, 350))], adv[uni(base)] * .5 + 40)
    FR = .5; slash = uni('\u2044')
    for ch, (n, d) in {'\u00BC': ('1', '4'), '\u00BD': ('1', '2'), '\u00BE': ('3', '4')}.items():
        sx = TAB * FR - 40; dx = sx + adv[slash] - 60
        composite(uni(ch), [(uni(n), (FR, 0, 350)), (slash, (1, sx, 0)), (uni(d), (FR, dx, 0))], dx + TAB * FR)

    cmap = {}
    for n in glyphs:
        if n.startswith('uni') and '.' not in n: cmap[int(n[3:], 16)] = n
    cmap[0x20] = 'space'; cmap[0xA0] = 'space'
    # Unicase: lowercase letters without their own drawing show the capital.
    for code in list(range(0x61, 0x7B)) + list(range(0xE0, 0x180)):
        ch = chr(code)
        if code in cmap: continue
        up = ch.upper()
        if len(up) == 1 and ord(up) in cmap: cmap[code] = cmap[ord(up)]
    for a, b in {'\u2010': '-', '\u2011': '-', '\u00AD': '-', '\u2215': '/', '\u02BC': '\u2019'}.items():
        if ord(b) in cmap: cmap[ord(a)] = cmap[ord(b)]

    glyph_order = list(dict.fromkeys(['.notdef', 'space'] + [n for n in glyph_order if n in glyphs] + [n for n in glyphs]))
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(glyph_order); fb.setupCharacterMap(cmap); fb.setupGlyf(glyphs)
    font = fb.font
    hm = {}
    for n in glyph_order:
        g = font['glyf'][n]; g.recalcBounds(font['glyf'])
        hm[n] = (metrics[n][0], getattr(g, 'xMin', 0) if g.numberOfContours else 0)
    fb.setupHorizontalMetrics(hm)
    fb.setupHorizontalHeader(ascent=1050, descent=-260, lineGap=0)
    fb.setupNameTable({'familyName': FAMILY, 'styleName': 'Regular', 'uniqueFontIdentifier': f'{PS}-{VERSION}',
                       'fullName': f'{FAMILY} Regular', 'psName': PS, 'version': f'Version {VERSION}',
                       'copyright': 'Copyright 2026 Andrew White.',
                       'description': 'Chunky, bouncy display capitals with soft corners.',
                       'licenseDescription': 'This Font Software is licensed under the SIL Open Font License, Version 1.1.',
                       'licenseInfoURL': 'https://openfontlicense.org/'})
    fb.setupOS2(version=4, sTypoAscender=1050, sTypoDescender=-260, sTypoLineGap=0, usWinAscent=1050, usWinDescent=260,
                sxHeight=CAP, sCapHeight=CAP, usWeightClass=900, fsType=0, fsSelection=0xC0,
                achVendID='AWHT')
    fb.setupPost(); fb.setupMaxp()
    # accented letters kern exactly like their base letter
    fam = {}
    for n, (b, m) in comp.items():
        fam.setdefault(b, []).append(n)
    for n, b in caron_like.items():
        fam.setdefault(b, []).append(n)
    cls = {}
    def kclass(g):
        if g not in cls:
            cls[g] = f'@k_{g}'
        return cls[g]
    used = sorted({g for pair in kern for g in pair} | {g for t, m, r, _ in triples for g in (t, m, r)})
    tri_rules = {}
    for t, m, r, extra in triples:
        tri_rules.setdefault((t, m, extra), []).append(r)

    # calt: each capital (and its accented letters) takes the pose picked for the glyph
    # before it. One lookup pass, left to right, so each pick sees the pose already
    # chosen for the letter before. Saved for build-contextual.py, which rebuilds calt.
    def with_accents(g):
        return list(dict.fromkeys([g] + sorted(fam.get(g, []))))
    turn_sub = {k: [(g, f'{g}.p{k}') for R in targets for g in with_accents(R)] for k in (1, 2)}
    by_row = {}
    for P in contexts:
        by_row.setdefault(tuple(sorted(pick[P].items())), []).append(P)
    rules = []
    for row, Ps in by_row.items():
        ctx = ' '.join(g for P in Ps for g in with_accents(P))
        for k in (1, 2):
            tg = [g for R, kk in row if kk == k for g in with_accents(R)]
            if tg: rules.append(f"  sub [{ctx}] [{' '.join(tg)}]' lookup turn{k};")
    turns_fea = ''.join(f'lookup turn{k} {{ sub [{" ".join(a for a, _ in s)}] by [{" ".join(b for _, b in s)}]; }} turn{k};\n'
                        for k, s in turn_sub.items()) + 'lookup turn {\n' + '\n'.join(rules) + '\n} turn;\n'
    (ROOT / 'build/turns.fea').write_text(turns_fea)
    (ROOT / 'build/turns.json').write_text(json.dumps({'forms': forms, 'pick': pick}))

    fea = 'languagesystem DFLT dflt; languagesystem latn dflt;\n' + turns_fea + \
          'feature calt { lookup turn; } calt;\n' + \
          ''.join(f'{kclass(g)} = [{" ".join([g] + sorted(fam.get(g, [])))}];\n' for g in used) + \
          'feature kern {\n' + ''.join(f'  pos {kclass(a)} {kclass(b)} {v};\n' for (a, b), v in sorted(kern.items())) + \
          ''.join(f'  pos {kclass(t)} {m}\' <0 0 {extra} 0> [{" ".join(kclass(r) for r in rs)}];\n'
                  for (t, m, extra), rs in sorted(tri_rules.items())) + '} kern;\n'
    addOpenTypeFeaturesFromString(font, fea)
    font["head"].created = font["head"].modified = 3878668800; font.recalcTimestamp = False
    for d in ['ttf', 'woff2']: (ROOT / 'fonts' / d).mkdir(parents=True, exist_ok=True)
    font.save(ROOT / 'fonts/ttf' / f'{PS}.ttf')
    w = TTFont(ROOT / 'fonts/ttf' / f'{PS}.ttf'); w.recalcTimestamp = False; w.flavor = 'woff2'
    w.save(ROOT / 'fonts/woff2' / f'{PS}.woff2')
    (ROOT / 'fonts/characters.json').write_text(json.dumps({
        'family': FAMILY, 'version': VERSION, 'mappedCodePoints': len(cmap), 'glyphs': len(glyph_order),
        'kerningPairs': len(kern), 'lowercase': 'lowercase letters show capitals',
        'characters': ''.join(chr(c) for c in sorted(cmap))}, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'family': FAMILY, 'glyphs': len(glyph_order), 'codepoints': len(cmap), 'kern': len(kern),
                      'missingASCII': [chr(i) for i in range(32, 127) if i not in cmap],
                      'missingLatin1': [chr(i) for i in range(160, 256) if i not in cmap]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
