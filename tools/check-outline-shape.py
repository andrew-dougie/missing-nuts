"""Find blemishes in the black outline where letters meet, in Missing Nuts Color.

Shapes letter pairs with HarfBuzz, merges both letters' black layers the way they
draw (one black shape), and measures:
  spike   thin slivers sticking out of the outline (ink an opening of radius
          SPIKE removes)
  notch   small dips and dents in the outline's edge (blue that a closing of
          radius NOTCH fills, where the outline's edge is otherwise smooth)

Run: python tools/check-outline-shape.py [chars] [--triples]
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, cv2
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import DecomposingRecordingPen

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / 'fonts/ttf/MissingNutsColor-Regular.ttf'
args = [a for a in sys.argv[1:] if not a.startswith('--')]
CHARS = args[0] if args else 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?\'"’”&-'
SPIKE, NOTCH = 10, 90          # units
SPIKE_MIN, NOTCH_MIN = 30, 300  # square units before a blemish counts

f = TTFont(FONT); gs = f.getGlyphSet()
layers = {n: [(l.name, l.colorID) for l in rec] for n, rec in f['COLR'].ColorLayers.items()}
cache = {}


def polys(name):
    if name not in cache:
        rec = DecomposingRecordingPen(gs); gs[name].draw(rec)
        out, cur = [], []
        for op, a in rec.value:
            if op == 'moveTo': cur = [a[0]]
            elif op in ('lineTo', 'qCurveTo', 'curveTo'): cur.extend(a)
            elif op in ('closePath', 'endPath'):
                if len(cur) > 2: out.append(np.array(cur, np.float64))
                cur = []
        cache[name] = out
    return cache[name]


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


SC = 0.5                        # pixels per unit
X0, Y0, X1, Y1 = -400, -600, 2400, 1200
def mask(items):
    m = np.zeros((int((Y1 - Y0) * SC), int((X1 - X0) * SC)), np.uint8)
    for name, dx in items:
        ps = polys(name)
        if ps:
            cv2.fillPoly(m, [np.round(np.stack([(p[:, 0] + dx - X0) * SC * 4, (Y1 - p[:, 1]) * SC * 4], 1)).astype(np.int32) for p in ps],
                         1, cv2.LINE_8, shift=2)
    return m


def blemishes(black):
    out = []
    to_font = lambda c: (int(c[0] / SC + X0), int(Y1 - c[1] / SC))
    ys, xs = np.nonzero(black)
    if not len(xs): return out
    r = int(NOTCH * SC) + 2
    y0, y1, x0, x1 = max(0, ys.min() - r), ys.max() + r, max(0, xs.min() - r), xs.max() + r
    b = black[y0:y1, x0:x1]
    sp = int(round(SPIKE * SC))
    spikes = b & (1 - cv2.morphologyEx(b, cv2.MORPH_OPEN, disk(sp)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(spikes, 8)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA] / SC / SC
        if a >= SPIKE_MIN: out.append(('spike', int(a), to_font((cen[i][0] + x0, cen[i][1] + y0))))
    pad = cv2.copyMakeBorder(b, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    closed = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, disk(int(NOTCH * SC)))[r:-r, r:-r]
    nb, lb = cv2.connectedComponents((1 - b).astype(np.uint8), connectivity=4)
    outside = (lb == lb[0, 0]).astype(np.uint8)
    notches = closed & (1 - b) & outside
    n, lab, st, cen = cv2.connectedComponentsWithStats(notches, 8)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA] / SC / SC
        if a >= NOTCH_MIN: out.append(('notch', int(a), to_font((cen[i][0] + x0, cen[i][1] + y0))))
    return out


words = [a + b for a in CHARS for b in CHARS]
if '--triples' in sys.argv:          # narrow punctuation between two letters (L’A, F.V)
    L = [c for c in CHARS if c.isalpha()]
    words += [a + n + b for a in L for n in '.,\'’”-' for b in L]
txt = tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8')
txt.write('\n'.join(' '.join(words[i:i + 200]) for i in range(0, len(words), 200))); txt.close()
out = subprocess.run(['hb-shape', f'--font-file={FONT}', f'--text-file={txt.name}', '--output-format=json'],
                     capture_output=True, text=True, env=dict(os.environ, LC_ALL='en_US.UTF-8')).stdout
runs = []
for line in out.splitlines():
    if not line.strip(): continue
    cur, x = [], 0
    for g in json.loads(line):
        if g['g'] == 'space': runs.append(cur); cur = []
        else: cur.append((g['g'], x))
        x += g['ax']
    runs.append(cur)

singles = {}
report = []
for word, run in zip(words, runs):
    x0 = run[0][1]
    items = [(n, gx - x0) for g, gx in run for n, c in layers.get(g, []) if c == 1]
    black = mask(items)
    found = blemishes(black)
    # blemishes a single letter already has on its own don't belong to the join
    own = set()
    for g, gx in run:
        parts = g.split('.')       # the glyph as drawn: base name, plus its pose (.p1, .p2) if turned
        key = '.'.join(parts[:2]) if len(parts) > 1 and parts[1] in ('p1', 'p2') else parts[0]
        if key not in singles:
            singles[key] = blemishes(mask([(n, 0) for n, c in layers.get(key, []) if c == 1]))
        for kind, a, (cx, cy) in singles[key]:
            own.add((kind, cx + gx - x0, cy))
    joint = [b for b in found if not any(b[0] == k and abs(b[2][0] - x) < 40 and abs(b[2][1] - y) < 40 for k, x, y in own)]
    if joint: report.append((max(a for _, a, _ in joint), word, joint))
report.sort(reverse=True)
own_list = sorted(((max(a for _, a, _ in v), k, v) for k, v in singles.items() if v), reverse=True)
print(f'{len(words)} words; {len(report)} with a blemish at a join; {len(own_list)} letters with one of their own')
for r in report[:25]: print(' join', r[1], r[2][:3])
sp = sorted(((a, w, c) for _, w, j in report for k, a, c in j if k == 'spike'), reverse=True)
print(f'{len(sp)} spikes at joins:', sp[:30])
for r in own_list[:25]:
    ch = (chr(int(r[1][3:7], 16)) + r[1][7:]) if r[1].startswith('uni') else r[1]
    print(' own ', ch, r[2][:3])
