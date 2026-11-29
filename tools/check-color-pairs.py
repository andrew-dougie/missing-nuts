"""Shape letter pairs (and triples with a narrow middle) with HarfBuzz and measure
whether any letter's black layer lands on the white face of any letter before it
in the word. It never should.

Run: python tools/check-color-pairs.py [chars] [--triples | --all-triples] [--poses]

--poses also puts every capital in each of its three poses (by leading in with a
letter that picks that pose) before every character, and before narrow punctuation
and every character after it, so the layers made for each pose are all measured.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, cv2
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import DecomposingRecordingPen

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / 'fonts/ttf/MissingNutsColor-Regular.ttf'
args = [a for a in sys.argv[1:] if not a.startswith('--')]
CHARS = args[0] if args else 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?\'"’”&-ÉÅÖÑÇ'
NARROW = 'I1J.,!\'"’”:;-'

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
                if len(cur) > 2: out.append(cur)
                cur = []
        ps = [np.array(p, np.float64) for p in out]
        box = (min(p[:, 0].min() for p in ps), min(p[:, 1].min() for p in ps),
               max(p[:, 0].max() for p in ps), max(p[:, 1].max() for p in ps)) if ps else None
        cache[name] = (ps, box)
    return cache[name]


def faces(g):
    return [n for n, c in layers[g] if c == 0] if g in layers else [g]


def blacks(g):
    return [n for n, c in layers.get(g, []) if c == 1]


def overlap(a, ax, b, bx):
    """Square units where glyph a at ax and glyph b at bx both have ink."""
    pa, ba = polys(a); pb, bb = polys(b)
    if not ba or not bb: return 0
    x0, x1 = max(ba[0] + ax, bb[0] + bx), min(ba[2] + ax, bb[2] + bx)
    y0, y1 = max(ba[1], bb[1]), min(ba[3], bb[3])
    if x0 >= x1 or y0 >= y1: return 0
    # rasterize with room around the overlap box: OpenCV's polygon fill smears
    # when a crop cuts tightly through a shape
    x0, y0, x1, y1 = x0 - 100, y0 - 100, x1 + 100, y1 + 100
    W, H = int(x1 - x0) + 2, int(y1 - y0) + 2
    def m(ps, dx):
        out = np.zeros((H, W), np.uint8)
        cv2.fillPoly(out, [np.round(np.stack([(p[:, 0] + dx - x0) * 4, (y1 - p[:, 1]) * 4], 1)).astype(np.int32) for p in ps], 1,
                     cv2.LINE_8, shift=2)
        return out
    return int((m(pa, ax) & m(pb, bx)).sum())


words = [a + b for a in CHARS for b in CHARS]
if '--triples' in sys.argv or '--all-triples' in sys.argv:
    mids = CHARS if '--all-triples' in sys.argv else NARROW
    words += [a + n + b for a in CHARS for n in mids for b in CHARS]
if '--poses' in sys.argv:
    pick = json.loads((ROOT / 'build/turns.json').read_text())['pick']
    cmap = f.getBestCmap()
    for c in CHARS:
        g = cmap.get(ord(c))
        if not ('A' <= c <= 'Z') or not g: continue
        for k in (0, 1, 2):
            lead = next((x for x in CHARS if pick.get(cmap.get(ord(x)), {}).get(g) == k), None)
            if lead is None: continue
            words += [lead + c + b for b in CHARS]
            words += [lead + c + n + b for n in NARROW for b in CHARS]
txt = tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8')
# short lines: HarfBuzz stops applying features to one huge buffer
LINE = 200
txt.write('\n'.join(' '.join(words[i:i + LINE]) for i in range(0, len(words), LINE))); txt.close()
out = subprocess.run(['hb-shape', f'--font-file={FONT}', f'--text-file={txt.name}', '--output-format=json'],
                     capture_output=True, text=True, env=dict(os.environ, LC_ALL='en_US.UTF-8')).stdout
runs = []
for line in out.splitlines():
    if not line.strip(): continue
    cur, x = [], 0
    for g in json.loads(line):
        if g['g'] == 'space':
            runs.append(cur); cur = []
        else:
            cur.append((g['g'], x))
        x += g['ax']
    runs.append(cur)
assert len(runs) == len(words), (len(runs), len(words))

bad, used = [], 0
for word, run in zip(words, runs):
    for i, (g, gx) in enumerate(run):
        if i and any(k in g for k in ('.v', '.w', '.x')): used += 1
        for j in range(i):
            h, hx = run[j]
            ov = sum(overlap(fc, hx, bk, gx) for fc in faces(h) for bk in blacks(g))
            if ov > 12: bad.append((ov, word, f'{g} over {h}'))
bad.sort(reverse=True)
print(f'{len(words)} words shaped; {used} letters picked a contextual black layer; '
      f'{len(bad)} cover an earlier face' + (f': {bad[:15]}' if bad else ''))
