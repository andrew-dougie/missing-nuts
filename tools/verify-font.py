"""Check both Missing Nuts fonts: coverage, metrics, color layers, TTF/WOFF2 parity."""
from pathlib import Path
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[1]
ok = True
for ps in ('MissingNuts-Regular', 'MissingNutsColor-Regular'):
    t = TTFont(ROOT / 'fonts/ttf' / f'{ps}.ttf'); w = TTFont(ROOT / 'fonts/woff2' / f'{ps}.woff2')
    cmap = t.getBestCmap()
    problems = []
    missing = [chr(c) for c in list(range(0x20, 0x7F)) + list(range(0xA1, 0x100)) if c not in cmap and c != 0xAD]
    if missing: problems.append('missing ' + ''.join(missing))
    if cmap != w.getBestCmap(): problems.append('woff2 cmap differs')
    for c in range(0x61, 0x7B):
        if cmap.get(c) != cmap.get(c - 32): problems.append(f'{chr(c)} is not mapped to its capital'); break
    glyf = t['glyf']
    for n in t.getGlyphOrder():
        g = glyf[n]
        if g.numberOfContours:
            g.recalcBounds(glyf)
            if g.yMax > 1100 or g.yMin < -520: problems.append(f'{n} bounds {g.yMin}..{g.yMax}')
    if 'Color' in ps:
        colr = t['COLR']
        layers = colr.ColorLayers if hasattr(colr, 'ColorLayers') else {}
        if len(layers) < 190: problems.append(f'only {len(layers)} color glyphs')
        if len(t['CPAL'].palettes) != 3: problems.append('expected 3 palettes')
    print(f"{t['name'].getDebugName(4)}: {len(cmap)} code points, {len(t.getGlyphOrder())} glyphs -> " + ('PASS' if not problems else 'FAIL: ' + '; '.join(problems[:8])))
    ok = ok and not problems
raise SystemExit(0 if ok else 1)
