"""Draw docs/specimen.svg (text from docs/specimen.txt) from the shipped fonts' own outlines.

Text is shaped with HarfBuzz (hb-shape), so kerning and each letter's
contextual outline are exactly what an app gets. Color glyphs are drawn layer
by layer from the COLR table (black outline and shadow first, then the white
face), so GitHub shows the real thing without loading a webfont.
"""
import json, os, subprocess
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen

ROOT = Path(__file__).resolve().parents[1]
COLOR = ROOT / 'fonts/ttf/MissingNutsColor-Regular.ttf'
PLAIN = ROOT / 'fonts/ttf/MissingNuts-Regular.ttf'
COLOR_LINES = [l for l in (ROOT / 'docs/specimen.txt').read_text().splitlines() if l.strip()]
PLAIN_LINE = 'PLAIN CUT, ONE COLOR'
BLUE, YELLOW, DARK = '#2b65ec', '#ffd329', '#11131a'
PAD, LINE = 260, 1240


def shape(font, text):
    out = subprocess.run(['hb-shape', f'--font-file={font}', '--output-format=json', f'--text={text}'],
                         capture_output=True, text=True, check=True,
                         env=dict(os.environ, LC_ALL='en_US.UTF-8')).stdout
    run, x = [], 0
    for g in json.loads(out):
        run.append((g['g'], x + g.get('dx', 0), g.get('dy', 0)))
        x += g['ax']
    return run, x


def main():
    defs, used = [], {}
    def path_id(font, gs, name, tag):
        key = (tag, name)
        if key not in used:
            pen = SVGPathPen(gs); gs[name].draw(pen)
            used[key] = f'{tag}{len(used)}'
            defs.append(f'<path id="{used[key]}" d="{pen.getCommands()}"/>')
        return used[key]

    cf, pf = TTFont(COLOR), TTFont(PLAIN)
    cgs, pgs = cf.getGlyphSet(), pf.getGlyphSet()
    palette = cf['CPAL'].palettes[0]
    hexc = lambda c: f'#{c.red:02x}{c.green:02x}{c.blue:02x}'
    layers = {n: [(l.name, l.colorID) for l in rec] for n, rec in cf['COLR'].ColorLayers.items()}

    body, width, y = [], 0, PAD + 760
    for text in COLOR_LINES:
        run, w = shape(COLOR, text)
        width = max(width, w)
        g = [f'<g transform="translate({PAD} {y}) scale(1 -1)">']
        for name, x, dy in run:
            for lname, cid in layers.get(name, [(name, 0)]):
                g.append(f'<use href="#{path_id(cf, cgs, lname, "c")}" x="{x}" y="{dy}" fill="{hexc(palette[cid])}"/>')
        body.append(''.join(g) + '</g>')
        y += LINE
    color_h = y - LINE + 330 + PAD
    run, w = shape(PLAIN, PLAIN_LINE)
    width = max(width, w)
    py = color_h + 240 + 700
    g = [f'<g transform="translate({PAD} {py}) scale(1 -1)" fill="{YELLOW}">']
    g += [f'<use href="#{path_id(pf, pgs, name, "p")}" x="{x}" y="{dy}"/>' for name, x, dy in run]
    body.append(''.join(g) + '</g>')
    W, H = width + 2 * PAD, py + 300
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W // 9}" height="{H // 9}" '
           f'role="img" aria-label="Missing Nuts specimen: {", ".join(COLOR_LINES)}, and the plain cut">'
           f'<defs>{"".join(defs)}</defs>'
           f'<rect width="{W}" height="{color_h}" fill="{BLUE}"/>'
           f'<rect y="{color_h}" width="{W}" height="{H - color_h}" fill="{DARK}"/>'
           f'{"".join(body)}</svg>\n')
    (ROOT / 'docs').mkdir(exist_ok=True)
    (ROOT / 'docs/specimen.svg').write_text(svg)
    print(f'docs/specimen.svg: {len(used)} glyph outlines, {len(svg) // 1024} KB')


if __name__ == '__main__':
    main()
