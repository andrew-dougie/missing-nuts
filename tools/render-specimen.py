"""Draw docs/specimen.svg from the shipped fonts' own outlines.

The title and the prose in docs/specimen.txt are set in Missing Nuts Color,
wrapped to width, and the credit line in the plain Missing Nuts. Text is shaped
with HarfBuzz (hb-shape), so kerning and each letter's contextual outline are
exactly what an app gets. Color glyphs are drawn layer by layer from the COLR
table (black outline and shadow first, then the white face), so GitHub shows
the real thing without loading a webfont.
"""
import json, os, subprocess
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen

ROOT = Path(__file__).resolve().parents[1]
COLOR = ROOT / 'fonts/ttf/MissingNutsColor-Regular.ttf'
PLAIN = ROOT / 'fonts/ttf/MissingNuts-Regular.ttf'
TITLE = 'Missing Nuts'
CREDIT = 'Cormac McCarthy, Blood Meridian'
BLUE, YELLOW, DARK = '#2b65ec', '#ffd329', '#11131a'
PAD = 420            # font units around everything
WRAP = 17500         # line width for the prose, in font units
TITLE_S, CREDIT_S = 2.3, .75
LINE = 1180          # prose line pitch: cap height, bounce, drop shadow and a gap


def shape(font, text):
    out = subprocess.run(['hb-shape', f'--font-file={font}', '--output-format=json', f'--text={text}'],
                         capture_output=True, text=True, check=True,
                         env=dict(os.environ, LC_ALL='en_US.UTF-8')).stdout
    run, x = [], 0
    for g in json.loads(out):
        run.append((g['g'], x + g.get('dx', 0), g.get('dy', 0)))
        x += g['ax']
    return run, x


def wrap(text):
    lines, line = [], ''
    for word in text.split():
        candidate = (line + ' ' + word).strip()
        if line and shape(COLOR, candidate)[1] > WRAP:
            lines.append(line); line = word
        else:
            line = candidate
    return lines + ([line] if line else [])


def main():
    defs, used = [], {}
    def ref(gs, name, tag):
        if (tag, name) not in used:
            pen = SVGPathPen(gs); gs[name].draw(pen)
            used[(tag, name)] = f'{tag}{len(used)}'
            defs.append(f'<path id="{used[(tag, name)]}" d="{pen.getCommands()}"/>')
        return used[(tag, name)]

    cf, pf = TTFont(COLOR), TTFont(PLAIN)
    cgs, pgs = cf.getGlyphSet(), pf.getGlyphSet()
    pal = cf['CPAL'].palettes[0]
    hexc = lambda c: f'#{c.red:02x}{c.green:02x}{c.blue:02x}'
    layers = {n: [(l.name, l.colorID) for l in rec] for n, rec in cf['COLR'].ColorLayers.items()}

    def color_line(text, y, s):
        run, w = shape(COLOR, text)
        uses = [f'<use href="#{ref(cgs, ln, "c")}" x="{x}" y="{dy}" fill="{hexc(pal[cid])}"/>'
                for name, x, dy in run for ln, cid in layers.get(name, [(name, 0)])]
        return f'<g transform="translate({PAD} {y}) scale({s} {-s})">{"".join(uses)}</g>', w * s

    prose = (ROOT / 'docs/specimen.txt').read_text().strip()
    lines = wrap(prose)
    body, width = [], WRAP
    y = PAD + 760 * TITLE_S
    g, w = color_line(TITLE, y, TITLE_S); body.append(g); width = max(width, w)
    y += 560 * TITLE_S + 900
    for text in lines:
        g, w = color_line(text, y, 1); body.append(g); width = max(width, w)
        y += LINE
    color_h = y - LINE + 330 + PAD * .7
    run, w = shape(PLAIN, CREDIT)
    cy = color_h + 260 + 700 * CREDIT_S
    uses = ''.join(f'<use href="#{ref(pgs, n, "p")}" x="{x}" y="{dy}"/>' for n, x, dy in run)
    body.append(f'<g transform="translate({PAD} {cy}) scale({CREDIT_S} {-CREDIT_S})" fill="{YELLOW}">{uses}</g>')
    W, H = round(width + 2 * PAD), round(cy + 300)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W // 15}" height="{H // 15}" '
           f'role="img" aria-label="Missing Nuts specimen using an excerpt from Blood Meridian by Cormac McCarthy">'
           f'<defs>{"".join(defs)}</defs>'
           f'<rect width="{W}" height="{round(color_h)}" fill="{BLUE}"/>'
           f'<rect y="{round(color_h)}" width="{W}" height="{H - round(color_h)}" fill="{DARK}"/>'
           f'{"".join(body)}</svg>\n')
    (ROOT / 'docs').mkdir(exist_ok=True)
    (ROOT / 'docs/specimen.svg').write_text(svg)
    print(f'docs/specimen.svg: {len(lines)} lines of prose, {len(used)} glyph outlines, {len(svg) // 1024} KB')


if __name__ == '__main__':
    main()
