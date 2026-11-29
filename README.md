# Missing Nuts

Chunky display capitals with soft corners, tiny slit counters, and a little tilt and bounce on every letter that changes to fit the letter before it. Comes in two fonts:

- **Missing Nuts Color** draws white letters with a thick black outline and a drop shadow by itself, so typed text looks like a cut-out sticker with no styling in the app. Each letter's outline is shaped for the character before it, so the outlines merge into one smooth shape and never cover a neighboring letter.
- **Missing Nuts** is the same letters in one color, for apps that do their own fill and stroke.

![Missing Nuts specimen using an excerpt from Blood Meridian](docs/specimen.svg)

## Download

- **[MissingNutsColor-Regular.ttf](fonts/ttf/MissingNutsColor-Regular.ttf)** and **[.woff2](fonts/woff2/MissingNutsColor-Regular.woff2)**: the color font.
- **[MissingNuts-Regular.ttf](fonts/ttf/MissingNuts-Regular.ttf)** and **[.woff2](fonts/woff2/MissingNuts-Regular.woff2)**: the one-color font.

On macOS, open a TTF in Font Book and select **Install**. On Windows, right-click it and select **Install**. The families appear as **Missing Nuts Color** and **Missing Nuts**.

## Font details

| Detail | Missing Nuts Color | Missing Nuts |
| --- | --- | --- |
| PostScript name | `MissingNutsColor-Regular` | `MissingNuts-Regular` |
| Version | 1.000 | 1.000 |
| Weight | 900 | 900 |
| Mapped code points | 291 | 291 |
| Glyphs | 29,581 (mostly per-pair outline layers) | 378 (three poses per capital) |
| Color | COLRv0 with 3 palettes | One color |
| Size as WOFF2 | 835 KB | 28 KB |

Both fonts cover printable ASCII, Latin-1, common Latin Extended-A accents, typographic quotes and dashes. Lowercase letters show their capitals, while the underlying text keeps its spelling for copying, searching and screen readers. `ß` displays as SS. Figures are proportional. Kerning covers 3,440 pairs across every pose, plus 327 three-letter rules that open up punctuation tucked between two letters (L’A, F.V, P.T). See the [complete character map](fonts/characters.json).

### Turns that fit the letter before

Every capital comes in three poses: its own tilt and lift, and two more turned 3° either way (never past 4°) and lifted a little differently. For every glyph that can come before a capital, in each of its poses, the build picks the pose whose left side runs most evenly alongside that glyph's right side at their kerned spacing, so neighbours sit together without wedge-shaped gaps. A doubled letter (LL, MM, OO) never repeats the pose of the one before it. Where poses fit about equally, a fixed draw for that pair decides, so the same letter turns differently from word to word. Both fonts pick poses with a contextual alternates (`calt`) rule, and kerning is measured for every pair of poses.

### How the color font draws

Every glyph has two layers: a black outline-and-shadow layer behind a white face. The black layer is the letter grown by 52 units and swept 196 units straight down, then rounded over so dips and notches fill in one smooth sweep.

A color font paints one letter at a time, so a letter's black layer could cover the letter before it. To prevent that, every letter has a separate black layer for each character that can come before it. Each one is cut back wherever that character's white face sits and joined into its outline. A contextual alternates (`calt`) rule picks the right layer as you type. After narrow punctuation, a layer for the two characters before it keeps the letter two back clear too. Narrow punctuation between two letters or figures (V.K, T’A) stands a full letter height of black, so the outlines on either side meet over or under it in one shape instead of leaving a slot. At the end of a word it keeps its own small outline. The first letter of a word, and anything after a space, keeps its full outline.

`tools/check-color-pairs.py` shapes every pair of 92 characters and every three-character run of 51, plus every capital in each of its three poses before every character and before narrow punctuation: 190,944 runs in all. It measures each black layer against the face of every earlier letter. None of them land on a letter.

**Palettes:** 0 is white on black, 1 is yellow on black, 2 is black on white.

## Web usage

```css
@font-face {
  font-family: "Missing Nuts Color";
  src: url("MissingNutsColor-Regular.woff2") format("woff2");
  font-weight: 900;
  font-display: swap;
}

@font-palette-values --nuts-yellow {
  font-family: "Missing Nuts Color";
  base-palette: 1;
}

.headline {
  font-family: "Missing Nuts Color", sans-serif;
  font-size: 5rem;
  line-height: 1.3;
}

.headline.yellow { font-palette: --nuts-yellow; }
```

Open `examples/index.html` after cloning, or run `python3 -m http.server` from the repo and open `/examples/`. It has an editable sample with size and palette controls, the plain cut and a sample of the character set.

Leave contextual alternates on, which is the default. `font-variant-ligatures: no-contextual` or `font-feature-settings: "calt" 0` switch the per-pair turns and outlines off. Keep `letter-spacing` at 0 for the color font: the outlines are cut for its own spacing. The drop shadow hangs below the baseline, so give it a little more line height than usual.

## iOS usage

Add the TTFs to your target's resources and list them under `UIAppFonts` in Info.plist:

```swift
label.font = UIFont(name: "MissingNutsColor-Regular", size: 48)
label.text = "Snack time"
```

Core Text applies the contextual outlines and color layers automatically.

## Build and verify

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install harfbuzz              # hb-shape, used by the specimen and checks

python tools/build-font.py         # Missing Nuts, three poses per capital
python tools/build-color.py        # Missing Nuts Color, one outline per letter
python tools/build-contextual.py   # per-pair outlines, calt and kerning
python tools/render-specimen.py

python tools/verify-font.py
python tools/check-glyphs.py
python tools/check-color-pairs.py --all-triples --poses   # a few minutes
python tools/check-outline-shape.py --triples
```

Every glyph starts as hand-drawn pen centerlines in `tools/skeletons.py`. The builder stamps each centerline with a rounded-square nib (rounder on curves), cuts terminals flat, gives each letter a small tilt and lift (three poses for each capital), nudges it with a gentle fixed-seed wobble field, softens it and traces it back to TrueType outlines. Spacing comes from each letter's side shapes and kerning from pair profiles. Seeds come from glyph names and timestamps are fixed, so builds are reproducible with the pinned dependencies. No outline is taken from another typeface or traced from an image.

The checks:

- `check-glyphs.py` looks for drawing defects one glyph at a time, every pose included: counters squeezed shut, parts that nearly touch, edges that jog.
- `check-color-pairs.py` checks that no black layer lands on an earlier letter.
- `check-outline-shape.py` looks for spikes and notches where outlines meet, in pairs and (with `--triples`) across narrow punctuation.

## License

Copyright © 2026 Andrew White. Font software is licensed under the **[SIL Open Font License 1.1](OFL.txt)**. Personal and commercial use, embedding, modification, and redistribution are permitted under that license. No Reserved Font Names are declared.
