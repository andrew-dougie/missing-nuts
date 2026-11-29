"""Contextual black layers for Missing Nuts Color.

A color font draws each letter's black outline-and-shadow layer and then its
white face, one letter at a time, so a letter's black layer can paint over the
face of the letter before it (W's arm shadow over L's foot). This step gives
every letter a version of its black layer for each kind of letter that can come
before it:

  - trimmed wherever the previous letter's white face sits, so no face is ever
    covered, and
  - bridged into the previous letter's black, so the two outlines merge into one
    smooth shape with no notch or pocket between them, like hand-made lettering.

A `calt` rule picks the right version from the previous letter. The first
letter of a word, and anything after a space, keeps the plain layer. Previous
letters are grouped by the shape of their right side, so letters that look the
same from the right share versions. Accented letters reuse their base letter's
versions plus their accent's own black layer.

Capitals come in three poses, and the plain font's `turn` lookup (build/turns.fea)
picks each one's pose from the glyph before it. That lookup runs first here too,
and black layers are made only for the poses that can actually follow each kind
of previous letter (build/turns.json).
"""
from pathlib import Path
import hashlib, importlib.util, json, math, sys
import numpy as np, cv2
from skimage.measure import find_contours
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.colorLib.builder import buildCOLR
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('bc', ROOT / 'tools/build-color.py')
bc = importlib.util.module_from_spec(spec); spec.loader.exec_module(bc)

COLOR = ROOT / 'fonts/ttf/MissingNutsColor-Regular.ttf'
BRIDGE = bc.HULL     # two letters' outlines merge with the same big rolling ball as each letter's own
TRIM = 3             # keep this much clear of the previous face, so its edge stays crisp
SEAM = 8             # bridging fill tucks this far under both black layers
TOL = 10             # right sides within this many units count as the same shape
CHARS = ('ABCDEFGHIJKLMNOPQRSTUVWXYZÆŒØÐÞ0123456789'
         '.,!?\'"‘’“”:;-&()/%$@#*')
X0, X1, Y0, Y1 = -1100, 1400, -700, 1200     # working canvas in font units, origin = this letter's origin
SC = 0.5                                     # raster pixels per unit (2-unit pixels are plenty for a blurred outline)
JX0, JX1 = -700, 600                         # columns where two neighbours' layers can meet
MIDS = '.,:;!\'"’”‘“-'                       # narrow punctuation that stands full height between letters
# a pillar's sides stop a little inside the letters' black (cap height + outline is 752,
# baseline - drop - outline is -248), so a letter that bounces or turns never has it poking
# out beside it; its top and bottom dome out by PILLAR_DOME in the middle, filling the nick
# where the rounding from the letters on either side meets over it
PILLAR_TOP, PILLAR_BOTTOM, PILLAR_DOME = 690, -200, 45


def polys(gs, name):
    rec = DecomposingRecordingPen(gs); gs[name].draw(rec)
    return bc.flatten(rec)


def raster(ps, dx=0):
    m = np.zeros((int((Y1 - Y0) * SC), int((X1 - X0) * SC)), np.uint8)
    if ps:
        cv2.fillPoly(m, [np.round(np.array([((x + dx - X0) * SC, (Y1 - y) * SC) for x, y in p]) * 4).astype(np.int32) for p in ps],
                     1, cv2.LINE_8, shift=2)
    return m


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def trace(mask):
    field = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2 * SC)
    out = []
    for c in find_contours(field, .5):
        xy = np.stack([X0 + c[:, 1] / SC, Y1 - c[:, 0] / SC], 1)[:-1]
        if len(xy) < 8: continue
        simp = cv2.approxPolyDP(xy.astype(np.float32).reshape(-1, 1, 2), 1.2, True).reshape(-1, 2)
        poly = [(int(round(a)), int(round(b))) for a, b in simp]
        poly = [p for i, p in enumerate(poly) if p != poly[i - 1]]
        if len(poly) >= 3 and abs(bc.area(poly)) > 40: out.append(poly)
    fixed = []
    for i, c in enumerate(out):
        inside = sum(1 for j, o in enumerate(out) if j != i and
                     cv2.pointPolygonTest(np.array(o, np.float32), (float(c[0][0]), float(c[0][1])), False) > 0)
        if (inside % 2 == 0) != (bc.area(c) < 0): c = c[::-1]
        fixed.append(c)
    return fixed


def ttglyph(contours):
    pen = TTGlyphPen(None)
    for c in contours:
        pen.moveTo(c[0])
        for p in c[1:]: pen.lineTo(p)
        pen.closePath()
    return pen.glyph()


def read_kerning(f):
    """Base-letter kerning pairs (accented letters follow their base)."""
    kern = {}
    for lk in f['GPOS'].table.LookupList.Lookup:
        if lk.LookupType != 2: continue          # pairs only; contextual spacing is read from build/
        for st in lk.SubTable:
            if getattr(st, 'Format', 0) == 1 and hasattr(st, 'PairSet'):
                for g1, ps in zip(st.Coverage.glyphs, st.PairSet):
                    for r in ps.PairValueRecord:
                        kern[(g1, r.SecondGlyph)] = r.Value1.XAdvance if r.Value1 else 0
            elif getattr(st, 'Format', 0) == 2:
                c1 = st.ClassDef1.classDefs; c2 = st.ClassDef2.classDefs
                firsts = st.Coverage.glyphs
                inv2 = {}
                for g, c in c2.items(): inv2.setdefault(c, []).append(g)
                for g1 in firsts:
                    row = st.Class1Record[c1.get(g1, 0)]
                    for c, rec in enumerate(row.Class2Record):
                        v = rec.Value1.XAdvance if rec.Value1 else 0
                        if v and c in inv2:
                            for g2 in inv2[c]: kern[(g1, g2)] = v
    return kern


def right_profile(ps, adv):
    rows = {}
    for p in ps:
        for (x0, y0), (x1, y1) in zip(p, p[1:] + p[:1]):
            for y in range(int(math.ceil(min(y0, y1) / 10)) * 10, int(max(y0, y1)) + 1, 10):
                if y0 == y1: continue
                x = x0 + (x1 - x0) * (y - y0) / (y1 - y0)
                rows[y] = max(rows.get(y, -1e9), x)
    return {y: adv - x for y, x in rows.items()}


def same_side(a, b):
    for y in set(a) | set(b):
        if (y in a) != (y in b): return False
        if abs(a[y] - b[y]) > TOL: return False
    return True


def main():
    f = TTFont(COLOR)
    gs, cmap = f.getGlyphSet(), f.getBestCmap()
    glyf, hmtx = f['glyf'], f['hmtx']
    kern = read_kerning(f)
    turns = json.loads((ROOT / 'build/turns.json').read_text())
    pick, forms = turns['pick'], turns['forms']
    bases = [cmap[ord(c)] for c in CHARS if ord(c) in cmap]          # glyphs as typed
    names = bases + [g for n in bases for g in forms.get(n, [])]       # ...and every pose
    def form_of(base, k):
        return base if not k else f'{base}.p{k}'
    adv = {n: hmtx[n][0] for n in f.getGlyphOrder()}
    face = {n: polys(gs, n) for n in names}
    back = {n: polys(gs, n + '.back') for n in names}

    # accented letters: base glyph + accent component
    accented = {}
    for n in f.getGlyphOrder():
        g = glyf[n]
        if g.isComposite() and not n.endswith('.back') and n + '.back' in glyf:
            comps = [c.glyphName for c in g.components]
            if comps and comps[0] in names and len(comps) == 2:
                accented[n] = (comps[0], g.components[1])

    # group previous letters by the shape of their right side (face and black layer)
    profiles = {n: (right_profile(face[n], adv[n]), right_profile(back[n], adv[n])) for n in names}
    classes = []
    for n in names:
        for cl in classes:
            r = cl[0]
            if same_side(profiles[n][0], profiles[r][0]) and same_side(profiles[n][1], profiles[r][1]):
                cl.append(n); break
        else:
            classes.append([n])
    print(f'{len(names)} letters and marks -> {len(classes)} right-side shapes')

    # Narrow punctuation between two letters or figures stands a full letter height of
    # black (a "pillar" over its own outline's width), and the letters on both sides
    # merge into it. Otherwise each letter's outline merges only into the glyph right
    # before it, and over or under the punctuation the black on either side stops just
    # short, leaving a slot of background (V.K, T’A). calt picks the pillar only when a
    # letter or figure follows, so "WORD." keeps a small outline round its full stop.
    solid_bases = {cmap[ord(c)] for c in CHARS if c.isalnum() and ord(c) in cmap}
    solid = {n for n in names if n.split('.')[0] in solid_bases}
    mids = [cmap[ord(c)] for c in MIDS if ord(c) in cmap]
    def pillar(n):
        m = raster(back[n])
        x0 = min(x for c in back[n] for x, _ in c); x1 = max(x for c in back[n] for x, _ in c)
        r = 40                                    # round the block's corners like the outline's
        box = np.zeros_like(m)
        cols = np.arange(int((x0 + r - X0) * SC), int((x1 - r - X0) * SC))
        u = (X0 + cols / SC - (x0 + x1) / 2) / ((x1 - x0) / 2 - r)      # -1..1 across the pillar
        dome = PILLAR_DOME * np.clip(1 - u * u, 0, 1)
        for c, d in zip(cols, dome):
            box[int((Y1 - (PILLAR_TOP + d) + r) * SC):int((Y1 - (PILLAR_BOTTOM - d) - r) * SC), c] = 1
        return trace(m | cv2.dilate(box, disk(int(r * SC))))
    pillar_cs = {n: pillar(n) for n in mids}
    def black_before(m, R):
        """The black a glyph before R draws: a pillar when it's narrow punctuation and R
        is a letter or figure."""
        return pillar_cs[m] if m in pillar_cs and R in solid else back[m]

    k_trim = disk(max(1, int(round(TRIM * SC))))
    k_seam = disk(max(1, int(round(SEAM * SC))))
    c0, c1 = int((JX0 - X0) * SC), int((JX1 - X0) * SC)
    xs = X0 + (np.arange(int((X1 - X0) * SC)) + .5) / SC
    def join(Rb, Pf, Pb, clamp):
        """This letter's black layer (Rb) merged into the black of the glyphs
        before it (Pb) and kept clear of their white faces (Pf). The bridging
        fill never reaches left of x = clamp (font units, this letter's origin
        at 0), so it can't touch anything further back."""
        Pf = cv2.dilate(Pf, k_trim)
        U = Rb | Pb
        # Close the union (outside the window counts as empty, so a layer cut
        # off at the window's edge doesn't leave a slab of fill behind there).
        closed = np.zeros_like(U)
        closed[:, c0:c1] = bc.close_round(bc.fill_pockets(U[:, c0:c1], bc.POCKET * SC, bc.ROOF * SC), BRIDGE * SC)
        fill = closed & (1 - U)
        fill[:, xs < clamp] = 0
        # overlap both black layers a little, so no hairline of background
        # shows along the seam between two separately drawn shapes
        fill = cv2.dilate(fill, k_seam) & (closed | U)
        new = Rb | fill
        # where this layer only touches the previous black edge to edge, tuck it
        # under that black a little too, for the same reason
        new |= cv2.dilate(new, k_seam) & Pb
        return new & (1 - Pf)

    variants = {}        # (target, class index) -> back glyph name
    backs_by_hash = {}
    new_glyphs, width_of = {}, {}
    # the poses each typed glyph can take after each class of previous glyph
    after = {(R, ci): sorted({form_of(R, pick.get(m, {}).get(R, 0)) for m in members})
             for R in bases for ci, members in enumerate(classes)}
    for R in names:
        Rb = raster(back[R])
        for ci, members in enumerate(classes):
            if R not in after[(R.split('.')[0], ci)]:
                continue
            Lf = np.zeros_like(Rb); Lb = None
            for m in members:
                dx = -(adv[m] + kern.get((m, R), 0))
                Lf |= raster(face[m], dx)
                b = raster(black_before(m, R), dx)
                Lb = b if Lb is None else (Lb & b)
            new = join(Rb, Lf, Lb, -min(adv[m] + kern.get((m, R), 0) for m in members))
            if int((new ^ Rb).sum()) < 20:
                continue
            h = hashlib.md5(np.packbits(new).tobytes()).hexdigest()
            key = (R, h)
            if key not in backs_by_hash:
                bname = f'{R}.c{len([k for k in backs_by_hash if k[0] == R])}.back'
                backs_by_hash[key] = bname
                new_glyphs[bname] = trace(new); width_of[bname] = adv[R]
            variants[(R, ci)] = backs_by_hash[key]
        sys.stdout.write('.'); sys.stdout.flush()
    print()
    # each pillar, merged into the glyph before it like any other layer
    pillar_variants = {}                                # (punctuation, class index) -> back glyph name
    accents_of = {}
    for A, (b, _) in accented.items(): accents_of.setdefault(b, []).append(A)
    for M in mids:
        Mb = raster(pillar_cs[M])
        for ci, members in enumerate(classes):
            Lf = np.zeros_like(Mb); Lb = None
            for m in members:
                dx = -(adv[m] + kern.get((m, M), 0))
                Lf |= raster(face[m], dx)
                for A in accents_of.get(m, []):     # a pillar reaches down by Ç's cedilla
                    Lf |= raster(polys(gs, A), -(adv[A] + kern.get((m, M), 0)))
                b = raster(back[m], dx)
                Lb = b if Lb is None else (Lb & b)
            new = join(Mb, Lf, Lb, -min(adv[m] + kern.get((m, M), 0) for m in members))
            h = hashlib.md5(np.packbits(new).tobytes()).hexdigest()
            if (M, h) not in backs_by_hash:
                bname = f'{M}.q{len([k for k in backs_by_hash if k[0] == M])}.back'
                backs_by_hash[(M, h)] = bname
                new_glyphs[bname] = trace(new); width_of[bname] = adv[M]
            pillar_variants[(M, ci)] = backs_by_hash[(M, h)]
    # and at the start of a word (or after a space), before a letter
    for M in mids:
        bname = f'{M}.q.back'
        new_glyphs[bname] = pillar_cs[M]; width_of[bname] = adv[M]
    print(f'{len(pillar_variants)} pillars over punctuation between letters')
    n_backs = len(new_glyphs)

    # accent black layers (accent alone), for accented letters' variants
    acc_backs = {}
    for A, (base, comp) in accented.items():
        mp = polys(gs, comp.glyphName)
        mp = [[(x + comp.x, y + comp.y) for x, y in p] for p in mp]
        above = min(y for p in mp for _, y in p) > 300
        # keep an accent's black above the cap line (or below the baseline for a
        # cedilla), where it can only meet its own letter
        m = raster(bc.back_layer(mp))
        ys = Y1 - (np.arange(m.shape[0]) + .5) / SC
        m[(ys < 722) if above else (ys > 30), :] = 0
        acc_backs[A + '.acc'] = trace(m)

    # ---- assemble glyphs and color layers
    order = list(f.getGlyphOrder())
    layers = {}
    colr = f['COLR']
    for name, rec in colr.ColorLayers.items():
        layers[name] = [(l.name, l.colorID) for l in rec]

    def add_glyph(name, g, width):
        glyf[name] = g; glyf[name].recalcBounds(glyf)
        hmtx[name] = (width, getattr(glyf[name], 'xMin', 0) if glyf[name].numberOfContours else 0)
        order.append(name)

    for bname, cs in new_glyphs.items():
        add_glyph(bname, ttglyph(cs), width_of[bname])
    for aname, cs in acc_backs.items():
        add_glyph(aname, ttglyph(cs), adv[aname[:-4]])

    def composite_of(src):
        pen = TTGlyphPen(glyf); pen.addComponent(src, (1, 0, 0, 1, 0, 0)); return pen.glyph()

    cls_of_base = {n: ci for ci, cl in enumerate(classes) for n in cl}
    base_of = {A: b for A, (b, _) in accented.items()}
    subs = {ci: {} for ci in range(len(classes))}     # class -> {target: variant}
    variant_of = {}                                    # base glyph -> its variant glyphs
    for (R, ci), bname in variants.items():
        vname = f'{R}.v{ci}'
        add_glyph(vname, composite_of(R), adv[R])
        layers[vname] = [(bname, 1), (R, 0)]
        subs[ci][R] = vname
        variant_of.setdefault(R, []).append(vname)
    pillar_subs = {ci: {} for ci in range(len(classes))}
    for (M, ci), bname in pillar_variants.items():
        vname = f'{M}.q{ci}'
        add_glyph(vname, composite_of(M), adv[M])
        layers[vname] = [(bname, 1), (M, 0)]
        pillar_subs[ci][M] = vname
        variant_of.setdefault(M, []).append(vname)
    pillar_start = {}
    for M in mids:
        vname = f'{M}.q'
        add_glyph(vname, composite_of(M), adv[M])
        layers[vname] = [(f'{M}.q.back', 1), (M, 0)]
        pillar_start[M] = vname
        variant_of.setdefault(M, []).append(vname)
    for A, (base, comp) in accented.items():
        for ci in range(len(classes)):
            if (base, ci) in variants:
                vname = f'{A}.v{ci}'
                add_glyph(vname, composite_of(A), adv[A])
                layers[vname] = [(variants[(base, ci)], 1), (A + '.acc', 1), (A, 0)]
                subs[ci][A] = vname
                variant_of.setdefault(A, []).append(vname)

    xmin = lambda cs: min(x for c in cs for x, _ in c) if cs else 1e9
    xmax = lambda cs: max(x for c in cs for x, _ in c) if cs else -1e9

    # Accents after accents: when the previous glyph has a face above the cap line
    # (an accent, a slash), trim this letter's accent layer around it too.
    face_full = {}
    def full_face(n):
        if n not in face_full: face_full[n] = polys(gs, n)
        return face_full[n]
    acc_mask = {A: raster(acc_backs[A + '.acc']) for A in accented}
    special = {}                                      # context glyph -> {target: variant}
    contexts = list(names) + list(accented)
    pose_of = lambda g: int(g.rsplit('.p', 1)[1]) if '.p' in g else 0
    box = lambda cs: (xmin(cs), min(y for c in cs for _, y in c), xmax(cs), max(y for c in cs for _, y in c)) if cs else None
    acc_box = {A: box(acc_backs[A + '.acc']) for A in accented}
    face_box = {}
    for A, (base, comp) in accented.items():
        for L in contexts:
            Lb = base_of.get(L, L)
            # only the pose this accented letter actually takes after L
            if pick.get(Lb, {}).get(base.split('.')[0], 0) != pose_of(base):
                continue
            dx = -(adv[L] + kern.get((Lb, base), 0))
            if L not in face_box: face_box[L] = box(full_face(L))
            fb, ab = face_box[L], acc_box[A]
            if not fb or not ab or fb[2] + dx + 10 < ab[0] or fb[0] + dx - 10 > ab[2] \
                    or fb[3] + 10 < ab[1] or fb[1] - 10 > ab[3]:
                continue
            Lf = cv2.dilate(raster(full_face(L), dx), k_trim)
            if int((acc_mask[A] & Lf).sum()) <= 3:
                continue
            ci = cls_of_base[Lb]
            letter_back = variants.get((base, ci), base + '.back')
            aname = f'{A}.acc.x{len(special.get(L, {}))}{order.index(L)}'
            add_glyph(aname, ttglyph(trace(acc_mask[A] & (1 - Lf))), adv[A])
            vname = f'{A}.w{order.index(L)}'
            add_glyph(vname, composite_of(A), adv[A])
            layers[vname] = [(letter_back, 1), (aname, 1), (A, 0)]
            special.setdefault(L, {})[A] = vname
            variant_of.setdefault(A, []).append(vname)
    print(f'{sum(len(v) for v in special.values())} accent-after-accent fixes')

    # Two back: narrow punctuation lets the letters on either side come close
    # (L’A, F.V), so this letter's black layer can reach the face two letters
    # back, and the plain font opens some of these up. Those letters get a layer
    # built for both glyphs before it, chosen by the two glyphs before it.
    tri_extra = {}
    tp = ROOT / 'build/kern-triples.json'
    if tp.exists():
        for t, m, r, e in json.loads(tp.read_text()): tri_extra[(t, m, r)] = e
    black_of = lambda R, ci: variants.get((R, ci), R + '.back')
    contours_of = lambda b: new_glyphs[b] if b in new_glyphs else back[b[:-5]]
    face_xmax = {n: xmax(face[n]) for n in names}
    tri_backs, tri_by_hash, tri_subs = {}, {}, {}      # (T, M) -> {target: variant}
    bx_of, mask_of, Rb_of = {}, {}, {}
    for T in names:                       # every pose of the glyph two back...
        pT = pick.get(T, {})
        for Mb in bases:                  # ...the pose the next glyph takes after it...
            M = form_of(Mb, pT.get(Mb, 0))
            ci = cls_of_base[M]
            pM = pick.get(M, {})
            for Rb_ in bases:             # ...and the pose this one takes after that
                R = form_of(Rb_, pM.get(Rb_, 0))
                b = black_of(R, ci)
                extra = tri_extra.get((T, M, R), 0)
                dxM = -(adv[M] + kern.get((M, R), 0) + extra)
                dxT = dxM - (adv[T] + kern.get((T, M), 0))
                if not extra:
                    # spacing as in the pair: the pair's layer is right unless it
                    # reaches the face two back
                    if b not in bx_of: bx_of[b] = xmin(contours_of(b))
                    if bx_of[b] >= dxT + face_xmax[T]: continue
                    if b not in mask_of: mask_of[b] = raster(contours_of(b))
                    if int((mask_of[b] & cv2.dilate(raster(face[T], dxT), k_trim)).sum()) <= 3: continue
                # Build this letter's layer for both glyphs before it, where they
                # actually sit. When the punctuation is opened up (L’A) the pair's
                # layer was made for it sitting closer, so it must not be reused.
                if R not in Rb_of: Rb_of[R] = raster(back[R])
                Rb = Rb_of[R]
                new = join(Rb, raster(face[M], dxM) | raster(face[T], dxT),
                           raster(black_before(M, R), dxM) | raster(back[T], dxT), dxT)
                h = hashlib.md5(np.packbits(new).tobytes()).hexdigest()
                if (R, h) not in tri_by_hash:
                    bname = f'{R}.t{len([k for k in tri_by_hash if k[0] == R])}.back'
                    tri_by_hash[(R, h)] = bname
                    tri_backs[bname] = trace(new); width_of[bname] = adv[R]
                tri_subs.setdefault((T, M), {})[R] = tri_by_hash[(R, h)]
    for bname, cs in tri_backs.items():
        add_glyph(bname, ttglyph(cs), width_of[bname])
    tri_variant = {}                                   # (T, M) -> {target glyph: variant glyph}
    nx = {}
    def xname(g):
        nx[g] = nx.get(g, -1) + 1
        return f'{g}.x{nx[g]}'
    for (T, M), m in tri_subs.items():
        out = tri_variant.setdefault((T, M), {})
        for R, bname in m.items():
            v = xname(R); add_glyph(v, composite_of(R), adv[R])
            layers[v] = [(bname, 1), (R, 0)]
            out[R] = v; variant_of.setdefault(R, []).append(v)
            for A, (base, comp) in accented.items():
                if base != R: continue
                acc = layers[special[M][A]][1][0] if A in special.get(M, {}) else A + '.acc'
                v = xname(A); add_glyph(v, composite_of(A), adv[A])
                layers[v] = [(bname, 1), (acc, 1), (A, 0)]
                out[A] = v; variant_of.setdefault(A, []).append(v)
    print(f'{len(tri_backs)} two-back layers for {sum(len(v) for v in tri_subs.values())} letter triples')

    f.setGlyphOrder(order)
    f['maxp'].numGlyphs = len(order)
    f['COLR'] = buildCOLR(layers, version=0)

    # ---- calt: pick each letter's black layer from the letter before it
    cls_of = cls_of_base
    ctx = {ci: [] for ci in range(len(classes))}
    for n in list(names) + list(accented):
        ci = cls_of.get(base_of.get(n, n))
        if ci is None: continue
        ctx[ci] += [n] + variant_of.get(n, [])
    fea = ['languagesystem DFLT dflt;', 'languagesystem latn dflt;',
           (ROOT / 'build/turns.fea').read_text()]       # each capital's pose, picked first
    fam_of = {}
    for A, b in base_of.items():
        fam_of.setdefault(b, []).append(A)
    def every_form(g):
        out = [g] + variant_of.get(g, [])
        for A in fam_of.get(g, []):
            out += [A] + variant_of.get(A, [])
        return out
    tri_rules = []
    for k, ((T, M), m) in enumerate(tri_variant.items()):
        fea.append(f'lookup tri{k} {{ sub [{" ".join(m)}] by [{" ".join(m.values())}]; }} tri{k};')
        tri_rules.append(f'    sub [{" ".join(every_form(T))}] [{" ".join([M] + variant_of.get(M, []))}] [{" ".join(m)}]\' lookup tri{k};')
    for ci, m in subs.items():
        if not m: continue
        src = ' '.join(m); dst = ' '.join(m.values())
        fea.append(f'lookup after{ci} {{ sub [{src}] by [{dst}]; }} after{ci};')
    for L, m in special.items():
        fea.append(f'lookup after_{order.index(L)} {{ sub [{" ".join(m)}] by [{" ".join(m.values())}]; }} after_{order.index(L)};')
    for ci, m in pillar_subs.items():
        if m: fea.append(f'lookup pillar{ci} {{ sub [{" ".join(m)}] by [{" ".join(m.values())}]; }} pillar{ci};')
    fea.append(f'lookup pillar_start {{ sub [{" ".join(pillar_start)}] by [{" ".join(pillar_start.values())}]; }} pillar_start;')
    # what can follow: letters and figures in any pose, before their own black is picked
    ahead = ' '.join(sorted(solid) + sorted(A for A in accented if base_of[A] in solid))
    fea.append('feature calt {')
    fea.append('  lookup turn;')
    # extension lookups: with three poses per capital these outgrow 16-bit offsets
    fea.append('  lookup pick_black useExtension {')
    fea += tri_rules
    for L, m in special.items():
        fea.append(f'    sub [{" ".join([L] + variant_of.get(L, []))}] [{" ".join(m)}]\' lookup after_{order.index(L)};')
    for ci, m in pillar_subs.items():
        if not m or not ctx[ci]: continue
        fea.append(f'    sub [{" ".join(ctx[ci])}] [{" ".join(m)}]\' lookup pillar{ci} [{ahead}];')
    # no glyph before it that has its own pillar (start of a word, after a space)
    fea.append(f'    sub [{" ".join(pillar_start)}]\' lookup pillar_start [{ahead}];')
    for ci, m in subs.items():
        if not m or not ctx[ci]: continue
        fea.append(f'    sub [{" ".join(ctx[ci])}] [{" ".join(m)}]\' lookup after{ci};')
    fea.append('  } pick_black;')
    fea.append('} calt;')
    # ---- kern: same pairs, with every variant kerning like its base
    groups = {}
    fam = {}
    for A, b in base_of.items():
        fam.setdefault(b, []).append(A)
    def group(g):
        if g not in groups:
            groups[g] = f'@k{len(groups)}'
            members = [g] + variant_of.get(g, [])
            for A in fam.get(g, []):
                members += [A] + variant_of.get(A, [])
            fea.append(f'{groups[g]} = [{" ".join(members)}];')
        return groups[g]
    pair_lines = [f'    pos {group(a)} {group(b)} {v};' for (a, b), v in sorted(kern.items())
                  if a not in base_of and b not in base_of]
    # the plain font's punctuation spacing in context (L’A, F.V), for every variant
    tri_pos = {}
    for (t, m, r), e in tri_extra.items():
        tri_pos.setdefault((t, m, e), []).append(r)
    punct_lines = [f'    pos {group(t)} {group(m)}\' <0 0 {e} 0> [{" ".join(group(r) for r in rs)}];'
                   for (t, m, e), rs in sorted(tri_pos.items())]
    fea.append('feature kern {')
    fea += ['  lookup kern_pairs useExtension {'] + pair_lines + ['  } kern_pairs;']
    fea += ['  lookup kern_punct useExtension {'] + punct_lines + ['  } kern_punct;']
    fea.append('} kern;')
    (ROOT / 'build/contextual.fea').write_text('\n'.join(fea))      # for debugging the rules
    if 'GSUB' in f: del f['GSUB']
    del f['GPOS']
    addOpenTypeFeaturesFromString(f, '\n'.join(fea))
    f.recalcTimestamp = False
    f.save(COLOR)
    w = TTFont(COLOR); w.recalcTimestamp = False; w.flavor = 'woff2'
    w.save(ROOT / 'fonts/woff2/MissingNutsColor-Regular.woff2')
    print(f'{n_backs} trimmed black layers, {sum(len(v) for v in variant_of.values())} contextual glyphs, '
          f'{len(order)} glyphs in all; {COLOR.stat().st_size // 1024} KB TTF')


if __name__ == '__main__':
    main()
