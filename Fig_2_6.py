# -*- coding: utf-8 -*-
"""Bring the network names of the Chapter 2 schematic into line with the rest.

fig_matrix_graph.pdf labels the seven canonical networks

    Vis  SomMot  DorsAttn  SalVent  Limbic  Cont  Default

while every figure in Chapter 5 uses

    Visual  SomatoMotor  DorsAttn  SalVentAttn  Limbic  Control  Default

Four of the seven differ, which is the inconsistency the thesis is meant to
avoid.  The labels are real text in a vector PDF, so they can be replaced: the
old text is removed by redaction and the new text drawn at the same anchor.

Because three of the new names are longer, they are drawn one point smaller, so
that each label occupies about the same space as before and nothing collides.

The anchor is preserved per label:
  * the rotated column labels of the two matrices all end at the same height,
    so they keep their top edge and grow downwards
  * the horizontal row labels of the two matrices share a right edge, so they
    keep it and grow leftwards
  * every other horizontal label is a node name in the two graph panels and
    keeps its centre

Input  : fig_matrix_graph.pdf   (in this folder)
Output : fig_matrix_graph_fixed.pdf
"""
from pathlib import Path
from collections import Counter
import pymupdf

HERE = Path(__file__).resolve().parent
SRC  = HERE / 'fig_matrix_graph.pdf'
FONT = 'helv'

RENAME = {
    'Vis':      'Visual',
    'SomMot':   'SomatoMotor',
    'DorsAttn': 'DorsAttn',
    'SalVent':  'SalVentAttn',
    'Limbic':   'Limbic',
    'Cont':     'Control',
    'Default':  'Default',
}
SHRINK = 1.0        # points taken off the original size


def collect(page):
    rot, hor = [], []
    for b in page.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            for s in l['spans']:
                t = s['text'].strip()
                if t not in RENAME:
                    continue
                rec = (t, s['bbox'], s['size'], tuple(
                    int(round(c * 255)) for c in pymupdf.sRGB_to_rgb(s['color'])))
                (rot if l['dir'] == (0.0, -1.0) else hor).append(rec)
    return rot, hor


def main():
    doc  = pymupdf.open(SRC)
    page = doc[0]
    rot, hor = collect(page)
    assert rot and hor, 'no network labels found'

    # the matrices' row labels are the horizontal ones sharing a right edge
    right_edges = Counter(round(bb[2], 1) for _, bb, _, _ in hor)
    row_edges = {x for x, n in right_edges.items() if n >= 5}

    for _, bb, _, _ in rot + hor:
        page.add_redact_annot(pymupdf.Rect(bb[0] - 1.2, bb[1] - 1.2,
                                           bb[2] + 1.2, bb[3] + 1.2))
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)

    for text, bb, size, ink in rot:
        new  = RENAME[text]
        fs   = size - SHRINK
        ln   = pymupdf.get_text_length(new, FONT, fs)
        xmid = (bb[0] + bb[2]) / 2
        page.insert_text((xmid - fs * 0.36, bb[1] + ln), new,
                         fontname=FONT, fontsize=fs, rotate=90,
                         color=[c / 255 for c in ink])

    for text, bb, size, ink in hor:
        new = RENAME[text]
        fs  = size - SHRINK
        ln  = pymupdf.get_text_length(new, FONT, fs)
        if round(bb[2], 1) in row_edges:
            x = bb[2] - ln                      # right-aligned row label
        else:
            x = (bb[0] + bb[2]) / 2 - ln / 2    # centred node label
        page.insert_text((x, bb[3] - (bb[3] - bb[1]) * 0.12), new,
                         fontname=FONT, fontsize=fs,
                         color=[c / 255 for c in ink])

    out = HERE / 'fig_matrix_graph_fixed.pdf'
    doc.save(out, garbage=3, deflate=True)
    print(f'{len(rot)} rotated and {len(hor)} horizontal labels replaced '
          f'-> {out.name}')


main()
