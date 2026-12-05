# -*- coding: utf-8 -*-
"""Enlarge the network labels of the two nodal-difference heatmaps, and bring
their names and group labels into line with the rest of the thesis.

The two figures come out of MATLAB on a 935 x 774 pt canvas and are included at
\\textwidth = 429 pt, so everything in them is reduced to 0.46 of its nominal
size: the 6.75 pt network names printed at about 3 pt.  This script rewrites
those labels at a size that survives the reduction, extending the canvas
downwards to make room, and leaves every other element of the figure untouched.

Three changes:
  1. network names redrawn at 16 pt (about 7.4 pt on the printed page)
  2. names changed to the set used in Figure 5.5 and defined in Chapter 4:
     Visual, SomatoMotor, DorsAttn, SalVentAttn, Limbic, Control, Default
  3. the title's "CN minus patients" changed to "CN minus PT", and redrawn
     larger; Chapter 4 states that CN and PT are used in every table and figure

Input  : heatmap_difference_magnitude.pdf, heatmap_difference_phase.pdf
Output : the same names with the suffix _fixed, written next to this script
"""
from pathlib import Path
import pymupdf

HERE = Path(__file__).resolve().parent
SRC  = HERE

RENAME = {                      # old label -> the name used throughout the thesis
    'Vis':      'Visual',
    'SomMot':   'SomatoMotor',
    'DorsAttn': 'DorsAttn',
    'SalVent':  'SalVentAttn',
    'Limbic':   'Limbic',
    'Cont':     'Control',
    'Def':      'Default',
}

NET_SIZE   = 16.0       # network names            (~7.4 pt printed)
HEMI_SIZE  = 16.0       # 'left/right hemisphere'  (~7.4 pt printed)
TITLE_SIZE = 19.0       # figure title             (~8.7 pt printed)
LABEL_TOP  = 699.0      # the labels end just below the axis
FONT       = 'helv'
FONT_I     = 'heit'
FONT_B     = 'hebo'
INK        = (0.15, 0.15, 0.15)


def collect(page):
    """Network names, hemisphere labels and the title, with their boxes."""
    nets, hemis, title = [], [], None
    for b in page.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            for s in l['spans']:
                t = s['text'].strip()
                if not t:
                    continue
                if l['dir'] == (0.0, -1.0) and t in RENAME:
                    nets.append((t, s['bbox']))
                elif 'hemisphere' in t.lower():
                    hemis.append((t, s['bbox']))
                elif 'minus' in t:
                    title = (t, s['bbox'])
    nets.sort(key=lambda r: r[1][0])
    hemis.sort(key=lambda r: r[1][0])
    return nets, hemis, title


def rebuild(name):
    src  = pymupdf.open(SRC / name)
    page = src[0]
    nets, hemis, title = collect(page)
    assert len(nets) == 14, f'expected 14 network labels, found {len(nets)}'
    assert len(hemis) == 2 and title, 'hemisphere labels or title not found'

    # how far down the longest new label will reach
    longest = max(pymupdf.get_text_length(RENAME[t], FONT, NET_SIZE) for t, _ in nets)
    new_h   = LABEL_TOP + longest + 14 + HEMI_SIZE + 10

    # delete the old labels and the old title from the source page itself, so
    # that the superseded text is gone rather than merely painted over: a
    # reader selecting or searching the text must not find "CN minus patients"
    tb = title[1]
    page.add_redact_annot(pymupdf.Rect(0, 691, page.rect.width, page.rect.height))
    page.add_redact_annot(pymupdf.Rect(tb[0] - 4, 0, tb[2] + 4, tb[3] + 1.5))
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)

    out  = pymupdf.open()
    dst  = out.new_page(width=page.rect.width, height=new_h)
    dst.show_pdf_page(pymupdf.Rect(0, 0, page.rect.width, page.rect.height), src, 0)

    for old, bb in nets:
        new  = RENAME[old]
        ln   = pymupdf.get_text_length(new, FONT, NET_SIZE)
        xmid = (bb[0] + bb[2]) / 2
        dst.insert_text((xmid - NET_SIZE * 0.36, LABEL_TOP + ln),
                        new, fontname=FONT, fontsize=NET_SIZE,
                        rotate=90, color=INK)

    y_hemi = LABEL_TOP + longest + 14 + HEMI_SIZE
    for t, bb in hemis:
        ln   = pymupdf.get_text_length(t, FONT_I, HEMI_SIZE)
        xmid = (bb[0] + bb[2]) / 2
        dst.insert_text((xmid - ln / 2, y_hemi), t,
                        fontname=FONT_I, fontsize=HEMI_SIZE, color=INK)

    new_title = title[0].replace('CN minus patients', 'CN minus PT')
    ln = pymupdf.get_text_length(new_title, FONT_B, TITLE_SIZE)
    dst.insert_text(((page.rect.width - ln) / 2, TITLE_SIZE * 0.92),
                    new_title, fontname=FONT_B, fontsize=TITLE_SIZE, color=INK)

    dest = HERE / name.replace('.pdf', '_fixed.pdf')
    out.save(dest, garbage=3, deflate=True)
    print(f'{name}: canvas {page.rect.height:.0f} -> {new_h:.0f} pt, '
          f'title "{new_title[:28]}..."')
    return dest


for f in ('heatmap_difference_magnitude.pdf', 'heatmap_difference_phase.pdf'):
    rebuild(f)
