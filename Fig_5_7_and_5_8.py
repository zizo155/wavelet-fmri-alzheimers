# -*- coding: utf-8 -*-
"""Bring the two cortical-surface figures into line with the rest of the thesis.

brains_magnitude.png and brains_phase.png come out of MATLAB with two labels
that the thesis no longer uses:

  * the lower row of each pair is labelled "Patients"; Chapter 4 states that the
    two groups are called CN and PT in every table and figure
  * each column header reads "B1  0.01-0.02 Hz" and so on, while the thesis
    names the bands B1, B2 and B3 with no frequency range after them

The figures are raster images, so the text cannot be edited as text.  Both
labels sit on plain white, which makes the change safe: the old text is painted
over and the new text is drawn in the same place, in the same grey, at the same
size.  Nothing else in the image is touched.

Positions are not hard-coded: the script finds the dark text blocks itself and
checks that it found the expected number of them, so it fails loudly rather
than painting over a brain.

Input  : brains_magnitude.png, brains_phase.png   (in this folder)
Output : the same names with the suffix _fixed
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT_PATH = '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'

HEADER_BAND = (0, 110)      # the strip holding the column headers
LABEL_X     = (90, 255)     # the column holding the measure, CN and group labels
DARK        = 170           # anything below this grey level is text


def text_runs_x(mask, gap=25):
    cols = np.where(mask.any(axis=0))[0]
    runs, start, prev = [], cols[0], cols[0]
    for c in cols[1:]:
        if c - prev > gap:
            runs.append((start, prev)); start = c
        prev = c
    runs.append((start, prev))
    return runs


def text_runs_y(mask, gap=5):
    rows = np.where(mask.any(axis=1))[0]
    runs, start, prev = [], rows[0], rows[0]
    for r in rows[1:]:
        if r - prev > gap:
            runs.append((start, prev)); start = r
        prev = r
    runs.append((start, prev))
    return runs


def fit_size(text, target_cap_px):
    """Largest font size whose cap height is at most target_cap_px."""
    for size in range(8, 60):
        f = ImageFont.truetype(FONT_PATH, size)
        box = f.getbbox('H')
        if (box[3] - box[1]) > target_cap_px:
            return ImageFont.truetype(FONT_PATH, size - 1)
    return ImageFont.truetype(FONT_PATH, target_cap_px)


def fix(name):
    im = Image.open(HERE / name).convert('RGB')
    A  = np.array(im.convert('L'))
    px = np.array(im)
    dr = ImageDraw.Draw(im)

    # ---- the three column headers: keep the band name, drop the range -------
    head = A[HEADER_BAND[0]:HEADER_BAND[1], :] < DARK
    blocks = text_runs_x(head)
    assert len(blocks) == 3, f'{name}: expected 3 column headers, found {len(blocks)}'

    y0 = y1 = None
    for k, (xa, xb) in enumerate(blocks):
        rr = np.where(head[:, xa:xb + 1].any(axis=1))[0]
        y0, y1 = rr.min(), rr.max()
        patch = px[y0:y1 + 1, xa:xb + 1].reshape(-1, 3)
        ink = tuple(int(v) for v in patch[patch.sum(axis=1) < 520].mean(axis=0).round())
        dr.rectangle([xa - 6, y0 - 6, xb + 6, y1 + 6], fill=(255, 255, 255))
        font = fit_size('B', y1 - y0)
        label = f'B{k + 1}'
        w = dr.textlength(label, font=font)
        cx = (xa + xb) / 2
        dr.text((cx - w / 2, y0), label, font=font, fill=ink, anchor='la')

    # ---- the group labels: "Patients" becomes "PT" --------------------------
    colmask = A[:, LABEL_X[0]:LABEL_X[1]] < DARK
    found = []
    for ya, yb in text_runs_y(colmask):
        cc = np.where(colmask[ya:yb + 1].any(axis=0))[0]
        found.append((LABEL_X[0] + cc.min(), ya, LABEL_X[0] + cc.max(), yb))

    # the group labels are the ones that end at the same right edge as "CN"
    cn = [b for b in found if (b[2] - b[0]) < 35]          # "CN" is the narrow one
    assert len(cn) == 6, f'{name}: expected 6 CN labels, found {len(cn)}'
    right = cn[0][2]
    group = [b for b in found if b[2] == right and (b[2] - b[0]) >= 35]
    assert len(group) == 6, f'{name}: expected 6 group labels, found {len(group)}'

    cap = cn[0][3] - cn[0][1]
    font = fit_size('H', cap)
    for (xa, ya, xb, yb) in group:
        patch = px[ya:yb + 1, xa:xb + 1].reshape(-1, 3)
        ink = tuple(int(v) for v in patch[patch.sum(axis=1) < 520].mean(axis=0).round())
        dr.rectangle([xa - 6, ya - 6, xb + 6, yb + 6], fill=(255, 255, 255))
        w = dr.textlength('PT', font=font)
        dr.text((right - w, ya), 'PT', font=font, fill=ink, anchor='la')

    out = HERE / name.replace('.png', '_fixed.png')
    im.save(out)
    print(f'{name}: 3 headers and 6 group labels replaced -> {out.name}')


for f in ('brains_magnitude.png', 'brains_phase.png'):
    fix(f)
