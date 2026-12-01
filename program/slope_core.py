# DIBUAT OTOMATIS oleh buat_core.py dari analisis.py -- jangan diedit.
# Isinya cari_roi() asli + konstanta pendukung, tanpa open3d.

import math
import numpy as np

KOLOM = (0.38, 0.62)
MARGIN = 8

def cari_roi(depth):
    h, w = depth.shape
    c0, c1 = int(w * KOLOM[0]), int(w * KOLOM[1])
    sub = depth[:, c0:c1].astype(np.float32)
    sub[(sub < 300) | (sub > 3000)] = np.nan
    frac = 1.0 - np.isnan(sub).mean(axis=1)
    med = np.nanmedian(sub, axis=1)
    bawah = h - 1
    while bawah > 0 and frac[bawah] < 0.5:
        bawah -= 1
    atas = bawah
    while atas > 0 and frac[atas - 1] >= 0.5 and abs(med[atas - 1] - med[atas]) < 100:
        atas -= 1
    return atas + MARGIN, bawah - MARGIN + 1, c0, c1
