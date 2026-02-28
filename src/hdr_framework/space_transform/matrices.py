"""
Named constant matrices for generic colour space transformations.

All matrices are float64 numpy arrays.  They are the single source of truth
for every transformation in the framework — no more copy-pasting the same
3×3 numbers into every method file.

Method-specific transfer function constants (PQ, HLG) are NOT stored here;
they live inside their own method modules.

Sources
-------
- Rec. 709 RGB ↔ XYZ  : ITU-R BT.709, D65 illuminant
- XYZ ↔ LMS            : Hunt-Pointer-Estévez (von Kries adaptation)
- L'M'S' ↔ IPT         : Ebner & Fairchild (1998), adapted for BT.709
- BT.601 YCbCr          : ITU-R BT.601 studio-swing (matches MATLAB rgb2ycbcr)
- Rec. 709 luminance    : ITU-R BT.709
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Rec. 709  RGB ↔ XYZ  (D65 illuminant)
# ---------------------------------------------------------------------------
# This matrix appears verbatim in every HDR method in the original MATLAB repo
# (pq_rgb2yuv, hdrv_rgb2yuv, frn_rgb2yuv, rgb2hlguv, pq_rgb2lms,
# transform_srgb2xyz).  Defining it once eliminates all that duplication.

RGB_TO_XYZ_REC709: np.ndarray = np.array(
    [
        [0.4124, 0.3576, 0.1805],
        [0.2126, 0.7152, 0.0722],
        [0.0193, 0.1192, 0.9505],
    ],
    dtype=np.float64,
)

# Inverse — authoritative IEC 61966-2-1 values.
# (The MATLAB repo has minor rounding inconsistencies across files; we use
# the canonical values here.)
XYZ_TO_RGB_REC709: np.ndarray = np.array(
    [
        [ 3.2406, -1.5372, -0.4986],
        [-0.9689,  1.8758,  0.0415],
        [ 0.0557, -0.2040,  1.0570],
    ],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# XYZ ↔ LMS  (Hunt-Pointer-Estévez / von Kries)
# ---------------------------------------------------------------------------
# Used only by the PQ-IPT method (pq_rgb2lms / pq_lms2rgb).

XYZ_TO_LMS: np.ndarray = np.array(
    [
        [ 0.4002,  0.7075, -0.0807],
        [-0.2280,  1.1500,  0.0612],
        [ 0.0000,  0.0000,  0.9184],
    ],
    dtype=np.float64,
)

LMS_TO_XYZ: np.ndarray = np.array(
    [
        [ 1.8502, -1.1383,  0.2384],
        [ 0.3668,  0.6439, -0.0107],
        [ 0.0000,  0.0000,  1.0889],
    ],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# L'M'S' ↔ IPT  (Ebner & Fairchild 1998, BT.709 adaptation)
# ---------------------------------------------------------------------------
# Used only by the PQ-IPT method (pq_lms2ipt / pq_ipt2lms).

LMS_PRIME_TO_IPT: np.ndarray = np.array(
    [
        [ 0.4000,  0.4000,  0.2000],
        [ 4.4550, -4.8510,  0.3960],
        [ 0.8056,  0.3572, -1.1628],
    ],
    dtype=np.float64,
)

IPT_TO_LMS_PRIME: np.ndarray = np.array(
    [
        [1.0000,  0.0976,  0.2052],
        [1.0000, -0.1139,  0.1332],
        [1.0000,  0.0326, -0.6769],
    ],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# BT.601 YCbCr  (studio-swing / limited-range)
# ---------------------------------------------------------------------------
# Matches MATLAB's rgb2ycbcr / ycbcr2rgb exactly.
# Input:  linear RGB in [0, 1]
# Output: YCbCr float with studio-swing ranges
#         Y  ∈ [16/255, 235/255]
#         Cb, Cr ∈ [16/255, 240/255]

RGB_TO_YCBCR_BT601: np.ndarray = np.array(
    [
        [ 65.481, 128.553,  24.966],
        [-37.797, -74.203, 112.000],
        [112.000, -93.786, -18.214],
    ],
    dtype=np.float64,
) / 255.0

YCBCR_OFFSET_BT601: np.ndarray = np.array(
    [16.0, 128.0, 128.0], dtype=np.float64
) / 255.0

# Inverse derived analytically from RGB_TO_YCBCR_BT601
YCBCR_TO_RGB_BT601: np.ndarray = np.linalg.inv(RGB_TO_YCBCR_BT601)

# ---------------------------------------------------------------------------
# Luminance coefficients  (Rec. 709)
# ---------------------------------------------------------------------------
# Y = 0.212656*R + 0.715158*G + 0.072186*B
# (from MATLAB's get_luminance.m, credited to Rafal Mantiuk 2012)

LUMA_COEFFICIENTS_REC709: np.ndarray = np.array(
    [0.212656, 0.715158, 0.072186], dtype=np.float64
)

# ---------------------------------------------------------------------------
# sRGB companding thresholds  (IEC 61966-2-1)
# ---------------------------------------------------------------------------

SRGB_LINEAR_THRESHOLD: float = 0.04045    # sRGB  → linear : cutoff
SRGB_GAMMA_THRESHOLD: float  = 0.0031308  # linear → sRGB  : cutoff
SRGB_ALPHA: float             = 0.055      # shared offset in both directions

# ---------------------------------------------------------------------------
# CIE 1960 u'v' chrominance scale factor
# ---------------------------------------------------------------------------
# multFactor = round(2^bitdepth / UV_SCALE_DENOMINATOR)
# Used in the HLG, HDRV and Fraunhofer encoding chains.

UV_SCALE_DENOMINATOR: float = 0.62
