"""
Luminance computation utilities.

Replaces MATLAB's ``get_luminance.m`` (credited to Rafal Mantiuk 2012).
All functions operate on linear-light floating-point arrays.
"""

from __future__ import annotations

import numpy as np

from hdr_framework.space_transform.matrices import LUMA_COEFFICIENTS_REC709


def get_luminance(rgb: np.ndarray) -> np.ndarray:
    """
    Compute Rec. 709 relative luminance from linear RGB.

    Y = 0.212656·R + 0.715158·G + 0.072186·B

    Parameters
    ----------
    rgb:
        Linear RGB array, shape ``(..., 3)``.  Values must be in linear
        light (i.e. sRGB companding already removed).

    Returns
    -------
    np.ndarray
        Luminance array, shape ``(...,)``, dtype float64.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    return rgb @ LUMA_COEFFICIENTS_REC709


def luminance_to_channel(rgb: np.ndarray) -> np.ndarray:
    """
    Return a 3-channel array where all channels hold the luminance value.

    Useful for greyscale-luminance visualisation or metric computation.

    Parameters
    ----------
    rgb:
        Linear RGB array, shape ``(H, W, 3)``.

    Returns
    -------
    np.ndarray
        Shape ``(H, W, 3)``, dtype float64, with Y replicated across channels.
    """
    lum = get_luminance(rgb)          # (H, W)
    return np.stack([lum, lum, lum], axis=-1)
