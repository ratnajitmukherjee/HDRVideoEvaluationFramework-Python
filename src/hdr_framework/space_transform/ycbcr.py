"""
BT.601 YCbCr ↔ RGB colour space conversion (studio-swing / limited-range).

Matches MATLAB's ``rgb2ycbcr`` / ``ycbcr2rgb`` functions exactly, which are
used throughout the MATLAB framework for chroma-subsampled codec preparation.

Input convention
----------------
- Forward  (rgb_to_ycbcr): linear RGB in [0, 1]  →  YCbCr float
  Y  ∈ [16/255, 235/255], Cb/Cr ∈ [16/255, 240/255]
- Inverse  (ycbcr_to_rgb): YCbCr float  →  linear RGB in [0, 1]

Arrays of shape ``(..., 3)`` are accepted; the last axis is the channel axis.
"""

from __future__ import annotations

import numpy as np

from hdr_framework.space_transform.matrices import (
    RGB_TO_YCBCR_BT601,
    YCBCR_OFFSET_BT601,
    YCBCR_TO_RGB_BT601,
)


class YCbCrTransform:
    """
    BT.601 studio-swing YCbCr ↔ linear RGB conversion.

    Equivalent to MATLAB's ``rgb2ycbcr`` / ``ycbcr2rgb`` functions.

    Usage
    -----
    >>> t = YCbCrTransform()
    >>> ycbcr = t.rgb_to_ycbcr(linear_rgb)
    >>> rgb   = t.ycbcr_to_rgb(ycbcr)
    """

    # Expose matrices as attributes for testing / inspection
    rgb_to_ycbcr_matrix: np.ndarray = RGB_TO_YCBCR_BT601
    ycbcr_to_rgb_matrix: np.ndarray = YCBCR_TO_RGB_BT601
    offset: np.ndarray = YCBCR_OFFSET_BT601

    # ------------------------------------------------------------------
    # Forward: linear RGB → YCbCr
    # ------------------------------------------------------------------

    def rgb_to_ycbcr(self, rgb: np.ndarray) -> np.ndarray:
        """
        Convert linear RGB [0, 1] to BT.601 studio-swing YCbCr.

        Parameters
        ----------
        rgb:
            Linear RGB float array, shape ``(..., 3)``, values in [0, 1].
            Dtype is coerced to float64.

        Returns
        -------
        np.ndarray
            YCbCr array, same shape, dtype float64.
            Y  ∈ [16/255, 235/255], Cb/Cr ∈ [16/255, 240/255].
        """
        rgb = np.asarray(rgb, dtype=np.float64)
        return rgb @ self.rgb_to_ycbcr_matrix.T + self.offset

    # ------------------------------------------------------------------
    # Inverse: YCbCr → linear RGB
    # ------------------------------------------------------------------

    def ycbcr_to_rgb(self, ycbcr: np.ndarray) -> np.ndarray:
        """
        Convert BT.601 studio-swing YCbCr back to linear RGB [0, 1].

        Parameters
        ----------
        ycbcr:
            YCbCr float array, shape ``(..., 3)``.
            Dtype is coerced to float64.

        Returns
        -------
        np.ndarray
            Linear RGB array, same shape, dtype float64.
        """
        ycbcr = np.asarray(ycbcr, dtype=np.float64)
        return (ycbcr - self.offset) @ self.ycbcr_to_rgb_matrix.T
