"""
CIE 1960 u'v' chrominance encoding / decoding.

Used by the HLG, HDRV and Fraunhofer encoding chains to convert XYZ tristimulus
values into a perceptually-uniform chrominance representation before codec
compression.

MATLAB equivalents
------------------
    rgb2yuv_chain  →  YUVTransform.rgb_to_yuv
    yuv2rgb_chain  →  YUVTransform.yuv_to_rgb

The YUV here is *not* BT.601 or BT.709 YCbCr — it is a luminance Y channel
paired with CIE 1960 u' and v' chrominance values scaled to fit an integer
codec's signal range.  The scale factor uses ``UV_SCALE_DENOMINATOR = 0.62``
from matrices.py.
"""

from __future__ import annotations

import numpy as np

from hdr_framework.space_transform.matrices import (
    LUMA_COEFFICIENTS_REC709,
    RGB_TO_XYZ_REC709,
    UV_SCALE_DENOMINATOR,
    XYZ_TO_RGB_REC709,
)


class YUVTransform:
    """
    CIE 1960 u'v' luminance-chrominance encoding / decoding.

    The encoding chain is:
      1. linear RGB → CIE XYZ
      2. XYZ → Y (luminance) + u', v' (CIE 1960 chrominance)
      3. u', v' are scaled by ``bitdepth_levels / UV_SCALE_DENOMINATOR``
         and rounded to integer-friendly float values

    The decoding chain reverses these steps.

    Usage
    -----
    >>> t = YUVTransform(bitdepth=10)
    >>> yuv = t.rgb_to_yuv(linear_rgb)
    >>> rgb = t.yuv_to_rgb(yuv)
    """

    def __init__(self, bitdepth: int = 10) -> None:
        """
        Parameters
        ----------
        bitdepth:
            Bit depth of the target codec (8 or 10).  Controls the u'v'
            scale factor: ``round(2^bitdepth / UV_SCALE_DENOMINATOR)``.
        """
        self.bitdepth = bitdepth
        self.uv_scale: float = round((2 ** bitdepth) / UV_SCALE_DENOMINATOR)

    # ------------------------------------------------------------------
    # Forward: linear RGB → Y u'v' (YUV)
    # ------------------------------------------------------------------

    def rgb_to_yuv(self, rgb: np.ndarray) -> np.ndarray:
        """
        Convert linear Rec. 709 RGB to CIE 1960 u'v' YUV.

        Parameters
        ----------
        rgb:
            Linear RGB float array, shape ``(H, W, 3)``, dtype coerced to
            float64.  Values should be non-negative (clamp beforehand if
            needed to avoid division by zero in the u'/v' calculation).

        Returns
        -------
        np.ndarray
            YUV array, shape ``(H, W, 3)``, dtype float64.
            Channel 0: Y  (relative luminance, same units as input)
            Channel 1: u' (CIE 1960, scaled)
            Channel 2: v' (CIE 1960, scaled)
        """
        rgb = np.asarray(rgb, dtype=np.float64)

        # Step 1 — linear RGB → CIE XYZ
        xyz = rgb @ RGB_TO_XYZ_REC709.T
        x_cie = xyz[..., 0]
        y_cie = xyz[..., 1]
        z_cie = xyz[..., 2]

        # Step 2 — CIE 1960 u', v' chrominance
        # u' = 4X / (X + 15Y + 3Z),  v' = 9Y / (X + 15Y + 3Z)
        denominator = x_cie + 15.0 * y_cie + 3.0 * z_cie
        # Avoid division by zero (achromatic black)
        safe_denom = np.where(denominator == 0.0, 1.0, denominator)
        u_prime = (4.0 * x_cie) / safe_denom
        v_prime = (9.0 * y_cie) / safe_denom

        # Step 3 — scale chrominance to codec range
        u_scaled = u_prime * self.uv_scale
        v_scaled = v_prime * self.uv_scale

        return np.stack([y_cie, u_scaled, v_scaled], axis=-1)

    # ------------------------------------------------------------------
    # Inverse: Y u'v' (YUV) → linear RGB
    # ------------------------------------------------------------------

    def yuv_to_rgb(self, yuv: np.ndarray) -> np.ndarray:
        """
        Convert CIE 1960 u'v' YUV back to linear Rec. 709 RGB.

        Parameters
        ----------
        yuv:
            YUV float array, shape ``(H, W, 3)``, dtype coerced to float64.
            Channel layout: [Y, u_scaled, v_scaled].

        Returns
        -------
        np.ndarray
            Linear RGB array, shape ``(H, W, 3)``, dtype float64.
        """
        yuv = np.asarray(yuv, dtype=np.float64)

        y_cie    = yuv[..., 0]
        u_scaled = yuv[..., 1]
        v_scaled = yuv[..., 2]

        # Undo chrominance scaling
        u_prime = u_scaled / self.uv_scale
        v_prime = v_scaled / self.uv_scale

        # Recover XYZ from Y, u', v'
        # X = Y * 9u' / (4v'),  Z = Y * (12 - 3u' - 20v') / (4v')
        safe_v = np.where(v_prime == 0.0, 1e-12, v_prime)
        x_cie = y_cie * (9.0 * u_prime) / (4.0 * safe_v)
        z_cie = y_cie * (12.0 - 3.0 * u_prime - 20.0 * v_prime) / (4.0 * safe_v)

        xyz = np.stack([x_cie, y_cie, z_cie], axis=-1)

        # XYZ → linear RGB
        return xyz @ XYZ_TO_RGB_REC709.T

    # ------------------------------------------------------------------
    # Luminance-only helper
    # ------------------------------------------------------------------

    def luminance(self, rgb: np.ndarray) -> np.ndarray:
        """
        Compute Rec. 709 relative luminance Y from linear RGB.

        Equivalent to ``dot(rgb, LUMA_COEFFICIENTS_REC709)`` — provided here
        for convenience so callers don't need to import the coefficients.

        Parameters
        ----------
        rgb:
            Linear RGB array, shape ``(..., 3)``.

        Returns
        -------
        np.ndarray
            Luminance array, shape ``(...,)``, dtype float64.
        """
        rgb = np.asarray(rgb, dtype=np.float64)
        return rgb @ LUMA_COEFFICIENTS_REC709
