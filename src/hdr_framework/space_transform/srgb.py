"""
sRGB ↔ linear RGB companding (IEC 61966-2-1).

Replaces the three duplicated MATLAB files across the original repo:
  - transform_srgb2xyz.m  (sRGB2linRGB section)
  - transform_xyz2srgb.m  (linRGB2sRGB section)
  - srgb2lin.m / lin2srgb.m (standalone helpers)

All operations are element-wise and broadcast over arbitrary array shapes.
Input arrays are treated as-is (no copy unless the dtype must change).
"""

from __future__ import annotations

import numpy as np

from hdr_framework.space_transform.matrices import (
    SRGB_ALPHA,
    SRGB_GAMMA_THRESHOLD,
    SRGB_LINEAR_THRESHOLD,
)


class SRGBTransform:
    """
    sRGB companding — forward (linear → sRGB) and inverse (sRGB → linear).

    All methods operate on float64 arrays whose values are assumed to lie in
    [0, 1].  Values outside that range are handled gracefully (the piecewise
    formula is applied per-element without clamping, matching MATLAB behaviour).

    Usage
    -----
    >>> transform = SRGBTransform()
    >>> linear = transform.to_linear(srgb_image)
    >>> srgb   = transform.to_srgb(linear_image)
    """

    # ------------------------------------------------------------------
    # IEC 61966-2-1 constants — sourced from matrices.py, exposed here
    # as instance attributes so callers can inspect them if needed.
    # ------------------------------------------------------------------
    linear_threshold: float = SRGB_LINEAR_THRESHOLD   # sRGB → linear cutoff
    gamma_threshold: float  = SRGB_GAMMA_THRESHOLD    # linear → sRGB cutoff
    alpha: float            = SRGB_ALPHA               # shared offset

    # ------------------------------------------------------------------
    # Forward: linear RGB → sRGB
    # ------------------------------------------------------------------

    def to_srgb(self, linear: np.ndarray) -> np.ndarray:
        """
        Apply sRGB gamma companding to a linear-light array.

        Equivalent to MATLAB's ``linRGB2sRGB()`` / ``lin2srgb()``.

        Parameters
        ----------
        linear:
            Linear-light float array, values nominally in [0, 1].
            Any shape and float dtype accepted.

        Returns
        -------
        np.ndarray
            sRGB-encoded array, same shape as ``linear``, dtype float64.

        Notes
        -----
        Piecewise formula (IEC 61966-2-1):
            if V_linear <= 0.0031308:
                V_srgb = 12.92 * V_linear
            else:
                V_srgb = 1.055 * V_linear^(1/2.4) − 0.055
        """
        linear = np.asarray(linear, dtype=np.float64)
        result = np.empty_like(linear)

        low_mask = linear <= self.gamma_threshold
        result[low_mask]  = 12.92 * linear[low_mask]
        result[~low_mask] = (
            (1.0 + self.alpha) * np.power(linear[~low_mask], 1.0 / 2.4) - self.alpha
        )
        return result

    # ------------------------------------------------------------------
    # Inverse: sRGB → linear RGB
    # ------------------------------------------------------------------

    def to_linear(self, srgb: np.ndarray) -> np.ndarray:
        """
        Remove sRGB gamma companding, returning linear-light values.

        Equivalent to MATLAB's ``sRGB2linRGB()`` / ``srgb2lin()``.

        Parameters
        ----------
        srgb:
            sRGB-encoded float array, values nominally in [0, 1].
            Any shape and float dtype accepted.

        Returns
        -------
        np.ndarray
            Linear-light array, same shape as ``srgb``, dtype float64.

        Notes
        -----
        Piecewise formula (IEC 61966-2-1):
            if V_srgb <= 0.04045:
                V_linear = V_srgb / 12.92
            else:
                V_linear = ((V_srgb + 0.055) / 1.055) ^ 2.4
        """
        srgb = np.asarray(srgb, dtype=np.float64)
        result = np.empty_like(srgb)

        low_mask = srgb <= self.linear_threshold
        result[low_mask]  = srgb[low_mask] / 12.92
        result[~low_mask] = np.power(
            (srgb[~low_mask] + self.alpha) / (1.0 + self.alpha), 2.4
        )
        return result
