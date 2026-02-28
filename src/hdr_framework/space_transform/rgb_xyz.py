"""
RGB ↔ XYZ ↔ LMS colour space conversions (Rec. 709, D65 illuminant).

Replaces the duplicated matrix-multiply blocks that appear verbatim in every
MATLAB method file (pq_rgb2yuv, hdrv_rgb2yuv, frn_rgb2yuv, rgb2hlguv,
pq_rgb2lms, transform_srgb2xyz, …).

All conversions operate on float64 arrays of shape (H, W, 3) or any shape
whose last axis has length 3.
"""

from __future__ import annotations

import numpy as np

from hdr_framework.space_transform.matrices import (
    LMS_TO_XYZ,
    RGB_TO_XYZ_REC709,
    XYZ_TO_LMS,
    XYZ_TO_RGB_REC709,
)


class RGBXYZTransform:
    """
    Linear Rec. 709 RGB ↔ CIE XYZ ↔ LMS (Hunt-Pointer-Estévez) conversions.

    All methods accept arrays of shape ``(..., 3)`` and return the same shape.
    Inputs are not clamped — apply :func:`~hdr_framework.util.exr_io.clamp_image`
    beforehand if needed.

    Usage
    -----
    >>> t = RGBXYZTransform()
    >>> xyz = t.rgb_to_xyz(linear_rgb)
    >>> lms = t.xyz_to_lms(xyz)
    >>> back = t.xyz_to_rgb(xyz)
    """

    # ------------------------------------------------------------------
    # Matrices exposed as attributes for inspection / testing
    # ------------------------------------------------------------------
    rgb_to_xyz_matrix: np.ndarray = RGB_TO_XYZ_REC709
    xyz_to_rgb_matrix: np.ndarray = XYZ_TO_RGB_REC709
    xyz_to_lms_matrix: np.ndarray = XYZ_TO_LMS
    lms_to_xyz_matrix: np.ndarray = LMS_TO_XYZ

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_matrix(matrix: np.ndarray, image: np.ndarray) -> np.ndarray:
        """Matrix-multiply ``matrix`` (3×3) by each pixel triple in ``image``."""
        image = np.asarray(image, dtype=np.float64)
        return image @ matrix.T

    # ------------------------------------------------------------------
    # RGB ↔ XYZ
    # ------------------------------------------------------------------

    def rgb_to_xyz(self, rgb: np.ndarray) -> np.ndarray:
        """
        Convert linear Rec. 709 RGB to CIE XYZ (D65).

        Parameters
        ----------
        rgb:
            Linear RGB array, shape ``(..., 3)``, dtype coerced to float64.

        Returns
        -------
        np.ndarray
            CIE XYZ array, same shape, dtype float64.
        """
        return self._apply_matrix(self.rgb_to_xyz_matrix, rgb)

    def xyz_to_rgb(self, xyz: np.ndarray) -> np.ndarray:
        """
        Convert CIE XYZ (D65) to linear Rec. 709 RGB.

        Parameters
        ----------
        xyz:
            CIE XYZ array, shape ``(..., 3)``, dtype coerced to float64.

        Returns
        -------
        np.ndarray
            Linear RGB array, same shape, dtype float64.
        """
        return self._apply_matrix(self.xyz_to_rgb_matrix, xyz)

    # ------------------------------------------------------------------
    # XYZ ↔ LMS  (Hunt-Pointer-Estévez / von Kries)
    # ------------------------------------------------------------------

    def xyz_to_lms(self, xyz: np.ndarray) -> np.ndarray:
        """
        Convert CIE XYZ to LMS cone responses (Hunt-Pointer-Estévez).

        Parameters
        ----------
        xyz:
            CIE XYZ array, shape ``(..., 3)``, dtype coerced to float64.

        Returns
        -------
        np.ndarray
            LMS array, same shape, dtype float64.
        """
        return self._apply_matrix(self.xyz_to_lms_matrix, xyz)

    def lms_to_xyz(self, lms: np.ndarray) -> np.ndarray:
        """
        Convert LMS cone responses to CIE XYZ.

        Parameters
        ----------
        lms:
            LMS array, shape ``(..., 3)``, dtype coerced to float64.

        Returns
        -------
        np.ndarray
            CIE XYZ array, same shape, dtype float64.
        """
        return self._apply_matrix(self.lms_to_xyz_matrix, lms)

    # ------------------------------------------------------------------
    # Convenience: direct RGB ↔ LMS
    # ------------------------------------------------------------------

    def rgb_to_lms(self, rgb: np.ndarray) -> np.ndarray:
        """Convert linear Rec. 709 RGB directly to LMS (RGB → XYZ → LMS)."""
        return self.xyz_to_lms(self.rgb_to_xyz(rgb))

    def lms_to_rgb(self, lms: np.ndarray) -> np.ndarray:
        """Convert LMS directly to linear Rec. 709 RGB (LMS → XYZ → RGB)."""
        return self.xyz_to_rgb(self.lms_to_xyz(lms))
