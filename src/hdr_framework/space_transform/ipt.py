"""
IPT colour space conversions (Ebner & Fairchild 1998, Rec. 709 adaptation).

Used exclusively by the PQ-IPT method (``pq_ipt`` in the MATLAB repo).

Pipeline
--------
    linear RGB
      → XYZ  (Rec. 709 / D65)
      → LMS  (Hunt-Pointer-Estévez)
      → L'M'S'  (power-law companding, γ = 0.43)
      → IPT  (Ebner & Fairchild matrix)

Each stage is reversible; the class exposes the full forward and inverse
pipelines as well as individual stage methods.
"""

from __future__ import annotations

import numpy as np

from hdr_framework.space_transform.matrices import (
    IPT_TO_LMS_PRIME,
    LMS_PRIME_TO_IPT,
    LMS_TO_XYZ,
    XYZ_TO_LMS,
    XYZ_TO_RGB_REC709,
    RGB_TO_XYZ_REC709,
)

# Ebner & Fairchild (1998) power-law exponent for the L'M'S' companding step.
_IPT_GAMMA: float = 0.43


class IPTTransform:
    """
    IPT colour space — full pipeline from linear Rec. 709 RGB.

    Usage
    -----
    >>> t = IPTTransform()
    >>> ipt = t.rgb_to_ipt(linear_rgb)      # full forward chain
    >>> rgb = t.ipt_to_rgb(ipt)             # full inverse chain
    >>> lms_prime = t.lms_to_lms_prime(lms) # individual stage
    """

    gamma: float = _IPT_GAMMA

    # ------------------------------------------------------------------
    # LMS companding  (LMS ↔ L'M'S')
    # ------------------------------------------------------------------

    def lms_to_lms_prime(self, lms: np.ndarray) -> np.ndarray:
        """
        Apply power-law companding LMS → L'M'S' (γ = 0.43).

        Negative values are handled with the signed power law so that the
        operation is invertible over the full real line.

        Parameters
        ----------
        lms:
            LMS array, shape ``(..., 3)``, dtype coerced to float64.

        Returns
        -------
        np.ndarray
            L'M'S' array, same shape, dtype float64.
        """
        lms = np.asarray(lms, dtype=np.float64)
        sign = np.sign(lms)
        return sign * np.power(np.abs(lms), self.gamma)

    def lms_prime_to_lms(self, lms_prime: np.ndarray) -> np.ndarray:
        """
        Invert power-law companding L'M'S' → LMS (exponent 1/0.43).

        Parameters
        ----------
        lms_prime:
            L'M'S' array, shape ``(..., 3)``, dtype coerced to float64.

        Returns
        -------
        np.ndarray
            LMS array, same shape, dtype float64.
        """
        lms_prime = np.asarray(lms_prime, dtype=np.float64)
        sign = np.sign(lms_prime)
        return sign * np.power(np.abs(lms_prime), 1.0 / self.gamma)

    # ------------------------------------------------------------------
    # L'M'S' ↔ IPT  (Ebner & Fairchild matrix)
    # ------------------------------------------------------------------

    def lms_prime_to_ipt(self, lms_prime: np.ndarray) -> np.ndarray:
        """
        Convert L'M'S' to IPT using the Ebner & Fairchild (1998) matrix.

        Parameters
        ----------
        lms_prime:
            L'M'S' array, shape ``(..., 3)``, dtype coerced to float64.

        Returns
        -------
        np.ndarray
            IPT array, same shape, dtype float64.
        """
        lms_prime = np.asarray(lms_prime, dtype=np.float64)
        return lms_prime @ LMS_PRIME_TO_IPT.T

    def ipt_to_lms_prime(self, ipt: np.ndarray) -> np.ndarray:
        """
        Convert IPT back to L'M'S'.

        Parameters
        ----------
        ipt:
            IPT array, shape ``(..., 3)``, dtype coerced to float64.

        Returns
        -------
        np.ndarray
            L'M'S' array, same shape, dtype float64.
        """
        ipt = np.asarray(ipt, dtype=np.float64)
        return ipt @ IPT_TO_LMS_PRIME.T

    # ------------------------------------------------------------------
    # Full pipelines
    # ------------------------------------------------------------------

    def rgb_to_ipt(self, rgb: np.ndarray) -> np.ndarray:
        """
        Full forward pipeline: linear Rec. 709 RGB → IPT.

        Stages: RGB → XYZ → LMS → L'M'S' → IPT

        Parameters
        ----------
        rgb:
            Linear RGB array, shape ``(..., 3)``, dtype coerced to float64.

        Returns
        -------
        np.ndarray
            IPT array, same shape, dtype float64.
        """
        rgb = np.asarray(rgb, dtype=np.float64)
        xyz       = rgb @ RGB_TO_XYZ_REC709.T
        lms       = xyz @ XYZ_TO_LMS.T
        lms_prime = self.lms_to_lms_prime(lms)
        return self.lms_prime_to_ipt(lms_prime)

    def ipt_to_rgb(self, ipt: np.ndarray) -> np.ndarray:
        """
        Full inverse pipeline: IPT → linear Rec. 709 RGB.

        Stages: IPT → L'M'S' → LMS → XYZ → RGB

        Parameters
        ----------
        ipt:
            IPT array, shape ``(..., 3)``, dtype coerced to float64.

        Returns
        -------
        np.ndarray
            Linear RGB array, same shape, dtype float64.
        """
        ipt = np.asarray(ipt, dtype=np.float64)
        lms_prime = self.ipt_to_lms_prime(ipt)
        lms       = self.lms_prime_to_lms(lms_prime)
        xyz       = lms @ LMS_TO_XYZ.T
        return xyz @ XYZ_TO_RGB_REC709.T
