"""
Tests for hdr_framework.space_transform.ipt.IPTTransform
"""

import numpy as np
import pytest

from hdr_framework.space_transform.ipt import IPTTransform


@pytest.fixture()
def transform() -> IPTTransform:
    return IPTTransform()


class TestLMSCompanding:
    def test_zero_stays_zero(self, transform):
        lms = np.zeros((1, 1, 3))
        np.testing.assert_allclose(transform.lms_to_lms_prime(lms), 0.0)

    def test_one_stays_one(self, transform):
        lms = np.ones((1, 1, 3))
        result = transform.lms_to_lms_prime(lms)
        np.testing.assert_allclose(result, 1.0, atol=1e-10)

    def test_power_law_applied(self, transform):
        """For a known positive value, verify the gamma exponent."""
        lms = np.array([[[0.5, 0.5, 0.5]]])
        expected = 0.5 ** 0.43
        result = transform.lms_to_lms_prime(lms)
        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_negative_values_handled(self, transform):
        """Signed power law: sign(x) * |x|^γ."""
        lms = np.array([[[-0.5, 0.5, 0.0]]])
        result = transform.lms_to_lms_prime(lms)
        np.testing.assert_allclose(result[0, 0, 0], -(0.5 ** 0.43), rtol=1e-10)
        np.testing.assert_allclose(result[0, 0, 1],   0.5 ** 0.43,  rtol=1e-10)
        np.testing.assert_allclose(result[0, 0, 2],   0.0,          atol=1e-10)

    def test_round_trip_lms_companding(self, transform):
        rng = np.random.default_rng(0)
        lms = rng.uniform(-1.0, 1.0, (8, 8, 3))
        recovered = transform.lms_prime_to_lms(transform.lms_to_lms_prime(lms))
        np.testing.assert_allclose(recovered, lms, rtol=1e-10, atol=1e-10)


class TestLMSPrimeToIPT:
    def test_output_shape(self, transform):
        lms_prime = np.random.default_rng(1).uniform(0, 1, (5, 7, 3))
        assert transform.lms_prime_to_ipt(lms_prime).shape == (5, 7, 3)

    def test_round_trip_ipt_matrix(self, transform):
        # LMS_PRIME_TO_IPT and IPT_TO_LMS_PRIME are independently specified
        # to 4 decimal places, so round-trip accuracy is ~1e-3 (not machine eps).
        rng = np.random.default_rng(2)
        lms_prime = rng.uniform(-1.0, 1.0, (8, 8, 3))
        recovered = transform.ipt_to_lms_prime(transform.lms_prime_to_ipt(lms_prime))
        np.testing.assert_allclose(recovered, lms_prime, atol=1e-3)


class TestIPTFullPipeline:
    def test_rgb_to_ipt_shape(self, transform):
        rgb = np.random.default_rng(3).uniform(0, 1, (8, 8, 3))
        assert transform.rgb_to_ipt(rgb).shape == (8, 8, 3)

    def test_rgb_to_ipt_dtype(self, transform):
        rgb = np.random.default_rng(4).uniform(0, 1, (4, 4, 3))
        assert transform.rgb_to_ipt(rgb).dtype == np.float64

    def test_black_to_ipt(self, transform):
        """Black (0,0,0) should map to (0,0,0) in IPT."""
        black = np.zeros((1, 1, 3))
        ipt = transform.rgb_to_ipt(black)
        np.testing.assert_allclose(ipt, 0.0, atol=1e-10)

    def test_full_round_trip(self, transform):
        """rgb_to_ipt → ipt_to_rgb must recover the original image."""
        # Compounded round-trip error from two pairs of independently-specified
        # 4-d.p. matrices (RGB↔XYZ, XYZ↔LMS, LMS_PRIME↔IPT) gives ~1e-3.
        rng = np.random.default_rng(42)
        rgb = rng.uniform(0.01, 1.0, (16, 16, 3))
        recovered = transform.ipt_to_rgb(transform.rgb_to_ipt(rgb))
        np.testing.assert_allclose(recovered, rgb, atol=1e-2)
