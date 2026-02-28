"""
Tests for hdr_framework.space_transform.srgb.SRGBTransform
"""

import numpy as np
import pytest

from hdr_framework.space_transform.srgb import SRGBTransform


@pytest.fixture()
def transform() -> SRGBTransform:
    return SRGBTransform()


class TestSRGBToLinear:
    def test_zero_maps_to_zero(self, transform):
        result = transform.to_linear(np.array([[[0.0, 0.0, 0.0]]]))
        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_one_maps_to_one(self, transform):
        result = transform.to_linear(np.array([[[1.0, 1.0, 1.0]]]))
        np.testing.assert_allclose(result, 1.0, atol=1e-6)

    def test_low_segment_is_linear(self, transform):
        """Values below 0.04045 use the linear branch (÷12.92)."""
        srgb_val = 0.04045
        expected = srgb_val / 12.92
        result = transform.to_linear(np.array([[[srgb_val, 0.0, 0.0]]]))
        np.testing.assert_allclose(result[0, 0, 0], expected, atol=1e-10)

    def test_high_segment_uses_power_law(self, transform):
        """Values above 0.04045 use the power-law branch."""
        srgb_val = 0.5
        alpha = 0.055
        expected = ((srgb_val + alpha) / (1.0 + alpha)) ** 2.4
        result = transform.to_linear(np.array([[[srgb_val, 0.0, 0.0]]]))
        np.testing.assert_allclose(result[0, 0, 0], expected, atol=1e-10)

    def test_output_dtype_is_float64(self, transform):
        result = transform.to_linear(np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32))
        assert result.dtype == np.float64

    def test_shape_preserved(self, transform):
        image = np.random.default_rng(0).uniform(0, 1, (8, 8, 3))
        result = transform.to_linear(image)
        assert result.shape == image.shape


class TestLinearToSRGB:
    def test_zero_maps_to_zero(self, transform):
        result = transform.to_srgb(np.array([[[0.0, 0.0, 0.0]]]))
        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_one_maps_to_one(self, transform):
        result = transform.to_srgb(np.array([[[1.0, 1.0, 1.0]]]))
        np.testing.assert_allclose(result, 1.0, atol=1e-6)

    def test_low_segment_is_linear(self, transform):
        """Values below gamma_threshold use the 12.92 × linear branch."""
        linear_val = 0.001
        expected = 12.92 * linear_val
        result = transform.to_srgb(np.array([[[linear_val, 0.0, 0.0]]]))
        np.testing.assert_allclose(result[0, 0, 0], expected, atol=1e-10)

    def test_output_dtype_is_float64(self, transform):
        result = transform.to_srgb(np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32))
        assert result.dtype == np.float64

    def test_shape_preserved(self, transform):
        image = np.random.default_rng(1).uniform(0, 1, (8, 8, 3))
        result = transform.to_srgb(image)
        assert result.shape == image.shape


class TestSRGBRoundTrip:
    def test_round_trip_srgb_to_linear_to_srgb(self, transform):
        """sRGB → linear → sRGB should return the original values."""
        rng = np.random.default_rng(42)
        original = rng.uniform(0.0, 1.0, (16, 16, 3))
        recovered = transform.to_srgb(transform.to_linear(original))
        np.testing.assert_allclose(recovered, original, rtol=1e-10, atol=1e-10)

    def test_round_trip_linear_to_srgb_to_linear(self, transform):
        """linear → sRGB → linear should return the original values."""
        rng = np.random.default_rng(7)
        original = rng.uniform(0.0, 1.0, (16, 16, 3))
        recovered = transform.to_linear(transform.to_srgb(original))
        np.testing.assert_allclose(recovered, original, rtol=1e-10, atol=1e-10)

    def test_known_midgrey(self, transform):
        """sRGB mid-grey 0.5 → linear ≈ 0.2140 (IEC 61966-2-1)."""
        linear = transform.to_linear(np.array([0.5]))
        np.testing.assert_allclose(linear, 0.21404, atol=1e-4)
