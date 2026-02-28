"""
Tests for hdr_framework.util.luminance
"""

import numpy as np
import pytest

from hdr_framework.util.luminance import get_luminance, luminance_to_channel


class TestGetLuminance:
    def test_black_is_zero(self):
        black = np.zeros((4, 4, 3))
        np.testing.assert_allclose(get_luminance(black), 0.0)

    def test_white_is_one(self):
        white = np.ones((1, 1, 3))
        lum = get_luminance(white)
        # sum of luma coefficients must equal 1.0
        np.testing.assert_allclose(lum, 1.0, atol=1e-6)

    def test_pure_red(self):
        """Pure red: Y = 0.212656."""
        red = np.array([[[1.0, 0.0, 0.0]]])
        lum = get_luminance(red)
        np.testing.assert_allclose(lum[0, 0], 0.212656, atol=1e-6)

    def test_pure_green(self):
        """Pure green: Y = 0.715158."""
        green = np.array([[[0.0, 1.0, 0.0]]])
        lum = get_luminance(green)
        np.testing.assert_allclose(lum[0, 0], 0.715158, atol=1e-6)

    def test_pure_blue(self):
        """Pure blue: Y = 0.072186."""
        blue = np.array([[[0.0, 0.0, 1.0]]])
        lum = get_luminance(blue)
        np.testing.assert_allclose(lum[0, 0], 0.072186, atol=1e-6)

    def test_output_shape_2d(self):
        """Input (H, W, 3) → output (H, W)."""
        image = np.ones((6, 8, 3))
        assert get_luminance(image).shape == (6, 8)

    def test_output_dtype_is_float64(self):
        image = np.ones((2, 2, 3), dtype=np.float32)
        assert get_luminance(image).dtype == np.float64


class TestLuminanceToChannel:
    def test_output_shape(self):
        image = np.ones((6, 8, 3))
        result = luminance_to_channel(image)
        assert result.shape == (6, 8, 3)

    def test_all_channels_equal(self):
        rng = np.random.default_rng(0)
        image = rng.uniform(0, 1, (8, 8, 3))
        result = luminance_to_channel(image)
        np.testing.assert_array_equal(result[..., 0], result[..., 1])
        np.testing.assert_array_equal(result[..., 1], result[..., 2])

    def test_channel_values_match_luminance(self):
        rng = np.random.default_rng(1)
        image = rng.uniform(0, 1, (8, 8, 3))
        lum = get_luminance(image)
        result = luminance_to_channel(image)
        np.testing.assert_allclose(result[..., 0], lum)
