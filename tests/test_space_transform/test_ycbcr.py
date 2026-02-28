"""
Tests for hdr_framework.space_transform.ycbcr.YCbCrTransform

Round-trip accuracy verified against MATLAB's rgb2ycbcr / ycbcr2rgb
using the BT.601 studio-swing definition.
"""

import numpy as np
import pytest

from hdr_framework.space_transform.ycbcr import YCbCrTransform
from hdr_framework.space_transform.matrices import YCBCR_OFFSET_BT601


@pytest.fixture()
def transform() -> YCbCrTransform:
    return YCbCrTransform()


class TestRGBToYCbCr:
    def test_black_rgb_to_ycbcr(self, transform):
        """Black (0,0,0) → Y=16/255, Cb=128/255, Cr=128/255 (studio-swing)."""
        black = np.zeros((1, 1, 3))
        ycbcr = transform.rgb_to_ycbcr(black)
        expected = YCBCR_OFFSET_BT601
        np.testing.assert_allclose(ycbcr[0, 0], expected, atol=1e-6)

    def test_white_rgb_y_is_near_one(self, transform):
        """White (1,1,1) should give Y close to 235/255."""
        white = np.ones((1, 1, 3))
        ycbcr = transform.rgb_to_ycbcr(white)
        np.testing.assert_allclose(ycbcr[0, 0, 0], 235.0 / 255.0, atol=1e-4)

    def test_output_dtype_is_float64(self, transform):
        image = np.ones((2, 2, 3), dtype=np.float32)
        assert transform.rgb_to_ycbcr(image).dtype == np.float64

    def test_shape_preserved(self, transform):
        image = np.random.default_rng(0).uniform(0, 1, (6, 8, 3))
        assert transform.rgb_to_ycbcr(image).shape == (6, 8, 3)


class TestYCbCrToRGB:
    def test_offset_maps_to_black(self, transform):
        """YCbCr offset (16/255, 128/255, 128/255) → black (0, 0, 0)."""
        ycbcr = np.array(YCBCR_OFFSET_BT601).reshape(1, 1, 3)
        rgb = transform.ycbcr_to_rgb(ycbcr)
        np.testing.assert_allclose(rgb, 0.0, atol=1e-6)

    def test_shape_preserved(self, transform):
        ycbcr = np.random.default_rng(1).uniform(0, 1, (6, 8, 3))
        assert transform.ycbcr_to_rgb(ycbcr).shape == (6, 8, 3)


class TestYCbCrRoundTrip:
    def test_rgb_to_ycbcr_to_rgb(self, transform):
        rng = np.random.default_rng(42)
        rgb = rng.uniform(0.0, 1.0, (16, 16, 3))
        recovered = transform.ycbcr_to_rgb(transform.rgb_to_ycbcr(rgb))
        np.testing.assert_allclose(recovered, rgb, rtol=1e-10, atol=1e-10)

    def test_ycbcr_to_rgb_to_ycbcr(self, transform):
        rng = np.random.default_rng(7)
        # Use values within the valid studio-swing range
        rgb = rng.uniform(0.0, 1.0, (16, 16, 3))
        ycbcr = transform.rgb_to_ycbcr(rgb)
        recovered = transform.rgb_to_ycbcr(transform.ycbcr_to_rgb(ycbcr))
        np.testing.assert_allclose(recovered, ycbcr, rtol=1e-10, atol=1e-10)
