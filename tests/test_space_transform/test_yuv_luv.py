"""
Tests for hdr_framework.space_transform.yuv_luv.YUVTransform
"""

import numpy as np
import pytest

from hdr_framework.space_transform.yuv_luv import YUVTransform


@pytest.fixture()
def transform() -> YUVTransform:
    return YUVTransform(bitdepth=10)


class TestRGBToYUV:
    def test_black_luminance_is_zero(self, transform):
        """Black input → Y channel should be 0."""
        black = np.zeros((1, 1, 3))
        yuv = transform.rgb_to_yuv(black)
        np.testing.assert_allclose(yuv[0, 0, 0], 0.0, atol=1e-10)

    def test_output_shape(self, transform):
        image = np.random.default_rng(0).uniform(0.01, 1.0, (5, 7, 3))
        assert transform.rgb_to_yuv(image).shape == (5, 7, 3)

    def test_output_dtype_is_float64(self, transform):
        image = np.ones((2, 2, 3), dtype=np.float32)
        assert transform.rgb_to_yuv(image).dtype == np.float64

    def test_uv_scale_applied(self, transform):
        """u', v' channels must be scaled by uv_scale."""
        # White D65 illuminant: u' ≈ 0.1978, v' ≈ 0.4683
        white = np.ones((1, 1, 3))
        yuv = transform.rgb_to_yuv(white)
        expected_u_prime = 4.0 * 0.9505 / (0.9505 + 15.0 * 1.0 + 3.0 * 1.0890)
        np.testing.assert_allclose(
            yuv[0, 0, 1], expected_u_prime * transform.uv_scale, rtol=1e-3
        )

    def test_luminance_method(self, transform):
        """luminance() must be close to Y channel from rgb_to_yuv().

        A small discrepancy (~1e-5) is expected because rgb_to_yuv() derives Y
        from RGB_TO_XYZ_REC709[1] = [0.2126, 0.7152, 0.0722], while
        luminance() uses the more precise LUMA_COEFFICIENTS_REC709
        = [0.212656, 0.715158, 0.072186].
        """
        rng = np.random.default_rng(2)
        image = rng.uniform(0.01, 1.0, (4, 4, 3))
        y_from_yuv = transform.rgb_to_yuv(image)[..., 0]
        y_direct   = transform.luminance(image)
        np.testing.assert_allclose(y_from_yuv, y_direct, atol=1e-4)


class TestYUVRoundTrip:
    def test_round_trip_random_image(self, transform):
        """rgb_to_yuv → yuv_to_rgb must recover the original image.

        Residual error of ~1e-4 is expected: the XYZ ↔ chrominance recovery
        path involves divisions that accumulate floating-point rounding, and
        RGB_TO_XYZ / XYZ_TO_RGB are independently specified 4-d.p. matrices.
        """
        rng = np.random.default_rng(42)
        rgb = rng.uniform(0.01, 1.0, (16, 16, 3))
        recovered = transform.yuv_to_rgb(transform.rgb_to_yuv(rgb))
        np.testing.assert_allclose(recovered, rgb, atol=1e-3)

    def test_round_trip_with_8bit(self):
        """Round-trip must hold for 8-bit codec scale factor too."""
        t = YUVTransform(bitdepth=8)
        rng = np.random.default_rng(3)
        rgb = rng.uniform(0.01, 1.0, (8, 8, 3))
        recovered = t.yuv_to_rgb(t.rgb_to_yuv(rgb))
        np.testing.assert_allclose(recovered, rgb, atol=1e-3)


class TestYUVScaleFactor:
    def test_10bit_scale_factor(self):
        transform = YUVTransform(bitdepth=10)
        expected = round(1024 / 0.62)
        assert transform.uv_scale == expected

    def test_8bit_scale_factor(self):
        transform = YUVTransform(bitdepth=8)
        expected = round(256 / 0.62)
        assert transform.uv_scale == expected
