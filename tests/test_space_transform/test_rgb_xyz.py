"""
Tests for hdr_framework.space_transform.rgb_xyz.RGBXYZTransform
"""

import numpy as np
import pytest

from hdr_framework.space_transform.rgb_xyz import RGBXYZTransform
from hdr_framework.space_transform.matrices import RGB_TO_XYZ_REC709, XYZ_TO_RGB_REC709


@pytest.fixture()
def transform() -> RGBXYZTransform:
    return RGBXYZTransform()


class TestRGBToXYZ:
    def test_black_maps_to_black(self, transform):
        black = np.zeros((1, 1, 3))
        np.testing.assert_allclose(transform.rgb_to_xyz(black), 0.0)

    def test_white_maps_to_d65_white(self, transform):
        """White (1, 1, 1) RGB must map to the D65 white-point XYZ."""
        white_rgb = np.ones((1, 1, 3))
        xyz = transform.rgb_to_xyz(white_rgb)
        # D65 white: X≈0.9505, Y=1.000, Z≈1.0890
        np.testing.assert_allclose(xyz[0, 0, 0], 0.9505, atol=1e-3)
        np.testing.assert_allclose(xyz[0, 0, 1], 1.0000, atol=1e-3)
        np.testing.assert_allclose(xyz[0, 0, 2], 1.0890, atol=1e-3)

    def test_output_dtype_is_float64(self, transform):
        image = np.ones((2, 2, 3), dtype=np.float32)
        assert transform.rgb_to_xyz(image).dtype == np.float64

    def test_shape_preserved(self, transform):
        image = np.random.default_rng(0).uniform(0, 1, (5, 7, 3))
        assert transform.rgb_to_xyz(image).shape == (5, 7, 3)

    def test_uses_correct_matrix(self, transform):
        """Result must equal a direct matmul with the canonical matrix."""
        rng = np.random.default_rng(3)
        rgb = rng.uniform(0, 1, (4, 4, 3))
        expected = rgb @ RGB_TO_XYZ_REC709.T
        np.testing.assert_allclose(transform.rgb_to_xyz(rgb), expected)


class TestXYZToRGB:
    def test_black_maps_to_black(self, transform):
        np.testing.assert_allclose(transform.xyz_to_rgb(np.zeros((1, 1, 3))), 0.0)

    def test_shape_preserved(self, transform):
        xyz = np.random.default_rng(1).uniform(0, 1, (5, 7, 3))
        assert transform.xyz_to_rgb(xyz).shape == (5, 7, 3)

    def test_uses_correct_matrix(self, transform):
        rng = np.random.default_rng(4)
        xyz = rng.uniform(0, 1, (4, 4, 3))
        expected = xyz @ XYZ_TO_RGB_REC709.T
        np.testing.assert_allclose(transform.xyz_to_rgb(xyz), expected)


class TestXYZLMSRoundTrip:
    def test_xyz_lms_round_trip(self, transform):
        # The XYZ_TO_LMS and LMS_TO_XYZ matrices are independently specified
        # to 4 decimal places, so round-trip accuracy is ~1e-3 (not machine eps).
        rng = np.random.default_rng(5)
        xyz = rng.uniform(0, 1, (8, 8, 3))
        recovered = transform.lms_to_xyz(transform.xyz_to_lms(xyz))
        np.testing.assert_allclose(recovered, xyz, atol=1e-3)


class TestRGBXYZRoundTrip:
    def test_rgb_to_xyz_to_rgb(self, transform):
        # RGB_TO_XYZ_REC709 and XYZ_TO_RGB_REC709 are both independently
        # sourced from standards (Rec.709 / IEC 61966-2-1) and rounded to
        # 4 d.p., so the round-trip residual is ~1e-3.
        rng = np.random.default_rng(10)
        rgb = rng.uniform(0, 1, (8, 8, 3))
        recovered = transform.xyz_to_rgb(transform.rgb_to_xyz(rgb))
        np.testing.assert_allclose(recovered, rgb, atol=1e-3)

    def test_rgb_to_lms_round_trip(self, transform):
        rng = np.random.default_rng(11)
        rgb = rng.uniform(0, 1, (8, 8, 3))
        recovered = transform.lms_to_rgb(transform.rgb_to_lms(rgb))
        np.testing.assert_allclose(recovered, rgb, atol=1e-3)
