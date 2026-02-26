"""
Tests for hdr_framework.util.exr_io

These tests use only synthetic numpy arrays and temporary directories — no
real EXR footage required.  The round-trip test (write then read) validates
that values are preserved end-to-end through OpenCV's EXR codec.
"""

import numpy as np
import pytest

from hdr_framework.util.exr_io import (
    clamp_image,
    decoded_frame_path,
    frame_path,
    get_frame_dimensions,
    list_exr_frames,
    read_exr,
    read_exr_sequence,
    remove_specials,
    source_frame_path,
    write_exr,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def synthetic_frame() -> np.ndarray:
    """A simple 4×4 RGB float32 test frame with known values."""
    rng = np.random.default_rng(seed=42)
    return rng.uniform(0.0, 1000.0, size=(4, 4, 3)).astype(np.float32)


@pytest.fixture()
def exr_file(tmp_path, synthetic_frame):
    """Write a synthetic frame to a temp EXR file and return its path."""
    path = tmp_path / "test_frame.exr"
    write_exr(synthetic_frame, path)
    return path, synthetic_frame


# ---------------------------------------------------------------------------
# write_exr / read_exr — round-trip
# ---------------------------------------------------------------------------

class TestRoundTrip:
    def test_shape_preserved(self, exr_file):
        path, original = exr_file
        loaded = read_exr(path)
        assert loaded.shape == original.shape

    def test_dtype_is_float32(self, exr_file):
        path, _ = exr_file
        loaded = read_exr(path)
        assert loaded.dtype == np.float32

    def test_values_close(self, exr_file):
        """Pixel values must survive the write → read cycle within float32 tolerance."""
        path, original = exr_file
        loaded = read_exr(path)
        np.testing.assert_allclose(loaded, original, rtol=1e-5, atol=1e-5)

    def test_accepts_path_string(self, exr_file):
        path, original = exr_file
        loaded = read_exr(str(path))
        assert loaded.shape == original.shape

    def test_write_creates_parent_dirs(self, tmp_path, synthetic_frame):
        nested_path = tmp_path / "a" / "b" / "frame.exr"
        write_exr(synthetic_frame, nested_path)
        assert nested_path.exists()


# ---------------------------------------------------------------------------
# read_exr — error handling
# ---------------------------------------------------------------------------

class TestReadExrErrors:
    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_exr(tmp_path / "nonexistent.exr")

    def test_invalid_file_raises_ioerror(self, tmp_path):
        bad_file = tmp_path / "bad.exr"
        bad_file.write_bytes(b"this is not an EXR file")
        with pytest.raises(IOError):
            read_exr(bad_file)


# ---------------------------------------------------------------------------
# write_exr — error handling
# ---------------------------------------------------------------------------

class TestWriteExrErrors:
    def test_wrong_ndim_raises_value_error(self, tmp_path):
        bad_image = np.zeros((4, 4), dtype=np.float32)  # 2D, missing channel dim
        with pytest.raises(ValueError):
            write_exr(bad_image, tmp_path / "out.exr")

    def test_wrong_channel_count_raises_value_error(self, tmp_path):
        bad_image = np.zeros((4, 4, 4), dtype=np.float32)  # 4-channel (RGBA)
        with pytest.raises(ValueError):
            write_exr(bad_image, tmp_path / "out.exr")


# ---------------------------------------------------------------------------
# remove_specials
# ---------------------------------------------------------------------------

class TestRemoveSpecials:
    def test_nan_replaced_with_zero(self):
        image = np.array([[[np.nan, 1.0, 2.0]]], dtype=np.float32)
        result = remove_specials(image)
        assert result[0, 0, 0] == 0.0

    def test_inf_replaced_with_zero(self):
        image = np.array([[[np.inf, -np.inf, 1.0]]], dtype=np.float32)
        result = remove_specials(image)
        assert result[0, 0, 0] == 0.0
        assert result[0, 0, 1] == 0.0

    def test_finite_values_unchanged(self):
        image = np.array([[[0.5, 100.0, 4000.0]]], dtype=np.float32)
        result = remove_specials(image)
        np.testing.assert_array_equal(result, image)

    def test_does_not_modify_input(self):
        image = np.array([[[np.nan, 1.0, 2.0]]], dtype=np.float32)
        original = image.copy()
        remove_specials(image)
        np.testing.assert_array_equal(image, original)

    def test_all_nan_frame(self):
        image = np.full((4, 4, 3), np.nan, dtype=np.float32)
        result = remove_specials(image)
        assert np.all(result == 0.0)


# ---------------------------------------------------------------------------
# clamp_image
# ---------------------------------------------------------------------------

class TestClampImage:
    def test_clamps_below_min(self):
        image = np.array([[[-1.0, 0.5, 2.0]]], dtype=np.float32)
        result = clamp_image(image, 0.0, 1.0)
        assert result[0, 0, 0] == 0.0

    def test_clamps_above_max(self):
        image = np.array([[[0.5, 1.5, 2.0]]], dtype=np.float32)
        result = clamp_image(image, 0.0, 1.0)
        assert result[0, 0, 1] == 1.0
        assert result[0, 0, 2] == 1.0

    def test_in_range_values_unchanged(self):
        image = np.array([[[0.1, 0.5, 0.9]]], dtype=np.float32)
        result = clamp_image(image, 0.0, 1.0)
        np.testing.assert_array_equal(result, image)

    def test_small_clamp_for_log_safety(self):
        """Mirrors ClampImg(hdr, 1e-4, max(hdr(:))) used before log transforms."""
        image = np.array([[[0.0, 1e-10, 500.0]]], dtype=np.float32)
        result = clamp_image(image, 1e-4, np.max(image))
        assert result[0, 0, 0] >= 1e-4
        assert result[0, 0, 1] >= 1e-4


# ---------------------------------------------------------------------------
# Frame path helpers
# ---------------------------------------------------------------------------

class TestFramePathHelpers:
    def test_source_frame_path_zero_padded(self, tmp_path):
        path = source_frame_path(tmp_path, 0)
        assert path.name == "00000.exr"

    def test_source_frame_path_non_zero(self, tmp_path):
        path = source_frame_path(tmp_path, 42)
        assert path.name == "00042.exr"

    def test_decoded_frame_path_prefix(self, tmp_path):
        path = decoded_frame_path(tmp_path, 0)
        assert path.name == "frame_00000.exr"

    def test_frame_path_custom_prefix(self, tmp_path):
        path = frame_path(tmp_path, 7, prefix="enc_")
        assert path.name == "enc_00007.exr"

    def test_frame_path_no_prefix(self, tmp_path):
        path = frame_path(tmp_path, 3, prefix="")
        assert path.name == "00003.exr"

    def test_source_frame_path_parent_directory(self, tmp_path):
        path = source_frame_path(tmp_path, 1)
        assert path.parent == tmp_path


# ---------------------------------------------------------------------------
# list_exr_frames
# ---------------------------------------------------------------------------

class TestListExrFrames:
    def test_returns_sorted_paths(self, tmp_path, synthetic_frame):
        for i in [2, 0, 1]:
            write_exr(synthetic_frame, tmp_path / f"{i:05d}.exr")
        frames = list_exr_frames(tmp_path)
        names = [f.name for f in frames]
        assert names == ["00000.exr", "00001.exr", "00002.exr"]

    def test_empty_directory_returns_empty_list(self, tmp_path):
        frames = list_exr_frames(tmp_path)
        assert frames == []

    def test_ignores_non_exr_files(self, tmp_path, synthetic_frame):
        write_exr(synthetic_frame, tmp_path / "00000.exr")
        (tmp_path / "notes.txt").write_text("ignored")
        frames = list_exr_frames(tmp_path)
        assert len(frames) == 1


# ---------------------------------------------------------------------------
# get_frame_dimensions
# ---------------------------------------------------------------------------

class TestGetFrameDimensions:
    def test_returns_correct_height_width(self, tmp_path):
        frame = np.zeros((32, 64, 3), dtype=np.float32)
        write_exr(frame, tmp_path / "00000.exr")
        height, width = get_frame_dimensions(tmp_path)
        assert height == 32
        assert width == 64

    def test_raises_if_no_frames(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            get_frame_dimensions(tmp_path)


# ---------------------------------------------------------------------------
# read_exr_sequence
# ---------------------------------------------------------------------------

class TestReadExrSequence:
    def test_reads_all_frames(self, tmp_path, synthetic_frame):
        for i in range(3):
            write_exr(synthetic_frame, source_frame_path(tmp_path, i))
        frames = read_exr_sequence(tmp_path, frame_start=0, frame_end=2)
        assert len(frames) == 3

    def test_respects_frame_range(self, tmp_path, synthetic_frame):
        for i in range(5):
            write_exr(synthetic_frame, source_frame_path(tmp_path, i))
        frames = read_exr_sequence(tmp_path, frame_start=1, frame_end=3)
        assert len(frames) == 3

    def test_applies_remove_specials_by_default(self, tmp_path):
        frame_with_nan = np.full((4, 4, 3), np.nan, dtype=np.float32)
        write_exr(frame_with_nan, source_frame_path(tmp_path, 0))
        frames = read_exr_sequence(tmp_path, frame_start=0, frame_end=0)
        assert np.all(np.isfinite(frames[0]))

    def test_each_frame_is_float32(self, tmp_path, synthetic_frame):
        write_exr(synthetic_frame, source_frame_path(tmp_path, 0))
        frames = read_exr_sequence(tmp_path, frame_start=0, frame_end=0)
        assert frames[0].dtype == np.float32
