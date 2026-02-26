"""
OpenEXR read / write utilities.

All public functions work with float32 numpy arrays of shape (H, W, 3) in
**RGB channel order**.  This matches the behaviour of MATLAB's exrread() /
exrwrite() functions.

MATLAB → Python equivalences
------------------------------
exrread(path)                         →  read_exr(path)
exrwrite(img, path)                   →  write_exr(img, path)
RemoveSpecials(img)                   →  remove_specials(img)
ClampImg(img, lo, hi)                 →  clamp_image(img, lo, hi)
sprintf('%05d.exr', i-1)              →  source_frame_path(directory, i)
sprintf('frame_%05d.exr', i-1)        →  decoded_frame_path(directory, i)
[height, width, ~] = size(img)        →  height, width = img.shape[:2]
double(exrread(path))                 →  read_exr(path).astype(np.float64)
RemoveSpecials(double(exrread(path))) →  remove_specials(read_exr(path))
"""

from __future__ import annotations

from pathlib import Path

import OpenEXR
import numpy as np
from loguru import logger


# ---------------------------------------------------------------------------
# Core read / write
# ---------------------------------------------------------------------------

def read_exr(path: str | Path) -> np.ndarray:
    """
    Read an OpenEXR file and return a float32 array of shape (H, W, 3), RGB order.

    Parameters
    ----------
    path:
        Path to the .exr file.

    Returns
    -------
    np.ndarray
        float32 array, shape (H, W, 3), channel order RGB, linear light.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    IOError
        If OpenEXR fails to decode the file.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"EXR file not found: {path}")

    try:
        exr_file = OpenEXR.File(str(path))
        # parts[0].channels['RGB'].pixels returns (H, W, 3) float32 in RGB order
        image = exr_file.parts[0].channels["RGB"].pixels
    except Exception as exc:
        raise IOError(f"OpenEXR could not read file: {path}") from exc

    return np.asarray(image, dtype=np.float32)


def write_exr(image: np.ndarray, path: str | Path) -> None:
    """
    Write a float32 (H, W, 3) RGB array to an OpenEXR file.

    Parameters
    ----------
    image:
        float32 array, shape (H, W, 3), channel order RGB.
    path:
        Destination .exr file path.  Parent directories are created automatically.

    Raises
    ------
    ValueError
        If the array shape or dtype is incompatible.
    IOError
        If OpenEXR fails to write the file.
    """
    path = Path(path)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"write_exr expects an (H, W, 3) array, got shape {image.shape}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    image_f32 = image.astype(np.float32)
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    # Write the (H, W, 3) array as a single combined 'RGB' channel.
    # This is the only layout that survives a lossless round-trip with the
    # OpenEXR 3.x Python bindings — writing separate R/G/B planar arrays then
    # reading them back as a combined 'RGB' channel causes a layout mismatch.
    channels = {"RGB": OpenEXR.Channel(image_f32)}
    try:
        OpenEXR.File(header, channels).write(str(path))
    except Exception as exc:
        raise IOError(f"OpenEXR could not write file: {path}") from exc


# ---------------------------------------------------------------------------
# Array sanitation helpers
# ---------------------------------------------------------------------------

def remove_specials(image: np.ndarray) -> np.ndarray:
    """
    Replace NaN and ±Inf values with 0.0.

    Equivalent to MATLAB's RemoveSpecials().  Always returns a copy so the
    input array is never modified in place.

    Parameters
    ----------
    image:
        Any floating-point numpy array.

    Returns
    -------
    np.ndarray
        Array of the same shape and dtype with non-finite values zeroed.
    """
    result = image.copy()
    result[~np.isfinite(result)] = 0.0
    return result


def clamp_image(image: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """
    Clamp all pixel values to [min_val, max_val].

    Equivalent to MATLAB's ClampImg().

    Parameters
    ----------
    image:
        Input array (any numeric dtype).
    min_val:
        Lower clamp bound.
    max_val:
        Upper clamp bound.

    Returns
    -------
    np.ndarray
        Clamped array (same dtype as input).
    """
    return np.clip(image, min_val, max_val)


# ---------------------------------------------------------------------------
# Frame-path helpers
# ---------------------------------------------------------------------------

def source_frame_path(directory: str | Path, frame_index: int) -> Path:
    """
    Build the path for a **source / reference** HDR frame.

    Naming convention (mirrors MATLAB ``sprintf('%05d.exr', i-1)``):
        00000.exr, 00001.exr, 00002.exr, ...

    Parameters
    ----------
    directory:
        Directory containing the frames.
    frame_index:
        Zero-based frame index.

    Returns
    -------
    Path
    """
    return Path(directory) / f"{frame_index:05d}.exr"


def decoded_frame_path(directory: str | Path, frame_index: int) -> Path:
    """
    Build the path for a **decoded** HDR frame.

    Naming convention (mirrors MATLAB ``sprintf('frame_%05d.exr', i-1)``):
        frame_00000.exr, frame_00001.exr, ...

    Parameters
    ----------
    directory:
        Directory containing the decoded frames.
    frame_index:
        Zero-based frame index.

    Returns
    -------
    Path
    """
    return Path(directory) / f"frame_{frame_index:05d}.exr"


def frame_path(directory: str | Path, frame_index: int, prefix: str = "") -> Path:
    """
    Build a frame path with an optional custom prefix.

    Parameters
    ----------
    directory:
        Directory containing the frames.
    frame_index:
        Zero-based frame index.
    prefix:
        Filename prefix, e.g. ``"frame_"``.  Empty string gives source naming.

    Returns
    -------
    Path
    """
    return Path(directory) / f"{prefix}{frame_index:05d}.exr"


# ---------------------------------------------------------------------------
# Sequence helpers
# ---------------------------------------------------------------------------

def list_exr_frames(directory: str | Path) -> list[Path]:
    """
    Return a sorted list of all .exr files in a directory.

    Parameters
    ----------
    directory:
        Directory to search.

    Returns
    -------
    list[Path]
        Paths sorted lexicographically (which matches numerical order for
        zero-padded filenames).
    """
    directory = Path(directory)
    frames = sorted(directory.glob("*.exr"))
    if not frames:
        logger.warning(f"No .exr frames found in {directory}")
    return frames


def read_exr_sequence(
    directory: str | Path,
    frame_start: int = 0,
    frame_end: int = -1,
    frame_step: int = 1,
    prefix: str = "",
    remove_nan_inf: bool = True,
) -> list[np.ndarray]:
    """
    Read a sequence of EXR frames from a directory into a list of arrays.

    Each array has shape (H, W, 3), dtype float32, RGB order.

    Parameters
    ----------
    directory:
        Directory containing the frames.
    frame_start:
        First frame index (0-based, inclusive).
    frame_end:
        Last frame index (0-based, inclusive).  Pass ``-1`` to read all frames
        discovered in the directory.
    frame_step:
        Step between frame indices.
    prefix:
        Filename prefix (empty → ``%05d.exr`` source naming).
    remove_nan_inf:
        If True, apply :func:`remove_specials` to each frame after loading.

    Returns
    -------
    list[np.ndarray]
        Ordered list of float32 (H, W, 3) arrays.
    """
    directory = Path(directory)

    if frame_end == -1:
        all_frames = list_exr_frames(directory)
        frame_end = len(all_frames) - 1

    indices = range(frame_start, frame_end + 1, frame_step)
    frames: list[np.ndarray] = []

    for idx in indices:
        path = frame_path(directory, idx, prefix=prefix)
        image = read_exr(path)
        if remove_nan_inf:
            image = remove_specials(image)
        frames.append(image)

    return frames


def get_frame_dimensions(directory: str | Path, frame_index: int = 0) -> tuple[int, int]:
    """
    Return (height, width) of a frame without retaining the full array.

    Equivalent to MATLAB's ``[height, width, ~] = size(exrread(...))``.
    Useful for discovering dimensions before allocating buffers.

    Parameters
    ----------
    directory:
        Directory containing the frames.
    frame_index:
        Frame index to probe (default: first frame, index 0).

    Returns
    -------
    tuple[int, int]
        (height, width) in pixels.
    """
    directory = Path(directory)
    all_frames = list_exr_frames(directory)
    if not all_frames:
        raise FileNotFoundError(f"No EXR frames found in {directory}")

    probe_path = all_frames[frame_index] if frame_index < len(all_frames) else all_frames[0]
    image = read_exr(probe_path)
    height, width = image.shape[:2]
    return height, width
