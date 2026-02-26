"""Abstract base class for all HDR compression/decompression methods."""

from abc import ABC, abstractmethod
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class EncodeConfig:
    """Parameters for an encoding run."""
    input_dir: Path           # directory of input HDR frames (.exr)
    output_dir: Path          # directory for intermediate YUV + auxiliary data
    bitdepth: int = 10        # luma bit depth (8, 10, or 12)
    subsampling: str = "420"  # YUV chroma subsampling: "420", "422", or "444"
    frame_start: int = 1
    frame_step: int = 1
    frame_end: int = -1       # -1 = all frames
    extra: dict = field(default_factory=dict)  # method-specific params


@dataclass
class DecodeConfig:
    """Parameters for a decoding run."""
    encoded_dir: Path         # directory containing encoded YUV + auxiliary data
    output_dir: Path          # directory to write decoded HDR frames (.exr)
    bitdepth: int = 10
    subsampling: str = "420"
    frame_start: int = 1
    frame_step: int = 1
    frame_end: int = -1
    extra: dict = field(default_factory=dict)


class HDRMethod(ABC):
    """
    Abstract base class that every HDR transfer-function method must implement.

    Each method is responsible only for the SDR ↔ HDR domain conversion
    (i.e. applying a transfer function and colour-space conversion).
    Codec compression/decompression (x265, ffmpeg, etc.) is handled
    separately by the encoder pipeline.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used in config files and CLI (e.g. 'pq', 'hlg')."""

    @abstractmethod
    def encode(self, config: EncodeConfig) -> Path:
        """
        Convert HDR EXR frames → SDR YUV file ready for codec compression.

        Returns the path to the output .yuv file.
        """

    @abstractmethod
    def decode(self, config: DecodeConfig) -> Path:
        """
        Convert decoded SDR YUV frames → HDR EXR frames.

        Returns the path to the directory containing output .exr frames.
        """
