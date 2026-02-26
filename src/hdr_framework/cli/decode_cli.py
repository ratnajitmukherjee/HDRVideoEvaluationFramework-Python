"""
hdr-decode  — Decode a compressed video bitstream back to HDR EXR frames.

Usage examples:
    # Via config file
    hdr-decode --config configs/decode.yaml

    # Via CLI flags
    hdr-decode --input /data/encoded/bitstream/output.265 \\
               --aux   /data/encoded/yuv \\
               --method pq \\
               --output /data/decoded_frames

    # Mix: config file provides defaults, CLI flags override
    hdr-decode --config configs/decode.yaml --method hlg
"""

import argparse
import sys
from pathlib import Path

import yaml
from loguru import logger

from hdr_framework.methods import get_method
from hdr_framework.methods.base import DecodeConfig
from hdr_framework.encoders import run_decoder


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hdr-decode",
        description="Decode a compressed video bitstream to HDR EXR frames.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c", type=Path, default=None, metavar="FILE",
        help="YAML config file. CLI flags override config values.",
    )
    parser.add_argument(
        "--input", "-i", type=Path, default=None, metavar="FILE",
        help="Path to the compressed bitstream file (.264 or .265).",
    )
    parser.add_argument(
        "--aux", "-a", type=Path, default=None, metavar="DIR",
        help="Directory containing auxiliary metadata produced during encoding.",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None, metavar="DIR",
        help="Output directory for decoded HDR frames (.exr).",
    )
    parser.add_argument(
        "--method", "-m", type=str, default=None,
        choices=["pq", "hlg", "hdrv", "fraunhofer",
                 "gamma", "gohdr", "hdrjpeg", "hdrmpeg", "pq_ipt", "rate"],
        help="HDR transfer-function method used during encoding.",
    )
    parser.add_argument(
        "--bitdepth", type=int, choices=[8, 10, 12], default=None,
        help="Luma bit depth.",
    )
    parser.add_argument(
        "--subsampling", type=str, choices=["420", "422", "444"], default=None,
        help="Chroma subsampling format.",
    )
    parser.add_argument(
        "--codec", type=str, choices=["x264", "x265"], default=None,
        help="Video codec that was used for compression.",
    )
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)

    # --- Load YAML config if provided ---
    config_values: dict = {}
    if args.config is not None:
        with open(args.config) as config_file:
            config_values = yaml.safe_load(config_file) or {}

    # --- Resolve final values: CLI flag > config file > hard default ---
    input_file  = args.input      or Path(config_values.get("input_file",  ""))
    aux_dir     = args.aux        or Path(config_values.get("aux_dir",     ""))
    output_dir  = args.output     or Path(config_values.get("output_dir",  ""))
    method      = args.method     or config_values.get("method",      "pq")
    bitdepth    = args.bitdepth   if args.bitdepth is not None else config_values.get("bitdepth", 10)
    subsampling = args.subsampling or config_values.get("subsampling", "420")
    codec       = args.codec      or config_values.get("codec",       "x265")

    # --- Validate ---
    if not input_file or not input_file.exists():
        logger.error(f"Input bitstream file does not exist: {input_file}")
        sys.exit(1)
    if not aux_dir or not aux_dir.exists():
        logger.error(f"Auxiliary data directory does not exist: {aux_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting HDR decode pipeline")
    logger.info(f"  Method      : {method}")
    logger.info(f"  Codec       : {codec}  |  {bitdepth}-bit  |  YUV{subsampling}")
    logger.info(f"  Bitstream   : {input_file}")
    logger.info(f"  Aux dir     : {aux_dir}")
    logger.info(f"  Output dir  : {output_dir}")

    # --- Codec decompression: bitstream → YUV ---
    logger.info("Step 1/2  Running codec decompression ...")
    yuv_path = run_decoder(
        codec=codec,
        bitstream_path=input_file,
        output_dir=output_dir / "yuv",
        bitdepth=bitdepth,
        subsampling=subsampling,
    )
    logger.success(f"  Decoded YUV → {yuv_path}")

    # --- Apply inverse HDR transfer function: YUV → EXR frames ---
    logger.info("Step 2/2  Applying inverse HDR transfer function ...")
    tf_method = get_method(method)
    decode_config = DecodeConfig(
        encoded_dir=aux_dir,
        output_dir=output_dir / "frames",
        bitdepth=bitdepth,
        subsampling=subsampling,
        extra=config_values.get("method_params", {}),
    )
    frames_dir = tf_method.decode(decode_config)
    logger.success(f"  EXR frames  → {frames_dir}")
    logger.success("Decode complete.")
