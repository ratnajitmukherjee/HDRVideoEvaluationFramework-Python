"""
hdr-encode  — Encode HDR EXR frames to a compressed video bitstream.

Usage examples:
    # Via config file
    hdr-encode --config configs/encode.yaml

    # Via CLI flags
    hdr-encode --input /data/frames --method pq --output /data/encoded --qp 22

    # Mix: config file provides defaults, CLI flags override
    hdr-encode --config configs/encode.yaml --qp 28 --method hlg
"""

import argparse
import sys
from pathlib import Path

import yaml
from loguru import logger

from hdr_framework.methods import get_method
from hdr_framework.methods.base import EncodeConfig
from hdr_framework.encoders import run_encoder


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hdr-encode",
        description="Encode a folder of HDR EXR frames to a compressed video bitstream.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c", type=Path, default=None, metavar="FILE",
        help="YAML config file. CLI flags override config values.",
    )
    parser.add_argument(
        "--input", "-i", type=Path, default=None, metavar="DIR",
        help="Directory containing input HDR frames (.exr).",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None, metavar="DIR",
        help="Output directory for bitstream and intermediate files.",
    )
    parser.add_argument(
        "--method", "-m", type=str, default=None,
        choices=["pq", "hlg", "hdrv", "fraunhofer",
                 "gamma", "gohdr", "hdrjpeg", "hdrmpeg", "pq_ipt", "rate"],
        help="HDR transfer-function method.",
    )
    parser.add_argument(
        "--qp", type=int, default=None,
        help="Codec quantisation parameter (0–51).",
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
        help="Video codec to use for compression.",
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
    input_dir   = args.input      or Path(config_values.get("input_dir",  ""))
    output_dir  = args.output     or Path(config_values.get("output_dir", ""))
    method      = args.method     or config_values.get("method",      "pq")
    qp          = args.qp         if args.qp is not None else config_values.get("qp", 22)
    bitdepth    = args.bitdepth   if args.bitdepth is not None else config_values.get("bitdepth", 10)
    subsampling = args.subsampling or config_values.get("subsampling", "420")
    codec       = args.codec      or config_values.get("codec",       "x265")

    # --- Validate ---
    if not input_dir or not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting HDR encode pipeline")
    logger.info(f"  Method      : {method}")
    logger.info(f"  Codec       : {codec}  |  QP={qp}  |  {bitdepth}-bit  |  YUV{subsampling}")
    logger.info(f"  Input dir   : {input_dir}")
    logger.info(f"  Output dir  : {output_dir}")

    # --- Apply HDR transfer function: EXR frames → YUV ---
    logger.info("Step 1/2  Applying HDR transfer function ...")
    tf_method = get_method(method)
    encode_config = EncodeConfig(
        input_dir=input_dir,
        output_dir=output_dir / "yuv",
        bitdepth=bitdepth,
        subsampling=subsampling,
        extra=config_values.get("method_params", {}),
    )
    yuv_path = tf_method.encode(encode_config)
    logger.success(f"  YUV written → {yuv_path}")

    # --- Codec compression: YUV → bitstream ---
    logger.info("Step 2/2  Running codec compression ...")
    bitstream_path = run_encoder(
        codec=codec,
        yuv_path=yuv_path,
        output_dir=output_dir / "bitstream",
        qp=qp,
        bitdepth=bitdepth,
        subsampling=subsampling,
    )
    logger.success(f"  Bitstream   → {bitstream_path}")
    logger.success("Encode complete.")
