"""
hdr-evaluate  — Compute quality metrics between original and decoded HDR frames.

Outputs:
  - A table of per-metric results printed to the terminal
  - A CSV file with all results
  - Matplotlib plots (PNG) saved to the output directory

Usage examples:
    # Via config file
    hdr-evaluate --config configs/evaluate.yaml

    # Via CLI flags
    hdr-evaluate --original /data/original_frames \\
                 --decoded  /data/decoded_frames \\
                 --output   /data/results

    # Specify which metrics to compute (default: all)
    hdr-evaluate --original /data/original --decoded /data/decoded \\
                 --metrics psnr log_psnr pu2_psnr pu2_ssim weber_rmse
"""

import argparse
import sys
from pathlib import Path

import yaml
from loguru import logger

from hdr_framework.metrics import run_evaluation
from hdr_framework.results import save_results, plot_results

AVAILABLE_METRICS = ["psnr", "log_psnr", "ssim", "pu2_psnr", "pu2_ssim", "weber_rmse", "hdrvdp"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hdr-evaluate",
        description=(
            "Compute HDR video quality metrics between original and decoded frame sequences. "
            "Results are printed to the terminal, saved as CSV, and plotted as PNG figures."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c", type=Path, default=None, metavar="FILE",
        help="YAML config file. CLI flags override config values.",
    )
    parser.add_argument(
        "--original", type=Path, default=None, metavar="DIR",
        help="Directory containing original (reference) HDR frames (.exr).",
    )
    parser.add_argument(
        "--decoded", type=Path, default=None, metavar="DIR",
        help="Directory containing decoded (distorted) HDR frames (.exr).",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None, metavar="DIR",
        help="Output directory for CSV results and PNG plots.",
    )
    parser.add_argument(
        "--metrics", nargs="+", default=None,
        choices=AVAILABLE_METRICS,
        metavar="METRIC",
        help=f"Metrics to compute. Choices: {', '.join(AVAILABLE_METRICS)}. "
             "Defaults to all metrics.",
    )
    parser.add_argument(
        "--label", type=str, default=None,
        help="Optional label for this evaluation run (used in plot titles and CSV).",
    )
    parser.add_argument(
        "--jobs", "-j", type=int, default=-1,
        help="Number of parallel worker processes for per-frame metrics. "
             "-1 uses all available CPU cores.",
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
    original_dir = args.original or Path(config_values.get("original_dir", ""))
    decoded_dir  = args.decoded  or Path(config_values.get("decoded_dir",  ""))
    output_dir   = args.output   or Path(config_values.get("output_dir",   "results"))
    metrics      = args.metrics  or config_values.get("metrics", AVAILABLE_METRICS)
    label        = args.label    or config_values.get("label",   "evaluation")
    n_jobs       = args.jobs     if args.jobs != -1 else config_values.get("jobs", -1)

    # --- Validate ---
    if not original_dir or not original_dir.exists():
        logger.error(f"Original frames directory does not exist: {original_dir}")
        sys.exit(1)
    if not decoded_dir or not decoded_dir.exists():
        logger.error(f"Decoded frames directory does not exist: {decoded_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting HDR evaluation pipeline")
    logger.info(f"  Label       : {label}")
    logger.info(f"  Metrics     : {', '.join(metrics)}")
    logger.info(f"  Parallel    : {n_jobs} jobs")
    logger.info(f"  Original    : {original_dir}")
    logger.info(f"  Decoded     : {decoded_dir}")
    logger.info(f"  Output dir  : {output_dir}")

    # --- Compute metrics (per-frame, parallelised via joblib + tqdm progress bar) ---
    logger.info("Computing metrics ...")
    results = run_evaluation(
        original_dir=original_dir,
        decoded_dir=decoded_dir,
        metrics=metrics,
        n_jobs=n_jobs,
    )

    # --- Save CSV and print summary table ---
    save_results(results=results, output_dir=output_dir, label=label)

    # --- Generate and save plots ---
    logger.info("Generating plots ...")
    plot_results(results=results, output_dir=output_dir, label=label)

    logger.success(f"Evaluation complete. Results saved to {output_dir}")
