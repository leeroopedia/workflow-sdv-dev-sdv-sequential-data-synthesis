#!/usr/bin/env python3
"""Evaluate synthetic sequential data quality against real data.

Runs quality and diagnostic reports comparing real and synthetic
datasets that were previously generated.

Usage:
    python scripts/evaluate.py --real-data data/real.csv --synthetic-data output/synthetic_data.csv --metadata config/metadata.json
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_csv_data
from src.data.metadata import load_metadata_from_json
from src.evaluation.quality import evaluate_synthetic_quality, run_diagnostic_report
from src.utils.helpers import compare_shapes, count_sequences

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--real-data",
        type=str,
        required=True,
        help="Path to the real data CSV file",
    )
    parser.add_argument(
        "--synthetic-data",
        type=str,
        required=True,
        help="Path to the synthetic data CSV file",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        required=True,
        help="Path to the metadata JSON file",
    )
    parser.add_argument(
        "--sequence-key",
        type=str,
        default=None,
        help="Column name for the sequence key (for sequence stats)",
    )
    parser.add_argument(
        "--run-diagnostic",
        action="store_true",
        help="Also run a diagnostic report",
    )

    args = parser.parse_args()

    # Load data
    logger.info("Loading real data from %s", args.real_data)
    real_data = load_csv_data(args.real_data)

    logger.info("Loading synthetic data from %s", args.synthetic_data)
    synthetic_data = load_csv_data(args.synthetic_data)

    logger.info("Loading metadata from %s", args.metadata)
    metadata = load_metadata_from_json(args.metadata)

    # Shape comparison
    shape_info = compare_shapes(real_data, synthetic_data)
    logger.info("Shape comparison: %s", shape_info)

    # Sequence stats
    if args.sequence_key:
        real_seq = count_sequences(real_data, args.sequence_key)
        synthetic_seq = count_sequences(synthetic_data, args.sequence_key)
        logger.info("Real sequence stats: %s", real_seq)
        logger.info("Synthetic sequence stats: %s", synthetic_seq)

    # Quality report
    logger.info("Running quality evaluation...")
    quality_report = evaluate_synthetic_quality(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata,
        verbose=True,
    )
    logger.info("Overall quality score: %.4f", quality_report.get_score())

    # Diagnostic report
    if args.run_diagnostic:
        logger.info("Running diagnostic report...")
        diagnostic_report = run_diagnostic_report(
            real_data=real_data,
            synthetic_data=synthetic_data,
            metadata=metadata,
            verbose=True,
        )

    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()
