#!/usr/bin/env python3
"""Run the full sequential data synthesis pipeline.

Loads sequential data, configures metadata, trains a PARSynthesizer,
generates synthetic sequences, and evaluates the output quality.

Usage:
    python scripts/synthesize.py --config config/default.yaml
    python scripts/synthesize.py --dataset nasdaq100_2019 --num-sequences 10 --epochs 128
    python scripts/synthesize.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_sequential_data, load_csv_data
from src.data.metadata import build_metadata, load_metadata_from_json
from src.synthesis.synthesizer import (
    create_synthesizer,
    fit_synthesizer,
    sample_sequences,
    save_synthesizer,
)
from src.evaluation.quality import evaluate_synthetic_quality
from src.utils.helpers import save_dataframe, compare_shapes, count_sequences

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load pipeline configuration from a YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def run_pipeline(config: dict) -> None:
    """Execute the full sequential data synthesis pipeline.

    Args:
        config: Pipeline configuration dictionary with keys for
            data, synthesis, and output settings.
    """
    data_config = config.get("data", {})
    synthesis_config = config.get("synthesis", {})
    output_config = config.get("output", {})

    # Step 1: Load data
    logger.info("=" * 60)
    logger.info("Step 1: Loading sequential data")
    logger.info("=" * 60)

    if data_config.get("csv_path"):
        data = load_csv_data(
            csv_path=data_config["csv_path"],
            sort_by=data_config.get("sort_by"),
        )
        # Step 2: Build metadata from scratch
        logger.info("=" * 60)
        logger.info("Step 2: Building metadata")
        logger.info("=" * 60)
        if data_config.get("metadata_json"):
            metadata = load_metadata_from_json(data_config["metadata_json"])
        else:
            metadata = build_metadata(
                data=data,
                sequence_key=data_config.get("sequence_key"),
                sequence_index=data_config.get("sequence_index"),
            )
    else:
        dataset_name = data_config.get("dataset_name", "nasdaq100_2019")
        data, metadata = load_sequential_data(dataset_name=dataset_name)
        logger.info("=" * 60)
        logger.info("Step 2: Using metadata from demo dataset")
        logger.info("=" * 60)

    sequence_key = data_config.get("sequence_key")
    if sequence_key:
        seq_stats = count_sequences(data, sequence_key)
        logger.info("Sequence statistics: %s", seq_stats)

    # Step 3: Create PARSynthesizer
    logger.info("=" * 60)
    logger.info("Step 3: Initializing PARSynthesizer")
    logger.info("=" * 60)
    synthesizer = create_synthesizer(
        metadata=metadata,
        context_columns=synthesis_config.get("context_columns"),
        epochs=synthesis_config.get("epochs", 128),
        segment_size=synthesis_config.get("segment_size"),
        sample_size=synthesis_config.get("sample_size", 1),
        cuda=synthesis_config.get("cuda", True),
        verbose=synthesis_config.get("verbose", False),
    )

    # Step 4: Fit on sequential data
    logger.info("=" * 60)
    logger.info("Step 4: Fitting PARSynthesizer on training data")
    logger.info("=" * 60)
    fit_synthesizer(synthesizer, data)

    # Step 5: Sample synthetic sequences
    logger.info("=" * 60)
    logger.info("Step 5: Sampling synthetic sequences")
    logger.info("=" * 60)
    num_sequences = synthesis_config.get("num_sequences", 5)
    sequence_length = synthesis_config.get("sequence_length")
    synthetic_data = sample_sequences(
        synthesizer,
        num_sequences=num_sequences,
        sequence_length=sequence_length,
    )

    # Step 6: Evaluate quality
    logger.info("=" * 60)
    logger.info("Step 6: Evaluating synthetic data quality")
    logger.info("=" * 60)
    report = evaluate_synthetic_quality(
        real_data=data,
        synthetic_data=synthetic_data,
        metadata=metadata,
        verbose=True,
    )
    logger.info("Overall quality score: %.4f", report.get_score())

    # Compare shapes
    shape_comparison = compare_shapes(data, synthetic_data)
    logger.info("Shape comparison: %s", shape_comparison)

    # Save outputs
    output_dir = output_config.get("output_dir", "output")
    if output_config.get("save_synthetic", True):
        synthetic_path = f"{output_dir}/synthetic_data.csv"
        save_dataframe(synthetic_data, synthetic_path)
        logger.info("Synthetic data saved to %s", synthetic_path)

    if output_config.get("save_model", False):
        model_path = f"{output_dir}/par_synthesizer.pkl"
        save_synthesizer(synthesizer, model_path)
        logger.info("Model saved to %s", model_path)

    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="SDV demo dataset name (default: nasdaq100_2019)",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default=None,
        help="Path to a local CSV file with sequential data",
    )
    parser.add_argument(
        "--sequence-key",
        type=str,
        default=None,
        help="Column name for the sequence key",
    )
    parser.add_argument(
        "--sequence-index",
        type=str,
        default=None,
        help="Column name for the sequence index (time column)",
    )
    parser.add_argument(
        "--context-columns",
        type=str,
        nargs="*",
        default=None,
        help="Context columns (constant within each sequence)",
    )
    parser.add_argument(
        "--num-sequences",
        type=int,
        default=5,
        help="Number of synthetic sequences to generate (default: 5)",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=None,
        help="Fixed length per sequence (default: variable)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=128,
        help="Number of training epochs (default: 128)",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        default=True,
        help="Enable CUDA GPU acceleration (default: True)",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="Disable CUDA GPU acceleration",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory for output files (default: output)",
    )
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="Save the fitted synthesizer model to disk",
    )

    args = parser.parse_args()

    # Build config from YAML or CLI args
    if args.config:
        config = load_config(args.config)
    else:
        config = {
            "data": {
                "dataset_name": args.dataset or "nasdaq100_2019",
                "csv_path": args.csv_path,
                "sequence_key": args.sequence_key,
                "sequence_index": args.sequence_index,
            },
            "synthesis": {
                "context_columns": args.context_columns,
                "num_sequences": args.num_sequences,
                "sequence_length": args.sequence_length,
                "epochs": args.epochs,
                "cuda": not args.no_cuda,
            },
            "output": {
                "output_dir": args.output_dir,
                "save_synthetic": True,
                "save_model": args.save_model,
            },
        }

    run_pipeline(config)


if __name__ == "__main__":
    main()
