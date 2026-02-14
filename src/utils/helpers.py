"""Helper utilities for the sequential synthesis workflow."""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def save_dataframe(
    data: pd.DataFrame,
    output_path: str,
    index: bool = False,
) -> None:
    """Save a DataFrame to CSV.

    Args:
        data: The DataFrame to save.
        output_path: Destination file path (.csv).
        index: Whether to include the DataFrame index. Defaults to ``False``.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=index)
    logger.info("Saved %d rows to %s", len(data), output_path)


def compare_shapes(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
) -> dict:
    """Compare basic shape statistics between real and synthetic data.

    Args:
        real_data: The original real data.
        synthetic_data: The generated synthetic data.

    Returns:
        A dictionary with shape comparison metrics.
    """
    return {
        "real_rows": len(real_data),
        "real_columns": len(real_data.columns),
        "synthetic_rows": len(synthetic_data),
        "synthetic_columns": len(synthetic_data.columns),
        "columns_match": list(real_data.columns) == list(synthetic_data.columns),
    }


def count_sequences(
    data: pd.DataFrame,
    sequence_key: str,
) -> dict:
    """Count sequence-level statistics in the data.

    Args:
        data: DataFrame containing sequential data.
        sequence_key: Name of the column that identifies sequences.

    Returns:
        A dictionary with sequence count and length statistics.
    """
    grouped = data.groupby(sequence_key).size()
    return {
        "num_sequences": len(grouped),
        "mean_sequence_length": float(grouped.mean()),
        "min_sequence_length": int(grouped.min()),
        "max_sequence_length": int(grouped.max()),
        "median_sequence_length": float(grouped.median()),
    }
