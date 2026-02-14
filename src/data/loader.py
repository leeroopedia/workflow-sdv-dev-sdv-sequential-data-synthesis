"""Data loading utilities for sequential datasets.

Provides functions to load sequential data from SDV demo datasets
or from local CSV files. Data must contain a sequence key column
that groups rows into entity-level timelines.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import pandas as pd
from sdv.datasets.demo import download_demo
from sdv.metadata.metadata import Metadata

logger = logging.getLogger(__name__)


def load_sequential_data(
    dataset_name: str = "nasdaq100_2019",
    output_folder: Optional[str] = None,
) -> Tuple[pd.DataFrame, Metadata]:
    """Load a sequential demo dataset from SDV's public S3 bucket.

    Args:
        dataset_name: Name of the sequential dataset in the SDV demo
            repository. Defaults to ``"nasdaq100_2019"``.
        output_folder: Optional local folder path to save the downloaded
            data. If ``None``, data is loaded in-memory only.

    Returns:
        A tuple of ``(data, metadata)`` where ``data`` is a pandas
        DataFrame containing the sequential records, and ``metadata``
        is an SDV ``Metadata`` object describing the table schema.

    Example:
        >>> data, metadata = load_sequential_data("nasdaq100_2019")
        >>> print(data.shape)
    """
    logger.info("Downloading SDV demo dataset '%s' (modality=sequential)", dataset_name)
    data, metadata = download_demo(
        modality="sequential",
        dataset_name=dataset_name,
        output_folder_name=output_folder,
    )
    logger.info("Loaded %d rows with %d columns", len(data), len(data.columns))
    return data, metadata


def load_csv_data(
    csv_path: Union[str, Path],
    sort_by: Optional[list] = None,
) -> pd.DataFrame:
    """Load sequential data from a local CSV file.

    Args:
        csv_path: Path to the CSV file containing sequential data.
        sort_by: Optional list of column names to sort the data by.
            Typically ``[sequence_key, timestamp_column]``.

    Returns:
        A pandas DataFrame with the loaded data.

    Example:
        >>> df = load_csv_data("data/sensors.csv", sort_by=["device_id", "timestamp"])
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    logger.info("Loading sequential data from %s", csv_path)
    data = pd.read_csv(csv_path)

    if sort_by:
        data = data.sort_values(sort_by).reset_index(drop=True)
        logger.info("Sorted data by %s", sort_by)

    logger.info("Loaded %d rows with %d columns", len(data), len(data.columns))
    return data
