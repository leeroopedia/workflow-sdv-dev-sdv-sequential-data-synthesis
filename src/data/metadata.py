"""Metadata construction for sequential datasets.

Provides utilities to build SDV Metadata objects with proper
sequence key and context column definitions required by PARSynthesizer.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from sdv.metadata.metadata import Metadata

logger = logging.getLogger(__name__)


def build_metadata(
    data: pd.DataFrame,
    table_name: str = "table",
    sequence_key: Optional[str] = None,
    sequence_index: Optional[str] = None,
) -> Metadata:
    """Build an SDV Metadata object from a DataFrame with sequence annotations.

    Auto-detects column types and optionally sets the sequence key
    and sequence index columns for sequential data modeling.

    Args:
        data: The sequential DataFrame to describe.
        table_name: Name for the table in the metadata. Defaults to ``"table"``.
        sequence_key: Column name that identifies which entity each
            row belongs to (e.g., ``"Symbol"``). If provided, will be
            set as the sequence key in the metadata.
        sequence_index: Column name representing the temporal ordering
            within each sequence (e.g., ``"Date"``). If provided, will
            be set as the sequence index.

    Returns:
        An SDV ``Metadata`` object with column types detected and
        sequence key/index configured.

    Example:
        >>> metadata = build_metadata(df, sequence_key="device_id", sequence_index="timestamp")
    """
    logger.info("Detecting metadata from DataFrame with %d columns", len(data.columns))
    metadata = Metadata.detect_from_dataframe(data, table_name=table_name)

    if sequence_key:
        logger.info("Setting sequence key: %s", sequence_key)
        metadata.update_column(
            column_name=sequence_key,
            table_name=table_name,
            sdtype="id",
        )
        metadata.set_sequence_key(column_name=sequence_key, table_name=table_name)

    if sequence_index:
        logger.info("Setting sequence index: %s", sequence_index)
        metadata.set_sequence_index(column_name=sequence_index, table_name=table_name)

    metadata.validate()
    logger.info("Metadata validated successfully")
    return metadata


def load_metadata_from_json(
    filepath: str,
) -> Metadata:
    """Load a pre-defined Metadata object from a JSON file.

    Args:
        filepath: Path to the JSON metadata file.

    Returns:
        An SDV ``Metadata`` object loaded from the file.

    Example:
        >>> metadata = load_metadata_from_json("config/metadata.json")
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Metadata file not found: {filepath}")

    logger.info("Loading metadata from %s", filepath)
    metadata = Metadata.load_from_json(str(filepath))
    metadata.validate()
    logger.info("Metadata loaded and validated successfully")
    return metadata
