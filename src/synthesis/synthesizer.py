"""PARSynthesizer wrapper for sequential data synthesis.

Provides functions to create, fit, sample from, and persist a
PARSynthesizer model that generates synthetic sequential data
using an autoregressive deep learning approach (DeepEcho PARModel).
"""

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd
from sdv.metadata.metadata import Metadata
from sdv.sequential.par import PARSynthesizer

logger = logging.getLogger(__name__)


def create_synthesizer(
    metadata: Metadata,
    context_columns: Optional[List[str]] = None,
    epochs: int = 128,
    segment_size: Optional[int] = None,
    sample_size: int = 1,
    cuda: bool = True,
    verbose: bool = False,
    enforce_min_max_values: bool = True,
    enforce_rounding: bool = True,
) -> PARSynthesizer:
    """Create a PARSynthesizer instance for sequential data.

    The PARSynthesizer uses a Probabilistic AutoRegressive model
    from the DeepEcho library. It separates columns into context
    columns (constant within a sequence) and data columns (time-varying),
    modeling them with separate strategies.

    Args:
        metadata: SDV Metadata object with sequence key defined.
        context_columns: List of column names that remain constant
            within each sequence. These are modeled separately using
            a GaussianCopulaSynthesizer.
        epochs: Number of training epochs for the PAR model.
            Defaults to ``128``.
        segment_size: If set, splits long sequences into segments
            of this length for training. ``None`` uses full sequences.
        sample_size: Number of candidate samples to generate before
            selecting the most likely one. Defaults to ``1``.
        cuda: Whether to use GPU acceleration if available.
            Defaults to ``True``.
        verbose: Whether to print training progress. Defaults to ``False``.
        enforce_min_max_values: Clip numerical values to observed
            min/max range. Defaults to ``True``.
        enforce_rounding: Round numerical values to match the
            precision of the original data. Defaults to ``True``.

    Returns:
        An unfitted ``PARSynthesizer`` instance.

    Example:
        >>> synthesizer = create_synthesizer(metadata, context_columns=["region"])
    """
    logger.info(
        "Creating PARSynthesizer (epochs=%d, segment_size=%s, cuda=%s)",
        epochs,
        segment_size,
        cuda,
    )
    synthesizer = PARSynthesizer(
        metadata=metadata,
        context_columns=context_columns or [],
        epochs=epochs,
        segment_size=segment_size,
        sample_size=sample_size,
        cuda=cuda,
        verbose=verbose,
        enforce_min_max_values=enforce_min_max_values,
        enforce_rounding=enforce_rounding,
    )
    logger.info(
        "PARSynthesizer created with context_columns=%s",
        context_columns or [],
    )
    return synthesizer


def fit_synthesizer(
    synthesizer: PARSynthesizer,
    data: pd.DataFrame,
) -> PARSynthesizer:
    """Fit the PARSynthesizer on sequential data.

    During fitting, the synthesizer:
    1. Extracts context columns per unique sequence key
    2. Fits a GaussianCopulaSynthesizer on the context data
    3. Assembles row-level data into sequences
    4. Trains the DeepEcho PARModel on the sequential patterns

    Args:
        synthesizer: An unfitted PARSynthesizer instance.
        data: The sequential DataFrame to train on. Must contain
            the sequence key column and be sorted by sequence key
            and time.

    Returns:
        The fitted PARSynthesizer (same instance, mutated in place).

    Example:
        >>> synthesizer = fit_synthesizer(synthesizer, train_data)
    """
    logger.info("Fitting PARSynthesizer on %d rows", len(data))
    synthesizer.fit(data)
    logger.info("PARSynthesizer fitting complete")
    return synthesizer


def sample_sequences(
    synthesizer: PARSynthesizer,
    num_sequences: int,
    sequence_length: Optional[int] = None,
) -> pd.DataFrame:
    """Generate synthetic sequential data from a fitted PARSynthesizer.

    The sampling process:
    1. Generates context column values from the context synthesizer
    2. Produces sequential data conditioned on those contexts
    3. Assigns new unique sequence keys to each generated sequence

    Args:
        synthesizer: A fitted PARSynthesizer instance.
        num_sequences: Number of synthetic sequences (entities) to generate.
        sequence_length: Fixed length for each generated sequence.
            If ``None``, the model samples variable-length sequences
            matching the training distribution.

    Returns:
        A DataFrame containing the synthetic sequential data with
        the same schema as the training data.

    Example:
        >>> synthetic_data = sample_sequences(synthesizer, num_sequences=100)
    """
    logger.info(
        "Sampling %d synthetic sequences (sequence_length=%s)",
        num_sequences,
        sequence_length,
    )
    synthetic_data = synthesizer.sample(
        num_sequences=num_sequences,
        sequence_length=sequence_length,
    )
    logger.info("Generated %d synthetic rows", len(synthetic_data))
    return synthetic_data


def save_synthesizer(
    synthesizer: PARSynthesizer,
    filepath: str,
) -> None:
    """Save a fitted PARSynthesizer to disk.

    Args:
        synthesizer: A fitted PARSynthesizer instance to serialize.
        filepath: Destination path for the saved model file (.pkl).

    Example:
        >>> save_synthesizer(synthesizer, "models/par_model.pkl")
    """
    filepath = str(Path(filepath))
    logger.info("Saving synthesizer to %s", filepath)
    synthesizer.save(filepath)
    logger.info("Synthesizer saved successfully")


def load_synthesizer(filepath: str) -> PARSynthesizer:
    """Load a previously saved PARSynthesizer from disk.

    Args:
        filepath: Path to the serialized synthesizer file (.pkl).

    Returns:
        The loaded ``PARSynthesizer`` instance, ready for sampling.

    Example:
        >>> synthesizer = load_synthesizer("models/par_model.pkl")
        >>> new_data = synthesizer.sample(num_sequences=50)
    """
    filepath = str(Path(filepath))
    logger.info("Loading synthesizer from %s", filepath)
    synthesizer = PARSynthesizer.load(filepath)
    logger.info("Synthesizer loaded successfully")
    return synthesizer
