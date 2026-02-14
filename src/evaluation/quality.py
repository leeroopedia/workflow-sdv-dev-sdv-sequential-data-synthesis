"""Quality evaluation functions for synthetic sequential data.

Uses SDMetrics to compute quality scores comparing real and synthetic
data distributions at the column and column-pair levels.
"""

import logging
from typing import Optional

import pandas as pd
from sdv.evaluation.single_table import evaluate_quality, run_diagnostic
from sdv.metadata.metadata import Metadata

logger = logging.getLogger(__name__)


def evaluate_synthetic_quality(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    metadata: Metadata,
    verbose: bool = True,
):
    """Evaluate the quality of synthetic data against the real data.

    Generates a ``QualityReport`` that measures how well the synthetic
    data preserves the statistical properties of the real data, including
    column-level distributions and column-pair correlations.

    Args:
        real_data: The original real sequential data.
        synthetic_data: The generated synthetic sequential data.
        metadata: SDV Metadata describing the data schema.
        verbose: Whether to print the report summary. Defaults to ``True``.

    Returns:
        A ``QualityReport`` object with an overall quality score
        (0.0 to 1.0) and per-property breakdowns.

    Example:
        >>> report = evaluate_synthetic_quality(real_data, synthetic_data, metadata)
        >>> print(f"Overall quality: {report.get_score():.2%}")
    """
    logger.info("Evaluating synthetic data quality (%d real vs %d synthetic rows)",
                len(real_data), len(synthetic_data))
    report = evaluate_quality(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata,
        verbose=verbose,
    )
    score = report.get_score()
    logger.info("Quality score: %.4f", score)
    return report


def run_diagnostic_report(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    metadata: Metadata,
    verbose: bool = True,
):
    """Run a diagnostic report on synthetic data.

    The diagnostic report checks for basic validity, structural
    integrity, and coverage of the synthetic data.

    Args:
        real_data: The original real sequential data.
        synthetic_data: The generated synthetic sequential data.
        metadata: SDV Metadata describing the data schema.
        verbose: Whether to print the report summary. Defaults to ``True``.

    Returns:
        A ``DiagnosticReport`` object with pass/fail diagnostics.

    Example:
        >>> diag = run_diagnostic_report(real_data, synthetic_data, metadata)
        >>> print(diag.get_results())
    """
    logger.info("Running diagnostic report")
    report = run_diagnostic(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata,
        verbose=verbose,
    )
    logger.info("Diagnostic report complete")
    return report
