"""Basic tests for the sequential data synthesis pipeline."""

import pytest
import pandas as pd


def test_load_sequential_data():
    """Test that SDV demo sequential data loads correctly."""
    from src.data.loader import load_sequential_data

    data, metadata = load_sequential_data("nasdaq100_2019")
    assert isinstance(data, pd.DataFrame)
    assert len(data) > 0
    assert metadata is not None


def test_compare_shapes():
    """Test the shape comparison utility."""
    from src.utils.helpers import compare_shapes

    df1 = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    df2 = pd.DataFrame({"a": [7, 8], "b": [9, 10]})
    result = compare_shapes(df1, df2)

    assert result["real_rows"] == 3
    assert result["synthetic_rows"] == 2
    assert result["columns_match"] is True


def test_count_sequences():
    """Test the sequence counting utility."""
    from src.utils.helpers import count_sequences

    df = pd.DataFrame({
        "key": ["A", "A", "A", "B", "B"],
        "value": [1, 2, 3, 4, 5],
    })
    result = count_sequences(df, "key")

    assert result["num_sequences"] == 2
    assert result["mean_sequence_length"] == 2.5
    assert result["min_sequence_length"] == 2
    assert result["max_sequence_length"] == 3
