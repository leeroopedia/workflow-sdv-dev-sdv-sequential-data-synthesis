# Sequential Data Synthesis with PARSynthesizer

> Generate realistic synthetic timeseries and sequential data that preserves temporal patterns, entity-level context, and statistical properties using SDV's Probabilistic AutoRegressive model.

## Overview

### What is this?

This workflow generates synthetic sequential data -- data where rows are ordered in time and grouped by entities (e.g., patients, devices, stock tickers). It uses the **PARSynthesizer** from the [SDV library](https://github.com/sdv-dev/SDV), which learns temporal dependencies within sequences using a deep learning autoregressive model from [DeepEcho](https://github.com/sdv-dev/DeepEcho).

### Why use this?

Real sequential data is often sensitive (health records, financial transactions) or scarce. This workflow lets you:

- **Augment limited datasets** with realistic synthetic sequences for model training
- **Share data safely** by generating synthetic versions that preserve statistical patterns without exposing real records
- **Test pipelines** with realistic timeseries data before production data is available
- **Balance datasets** by generating additional sequences for underrepresented entities

### When to use this?

Use this workflow when your data has these characteristics:

- Rows grouped by an entity identifier (sequence key) such as patient ID, device ID, or stock symbol
- Temporal ordering within each group (time steps, dates, or sequential events)
- Optionally, context columns that remain constant within a sequence (e.g., entity category, region)

**Example use cases:**

- IoT sensor readings grouped by device ID
- Patient health records over time
- Financial transaction sequences per account
- Stock price histories per ticker symbol

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-sdv-dev-sdv-sequential-data-synthesis.git
cd workflow-sdv-dev-sdv-sequential-data-synthesis
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with default settings (uses SDV's nasdaq100_2019 demo dataset)
python scripts/synthesize.py

# Run with a config file
python scripts/synthesize.py --config config/default.yaml

# Run with CLI arguments
python scripts/synthesize.py --dataset nasdaq100_2019 --num-sequences 10 --epochs 64
```

---

## Project Structure

```
workflow-sdv-dev-sdv-sequential-data-synthesis/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py           # Data loading (SDV demos + local CSV)
│   │   └── metadata.py         # Metadata construction and validation
│   ├── synthesis/
│   │   ├── __init__.py
│   │   └── synthesizer.py      # PARSynthesizer create/fit/sample/save
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── quality.py          # Quality and diagnostic reports
│   └── utils/
│       ├── __init__.py
│       └── helpers.py           # Data I/O and comparison utilities
├── scripts/
│   ├── synthesize.py           # Main pipeline entry point
│   └── evaluate.py             # Standalone evaluation script
└── tests/
    ├── __init__.py
    └── test_pipeline.py        # Basic pipeline tests
```

**Why this structure?** Sequential data synthesis is a data processing pipeline with distinct stages (load, configure, train, sample, evaluate). The `src/` modules separate these concerns so each can be used independently or composed into custom pipelines, while `scripts/` provides ready-to-run entry points.

---

## Configuration

The pipeline can be configured via a YAML file or CLI arguments. See [`config/default.yaml`](config/default.yaml) for all options.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.dataset_name` | SDV demo dataset to use | `"nasdaq100_2019"` |
| `data.csv_path` | Path to custom CSV data (overrides demo) | `null` |
| `data.sequence_key` | Column identifying sequences | Auto-detected from metadata |
| `data.sequence_index` | Column for temporal ordering | Auto-detected from metadata |
| `synthesis.context_columns` | Columns constant within each sequence | `null` |
| `synthesis.epochs` | Training epochs for the PAR model | `128` |
| `synthesis.num_sequences` | Number of synthetic sequences to generate | `5` |
| `synthesis.sequence_length` | Fixed length per sequence (`null` = variable) | `null` |
| `synthesis.segment_size` | Split long sequences into segments | `null` |
| `synthesis.cuda` | Use GPU acceleration if available | `true` |
| `output.output_dir` | Directory for output files | `"output"` |
| `output.save_model` | Save the fitted model to disk | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows six steps:

1. **Load sequential data** -- Obtain the real sequential dataset as a DataFrame, either from SDV's demo datasets or a local CSV file.

2. **Define metadata** -- Create or detect an SDV `Metadata` object describing column types, the sequence key, and optionally the sequence index.

3. **Initialize PARSynthesizer** -- Configure the synthesizer with context columns (entity-level attributes), training epochs, and hardware settings.

4. **Fit on data** -- Train the model: context columns are modeled by a GaussianCopulaSynthesizer, and sequential columns are learned by the DeepEcho PARModel.

5. **Sample synthetic sequences** -- Generate new entity timelines conditioned on synthetic context values.

6. **Evaluate quality** -- Compare real and synthetic data distributions using SDMetrics quality reports.

### Using Custom Data

```bash
python scripts/synthesize.py \
    --csv-path data/my_sensors.csv \
    --sequence-key device_id \
    --sequence-index timestamp \
    --context-columns region device_type \
    --num-sequences 50 \
    --epochs 200
```

### Evaluating Previously Generated Data

```bash
python scripts/evaluate.py \
    --real-data data/real.csv \
    --synthetic-data output/synthetic_data.csv \
    --metadata config/metadata.json \
    --sequence-key device_id \
    --run-diagnostic
```

### Saving and Reloading Models

```bash
# Save during synthesis
python scripts/synthesize.py --save-model --output-dir models

# Reload in Python
from src.synthesis.synthesizer import load_synthesizer, sample_sequences
synthesizer = load_synthesizer("models/par_synthesizer.pkl")
new_data = sample_sequences(synthesizer, num_sequences=100)
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all function signatures.

---

## References

- [SDV (Synthetic Data Vault)](https://github.com/sdv-dev/SDV) -- The core library for synthetic data generation
- [DeepEcho](https://github.com/sdv-dev/DeepEcho) -- Deep learning models for sequential data
- [SDV Documentation](https://docs.sdv.dev/sdv) -- Official SDV docs
- [SDMetrics](https://github.com/sdv-dev/SDMetrics) -- Metrics for evaluating synthetic data quality

---

## License

This project is provided under the [MIT License](https://opensource.org/licenses/MIT).
