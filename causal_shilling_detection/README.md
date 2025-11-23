# Causal Multi-Agent Intent-Aware Shilling Attack Detection

A comprehensive Python package for detecting shilling attacks in recommendation systems using multi-agent detection, intent recognition, and causal inference.

## Overview

This package implements a research framework that combines:

1. **Multi-Agent Detection**: Three specialized agents (text-based, rating-based, profile-based) that detect shilling attacks from different perspectives, combined via a meta-agent
2. **Intent Recognition**: LLM-based intent classification with few-shot learning and clustering analysis
3. **Causal Inference**: Average Treatment Effect (ATT) estimation with refutation tests to understand the causal impact of shilling attacks

## Package Structure

```
causal_shilling_detection/
├── __init__.py
├── config.py                 # Configuration and hyperparameters
├── utils/                    # Utility modules
│   ├── io.py                # Data I/O (JSON, CSV, pickle)
│   ├── text_cleaning.py     # Text preprocessing
│   └── logging_utils.py     # Colored logging
├── detection/               # Detection agents
│   ├── agent_text.py       # Text-based LLM agent
│   ├── agent_rating.py     # Statistical + LLM hybrid agent
│   ├── agent_profile.py    # Behavioral profile agent
│   └── meta_agent.py       # Probabilistic fusion
├── intent/                  # Intent recognition
│   ├── intent_prompts.py   # Few-shot prompt builders
│   ├── intent_llm.py       # LLM wrapper for intent
│   ├── embedding_utils.py  # TF-IDF + SBERT embeddings
│   └── clustering.py       # HDBSCAN clustering
├── causality/              # Causal inference
│   ├── causal_estimators.py # ATT estimation
│   ├── refutation_tests.py  # Robustness tests
│   └── feature_engineering.py # Feature extraction
├── evaluation/             # Evaluation metrics
│   ├── metrics_detection.py # Detection metrics
│   ├── metrics_intent.py   # Intent metrics
│   └── visualization.py    # UMAP plots
├── experiments/            # Pipeline orchestration
│   ├── run_detection.py    # Detection pipeline
│   ├── run_intent.py       # Intent pipeline
│   ├── run_causal.py       # Causal pipeline
│   └── pipeline_full.py    # End-to-end pipeline
└── examples/               # Example files
    ├── sample_profile.json
    └── sample_prompt.txt
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd PHD4-CausalShillingAttack
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables for API keys (if needed):
```bash
# For HuggingFace models
export HUGGINGFACE_TOKEN="your_token_here"

# For OpenAI models (if used)
export OPENAI_API_KEY="your_key_here"

# For Anthropic models (if used)
export ANTHROPIC_API_KEY="your_key_here"
```

**Important**: Never commit API keys or tokens to version control. Always use environment variables.

## Quick Start

### Basic Usage

```python
import pandas as pd
from causal_shilling_detection.experiments.pipeline_full import run_full_pipeline

# Load your data
data = pd.read_csv("data/reviews.csv")

# Run full pipeline
results = run_full_pipeline(
    data,
    text_col="review_text",
    rating_col="rating",
    user_id_col="user_id",
    product_id_col="product_id",
    output_dir="results/",
    run_detection=True,
    run_intent=True,
    run_causal=True
)
```

### Individual Components

#### Detection Pipeline

```python
from causal_shilling_detection.experiments.run_detection import run_detection_pipeline

results = run_detection_pipeline(
    data,
    text_col="review_text",
    rating_col="rating",
    output_path="results/detection.json"
)
```

#### Intent Recognition

```python
from causal_shilling_detection.experiments.run_intent import run_intent_pipeline

results = run_intent_pipeline(
    data,
    text_col="review_text",
    output_path="results/intent.json"
)
```

#### Causal Inference

```python
from causal_shilling_detection.experiments.run_causal import run_causal_pipeline

results = run_causal_pipeline(
    data,
    treatment="is_shilling",
    outcome="rating",
    covariates=["user_features", "product_features"],
    output_path="results/causal.json"
)
```

## Configuration

Edit `config.py` to customize:

- **Model names**: LLM models (Mistral, LLaMA), embedding models
- **Hyperparameters**: Detection thresholds, few-shot settings, clustering parameters
- **Paths**: Data directories, model paths, output directories

## Architecture

### Detection Agents

1. **Text Agent**: Uses LLMs to analyze review text for suspicious patterns
2. **Rating Agent**: Combines statistical analysis of rating distributions with LLM reasoning
3. **Profile Agent**: Analyzes user behavioral patterns (rating variance, review length consistency, temporal clustering)
4. **Meta Agent**: Fuses agent outputs using weighted averaging, Bayesian combination, or ensemble voting

### Intent Recognition

- **Few-Shot Learning**: Configurable number of examples (0, 1, 3, 5 shots)
- **Embeddings**: TF-IDF, SBERT, or hybrid embeddings
- **Clustering**: HDBSCAN for intent cluster discovery
- **Metrics**: Silhouette score, cluster-confidence correlation

### Causal Inference

- **ATT Estimation**: Propensity Score Matching, IV, or Difference-in-Differences
- **Refutation Tests**: Random Common Cause, Placebo Treatment, Subset Data
- **Feature Engineering**: Rating entropy, sentiment scores, temporal features

## Data Format

Expected input DataFrame columns:

- `review_text`: Review text content
- `rating`: Numerical rating (e.g., 1-5)
- `user_id`: User identifier
- `product_id`: Product identifier
- `timestamp`: Optional timestamp for temporal analysis

## Output Format

Results are saved as JSON files containing:

- **Detection Results**: Agent outputs, meta-agent fusion, confidence scores
- **Intent Results**: Intent classifications, embeddings, cluster assignments, metrics
- **Causal Results**: ATT estimates, confidence intervals, refutation test results

## Evaluation

The package provides comprehensive evaluation metrics:

- **Detection**: Accuracy, Precision, Recall, F1, ROC-AUC
- **Intent**: Silhouette score, cluster-confidence correlation
- **Visualization**: UMAP 2D/3D plots, confusion matrices, ROC curves

## Development

### TODOs

Each module contains TODO comments indicating where implementation is needed:

- LLM model initialization and inference
- Advanced feature engineering
- Complete refutation test implementations
- CLI argument parsing for experiment scripts

### Adding New Features

1. Follow the modular structure
2. Add configuration to `config.py`
3. Include type hints and docstrings
4. Add logging statements
5. Update this README

## Dependencies

See `requirements.txt` for complete list. Key dependencies:

- `numpy`, `pandas`: Data manipulation
- `scikit-learn`: Machine learning utilities
- `hdbscan`: Clustering
- `sentence-transformers`: Embeddings
- `transformers`, `torch`: LLM support
- `umap-learn`: Dimensionality reduction
- `matplotlib`: Visualization

## Citation

If you use this package in your research, please cite:

```bibtex
@software{causal_shilling_detection,
  title={Causal Multi-Agent Intent-Aware Shilling Attack Detection},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/PHD4-CausalShillingAttack}
}
```

## License

[Specify your license here]

## Contact

[Your contact information]

