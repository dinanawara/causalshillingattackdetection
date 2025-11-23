"""
Configuration module for Causal Shilling Attack Detection.

Stores model names, paths, hyperparameters, and constants used throughout
the package.

IMPORTANT: Never commit API keys or tokens to version control.
Use environment variables for sensitive credentials.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
EXAMPLES_DIR = BASE_DIR / "examples"

# Model configurations
LLM_MODELS = {
    "mistral": "mistralai/Mistral-7B-Instruct-v0.2",
    "llama": "meta-llama/Llama-2-7b-chat-hf",
    "default": "mistralai/Mistral-7B-Instruct-v0.2",
}

EMBEDDING_MODELS = {
    "sbert": "sentence-transformers/all-MiniLM-L6-v2",
    "default": "sentence-transformers/all-MiniLM-L6-v2",
}

# Detection agent hyperparameters
DETECTION_CONFIG = {
    "text_agent": {
        "temperature": 0.3,
        "max_tokens": 512,
        "top_p": 0.9,
    },
    "rating_agent": {
        "statistical_threshold": 0.7,
        "llm_temperature": 0.3,
        "max_tokens": 256,
    },
    "profile_agent": {
        "behavioral_features": [
            "rating_variance",
            "review_length_std",
            "temporal_clustering",
        ],
        "threshold": 0.65,
    },
    "meta_agent": {
        "fusion_method": "weighted_average",  # or "bayesian", "ensemble"
        "weights": {
            "text": 0.4,
            "rating": 0.35,
            "profile": 0.25,
        },
    },
}

# Intent recognition hyperparameters
INTENT_CONFIG = {
    "few_shot_settings": [0, 1, 3, 5],
    "clustering": {
        "algorithm": "hdbscan",
        "min_cluster_size": 5,
        "min_samples": 3,
        "metric": "euclidean",
    },
    "embedding": {
        "method": "sbert",  # or "tfidf", "hybrid"
        "dimension": 384,
    },
}

# Causal inference hyperparameters
CAUSALITY_CONFIG = {
    "estimator": "propensity_score_matching",  # or "iv", "difference_in_differences"
    "refutation_tests": {
        "random_common_cause": True,
        "placebo_treatment": True,
        "subset_data": True,
    },
    "confidence_level": 0.95,
}

# Feature engineering parameters
FEATURE_CONFIG = {
    "rating_entropy": {
        "bins": 10,
    },
    "sentiment": {
        "model": "vader",  # or "textblob", "transformers"
    },
    "temporal": {
        "window_size": 7,  # days
        "granularity": "daily",
    },
}

# Evaluation metrics
EVALUATION_CONFIG = {
    "detection_metrics": ["accuracy", "precision", "recall", "f1", "roc_auc"],
    "intent_metrics": ["silhouette_score", "cluster_confidence_correlation"],
    "visualization": {
        "umap_dimensions": 2,  # or 3
        "n_neighbors": 15,
        "min_dist": 0.1,
    },
}

# Logging configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "colored": True,
}

# File paths
PATHS = {
    "sample_profile": EXAMPLES_DIR / "sample_profile.json",
    "sample_prompt": EXAMPLES_DIR / "sample_prompt.txt",
}

# API Keys and Tokens (loaded from environment variables)
# NEVER hardcode API keys in this file!
# Set environment variables instead:
#   export HUGGINGFACE_TOKEN="your_token_here"
#   export OPENAI_API_KEY="your_key_here"
#   etc.

def get_api_key(key_name: str, default: Optional[str] = None) -> Optional[str]:
    """
    Get API key from environment variable.
    
    Args:
        key_name: Name of environment variable
        default: Default value if not found
        
    Returns:
        API key value or None
    """
    return os.getenv(key_name, default)

# Common API key names (use environment variables)
HUGGINGFACE_TOKEN = get_api_key("HUGGINGFACE_TOKEN")
OPENAI_API_KEY = get_api_key("OPENAI_API_KEY")
ANTHROPIC_API_KEY = get_api_key("ANTHROPIC_API_KEY")

# TODO: User configuration
# - Update model paths based on your local setup
# - Adjust hyperparameters based on your dataset
# - Modify paths to match your directory structure
# - Use environment variables for API keys (see get_api_key function above)


def get_config() -> Dict[str, Any]:
    """
    Get complete configuration dictionary.

    Returns:
        Dictionary containing all configuration settings.
    """
    return {
        "llm_models": LLM_MODELS,
        "embedding_models": EMBEDDING_MODELS,
        "detection": DETECTION_CONFIG,
        "intent": INTENT_CONFIG,
        "causality": CAUSALITY_CONFIG,
        "features": FEATURE_CONFIG,
        "evaluation": EVALUATION_CONFIG,
        "logging": LOGGING_CONFIG,
        "paths": PATHS,
    }


def update_config(section: str, key: str, value: Any) -> None:
    """
    Update a configuration value.

    Args:
        section: Configuration section name (e.g., "detection", "intent")
        key: Key within the section (supports nested keys with dot notation)
        value: New value to set
    """
    # TODO: Implement configuration update logic
    # This should allow runtime updates to configuration
    pass

