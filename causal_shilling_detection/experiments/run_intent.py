"""
Orchestration script for intent recognition pipeline.

Runs all few-shot settings and clustering pipeline.
"""

from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from pathlib import Path
from ..intent.intent_llm import IntentLLM
from ..intent.embedding_utils import EmbeddingGenerator
from ..intent.clustering import IntentClusterer
from ..config import INTENT_CONFIG
from ..utils.logging_utils import setup_logger
from ..utils.io import save_json, load_csv

logger = setup_logger(__name__)


def run_intent_pipeline(
    data: pd.DataFrame,
    text_col: str = "review_text",
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Run complete intent recognition pipeline.

    Args:
        data: DataFrame with review data
        text_col: Name of review text column
        output_path: Optional path to save results

    Returns:
        Dictionary with intent recognition results
    """
    logger.info("Starting intent recognition pipeline")

    # Initialize components
    logger.info("Initializing intent recognition components")
    intent_llm = IntentLLM()
    embedding_generator = EmbeddingGenerator()
    clusterer = IntentClusterer()

    # Get review texts
    review_texts = data[text_col].tolist()

    # Run intent classification with all few-shot settings
    logger.info("Running intent classification with all few-shot settings")
    few_shot_settings = INTENT_CONFIG["few_shot_settings"]
    intent_results_all = {}

    for num_examples in few_shot_settings:
        logger.info(f"Running with {num_examples} few-shot examples")
        intent_results = intent_llm.classify_batch(review_texts, num_examples)
        intent_results_all[num_examples] = intent_results

    # Generate embeddings
    logger.info("Generating embeddings")
    embeddings = embedding_generator.generate_embeddings(review_texts, fit=True)

    # Perform clustering
    logger.info("Performing clustering")
    labels, probabilities = clusterer.fit_predict(embeddings)
    cluster_info = clusterer.get_cluster_info()

    # Compute metrics for each few-shot setting
    logger.info("Computing metrics")
    metrics_all = {}
    for num_examples, intent_results in intent_results_all.items():
        intent_confidences = np.array([r["confidence"] for r in intent_results])
        from ..evaluation.metrics_intent import IntentMetrics

        metrics_calculator = IntentMetrics()
        metrics = metrics_calculator.compute_all(
            embeddings, labels, probabilities, intent_confidences, clusterer
        )
        metrics_all[num_examples] = metrics

    # Compile results
    results = {
        "intent_results": intent_results_all,
        "embeddings": embeddings.tolist(),  # Convert to list for JSON
        "cluster_labels": labels.tolist(),
        "cluster_probabilities": probabilities.tolist(),
        "cluster_info": cluster_info,
        "metrics": metrics_all,
        "summary": {
            "total_reviews": len(review_texts),
            "n_clusters": cluster_info["n_clusters"],
            "n_noise": cluster_info["n_noise"],
        },
    }

    # Save results
    if output_path:
        # Save embeddings separately (they're large)
        embeddings_path = output_path.parent / f"{output_path.stem}_embeddings.npy"
        np.save(embeddings_path, embeddings)
        logger.info(f"Saved embeddings to {embeddings_path}")

        # Remove embeddings from results dict before saving JSON
        results_json = results.copy()
        results_json["embeddings"] = f"Saved to {embeddings_path.name}"
        save_json(results_json, output_path)
        logger.info(f"Saved results to {output_path}")

    logger.info("Intent recognition pipeline completed")
    return results


def main():
    """
    Main function for running intent pipeline from command line.
    """
    # TODO: Add command-line argument parsing
    # Example usage:
    # data = load_csv("data/reviews.csv")
    # results = run_intent_pipeline(data, output_path="results/intent_results.json")
    logger.info("Intent pipeline main function - implement CLI interface")


if __name__ == "__main__":
    main()

