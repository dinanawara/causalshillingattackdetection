"""
Intent recognition metrics for evaluation.

Provides silhouette score and cluster-confidence correlation metrics.
"""

from typing import Dict, List, Optional, Any, Union
import numpy as np
from ..config import EVALUATION_CONFIG
from ..utils.logging_utils import get_logger
from ..intent.clustering import IntentClusterer

logger = get_logger(__name__)


class IntentMetrics:
    """
    Metrics calculator for intent recognition evaluation.
    """

    def __init__(self, metrics: Optional[List[str]] = None):
        """
        Initialize intent metrics calculator.

        Args:
            metrics: List of metrics to compute (defaults to config)
        """
        self.metrics = metrics or EVALUATION_CONFIG["intent_metrics"]

    def compute_silhouette_score(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        clusterer: Optional[IntentClusterer] = None,
    ) -> float:
        """
        Compute silhouette score for clustering.

        Args:
            embeddings: Embedding matrix
            labels: Cluster labels
            clusterer: Optional IntentClusterer instance

        Returns:
            Silhouette score
        """
        if clusterer is not None:
            return clusterer.compute_silhouette_score(embeddings, labels)
        else:
            # Use clusterer's method
            temp_clusterer = IntentClusterer()
            temp_clusterer.labels_ = labels
            return temp_clusterer.compute_silhouette_score(embeddings, labels)

    def compute_cluster_confidence_correlation(
        self,
        cluster_probabilities: np.ndarray,
        intent_confidences: np.ndarray,
        clusterer: Optional[IntentClusterer] = None,
    ) -> float:
        """
        Compute correlation between cluster probabilities and intent confidences.

        Args:
            cluster_probabilities: Array of cluster membership probabilities
            intent_confidences: Array of intent classification confidences
            clusterer: Optional IntentClusterer instance

        Returns:
            Correlation coefficient
        """
        if clusterer is not None:
            return clusterer.compute_cluster_confidence_correlation(intent_confidences)
        else:
            # Direct computation
            mask = ~np.isnan(cluster_probabilities) & ~np.isnan(intent_confidences)
            if np.sum(mask) < 2:
                return 0.0

            filtered_probs = cluster_probabilities[mask]
            filtered_confidences = intent_confidences[mask]

            correlation = np.corrcoef(filtered_probs, filtered_confidences)[0, 1]
            return float(correlation) if not np.isnan(correlation) else 0.0

    def compute_all(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        cluster_probabilities: Optional[np.ndarray] = None,
        intent_confidences: Optional[np.ndarray] = None,
        clusterer: Optional[IntentClusterer] = None,
    ) -> Dict[str, float]:
        """
        Compute all intent metrics.

        Args:
            embeddings: Embedding matrix
            labels: Cluster labels
            cluster_probabilities: Optional cluster probabilities
            intent_confidences: Optional intent classification confidences
            clusterer: Optional IntentClusterer instance

        Returns:
            Dictionary of metric values
        """
        results = {}

        if "silhouette_score" in self.metrics:
            results["silhouette_score"] = self.compute_silhouette_score(
                embeddings, labels, clusterer
            )

        if "cluster_confidence_correlation" in self.metrics:
            if cluster_probabilities is not None and intent_confidences is not None:
                results[
                    "cluster_confidence_correlation"
                ] = self.compute_cluster_confidence_correlation(
                    cluster_probabilities, intent_confidences, clusterer
                )
            else:
                logger.warning(
                    "cluster_probabilities and intent_confidences required for correlation"
                )
                results["cluster_confidence_correlation"] = 0.0

        return results

    def evaluate_intent_results(
        self,
        embeddings: np.ndarray,
        clusterer: IntentClusterer,
        intent_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Evaluate intent recognition results.

        Args:
            embeddings: Embedding matrix
            clusterer: IntentClusterer instance with fitted labels
            intent_results: List of intent classification results

        Returns:
            Dictionary with evaluation metrics
        """
        if clusterer.labels_ is None:
            raise ValueError("Clusterer must be fitted before evaluation")

        # Extract confidences from intent results
        intent_confidences = np.array(
            [r.get("confidence", 0.5) for r in intent_results]
        )

        metrics = self.compute_all(
            embeddings,
            clusterer.labels_,
            clusterer.probabilities_,
            intent_confidences,
            clusterer,
        )

        cluster_info = clusterer.get_cluster_info()

        return {
            "metrics": metrics,
            "cluster_info": cluster_info,
        }


def compute_intent_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    cluster_probabilities: Optional[np.ndarray] = None,
    intent_confidences: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Convenience function to compute intent metrics.

    Args:
        embeddings: Embedding matrix
        labels: Cluster labels
        cluster_probabilities: Optional cluster probabilities
        intent_confidences: Optional intent confidences

    Returns:
        Dictionary of metric values
    """
    calculator = IntentMetrics()
    return calculator.compute_all(
        embeddings, labels, cluster_probabilities, intent_confidences
    )

