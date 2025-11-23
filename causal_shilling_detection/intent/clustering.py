"""
Clustering utilities for intent recognition.

Provides HDBSCAN clustering and silhouette score computation.
"""

from typing import List, Dict, Optional, Any, Tuple
import numpy as np
from ..config import INTENT_CONFIG
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

try:
    import hdbscan

    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    logger.warning("hdbscan not available - clustering disabled")

from sklearn.metrics import silhouette_score, silhouette_samples


class IntentClusterer:
    """
    Clustering for intent recognition using HDBSCAN.
    """

    def __init__(
        self,
        min_cluster_size: Optional[int] = None,
        min_samples: Optional[int] = None,
        metric: Optional[str] = None,
    ):
        """
        Initialize intent clusterer.

        Args:
            min_cluster_size: Minimum cluster size for HDBSCAN
            min_samples: Minimum samples for HDBSCAN
            metric: Distance metric
        """
        if not HDBSCAN_AVAILABLE:
            raise ImportError("hdbscan required for clustering")

        config = INTENT_CONFIG["clustering"]
        self.min_cluster_size = min_cluster_size or config["min_cluster_size"]
        self.min_samples = min_samples or config["min_samples"]
        self.metric = metric or config["metric"]

        self.clusterer = None
        self.labels_ = None
        self.probabilities_ = None

    def fit_predict(
        self, embeddings: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit clusterer and predict cluster labels.

        Args:
            embeddings: Embedding matrix (n_samples, n_features)

        Returns:
            Tuple of (cluster_labels, cluster_probabilities)
        """
        self.clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric=self.metric,
        )

        self.labels_ = self.clusterer.fit_predict(embeddings)
        self.probabilities_ = self.clusterer.probabilities_

        return self.labels_, self.probabilities_

    def compute_silhouette_score(
        self, embeddings: np.ndarray, labels: Optional[np.ndarray] = None
    ) -> float:
        """
        Compute silhouette score for clustering.

        Args:
            embeddings: Embedding matrix
            labels: Cluster labels (uses self.labels_ if None)

        Returns:
            Silhouette score
        """
        if labels is None:
            if self.labels_ is None:
                raise ValueError("No labels available - run fit_predict first")
            labels = self.labels_

        # Filter out noise points (label = -1)
        mask = labels != -1
        if np.sum(mask) < 2:
            return -1.0  # Not enough points for silhouette

        filtered_embeddings = embeddings[mask]
        filtered_labels = labels[mask]

        if len(np.unique(filtered_labels)) < 2:
            return -1.0  # Need at least 2 clusters

        return silhouette_score(filtered_embeddings, filtered_labels, metric=self.metric)

    def compute_silhouette_samples(
        self, embeddings: np.ndarray, labels: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Compute silhouette scores for each sample.

        Args:
            embeddings: Embedding matrix
            labels: Cluster labels (uses self.labels_ if None)

        Returns:
            Array of silhouette scores per sample
        """
        if labels is None:
            if self.labels_ is None:
                raise ValueError("No labels available - run fit_predict first")
            labels = self.labels_

        # Filter out noise points
        mask = labels != -1
        if np.sum(mask) < 2:
            return np.full(len(labels), -1.0)

        filtered_embeddings = embeddings[mask]
        filtered_labels = labels[mask]

        if len(np.unique(filtered_labels)) < 2:
            return np.full(len(labels), -1.0)

        sample_scores = silhouette_samples(
            filtered_embeddings, filtered_labels, metric=self.metric
        )

        # Create full array with -1 for noise points
        full_scores = np.full(len(labels), -1.0)
        full_scores[mask] = sample_scores

        return full_scores

    def get_cluster_info(self) -> Dict[str, Any]:
        """
        Get information about clusters.

        Returns:
            Dictionary with cluster information
        """
        if self.labels_ is None:
            raise ValueError("No clustering performed - run fit_predict first")

        unique_labels = np.unique(self.labels_)
        n_clusters = len(unique_labels[unique_labels != -1])
        n_noise = np.sum(self.labels_ == -1)

        cluster_sizes = {}
        for label in unique_labels:
            if label != -1:
                cluster_sizes[int(label)] = int(np.sum(self.labels_ == label))

        return {
            "n_clusters": n_clusters,
            "n_noise": int(n_noise),
            "cluster_sizes": cluster_sizes,
            "labels": self.labels_,
            "probabilities": self.probabilities_,
        }

    def compute_cluster_confidence_correlation(
        self, intent_confidences: np.ndarray
    ) -> float:
        """
        Compute correlation between cluster probabilities and intent confidences.

        Args:
            intent_confidences: Array of intent classification confidences

        Returns:
            Correlation coefficient
        """
        if self.probabilities_ is None:
            raise ValueError("No probabilities available - run fit_predict first")

        # Filter out noise points
        mask = self.labels_ != -1
        if np.sum(mask) < 2:
            return 0.0

        filtered_probs = self.probabilities_[mask]
        filtered_confidences = intent_confidences[mask]

        correlation = np.corrcoef(filtered_probs, filtered_confidences)[0, 1]

        return correlation if not np.isnan(correlation) else 0.0

