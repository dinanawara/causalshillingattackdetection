"""
Behavioral profile-based agent for shilling attack detection.

Analyzes user behavioral patterns to detect shilling attacks.
"""

from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
from ..config import DETECTION_CONFIG
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)


class ProfileAgent:
    """
    Behavioral profile-based detection agent.
    """

    def __init__(
        self,
        behavioral_features: Optional[List[str]] = None,
        threshold: Optional[float] = None,
    ):
        """
        Initialize profile-based detection agent.

        Args:
            behavioral_features: List of behavioral features to analyze
            threshold: Detection threshold (defaults to config)
        """
        self.behavioral_features = (
            behavioral_features
            or DETECTION_CONFIG["profile_agent"]["behavioral_features"]
        )
        self.threshold = threshold or DETECTION_CONFIG["profile_agent"]["threshold"]

    def detect(
        self,
        user_profile: Dict[str, Any],
        historical_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Detect shilling attack based on user behavioral profile.

        Args:
            user_profile: Dictionary containing user profile data:
                - user_id: str
                - ratings: List[float]
                - review_lengths: List[int]
                - timestamps: List[str/datetime]
                - product_categories: List[str]
                - etc.
            historical_data: Optional historical data for comparison

        Returns:
            Dictionary with detection results:
                - is_shilling: bool
                - confidence: float [0, 1]
                - feature_scores: Dict[str, float]
                - reasoning: str
        """
        # Extract behavioral features
        feature_scores = self._extract_features(user_profile, historical_data)

        # Compute overall confidence
        confidence = self._compute_confidence(feature_scores)

        # Generate reasoning
        reasoning = self._generate_reasoning(feature_scores, confidence)

        return {
            "is_shilling": confidence >= self.threshold,
            "confidence": confidence,
            "feature_scores": feature_scores,
            "reasoning": reasoning,
        }

    def _extract_features(
        self,
        user_profile: Dict[str, Any],
        historical_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, float]:
        """
        Extract behavioral features from user profile.

        Args:
            user_profile: User profile dictionary
            historical_data: Optional historical data

        Returns:
            Dictionary of feature scores
        """
        feature_scores = {}

        # Rating variance
        if "rating_variance" in self.behavioral_features:
            ratings = user_profile.get("ratings", [])
            if len(ratings) > 0:
                variance = np.var(ratings)
                # Low variance with extreme values is suspicious
                mean_rating = np.mean(ratings)
                if variance < 0.1 and (mean_rating >= 4.5 or mean_rating <= 1.5):
                    feature_scores["rating_variance"] = 0.8
                elif variance < 0.5:
                    feature_scores["rating_variance"] = 0.5
                else:
                    feature_scores["rating_variance"] = 0.2
            else:
                feature_scores["rating_variance"] = 0.0

        # Review length standard deviation
        if "review_length_std" in self.behavioral_features:
            review_lengths = user_profile.get("review_lengths", [])
            if len(review_lengths) > 1:
                std_length = np.std(review_lengths)
                # Very consistent review lengths might be suspicious
                if std_length < 10:
                    feature_scores["review_length_std"] = 0.6
                else:
                    feature_scores["review_length_std"] = 0.2
            else:
                feature_scores["review_length_std"] = 0.0

        # Temporal clustering
        if "temporal_clustering" in self.behavioral_features:
            timestamps = user_profile.get("timestamps", [])
            if len(timestamps) > 1:
                clustering_score = self._compute_temporal_clustering(timestamps)
                feature_scores["temporal_clustering"] = clustering_score
            else:
                feature_scores["temporal_clustering"] = 0.0

        # TODO: Add more behavioral features
        # - Product category diversity
        # - Review timing patterns
        # - Rating distribution skewness
        # - Review similarity scores

        return feature_scores

    def _compute_temporal_clustering(self, timestamps: List[Any]) -> float:
        """
        Compute temporal clustering score.

        High clustering (reviews in short time windows) is suspicious.

        Args:
            timestamps: List of timestamps

        Returns:
            Clustering score [0, 1]
        """
        # TODO: Implement temporal clustering analysis
        # Convert timestamps to datetime if needed
        # Compute time differences
        # Identify clusters
        # Return clustering score

        # Placeholder implementation
        if len(timestamps) < 2:
            return 0.0

        # Simple heuristic: if many reviews in short time, suspicious
        # This is a placeholder - implement proper temporal analysis
        return 0.5

    def _compute_confidence(self, feature_scores: Dict[str, float]) -> float:
        """
        Compute overall confidence from feature scores.

        Args:
            feature_scores: Dictionary of feature scores

        Returns:
            Overall confidence score [0, 1]
        """
        if not feature_scores:
            return 0.0

        # Weighted average of feature scores
        # TODO: Allow configurable weights
        weights = {
            "rating_variance": 0.4,
            "review_length_std": 0.3,
            "temporal_clustering": 0.3,
        }

        weighted_sum = 0.0
        total_weight = 0.0

        for feature, score in feature_scores.items():
            weight = weights.get(feature, 0.1)
            weighted_sum += weight * score
            total_weight += weight

        if total_weight > 0:
            return weighted_sum / total_weight
        else:
            return np.mean(list(feature_scores.values()))

    def _generate_reasoning(
        self, feature_scores: Dict[str, float], confidence: float
    ) -> str:
        """
        Generate human-readable reasoning for detection result.

        Args:
            feature_scores: Dictionary of feature scores
            confidence: Overall confidence score

        Returns:
            Reasoning string
        """
        top_features = sorted(
            feature_scores.items(), key=lambda x: x[1], reverse=True
        )[:3]

        reasoning_parts = [f"Overall confidence: {confidence:.2f}"]
        for feature, score in top_features:
            reasoning_parts.append(f"{feature}: {score:.2f}")

        return "; ".join(reasoning_parts)

    def detect_batch(
        self,
        user_profiles: List[Dict[str, Any]],
        historical_data: Optional[pd.DataFrame] = None,
    ) -> List[Dict[str, Any]]:
        """
        Detect shilling attacks in a batch of user profiles.

        Args:
            user_profiles: List of user profile dictionaries
            historical_data: Optional historical data

        Returns:
            List of detection result dictionaries
        """
        results = []
        for profile in user_profiles:
            result = self.detect(profile, historical_data)
            results.append(result)

        return results

