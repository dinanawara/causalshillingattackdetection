"""
Feature engineering for causal inference.

Provides rating entropy, sentiment, and temporal features.
"""

from typing import Dict, List, Optional, Any, Union
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from ..config import FEATURE_CONFIG
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    logger.warning("vaderSentiment not available - using placeholder sentiment")


class FeatureEngineer:
    """
    Feature engineer for causal inference features.
    """

    def __init__(self):
        """Initialize feature engineer."""
        self.sentiment_analyzer = None
        self._initialize_sentiment_analyzer()

    def _initialize_sentiment_analyzer(self) -> None:
        """Initialize sentiment analyzer."""
        sentiment_config = FEATURE_CONFIG["sentiment"]
        if sentiment_config["model"] == "vader" and VADER_AVAILABLE:
            # TODO: Initialize VADER
            # self.sentiment_analyzer = SentimentIntensityAnalyzer()
            logger.info("VADER sentiment analyzer will be initialized on first use")
        else:
            logger.warning("Using placeholder sentiment analysis")

    def compute_rating_entropy(
        self, ratings: Union[List[float], np.ndarray], bins: Optional[int] = None
    ) -> float:
        """
        Compute entropy of rating distribution.

        Args:
            ratings: Array of ratings
            bins: Number of bins for histogram (defaults to config)

        Returns:
            Entropy value
        """
        if bins is None:
            bins = FEATURE_CONFIG["rating_entropy"]["bins"]

        ratings_array = np.array(ratings)

        # Create histogram
        hist, _ = np.histogram(ratings_array, bins=bins, range=(1.0, 5.0))

        # Normalize to probabilities
        probs = hist / np.sum(hist)

        # Compute entropy (avoid log(0))
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log2(probs))

        return float(entropy)

    def compute_sentiment_score(
        self, text: str, return_dict: bool = False
    ) -> Union[float, Dict[str, float]]:
        """
        Compute sentiment score for text.

        Args:
            text: Text string
            return_dict: Whether to return full sentiment dictionary

        Returns:
            Sentiment score (compound) or full dictionary
        """
        sentiment_config = FEATURE_CONFIG["sentiment"]

        if sentiment_config["model"] == "vader" and VADER_AVAILABLE:
            # TODO: Use VADER
            # if self.sentiment_analyzer is None:
            #     self.sentiment_analyzer = SentimentIntensityAnalyzer()
            # scores = self.sentiment_analyzer.polarity_scores(text)
            # if return_dict:
            #     return scores
            # return scores["compound"]
            logger.warning("VADER not fully implemented - using placeholder")
            return 0.0 if not return_dict else {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0}
        else:
            # Placeholder sentiment
            return 0.0 if not return_dict else {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0}

    def compute_temporal_features(
        self,
        timestamps: List[Union[str, datetime]],
        window_size: Optional[int] = None,
        granularity: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Compute temporal features from timestamps.

        Args:
            timestamps: List of timestamps
            window_size: Window size in days (defaults to config)
            granularity: Time granularity (defaults to config)

        Returns:
            Dictionary of temporal features
        """
        if window_size is None:
            window_size = FEATURE_CONFIG["temporal"]["window_size"]
        if granularity is None:
            granularity = FEATURE_CONFIG["temporal"]["granularity"]

        # Convert timestamps to datetime
        dt_timestamps = []
        for ts in timestamps:
            if isinstance(ts, str):
                try:
                    dt = pd.to_datetime(ts)
                except:
                    logger.warning(f"Could not parse timestamp: {ts}")
                    continue
            else:
                dt = ts
            dt_timestamps.append(dt)

        if len(dt_timestamps) < 2:
            return {
                "temporal_clustering": 0.0,
                "review_frequency": 0.0,
                "time_span_days": 0.0,
            }

        dt_timestamps = sorted(dt_timestamps)
        time_diffs = [
            (dt_timestamps[i + 1] - dt_timestamps[i]).days
            for i in range(len(dt_timestamps) - 1)
        ]

        # Temporal clustering: variance of time differences
        if len(time_diffs) > 0:
            clustering = np.var(time_diffs) if len(time_diffs) > 1 else 0.0
        else:
            clustering = 0.0

        # Review frequency: reviews per day
        total_span = (dt_timestamps[-1] - dt_timestamps[0]).days
        frequency = len(dt_timestamps) / max(total_span, 1)

        # Time span
        time_span = total_span

        return {
            "temporal_clustering": float(clustering),
            "review_frequency": float(frequency),
            "time_span_days": float(time_span),
        }

    def engineer_features(
        self,
        data: pd.DataFrame,
        rating_col: str = "rating",
        text_col: Optional[str] = None,
        timestamp_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Engineer all features for a dataset.

        Args:
            data: DataFrame with ratings and optional text/timestamps
            rating_col: Name of rating column
            text_col: Optional name of text column
            timestamp_col: Optional name of timestamp column

        Returns:
            DataFrame with additional engineered features
        """
        result = data.copy()

        # Rating entropy (per user or globally)
        if rating_col in data.columns:
            # TODO: Compute per-user entropy if user_id available
            ratings = data[rating_col].values
            result["rating_entropy"] = self.compute_rating_entropy(ratings)

        # Sentiment scores
        if text_col and text_col in data.columns:
            # TODO: Vectorize sentiment computation
            sentiments = [
                self.compute_sentiment_score(text) for text in data[text_col]
            ]
            result["sentiment_score"] = sentiments

        # Temporal features
        if timestamp_col and timestamp_col in data.columns:
            # TODO: Compute per-user temporal features if user_id available
            timestamps = data[timestamp_col].tolist()
            temporal_features = self.compute_temporal_features(timestamps)
            for key, value in temporal_features.items():
                result[f"temporal_{key}"] = value

        return result

