"""
Embedding utilities for intent recognition.

Provides TF-IDF, SBERT, and hybrid embedding methods.
"""

from typing import List, Optional, Union
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from ..config import INTENT_CONFIG, EMBEDDING_MODELS
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

try:
    from sentence_transformers import SentenceTransformer

    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not available - SBERT embeddings disabled")


class EmbeddingGenerator:
    """
    Generator for text embeddings using various methods.
    """

    def __init__(
        self,
        method: Optional[str] = None,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
    ):
        """
        Initialize embedding generator.

        Args:
            method: Embedding method ("tfidf", "sbert", "hybrid")
            model_name: SBERT model name (for sbert/hybrid methods)
            dimension: Target embedding dimension
        """
        self.method = method or INTENT_CONFIG["embedding"]["method"]
        self.model_name = model_name or EMBEDDING_MODELS["default"]
        self.dimension = dimension or INTENT_CONFIG["embedding"]["dimension"]

        self.tfidf_vectorizer = None
        self.sbert_model = None

        self._initialize_models()

    def _initialize_models(self) -> None:
        """Initialize embedding models."""
        if self.method in ["tfidf", "hybrid"]:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=self.dimension,
                ngram_range=(1, 2),
            )

        if self.method in ["sbert", "hybrid"]:
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                raise ImportError(
                    "sentence-transformers required for SBERT embeddings"
                )
            # TODO: Initialize SBERT model
            # self.sbert_model = SentenceTransformer(self.model_name)
            logger.info(f"SBERT model {self.model_name} will be loaded on first use")

    def generate_embeddings(self, texts: List[str], fit: bool = True) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings
            fit: Whether to fit models (for TF-IDF)

        Returns:
            Array of embeddings (n_samples, n_features)
        """
        if self.method == "tfidf":
            return self._generate_tfidf_embeddings(texts, fit)
        elif self.method == "sbert":
            return self._generate_sbert_embeddings(texts)
        elif self.method == "hybrid":
            return self._generate_hybrid_embeddings(texts, fit)
        else:
            raise ValueError(f"Unknown embedding method: {self.method}")

    def _generate_tfidf_embeddings(
        self, texts: List[str], fit: bool = True
    ) -> np.ndarray:
        """
        Generate TF-IDF embeddings.

        Args:
            texts: List of text strings
            fit: Whether to fit vectorizer

        Returns:
            TF-IDF embedding matrix
        """
        if fit:
            embeddings = self.tfidf_vectorizer.fit_transform(texts)
        else:
            if self.tfidf_vectorizer is None:
                raise ValueError("TF-IDF vectorizer not fitted")
            embeddings = self.tfidf_vectorizer.transform(texts)

        return embeddings.toarray()

    def _generate_sbert_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate SBERT embeddings.

        Args:
            texts: List of text strings

        Returns:
            SBERT embedding matrix
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers not available")

        # TODO: Implement SBERT embedding generation
        # if self.sbert_model is None:
        #     self.sbert_model = SentenceTransformer(self.model_name)
        # embeddings = self.sbert_model.encode(texts, show_progress_bar=False)
        # return embeddings

        logger.warning("SBERT embeddings not implemented - returning placeholder")
        # Placeholder: random embeddings
        return np.random.rand(len(texts), self.dimension)

    def _generate_hybrid_embeddings(
        self, texts: List[str], fit: bool = True
    ) -> np.ndarray:
        """
        Generate hybrid (TF-IDF + SBERT) embeddings.

        Args:
            texts: List of text strings
            fit: Whether to fit TF-IDF vectorizer

        Returns:
            Hybrid embedding matrix
        """
        tfidf_embeddings = self._generate_tfidf_embeddings(texts, fit)
        sbert_embeddings = self._generate_sbert_embeddings(texts)

        # Normalize and concatenate
        from sklearn.preprocessing import normalize

        tfidf_norm = normalize(tfidf_embeddings, norm="l2")
        sbert_norm = normalize(sbert_embeddings, norm="l2")

        # Concatenate
        hybrid = np.hstack([tfidf_norm, sbert_norm])

        return hybrid

    def fit(self, texts: List[str]) -> None:
        """
        Fit embedding models on training texts.

        Args:
            texts: List of training text strings
        """
        if self.method in ["tfidf", "hybrid"]:
            self.tfidf_vectorizer.fit(texts)

    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to embeddings (without fitting).

        Args:
            texts: List of text strings

        Returns:
            Embedding matrix
        """
        return self.generate_embeddings(texts, fit=False)


def compute_similarity(
    embeddings1: np.ndarray, embeddings2: np.ndarray, metric: str = "cosine"
) -> np.ndarray:
    """
    Compute similarity between two sets of embeddings.

    Args:
        embeddings1: First embedding matrix (n_samples1, n_features)
        embeddings2: Second embedding matrix (n_samples2, n_features)
        metric: Similarity metric ("cosine", "euclidean", "dot")

    Returns:
        Similarity matrix (n_samples1, n_samples2)
    """
    from sklearn.metrics.pairwise import (
        cosine_similarity,
        euclidean_distances,
    )

    if metric == "cosine":
        return cosine_similarity(embeddings1, embeddings2)
    elif metric == "euclidean":
        # Convert distance to similarity (inverse)
        distances = euclidean_distances(embeddings1, embeddings2)
        return 1 / (1 + distances)
    elif metric == "dot":
        return np.dot(embeddings1, embeddings2.T)
    else:
        raise ValueError(f"Unknown similarity metric: {metric}")

