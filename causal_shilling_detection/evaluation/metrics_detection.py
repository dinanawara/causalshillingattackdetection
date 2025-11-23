"""
Detection metrics for shilling attack detection evaluation.

Provides accuracy, F1, recall, precision, and ROC-AUC metrics.
"""

from typing import Dict, List, Optional, Any, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from ..config import EVALUATION_CONFIG
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)


class DetectionMetrics:
    """
    Metrics calculator for detection evaluation.
    """

    def __init__(self, metrics: Optional[List[str]] = None):
        """
        Initialize detection metrics calculator.

        Args:
            metrics: List of metrics to compute (defaults to config)
        """
        self.metrics = metrics or EVALUATION_CONFIG["detection_metrics"]

    def compute_all(
        self,
        y_true: Union[List[bool], np.ndarray],
        y_pred: Union[List[bool], np.ndarray],
        y_proba: Optional[Union[List[float], np.ndarray]] = None,
    ) -> Dict[str, float]:
        """
        Compute all detection metrics.

        Args:
            y_true: True labels (binary)
            y_pred: Predicted labels (binary)
            y_proba: Optional predicted probabilities

        Returns:
            Dictionary of metric values
        """
        results = {}

        y_true = np.array(y_true).astype(bool)
        y_pred = np.array(y_pred).astype(bool)

        if "accuracy" in self.metrics:
            results["accuracy"] = float(accuracy_score(y_true, y_pred))

        if "precision" in self.metrics:
            results["precision"] = float(
                precision_score(y_true, y_pred, zero_division=0)
            )

        if "recall" in self.metrics:
            results["recall"] = float(recall_score(y_true, y_pred, zero_division=0))

        if "f1" in self.metrics:
            results["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

        if "roc_auc" in self.metrics:
            if y_proba is not None:
                y_proba = np.array(y_proba)
                try:
                    results["roc_auc"] = float(roc_auc_score(y_true, y_proba))
                except ValueError as e:
                    logger.warning(f"Could not compute ROC-AUC: {e}")
                    results["roc_auc"] = 0.0
            else:
                logger.warning("y_proba not provided - skipping ROC-AUC")
                results["roc_auc"] = 0.0

        return results

    def compute_confusion_matrix(
        self,
        y_true: Union[List[bool], np.ndarray],
        y_pred: Union[List[bool], np.ndarray],
    ) -> np.ndarray:
        """
        Compute confusion matrix.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Confusion matrix (2x2)
        """
        y_true = np.array(y_true).astype(bool)
        y_pred = np.array(y_pred).astype(bool)
        return confusion_matrix(y_true, y_pred)

    def compute_classification_report(
        self,
        y_true: Union[List[bool], np.ndarray],
        y_pred: Union[List[bool], np.ndarray],
    ) -> str:
        """
        Compute classification report.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Classification report string
        """
        y_true = np.array(y_true).astype(bool)
        y_pred = np.array(y_pred).astype(bool)
        return classification_report(y_true, y_pred, zero_division=0)

    def evaluate_detection_results(
        self,
        results: List[Dict[str, Any]],
        ground_truth: List[bool],
        extract_prediction: Optional[callable] = None,
        extract_confidence: Optional[callable] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate detection results against ground truth.

        Args:
            results: List of detection result dictionaries
            ground_truth: List of true labels
            extract_prediction: Function to extract prediction from result dict
            extract_confidence: Function to extract confidence from result dict

        Returns:
            Dictionary with evaluation metrics
        """
        if extract_prediction is None:
            extract_prediction = lambda r: r.get("is_shilling", False)

        if extract_confidence is None:
            extract_confidence = lambda r: r.get("confidence", 0.5)

        y_pred = [extract_prediction(r) for r in results]
        y_proba = [extract_confidence(r) for r in results]

        metrics = self.compute_all(ground_truth, y_pred, y_proba)
        cm = self.compute_confusion_matrix(ground_truth, y_pred)
        report = self.compute_classification_report(ground_truth, y_pred)

        return {
            "metrics": metrics,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }


def compute_detection_metrics(
    y_true: Union[List[bool], np.ndarray],
    y_pred: Union[List[bool], np.ndarray],
    y_proba: Optional[Union[List[float], np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Convenience function to compute detection metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Optional predicted probabilities

    Returns:
        Dictionary of metric values
    """
    calculator = DetectionMetrics()
    return calculator.compute_all(y_true, y_pred, y_proba)

