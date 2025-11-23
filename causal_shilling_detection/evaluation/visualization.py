"""
Visualization utilities for detection and intent results.

Provides UMAP 2D/3D plots and other visualizations.
"""

from typing import Dict, List, Optional, Any, Union
import numpy as np
import matplotlib.pyplot as plt
from ..config import EVALUATION_CONFIG
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

try:
    import umap

    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    logger.warning("umap-learn not available - UMAP visualization disabled")


class Visualizer:
    """
    Visualizer for detection and intent results.
    """

    def __init__(
        self,
        umap_dimensions: Optional[int] = None,
        n_neighbors: Optional[int] = None,
        min_dist: Optional[float] = None,
    ):
        """
        Initialize visualizer.

        Args:
            umap_dimensions: Number of UMAP dimensions (2 or 3)
            n_neighbors: UMAP n_neighbors parameter
            min_dist: UMAP min_dist parameter
        """
        config = EVALUATION_CONFIG["visualization"]
        self.umap_dimensions = umap_dimensions or config["umap_dimensions"]
        self.n_neighbors = n_neighbors or config["n_neighbors"]
        self.min_dist = min_dist or config["min_dist"]

        if self.umap_dimensions not in [2, 3]:
            raise ValueError("umap_dimensions must be 2 or 3")

    def plot_umap(
        self,
        embeddings: np.ndarray,
        labels: Optional[np.ndarray] = None,
        colors: Optional[np.ndarray] = None,
        title: str = "UMAP Visualization",
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> plt.Figure:
        """
        Plot UMAP visualization of embeddings.

        Args:
            embeddings: Embedding matrix (n_samples, n_features)
            labels: Optional cluster labels for coloring
            colors: Optional color values for each point
            title: Plot title
            save_path: Optional path to save figure
            show: Whether to display figure

        Returns:
            Matplotlib figure
        """
        if not UMAP_AVAILABLE:
            raise ImportError("umap-learn required for UMAP visualization")

        # Reduce dimensions with UMAP
        reducer = umap.UMAP(
            n_components=self.umap_dimensions,
            n_neighbors=self.n_neighbors,
            min_dist=self.min_dist,
            random_state=42,
        )
        embedding_2d = reducer.fit_transform(embeddings)

        # Create figure
        fig = plt.figure(figsize=(10, 8))

        if self.umap_dimensions == 2:
            ax = fig.add_subplot(111)
            scatter = ax.scatter(
                embedding_2d[:, 0],
                embedding_2d[:, 1],
                c=colors if colors is not None else labels,
                cmap="viridis",
                alpha=0.6,
                s=50,
            )
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")
            if colors is None and labels is not None:
                plt.colorbar(scatter, ax=ax, label="Cluster")
        else:  # 3D
            ax = fig.add_subplot(111, projection="3d")
            scatter = ax.scatter(
                embedding_2d[:, 0],
                embedding_2d[:, 1],
                embedding_2d[:, 2],
                c=colors if colors is not None else labels,
                cmap="viridis",
                alpha=0.6,
                s=50,
            )
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")
            ax.set_zlabel("UMAP 3")
            if colors is None and labels is not None:
                plt.colorbar(scatter, ax=ax, label="Cluster")

        ax.set_title(title)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved UMAP plot to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

        return fig

    def plot_intent_clusters(
        self,
        embeddings: np.ndarray,
        cluster_labels: np.ndarray,
        intent_labels: Optional[List[str]] = None,
        title: str = "Intent Clusters",
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> plt.Figure:
        """
        Plot intent clusters with UMAP.

        Args:
            embeddings: Embedding matrix
            cluster_labels: Cluster labels
            intent_labels: Optional intent labels (promote/demote/genuine)
            title: Plot title
            save_path: Optional path to save figure
            show: Whether to display figure

        Returns:
            Matplotlib figure
        """
        # Map intent labels to colors if provided
        colors = None
        if intent_labels:
            intent_map = {"promote": 0, "demote": 1, "genuine": 2}
            colors = np.array([intent_map.get(label, -1) for label in intent_labels])

        return self.plot_umap(
            embeddings, cluster_labels, colors, title, save_path, show
        )

    def plot_detection_results(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> plt.Figure:
        """
        Plot detection results (confusion matrix, ROC curve, etc.).

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Optional predicted probabilities
            save_path: Optional path to save figure
            show: Whether to display figure

        Returns:
            Matplotlib figure
        """
        from sklearn.metrics import confusion_matrix, roc_curve, auc

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        axes[0].imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        axes[0].set_title("Confusion Matrix")
        axes[0].set_ylabel("True Label")
        axes[0].set_xlabel("Predicted Label")
        axes[0].set_xticks([0, 1])
        axes[0].set_yticks([0, 1])
        axes[0].set_xticklabels(["Not Shilling", "Shilling"])
        axes[0].set_yticklabels(["Not Shilling", "Shilling"])

        # Add text annotations
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                axes[0].text(
                    j,
                    i,
                    format(cm[i, j], "d"),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black",
                )

        # ROC curve
        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            roc_auc = auc(fpr, tpr)

            axes[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {roc_auc:.2f})")
            axes[1].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
            axes[1].set_xlim([0.0, 1.0])
            axes[1].set_ylim([0.0, 1.05])
            axes[1].set_xlabel("False Positive Rate")
            axes[1].set_ylabel("True Positive Rate")
            axes[1].set_title("ROC Curve")
            axes[1].legend(loc="lower right")
        else:
            axes[1].text(
                0.5,
                0.5,
                "No probability scores available",
                horizontalalignment="center",
                verticalalignment="center",
            )
            axes[1].set_title("ROC Curve")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Saved detection plot to {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

        return fig


def plot_umap_2d(
    embeddings: np.ndarray,
    labels: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Convenience function for 2D UMAP plot.

    Args:
        embeddings: Embedding matrix
        labels: Optional cluster labels
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    visualizer = Visualizer(umap_dimensions=2)
    return visualizer.plot_umap(embeddings, labels, save_path=save_path, show=False)

