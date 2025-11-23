"""
Meta-agent for probabilistic fusion of detection agent outputs.

Combines results from text, rating, and profile agents using
probabilistic fusion methods.
"""

from typing import Dict, List, Optional, Any
import numpy as np
from ..config import DETECTION_CONFIG
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)


class MetaAgent:
    """
    Meta-agent that fuses outputs from multiple detection agents.
    """

    def __init__(
        self,
        fusion_method: Optional[str] = None,
        weights: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize meta-agent.

        Args:
            fusion_method: Fusion method ("weighted_average", "bayesian", "ensemble")
            weights: Dictionary of agent weights (defaults to config)
        """
        self.fusion_method = (
            fusion_method or DETECTION_CONFIG["meta_agent"]["fusion_method"]
        )
        self.weights = weights or DETECTION_CONFIG["meta_agent"]["weights"]

        # Normalize weights
        total_weight = sum(self.weights.values())
        if total_weight > 0:
            self.weights = {k: v / total_weight for k, v in self.weights.items()}

    def fuse(
        self,
        text_result: Optional[Dict[str, Any]] = None,
        rating_result: Optional[Dict[str, Any]] = None,
        profile_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Fuse results from multiple detection agents.

        Args:
            text_result: Result from text agent
            rating_result: Result from rating agent
            profile_result: Result from profile agent

        Returns:
            Fused detection result:
                - is_shilling: bool
                - confidence: float [0, 1]
                - agent_contributions: Dict[str, float]
                - reasoning: str
        """
        agent_results = {
            "text": text_result,
            "rating": rating_result,
            "profile": profile_result,
        }

        # Filter out None results
        available_results = {
            k: v for k, v in agent_results.items() if v is not None
        }

        if not available_results:
            raise ValueError("At least one agent result must be provided")

        # Fuse based on method
        if self.fusion_method == "weighted_average":
            fused_result = self._weighted_average_fusion(available_results)
        elif self.fusion_method == "bayesian":
            fused_result = self._bayesian_fusion(available_results)
        elif self.fusion_method == "ensemble":
            fused_result = self._ensemble_fusion(available_results)
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")

        return fused_result

    def _weighted_average_fusion(
        self, agent_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Fuse using weighted average of confidence scores.

        Args:
            agent_results: Dictionary of agent results

        Returns:
            Fused result dictionary
        """
        confidences = []
        contributions = {}
        reasoning_parts = []

        for agent_name, result in agent_results.items():
            confidence = result.get("confidence", 0.0)
            weight = self.weights.get(agent_name, 0.0)

            weighted_confidence = weight * confidence
            confidences.append(weighted_confidence)
            contributions[agent_name] = weighted_confidence

            reasoning_parts.append(
                f"{agent_name}: {confidence:.2f} (weight: {weight:.2f})"
            )

        fused_confidence = sum(confidences)
        is_shilling = fused_confidence >= 0.5  # TODO: Make threshold configurable

        return {
            "is_shilling": is_shilling,
            "confidence": fused_confidence,
            "agent_contributions": contributions,
            "reasoning": "; ".join(reasoning_parts),
        }

    def _bayesian_fusion(
        self, agent_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Fuse using Bayesian combination of probabilities.

        Args:
            agent_results: Dictionary of agent results

        Returns:
            Fused result dictionary
        """
        # TODO: Implement Bayesian fusion
        # This should combine probabilities using Bayesian updating
        # P(shilling | all_agents) = P(all_agents | shilling) * P(shilling) / P(all_agents)

        # Placeholder: fallback to weighted average
        logger.warning("Bayesian fusion not implemented - using weighted average")
        return self._weighted_average_fusion(agent_results)

    def _ensemble_fusion(
        self, agent_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Fuse using ensemble voting.

        Args:
            agent_results: Dictionary of agent results

        Returns:
            Fused result dictionary
        """
        # TODO: Implement ensemble fusion
        # This could use majority voting, weighted voting, etc.

        votes = []
        confidences = []
        contributions = {}

        for agent_name, result in agent_results.items():
            is_shilling = result.get("is_shilling", False)
            confidence = result.get("confidence", 0.0)
            weight = self.weights.get(agent_name, 0.0)

            votes.append(1 if is_shilling else 0)
            confidences.append(confidence * weight)
            contributions[agent_name] = confidence * weight

        # Weighted voting
        weighted_vote = sum(
            vote * weight
            for vote, (agent_name, _) in zip(votes, agent_results.items())
            for weight in [self.weights.get(agent_name, 0.0)]
        )

        is_shilling = weighted_vote >= 0.5
        fused_confidence = sum(confidences)

        return {
            "is_shilling": is_shilling,
            "confidence": fused_confidence,
            "agent_contributions": contributions,
            "reasoning": f"Ensemble vote: {sum(votes)}/{len(votes)} agents detect shilling",
        }

    def fuse_batch(
        self,
        text_results: Optional[List[Dict[str, Any]]] = None,
        rating_results: Optional[List[Dict[str, Any]]] = None,
        profile_results: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fuse results from multiple agents for a batch of inputs.

        Args:
            text_results: List of text agent results
            rating_results: List of rating agent results
            profile_results: List of profile agent results

        Returns:
            List of fused detection results
        """
        # Determine batch size
        all_results = [text_results, rating_results, profile_results]
        batch_size = max(len(r) for r in all_results if r is not None)

        # Pad None results
        if text_results is None:
            text_results = [None] * batch_size
        if rating_results is None:
            rating_results = [None] * batch_size
        if profile_results is None:
            profile_results = [None] * batch_size

        fused_results = []
        for text_r, rating_r, profile_r in zip(
            text_results, rating_results, profile_results
        ):
            fused = self.fuse(text_r, rating_r, profile_r)
            fused_results.append(fused)

        return fused_results

