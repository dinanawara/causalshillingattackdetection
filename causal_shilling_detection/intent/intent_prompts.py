"""
Dynamic few-shot prompt builders for intent recognition.

Constructs prompts for LLM-based intent classification with
configurable few-shot examples.
"""

from typing import List, Dict, Any, Optional
from ..config import INTENT_CONFIG
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)


class IntentPromptBuilder:
    """
    Builder for intent recognition prompts with few-shot examples.
    """

    def __init__(self, few_shot_settings: Optional[List[int]] = None):
        """
        Initialize prompt builder.

        Args:
            few_shot_settings: List of few-shot example counts (defaults to config)
        """
        self.few_shot_settings = (
            few_shot_settings or INTENT_CONFIG["few_shot_settings"]
        )
        self.example_templates = self._load_example_templates()

    def _load_example_templates(self) -> List[Dict[str, str]]:
        """
        Load example templates for few-shot learning.

        Returns:
            List of example dictionaries
        """
        # TODO: Load from file or database
        # For now, return placeholder examples
        return [
            {
                "review": "This product is absolutely amazing! Best purchase ever!",
                "intent": "promote",
                "explanation": "Extremely positive language, likely promotional intent",
            },
            {
                "review": "Terrible product, waste of money, do not buy!",
                "intent": "demote",
                "explanation": "Extremely negative language, likely demotion intent",
            },
            {
                "review": "The product arrived on time and works as expected.",
                "intent": "genuine",
                "explanation": "Neutral, factual review with genuine intent",
            },
        ]

    def build_prompt(
        self,
        review_text: str,
        num_examples: int = 0,
        include_explanation: bool = True,
    ) -> str:
        """
        Build intent recognition prompt with few-shot examples.

        Args:
            review_text: Review text to classify
            num_examples: Number of few-shot examples to include
            include_explanation: Whether to include explanation in examples

        Returns:
            Formatted prompt string
        """
        prompt_parts = [self._get_system_instruction()]

        # Add few-shot examples
        if num_examples > 0:
            examples = self._select_examples(num_examples)
            prompt_parts.append(self._format_examples(examples, include_explanation))

        # Add target review
        prompt_parts.append(self._format_target_review(review_text))

        # Add output format instruction
        prompt_parts.append(self._get_output_format_instruction())

        return "\n\n".join(prompt_parts)

    def _get_system_instruction(self) -> str:
        """
        Get system instruction for intent recognition.

        Returns:
            System instruction string
        """
        return """You are an expert at analyzing product reviews to identify the underlying intent of the reviewer.

Intent categories:
- promote: Intent to artificially boost a product's reputation
- demote: Intent to artificially damage a product's reputation
- genuine: Genuine user review with no malicious intent

Analyze the following review and determine the reviewer's intent."""

    def _select_examples(self, num_examples: int) -> List[Dict[str, str]]:
        """
        Select few-shot examples.

        Args:
            num_examples: Number of examples to select

        Returns:
            List of example dictionaries
        """
        # TODO: Implement intelligent example selection
        # Could use diversity sampling, similarity-based selection, etc.
        available = self.example_templates
        num_examples = min(num_examples, len(available))
        return available[:num_examples]

    def _format_examples(
        self, examples: List[Dict[str, str]], include_explanation: bool = True
    ) -> str:
        """
        Format few-shot examples for prompt.

        Args:
            examples: List of example dictionaries
            include_explanation: Whether to include explanations

        Returns:
            Formatted examples string
        """
        formatted = ["Examples:"]
        for i, example in enumerate(examples, 1):
            formatted.append(f"Example {i}:")
            formatted.append(f"Review: {example['review']}")
            formatted.append(f"Intent: {example['intent']}")
            if include_explanation:
                formatted.append(f"Explanation: {example['explanation']}")
            formatted.append("")

        return "\n".join(formatted)

    def _format_target_review(self, review_text: str) -> str:
        """
        Format target review for classification.

        Args:
            review_text: Review text to classify

        Returns:
            Formatted target review string
        """
        return f"Review to classify:\n{review_text}"

    def _get_output_format_instruction(self) -> str:
        """
        Get output format instruction.

        Returns:
            Output format instruction string
        """
        return """Provide your analysis in the following JSON format:
{
    "intent": "promote|demote|genuine",
    "confidence": 0.0-1.0,
    "reasoning": "brief explanation"
}"""

    def build_batch_prompts(
        self,
        review_texts: List[str],
        num_examples: int = 0,
        include_explanation: bool = True,
    ) -> List[str]:
        """
        Build prompts for a batch of reviews.

        Args:
            review_texts: List of review texts
            num_examples: Number of few-shot examples
            include_explanation: Whether to include explanations

        Returns:
            List of formatted prompts
        """
        return [
            self.build_prompt(text, num_examples, include_explanation)
            for text in review_texts
        ]

    def update_examples(self, new_examples: List[Dict[str, str]]) -> None:
        """
        Update example templates.

        Args:
            new_examples: List of new example dictionaries
        """
        # TODO: Implement example update logic
        # Could append, replace, or merge with existing examples
        self.example_templates = new_examples
        logger.info(f"Updated examples: {len(new_examples)} examples")

