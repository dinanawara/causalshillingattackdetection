"""
Orchestration script for detection agents and meta-agent.

Runs all three detection agents and combines results using meta-agent.
"""

from typing import Dict, List, Optional, Any
import pandas as pd
from pathlib import Path
from ..detection.agent_text import TextAgent
from ..detection.agent_rating import RatingAgent
from ..detection.agent_profile import ProfileAgent
from ..detection.meta_agent import MetaAgent
from ..utils.logging_utils import setup_logger
from ..utils.io import save_json, load_csv

logger = setup_logger(__name__)


def run_detection_pipeline(
    data: pd.DataFrame,
    text_col: str = "review_text",
    rating_col: str = "rating",
    user_id_col: str = "user_id",
    product_id_col: str = "product_id",
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Run complete detection pipeline with all agents.

    Args:
        data: DataFrame with review data
        text_col: Name of review text column
        rating_col: Name of rating column
        user_id_col: Name of user ID column
        product_id_col: Name of product ID column
        output_path: Optional path to save results

    Returns:
        Dictionary with detection results
    """
    logger.info("Starting detection pipeline")

    # Initialize agents
    logger.info("Initializing detection agents")
    text_agent = TextAgent()
    rating_agent = RatingAgent()
    profile_agent = ProfileAgent()
    meta_agent = MetaAgent()

    # Group by user for profile agent
    user_groups = data.groupby(user_id_col)

    # Store results
    text_results = []
    rating_results = []
    profile_results = []
    meta_results = []

    # Process each review
    logger.info(f"Processing {len(data)} reviews")
    for idx, row in data.iterrows():
        review_text = row[text_col]
        rating = row[rating_col]
        user_id = row[user_id_col]

        # Text agent
        text_result = text_agent.detect(review_text, context={"user_id": user_id})
        text_results.append(text_result)

        # Rating agent (get user's ratings)
        user_ratings = user_groups.get_group(user_id)[rating_col].tolist()
        rating_result = rating_agent.detect(
            user_ratings, review_texts=[review_text], context={"user_id": user_id}
        )
        rating_results.append(rating_result)

        # Profile agent (get user profile)
        user_data = user_groups.get_group(user_id)
        user_profile = {
            "user_id": user_id,
            "ratings": user_data[rating_col].tolist(),
            "review_lengths": [len(str(r)) for r in user_data[text_col]],
            # TODO: Add timestamps if available
        }
        profile_result = profile_agent.detect(user_profile)
        profile_results.append(profile_result)

        # Meta-agent fusion
        meta_result = meta_agent.fuse(text_result, rating_result, profile_result)
        meta_results.append(meta_result)

        if (idx + 1) % 100 == 0:
            logger.info(f"Processed {idx + 1}/{len(data)} reviews")

    # Compile results
    results = {
        "text_agent": text_results,
        "rating_agent": rating_results,
        "profile_agent": profile_results,
        "meta_agent": meta_results,
        "summary": {
            "total_reviews": len(data),
            "text_detections": sum(r["is_shilling"] for r in text_results),
            "rating_detections": sum(r["is_shilling"] for r in rating_results),
            "profile_detections": sum(r["is_shilling"] for r in profile_results),
            "meta_detections": sum(r["is_shilling"] for r in meta_results),
        },
    }

    # Save results
    if output_path:
        save_json(results, output_path)
        logger.info(f"Saved results to {output_path}")

    logger.info("Detection pipeline completed")
    return results


def main():
    """
    Main function for running detection pipeline from command line.
    """
    # TODO: Add command-line argument parsing
    # Example usage:
    # data = load_csv("data/reviews.csv")
    # results = run_detection_pipeline(data, output_path="results/detection_results.json")
    logger.info("Detection pipeline main function - implement CLI interface")


if __name__ == "__main__":
    main()

