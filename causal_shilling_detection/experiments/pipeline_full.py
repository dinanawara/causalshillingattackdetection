"""
Full end-to-end pipeline: detection → intent → causality.

Orchestrates the complete research framework pipeline.
"""

from typing import Dict, List, Optional, Any
import pandas as pd
from pathlib import Path
from .run_detection import run_detection_pipeline
from .run_intent import run_intent_pipeline
from .run_causal import run_causal_pipeline
from ..utils.logging_utils import setup_logger
from ..utils.io import save_json, load_csv, load_json

logger = setup_logger(__name__)


def run_full_pipeline(
    data: pd.DataFrame,
    text_col: str = "review_text",
    rating_col: str = "rating",
    user_id_col: str = "user_id",
    product_id_col: str = "product_id",
    output_dir: Optional[Path] = None,
    run_detection: bool = True,
    run_intent: bool = True,
    run_causal: bool = True,
) -> Dict[str, Any]:
    """
    Run full end-to-end pipeline.

    Args:
        data: DataFrame with review data
        text_col: Name of review text column
        rating_col: Name of rating column
        user_id_col: Name of user ID column
        product_id_col: Name of product ID column
        output_dir: Optional directory to save results
        run_detection: Whether to run detection pipeline
        run_intent: Whether to run intent pipeline
        run_causal: Whether to run causal pipeline

    Returns:
        Dictionary with all pipeline results
    """
    logger.info("=" * 80)
    logger.info("Starting Full Pipeline: Detection → Intent → Causality")
    logger.info("=" * 80)

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    # Step 1: Detection
    if run_detection:
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: Detection Pipeline")
        logger.info("=" * 80)
        detection_output = (
            output_dir / "detection_results.json" if output_dir else None
        )
        detection_results = run_detection_pipeline(
            data,
            text_col=text_col,
            rating_col=rating_col,
            user_id_col=user_id_col,
            product_id_col=product_id_col,
            output_path=detection_output,
        )
        all_results["detection"] = detection_results

        # Add detection labels to data for causal analysis
        data["is_shilling"] = [
            r["is_shilling"] for r in detection_results["meta_agent"]
        ]
        data["detection_confidence"] = [
            r["confidence"] for r in detection_results["meta_agent"]
        ]
    else:
        logger.info("Skipping detection pipeline")

    # Step 2: Intent Recognition
    if run_intent:
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: Intent Recognition Pipeline")
        logger.info("=" * 80)
        intent_output = output_dir / "intent_results.json" if output_dir else None
        intent_results = run_intent_pipeline(
            data, text_col=text_col, output_path=intent_output
        )
        all_results["intent"] = intent_results

        # Add intent labels to data
        # Use results from best few-shot setting (could be determined by metrics)
        best_setting = max(intent_results["metrics"].keys())
        data["intent"] = [
            r["intent"] for r in intent_results["intent_results"][best_setting]
        ]
        data["intent_confidence"] = [
            r["confidence"] for r in intent_results["intent_results"][best_setting]
        ]
    else:
        logger.info("Skipping intent recognition pipeline")

    # Step 3: Causal Inference
    if run_causal:
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: Causal Inference Pipeline")
        logger.info("=" * 80)

        # Prepare covariates
        covariates = []
        if "detection_confidence" in data.columns:
            covariates.append("detection_confidence")
        if "intent_confidence" in data.columns:
            covariates.append("intent_confidence")
        # TODO: Add more covariates (user features, product features, etc.)

        causal_output = output_dir / "causal_results.json" if output_dir else None
        causal_results = run_causal_pipeline(
            data,
            treatment="is_shilling",
            outcome=rating_col,
            covariates=covariates if covariates else None,
            output_path=causal_output,
        )
        all_results["causal"] = causal_results
    else:
        logger.info("Skipping causal inference pipeline")

    # Compile summary
    summary = {
        "total_reviews": len(data),
        "pipelines_run": {
            "detection": run_detection,
            "intent": run_intent,
            "causal": run_causal,
        },
    }

    if run_detection:
        summary["detection_summary"] = all_results["detection"]["summary"]

    if run_intent:
        summary["intent_summary"] = all_results["intent"]["summary"]

    if run_causal:
        summary["causal_summary"] = all_results["causal"]["summary"]

    all_results["summary"] = summary

    # Save full results
    if output_dir:
        full_output = output_dir / "full_pipeline_results.json"
        save_json(all_results, full_output)
        logger.info(f"\nSaved full pipeline results to {full_output}")

    logger.info("\n" + "=" * 80)
    logger.info("Full Pipeline Completed")
    logger.info("=" * 80)

    return all_results


def main():
    """
    Main function for running full pipeline from command line.
    """
    # TODO: Add command-line argument parsing
    # Example usage:
    # data = load_csv("data/reviews.csv")
    # results = run_full_pipeline(
    #     data,
    #     output_dir="results/full_pipeline",
    #     run_detection=True,
    #     run_intent=True,
    #     run_causal=True
    # )
    logger.info("Full pipeline main function - implement CLI interface")


if __name__ == "__main__":
    main()

