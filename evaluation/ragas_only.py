
import json
import logging
import os
from pathlib import Path
from datetime import datetime

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, AnswerRelevancy
from ragas.metrics import context_precision, context_recall
from ragas.run_config import RunConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "evaluation_results.json"
)

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"

load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Add corrected reference answers here if you have them.
# Keys must match the test-case IDs in evaluation_results.json.
# These override the saved ground_truth field.
GROUND_TRUTH_OVERRIDES = {
    # "agent_001": "Your correct reference answer...",
    # "agent_005": "Your correct reference answer...",
}


def answer_to_text(answer) -> str:
    """Normalize saved answers into plain text."""

    if isinstance(answer, str):
        return answer

    if isinstance(answer, list):
        parts = []

        for item in answer:
            if isinstance(item, dict):
                text = item.get("text")

                if text:
                    parts.append(str(text))
            elif isinstance(item, str):
                parts.append(item)

        return "\n".join(parts)

    return str(answer) if answer is not None else ""


def is_valid_ground_truth(value) -> bool:
    """Reject missing and placeholder reference answers."""

    if not isinstance(value, str):
        return False

    value = value.strip()

    if not value:
        return False

    if value.upper().startswith("TODO"):
        return False

    return True


def extract_contexts(record) -> list[str]:
    """
    Prefer the contexts saved by the agent evaluator.
    Fall back to source text if contexts are unavailable.
    """

    contexts = record.get("contexts")

    if isinstance(contexts, list):
        return [
            str(context).strip()
            for context in contexts
            if context and str(context).strip()
        ]

    sources = record.get("sources", [])

    extracted = []

    for source in sources:
        if isinstance(source, dict) and source.get("text"):
            extracted.append(str(source["text"]).strip())

    return extracted


def load_saved_results():
    """Load previous agent execution results without rerunning the graph."""

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation results not found: {RESULTS_PATH}"
        )

    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        saved_data = json.load(file)

    records = saved_data.get("results", [])

    if not records:
        raise ValueError("No evaluation records found in results JSON.")

    successful_records = []

    for record in records:

        answer = answer_to_text(record.get("answer"))

        if record.get("error"):
            logger.warning(
                "Skipping %s: previous execution failed.",
                record.get("id"),
            )
            continue

        if not answer.strip():
            logger.warning(
                "Skipping %s: answer is empty.",
                record.get("id"),
            )
            continue

        contexts = extract_contexts(record)

        ground_truth = GROUND_TRUTH_OVERRIDES.get(
            record.get("id"),
            record.get("ground_truth"),
        )

        successful_records.append({
            "id": record.get("id"),
            "question": record.get("question", ""),
            "query_type": record.get("query_type", ""),
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ground_truth,
        })

    logger.info(
        "Loaded %d successful answers out of %d records.",
        len(successful_records),
        len(records),
    )

    return successful_records


def build_dataset(records, include_ground_truth=False):
    """Convert saved records into a RAGAS-compatible Dataset."""

    data = {
        "question": [r["question"] for r in records],
        "answer": [r["answer"] for r in records],
        "contexts": [r["contexts"] for r in records],
    }

    if include_ground_truth:
        data["ground_truth"] = [
            r["ground_truth"] for r in records
        ]

    return Dataset.from_dict(data)


def create_evaluator():
    """Initialize the evaluator LLM and embeddings."""

    evaluator_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=os.getenv(
                "RAGAS_MODEL",
                "gemini-3.6-flash",
            )
        )
    )

    evaluator_embeddings = GoogleGenerativeAIEmbeddings(
        model=os.getenv(
            "RAGAS_EMBEDDING_MODEL",
            "models/gemini-embedding-001",
        )
    )

    return evaluator_llm, evaluator_embeddings


def create_run_config():
    return RunConfig(
        timeout=300,
        max_retries=2,
        max_workers=1,
    )


def run_metric(dataset, metric, evaluator_llm, evaluator_embeddings):
    """Run one metric and return its result dataframe."""

    result = evaluate(
        dataset,
        metrics=[metric],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=create_run_config(),
    )

    return result.to_pandas()


def save_metric_results(metric_frames):
    """Save individual metric outputs and a combined CSV."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    combined = None

    for metric_name, dataframe in metric_frames.items():

        if dataframe is None or dataframe.empty:
            continue

        output_path = OUTPUT_DIR / f"{metric_name}_results.csv"

        dataframe.to_csv(output_path, index=False)

        logger.info(
            "%s results saved to %s",
            metric_name,
            output_path,
        )

        if combined is None:
            combined = dataframe.copy()
        else:
            combined = pd.concat(
                [combined, dataframe],
                axis=1,
            )

    if combined is not None:
        combined.to_csv(
            OUTPUT_DIR / "ragas_results.csv",
            index=False,
        )


def main():

    records = load_saved_results()

    if not records:
        logger.error("No successful answers available for evaluation.")
        return

    evaluator_llm, evaluator_embeddings = create_evaluator()

    metric_frames = {}

    # --------------------------------------------------
    # 1. ANSWER RELEVANCY
    # All successful answers are eligible, including
    # calculator questions.
    # --------------------------------------------------

    relevancy_records = records

    if relevancy_records:

        logger.info(
            "Running Answer Relevancy on %d answers.",
            len(relevancy_records),
        )

        relevancy_dataset = build_dataset(relevancy_records)

        relevancy_metric = AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            strictness=1,
        )

        metric_frames["answer_relevancy"] = run_metric(
            relevancy_dataset,
            relevancy_metric,
            evaluator_llm,
            evaluator_embeddings,
        )

    # --------------------------------------------------
    # 2. FAITHFULNESS
    # Requires supporting evidence.
    # Calculator-only questions are excluded because
    # their retrieved document contexts are unrelated.
    # --------------------------------------------------

    faithfulness_records = [
        record
        for record in records
        if record["contexts"]
        and record["query_type"] != "calculator"
    ]

    if faithfulness_records:

        logger.info(
            "Running Faithfulness on %d evidence-based answers.",
            len(faithfulness_records),
        )

        faithfulness_dataset = build_dataset(
            faithfulness_records
        )

        faithfulness_metric = Faithfulness(
            llm=evaluator_llm,
        )

        metric_frames["faithfulness"] = run_metric(
            faithfulness_dataset,
            faithfulness_metric,
            evaluator_llm,
            evaluator_embeddings,
        )

    # --------------------------------------------------
    # 3. CONTEXT PRECISION AND CONTEXT RECALL
    # Require evidence and a valid reference answer.
    # --------------------------------------------------

    retrieval_records = [
        record
        for record in records
        if record["contexts"]
        and record["query_type"] != "calculator"
        and is_valid_ground_truth(record["ground_truth"])
    ]

    skipped_ground_truth = [
        record["id"]
        for record in records
        if record["contexts"]
        and record["query_type"] != "calculator"
        and not is_valid_ground_truth(record["ground_truth"])
    ]

    if skipped_ground_truth:
        logger.warning(
            "Skipping context metrics for records with missing "
            "or TODO ground truth: %s",
            skipped_ground_truth,
        )

    if retrieval_records:

        logger.info(
            "Running Context Precision and Context Recall "
            "on %d retrieval cases.",
            len(retrieval_records),
        )

        retrieval_dataset = build_dataset(
            retrieval_records,
            include_ground_truth=True,
        )

        metric_frames["context_precision"] = run_metric(
            retrieval_dataset,
            context_precision,
            evaluator_llm,
            evaluator_embeddings,
        )

        metric_frames["context_recall"] = run_metric(
            retrieval_dataset,
            context_recall,
            evaluator_llm,
            evaluator_embeddings,
        )

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    save_metric_results(metric_frames)

    summary = {
        "evaluated_at": datetime.now().isoformat(),
        "total_saved_records": len(records),
        "answer_relevancy_cases": len(relevancy_records),
        "faithfulness_cases": len(faithfulness_records),
        "context_precision_recall_cases": len(retrieval_records),
        "skipped_ground_truth_ids": skipped_ground_truth,
        "metric_results": {
            name: dataframe.to_dict(orient="records")
            for name, dataframe in metric_frames.items()
        },
    }

    summary_path = OUTPUT_DIR / "ragas_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    print("\n========== RAGAS EVALUATION ==========")
    print(f"Successful answers: {len(records)}")
    print(f"Answer Relevancy: {len(relevancy_records)} cases")
    print(f"Faithfulness: {len(faithfulness_records)} cases")
    print(f"Context metrics: {len(retrieval_records)} cases")
    print(f"Skipped TODO ground truths: {skipped_ground_truth}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
