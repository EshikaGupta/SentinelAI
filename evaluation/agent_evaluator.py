
import json
import os
import logging
from pathlib import Path
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from datasets import Dataset

from app.vector_store import index_directory, DOCUMENTS_DIRECTORY
from app.retrieval import refresh_bm25_cache
from app.graph import answer_question

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    context_precision,
    context_recall,
)
from ragas.run_config import RunConfig


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "agentic_rag_dataset.json"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
)

load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --------------------------------------------------
# Initialization
# --------------------------------------------------

def initialize_evaluation():

    logger.info("Initializing SentinelAI for evaluation...")

    index_directory(DOCUMENTS_DIRECTORY)

    count = refresh_bm25_cache()

    logger.info(
        "Evaluation ready. BM25 chunks loaded: %d",
        count,
    )


def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# Response normalization
# --------------------------------------------------

def answer_to_text(answer):

    if isinstance(answer, str):
        return answer

    if isinstance(answer, list):
        parts = []

        for item in answer:
            if isinstance(item, dict):
                parts.append(item.get("text", str(item)))
            else:
                parts.append(str(item))

        return "\n".join(parts)

    return str(answer)


def get_contexts(response):

    # Prefer normalized evidence collected from all tools.
    evidence = response.get("evidence", [])

    contexts = [
        item["content"]
        for item in evidence
        if isinstance(item, dict)
        and item.get("content")
    ]

    if contexts:
        return contexts

    # Backward-compatible fallback for existing graph responses.
    sources = response.get("sources", [])

    return [
        source["text"]
        for source in sources
        if isinstance(source, dict)
        and source.get("text")
    ]


# --------------------------------------------------
# Single application execution + agent evaluation
# --------------------------------------------------

def evaluate_case(test_case):

    question = test_case["question"]

    expected_tools = set(
        test_case.get("required_tools", [])
    )

    forbidden_tools = set(
        test_case.get("forbidden_tools", [])
    )

    logger.info("Evaluating %s", test_case["id"])

    try:

        # IMPORTANT:
        # Run the application only once per test case.
        response = answer_question(question)

        actual_tools = set(
            response.get("tools_used", [])
        )

        missing_tools = expected_tools - actual_tools
        forbidden_used = forbidden_tools & actual_tools
        unexpected_tools = actual_tools - expected_tools

        required_coverage = (
            len(expected_tools & actual_tools)
            / len(expected_tools)
            if expected_tools
            else 1.0
        )

        passed = (
            not missing_tools
            and not forbidden_used
        )

        return {
            "id": test_case["id"],
            "question": question,
            "category": test_case.get("category"),
            "query_type": test_case.get("query_type"),
            "expected_tools": sorted(expected_tools),
            "actual_tools": sorted(actual_tools),
            "missing_tools": sorted(missing_tools),
            "forbidden_tools_used": sorted(forbidden_used),
            "unexpected_tools": sorted(unexpected_tools),
            "required_tool_coverage": round(
                required_coverage, 2
            ),
            "agent_passed": passed,

            # Reused later by RAGAS.
            "answer": answer_to_text(
                response.get("answer")
            ),
            "contexts": get_contexts(response),
            "ground_truth": test_case.get("ground_truth"),
            "sources": response.get("sources", []),
            "error": None,
        }

    except Exception as exc:

        logger.exception(
            "Evaluation failed: %s",
            test_case["id"],
        )

        return {
            "id": test_case["id"],
            "question": question,
            "category": test_case.get("category"),
            "query_type": test_case.get("query_type"),
            "expected_tools": sorted(expected_tools),
            "actual_tools": [],
            "missing_tools": sorted(expected_tools),
            "forbidden_tools_used": [],
            "unexpected_tools": [],
            "required_tool_coverage": 0.0,
            "agent_passed": False,
            "answer": None,
            "contexts": [],
            "ground_truth": test_case.get("ground_truth"),
            "sources": [],
            "error": str(exc),
        }


# --------------------------------------------------
# Agent evaluation metrics
# --------------------------------------------------

def calculate_agent_metrics(results):

    total = len(results)

    if not total:
        return {}

    successful = [
        result
        for result in results
        if result["error"] is None
    ]

    passed = sum(
        result["agent_passed"]
        for result in results
    )

    total_required = sum(
        len(result["expected_tools"])
        for result in results
    )

    total_missing = sum(
        len(result["missing_tools"])
        for result in results
    )

    total_forbidden = sum(
        len(result["forbidden_tools_used"])
        for result in results
    )

    return {
        "total_questions": total,
        "successful_executions": len(successful),
        "execution_failure_rate": round(
            (total - len(successful)) / total, 3
        ),
        "tool_selection_accuracy": round(
            passed / total, 3
        ),
        "required_tool_recall": round(
            (total_required - total_missing)
            / total_required,
            3,
        ) if total_required else 1.0,
        "forbidden_tool_usage_count": total_forbidden,
        "pass_count": passed,
        "fail_count": total - passed,
    }


# --------------------------------------------------
# RAGAS evaluation
# --------------------------------------------------

def run_ragas_evaluation(results):

    successful = [
        result
        for result in results
        if result["error"] is None
        and result["answer"]
        and result["ground_truth"]
    ]

    if not successful:
        logger.warning("No successful responses available for RAGAS.")
        return {}, {}

    evaluator_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=os.getenv(
                "RAGAS_MODEL",
                "gemini-3.8-flash",
            )
        )
    )

    evaluator_embeddings = GoogleGenerativeAIEmbeddings(
        model=os.getenv(
            "RAGAS_EMBEDDING_MODEL",
            "models/gemini-embedding-001",
        )
    )

    run_config = RunConfig(
        timeout=300,
        max_retries=2,
        max_workers=1,
    )

    faithfulness_metric = Faithfulness(
        llm=evaluator_llm
    )

    answer_relevancy_metric = AnswerRelevancy(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        strictness=1,
    )

    # Answer quality: all successful query types.
    answer_dataset = Dataset.from_dict({
        "question": [
            result["question"]
            for result in successful
        ],
        "answer": [
            result["answer"]
            for result in successful
        ],
        "contexts": [
            result["contexts"]
            for result in successful
        ],
        "ground_truth": [
            result["ground_truth"]
            for result in successful
        ],
    })

    answer_metrics = [
        answer_relevancy_metric
    ]

    # Faithfulness requires evidence to verify the answer against.
    faithfulness_data = [
        result
        for result in successful
        if result["contexts"]
    ]

    if faithfulness_data:

        faithfulness_dataset = Dataset.from_dict({
            "question": [
                result["question"]
                for result in faithfulness_data
            ],
            "answer": [
                result["answer"]
                for result in faithfulness_data
            ],
            "contexts": [
                result["contexts"]
                for result in faithfulness_data
            ],
            "ground_truth": [
                result["ground_truth"]
                for result in faithfulness_data
            ],
        })

        faithfulness_results = evaluate(
            faithfulness_dataset,
            metrics=[faithfulness_metric],
            run_config=run_config,
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        )

        faithfulness_df = faithfulness_results.to_pandas()

    else:
        faithfulness_df = pd.DataFrame()

    answer_results = evaluate(
        answer_dataset,
        metrics=[answer_relevancy_metric],
        run_config=run_config,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    answer_df = answer_results.to_pandas()

    # Retrieval quality: only cases with reference answers
    # and actual retrieved evidence.
    retrieval_data = [
        result
        for result in successful
        if result["contexts"]
        and result.get("query_type") != "calculator"
    ]

    retrieval_df = pd.DataFrame()

    if retrieval_data:

        retrieval_dataset = Dataset.from_dict({
            "question": [
                result["question"]
                for result in retrieval_data
            ],
            "answer": [
                result["answer"]
                for result in retrieval_data
            ],
            "contexts": [
                result["contexts"]
                for result in retrieval_data
            ],
            "ground_truth": [
                result["ground_truth"]
                for result in retrieval_data
            ],
        })

        retrieval_results = evaluate(
            retrieval_dataset,
            metrics=[
                context_precision,
                context_recall,
            ],
            run_config=run_config,
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        )

        retrieval_df = retrieval_results.to_pandas()

    # Save detailed metric files.
    answer_df.to_csv(
        RESULTS_DIR / "answer_quality_results.csv",
        index=False,
    )

    faithfulness_df.to_csv(
        RESULTS_DIR / "faithfulness_results.csv",
        index=False,
    )

    retrieval_df.to_csv(
        RESULTS_DIR / "retrieval_quality_results.csv",
        index=False,
    )

    # Aggregate available RAGAS scores.
    ragas_metrics = {}

    if "answer_relevancy" in answer_df:
        ragas_metrics["answer_relevancy"] = round(
            answer_df["answer_relevancy"].mean(), 3
        )

    if "faithfulness" in faithfulness_df:
        ragas_metrics["faithfulness"] = round(
            faithfulness_df["faithfulness"].mean(), 3
        )

    for metric in [
        "context_precision",
        "context_recall",
    ]:
        if metric in retrieval_df:
            ragas_metrics[metric] = round(
                retrieval_df[metric].mean(), 3
            )

    return ragas_metrics, {
        "answer_quality": answer_df.to_dict(
            orient="records"
        ),
        "faithfulness": faithfulness_df.to_dict(
            orient="records"
        ),
        "retrieval_quality": retrieval_df.to_dict(
            orient="records"
        ),
    }


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def run_evaluation():

    initialize_evaluation()

    dataset = load_dataset()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Each question is sent to SentinelAI only once.
    results = []

    for test_case in dataset:

        result = evaluate_case(test_case)
        results.append(result)

        logger.info(
            "%s | Agent passed: %s | Expected: %s | Actual: %s",
            result["id"],
            result["agent_passed"],
            result["expected_tools"],
            result["actual_tools"],
        )

    # Agent metrics use the stored responses.
    agent_metrics = calculate_agent_metrics(results)

    # RAGAS also uses the stored responses.
    ragas_metrics, ragas_details = run_ragas_evaluation(
        results
    )

    output = {
        "evaluated_at": datetime.now().isoformat(),
        "agent_metrics": agent_metrics,
        "ragas_metrics": ragas_metrics,
        "results": results,
        "ragas_details": ragas_details,
    }

    output_path = (
        RESULTS_DIR / "evaluation_results.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    print("\n========== AGENT EVALUATION ==========")
    print(json.dumps(agent_metrics, indent=4))

    print("\n========== RAGAS EVALUATION ==========")
    print(json.dumps(ragas_metrics, indent=4))

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    run_evaluation()
