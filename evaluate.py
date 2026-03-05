"""
NBA CBA Trade Validation Benchmark
===================================
Compares Baseline (no RAG), PageIndex RAG, and Vector RAG across multiple models.

Usage:
    uv run python evaluate.py                              # full benchmark (all 6 configs)
    uv run python evaluate.py --cases real_001 fake_001    # specific cases
    uv run python evaluate.py --only pageindex             # single approach
    uv run python evaluate.py --only vector                # single approach
    uv run python evaluate.py --only baseline              # single approach
    uv run python evaluate.py --models deepseek-r1:14b     # specific model(s)
    uv run python evaluate.py --rebuild-index              # force rebuild indexes
"""

import argparse
import json
import os
import sys
import time
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from dotenv import load_dotenv
load_dotenv()

# Add local PageIndex repo to path (must come before pageindex_rag import)
PAGEINDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PageIndex")
sys.path.insert(0, PAGEINDEX_DIR)

from pageindex_rag import load_or_build_index, run_pageindex_rag
from vector_rag import load_or_build_vector_store, run_vector_rag
from baseline_rag import run_baseline
from hybrid_rag import run_hybrid_rag
import pageindex.utils as pi_utils

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "data", "nba-cba-2023.pdf")
CASES_PATH = os.path.join(BASE_DIR, "trade_cases.json")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# OpenAI API key for cloud models (gpt-4o, etc.)
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OLLAMA_BASE_URL = "http://localhost:11434/v1"

MODELS = ["deepseek-r1:14b", "qwen2.5:14b"]


def _is_openai_model(model: str) -> bool:
    """Check if model requires the OpenAI API (vs local Ollama)."""
    return model.startswith("gpt-") or model.startswith("o1") or model.startswith("o3") or model.startswith("chatgpt-")


def _make_patched_chatgpt_api(api_key, base_url, timeout, max_retries):
    """Create a ChatGPT_API function with custom timeout/retries."""
    import openai as _openai
    import logging as _logging

    def patched(model, prompt, api_key=api_key, chat_history=None):
        client = _openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        for i in range(max_retries):
            try:
                messages = list(chat_history) if chat_history else []
                messages.append({"role": "user", "content": prompt})
                response = client.chat.completions.create(
                    model=model, messages=messages, temperature=0,
                )
                return response.choices[0].message.content
            except Exception as e:
                err_str = str(e)
                _logging.error(f"Error: {e}")
                if i < max_retries - 1:
                    # For TPM rate limits, wait longer (60s) to let the minute window reset
                    if "tokens per min" in err_str or "rate_limit" in err_str.lower():
                        wait = 60
                    else:
                        wait = min(2 ** i, 10)
                    time.sleep(wait)
                else:
                    return "Error"
    return patched


def _make_patched_chatgpt_api_with_fr(api_key, base_url, timeout, max_retries):
    """Create a ChatGPT_API_with_finish_reason function with custom timeout/retries."""
    import openai as _openai
    import logging as _logging

    def patched(model, prompt, api_key=api_key, chat_history=None):
        client = _openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        for i in range(max_retries):
            try:
                messages = list(chat_history) if chat_history else []
                messages.append({"role": "user", "content": prompt})
                response = client.chat.completions.create(
                    model=model, messages=messages, temperature=0,
                )
                if response.choices[0].finish_reason == "length":
                    return response.choices[0].message.content, "max_output_reached"
                return response.choices[0].message.content, "finished"
            except Exception as e:
                err_str = str(e)
                _logging.error(f"Error: {e}")
                if i < max_retries - 1:
                    if "tokens per min" in err_str or "rate_limit" in err_str.lower():
                        wait = 60
                    else:
                        wait = min(2 ** i, 10)
                    time.sleep(wait)
                else:
                    return "Error", "error"
    return patched


def switch_api_for_model(model: str):
    """Switch pageindex.utils API config based on model name."""
    if _is_openai_model(model):
        api_key = OPENAI_API_KEY
        base_url = None
        timeout = 600.0
        max_retries = 20
        os.environ.pop("OPENAI_BASE_URL", None)
    else:
        api_key = "ollama"
        base_url = OLLAMA_BASE_URL
        timeout = 240.0
        max_retries = 3
        os.environ["OPENAI_BASE_URL"] = OLLAMA_BASE_URL
    pi_utils.OPENAI_BASE_URL = base_url
    pi_utils.CHATGPT_API_KEY = api_key
    # Replace API functions entirely with patched versions
    pi_utils.ChatGPT_API = _make_patched_chatgpt_api(api_key, base_url, timeout, max_retries)
    pi_utils.ChatGPT_API_with_finish_reason = _make_patched_chatgpt_api_with_fr(api_key, base_url, timeout, max_retries)
APPROACHES = ["baseline", "vector", "pageindex", "hybrid"]


def _get_token_budget(model: str) -> int:
    """Return token budget based on model context window capabilities."""
    if not _is_openai_model(model):
        return 3000   # local models (4K context)
    if model.startswith("gpt-4.1"):
        return 8000   # Same TPM limit as gpt-4o on this account tier
    return 8000       # gpt-4o and others (30K TPM limit)

CASE_TIMEOUT = 600  # 10 minutes max per case (pageindex needs time for TPM rate limit waits)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(results: list) -> dict:
    """Compute accuracy, precision, recall, F1 from result dicts."""
    tp = fp = tn = fn = 0
    correct = 0

    for r in results:
        expected = r["expected"]
        predicted = r["predicted"]
        if predicted == "error":
            if expected == "valid":
                fn += 1
            else:
                fp += 1
            continue

        if predicted == expected:
            correct += 1

        if expected == "valid" and predicted == "valid":
            tp += 1
        elif expected == "invalid" and predicted == "valid":
            fp += 1
        elif expected == "invalid" and predicted == "invalid":
            tn += 1
        elif expected == "valid" and predicted == "invalid":
            fn += 1

    total = len(results)
    accuracy = correct / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    avg_latency = sum(r.get("latency", 0) for r in results) / total if total > 0 else 0
    avg_tokens = sum(r.get("tokens_used", 0) for r in results) / total if total > 0 else 0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "correct": correct,
        "total": total,
        "avg_latency": avg_latency,
        "avg_tokens": avg_tokens,
    }


# ---------------------------------------------------------------------------
# Run a single configuration
# ---------------------------------------------------------------------------

def run_config(approach: str, model: str, cases: list, pi_tree=None, vec_collection=None, pdf_path: str = PDF_PATH) -> list:
    """Run one (approach, model) configuration across all cases."""
    results = []
    config_label = f"{model} + {approach}"
    token_budget = _get_token_budget(model)

    executor = ThreadPoolExecutor(max_workers=1)
    for i, case in enumerate(cases):
        print(f"  [{i+1}/{len(cases)}] {case['id']}: {case['name']}")

        def _run_case(q, a, pt, pp, m, tb):
            if a == "baseline":
                return run_baseline(q, model=m)
            elif a == "pageindex":
                return run_pageindex_rag(q, pt, pp, model=m, token_budget=tb)
            elif a == "vector":
                return run_vector_rag(q, vec_collection, pp, model=m, token_budget=tb)
            elif a == "hybrid":
                return run_hybrid_rag(q, pt, vec_collection, pp, model=m, token_budget=tb)
            else:
                raise ValueError(f"Unknown approach: {a}")

        future = executor.submit(_run_case, case["query"], approach, pi_tree, pdf_path, model, token_budget)
        try:
            out = future.result(timeout=CASE_TIMEOUT)
        except (FuturesTimeoutError, Exception) as e:
            future.cancel()
            timeout_msg = f"Timed out after {CASE_TIMEOUT}s" if isinstance(e, FuturesTimeoutError) else str(e)
            print(f"    TIMEOUT/ERROR: {timeout_msg} — skipping")
            out = {
                "verdict": "error",
                "confidence": 0.0,
                "reasoning": timeout_msg,
                "relevant_sections": [],
                "pages_used": [],
                "tokens_used": 0,
                "latency": CASE_TIMEOUT,
            }

        result = {
            "case_id": case["id"],
            "case_name": case["name"],
            "expected": case["expected_verdict"],
            "predicted": out.get("verdict", "error"),
            "confidence": out.get("confidence", 0),
            "reasoning": out.get("reasoning", ""),
            "relevant_sections": out.get("relevant_sections", []),
            "pages_used": out.get("pages_used", []),
            "tokens_used": out.get("tokens_used", 0),
            "latency": out.get("latency", 0),
        }
        results.append(result)

        mark = "+" if result["predicted"] == result["expected"] else "x"
        print(f"    {config_label}: {result['predicted']} ({mark}) [{result['latency']:.1f}s]")

    return results


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_comparison_report(all_results: dict, cases: list):
    """Print formatted comparison report across all configurations."""
    configs = list(all_results.keys())

    print()
    print("=" * 90)
    print("  NBA CBA Trade Validation Benchmark — Multi-Model Comparison")
    print("=" * 90)

    # Per-case results table
    header = f"  {'Case':<14} {'Expected':<10}"
    for cfg in configs:
        label = cfg[:18]
        header += f" {label:<20}"
    print(header)
    print("  " + "-" * (14 + 10 + 20 * len(configs)))

    for case in cases:
        cid = case["id"]
        expected = case["expected_verdict"]
        row = f"  {cid:<14} {expected:<10}"
        for cfg in configs:
            cfg_results = all_results[cfg]["results"]
            r = next((r for r in cfg_results if r["case_id"] == cid), None)
            if r:
                pred = r["predicted"]
                mark = "+" if pred == expected else "x"
                row += f" {pred:<10}{mark:<10}"
            else:
                row += f" {'--':<20}"
        print(row)

    # Metrics summary table
    print()
    print("  " + "-" * (16 + 20 * len(configs)))
    header = f"  {'Metric':<16}"
    for cfg in configs:
        header += f" {cfg[:18]:<20}"
    print(header)
    print("  " + "-" * (16 + 20 * len(configs)))

    for label, key in [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1", "f1"),
        ("Avg Latency", "avg_latency"),
        ("Avg Tokens", "avg_tokens"),
    ]:
        row = f"  {label:<16}"
        for cfg in configs:
            val = all_results[cfg]["metrics"][key]
            if key == "avg_latency":
                row += f" {val:>8.1f}s           "
            elif key == "avg_tokens":
                row += f" {val:>8.0f}            "
            else:
                row += f" {val:>8.1%}            "
        print(row)

    # Confusion matrices
    print()
    print("  Confusion Matrices (valid=positive):")
    for cfg in configs:
        m = all_results[cfg]["metrics"]
        print(f"    {cfg}: TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']}")

    print("=" * 90)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="NBA CBA Trade Validation Benchmark")
    parser.add_argument("--cases", nargs="+", help="Run specific case IDs only")
    parser.add_argument("--only", choices=APPROACHES, help="Run only one approach")
    parser.add_argument("--models", nargs="+", default=MODELS, help="Models to evaluate")
    parser.add_argument("--rebuild-index", action="store_true", help="Force rebuild all indexes")
    parser.add_argument("--index-model", default="gpt-4o-mini", help="Model for PageIndex tree building")
    args = parser.parse_args()

    # Load test cases
    with open(CASES_PATH) as f:
        cases = json.load(f)

    if args.cases:
        cases = [c for c in cases if c["id"] in args.cases]
        if not cases:
            print(f"No matching cases found for: {args.cases}")
            sys.exit(1)

    approaches = [args.only] if args.only else APPROACHES
    models = args.models

    # Build config list
    configs = [(model, approach) for model in models for approach in approaches]

    print(f"Running benchmark: {len(cases)} cases x {len(configs)} configurations")
    print(f"  Models:     {', '.join(models)}")
    print(f"  Approaches: {', '.join(approaches)}")
    print(f"  Index model: {args.index_model}")
    print(f"  PDF: {PDF_PATH}")
    print()

    # Build / load indexes (shared across models)
    pi_tree = None
    vec_collection = None

    if "pageindex" in approaches or "hybrid" in approaches:
        pi_tree = load_or_build_index(PDF_PATH, model=args.index_model, rebuild=args.rebuild_index)

    if "vector" in approaches or "hybrid" in approaches:
        vec_collection = load_or_build_vector_store(PDF_PATH, rebuild=args.rebuild_index)

    # Run all configurations
    all_results = {}

    for model, approach in configs:
        config_key = f"{model}|{approach}"
        print(f"\n{'='*60}")
        print(f"  Config: {config_key}")
        print(f"{'='*60}")

        # Switch API endpoint based on model (OpenAI vs Ollama)
        switch_api_for_model(model)

        results = run_config(
            approach=approach,
            model=model,
            cases=cases,
            pi_tree=pi_tree,
            vec_collection=vec_collection,
            pdf_path=PDF_PATH,
        )
        metrics = compute_metrics(results)
        all_results[config_key] = {"results": results, "metrics": metrics}

        print(f"  => {metrics['correct']}/{metrics['total']} correct ({metrics['accuracy']:.1%})")

    # Print comparison report
    print_comparison_report(all_results, cases)

    # Save detailed results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = {
        "timestamp": timestamp,
        "models": models,
        "approaches": approaches,
        "index_model": args.index_model,
        "num_cases": len(cases),
        "configs": {},
    }
    for config_key, data in all_results.items():
        output["configs"][config_key] = {
            "metrics": data["metrics"],
            "results": data["results"],
        }

    out_path = os.path.join(RESULTS_DIR, f"benchmark_{timestamp}.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Detailed results saved to: {out_path}")


if __name__ == "__main__":
    main()
