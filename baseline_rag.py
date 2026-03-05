"""
Baseline (No-RAG) Pipeline — Direct LLM inference without any CBA context.

The LLM must rely entirely on its pre-training knowledge to determine
trade validity. This serves as a control to measure the value added by RAG.
"""

import time
import sys
import os

PAGEINDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PageIndex")
sys.path.insert(0, PAGEINDEX_DIR)

from dotenv import load_dotenv
load_dotenv()

import pageindex.utils as pi_utils
from pageindex.utils import extract_json


def run_baseline(query: str, model: str = "deepseek-r1:14b") -> dict:
    """
    Direct LLM verdict with no RAG context.

    Returns dict with: verdict, confidence, reasoning, relevant_sections, latency
    """
    start = time.time()

    prompt = f"""You are an NBA salary cap expert. Based on your knowledge of the NBA Collective Bargaining Agreement, determine whether the described trade is valid or invalid.

Trade Question:
{query}

You must respond in the following JSON format:
{{"verdict": "valid" or "invalid", "confidence": <number between 0.0 and 1.0>, "reasoning": "<explanation citing specific CBA articles>", "relevant_sections": ["<CBA section references>"]}}
Directly return the JSON. Do not output anything else."""

    response = pi_utils.ChatGPT_API(model, prompt)
    result = extract_json(response)
    if not result or "verdict" not in result:
        return {
            "verdict": "error",
            "confidence": 0.0,
            "reasoning": f"Failed to parse: {response[:200]}",
            "relevant_sections": [],
            "pages_used": [],
            "tokens_used": 0,
            "latency": time.time() - start,
        }

    result["pages_used"] = []
    result["tokens_used"] = 0
    result["latency"] = time.time() - start
    return result
