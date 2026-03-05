"""
Build the PageIndex tree using the local PageIndex library.

Processes the NBA CBA PDF locally using the customized PageIndex pipeline
(with reduced API calls via concurrency limiting, sampled verification,
and merged title checks).

Usage:
    uv run python build_pageindex.py
    uv run python build_pageindex.py --rebuild
    uv run python build_pageindex.py --model gpt-4o-mini
"""

import os
import sys
import json
import argparse

from dotenv import load_dotenv
load_dotenv()

# Prevent PageIndex's .env from overriding OPENAI_BASE_URL to Ollama.
# Claim the env var first so PageIndex's load_dotenv() won't set it,
# then remove it so openai.OpenAI(base_url=None) uses the default endpoint.
os.environ.setdefault("OPENAI_BASE_URL", "")

# Add local PageIndex repo to path
PAGEINDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PageIndex")
sys.path.insert(0, PAGEINDEX_DIR)

from pageindex import page_index
import pageindex.utils as pi_utils

# Clean up: set to None so openai.OpenAI() uses the default OpenAI endpoint
pi_utils.OPENAI_BASE_URL = None
os.environ.pop("OPENAI_BASE_URL", None)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "data", "nba-cba-2023.pdf")
CACHE_PATH = os.path.join(BASE_DIR, "cache", "pageindex_tree.json")


def main():
    parser = argparse.ArgumentParser(description="Build PageIndex tree for NBA CBA PDF")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild even if cache exists")
    parser.add_argument("--model", default="gpt-4o-mini", help="LLM model for tree building")
    args = parser.parse_args()

    if not args.rebuild and os.path.exists(CACHE_PATH):
        print(f"Cached tree already exists at {CACHE_PATH}")
        print("Use --rebuild to force rebuild")
        return

    if not os.path.isfile(PDF_PATH):
        print(f"Error: PDF not found at {PDF_PATH}")
        sys.exit(1)

    print(f"[PageIndex] Building tree for: {PDF_PATH}")
    print(f"[PageIndex] Model: {args.model}")

    # Build tree using local PageIndex library
    tree_result = page_index(
        PDF_PATH,
        model=args.model,
        if_add_node_id="yes",
        if_add_node_summary="yes",
        if_add_doc_description="no",
        if_add_node_text="no",
    )

    # Cache locally
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(tree_result, f, indent=2)

    print(f"[PageIndex] Tree cached to {CACHE_PATH}")


if __name__ == "__main__":
    main()
