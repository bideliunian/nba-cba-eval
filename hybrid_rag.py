"""
Hybrid RAG Pipeline — Vector retrieval + PageIndex page extraction.

Uses vector search to identify relevant page numbers, then maps those pages
to PageIndex leaf nodes to extract full section context (instead of raw chunks).
Combines vector search precision with PageIndex's structured page extraction.
"""

import os
import sys
import time

from dotenv import load_dotenv
load_dotenv()

PAGEINDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PageIndex")
sys.path.insert(0, PAGEINDEX_DIR)

from vector_rag import _retrieve_chunks
from pageindex_rag import _extract_context, _generate_verdict


# ---------------------------------------------------------------------------
# Node helpers
# ---------------------------------------------------------------------------

def _get_leaf_node_map(structure: list) -> dict:
    """Return node_id -> node mapping for leaf nodes only (no children)."""
    result = {}

    def walk(nodes):
        for n in nodes:
            children = n.get("nodes", [])
            if not children:
                if "node_id" in n:
                    result[n["node_id"]] = n
            else:
                walk(children)

    walk(structure)
    return result


def _pages_to_leaf_node_ids(retrieved_pages: set, leaf_map: dict) -> list:
    """
    For each retrieved page number, find the smallest leaf node that covers it.
    Returns a deduplicated list of node_ids ordered by page position.
    """
    matched = []
    seen = set()

    for page in sorted(retrieved_pages):
        best_nid = None
        best_span = float("inf")
        for nid, node in leaf_map.items():
            start = node.get("start_index")
            end = node.get("end_index")
            if start is None or end is None:
                continue
            if start <= page <= end:
                span = end - start
                if span < best_span:
                    best_nid = nid
                    best_span = span
        if best_nid and best_nid not in seen:
            matched.append(best_nid)
            seen.add(best_nid)

    return matched


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_hybrid_rag(
    query: str,
    tree: dict,
    collection,
    pdf_path: str,
    model: str = "deepseek-r1:14b",
    top_k: int = 10,
    token_budget: int = 8000,
) -> dict:
    """
    Hybrid RAG pipeline: vector retrieval → PageIndex leaf node extraction → verdict.

    1. Embed query and retrieve top-K chunks via vector search.
    2. Map chunk page numbers to the smallest covering PageIndex leaf nodes.
    3. Extract full page text from those nodes (respecting token budget).
    4. Generate verdict with blocking-rule-first framing.

    Returns dict with: verdict, confidence, reasoning, relevant_sections,
                       pages_used, tokens_used, nodes_selected, chunks_retrieved, latency
    """
    start = time.time()

    # Step 1: Vector retrieval
    chunks = _retrieve_chunks(collection, query, top_k=top_k)
    retrieved_pages = set(c["page_number"] for c in chunks)

    # Step 2: Map pages → PageIndex leaf nodes
    leaf_map = _get_leaf_node_map(tree["structure"])
    node_ids = _pages_to_leaf_node_ids(retrieved_pages, leaf_map)

    if not node_ids:
        return {
            "verdict": "error",
            "confidence": 0.0,
            "reasoning": "No PageIndex nodes found for retrieved pages",
            "relevant_sections": [],
            "pages_used": [],
            "tokens_used": 0,
            "nodes_selected": [],
            "chunks_retrieved": len(chunks),
            "latency": time.time() - start,
        }

    # Step 3: Extract full page context from leaf nodes
    context, pages_used, tokens_used = _extract_context(pdf_path, tree, node_ids, token_budget)

    if not context.strip():
        return {
            "verdict": "error",
            "confidence": 0.0,
            "reasoning": "No text extracted from matched nodes",
            "relevant_sections": [],
            "pages_used": [],
            "tokens_used": 0,
            "nodes_selected": node_ids,
            "chunks_retrieved": len(chunks),
            "latency": time.time() - start,
        }

    # Step 4: Generate verdict
    verdict = _generate_verdict(query, context, model)
    verdict["pages_used"] = pages_used
    verdict["tokens_used"] = tokens_used
    verdict["nodes_selected"] = node_ids
    verdict["chunks_retrieved"] = len(chunks)
    verdict["latency"] = time.time() - start
    return verdict
