"""
PageIndex RAG Pipeline — Reasoning-based tree search retrieval.

Uses PageIndex to build a hierarchical tree index of the NBA CBA document,
then performs LLM-driven tree search to find relevant sections for each query.
"""

import sys
import os
import json
import copy
import time

# Add PageIndex repo to path for imports
PAGEINDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PageIndex")
sys.path.insert(0, PAGEINDEX_DIR)

from dotenv import load_dotenv
load_dotenv()

import pageindex.utils as pi_utils
from pageindex.utils import (
    extract_json,
    remove_fields,
    get_text_of_pages,
    get_nodes,
    count_tokens,
)


def create_node_mapping(structure):
    """Build a dict mapping node_id -> node metadata (flat, no children)."""
    nodes = get_nodes(structure)
    return {n["node_id"]: n for n in nodes if "node_id" in n}

CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "pageindex_tree.json")

# Top-level node IDs relevant to NBA trade validation
TRADE_RELEVANT_NODE_IDS = {
    "0000",  # Preface
    "0001",  # ARTICLE I DEFINITIONS
    "0003",  # ARTICLE II UNIFORM PLAYER CONTRACT
    "0057",  # ARTICLE VII BRI, SALARY CAP, TRADE RULES (the core article)
    "0149",  # ARTICLE VIII ROOKIE SCALE
    "0153",  # ARTICLE IX LENGTH OF PLAYER CONTRACTS
    "0167",  # ARTICLE XI FREE AGENCY
    "0173",  # ARTICLE XII OPTION CLAUSES
    "0179",  # ARTICLE XIII CIRCUMVENTION
    "0259",  # ARTICLE XXIV PROHIBITION OF NO-TRADE CONTRACTS
    "0262",  # ARTICLE XXV LIMITATION ON DEFERRED COMPENSATION
    "0390",  # ARTICLE XLI NBA G LEAGUE
}


def _filter_tree(tree: dict, keep_ids: set = TRADE_RELEVANT_NODE_IDS) -> dict:
    """Return a copy of the tree with only the specified top-level sections."""
    filtered = copy.deepcopy(tree)
    filtered["structure"] = [
        node for node in filtered["structure"]
        if node.get("node_id") in keep_ids
    ]
    return filtered


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def load_or_build_index(pdf_path: str, model: str = "gpt-4o-mini", rebuild: bool = False) -> dict:
    """Load cached index. Build with build_pageindex.py if no cache exists."""
    if not rebuild and os.path.exists(CACHE_PATH):
        print(f"[PageIndex] Loading cached index from {CACHE_PATH}")
        with open(CACHE_PATH, "r") as f:
            return json.load(f)

    print("[PageIndex] No cached tree found.")
    print("[PageIndex] Run 'uv run python build_pageindex.py' first to build the tree with OpenAI API.")
    raise FileNotFoundError(f"PageIndex tree not found at {CACHE_PATH}. Build it first with build_pageindex.py")


# ---------------------------------------------------------------------------
# Tree helpers
# ---------------------------------------------------------------------------

def _truncate_tree(structure, max_depth: int = 2, current_depth: int = 0):
    """Return a shallow copy of the tree truncated to max_depth levels."""
    if isinstance(structure, list):
        return [_truncate_tree(item, max_depth, current_depth) for item in structure]
    if isinstance(structure, dict):
        node = {k: v for k, v in structure.items() if k != "nodes"}
        if "nodes" in structure and structure["nodes"] and current_depth < max_depth:
            node["nodes"] = _truncate_tree(structure["nodes"], max_depth, current_depth + 1)
        elif "nodes" in structure and structure["nodes"]:
            node["child_count"] = len(structure["nodes"])
        return node
    return structure


def _get_subtree_for_node(structure, target_id: str):
    """Find and return the subtree rooted at the node with target_id."""
    if isinstance(structure, list):
        for item in structure:
            result = _get_subtree_for_node(item, target_id)
            if result is not None:
                return result
    elif isinstance(structure, dict):
        if structure.get("node_id") == target_id:
            return structure
        if "nodes" in structure:
            for child in structure["nodes"]:
                result = _get_subtree_for_node(child, target_id)
                if result is not None:
                    return result
    return None


# ---------------------------------------------------------------------------
# RAG pipeline
# ---------------------------------------------------------------------------

def _compact_top_level(structure: list) -> list:
    """Create a compact list of top-level nodes with just id, title, summary, pages."""
    compact = []
    for node in structure:
        entry = {
            "node_id": node.get("node_id", ""),
            "title": node.get("title", ""),
            "summary": node.get("summary", ""),
            "pages": f"{node.get('start_index', '?')}-{node.get('end_index', '?')}",
        }
        if "nodes" in node and node["nodes"]:
            entry["subsections"] = [
                child.get("title", "") for child in node["nodes"]
            ]
        compact.append(entry)
    return compact


def _tree_search_pass1(tree: dict, query: str, model: str) -> list:
    """Pass 1: scan compact top-level list, return top-level node_ids."""
    compact = _compact_top_level(tree["structure"])

    prompt = f"""You are given a query about the NBA Collective Bargaining Agreement and the top-level sections of the CBA document.
Each section has a node_id, title, summary, page range, and list of subsection titles.
Select the sections most likely to contain the answer (up to 3-5 sections).

Query: {query}

CBA sections:
{json.dumps(compact, indent=2)}

Reply in JSON format:
{{"thinking": "<your reasoning>", "node_list": ["node_id_1", "node_id_2"]}}
Directly return the JSON. Do not output anything else."""

    response = pi_utils.ChatGPT_API(model, prompt)
    result = extract_json(response)
    if not result or "node_list" not in result:
        return []
    return result["node_list"]


def _compact_subtree(node: dict, max_depth: int = 99, current_depth: int = 0) -> dict:
    """Create a compact subtree with node_id, title, summary, pages for all nodes."""
    compact = {
        "node_id": node.get("node_id", ""),
        "title": node.get("title", ""),
        "pages": f"{node.get('start_index', '?')}-{node.get('end_index', '?')}",
    }
    if node.get("summary"):
        compact["summary"] = node["summary"]
    if "nodes" in node and node["nodes"]:
        if current_depth < max_depth:
            compact["nodes"] = [_compact_subtree(child, max_depth, current_depth + 1) for child in node["nodes"]]
        else:
            compact["child_count"] = len(node["nodes"])
    return compact


def _tree_search_pass2(tree: dict, top_node_ids: list, query: str, model: str, max_prompt_tokens: int = 15000) -> list:
    """Pass 2: for each selected top-level node, show compact subtree and pick leaf nodes.
    Large subtrees are depth-limited to fit within max_prompt_tokens."""
    all_leaf_ids = []

    for nid in top_node_ids:
        subtree = _get_subtree_for_node(tree["structure"], nid)
        if subtree is None:
            continue

        # Try progressively shallower depths until the prompt fits
        for depth in [99, 3, 2, 1]:
            subtree_compact = _compact_subtree(subtree, max_depth=depth)
            subtree_text = json.dumps(subtree_compact, indent=2)
            token_count = count_tokens(subtree_text, model="gpt-4o")
            if token_count <= max_prompt_tokens:
                break

        prompt = f"""You are given a query about the NBA CBA and a section of the CBA document tree.
Select the specific leaf nodes most likely to contain the answer (up to 3-5 nodes).

Query: {query}

Section tree:
{subtree_text}

Reply in JSON format:
{{"thinking": "<your reasoning>", "node_list": ["node_id_1", "node_id_2"]}}
Directly return the JSON. Do not output anything else."""

        response = pi_utils.ChatGPT_API(model, prompt)
        result = extract_json(response)
        if result and "node_list" in result:
            all_leaf_ids.extend(result["node_list"])

    return all_leaf_ids


def _tree_search_single_pass(tree: dict, query: str, model: str, max_prompt_tokens: int = 25000) -> list | None:
    """Single-pass search: send compact full tree, return leaf node_ids directly.
    Returns None if tree exceeds max_prompt_tokens (caller should fall back to two-pass)."""
    compact = [_compact_subtree(node) for node in tree["structure"]]
    tree_text = json.dumps(compact, indent=2)
    token_count = count_tokens(tree_text, model="gpt-4o")

    if token_count > max_prompt_tokens:
        return None  # Signal caller to fall back to two-pass

    prompt = f"""You are given a query about the NBA Collective Bargaining Agreement and the full document tree of the CBA.
Each node has a node_id, title, summary, and page range. Nodes are nested hierarchically.
Select the specific leaf-level nodes most likely to contain the answer (up to 5-8 nodes).
Prefer the most specific (deepest) nodes that match the query.

Query: {query}

CBA document tree:
{tree_text}

Reply in JSON format:
{{"thinking": "<your reasoning>", "node_list": ["node_id_1", "node_id_2", ...]}}
Directly return the JSON. Do not output anything else."""

    response = pi_utils.ChatGPT_API(model, prompt)
    result = extract_json(response)
    if not result or "node_list" not in result:
        return []
    return result["node_list"]


def _extract_context(pdf_path: str, tree: dict, node_ids: list, token_budget: int = 3000) -> tuple:
    """Extract text from selected nodes, respecting token budget. Returns (context_text, pages_used, tokens)."""
    node_map = create_node_mapping(tree["structure"])
    pages_used = set()
    context_parts = []
    total_tokens = 0

    for nid in node_ids:
        if nid not in node_map:
            continue
        node = node_map[nid]
        start = node.get("start_index", node.get("start_page"))
        end = node.get("end_index", node.get("end_page"))
        if start is None or end is None:
            continue

        text = get_text_of_pages(pdf_path, start, end)
        tokens = count_tokens(text, model="gpt-4o")
        if total_tokens + tokens > token_budget:
            remaining = token_budget - total_tokens
            if remaining > 500:
                # Take partial
                context_parts.append(text[:remaining * 4])  # rough char estimate
                pages_used.update(range(start, end + 1))
            break
        context_parts.append(text)
        pages_used.update(range(start, end + 1))
        total_tokens += tokens

    return "\n\n".join(context_parts), sorted(pages_used), total_tokens


def _generate_verdict(query: str, context: str, model: str) -> dict:
    """Generate trade validity verdict from CBA context."""
    prompt = f"""You are an NBA salary cap expert reviewing a proposed trade under the NBA Collective Bargaining Agreement.

CBA Context:
{context}

Trade to evaluate:
{query}

Your task: Search the CBA text above for any specific rule that would BLOCK or INVALIDATE this trade. Blocking rules include:
- Salary matching requirements not met (outgoing salary outside the allowed percentage of incoming)
- Hard cap violation (team would exceed the second apron after the trade)
- Contract-specific restrictions (Two-Way contracts, Exhibit 10, rookie scale limitations)
- Player eligibility restrictions (recently signed, option exercised, etc.)
- Timing or procedural violations

Important: Trades are VALID by default under the CBA unless a specific rule blocks them. Only classify a trade as invalid if you can cite a specific CBA provision that prohibits it.

Respond in JSON format:
{{"verdict": "valid" or "invalid", "confidence": <number between 0.0 and 1.0>, "reasoning": "<cite the specific blocking rule, or explain why no blocking rule applies>", "relevant_sections": ["<CBA section references>"]}}
Directly return the JSON. Do not output anything else."""

    response = pi_utils.ChatGPT_API(model, prompt)
    result = extract_json(response)
    if not result or "verdict" not in result:
        return {"verdict": "error", "confidence": 0.0, "reasoning": f"Failed to parse: {response[:200]}", "relevant_sections": []}
    return result


def run_pageindex_rag(query: str, tree: dict, pdf_path: str, model: str = "deepseek-r1:14b", token_budget: int = 3000) -> dict:
    """
    Full PageIndex RAG pipeline: tree search → page extraction → verdict.

    Returns dict with: verdict, confidence, reasoning, relevant_sections, pages_used, tokens_used, latency
    """
    start = time.time()

    # Filter tree to trade-relevant sections
    filtered_tree = _filter_tree(tree)

    # Try single-pass search on filtered tree first
    leaf_ids = _tree_search_single_pass(filtered_tree, query, model)

    if leaf_ids is None:
        # Filtered tree too large for single pass — fall back to two-pass
        top_ids = _tree_search_pass1(filtered_tree, query, model)
        leaf_ids = _tree_search_pass2(filtered_tree, top_ids, query, model)

    # Extract context from selected nodes (use original tree for node mapping)
    context, pages_used, tokens_used = _extract_context(pdf_path, tree, leaf_ids, token_budget=token_budget)

    if not context.strip():
        return {
            "verdict": "error",
            "confidence": 0.0,
            "reasoning": "No relevant content found in tree search",
            "relevant_sections": [],
            "pages_used": [],
            "tokens_used": 0,
            "nodes_selected": leaf_ids,
            "latency": time.time() - start,
        }

    # Generate verdict
    verdict = _generate_verdict(query, context, model)
    verdict["pages_used"] = pages_used
    verdict["tokens_used"] = tokens_used
    verdict["nodes_selected"] = leaf_ids
    verdict["latency"] = time.time() - start
    return verdict
