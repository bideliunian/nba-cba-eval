# NBA CBA Trade Validation Benchmark

A benchmark comparing four RAG (Retrieval-Augmented Generation) approaches for determining whether NBA trades comply with the 2023 Collective Bargaining Agreement. The benchmark tests how well each pipeline can retrieve the relevant CBA rules and correctly classify trades as valid or invalid.

---

## Overview

The NBA CBA is a 676-page legal document governing all player transactions. Validating a trade requires locating the precise salary matching rules, cap exceptions, and contract restrictions that apply — a non-trivial retrieval and reasoning task.

This project evaluates four approaches:

| Approach | Description |
|----------|-------------|
| **Baseline** | No retrieval — LLM answers from parametric knowledge alone |
| **Vector RAG** | Embed chunks with sentence-transformers, retrieve top-K by cosine similarity |
| **PageIndex RAG** | LLM-driven hierarchical tree search over a pre-built document index |
| **Hybrid RAG** | Vector search to identify pages → PageIndex node extraction for full section context |

---

## Results

Evaluated on 60 cases (30 real trades, 30 fabricated invalid trades) using **GPT-4.1**:

| Approach | Accuracy | Precision | Recall | F1 | TP | FP | TN | FN |
|----------|----------|-----------|--------|----|----|----|----|----|
| Baseline | 73.3% | 94.1% | 51.7% | 66.7% | 16 | 1 | 28 | 15 |
| PageIndex | 78.3% | 73.7% | 90.3% | 81.2% | 28 | 10 | 19 | 3 |
| **Hybrid** | **86.7%** | **84.8%** | **90.3%** | **87.5%** | 28 | 5 | 24 | 3 |
| **Vector** | **91.7%** | **86.1%** | **100%** | **92.5%** | 31 | 5 | 24 | 0 |

**Vector RAG achieves perfect recall (FN=0)** — every real trade is correctly identified as valid — with 91.7% overall accuracy.

---

## Key Findings

### 1. Prompt framing dominates retrieval method

The single biggest lever was changing the verdict prompt from *"determine if valid or invalid"* to *"find a specific CBA rule that blocks this trade; default to valid if none found."*

This change alone lifted Vector RAG from **75.0% → 91.7%** (+16.7pp). The NBA CBA operates on an innocent-until-proven-guilty model: trades are valid unless a specific rule prohibits them. Framing the question as *"find a blocker"* rather than *"classify the trade"* matches how the CBA actually works and eliminates model hedging on ambiguous cases.

### 2. Vector RAG outperforms tree-based retrieval at this scale

Despite PageIndex's structural advantages (section-aware retrieval, full page context), Vector RAG's direct similarity matching is more reliable under an 8K token budget. PageIndex suffers from:
- Two-pass LLM search (pass 1: select articles; pass 2: select leaf nodes) introduces cascading errors
- The "valid by default" framing overcorrects for PageIndex — FP rises from 5 to 10 because the tree search often retrieves structurally-relevant but not specifically-prohibitory sections, causing the model to find no blocking rule for fake trades

### 3. Hybrid RAG is a strong second

The hybrid (vector retrieval → PageIndex node extraction) scores 86.7%, matching PageIndex's recall (90.3%) with much better precision (84.8% vs 73.7%). It recovers one additional fake trade that vector misses while losing 3 real trades where full-page node extraction dilutes the most relevant chunk with surrounding context.

### 4. Baseline LLM knowledge has high precision, low recall

GPT-4.1 from memory alone achieves 94.1% precision — when it calls a trade invalid, it's almost always right. But it misses 15/30 real trades (50% recall), flagging valid trades as invalid due to uncertainty about salary figures and CBA thresholds. RAG is essential for recall.

---

## Architecture

### Pipeline overview

```
NBA CBA PDF (676 pages)
        │
        ├──────────────────────────────────────────┐
        │                                          │
 ┌──────▼──────┐                          ┌────────▼───────┐
 │ Vector Store │                          │ PageIndex Tree │
 │ ChromaDB     │                          │ 477 nodes      │
 │ 976 chunks   │                          │ LLM summaries  │
 │ MiniLM-L6-v2 │                          │ (built once)   │
 └──────┬──────┘                          └────────┬───────┘
        │                                          │
 ┌──────▼──────────────────────────────────────────▼───────┐
 │   Query: "Is this trade valid under the NBA CBA?"       │
 └──────┬──────────────────────────────────────────┬───────┘
        │                                          │
 ┌──────▼──────┐   ┌─────────────┐   ┌────────────▼───────┐
 │ Vector RAG  │   │  Hybrid RAG │   │  PageIndex RAG     │
 │ embed query │   │ vector pages│   │ 2-pass LLM search  │
 │ top-10 chks │   │ → PI nodes  │   │ → leaf nodes       │
 │ → verdict   │   │ → verdict   │   │ → verdict          │
 └─────────────┘   └─────────────┘   └────────────────────┘
```

### Verdict prompt design

All approaches use the same blocking-rule-first verdict prompt:

> Search the CBA text for any specific rule that would **BLOCK** this trade.
> Trades are **valid by default** — only classify as invalid if you can cite a specific CBA provision.

Blocking rule categories: salary matching thresholds, hard cap / second apron violations, contract-specific restrictions (Two-Way, Exhibit 10, rookie scale), player eligibility, timing violations.

---

## Dataset

60 benchmark cases in `trade_cases.json`:

- **30 real trades** (`expected: valid`) — actual NBA transactions from 2023–24, verified against public reporting
- **30 fabricated trades** (`expected: invalid`) — constructed to violate specific CBA rules

Invalid trade categories:
- Salary matching failures (outgoing salary outside allowed percentage window)
- Hard cap / second apron violations
- Two-Way and Exhibit 10 contract restrictions
- Stepien Rule violations (trading away consecutive future first-round picks)
- Moratorium period trades
- No-trade clause violations
- Poison pill provisions
- Disabled player exception misuse
- Roster size violations (exceeding 15 guaranteed contracts)

---

## Setup

**Requirements:** Python ≥ 3.10, [uv](https://docs.astral.sh/uv/), an OpenAI API key.

This project depends on the [PageIndex](https://github.com/pageindex-ai/PageIndex) library cloned as a sibling directory:

```
parent/
├── nba-cba-eval/   ← this repo
└── PageIndex/      ← sibling dependency
```

```bash
# Clone PageIndex sibling
git clone https://github.com/pageindex-ai/PageIndex ../PageIndex

# Install dependencies
uv sync

# Configure API key
echo "OPENAI_API_KEY=sk-..." > .env
```

Place the 2023 NBA CBA PDF at `data/nba-cba-2023.pdf`.

### Build indexes (one-time, ~30 min)

```bash
# Build PageIndex tree (uses gpt-4o-mini, costs ~$1–2)
uv run python build_pageindex.py

# Vector store is built automatically on first run of evaluate.py
```

---

## Usage

```bash
# Full benchmark — all 4 approaches
uv run python evaluate.py --models gpt-4.1

# Single approach
uv run python evaluate.py --models gpt-4.1 --only vector
uv run python evaluate.py --models gpt-4.1 --only hybrid
uv run python evaluate.py --models gpt-4.1 --only pageindex
uv run python evaluate.py --models gpt-4.1 --only baseline

# Specific cases
uv run python evaluate.py --models gpt-4.1 --cases real_001 fake_015

# Multiple models
uv run python evaluate.py --models gpt-4.1 gpt-4o

# Force rebuild indexes
uv run python evaluate.py --rebuild-index
```

Results are saved to `results/benchmark_<timestamp>.json`.

---

## Project Structure

```
nba-cba-eval/
├── evaluate.py          # Benchmark orchestrator — runs all configs, prints report
├── vector_rag.py        # Vector RAG: ChromaDB + sentence-transformers
├── pageindex_rag.py     # PageIndex RAG: hierarchical LLM tree search
├── hybrid_rag.py        # Hybrid: vector retrieval → PageIndex node extraction
├── baseline_rag.py      # Baseline: no retrieval
├── build_pageindex.py   # One-time PageIndex tree builder
├── trade_cases.json     # 60 benchmark cases (30 real + 30 fake)
├── data/
│   └── nba-cba-2023.pdf
├── cache/               # Auto-generated (gitignored)
│   ├── pageindex_tree.json
│   └── vector_store/
└── results/             # Auto-generated (gitignored)
```

---

## Reproducing Results

The benchmark was run with:
- **Model**: `gpt-4.1`
- **Token budget**: 8,000 tokens per verdict
- **Vector top-K**: 10 chunks per query
- **Embedding model**: `all-MiniLM-L6-v2`
- **PageIndex tree**: Built with `gpt-4o-mini`, 477 nodes, 425 leaf nodes
- **Tree filter**: 12 trade-relevant CBA articles pre-selected (out of 43 total) to reduce noise

Note: Results may vary slightly across runs due to LLM non-determinism even at `temperature=0`.
