"""
Vector RAG Pipeline — Traditional chunking + embedding + similarity search.

Chunks the NBA CBA PDF, embeds with sentence-transformers, stores in ChromaDB,
and retrieves top-K chunks by cosine similarity for each query.
"""

import os
import json
import time

import PyPDF2
import tiktoken
import chromadb
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
load_dotenv()

# Reuse ChatGPT_API and extract_json from PageIndex utils
import sys
PAGEINDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PageIndex")
sys.path.insert(0, PAGEINDEX_DIR)
import pageindex.utils as pi_utils
from pageindex.utils import extract_json

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "vector_store")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------

def _extract_pages(pdf_path: str) -> list:
    """Extract text from each page of the PDF. Returns list of (page_num, text)."""
    reader = PyPDF2.PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i + 1, text))
    return pages


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk_pages(pages: list, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Chunk page texts into ~chunk_size token segments with overlap.
    Each chunk carries metadata: page_number, chunk_index.
    """
    try:
        enc = tiktoken.encoding_for_model("gpt-4o")
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")

    chunks = []
    chunk_idx = 0

    for page_num, text in pages:
        tokens = enc.encode(text)
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_text = enc.decode(tokens[start:end])
            chunks.append({
                "id": f"p{page_num}_c{chunk_idx}",
                "text": chunk_text,
                "page_number": page_num,
                "chunk_index": chunk_idx,
            })
            chunk_idx += 1
            start += chunk_size - overlap
            if end == len(tokens):
                break

    return chunks


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

def _get_embed_model():
    """Load sentence-transformers model (cached by the library)."""
    return SentenceTransformer(EMBED_MODEL_NAME)


def build_vector_store(pdf_path: str) -> chromadb.Collection:
    """Build ChromaDB collection from PDF chunks."""
    print("[VectorRAG] Extracting pages...")
    pages = _extract_pages(pdf_path)
    print(f"[VectorRAG] Extracted {len(pages)} pages")

    print("[VectorRAG] Chunking...")
    chunks = _chunk_pages(pages)
    print(f"[VectorRAG] Created {len(chunks)} chunks")

    print(f"[VectorRAG] Embedding with {EMBED_MODEL_NAME}...")
    embed_model = _get_embed_model()
    texts = [c["text"] for c in chunks]
    embeddings = embed_model.encode(texts, show_progress_bar=True, batch_size=64)

    print("[VectorRAG] Storing in ChromaDB...")
    os.makedirs(CACHE_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CACHE_DIR)

    # Delete existing collection if rebuilding
    try:
        client.delete_collection("nba_cba")
    except Exception:
        pass

    collection = client.create_collection(
        name="nba_cba",
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[{"page_number": c["page_number"], "chunk_index": c["chunk_index"]} for c in chunks],
    )

    print(f"[VectorRAG] Vector store ready ({collection.count()} chunks)")
    return collection


def load_or_build_vector_store(pdf_path: str, rebuild: bool = False) -> chromadb.Collection:
    """Load existing ChromaDB collection or build from scratch."""
    if not rebuild and os.path.exists(CACHE_DIR):
        try:
            client = chromadb.PersistentClient(path=CACHE_DIR)
            collection = client.get_collection("nba_cba")
            if collection.count() > 0:
                print(f"[VectorRAG] Loaded cached vector store ({collection.count()} chunks)")
                return collection
        except Exception:
            pass

    return build_vector_store(pdf_path)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def _retrieve_chunks(collection: chromadb.Collection, query: str, top_k: int = 10) -> list:
    """Retrieve top-K chunks by cosine similarity."""
    embed_model = _get_embed_model()
    query_embedding = embed_model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "page_number": results["metadatas"][0][i]["page_number"],
            "distance": results["distances"][0][i],
        })
    return chunks


# ---------------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_vector_rag(query: str, collection: chromadb.Collection, pdf_path: str, model: str = "deepseek-r1:14b", top_k: int = 10, token_budget: int = 3000) -> dict:
    """
    Full Vector RAG pipeline: embed query → retrieve chunks → verdict.

    Returns dict with: verdict, confidence, reasoning, relevant_sections, pages_used, tokens_used, latency
    """
    start = time.time()

    # Retrieve
    chunks = _retrieve_chunks(collection, query, top_k=top_k)
    pages_used = sorted(set(c["page_number"] for c in chunks))

    # Build context with token budget
    try:
        enc = tiktoken.encoding_for_model("gpt-4o")
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")

    context_parts = []
    total_tokens = 0
    # token_budget passed as parameter

    for chunk in chunks:
        tokens = len(enc.encode(chunk["text"]))
        if total_tokens + tokens > token_budget:
            break
        context_parts.append(f"[Page {chunk['page_number']}]\n{chunk['text']}")
        total_tokens += tokens

    context = "\n\n".join(context_parts)

    if not context.strip():
        return {
            "verdict": "error",
            "confidence": 0.0,
            "reasoning": "No relevant chunks retrieved",
            "relevant_sections": [],
            "pages_used": [],
            "tokens_used": 0,
            "chunks_retrieved": 0,
            "latency": time.time() - start,
        }

    # Generate verdict
    verdict = _generate_verdict(query, context, model)
    verdict["pages_used"] = pages_used
    verdict["tokens_used"] = total_tokens
    verdict["chunks_retrieved"] = len(context_parts)
    verdict["latency"] = time.time() - start
    return verdict
