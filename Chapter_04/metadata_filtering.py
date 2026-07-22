"""
Metadata extraction and filtering for RAG retrieval (Chapter 4).

Demonstrates:
  - Multi-strategy metadata extraction (path, regex, LLM)
  - Query analysis to auto-detect filter intent
  - Smart semantic search with metadata filters

Run:
    pip install openai
    export OPENAI_API_KEY=sk-...     # rotate yours after sharing it
    python metadata_filtering.py
"""

import json
import os
import re

from openai import OpenAI

_client = None


def _get_client():
    """Lazy-init the OpenAI client so importing this module doesn't require a key."""
    global _client
    if _client is None:
        _client = OpenAI()  # reads OPENAI_API_KEY from environment
    return _client


def extract_metadata(document_path, content):
    """Extract metadata using multiple strategies."""
    metadata = {}

    # File path parsing - extract department from organized file paths
    # like /policies/hr/benefits/doc.pdf
    path_parts = document_path.split("/")
    if len(path_parts) >= 3:
        metadata["department"] = path_parts[-3]

    # Regex for structured data like dates and policy IDs
    date_match = re.search(r"Effective Date:\s*(\d{4}-\d{2}-\d{2})", content)
    if date_match:
        metadata["effective_date"] = date_match.group(1)

    # LLM for semantic classification that regex can't handle
    llm_data = extract_with_llm(content)
    metadata.update(llm_data)

    return metadata


def extract_with_llm(content):
    """Use LLM for complex metadata extraction."""
    prompt = f"""Extract metadata as JSON:
- audience: who this applies to
- status: "active", "draft", or "archived"

Document: {content[:500]}..."""

    response = _get_client().chat.completions.create(
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": prompt}],
    )

    try:
        return json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, AttributeError):
        return {}


def analyze_query_for_filters(query):
    """Extract metadata filters from natural language queries."""
    filters = {}
    q = query.lower()

    # Geographic keywords
    if "california" in q:
        filters["region"] = "California"

    # Temporal keywords
    if any(word in q for word in ["current", "latest"]):
        filters["status"] = "active"

    # Department detection
    dept_keywords = {
        "hr": ["benefits", "leave", "vacation"],
        "legal": ["compliance", "contract"],
        "engineering": ["code", "api"],
    }
    for dept, keywords in dept_keywords.items():
        if any(keyword in q for keyword in keywords):
            filters["department"] = dept
            break

    return filters


def smart_metadata_search(query, semantic_search, document_metadata, top_k=5):
    """Semantic search with automatic metadata filtering.

    `semantic_search` is a callable: semantic_search(query, top_k) -> [(doc_id, score), ...]
    `document_metadata` is a dict: doc_id -> metadata dict
    """
    auto_filters = analyze_query_for_filters(query)
    initial_results = semantic_search(query, top_k=top_k * 2)

    filtered_results = []
    for doc_id, score in initial_results:
        metadata = document_metadata[doc_id]

        # Apply regional filter with exact matching
        if auto_filters.get("region"):
            if metadata.get("region") != auto_filters["region"]:
                continue

        # Filter by document status (active, draft, archived)
        if auto_filters.get("status"):
            if metadata.get("status") != auto_filters["status"]:
                continue

        # Downweight archived content rather than hard-filtering it
        if metadata.get("status") == "archived":
            score *= 0.5

        filtered_results.append((doc_id, score, metadata))

    filtered_results.sort(key=lambda x: x[1], reverse=True)
    return filtered_results[:top_k]


if __name__ == "__main__":
    # Demo without hitting OpenAI: just exercise the query analyzer.
    sample_queries = [
        "What's the current paternity leave policy in California?",
        "Show me the latest engineering API guidelines",
        "Vacation benefits for new hires",
    ]
    for q in sample_queries:
        print(f"Query: {q}")
        print(f"  Auto-detected filters: {analyze_query_for_filters(q)}")
