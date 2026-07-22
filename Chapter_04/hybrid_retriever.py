"""
Hybrid retriever for an employee policy chatbot (Chapter 4).

Combines:
  - BM25 (sparse keyword retrieval)
  - E5 dense embeddings (semantic retrieval)
  - Cross-encoder reranking (precision)

Run:
    pip install rank_bm25 sentence-transformers scikit-learn numpy
    python hybrid_retriever.py
"""

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


# Document collection - company policies; in a real system, you'd load these
# from a database or file storage.
documents = [
    "California employees must give a 30-day notice before resignation.",
    "All new hires are eligible for health insurance after 90 days.",
    "Termination for cause may lead to loss of severance benefits.",
    "Employees may request remote work accommodations under ADA.",
    "Maternity and adoption leave are fully paid for 12 weeks.",
]

# Step 1: Initialize BM25 (sparse retriever)
tokenized_corpus = [doc.lower().split() for doc in documents]
bm25 = BM25Okapi(tokenized_corpus)

# Step 2: Initialize E5 embedding model (dense retriever)
dense_model = SentenceTransformer("intfloat/e5-base")
dense_embeddings = dense_model.encode(documents, normalize_embeddings=True)

# Step 3: Initialize cross-encoder for reranking
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def hybrid_retrieve(query, top_k=5, bm25_k=10, dense_k=10):
    """
    Hybrid retrieval with cross-encoder reranking.

    Args:
        query: User question/query text
        top_k: Number of final results to return
        bm25_k: Number of results to fetch from BM25
        dense_k: Number of results to fetch from dense retrieval

    Returns:
        List of (document, relevance_score) tuples
    """
    # Step 1: BM25 retrieval (sparse)
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_indices = np.argsort(bm25_scores)[-bm25_k:][::-1]
    bm25_hits = [documents[i] for i in bm25_indices]

    # Step 2: Dense vector retrieval
    query_embedding = dense_model.encode(query, normalize_embeddings=True)
    cosine_scores = cosine_similarity([query_embedding], dense_embeddings)[0]
    dense_indices = np.argsort(cosine_scores)[-dense_k:][::-1]
    dense_hits = [documents[i] for i in dense_indices]

    # Step 3: Combine and deduplicate; preserve order to prioritize higher-ranked results
    candidates = []
    seen = set()
    for doc in bm25_hits + dense_hits:
        if doc not in seen:
            candidates.append(doc)
            seen.add(doc)

    # Step 4: Cross-encoder reranking; only rerank if we have multiple candidates
    if len(candidates) > 1:
        pairs = [[query, doc] for doc in candidates]
        scores = cross_encoder.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
    else:
        return [(doc, 1.0) for doc in candidates][:top_k]


def test_retriever():
    queries = [
        "How much notice do I need before quitting in California?",
        "Do we have paid adoption leave?",
        "What happens if someone gets fired for misconduct?",
    ]

    for query in queries:
        print(f"\nQuery: {query}")
        results = hybrid_retrieve(query, top_k=2)
        print("\nTop Results:")
        for i, (doc, score) in enumerate(results, 1):
            print(f"{i}. [{score:.3f}] {doc}")
        print("-" * 50)


if __name__ == "__main__":
    test_retriever()
