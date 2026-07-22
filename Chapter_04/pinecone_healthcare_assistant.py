"""
Healthcare policy assistant using Pinecone + OpenAI (Chapter 4).

End-to-end RAG pipeline:
  1. Chunk policy documents (RecursiveCharacterTextSplitter)
  2. Generate embeddings with PubMedBERT
  3. Store in Pinecone with structured metadata
  4. Search with vector similarity + metadata filters
  5. Generate grounded answers with an OpenAI LLM

Run:
    pip install pinecone sentence-transformers langchain openai pandas
    export PINECONE_API_KEY=...
    export OPENAI_API_KEY=...
    python pinecone_healthcare_assistant.py
"""

import os
import re
import uuid

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer


# Sample policy documents (in a real system, you'd load from files)
policy_docs = [
    {
        "text": (
            "SECTION 1: OUTPATIENT SERVICES\n\n"
            "Physical Therapy Coverage: Plan A covers physical therapy sessions "
            "when prescribed by a physician. Coverage includes up to 20 sessions "
            "per calendar year with a 20% coinsurance after deductible is met. "
            "Additional sessions require prior authorization and medical "
            "necessity documentation.\n\n"
            "Specialist Visits: Referrals are required for all specialist visits "
            "except for annual gynecological exams. Without a referral, coverage "
            "is reduced to 50%."
        ),
        "metadata": {
            "policy_id": "POL-2023-0042",
            "department": "Benefits",
            "effective_date": "2023-01-01",
            "status": "Active",
        },
    },
    {
        "text": (
            "SECTION 3: SURGICAL PROCEDURES\n\n"
            "Knee Surgery: Arthroscopic and reconstructive knee procedures are "
            "covered at 80% after deductible when performed by in-network "
            "providers. Post-surgical rehabilitation including physical therapy "
            "is covered for up to 30 sessions when determined medically "
            "necessary. Out-of-network coverage is limited to 60% of eligible "
            "expenses."
        ),
        "metadata": {
            "policy_id": "POL-2023-0042",
            "department": "Benefits",
            "effective_date": "2023-01-01",
            "status": "Active",
        },
    },
]


def chunk_document(doc_text, metadata, chunk_size=500, chunk_overlap=100):
    """Split document into chunks while preserving metadata and section structure."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_text(doc_text)

    enhanced_chunks = []
    for i, chunk in enumerate(chunks):
        section_match = re.search(r"SECTION \d+: ([^\n]+)", chunk)
        section_title = section_match.group(1) if section_match else "General Policy"

        chunk_data = {
            "chunk_id": str(uuid.uuid4()),
            "content": chunk,
            "section_title": section_title,
            "chunk_index": i,
            **metadata,
        }
        enhanced_chunks.append(chunk_data)

    return enhanced_chunks


def build_index():
    """Chunk documents, embed them, and upload to Pinecone."""
    all_chunks = []
    for doc in policy_docs:
        all_chunks.extend(chunk_document(doc["text"], doc["metadata"]))
    print(f"Generated {len(all_chunks)} chunks from {len(policy_docs)} documents")

    # Step 2: Generate embeddings using a healthcare-tuned model
    embedding_model = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO")
    chunk_texts = [chunk["content"] for chunk in all_chunks]
    embeddings = embedding_model.encode(chunk_texts, show_progress_bar=True)
    print(f"Generated embeddings with shape: {embeddings.shape}")

    # Step 3: Set up Pinecone (v3 API)
    pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
    index_name = "healthcare-policies"
    vector_dimension = embeddings.shape[1]

    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing_indexes:
        pc.create_index(
            name=index_name,
            dimension=vector_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    index = pc.Index(index_name)

    # Step 5: Upload vectors
    vectors_to_upsert = []
    for i, chunk in enumerate(all_chunks):
        vectors_to_upsert.append(
            {
                "id": chunk["chunk_id"],
                "values": embeddings[i].tolist(),
                "metadata": {
                    "content": chunk["content"],
                    "section_title": chunk["section_title"],
                    "policy_id": chunk["policy_id"],
                    "department": chunk["department"],
                    "effective_date": chunk["effective_date"],
                    "status": chunk["status"],
                },
            }
        )
    index.upsert(vectors=vectors_to_upsert)

    stats = index.describe_index_stats()
    print(f"Total vectors in index: {stats['total_vector_count']}")

    return index, embedding_model


def search_policies(index, embedding_model, query, filters=None, top_k=3):
    """Search policy documents with semantic search and optional filters."""
    query_embedding = embedding_model.encode([query])[0].tolist()

    query_results = index.query(
        vector=query_embedding,
        filter=filters or None,
        top_k=top_k,
        include_metadata=True,
    )

    results = []
    for match in query_results["matches"]:
        results.append(
            {
                "score": match["score"],
                "content": match["metadata"]["content"],
                "section_title": match["metadata"]["section_title"],
                "policy_id": match["metadata"]["policy_id"],
                "department": match["metadata"]["department"],
                "effective_date": match["metadata"]["effective_date"],
            }
        )
    return results


def answer_policy_question(index, embedding_model, llm_client, query, filters=None):
    """Answer healthcare policy questions using retrieved context."""
    results = search_policies(index, embedding_model, query, filters, top_k=2)

    if not results:
        return {
            "answer": "I couldn't find specific information about that in our policy documents.",
            "sources": [],
        }

    context = ""
    sources = []
    for i, result in enumerate(results):
        context += f"\nPOLICY EXCERPT {i+1} (Policy {result['policy_id']}):\n"
        context += result["content"]
        sources.append(
            {
                "policy_id": result["policy_id"],
                "section": result["section_title"],
                "relevance_score": result["score"],
            }
        )

    prompt = f"""
You are a healthcare policy assistant. Answer the question based ONLY on the provided policy excerpts.
If the information is not in the excerpts, say you don't have enough information.

POLICY EXCERPTS:
{context}

QUESTION: {query}

ANSWER:
"""

    response = llm_client.chat.completions.create(
        model="gpt-5.4-mini",  # swap for your preferred chat model
        messages=[
            {"role": "system", "content": "You are a healthcare policy assistant."},
            {"role": "user", "content": prompt},
        ],
        max_completion_tokens=300,
    )

    answer = response.choices[0].message.content.strip()
    return {"answer": answer, "sources": sources}


def main():
    index, embedding_model = build_index()
    llm_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    questions = [
        "Does physical therapy require prior authorization?",
        "Do I need a referral to see a specialist?",
        "Is my annual wellness visit covered at 100%?",
    ]

    for question in questions:
        print("\n" + "=" * 50)
        print(f"QUESTION: {question}")
        response = answer_policy_question(index, embedding_model, llm_client, question)
        print(f"\nANSWER: {response['answer']}")
        print("\nSOURCES:")
        for source in response["sources"]:
            print(
                f"- Policy {source['policy_id']}, "
                f"Section: {source['section']}, "
                f"Relevance: {source['relevance_score']:.2f}"
            )


if __name__ == "__main__":
    main()
