"""
Chapter 3 - Listing 3.6: Full RAG Chatbot with LangChain
Builds an end-to-end RAG system using LangChain with HuggingFace
models, FAISS vector store, and hallucination evaluation.

Requirements:
    pip install langchain langchain-community langchain-text-splitters \
                langchain-classic langchain-huggingface torch transformers \
                sentence-transformers datasets faiss-cpu openai

Setup:
    export OPENAI_API_KEY='your-api-key-here'
    (Only needed if using OpenAI for evaluation; the main pipeline
    uses open-source HuggingFace models)
"""
import os

# --- Part 1-2: Imports -----------------------------------------------
from langchain_community.document_loaders import HuggingFaceDatasetLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA

# --- Part 3: Document loading ----------------------------------------
# Replace with your dataset name, or use a local CSV.
# Example HF datasets you can use as-is:
#   "amazon_polarity"             (reviews, content_column="content")
#   "ag_news"                     (news,    content_column="text")
dataset_name = "ag_news"
content_column = "text"

loader = HuggingFaceDatasetLoader(dataset_name, content_column)
product_data = loader.load()[:200]   # cap to 200 docs for a quick demo
print(f"Loaded {len(product_data)} documents")

# --- Part 4: Chunking ------------------------------------------------
# Split long descriptions into chunks that fit model context windows
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Characters per chunk
    chunk_overlap=150     # Overlap to preserve context at boundaries
)
chunked_product_data = text_splitter.split_documents(product_data)
print(f"Split into {len(chunked_product_data)} chunks")

# --- Part 5: Embedding -----------------------------------------------
# Convert text chunks to vector representations
model_path = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(
    model_name=model_path,
    model_kwargs={'device': 'cpu'}
)

# --- Part 6: Vector store --------------------------------------------
# Build a FAISS index from the embedded chunks
product_db = FAISS.from_documents(chunked_product_data, embeddings)
print(f"Vector store built with {product_db.index.ntotal} vectors")

# --- Part 7: LLM (generative, NOT extractive) ------------------------
# flan-t5-base is a seq2seq model. We create the pipeline directly
# because HuggingFacePipeline.from_model_id uses AutoModelForCausalLM,
# which is incompatible with T5's encoder-decoder architecture.
from transformers import pipeline as hf_pipeline

_text_pipe = hf_pipeline(
    "text2text-generation" if "text2text-generation" in
    __import__("transformers").pipelines.PIPELINE_REGISTRY.supported_tasks
    else "text-generation",
    model="google/flan-t5-base",
    max_new_tokens=256,
)
llm = HuggingFacePipeline(pipeline=_text_pipe)

# --- Part 8: Retriever -----------------------------------------------
retriever = product_db.as_retriever()

# --- Part 9: RetrievalQA chain ---------------------------------------
# Combines retriever + LLM into a single question-answering pipeline
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
)

# --- Part 10: Test the chatbot ---------------------------------------
question = "What are the best wireless headphones under $100?"
result = qa.invoke({"query": question})
print(f"\nQuestion: {question}")
print(f"Answer: {result['result']}")

# --- Part 11: Hallucination evaluation --------------------------------
def hallucination_score(response: str, source_documents) -> float:
    """
    Measures how grounded a response is in the source documents.
    Returns 0–1 where 1 = fully grounded (no hallucination).

    This uses simple token overlap (similar to ROUGE). For production,
    consider using RAGAS faithfulness or an LLM-as-judge approach.
    """
    response_tokens = set(response.lower().split())
    source_tokens = set(
        token
        for doc in source_documents
        for token in doc.page_content.lower().split()
    )

    if not response_tokens:
        return 1.0

    hallucination_ratio = len(response_tokens - source_tokens) / len(response_tokens)
    return 1 - hallucination_ratio


# --- Evaluate on test queries ----------------------------------------
test_queries = [
    {
        "query": "What are the best wireless headphones under $100?",
        "answer": "The Anker Soundcore Life Q20 and Jabra Elite 45h are "
                  "highly-rated wireless headphones under $100."
    },
    {
        "query": "What is the battery life of the iPhone 12 Pro?",
        "answer": "The iPhone 12 Pro offers up to 17 hours of video playback."
    },
]

print("\n--- Hallucination Evaluation ---")
scores = []
for test in test_queries:
    result = qa.invoke({"query": test["query"]})
    response_text = result["result"]
    source_docs = result.get("source_documents", [])

    score = hallucination_score(response_text, source_docs)
    scores.append(score)
    print(f"Query: {test['query'][:50]}...")
    print(f"  Score: {score:.2f} (1.0 = fully grounded)")

avg_score = sum(scores) / len(scores) if scores else 0
print(f"\nAverage hallucination score: {avg_score:.2f}")
