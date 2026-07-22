"""
Chapter 3 - Listing 3.1: Data Preparation and Indexing for RAG
Demonstrates loading product data, chunking, embedding, and
creating a FAISS index for similarity search.

Requirements:
    pip install langchain langchain-community langchain-text-splitters sentence-transformers faiss-cpu pandas

Note on FAISS:
    FAISS is an in-memory similarity search library (not a database).
    Indexes are lost when the process exits. For production, save with
    faiss.write_index() or use a managed vector DB (Pinecone, Weaviate).
"""
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import HuggingFaceDatasetLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter  # moved here in LangChain 1.x

# --- Step 1: Load product catalog ------------------------------------
# Replace with your own CSV or use a HuggingFace dataset
product_df = pd.read_csv('product_catalog.csv')

# --- Step 2: Split descriptions into chunks --------------------------
# Smaller chunks improve retrieval precision; overlap prevents
# losing context at chunk boundaries
splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,       # Characters per chunk
    chunk_overlap=30      # Overlap between consecutive chunks
)

product_df['description_chunks'] = product_df['description'].apply(
    lambda x: splitter.split_text(x)
)

# --- Step 3: Embed chunks into vectors -------------------------------
# all-MiniLM-L6-v2 is compact (80MB) with good semantic quality
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

product_df['embedded_chunks'] = product_df['description_chunks'].apply(
    lambda chunks: [model.encode(chunk) for chunk in chunks]
)

# --- Step 4: Build FAISS index ---------------------------------------
# Flatten all embeddings into a single array for indexing
embedded_arrays = np.array([
    embedding
    for sublist in product_df['embedded_chunks']
    for embedding in sublist
])

# IndexFlatL2 = exact L2 (Euclidean) distance search
# For large datasets, consider IndexIVFFlat or IndexHNSW for speed
faiss_index = faiss.IndexFlatL2(embedded_arrays.shape[1])
faiss_index.add(embedded_arrays)

print(f"Indexed {faiss_index.ntotal} vectors of dimension {embedded_arrays.shape[1]}")

# --- Save index to disk (production best practice) -------------------
faiss.write_index(faiss_index, 'product_index.faiss')
print("Index saved to product_index.faiss")
