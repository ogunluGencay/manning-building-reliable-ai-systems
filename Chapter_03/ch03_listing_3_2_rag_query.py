"""
Chapter 3 - Listing 3.2: Query Processing and RAG Response Generation
Demonstrates embedding a user query, retrieving relevant chunks from
FAISS, and generating a grounded response with an LLM.

Requirements:
    pip install openai sentence-transformers faiss-cpu numpy pandas

Setup:
    export OPENAI_API_KEY='your-api-key-here'

Model:
    Uses gpt-5.4-mini (reasoning model). Note: this model uses
    max_completion_tokens instead of the deprecated max_tokens.
"""
import os
import numpy as np
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
import openai

# --- Setup -----------------------------------------------------------
openai_client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
if not openai_client.api_key:
    raise ValueError(
        "OPENAI_API_KEY environment variable not set. "
        "Run: export OPENAI_API_KEY='sk-...'"
    )

# --- Step 1: Embed the user query ------------------------------------
query = "Looking for outdoor wireless speakers under $100"

embed_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
query_embedding = embed_model.encode(query)

# --- Step 2: Search the FAISS index ----------------------------------
# Load the index we built in Listing 3.1
faiss_index = faiss.read_index('product_index.faiss')

# Search for 5 nearest neighbors
D, I = faiss_index.search(
    np.array([query_embedding]),  # Query must be 2D array
    5                              # Number of results to retrieve
)
# D = distances, I = indices of nearest chunks

# --- Step 3: Retrieve the original text for matched chunks -----------
# In production, you'd store chunk text alongside vectors in a DB.
# Here we load from the same DataFrame used during indexing.
product_df = pd.read_csv('product_catalog.csv')
retrieved_texts = [
    product_df['description'].iloc[i] if i < len(product_df) else ""
    for i in I[0]
]

# --- Step 4: Build the augmented prompt and call the LLM -------------
context = ' '.join(retrieved_texts)

response = openai_client.chat.completions.create(
    model="gpt-5.4-mini",
    messages=[
        {
            "role": "system",
            "content": (
                "You are Clara, an ecommerce chatbot. Answer the customer's "
                "question using details from the context documents below. "
                "If the context doesn't contain relevant information, say so "
                "rather than guessing."
            )
        },
        {
            "role": "user",
            "content": (
                f"Customer's question: {query}\n\n"
                f"Useful background information:\n{context}"
            )
        }
    ],
    max_completion_tokens=1000  # Use max_completion_tokens for reasoning models
)

print("Clara:", response.choices[0].message.content.strip())
