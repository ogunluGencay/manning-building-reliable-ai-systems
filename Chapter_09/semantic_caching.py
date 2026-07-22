import numpy as np
import faiss
import os
import time
import hashlib
from openai import OpenAI
import ssl

# Disable SSL verification (only for development)
os.environ['OPENAI_VERIFY_SSL_CERTS'] = 'false'
ssl._create_default_https_context = ssl._create_unverified_context

# Initialize client
client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))

class SemanticCache:
    def __init__(self, similarity_threshold=0.85):
        """Initialize the semantic cache with a similarity threshold."""
        self.similarity_threshold = similarity_threshold
        self.dimension = 1536  # OpenAI embedding dimension
        
        # Initialize FAISS index
        self.index = faiss.IndexFlatL2(self.dimension)
        
        # Storage for queries and responses
        self.queries = []
        self.responses = []
        self.exact_cache = {}  # For exact string matching
        
        print(f"Semantic cache initialized with threshold: {similarity_threshold}")
    
    def get_embedding(self, text):
        """Get embedding for a text using OpenAI API."""
        try:
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=text
            )
            embedding = response.data[0].embedding
            return np.array(embedding, dtype=np.float32)
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return None
    
    def add_to_cache(self, query, response):
        """Add a query-response pair to the cache."""
        # First, try exact caching
        query_hash = hashlib.md5(query.encode()).hexdigest()
        self.exact_cache[query_hash] = response
        
        # Then, add to semantic cache
        embedding = self.get_embedding(query)
        if embedding is not None:
            # Add to FAISS index
            self.index.add(embedding.reshape(1, -1))
            self.queries.append(query)
            self.responses.append(response)
            print(f"Added to cache: '{query[:50]}...'")
            return True
        return False
    
    def get_from_cache(self, query, similarity_threshold=None):
        """Try to retrieve a response from the cache."""
        if similarity_threshold is None:
            similarity_threshold = self.similarity_threshold
            
        # First, try exact match
        query_hash = hashlib.md5(query.encode()).hexdigest()
        if query_hash in self.exact_cache:
            print(f"Exact cache hit for: '{query[:50]}...'")
            return self.exact_cache[query_hash], "exact"
            
        # If no exact match, try semantic search
        if len(self.queries) == 0:
            return None, None
            
        embedding = self.get_embedding(query)
        if embedding is None:
            return None, None
            
        # Search for similar queries
        distances, indices = self.index.search(embedding.reshape(1, -1), 1)
        
        # Check if the closest match is similar enough
        if distances[0][0] < (1 - similarity_threshold) * 2:  # Convert cosine to L2
            closest_idx = indices[0][0]
            closest_query = self.queries[closest_idx]
            similarity = 1 - (distances[0][0] / 2)  # Convert L2 to cosine-like
            
            print(f"Semantic cache hit for: '{query[:50]}...'")
            print(f"Similar to: '{closest_query[:50]}...'")
            print(f"Similarity: {similarity:.4f}")
            
            return self.responses[closest_idx], "semantic"
            
        return None, None

def get_llm_response(query):
    """Get a response from the LLM."""
    try:
        response = client.chat.completions.create(
            model="gpt-5.4-mini",
            messages=[{"role": "user", "content": query}]
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error getting LLM response: {e}")
        return None

def main():
    # Initialize the semantic cache
    cache = SemanticCache(similarity_threshold=0.85)
    
    # Example queries to demonstrate caching
    queries = [
        "What is machine learning?",
        "Can you explain what machine learning is?",  # Semantically similar to the first
        "What is machine learning?",  # Exact match to the first
        "How does a neural network work?",  # New query
        "Explain how neural networks function",  # Semantically similar to the previous
        "What is the capital of France?",  # New query
    ]
    
    for query in queries:
        print(f"\nProcessing query: '{query}'")
        
        # Try to get from cache
        start_time = time.time()
        cached_response, cache_type = cache.get_from_cache(query)
        cache_time = time.time() - start_time
        
        if cached_response:
            print(f"Cache hit! ({cache_type}) - Retrieved in {cache_time:.4f}s")
            print(f"Response: '{cached_response[:100]}...'")
        else:
            print("Cache miss - Calling LLM API")
            
            # Get response from LLM
            start_time = time.time()
            response = get_llm_response(query)
            llm_time = time.time() - start_time
            
            if response:
                print(f"LLM response received in {llm_time:.4f}s")
                print(f"Response: '{response[:100]}...'")
                
                # Add to cache
                cache.add_to_cache(query, response)
            else:
                print("Failed to get LLM response")

if __name__ == "__main__":
    main() 