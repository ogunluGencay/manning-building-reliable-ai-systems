import asyncio
import time
import os
import numpy as np
import faiss
import hashlib
import json
from datetime import datetime
from openai import OpenAI, AsyncOpenAI
import ssl

# WARNING: DEVELOPMENT ONLY — Remove in production.
# Disabling SSL verification bypasses certificate checks and exposes
# traffic to man-in-the-middle attacks. Never use this in production.
os.environ['OPENAI_VERIFY_SSL_CERTS'] = 'false'
ssl._create_default_https_context = ssl._create_unverified_context

# Initialize# OpenAI API Key
client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
async_client = AsyncOpenAI(api_key=os.environ.get('OPENAI_API_KEY'))

# Configuration
PRIMARY_MODEL = "gpt-5.4-mini"
ADVANCED_MODEL = "gpt-5.4"
SIMULATE_CALLS = False  # Set to False to make real API calls

# Initialize request queue
request_queue = asyncio.Queue()

# Semantic cache for storing and retrieving similar queries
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

def detect_complexity(query):
    """Determine if a query is complex based on keywords and length."""
    complex_keywords = [
        "legal", "regulatory", "international", "bulk", 
        "multiple orders", "tax", "lawsuit", "compliance",
        "technical", "integration", "api", "custom"
    ]
    
    # Check for complex keywords
    lower_query = query.lower()
    if any(keyword in lower_query for keyword in complex_keywords):
        return True
        
    # Check query length (longer queries tend to be more complex)
    if len(query.split()) > 20:
        return True
        
    return False

def choose_model(query):
    """Choose which model to use based on query complexity."""
    return ADVANCED_MODEL if detect_complexity(query) else PRIMARY_MODEL

async def call_llm(query, model):
    """Call the LLM with the given query and model."""
    if SIMULATE_CALLS:
        # Simulate different response times based on model
        delay = 0.5 if model == PRIMARY_MODEL else 1.5
        await asyncio.sleep(delay)
        return f"[Simulated {model} response] Answer to: {query}"
    
    try:
        response = await async_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": query}]
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error calling LLM: {e}")
        return f"Error: {str(e)}"

async def stream_response(query, model, callback):
    """Stream tokens from the LLM as they're generated."""
    if SIMULATE_CALLS:
        # Simulate streaming with artificial delays
        fake_response = f"[Streaming {model}] Answer to: {query}"
        for word in fake_response.split():
            callback(word + " ")
            await asyncio.sleep(0.2)
        callback("\n")
        return fake_response
    
    try:
        full_response = []
        response = await async_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": query}],
            stream=True
        )
        
        async for chunk in response:
            if chunk.choices and len(chunk.choices) > 0:
                content = chunk.choices[0].delta.content
                if content:
                    callback(content)
                    full_response.append(content)
        
        return "".join(full_response)
    except Exception as e:
        print(f"Error streaming from LLM: {e}")
        callback(f"\nError: {str(e)}")
        return f"Error: {str(e)}"

# Initialize the semantic cache
cache = SemanticCache(similarity_threshold=0.85)

async def handle_request(req):
    """Process a single request with caching and model selection."""
    query = req["query"]
    streaming = req["streaming"]
    callback = req["callback"]
    request_id = req["id"]
    
    print(f"\nProcessing request {request_id}: '{query[:50]}...'")
    print(f"Streaming: {streaming}")
    
    # Try to get from cache first
    start_time = time.time()
    cached_response, cache_type = cache.get_from_cache(query)
    
    if cached_response:
        print(f"Cache hit ({cache_type})! Using cached response")
        if streaming:
            # Simulate streaming for cached responses
            words = cached_response.split()
            for word in words[:10]:  # Stream first 10 words
                callback(word + " ")
                await asyncio.sleep(0.1)
            callback("... (cached response)")
        else:
            callback(cached_response)
        
        print(f"Request {request_id} completed from cache in {time.time() - start_time:.2f}s")
        return
    
    # No cache hit, determine which model to use
    model = choose_model(query)
    print(f"Using model: {model}")
    
    # Get response from LLM
    start_time = time.time()
    if streaming:
        response = await stream_response(query, model, callback)
    else:
        response = await call_llm(query, model)
        callback(response)
    
    # Add to cache
    cache.add_to_cache(query, response)
    
    print(f"Request {request_id} completed in {time.time() - start_time:.2f}s")

async def batch_processor(batch_size=3, interval=1.0):
    """Process requests in batches to manage load."""
    while True:
        batch = []
        try:
            # Collect up to batch_size requests
            while len(batch) < batch_size:
                try:
                    item = request_queue.get_nowait()
                    batch.append(item)
                except asyncio.QueueEmpty:
                    break
                    
            if batch:
                print(f"\nProcessing batch of {len(batch)} requests")
                # Process all requests in the batch concurrently
                tasks = [asyncio.create_task(handle_request(req)) for req in batch]
                await asyncio.gather(*tasks)
                print(f"Batch completed")
        except Exception as e:
            print(f"Error in batch processing: {e}")
            
        # Wait before processing the next batch
        await asyncio.sleep(interval)

async def enqueue_request(query, callback, streaming=False, request_id=None):
    """Add a request to the queue."""
    if request_id is None:
        request_id = int(time.time() * 1000) % 10000  # Simple ID generation
        
    await request_queue.put({
        "query": query,
        "streaming": streaming,
        "callback": callback,
        "id": request_id,
        "timestamp": datetime.now().isoformat()
    })
    
    print(f"Request {request_id} added to queue: '{query[:50]}...'")
    return request_id

async def main_demo():
    """Run a demonstration of the e-commerce LLM service."""
    # Start the batch processor
    processor_task = asyncio.create_task(
        batch_processor(batch_size=2, interval=1.0)
    )
    
    # Define a simple callback function
    results = {}
    
    def store_result(request_id):
        def callback(response):
            if request_id in results:
                results[request_id] += response
            else:
                results[request_id] = response
        return callback
    
    # Example e-commerce queries
    queries = [
        # Simple queries (should use PRIMARY_MODEL)
        ("What are your store hours?", False),
        ("How do I track my order?", False),
        ("Do you offer free shipping?", True),
        
        # Complex queries (should use ADVANCED_MODEL)
        ("I need to return multiple items from different orders. What's the process for bulk returns?", False),
        ("What are the legal implications of selling your products in the European market regarding GDPR compliance?", True),
        
        # Repeated queries (should hit cache)
        ("What are your store hours?", False),  # Exact match
        ("When is your store open?", False),    # Semantic match
    ]
    
    # Submit all queries
    request_ids = []
    for i, (query, streaming) in enumerate(queries):
        request_id = i + 1
        await enqueue_request(
            query=query,
            callback=store_result(request_id),
            streaming=streaming,
            request_id=request_id
        )
    
    # Wait for all requests to be processed
    await asyncio.sleep(15)
    
    # Print results
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    for request_id, response in results.items():
        print(f"Request {request_id}: '{response[:100]}...'")
    
    # Cancel the processor task
    processor_task.cancel()
    try:
        await processor_task
    except asyncio.CancelledError:
        print("Batch processor stopped")

if __name__ == "__main__":
    asyncio.run(main_demo()) 
