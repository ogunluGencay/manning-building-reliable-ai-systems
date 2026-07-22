import asyncio
import os
import time
import random
from openai import AsyncOpenAI
import ssl

# Disable SSL verification (only for development)
os.environ['OPENAI_VERIFY_SSL_CERTS'] = 'false'
ssl._create_default_https_context = ssl._create_unverified_context

# Initialize client
async_client = AsyncOpenAI(api_key=os.environ.get('OPENAI_API_KEY'))

# Create a queue for incoming requests
request_queue = asyncio.Queue()

async def process_request(request):
    """Process a single request to the LLM."""
    prompt = request["prompt"]
    request_id = request["id"]
    
    print(f"Processing request {request_id}: '{prompt}'")
    
    try:
        response = await async_client.chat.completions.create(
            model="gpt-5.4-mini",
            messages=[{"role": "user", "content": prompt}]
        )
        answer = response.choices[0].message.content
        print(f"Request {request_id} completed: '{answer[:50]}...'")
        return {"id": request_id, "answer": answer}
    except Exception as e:
        print(f"Error processing request {request_id}: {e}")
        return {"id": request_id, "error": str(e)}

async def batch_processor(batch_size=3, interval=2.0):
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
                tasks = [asyncio.create_task(process_request(req)) for req in batch]
                results = await asyncio.gather(*tasks)
                print(f"Batch completed with {len(results)} results\n")
        except Exception as e:
            print(f"Error in batch processing: {e}")
            
        # Wait before processing the next batch
        await asyncio.sleep(interval)

async def add_request(prompt, request_id):
    """Add a new request to the queue."""
    await request_queue.put({"prompt": prompt, "id": request_id})
    print(f"Added request {request_id} to queue: '{prompt}'")

async def simulate_user_traffic():
    """Simulate users sending requests at different rates."""
    example_prompts = [
        "What is machine learning?",
        "Explain quantum computing",
        "How does a neural network work?",
        "What are the benefits of cloud computing?",
        "Explain the concept of blockchain",
        "What is natural language processing?",
        "How do self-driving cars work?",
        "What is the Internet of Things?",
    ]
    
    # Simulate 10 user requests with random timing
    for i in range(10):
        prompt = random.choice(example_prompts)
        await add_request(prompt, i+1)
        # Random delay between requests (0.5 to 3 seconds)
        await asyncio.sleep(random.uniform(0.5, 3))

async def main():
    # Start the batch processor
    processor = asyncio.create_task(batch_processor(batch_size=3, interval=2.0))
    
    # Simulate user traffic
    await simulate_user_traffic()
    
    # Allow time for all requests to be processed
    await asyncio.sleep(10)
    
    # Cancel the processor task
    processor.cancel()
    try:
        await processor
    except asyncio.CancelledError:
        print("Batch processor stopped")

if __name__ == "__main__":
    asyncio.run(main()) 