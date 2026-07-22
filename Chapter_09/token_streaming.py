import os
import asyncio
from openai import OpenAI, AsyncOpenAI
import ssl

# WARNING: DEVELOPMENT ONLY — Remove in production.
# Disabling SSL verification bypasses certificate checks and exposes
# traffic to man-in-the-middle attacks. Never use this in production.
os.environ['OPENAI_VERIFY_SSL_CERTS'] = 'false'
ssl._create_default_https_context = ssl._create_unverified_context

# Initialize clients
client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
async_client = AsyncOpenAI(api_key=os.environ.get('OPENAI_API_KEY'))

async def stream_response(prompt):
    """Stream tokens from the model as they're generated."""
    stream = await async_client.chat.completions.create(
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )
    
    # Process the streaming response
    async for chunk in stream:
        if chunk.choices and len(chunk.choices) > 0:
            content = chunk.choices[0].delta.content
            if content:
                print(content, end="", flush=True)
    print()  # Add a newline at the end

async def full_response(prompt):
    """Get the complete response at once."""
    response = await async_client.chat.completions.create(
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    print(response.choices[0].message.content)

async def main():
    prompt = "Explain the concept of token streaming in LLMs in 3 sentences."
    
    print("Streaming response:")
    await stream_response(prompt)
    
    print("\nFull response:")
    await full_response(prompt)

if __name__ == "__main__":
    asyncio.run(main()) 