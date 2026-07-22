"""
Chapter 9: Arize AI Phoenix - LLM Observability
Updated for 2026 with latest models

REQUIRED INSTALLATION:
pip install arize-phoenix openinference-instrumentation-openai
"""

# Note: This requires phoenix and arize packages
# pip install arize-phoenix openinference-instrumentation-openai

from openai import OpenAI
import phoenix as px
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor
import os

def setup_phoenix_tracing():
    """Setup Phoenix for LLM observability"""
    
    # Launch Phoenix in the background
    session = px.launch_app()
    print(f"✅ Phoenix UI available at: {session.url}")
    
    # Setup OpenTelemetry tracing
    tracer_provider = register(
        project_name="llm-observability",
        endpoint="http://localhost:6006/v1/traces"
    )
    
    # Instrument OpenAI
    OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
    
    return session

def traced_llm_call(client, prompt, model="gpt-5.4-mini"):
    """Make an LLM call that will be traced by Phoenix"""
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
    )
    
    return response.choices[0].message.content

def run_examples_with_tracing():
    """Run example LLM calls with Phoenix tracing"""
    
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    
    examples = [
        {"prompt": "What is machine learning?", "model": "gpt-5.4-mini"},
        {"prompt": "Explain neural networks simply", "model": "gpt-5.4-mini"},
        {"prompt": "What are transformers in AI?", "model": "gpt-5.4-mini"},
    ]
    
    print("\nRunning traced LLM calls...")
    print("="*80)
    
    for i, example in enumerate(examples, 1):
        print(f"\nExample {i}:")
        print(f"Model: {example['model']}")
        print(f"Prompt: {example['prompt']}")
        
        response = traced_llm_call(client, example['prompt'], example['model'])
        
        print(f"Response: {response[:200]}...")
        print("-" * 80)
    
    print("\n✅ All calls traced! Check Phoenix UI for details.")

if __name__ == "__main__":
    print("="*80)
    print("Chapter 9: Arize Phoenix - LLM Observability")
    print("Using gpt-5.4-mini")
    print("="*80)
    print()
    
    # Setup Phoenix tracing
    session = setup_phoenix_tracing()
    
    # Run examples
    run_examples_with_tracing()
    
    print("\n" + "="*80)
    print(f"🔍 View traces at: {session.url}")
    print("="*80)
    
    # Keep Phoenix running
    input("\nPress Enter to stop Phoenix and exit...")
