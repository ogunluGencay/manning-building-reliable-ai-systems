import os
import json
import time
from openai import OpenAI
import ssl

# WARNING: DEVELOPMENT ONLY — Remove in production.
# Disabling SSL verification bypasses certificate checks and exposes
# traffic to man-in-the-middle attacks. Never use this in production.
os.environ['OPENAI_VERIFY_SSL_CERTS'] = 'false'
ssl._create_default_https_context = ssl._create_unverified_context

# Initialize client
client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))

def route_with_function_calling(query):
    """Route a query to the appropriate model based on complexity."""
    tools = [{
        "type": "function",
        "function": {
            "name": "route_query",
            "description": "Determine the complexity level of a user query",
            "parameters": {
                "type": "object",
                "properties": {
                    "complexity_level": {
                        "type": "string",
                        "enum": ["simple", "complex"],
                        "description": "Whether the query requires advanced reasoning (complex) or is straightforward (simple)"
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "Explanation of why this complexity level was chosen"
                    }
                },
                "required": ["complexity_level", "reasoning"]
            }
        }
    }]
    
    print(f"Analyzing query: '{query}'")
    
    try:
        response = client.chat.completions.create(
            model="gpt-5.4-mini",
            messages=[
                {"role": "system", "content": "You determine if a query needs advanced reasoning or specialized knowledge."},
                {"role": "user", "content": f"Route this query: \"{query}\""}
            ],
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "route_query"}}
        )
        
        tool_call = response.choices[0].message.tool_calls[0]
        function_args = json.loads(tool_call.function.arguments)
        
        complexity = function_args["complexity_level"]
        reasoning = function_args["reasoning"]
        
        print(f"Query classified as: {complexity}")
        print(f"Reasoning: {reasoning}")
        
        if complexity == "complex":
            return "gpt-5.4-mini", reasoning
        else:
            return "gpt-5.4-mini", reasoning
    except Exception as e:
        print(f"Error in routing: {e}")
        # Default to simpler model if routing fails
        return "gpt-5.4-mini", "Routing failed, defaulting to simpler model"

def call_model(model_name, query):
    """Call the specified model with the query."""
    print(f"Calling {model_name} for query: '{query}'")
    
    start_time = time.time()
    
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": query}]
        )
        
        answer = response.choices[0].message.content
        tokens_used = response.usage.total_tokens
        elapsed_time = time.time() - start_time
        
        print(f"Response from {model_name} (in {elapsed_time:.2f}s, {tokens_used} tokens):")
        print(f"'{answer[:150]}...'")
        
        return {
            "model": model_name,
            "answer": answer,
            "tokens": tokens_used,
            "time": elapsed_time
        }
    except Exception as e:
        print(f"Error calling {model_name}: {e}")
        return None

def process_with_fallback(query):
    """Process a query using the multi-model fallback strategy."""
    # First, route the query to determine which model to use
    model, reasoning = route_with_function_calling(query)
    
    # Call the selected model
    result = call_model(model, query)
    
    return {
        "query": query,
        "selected_model": model,
        "reasoning": reasoning,
        "result": result
    }

def main():
    # Example queries with varying complexity
    queries = [
        "What time does the store open?",
        "How do I reset my password?",
        "Can you explain the implications of quantum computing on modern cryptography?",
        "What are the legal considerations for a multinational corporation implementing GDPR compliance?",
        "How do I analyze the statistical significance of my experimental results using a t-test?"
    ]
    
    for query in queries:
        print("\n" + "="*80)
        result = process_with_fallback(query)
        print("="*80 + "\n")

if __name__ == "__main__":
    main() 