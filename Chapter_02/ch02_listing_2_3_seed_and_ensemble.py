"""
Chapter 2 - Listing 2.3: Minimizing Intrinsic Randomness
Demonstrates seed fixing for reproducibility and ensemble averaging
to mitigate non-determinism in LLM outputs.

Requirements:
    pip install openai

Setup:
    export OPENAI_API_KEY='your-api-key-here'
"""
import os
from collections import Counter
import openai

# --- Setup -----------------------------------------------------------
client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

if not client.api_key:
    raise ValueError(
        "OPENAI_API_KEY environment variable not set. "
        "Run: export OPENAI_API_KEY='sk-...'"
    )

MODEL = "gpt-4.1-mini"
PROMPT = "What are some good wireless headphones for running?"

# =====================================================================
# TECHNIQUE 1: Seed Fixing
# =====================================================================
# Setting a fixed seed makes the random number generator produce the
# same sequence, leading to more reproducible outputs. Note that this
# does NOT guarantee identical outputs — floating-point arithmetic and
# parallel processing can still introduce minor variations.
# =====================================================================

print("=" * 60)
print("SEED FIXING — Two runs with seed=42")
print("=" * 60)

for run in range(1, 3):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=100,
        n=1,
        temperature=0.1,
        seed=42,                    # Fixed seed for reproducibility
    )
    print(f"\nRun {run}:")
    print(response.choices[0].message.content.strip())
    # The system_fingerprint field can help verify determinism:
    print(f"  system_fingerprint: {response.system_fingerprint}")


# =====================================================================
# TECHNIQUE 2: Ensemble Averaging (Majority Voting)
# =====================================================================
# Generate multiple outputs and pick the most common one. This smooths
# out random variation but costs N× more API calls and tokens.
#
# TRADE-OFF: This approach multiplies latency and cost by num_runs.
# It is useful for offline batch jobs or high-stakes decisions but
# generally impractical for real-time user-facing chatbots.
# =====================================================================

print("\n" + "=" * 60)
print("ENSEMBLE AVERAGING — 5 runs, pick most common")
print("=" * 60)

num_runs = 5
recommendations = []

for i in range(num_runs):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=100,
        n=1,
        temperature=0.1,
    )
    result = response.choices[0].message.content.strip()
    recommendations.append(result)
    print(f"  Run {i+1}: {result[:80]}...")

# Use Counter to find the most common response
counter = Counter(recommendations)
final_recommendation, count = counter.most_common(1)[0]

print(f"\nMost common response (appeared {count}/{num_runs} times):")
print(final_recommendation)

# NOTE: With low temperature, most/all runs will likely be identical.
# With higher temperature, outputs diverge and majority voting becomes
# more meaningful — but also less likely to produce a clear winner.
# For free-text responses, exact string matching is crude; in practice,
# you might use semantic similarity to cluster similar responses.
