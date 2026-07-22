"""
Chapter 2 - Listing 2.1: Temperature Example
Demonstrates how temperature affects LLM output randomness.

Requirements:
    pip install openai

Setup:
    export OPENAI_API_KEY='your-api-key-here'

Model choice:
    We use gpt-4.1-mini — a non-reasoning model that fully supports
    temperature (0–2), top_p, frequency_penalty, and presence_penalty.
    Reasoning models (GPT-5 series, o3, o4-mini) do NOT support these
    parameters. See the note at the bottom of this file.
"""
import os
import openai

# --- Setup -----------------------------------------------------------
# Never hardcode API keys. Use environment variables or a secrets manager.
client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

if not client.api_key:
    raise ValueError(
        "OPENAI_API_KEY environment variable not set. "
        "Run: export OPENAI_API_KEY='sk-...'"
    )

MODEL = "gpt-4.1-mini"
PROMPT = "What are 10 unique and fun things to do at the grocery store? Make a list without descriptions."

# --- Low temperature (more deterministic) ----------------------------
print("=" * 60)
print("LOW TEMPERATURE (0.3) — Focused, predictable output")
print("=" * 60)

response_low = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": PROMPT}],
    temperature=0.3,                # Low: favors high-probability tokens
)
print(response_low.choices[0].message.content)

# --- High temperature (more creative/random) -------------------------
print("\n" + "=" * 60)
print("HIGH TEMPERATURE (1.2) — More creative, more varied")
print("=" * 60)

response_high = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": PROMPT}],
    temperature=1.2,                # Higher: flatter probability distribution
)
print(response_high.choices[0].message.content)

# --- Very high temperature (risk of incoherence) ---------------------
print("\n" + "=" * 60)
print("VERY HIGH TEMPERATURE (2.0) — Risk of gibberish")
print("=" * 60)

response_extreme = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": PROMPT}],
    temperature=2.0,                # Maximum: may produce nonsense
)
print(response_extreme.choices[0].message.content)


# =====================================================================
# TEMPERATURE RANGES BY PROVIDER
# =====================================================================
#
# Model                   | Temperature | top_p | Reasoning model?
# ----------------------- | ----------- | ----- | ----------------
# gpt-4.1 / gpt-4.1-mini | 0–2         | Yes   | No  ← we use this
# Anthropic Claude        | 0–1         | Yes   | No
# Google Gemini           | 0–2 (>1 experimental) | Yes | Varies
# GPT-5 / GPT-5 mini     | NOT SUPPORTED (only 1) | No | Yes
# GPT-5.4 / GPT-5.4-mini | Uncertain   | Uncertain | Yes
# o3 / o4-mini            | NOT SUPPORTED | No   | Yes
#
# Reasoning models use `reasoning_effort` and `verbosity` instead of
# temperature. If you get the error "temperature is not supported with
# this model", switch to gpt-4.1-mini or remove the temperature param.
#
# COST NOTE:
# Higher temperature often produces longer, more verbose responses,
# which means more output tokens and higher API costs.
# =====================================================================
