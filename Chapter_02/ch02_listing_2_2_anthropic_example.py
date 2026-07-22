"""
Chapter 2 - Listing 2.2: Anthropic Claude Temperature Example
Demonstrates temperature control with the Anthropic API.

Requirements:
    pip install anthropic

Setup:
    export ANTHROPIC_API_KEY='your-api-key-here'
"""
import os
import anthropic

# --- Setup -----------------------------------------------------------
api_key = os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise ValueError(
        "ANTHROPIC_API_KEY environment variable not set. "
        "Run: export ANTHROPIC_API_KEY='sk-ant-...'"
    )

client = anthropic.Anthropic(api_key=api_key)

# Use the SAME prompt as the OpenAI example for direct comparison
PROMPT = "What are 10 unique and fun things to do at the grocery store? Make a list without descriptions."

# --- Low temperature --------------------------------------------------
print("=" * 60)
print("LOW TEMPERATURE (0.3)")
print("=" * 60)

response = client.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=1024,
    temperature=0.3,  # Claude supports 0–1 range (not 0–2)
    messages=[
        {"role": "user", "content": PROMPT}
    ]
)
print(response.content[0].text)

# --- Higher temperature -----------------------------------------------
print("\n" + "=" * 60)
print("HIGHER TEMPERATURE (0.9)")
print("=" * 60)

response = client.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=1024,
    temperature=0.9,
    messages=[
        {"role": "user", "content": PROMPT}
    ]
)
print(response.content[0].text)

# NOTE: Claude's temperature range is 0–1, not 0–2.
# Values above 1.0 will raise an API error.
# Compare these outputs with the OpenAI examples in Listing 2.1 to see
# how different models respond to the same prompt at similar settings.
