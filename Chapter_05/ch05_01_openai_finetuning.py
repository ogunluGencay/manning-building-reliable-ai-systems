"""
Chapter 5 - Listing 5.1: Fine-Tuning with OpenAI's API
=====================================================
Fine-tune a GPT model for e-commerce customer support using OpenAI's API.

Requirements:
    pip install openai

Setup:
    export OPENAI_API_KEY='your-api-key-here'
"""

import os
from openai import OpenAI

# --- Initialize the client ---------------------------------------------------
# Never hardcode API keys. Use environment variables or a secrets manager.
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

if not client.api_key:
    raise ValueError(
        "OPENAI_API_KEY environment variable not set. "
        "Run: export OPENAI_API_KEY='sk-...'"
    )


# --- Step 1: Upload training data --------------------------------------------
# Training data should be a .jsonl file in the chat format.
# Each line is a JSON object with a "messages" array, for example:
#
# {"messages": [
#   {"role": "system", "content": "You are a friendly customer support agent for TrendyThreads."},
#   {"role": "user", "content": "Hi, how do I return an item?"},
#   {"role": "assistant", "content": "No problem! You can return anything within 30 days..."}
# ]}

file = client.files.create(
    file=open("ecommerce_support_data.jsonl", "rb"),  # Upload training file
    purpose="fine-tune"
)
print(f"File uploaded: {file.id}")


# --- Step 2: Create a fine-tuning job -----------------------------------------
job = client.fine_tuning.jobs.create(
    training_file=file.id,
    model="gpt-4.1-mini",                      # Use a supported model identifier
    suffix="trendythreads-support-bot"
)
print(f"Fine-tuning job created: {job.id}")


# --- Step 2b (optional): Specify hyperparameters ------------------------------
# You can control training duration with hyperparameters.
# n_epochs: How many passes through the training data (1-10 typical; 3 is a
# good default). More epochs can improve results but risk overfitting.
job_with_params = client.fine_tuning.jobs.create(
    training_file=file.id,
    model="gpt-4.1-mini",
    method={
        "type": "supervised",
        "supervised": {
            "hyperparameters": {
                "n_epochs": 3
            }
        }
    }
)


# --- Step 3: Monitor the job -------------------------------------------------
# Training typically takes minutes to a few hours depending on dataset size.
status = client.fine_tuning.jobs.retrieve(job.id)
print(f"Status: {status.status}")

# View detailed progress events
events = client.fine_tuning.jobs.list_events(fine_tuning_job_id=job.id)
for event in events.data:
    print(event.message)


# --- Step 4: Use the fine-tuned model -----------------------------------------
# Once status is "succeeded", the fine_tuned_model field contains your model name.
completion = client.chat.completions.create(
    model="ft:gpt-4.1-mini:your-org::abc123",   # Replace with your actual model ID
    messages=[
        {"role": "system", "content": "You are a helpful agent for TrendyThreads."},
        {"role": "user", "content": "Can I exchange my hoodie for a different size?"}
    ]
)
print(completion.choices[0].message.content)


# --- Step 5: Inspect checkpoints ----------------------------------------------
# OpenAI saves a checkpoint at the end of each epoch. Compare validation loss
# across checkpoints to detect overfitting.
checkpoints = client.fine_tuning.jobs.list_checkpoints(fine_tuning_job_id=job.id)
for ckpt in checkpoints.data:
    print(ckpt.fine_tuned_model_checkpoint, ckpt.metrics.full_valid_loss)
