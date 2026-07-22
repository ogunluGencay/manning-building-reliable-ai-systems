"""
Chapter 5 - Listing 5.4: Knowledge Distillation with OpenAI
============================================================
Transfer behavior from a large teacher model (gpt-4.1) to a smaller
student model (gpt-4.1-mini) for cost-effective production deployment.

Requirements:
    pip install openai

Setup:
    export OPENAI_API_KEY='your-api-key-here'
"""

import os
from openai import OpenAI

# --- Initialize the client ---------------------------------------------------
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

if not client.api_key:
    raise ValueError(
        "OPENAI_API_KEY environment variable not set. "
        "Run: export OPENAI_API_KEY='sk-...'"
    )


# =============================================================================
# Step 1: Capture completions from the teacher model
# =============================================================================
# Use store=True so OpenAI saves these completions for later distillation.
# Run this across many representative prompts to build a training set.

response = client.chat.completions.create(
    model="gpt-4.1",                         # Teacher model
    messages=[
        {"role": "user", "content": "Can I exchange an item after 30 days?"}
    ],
    store=True,                             # Save completion for distillation
    metadata={"domain": "ecommerce"},       # Tag for filtering later
)
print("Teacher response:", response.choices[0].message.content)


# =============================================================================
# Step 2: Define an evaluation benchmark
# =============================================================================
# Set up metrics to compare student vs. teacher quality.

# NOTE: The Evals API is in beta. Check OpenAI docs for the latest interface.
# eval_obj = client.beta.evals.create_eval(
#     name="support_accuracy",
#     dataset_id="support_eval_set",
#     metrics=["accuracy", "similarity"]
# )


# =============================================================================
# Step 3: Fine-tune the student model on teacher outputs
# =============================================================================
# After collecting enough teacher completions, fine-tune a smaller model.
# You need to first export the stored completions to a .jsonl file and upload it.

# fine_tuning_job = client.fine_tuning.jobs.create(
#     model="gpt-4.1-mini",                  # Student model (smaller, faster, cheaper)
#     training_file=completions_file.id,     # File of teacher-generated examples
#     hyperparameters={"n_epochs": 3}
# )
# print(f"Distillation job: {fine_tuning_job.id}")


# =============================================================================
# Step 4: Evaluate the student model
# =============================================================================
# Compare the student's responses to the teacher's using your benchmark.

# results = client.beta.evals.get_run(evaluation_run.id)
# print("Accuracy:", results.metrics.accuracy)
# print("Similarity:", results.metrics.similarity)


# =============================================================================
# Best practices for knowledge distillation
# =============================================================================
# 1. Start with a strong teacher - the student can only learn what the teacher
#    demonstrates.
# 2. Use diverse examples - capture a variety of inputs that reflect real-world
#    usage patterns.
# 3. Evaluate frequently - check quality across tone, format, and correctness,
#    not just accuracy.
# 4. Retrain as needed - when your domain or user needs evolve, regenerate data
#    and update the student.
