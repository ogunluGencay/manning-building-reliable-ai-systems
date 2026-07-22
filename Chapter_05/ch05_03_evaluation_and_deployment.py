"""
Chapter 5 - Listing 5.3: Evaluation, Custom Data, and Deployment
================================================================
Shows how to add validation metrics, load company-specific data,
and deploy the fine-tuned LoRA model for inference.

Requirements:
    pip install transformers peft accelerate datasets bitsandbytes torch
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import PeftModel
from datasets import load_dataset


# =============================================================================
# Part A: Training with evaluation metrics
# =============================================================================
# Add validation tracking to catch overfitting during training.

training_args = TrainingArguments(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    output_dir="./finetuned-llama2-bitext",
    eval_strategy="steps",                  # Evaluate during training
    eval_steps=50,                          # Run evaluation every 50 steps
    load_best_model_at_end=True,            # Keep the best checkpoint
    metric_for_best_model="eval_loss",      # Use validation loss to pick the best model
)

# Create a held-out evaluation set from the same dataset
# The Bitext dataset only has a "train" split, so we carve out a portion
full_dataset = load_dataset(
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    split="train"
)
full_dataset = full_dataset.map(
    lambda x: {"instruction": x["instruction"], "response": x["response"]}
)
# Use first 1000 for training, next 200 for evaluation
train_dataset = full_dataset.select(range(1000))
eval_dataset = full_dataset.select(range(1000, 1200))

print(f"Train: {len(train_dataset)}  |  Eval: {len(eval_dataset)}")


# =============================================================================
# Part B: Loading company-specific data
# =============================================================================
# For production, fine-tune on your own customer support interactions.

# From CSV:
# company_dataset = load_dataset("csv", data_files="your_company_support_data.csv")

# From JSON:
# company_dataset = load_dataset("json", data_files="your_company_support_data.jsonl")

# Map your column names to the expected format:
# company_dataset = company_dataset["train"].map(lambda x: {
#     "instruction": x["customer_query"],
#     "response": x["agent_response"]
# })


# =============================================================================
# Part C: Saving and deploying the fine-tuned model
# =============================================================================
# After training, save the LoRA adapters (small files, typically <100 MB).
# At inference time, load the base model and attach the adapters.

# --- Save (run after training) ---
# model.save_pretrained("customer-support-assistant")
# tokenizer.save_pretrained("customer-support-assistant")

# --- Load for inference ---
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    "NousResearch/Llama-2-7b-chat-hf",
    quantization_config=bnb_config,         # Use quantization config (not load_in_4bit directly)
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-chat-hf")

# Load the LoRA adapters on top of the base model
fine_tuned_model = PeftModel.from_pretrained(
    base_model,
    "customer-support-assistant",           # Path to saved adapters
)


# --- Run inference ---
def chat(instruction):
    """Generate a response from the deployed fine-tuned model."""
    prompt = f"<s>[INST] {instruction} [/INST]"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    output = fine_tuned_model.generate(**inputs, max_new_tokens=150)
    return tokenizer.decode(output[0], skip_special_tokens=True)


# Example usage
response = chat("How can I return my order?")
print(response)
