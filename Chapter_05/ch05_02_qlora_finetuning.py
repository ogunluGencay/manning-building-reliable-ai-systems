"""
Chapter 5 - Listing 5.2: QLoRA Fine-Tuning with LLaMA-2
========================================================
Fine-tune LLaMA-2-7B for customer support using QLoRA (4-bit quantization + LoRA).

Requirements:
    pip install transformers peft accelerate datasets bitsandbytes trl torch

Hardware:
    Requires a GPU with at least 24 GB VRAM (e.g., RTX 3090, RTX 4090, A100).
    Training ~1,000 examples takes approximately 15-30 minutes on consumer hardware.
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from trl import SFTTrainer


# =============================================================================
# Step 1: Load and prepare the dataset
# =============================================================================

# Load Bitext customer support dataset (subset for fast training)
dataset = load_dataset(
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    split="train[:1000]"
)
dataset = dataset.map(
    lambda x: {"instruction": x["instruction"], "response": x["response"]}
)

print(f"Training examples: {len(dataset)}")
print(f"Sample:\n  Instruction: {dataset[0]['instruction'][:80]}...")
print(f"  Response:    {dataset[0]['response'][:80]}...")


# =============================================================================
# Step 2: Configure 4-bit quantization and load the base model
# =============================================================================
# IMPORTANT: Always fine-tune starting from a full-precision or half-precision
# base model. QLoRA loads with quantization for memory efficiency during
# training, but the original weights remain unquantized. Never fine-tune a
# model that was pre-quantized and saved in that format—this compounds
# quantization errors and produces inferior results.

base_model = "NousResearch/Llama-2-7b-chat-hf"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                     # Store weights in 4-bit (~75% memory savings)
    bnb_4bit_quant_type="nf4",             # Normal-float 4-bit (better precision near zero)
    bnb_4bit_compute_dtype=torch.float16,  # Compute in float16 for stability
)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=bnb_config,
    device_map="auto",                     # Distribute layers across available GPUs
)
model = prepare_model_for_kbit_training(model)  # Enable gradient checkpointing for 4-bit

tokenizer = AutoTokenizer.from_pretrained(base_model)
tokenizer.pad_token = tokenizer.eos_token  # LLaMA doesn't have a pad token by default


# =============================================================================
# Step 3: Configure LoRA adapters
# =============================================================================

peft_config = LoraConfig(
    r=8,                                    # Rank dimension (4-8 for efficiency, 16-32 for max quality)
    lora_alpha=16,                          # Scaling factor (effective scale = alpha/r = 2.0)
    target_modules=["q_proj", "v_proj"],    # Attention layers to adapt
    lora_dropout=0.1,                       # Dropout for regularization (prevents overfitting)
    bias="none",                            # Don't train bias terms (most efficient setting)
    task_type="CAUSAL_LM",                  # Autoregressive language modeling
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()  # Shows ~0.1% of total parameters are trainable


# =============================================================================
# Step 4: Set up training configuration
# =============================================================================

training_args = TrainingArguments(
    per_device_train_batch_size=1,          # Small batch to fit in GPU memory
    gradient_accumulation_steps=4,          # Effective batch size = 1 * 4 = 4
    num_train_epochs=1,                     # 1 epoch is often sufficient with LoRA
    learning_rate=2e-4,                     # Higher than full fine-tuning (fewer params to update)
    fp16=True,                              # Half-precision training for speed
    logging_steps=10,                       # Log metrics every 10 steps
    output_dir="./finetuned-llama2-bitext",
    save_strategy="no",                     # Don't save intermediate checkpoints
)


# =============================================================================
# Step 5: Format data for LLaMA-2's chat template
# =============================================================================

def formatting_func(example):
    """Format each example using LLaMA-2's instruction template.

    <s>         - beginning of sequence
    [INST]      - start of instruction (user query)
    [/INST]     - end of instruction; model response follows
    </s>        - end of sequence
    """
    return f"<s>[INST] {example['instruction']} [/INST] {example['response']}</s>"


# =============================================================================
# Step 6: Launch fine-tuning
# =============================================================================

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    formatting_func=formatting_func,
    args=training_args,
    peft_config=peft_config,
)
trainer.train()


# =============================================================================
# Step 7: Test the fine-tuned model
# =============================================================================

def chat(instruction):
    """Generate a response from the fine-tuned model."""
    prompt = f"<s>[INST] {instruction} [/INST]"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    output = model.generate(**inputs, max_new_tokens=100)
    return tokenizer.decode(output[0], skip_special_tokens=True)


test_prompts = [
    "How can I return my order {{Order Number}}?",
    "I want to update my shipping address.",
    "Can I get a refund for my last purchase?",
    "Where is my order?",
    "How do I download the invoice?",
]

for prompt in test_prompts:
    print(f"\nCustomer: {prompt}")
    print(f"Bot: {chat(prompt)}")


# =============================================================================
# Step 8: Save the fine-tuned adapters for deployment
# =============================================================================

model.save_pretrained("customer-support-assistant")
tokenizer.save_pretrained("customer-support-assistant")
print("Model saved to ./customer-support-assistant/")
