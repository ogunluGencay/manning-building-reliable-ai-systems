"""
Chapter 3 - Listing 3.3: RAG Evaluation with RAGAS
Demonstrates using the RAGAS framework to evaluate a RAG system
on metrics like faithfulness, relevancy, and precision.

Requirements:
    pip install ragas datasets langchain-openai openai

Setup:
    export OPENAI_API_KEY='your-api-key-here'
    (RAGAS uses OpenAI for its evaluator LLM by default)
"""
from datasets import load_dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# --- Load a sample evaluation dataset --------------------------------
amnesty_qa = load_dataset("explodinggradients/amnesty_qa", "english_v2")

print(f"Evaluation set size: {len(amnesty_qa['eval'])}")
print(f"Sample question: {amnesty_qa['eval'][0]['question']}")

# --- Run RAGAS evaluation --------------------------------------------
# Each metric scores 0–1 where 1 is best:
#   context_precision: Is the retrieved context relevant (no noise)?
#   faithfulness:      Does the answer stick to the retrieved context?
#   answer_relevancy:  Does the answer address the question?
#   context_recall:    Was all needed info retrieved?
results = evaluate(
    amnesty_qa["eval"],
    metrics=[context_precision, faithfulness, answer_relevancy, context_recall],
    llm=ChatOpenAI(model="gpt-5.4-mini"),
    embeddings=OpenAIEmbeddings(),
    column_map={
        "user_input": "question",
        "response": "answer",
        "retrieved_contexts": "contexts",
        "reference": "ground_truth",
    },
)

print("\n--- RAGAS Evaluation Results ---")
print(results)
