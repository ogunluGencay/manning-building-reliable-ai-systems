"""
Chapter 9: LLM as a Judge - Automated Evaluation
Updated for 2026 with latest models
"""

from openai import OpenAI
import os

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

def llm_as_judge(question, answer, criteria="accuracy"):
    """Use LLM to evaluate answer quality"""
    
    evaluation_prompt = f"""You are an expert evaluator. Rate the following answer on a scale of 1-10 based on {criteria}.

Question: {question}

Answer: {answer}

Provide your evaluation in this format:
Score: [1-10]
Reasoning: [Your detailed explanation]
"""
    
    # Use gpt-5.4-mini for evaluation (best reasoning capabilities)
    response = client.chat.completions.create(
        model="gpt-5.4-mini",
        messages=[
            {"role": "system", "content": "You are an expert evaluator who provides fair, objective assessments."},
            {"role": "user", "content": evaluation_prompt}
        ],
    )
    
    evaluation = response.choices[0].message.content
    print(f"\nEvaluation ({criteria}):")
    print(evaluation)
    
    return evaluation

def compare_answers(question, answer1, answer2):
    """Compare two answers using LLM judge"""
    
    comparison_prompt = f"""Compare these two answers to the question and determine which is better.

Question: {question}

Answer A: {answer1}

Answer B: {answer2}

Provide your comparison in this format:
Better Answer: [A or B]
Reasoning: [Detailed explanation]
Confidence: [Low/Medium/High]
"""
    
    response = client.chat.completions.create(
        model="gpt-5.4-mini",
        messages=[
            {"role": "system", "content": "You are an expert evaluator who provides fair, objective comparisons."},
            {"role": "user", "content": comparison_prompt}
        ],
    )
    
    comparison = response.choices[0].message.content
    print("\nComparison Result:")
    print(comparison)
    
    return comparison

if __name__ == "__main__":
    print("="*80)
    print("Chapter 9: LLM as a Judge")
    print("Using gpt-5.4-mini for evaluation")
    print("="*80)
    print()
    
    # Example 1: Single answer evaluation
    question = "What is the capital of France?"
    answer = "The capital of France is Paris, which is also its largest city."
    
    print("Example 1: Single Answer Evaluation")
    print("-" * 80)
    llm_as_judge(question, answer, criteria="accuracy")
    
    # Example 2: Compare two answers
    print("\n" + "="*80)
    print("Example 2: Comparing Two Answers")
    print("-" * 80)
    
    answer_a = "Paris."
    answer_b = "The capital of France is Paris. It has been the capital since 987 AD and is known for landmarks like the Eiffel Tower."
    
    compare_answers(question, answer_a, answer_b)
    
    print("\n" + "="*80)
    print("✅ Evaluation Complete!")
    print("="*80)
