"""
Chapter 9: ROUGE Score Evaluation
Updated for 2026 with modern evaluation practices

REQUIRED INSTALLATION:
pip install rouge-score
"""

from rouge_score import rouge_scorer
import numpy as np

def calculate_rouge(reference, candidate):
    """Calculate ROUGE scores between reference and candidate"""
    
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, candidate)
    
    print("ROUGE Scores:")
    print(f"  ROUGE-1: {scores['rouge1'].fmeasure:.4f}")
    print(f"  ROUGE-2: {scores['rouge2'].fmeasure:.4f}")
    print(f"  ROUGE-L: {scores['rougeL'].fmeasure:.4f}")
    
    return scores

def evaluate_multiple_candidates(reference, candidates):
    """Evaluate multiple candidate answers against reference"""
    
    print("="*80)
    print("Evaluating Multiple Candidates")
    print("="*80)
    print()
    
    print(f"Reference: {reference}")
    print()
    
    results = []
    for i, candidate in enumerate(candidates, 1):
        print(f"Candidate {i}: {candidate}")
        scores = calculate_rouge(reference, candidate)
        results.append({
            'candidate': candidate,
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        })
        print()
    
    # Find best candidate
    best_idx = np.argmax([r['rouge1'] for r in results])
    print(f"✅ Best candidate: #{best_idx + 1}")
    print(f"   ROUGE-1: {results[best_idx]['rouge1']:.4f}")
    
    return results

if __name__ == "__main__":
    print("="*80)
    print("Chapter 9: ROUGE Score Evaluation")
    print("="*80)
    print()
    
    # Example 1: Single comparison
    print("Example 1: Single Comparison")
    print("-" * 80)
    
    reference = "The quick brown fox jumps over the lazy dog"
    candidate = "A fast brown fox leaps over a sleepy dog"
    
    calculate_rouge(reference, candidate)
    
    # Example 2: Multiple candidates
    print("\n" + "="*80)
    print("Example 2: Multiple Candidates")
    print("-" * 80)
    print()
    
    reference_summary = "Paris is the capital of France. It is known for the Eiffel Tower."
    
    candidates = [
        "Paris is France's capital.",
        "The capital of France is Paris, famous for the Eiffel Tower.",
        "Paris, the capital city of France, features the iconic Eiffel Tower.",
    ]
    
    results = evaluate_multiple_candidates(reference_summary, candidates)
    
    print("="*80)
    print("✅ Evaluation Complete!")
    print("="*80)
