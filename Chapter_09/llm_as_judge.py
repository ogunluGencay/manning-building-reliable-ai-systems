import os
import json
import pandas as pd
from datetime import datetime
from openai import OpenAI
import ssl

# WARNING: DEVELOPMENT ONLY — Remove in production.
# Disabling SSL verification bypasses certificate checks and exposes
# traffic to man-in-the-middle attacks. Never use this in production.
os.environ['OPENAI_VERIFY_SSL_CERTS'] = 'false'
ssl._create_default_https_context = ssl._create_unverified_context

# Initialize client
client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))

class LLMEvaluator:
    def __init__(self, judge_model="gpt-5.4-mini"):
        """Initialize the evaluator with a judge model."""
        self.judge_model = judge_model
        self.evaluation_results = []
        
    def evaluate_response(self, query, response, reference=None, criteria=None):
        """
        Evaluate an LLM response using another LLM as a judge.
        
        Args:
            query: The original user query
            response: The LLM response to evaluate
            reference: Optional reference answer to compare against
            criteria: Optional list of evaluation criteria
        """
        if criteria is None:
            criteria = [
                "Accuracy",
                "Completeness",
                "Helpfulness",
                "Relevance",
                "Clarity"
            ]
            
        # Construct the evaluation prompt
        eval_prompt = f"You are an objective evaluator of AI assistant responses. Please evaluate the following response to a user query.\n\n"
        eval_prompt += f"User Query: {query}\n\n"
        eval_prompt += f"AI Response: {response}\n\n"
        
        if reference:
            eval_prompt += f"Reference Answer: {reference}\n\n"
            
        eval_prompt += "Please evaluate the response on the following criteria:\n"
        for criterion in criteria:
            eval_prompt += f"- {criterion}\n"
            
        eval_prompt += "\nProvide a score from 1-10 for each criterion, where 1 is the worst and 10 is the best."
        eval_prompt += "\nAlso provide a brief explanation for each score and an overall assessment."
        
        # Create the function for structured output
        tools = [{
            "type": "function",
            "function": {
                "name": "evaluate_response",
                "description": "Evaluate an AI assistant's response",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "scores": {
                            "type": "object",
                            "properties": {criterion: {"type": "number", "description": f"Score for {criterion} (1-10)"} for criterion in criteria},
                            "required": criteria
                        },
                        "explanations": {
                            "type": "object",
                            "properties": {criterion: {"type": "string", "description": f"Explanation for {criterion} score"} for criterion in criteria},
                            "required": criteria
                        },
                        "overall_assessment": {
                            "type": "string",
                            "description": "Overall assessment of the response quality"
                        }
                    },
                    "required": ["scores", "explanations", "overall_assessment"]
                }
            }
        }]
        
        try:
            # Call the judge model
            evaluation = client.chat.completions.create(
                model=self.judge_model,
                messages=[{"role": "user", "content": eval_prompt}],
                tools=tools,
                tool_choice={"type": "function", "function": {"name": "evaluate_response"}}
            )
            
            # Extract the evaluation results
            judge_response = evaluation.choices[0].message.content or ""
            
            # Extract structured data if function calling was used
            if evaluation.choices[0].message.tool_calls:
                tool_call = evaluation.choices[0].message.tool_calls[0]
                function_args = json.loads(tool_call.function.arguments)
                scores = function_args.get("scores", {})
                explanations = function_args.get("explanations", {})
                overall = function_args.get("overall_assessment", "")
                
                # Calculate average score
                avg_score = sum(scores.values()) / len(scores) if scores else 0
                
                # Store the results
                result = {
                    "query": query,
                    "response": response,
                    "reference": reference,
                    "judge_response": judge_response,
                    "scores": scores,
                    "explanations": explanations,
                    "overall_assessment": overall,
                    "average_score": avg_score,
                    "timestamp": datetime.now().isoformat()
                }
            else:
                # If function calling wasn't used, store the raw response
                result = {
                    "query": query,
                    "response": response,
                    "reference": reference,
                    "judge_response": judge_response,
                    "timestamp": datetime.now().isoformat()
                }
                
            self.evaluation_results.append(result)
            return result
            
        except Exception as e:
            print(f"Error during evaluation: {e}")
            return {"error": str(e)}
    
    def save_results(self, filename="evaluation_results.csv"):
        """Save evaluation results to a CSV file."""
        if not self.evaluation_results:
            print("No evaluation results to save.")
            return
            
        # Extract data for CSV
        rows = []
        for result in self.evaluation_results:
            row = {
                "query": result["query"],
                "response": result["response"],
                "timestamp": result["timestamp"]
            }
            
            # Add scores if available
            if "scores" in result:
                for criterion, score in result["scores"].items():
                    row[f"score_{criterion}"] = score
                row["average_score"] = result["average_score"]
                
            rows.append(row)
            
        # Create DataFrame and save to CSV
        df = pd.DataFrame(rows)
        df.to_csv(filename, index=False)
        print(f"Evaluation results saved to {filename}")

    def evaluate_batch(self, evaluation_data):
        """
        Evaluate a batch of responses.
        
        Args:
            evaluation_data: List of dictionaries, each containing 'query', 'response', 
                            and optionally 'reference' and 'criteria'
        
        Returns:
            List of evaluation results
        """
        results = []
        for item in evaluation_data:
            result = self.evaluate_response(
                query=item["query"],
                response=item["response"],
                reference=item.get("reference"),
                criteria=item.get("criteria")
            )
            results.append(result)
        
        return results

def main():
    # Initialize the evaluator
    evaluator = LLMEvaluator(judge_model="gpt-5.4-mini")
    
    # Example data to evaluate
    evaluation_data = [
        {
            "query": "What is machine learning?",
            "response": "Machine learning is a subset of artificial intelligence that enables computers to learn from data and improve their performance on specific tasks without being explicitly programmed. It involves algorithms that can analyze data, identify patterns, and make predictions or decisions.",
            "reference": "Machine learning is a field of artificial intelligence that uses statistical techniques to give computer systems the ability to 'learn' from data, without being explicitly programmed."
        },
        {
            "query": "How do I reset my password?",
            "response": "To reset your password, click on the 'Forgot Password' link on the login page, enter your email address, and follow the instructions sent to your email.",
            "criteria": ["Clarity", "Completeness", "Helpfulness"]
        },
        {
            "query": "What is the capital of France?",
            "response": "The capital of France is Berlin.",
            "reference": "The capital of France is Paris."
        }
    ]
    
    # Evaluate the batch
    results = evaluator.evaluate_batch(evaluation_data)
    
    # Print results
    print("\nEvaluation Results:")
    for i, result in enumerate(evaluator.evaluation_results):
        print(f"\n--- Example {i+1} ---")
        print(f"Query: {result['query']}")
        print(f"Response: {result['response'][:100]}...")
        if result.get('reference'):
            print(f"Reference: {result['reference'][:100]}...")
        
        print("\nJudge's Evaluation:")
        if 'judge_response' in result and result['judge_response']:
            print(result['judge_response'])
        
        if 'scores' in result:
            print("\nScores:")
            for criterion, score in result['scores'].items():
                print(f"  {criterion}: {score}")
            
            if 'average_score' in result:
                print(f"\nAverage Score: {result['average_score']:.2f}")
    
    # Save results
    evaluator.save_results()

if __name__ == "__main__":
    main() 