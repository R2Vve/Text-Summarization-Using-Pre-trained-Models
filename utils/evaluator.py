from rouge_score import rouge_scorer
import numpy as np
import pandas as pd

class SummarizationEvaluator:
    def __init__(self):
        """Initialize the summarization evaluator with ROUGE metrics."""
        self.scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
    def evaluate_summary(self, reference, prediction):
        """
        Evaluate a single summary using ROUGE metrics.
        
        Args:
            reference (str): Reference (ground truth) summary
            prediction (str): Model-generated summary
            
        Returns:
            dict: Dictionary containing ROUGE scores
        """
        scores = self.scorer.score(reference, prediction)
        return {
            'rouge1_precision': scores['rouge1'].precision,
            'rouge1_recall': scores['rouge1'].recall,
            'rouge1_fmeasure': scores['rouge1'].fmeasure,
            'rouge2_precision': scores['rouge2'].precision,
            'rouge2_recall': scores['rouge2'].recall,
            'rouge2_fmeasure': scores['rouge2'].fmeasure,
            'rougeL_precision': scores['rougeL'].precision,
            'rougeL_recall': scores['rougeL'].recall,
            'rougeL_fmeasure': scores['rougeL'].fmeasure,
        }
    
    def evaluate_batch(self, references, predictions):
        """
        Evaluate a batch of summaries using ROUGE metrics.
        
        Args:
            references (list): List of reference (ground truth) summaries
            predictions (list): List of model-generated summaries
            
        Returns:
            pd.DataFrame: DataFrame containing individual scores
            dict: Dictionary containing average scores
        """
        if len(references) != len(predictions):
            raise ValueError("References and predictions must have the same length")
        
        all_scores = []
        for ref, pred in zip(references, predictions):
            scores = self.evaluate_summary(ref, pred)
            all_scores.append(scores)
        
        scores_df = pd.DataFrame(all_scores)
        avg_scores = {k: np.mean(scores_df[k]) for k in scores_df.columns}
        
        return scores_df, avg_scores
    
    def print_avg_scores(self, avg_scores):
        """
        Print average scores in a formatted way.
        
        Args:
            avg_scores (dict): Dictionary of average scores
        """
        print("\n===== ROUGE Evaluation Results =====")
        metrics = ["rouge1", "rouge2", "rougeL"]
        
        for metric in metrics:
            print(f"\n{metric.upper()}:")
            print(f"  Precision: {avg_scores[f'{metric}_precision']:.4f}")
            print(f"  Recall:    {avg_scores[f'{metric}_recall']:.4f}")
            print(f"  F1-Score:  {avg_scores[f'{metric}_fmeasure']:.4f}")
        
        print("\n=====================================")
