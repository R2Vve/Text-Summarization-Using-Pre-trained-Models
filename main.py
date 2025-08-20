import argparse
import os
import pandas as pd
import torch
from utils.data_processor import DataProcessor
from models.summarizer import BARTSummarizer, T5Summarizer, PegasusSummarizer
from utils.evaluator import SummarizationEvaluator

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Text Summarization using Pre-trained Models")
    
    parser.add_argument("--model", type=str, default="facebook/bart-large-cnn",
                        help="Pre-trained model to use for summarization (e.g., facebook/bart-large-cnn, facebook/bart-base, t5-base, google/pegasus-cnn_dailymail)")
    
    parser.add_argument("--data_split", type=str, default="test",
                        choices=["train", "validation", "test"],
                        help="Dataset split to use")
    
    parser.add_argument("--sample_size", type=int, default=50,
                        help="Number of samples to process (set lower for testing)")
    
    parser.add_argument("--max_input_length", type=int, default=1024,
                        help="Maximum input sequence length")
    
    parser.add_argument("--max_output_length", type=int, default=128,
                        help="Maximum output sequence length")
    
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for generating summaries")
    
    parser.add_argument("--save_results", action="store_true",
                        help="Save generated summaries and evaluation results")
    
    return parser.parse_args()

def get_summarizer(model_name):
    """
    Get the appropriate summarizer based on model name.
    
    Args:
        model_name (str): Pre-trained model name
        
    Returns:
        SummarizationModel: Summarizer instance
    """
    if "bart" in model_name.lower():
        return BARTSummarizer(model_name)
    elif "t5" in model_name.lower():
        return T5Summarizer(model_name)
    elif "pegasus" in model_name.lower():
        return PegasusSummarizer(model_name)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

def main():
    # Parse arguments
    args = parse_args()
    
    # Create data directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    
    # Initialize data processor
    data_processor = DataProcessor(cache_dir="./data")
    
    # Load dataset
    dataset = data_processor.load_cnn_dailymail(
        split=args.data_split,
        sample_size=args.sample_size
    )
    
    # Preprocess dataset
    df = data_processor.preprocess_for_bart(
        dataset,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length
    )
    
    print(f"\nSample document:\n{df['document'].iloc[0][:500]}...\n")
    print(f"Sample reference summary:\n{df['summary'].iloc[0]}\n")
    
    # Initialize summarizer
    summarizer = get_summarizer(args.model)
    
    # Generate summaries
    print(f"\nGenerating summaries using {args.model}...")
    generated_summaries = summarizer.batch_summarize(
        df['document'].tolist(),
        batch_size=args.batch_size,
        max_length=args.max_output_length,
        min_length=args.max_output_length // 4
    )
    
    # Create a dataframe with results
    results_df = pd.DataFrame({
        'document': df['document'],
        'reference_summary': df['summary'],
        'generated_summary': generated_summaries
    })
    
    # Sample generated summary
    print(f"\nSample generated summary:\n{results_df['generated_summary'].iloc[0]}\n")
    
    # Evaluate summaries
    evaluator = SummarizationEvaluator()
    scores_df, avg_scores = evaluator.evaluate_batch(
        results_df['reference_summary'].tolist(),
        results_df['generated_summary'].tolist()
    )
    
    # Print average scores
    evaluator.print_avg_scores(avg_scores)
    
    # Save results if requested
    if args.save_results:
        model_name_short = args.model.split('/')[-1]
        results_file = f"./data/results_{model_name_short}_{args.data_split}_{args.sample_size}.csv"
        results_df.to_csv(results_file, index=False)
        print(f"\nResults saved to {results_file}")
        
        scores_file = f"./data/scores_{model_name_short}_{args.data_split}_{args.sample_size}.csv"
        scores_df.to_csv(scores_file, index=False)
        print(f"Scores saved to {scores_file}")

if __name__ == "__main__":
    main()
