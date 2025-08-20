import nltk
from nltk.corpus import stopwords
from nltk.cluster.util import cosine_distance
import numpy as np
import networkx as nx
from utils.data_processor import DataProcessor
import pandas as pd
from utils.evaluator import SummarizationEvaluator
import argparse

def download_nltk_resources():
    """Download required NLTK resources."""
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)

class TextRankSummarizer:
    """Text summarization using TextRank algorithm."""
    
    def __init__(self):
        """Initialize the TextRank summarizer."""
        download_nltk_resources()
        self.stop_words = stopwords.words('english')
    
    def _sentence_similarity(self, sent1, sent2):
        """
        Calculate the cosine similarity between two sentences.
        
        Args:
            sent1 (list): First sentence as a list of words
            sent2 (list): Second sentence as a list of words
            
        Returns:
            float: Similarity score
        """
        # Remove stopwords
        sent1 = [w.lower() for w in sent1 if w.lower() not in self.stop_words]
        sent2 = [w.lower() for w in sent2 if w.lower() not in self.stop_words]
        
        # If both sentences are empty, they are identical
        if len(sent1) == 0 and len(sent2) == 0:
            return 1.0
        
        # Create word sets for both sentences
        all_words = list(set(sent1 + sent2))
        
        # Create word vectors
        vector1 = [0] * len(all_words)
        vector2 = [0] * len(all_words)
        
        # Fill the vectors
        for w in sent1:
            if w in all_words:
                vector1[all_words.index(w)] += 1
        
        for w in sent2:
            if w in all_words:
                vector2[all_words.index(w)] += 1
        
        # Calculate cosine distance (1 - cosine similarity)
        distance = cosine_distance(vector1, vector2)
        
        # Return similarity (1 - distance)
        return 1 - distance
    
    def _build_similarity_matrix(self, sentences):
        """
        Build a similarity matrix for all sentences.
        
        Args:
            sentences (list): List of sentences
            
        Returns:
            numpy.ndarray: Similarity matrix
        """
        # Initialize similarity matrix
        similarity_matrix = np.zeros((len(sentences), len(sentences)))
        
        # Fill the similarity matrix
        for i in range(len(sentences)):
            for j in range(len(sentences)):
                if i == j:
                    continue
                similarity_matrix[i][j] = self._sentence_similarity(
                    sentences[i], sentences[j]
                )
        
        return similarity_matrix
    
    def _simple_sentence_tokenize(self, text):
        """
        Simple sentence tokenization using regex.
        
        Args:
            text (str): Text to tokenize
            
        Returns:
            list: List of sentences
        """
        # Split on periods, exclamation marks, and question marks followed by a space and uppercase letter
        # Also handles cases where the sentence ends with a quote or parenthesis
        import re
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        return sentences
        
    def summarize(self, text, num_sentences=5):
        """
        Generate a summary for the input text.
        
        Args:
            text (str): Input text to summarize
            num_sentences (int): Number of sentences in the summary
            
        Returns:
            str: Generated summary
        """
        # Split text into sentences
        sentences = self._simple_sentence_tokenize(text)
        
        # Split sentences into words
        sentence_words = [sentence.split() for sentence in sentences]
        
        # Build similarity matrix
        similarity_matrix = self._build_similarity_matrix(sentence_words)
        
        # Create graph from similarity matrix
        similarity_graph = nx.from_numpy_array(similarity_matrix)
        
        # Apply PageRank algorithm
        scores = nx.pagerank(similarity_graph)
        
        # Rank sentences by score
        ranked_sentences = sorted(
            [(scores[i], sentences[i]) for i in range(len(sentences))],
            reverse=True
        )
        
        # Get top sentences
        top_sentences = [sentence for _, sentence in ranked_sentences[:num_sentences]]
        
        # Sort sentences by their original order
        original_order = []
        for sentence in sentences:
            if sentence in top_sentences:
                original_order.append(sentence)
        
        # Join the sentences
        return " ".join(original_order)

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Extractive Summarization using TextRank")
    
    parser.add_argument("--data_split", type=str, default="test",
                        choices=["train", "validation", "test"],
                        help="Dataset split to use")
    
    parser.add_argument("--sample_size", type=int, default=50,
                        help="Number of samples to process")
    
    parser.add_argument("--num_sentences", type=int, default=3,
                        help="Number of sentences in the extractive summary")
    
    parser.add_argument("--save_results", action="store_true",
                        help="Save generated summaries and evaluation results")
    
    return parser.parse_args()

def main():
    # Parse arguments
    args = parse_args()
    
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
        max_input_length=1024,
        max_output_length=128
    )
    
    # Initialize TextRank summarizer
    summarizer = TextRankSummarizer()
    
    # Generate summaries
    print(f"Generating extractive summaries using TextRank...")
    generated_summaries = []
    
    for text in df['document'].tolist():
        summary = summarizer.summarize(text, num_sentences=args.num_sentences)
        generated_summaries.append(summary)
    
    # Create a dataframe with results
    results_df = pd.DataFrame({
        'document': df['document'],
        'reference_summary': df['summary'],
        'generated_summary': generated_summaries
    })
    
    # Print sample
    print(f"\nSample document:\n{results_df['document'].iloc[0][:500]}...\n")
    print(f"Sample reference summary:\n{results_df['reference_summary'].iloc[0]}\n")
    print(f"Sample generated summary:\n{results_df['generated_summary'].iloc[0]}\n")
    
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
        results_file = f"./data/results_textrank_{args.data_split}_{args.sample_size}.csv"
        results_df.to_csv(results_file, index=False)
        print(f"\nResults saved to {results_file}")
        
        scores_file = f"./data/scores_textrank_{args.data_split}_{args.sample_size}.csv"
        scores_df.to_csv(scores_file, index=False)
        print(f"Scores saved to {scores_file}")

if __name__ == "__main__":
    main()
