import pandas as pd
import numpy as np
from datasets import load_dataset
import re
from tqdm import tqdm

class DataProcessor:
    def __init__(self, cache_dir="./data"):
        """
        Initialize the DataProcessor with a cache directory for datasets.
        
        Args:
            cache_dir (str): Directory to store downloaded datasets
        """
        self.cache_dir = cache_dir
        
    def load_cnn_dailymail(self, split="train", version="3.0.0", sample_size=None):
        """
        Load the CNN-DailyMail dataset.
        
        Args:
            split (str): Dataset split ('train', 'validation', or 'test')
            version (str): Version of the dataset
            sample_size (int, optional): Number of samples to take (for quick testing)
            
        Returns:
            dataset: HuggingFace dataset object
        """
        print(f"Loading CNN-DailyMail dataset ({split} split)...")
        dataset = load_dataset("cnn_dailymail", version, cache_dir=self.cache_dir)[split]
        
        if sample_size and sample_size < len(dataset):
            dataset = dataset.select(range(sample_size))
            
        print(f"Loaded {len(dataset)} examples")
        return dataset
    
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
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        return sentences
    
    def preprocess_for_bart(self, dataset, max_input_length=1024, max_output_length=128):
        """
        Preprocess the dataset for BART model.
        
        Args:
            dataset: HuggingFace dataset
            max_input_length (int): Maximum input sequence length
            max_output_length (int): Maximum output sequence length
            
        Returns:
            pd.DataFrame: Preprocessed dataset
        """
        print("Preprocessing dataset for BART...")
        
        documents = []
        summaries = []
        
        for item in tqdm(dataset):
            article = item['article']
            highlights = item['highlights']
            
            # Truncate the article if it's too long
            article_sents = self._simple_sentence_tokenize(article)
            truncated_article = ""
            current_length = 0
            
            for sent in article_sents:
                sent_tokens = len(sent.split())
                if current_length + sent_tokens <= max_input_length:
                    truncated_article += sent + " "
                    current_length += sent_tokens
                else:
                    break
            
            # Truncate the summary if it's too long
            summary_sents = self._simple_sentence_tokenize(highlights)
            truncated_summary = ""
            current_length = 0
            
            for sent in summary_sents:
                sent_tokens = len(sent.split())
                if current_length + sent_tokens <= max_output_length:
                    truncated_summary += sent + " "
                    current_length += sent_tokens
                else:
                    break
            
            documents.append(truncated_article.strip())
            summaries.append(truncated_summary.strip())
        
        return pd.DataFrame({
            'document': documents,
            'summary': summaries
        })
    
    def save_dataset(self, df, filename):
        """
        Save the preprocessed dataset to disk.
        
        Args:
            df (pd.DataFrame): Dataset to save
            filename (str): Filename to save as
        """
        df.to_csv(f"{self.cache_dir}/{filename}", index=False)
        print(f"Saved dataset to {self.cache_dir}/{filename}")
        
    def load_dataset_from_file(self, filename):
        """
        Load a preprocessed dataset from disk.
        
        Args:
            filename (str): Filename to load from
            
        Returns:
            pd.DataFrame: Loaded dataset
        """
        return pd.read_csv(f"{self.cache_dir}/{filename}")
