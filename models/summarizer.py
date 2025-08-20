import torch
from transformers import (
    BartForConditionalGeneration, BartTokenizer,
    T5ForConditionalGeneration, T5Tokenizer,
    PegasusForConditionalGeneration, PegasusTokenizer
)
from tqdm import tqdm

class SummarizationModel:
    """Base class for summarization models."""
    
    def __init__(self, model_name, device=None):
        """
        Initialize the summarization model.
        
        Args:
            model_name (str): Pre-trained model name
            device (str, optional): Device to run the model on ('cuda' or 'cpu')
        """
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        self._load_model()
    
    def _load_model(self):
        """Load the model and tokenizer."""
        raise NotImplementedError("Subclass must implement abstract method")
    
    def summarize(self, text, max_length=128, min_length=30, length_penalty=2.0, num_beams=4):
        """
        Generate a summary for the input text.
        
        Args:
            text (str): Input text to summarize
            max_length (int): Maximum summary length
            min_length (int): Minimum summary length
            length_penalty (float): Length penalty for beam search
            num_beams (int): Number of beams for beam search
            
        Returns:
            str: Generated summary
        """
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        
        summary_ids = self.model.generate(
            inputs["input_ids"],
            num_beams=num_beams,
            min_length=min_length,
            max_length=max_length,
            length_penalty=length_penalty
        )
        
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary
    
    def batch_summarize(self, texts, batch_size=4, **kwargs):
        """
        Generate summaries for a batch of texts.
        
        Args:
            texts (list): List of input texts to summarize
            batch_size (int): Batch size for processing
            **kwargs: Additional parameters for summarize method
            
        Returns:
            list: List of generated summaries
        """
        summaries = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating summaries"):
            batch_texts = texts[i:i+batch_size]
            batch_summaries = [self.summarize(text, **kwargs) for text in batch_texts]
            summaries.extend(batch_summaries)
        return summaries


class BARTSummarizer(SummarizationModel):
    """BART-based summarization model."""
    
    def _load_model(self):
        """Load the BART model and tokenizer."""
        print(f"Loading BART model: {self.model_name}")
        self.tokenizer = BartTokenizer.from_pretrained(self.model_name)
        self.model = BartForConditionalGeneration.from_pretrained(self.model_name).to(self.device)
        print("Model loaded successfully")


class T5Summarizer(SummarizationModel):
    """T5-based summarization model."""
    
    def _load_model(self):
        """Load the T5 model and tokenizer."""
        print(f"Loading T5 model: {self.model_name}")
        self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_name).to(self.device)
        print("Model loaded successfully")
    
    def summarize(self, text, **kwargs):
        """
        Override summarize method to add T5's required prefix.
        
        Args:
            text (str): Input text to summarize
            **kwargs: Additional parameters for the parent summarize method
            
        Returns:
            str: Generated summary
        """
        # T5 requires a "summarize: " prefix
        prefixed_text = f"summarize: {text}"
        return super().summarize(prefixed_text, **kwargs)


class PegasusSummarizer(SummarizationModel):
    """Pegasus-based summarization model."""
    
    def _load_model(self):
        """Load the Pegasus model and tokenizer."""
        print(f"Loading Pegasus model: {self.model_name}")
        self.tokenizer = PegasusTokenizer.from_pretrained(self.model_name)
        self.model = PegasusForConditionalGeneration.from_pretrained(self.model_name).to(self.device)
        print("Model loaded successfully")
