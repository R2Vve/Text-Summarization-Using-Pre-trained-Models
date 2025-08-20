import argparse
import os
import torch
from transformers import (
    BartForConditionalGeneration, BartTokenizer,
    Trainer, TrainingArguments,
    DataCollatorForSeq2Seq
)
from datasets import load_dataset
from utils.data_processor import DataProcessor

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Fine-tune a pre-trained summarization model")
    
    parser.add_argument("--model", type=str, default="facebook/bart-large-cnn",
                        help="Pre-trained model to fine-tune")
    
    parser.add_argument("--output_dir", type=str, default="./models/fine-tuned",
                        help="Directory to save the fine-tuned model")
    
    parser.add_argument("--train_sample_size", type=int, default=1000,
                        help="Number of training samples to use (set lower for testing)")
    
    parser.add_argument("--val_sample_size", type=int, default=100,
                        help="Number of validation samples to use")
    
    parser.add_argument("--max_input_length", type=int, default=1024,
                        help="Maximum input sequence length")
    
    parser.add_argument("--max_output_length", type=int, default=128,
                        help="Maximum output sequence length")
    
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Training batch size")
    
    parser.add_argument("--learning_rate", type=float, default=3e-5,
                        help="Learning rate")
    
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    
    return parser.parse_args()

class SummarizationDataset(torch.utils.data.Dataset):
    """Dataset for summarization task."""
    
    def __init__(self, encodings, labels):
        """
        Initialize the dataset.
        
        Args:
            encodings (dict): Encoded input texts
            labels (dict): Encoded target texts
        """
        self.encodings = encodings
        self.labels = labels
    
    def __getitem__(self, idx):
        """Get dataset item at index."""
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels["input_ids"][idx]
        return item
    
    def __len__(self):
        """Get dataset length."""
        return len(self.encodings["input_ids"])

def preprocess_function(examples, tokenizer, max_input_length, max_output_length):
    """
    Preprocess function for tokenizing inputs and targets.
    
    Args:
        examples (dict): Examples from the dataset
        tokenizer: The tokenizer to use
        max_input_length (int): Maximum input sequence length
        max_output_length (int): Maximum output sequence length
        
    Returns:
        dict: Tokenized inputs and targets
    """
    inputs = [doc for doc in examples["document"]]
    model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True, padding="max_length")
    
    # Set up the tokenizer for targets
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(examples["summary"], max_length=max_output_length, truncation=True, padding="max_length")
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def main():
    # Parse arguments
    args = parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize data processor
    data_processor = DataProcessor(cache_dir="./data")
    
    # Load datasets
    train_dataset = data_processor.load_cnn_dailymail(
        split="train",
        sample_size=args.train_sample_size
    )
    
    val_dataset = data_processor.load_cnn_dailymail(
        split="validation",
        sample_size=args.val_sample_size
    )
    
    # Preprocess datasets
    train_df = data_processor.preprocess_for_bart(
        train_dataset,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length
    )
    
    val_df = data_processor.preprocess_for_bart(
        val_dataset,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length
    )
    
    # Load model and tokenizer
    print(f"Loading model: {args.model}")
    tokenizer = BartTokenizer.from_pretrained(args.model)
    model = BartForConditionalGeneration.from_pretrained(args.model)
    
    # Create datasets
    train_encodings = tokenizer(train_df["document"].tolist(), 
                               truncation=True, 
                               padding="max_length",
                               max_length=args.max_input_length, 
                               return_tensors="pt")
    
    train_labels = tokenizer(train_df["summary"].tolist(),
                            truncation=True,
                            padding="max_length", 
                            max_length=args.max_output_length,
                            return_tensors="pt")
    
    val_encodings = tokenizer(val_df["document"].tolist(),
                             truncation=True,
                             padding="max_length", 
                             max_length=args.max_input_length,
                             return_tensors="pt")
    
    val_labels = tokenizer(val_df["summary"].tolist(),
                          truncation=True, 
                          padding="max_length",
                          max_length=args.max_output_length, 
                          return_tensors="pt")
    
    train_dataset = SummarizationDataset(train_encodings, train_labels)
    val_dataset = SummarizationDataset(val_encodings, val_labels)
    
    # Set up training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        weight_decay=0.01,
        learning_rate=args.learning_rate,
        save_total_limit=1,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        logging_dir=f"{args.output_dir}/logs",
        logging_strategy="epoch",
        report_to="none",  # Disable wandb, tensorboard, etc.
    )
    
    # Create data collator
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator
    )
    
    # Train the model
    print("\nStarting fine-tuning...")
    trainer.train()
    
    # Save the model
    print(f"\nSaving fine-tuned model to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Fine-tuning complete!")

if __name__ == "__main__":
    main()
