# Text Summarization Using Pre-trained Models

This project implements text summarization using various pre-trained transformer models from the Hugging Face library. The implementation focuses on abstractive summarization using encoder-decoder architectures like BART, T5, and Pegasus.

## Project Structure

```
.
├── data/                   # Directory for storing datasets and results
├── models/                 # Directory for storing models
├── utils/
│   ├── data_processor.py   # Data loading and preprocessing
│   └── evaluator.py        # Evaluation metrics (ROUGE)
├── models/
│   └── summarizer.py       # Summarization model implementations
├── main.py                 # Main script for running summarization
├── finetune.py             # Script for fine-tuning models (bonus task)
└── README.md               # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/R2Vve/Text-Summarization-Using-Pre-trained-Models.git
cd Text-Summarization-Using-Pre-trained-Models
```

2. Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

### Running Text Summarization

```bash
python main.py --model facebook/bart-large-cnn --data_split test --sample_size 50 --save_results
```

Options:
- `--model`: Pre-trained model to use (choices: "facebook/bart-large-cnn", "t5-base", "google/pegasus-cnn_dailymail")
- `--data_split`: Dataset split to use (choices: "train", "validation", "test")
- `--sample_size`: Number of samples to process
- `--max_input_length`: Maximum input sequence length
- `--max_output_length`: Maximum output sequence length
- `--batch_size`: Batch size for generating summaries
- `--save_results`: Flag to save generated summaries and evaluation results

### Fine-tuning a Pre-trained Model (Bonus Task)

```bash
python finetune.py --model facebook/bart-large-cnn --train_sample_size 1000 --val_sample_size 100 --epochs 3
```

Options:
- `--model`: Pre-trained model to fine-tune
- `--output_dir`: Directory to save the fine-tuned model
- `--train_sample_size`: Number of training samples to use
- `--val_sample_size`: Number of validation samples to use
- `--max_input_length`: Maximum input sequence length
- `--max_output_length`: Maximum output sequence length
- `--batch_size`: Training batch size
- `--learning_rate`: Learning rate
- `--epochs`: Number of training epochs

## Evaluation

The project uses ROUGE metrics to evaluate the quality of the generated summaries:
- ROUGE-1: Unigram overlap
- ROUGE-2: Bigram overlap
- ROUGE-L: Longest common subsequence

## Dataset

The project uses the CNN-DailyMail dataset, a popular dataset for text summarization containing news articles and their human-written highlights.

## Models

- **BART (facebook/bart-large-cnn)**: Pre-trained on a large corpus and fine-tuned specifically for summarization on the CNN-DailyMail dataset.
- **T5 (t5-base)**: A versatile text-to-text transformer model that can perform various NLP tasks including summarization.
- **Pegasus (google/pegasus-cnn_dailymail)**: A model specifically designed for abstractive summarization with a novel pre-training objective.

## Bonus Tasks

1. **Fine-tuning on Custom Dataset**: The `finetune.py` script allows you to fine-tune any of the pre-trained models on a custom dataset.
2. **Extractive Summarization**: While not implemented directly, you can explore extractive summarization using libraries like TextRank or Gensim.
