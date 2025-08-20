from utils.data_processor import DataProcessor
import os

def main():
    # Make sure the data directory exists
    os.makedirs("./data", exist_ok=True)
    
    # Initialize data processor
    data_processor = DataProcessor(cache_dir="./data")
    
    # Load a very small sample of the dataset (just 2 examples)
    dataset = data_processor.load_cnn_dailymail(split="test", sample_size=2)
    
    # Preprocess the dataset
    df = data_processor.preprocess_for_bart(dataset, max_input_length=512, max_output_length=128)
    
    # Print the sample
    print("\nExample document:")
    print("-" * 50)
    print(df['document'].iloc[0][:200] + "...")
    
    print("\nExample summary:")
    print("-" * 50)
    print(df['summary'].iloc[0])

if __name__ == "__main__":
    main()
