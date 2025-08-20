import nltk

def download_nltk_resources():
    """Download all required NLTK resources."""
    print("Downloading NLTK resources...")
    nltk.download('punkt')
    print("Done downloading NLTK resources.")

if __name__ == "__main__":
    download_nltk_resources()
