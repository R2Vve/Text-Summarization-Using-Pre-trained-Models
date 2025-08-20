from textrank_summarizer import TextRankSummarizer, download_nltk_resources

def main():
    # Download required NLTK resources
    download_nltk_resources()
    
    # Sample text for summarization
    sample_text = """
    The Hubble Space Telescope (HST) is a space telescope that was launched into low Earth orbit in 1990 and remains in operation. It was not the first space telescope, but it is one of the largest and most versatile, well known both as a vital research tool and as a public relations boon for astronomy. The Hubble telescope is named after astronomer Edwin Hubble and is one of NASA's Great Observatories. The Space Telescope Science Institute (STScI) selects Hubble's targets and processes the resulting data, while the Goddard Space Flight Center (GSFC) controls the spacecraft.
    
    Hubble features a 2.4-meter (7.9 ft) mirror, and its four main instruments observe in the ultraviolet, visible, and near-infrared regions of the electromagnetic spectrum. Hubble's orbit outside the distortion of Earth's atmosphere allows it to capture extremely high-resolution images with substantially lower background light than ground-based telescopes. It has recorded some of the most detailed visible light images, allowing a deep view into space. Many Hubble observations have led to breakthroughs in astrophysics, such as determining the rate of expansion of the universe.
    """
    
    print("Initializing TextRank summarizer...")
    summarizer = TextRankSummarizer()
    
    print("Generating summary...")
    summary = summarizer.summarize(sample_text, num_sentences=2)
    
    print("\nOriginal Text:")
    print("-" * 50)
    print(sample_text.strip())
    
    print("\nGenerated Summary (TextRank):")
    print("-" * 50)
    print(summary)

if __name__ == "__main__":
    main()
