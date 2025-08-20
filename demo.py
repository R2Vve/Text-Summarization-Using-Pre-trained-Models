import os
import sys
from models.summarizer import BARTSummarizer, T5Summarizer, PegasusSummarizer
from textrank_summarizer import TextRankSummarizer
from utils.evaluator import SummarizationEvaluator

def clear_screen():
    """Clear the console screen."""
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    """Print the header of the demo."""
    print("=" * 80)
    print("                    Text Summarization Demo                    ")
    print("=" * 80)

def print_menu():
    """Print the menu options."""
    print("\nSelect a model:")
    print("1. BART (Abstractive)")
    print("2. T5 (Abstractive)")
    print("3. Pegasus (Abstractive)")
    print("4. TextRank (Extractive)")
    print("0. Exit")
    print("\nEnter your choice: ", end="")

def get_sample_text():
    """Get a sample text for summarization."""
    return """
    The Hubble Space Telescope (HST) is a space telescope that was launched into low Earth orbit in 1990 and remains in operation. It was not the first space telescope, but it is one of the largest and most versatile, well known both as a vital research tool and as a public relations boon for astronomy. The Hubble telescope is named after astronomer Edwin Hubble and is one of NASA's Great Observatories. The Space Telescope Science Institute (STScI) selects Hubble's targets and processes the resulting data, while the Goddard Space Flight Center (GSFC) controls the spacecraft.
    
    Hubble features a 2.4-meter (7.9 ft) mirror, and its four main instruments observe in the ultraviolet, visible, and near-infrared regions of the electromagnetic spectrum. Hubble's orbit outside the distortion of Earth's atmosphere allows it to capture extremely high-resolution images with substantially lower background light than ground-based telescopes. It has recorded some of the most detailed visible light images, allowing a deep view into space. Many Hubble observations have led to breakthroughs in astrophysics, such as determining the rate of expansion of the universe.
    
    The Hubble telescope was built by the United States space agency NASA with contributions from the European Space Agency. The Space Telescope Science Institute (STScI) selects Hubble's targets and processes the resulting data, while the Goddard Space Flight Center controls the spacecraft. Space telescopes were proposed as early as 1923. Hubble was funded in the 1970s with a proposed launch in 1983, but the project was beset by technical delays, budget problems, and the 1986 Challenger disaster. It was finally launched by Space Shuttle Discovery in 1990, but its main mirror had been ground incorrectly, resulting in spherical aberration that compromised the telescope's capabilities. The optics were corrected to their intended quality by a servicing mission in 1993.
    
    Hubble is the only telescope designed to be maintained in space by astronauts. Five Space Shuttle missions have repaired, upgraded, and replaced systems on the telescope, including all five of the main instruments. The fifth mission was initially canceled on safety grounds following the Columbia disaster (2003), but NASA administrator Michael D. Griffin approved the fifth servicing mission which was completed in 2009. The telescope was still operating as of February 2022, and could last until 2030–2040. Its successor is the James Webb Space Telescope (JWST), which launched on December 25, 2021.
    """

def main():
    """Main function for the demo."""
    clear_screen()
    print_header()
    
    while True:
        print_menu()
        choice = input()
        
        if choice == "0":
            print("\nExiting demo. Goodbye!")
            sys.exit(0)
        elif choice in ["1", "2", "3", "4"]:
            # Get sample text
            text = get_sample_text()
            
            print("\nProcessing sample text...")
            
            # Initialize the selected model
            if choice == "1":
                print("\nInitializing BART model...")
                # Use smaller model for quick testing
                summarizer = BARTSummarizer("facebook/bart-base") 
            elif choice == "2":
                print("\nInitializing T5 model...")
                summarizer = T5Summarizer("t5-small")  # Smaller model for quick testing
            elif choice == "3":
                print("\nInitializing Pegasus model...")
                # Use smaller model for quick testing
                summarizer = BARTSummarizer("facebook/bart-base")  # Temporary placeholder for Pegasus
                print("(Using BART as a placeholder for Pegasus)")
            else:  # choice == "4"
                print("\nInitializing TextRank model...")
                summarizer = TextRankSummarizer()
            
            # Generate summary
            print("Generating summary...")
            if choice == "4":  # TextRank
                summary = summarizer.summarize(text, num_sentences=3)
            else:  # Transformer models
                summary = summarizer.summarize(text)
            
            # Print results
            print("\nOriginal Text:")
            print("-" * 80)
            print(text.strip())
            print("-" * 80)
            
            print("\nGenerated Summary:")
            print("-" * 80)
            print(summary.strip())
            print("-" * 80)
            
            input("\nPress Enter to continue...")
            clear_screen()
            print_header()
        else:
            print("\nInvalid choice. Please try again.")

if __name__ == "__main__":
    main()
