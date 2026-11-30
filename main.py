"""
main.py
Entry point of the Fake News Detection Project
"""

from train import train_model

if __name__ == "__main__":

    print("=" * 60)
    print("      FAKE NEWS DETECTION SYSTEM")
    print("=" * 60)

    train_model()

    print("\nProject completed successfully!")