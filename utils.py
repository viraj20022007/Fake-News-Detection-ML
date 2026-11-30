"""
utils.py
---------
This file contains all text preprocessing functions
used in the Fake News Detection project.
"""

import re
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Initialize stopwords and stemmer only once
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def clean_text(text):
    """
    Clean a news article before giving it to the ML model.
    """

    # Handle missing values
    if text is None:
        return ""

    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenization
    words = text.split()

    # Remove stopwords and stem words
    cleaned_words = []

    for word in words:

        if word not in stop_words:

            cleaned_words.append(
                stemmer.stem(word)
            )

    # Join words
    return " ".join(cleaned_words)