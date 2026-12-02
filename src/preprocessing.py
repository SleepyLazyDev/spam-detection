
import re


def preprocess_text(text: str) -> str:
    """
    Clean an individual SMS message.
    """
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove punctuation while preserving numbers
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_batch(texts):
    """
    Apply preprocessing to a collection of SMS messages.
    """
    return [preprocess_text(text) for text in texts]