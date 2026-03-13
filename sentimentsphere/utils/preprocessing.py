import re
from typing import List


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HASHTAG_PATTERN = re.compile(r"#\w+")
SPECIAL_CHARS_PATTERN = re.compile(r"[^a-zA-Z0-9\s']")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize user input before inference."""
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    cleaned = text.strip()
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = HASHTAG_PATTERN.sub(" ", cleaned)
    cleaned = SPECIAL_CHARS_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned)
    return cleaned.strip()


def tokens_for_wordcloud(text: str) -> List[str]:
    cleaned = clean_text(text).lower()
    return [token for token in cleaned.split() if len(token) > 2]
