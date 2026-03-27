"""
Text Cleaning Module for Customer Support Tickets.

Handles all text preprocessing:
- @mention removal
- URL removal
- Emoji removal
- Hashtag removal
- Whitespace normalization
- Short/noisy tweet filtering
"""

import re
import unicodedata


# ─── Regex patterns (compiled once for performance) ────────────────────────────
MENTION_PATTERN = re.compile(r"@\w+")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HASHTAG_PATTERN = re.compile(r"#\w+")
SPECIAL_CHARS_PATTERN = re.compile(r"[^\w\s!?.,;:'\"-]")
WHITESPACE_PATTERN = re.compile(r"\s+")
REPEATED_PUNCT_PATTERN = re.compile(r"([!?.]){2,}")

# Minimum character length after cleaning (filters ultra-short/noisy tweets)
MIN_CLEAN_LENGTH = 15


def remove_emojis(text: str) -> str:
    """Remove emoji characters using Unicode categories."""
    return "".join(
        char for char in text
        if unicodedata.category(char) not in ("So", "Sk", "Sc")
        # So = Other Symbol (most emojis), Sk = Modifier Symbol, Sc = Currency Symbol
        # We keep currency symbols actually, let's be more precise
    )


def remove_emoji_ranges(text: str) -> str:
    """Remove emojis using explicit Unicode ranges — more reliable than category-based."""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # Emoticons
        "\U0001F300-\U0001F5FF"  # Misc Symbols & Pictographs
        "\U0001F680-\U0001F6FF"  # Transport & Map
        "\U0001F1E0-\U0001F1FF"  # Flags
        "\U00002702-\U000027B0"  # Dingbats
        "\U000024C2-\U0001F251"  # Enclosed characters
        "\U0001F900-\U0001F9FF"  # Supplemental Symbols
        "\U0001FA00-\U0001FA6F"  # Chess Symbols
        "\U0001FA70-\U0001FAFF"  # Symbols Extended-A
        "\U00002702-\U000027B0"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub("", text)


def clean_text(text: str) -> str:
    """
    Full cleaning pipeline for a single tweet/ticket.

    Order matters:
    1. Remove @mentions first (they contain useful signal for filtering, not content)
    2. Remove URLs (noise)
    3. Remove emojis (can't be embedded meaningfully)
    4. Remove hashtag symbols but keep the word
    5. Normalize repeated punctuation (!!!! → !)
    6. Collapse whitespace
    7. Strip and lowercase

    Args:
        text: Raw tweet text

    Returns:
        Cleaned text string
    """
    if not isinstance(text, str):
        return ""

    # 1. Remove @mentions
    text = MENTION_PATTERN.sub("", text)

    # 2. Remove URLs
    text = URL_PATTERN.sub("", text)

    # 3. Remove emojis
    text = remove_emoji_ranges(text)

    # 4. Remove hashtag symbol but keep the text (e.g. #refund → refund)
    text = text.replace("#", "")

    # 5. Remove remaining special characters (keep basic punctuation)
    text = SPECIAL_CHARS_PATTERN.sub("", text)

    # 6. Normalize repeated punctuation (!!!! → !)
    text = REPEATED_PUNCT_PATTERN.sub(r"\1", text)

    # 7. Collapse whitespace and strip
    text = WHITESPACE_PATTERN.sub(" ", text).strip()

    # 8. Lowercase
    text = text.lower()

    return text


def is_valid_ticket(text: str) -> bool:
    """
    Check if cleaned text is worth keeping.

    Filters out:
    - Too short (< 15 chars after cleaning)
    - Only punctuation/numbers
    - Empty strings
    """
    if not text or len(text) < MIN_CLEAN_LENGTH:
        return False

    # Must contain at least some alphabetic characters
    alpha_count = sum(1 for c in text if c.isalpha())
    if alpha_count < 5:
        return False

    return True


# ─── Convenience function for batch processing ────────────────────────────────

def clean_and_filter(texts: list[str]) -> list[tuple[int, str]]:
    """
    Clean and filter a list of texts. Returns (original_index, cleaned_text) pairs.

    This preserves the mapping back to the original dataframe.
    """
    results = []
    for i, text in enumerate(texts):
        cleaned = clean_text(text)
        if is_valid_ticket(cleaned):
            results.append((i, cleaned))
    return results


if __name__ == "__main__":
    # Quick sanity check
    samples = [
        "@AmazonHelp I ordered a laptop 3 days ago and it still hasn't shipped! Order #12345 https://t.co/abc123",
        "@AmazonHelp hi",
        "@AmazonHelp 😡😡😡 Why is my package STILL not here?!?! I paid for express shipping!!!",
        "RT @someone just random noise 123",
        "@AmazonHelp I need a refund for my broken headphones. This is the 3rd time I'm contacting you about this issue.",
    ]

    print("=== Text Cleaning Demo ===\n")
    for raw in samples:
        cleaned = clean_text(raw)
        valid = is_valid_ticket(cleaned)
        print(f"RAW:     {raw}")
        print(f"CLEAN:   {cleaned}")
        print(f"VALID:   {valid}")
        print(f"LENGTH:  {len(cleaned)}")
        print("-" * 80)
