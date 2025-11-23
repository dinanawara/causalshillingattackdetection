"""
Text cleaning utilities for review preprocessing.

Provides functions for normalization, truncation, and cleaning of review text.
"""

import re
from typing import List, Optional, Union
import unicodedata


def normalize_text(text: str) -> str:
    """
    Normalize text by removing extra whitespace and normalizing unicode.

    Args:
        text: Input text string

    Returns:
        Normalized text string
    """
    # Normalize unicode characters
    text = unicodedata.normalize("NFKD", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def remove_special_characters(text: str, keep_punctuation: bool = True) -> str:
    """
    Remove special characters from text.

    Args:
        text: Input text string
        keep_punctuation: If True, keep basic punctuation marks

    Returns:
        Text with special characters removed
    """
    if keep_punctuation:
        # Keep alphanumeric, spaces, and basic punctuation
        text = re.sub(r"[^a-zA-Z0-9\s.,!?;:()\-'\"&]", "", text)
    else:
        # Keep only alphanumeric and spaces
        text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    return text


def truncate_text(text: str, max_length: int = 512, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.

    Args:
        text: Input text string
        max_length: Maximum character length
        suffix: Suffix to append if text is truncated

    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text

    # Truncate and add suffix
    truncated = text[: max_length - len(suffix)] + suffix
    return truncated


def clean_review_text(
    text: str,
    normalize: bool = True,
    remove_special: bool = False,
    max_length: Optional[int] = None,
) -> str:
    """
    Clean review text with multiple preprocessing steps.

    Args:
        text: Input review text
        normalize: Whether to normalize text
        remove_special: Whether to remove special characters
        max_length: Maximum length for truncation (None for no truncation)

    Returns:
        Cleaned text string
    """
    if not isinstance(text, str):
        text = str(text)

    if normalize:
        text = normalize_text(text)

    if remove_special:
        text = remove_special_characters(text)

    if max_length is not None:
        text = truncate_text(text, max_length)

    return text


def clean_review_batch(
    texts: List[str],
    normalize: bool = True,
    remove_special: bool = False,
    max_length: Optional[int] = None,
) -> List[str]:
    """
    Clean a batch of review texts.

    Args:
        texts: List of review text strings
        normalize: Whether to normalize text
        remove_special: Whether to remove special characters
        max_length: Maximum length for truncation

    Returns:
        List of cleaned text strings
    """
    return [
        clean_review_text(text, normalize, remove_special, max_length)
        for text in texts
    ]


def remove_urls(text: str) -> str:
    """
    Remove URLs from text.

    Args:
        text: Input text string

    Returns:
        Text with URLs removed
    """
    url_pattern = re.compile(
        r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"
    )
    return url_pattern.sub("", text)


def remove_emails(text: str) -> str:
    """
    Remove email addresses from text.

    Args:
        text: Input text string

    Returns:
        Text with email addresses removed
    """
    email_pattern = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
    return email_pattern.sub("", text)


def remove_html_tags(text: str) -> str:
    """
    Remove HTML tags from text.

    Args:
        text: Input text string

    Returns:
        Text with HTML tags removed
    """
    html_pattern = re.compile(r"<[^>]+>")
    return html_pattern.sub("", text)


def comprehensive_clean(
    text: str,
    remove_urls_flag: bool = True,
    remove_emails_flag: bool = True,
    remove_html_flag: bool = True,
    normalize: bool = True,
    max_length: Optional[int] = None,
) -> str:
    """
    Comprehensive text cleaning pipeline.

    Args:
        text: Input text string
        remove_urls_flag: Whether to remove URLs
        remove_emails_flag: Whether to remove email addresses
        remove_html_flag: Whether to remove HTML tags
        normalize: Whether to normalize text
        max_length: Maximum length for truncation

    Returns:
        Comprehensively cleaned text
    """
    if remove_html_flag:
        text = remove_html_tags(text)

    if remove_urls_flag:
        text = remove_urls(text)

    if remove_emails_flag:
        text = remove_emails(text)

    if normalize:
        text = normalize_text(text)

    if max_length is not None:
        text = truncate_text(text, max_length)

    return text

