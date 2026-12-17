
import re


def clean_text(text):

    # Replace multiple spaces and tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Replace excessive blank lines with a single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    return text
