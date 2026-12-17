
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.text_cleaner import clean_text


sample_text = """
Diabetes is a chronic condition.


It affects    blood glucose levels.
"""

cleaned_text = clean_text(sample_text)

print("BEFORE CLEANING:")
print(repr(sample_text))

print("\nAFTER CLEANING:")
print(repr(cleaned_text))
