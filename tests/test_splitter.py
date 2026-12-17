
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.text_splitter import split_text


sample_text = """
Diabetes affects blood glucose levels.
Insulin is a hormone produced by the pancreas.
It helps glucose enter the body's cells.
Type 2 diabetes occurs when the body does not use insulin effectively.
The condition is associated with insulin resistance.
"""


chunks = split_text(
    sample_text,
    chunk_size=20,
    overlap=8
)


for i, chunk in enumerate(chunks):

    print(f"\nCHUNK {i}:")
    print(chunk)
    print("Word count:", len(chunk.split()))
