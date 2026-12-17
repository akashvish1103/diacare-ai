
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm import generate_answer


system_prompt = """
You are DiaCare AI, a diabetes education assistant.

Answer only using the provided context.
If the context does not contain sufficient information,
say that the information is not available in the documents.

Do not diagnose, prescribe, or recommend medication changes.
"""


user_prompt = """
CONTEXT:

Type 2 diabetes occurs when the body does not
use insulin effectively.

QUESTION:

What is type 2 diabetes?
"""


answer = generate_answer(system_prompt, user_prompt)

print("\nDIACARE AI RESPONSE:\n")
print(answer)
