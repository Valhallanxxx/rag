from langchain_ollama import OllamaLLM
import json


def evaluate_answer(question: str, context: str, answer: str) -> dict:
    """
    Evaluates whether the answer is grounded in the given context.
    """

    prompt = f"""
You are an evaluator for a Retrieval-Augmented Generation system.

STRICT RULES:
- Respond with VALID JSON only
- No markdown
- No explanation
- No extra text

Schema:
{{
  "grounded": true | false,
  "refused": true | false,
  "confidence": "high" | "low"
}}

Context:
{context}

Question:
{question}

Answer:
{answer}
"""


    llm = OllamaLLM(model="llama3")
    raw = llm.invoke(prompt)

    return parse_evaluation(raw)

def parse_evaluation(raw: str) -> dict:
    try:
        return json.loads(raw)
    except Exception:
        return {
            "grounded": False,
            "refused": False,
            "confidence": "low",
            "parse_error": True
        }