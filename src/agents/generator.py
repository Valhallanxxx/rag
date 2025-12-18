from langchain_ollama import OllamaLLM


class GeneratorAgent:
    def __init__(self, model: str = "llama3"):
        self.llm = OllamaLLM(model=model)

    def generate(self, question: str, context: str) -> str:
        prompt = f"""
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""
        return self.llm.invoke(prompt)
