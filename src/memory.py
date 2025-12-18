import json
from pathlib import Path

MEMORY_FILE = Path("feedback_memory.json")


def load_memory() -> dict:
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text())
    return {}


def save_memory(memory: dict):
    MEMORY_FILE.write_text(json.dumps(memory, indent=2))


def remember(question: str, best_k: int):
    memory = load_memory()
    memory[question] = {"best_k": best_k}
    save_memory(memory)


def recall(question: str) -> dict | None:
    memory = load_memory()
    return memory.get(question)
