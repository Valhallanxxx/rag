from langgraph.graph import StateGraph, END
from state import RAGState

from agents.retriever import RetrieverAgent
from agents.generator import GeneratorAgent
from agents.evaluator import evaluate_answer
from memory import remember


# Initialize agents once
retriever = RetrieverAgent()
generator = GeneratorAgent()


# -------- Nodes --------

def retrieve_node(state: RAGState) -> RAGState:
    context = retriever.retrieve(state["question"], k=state["k"])
    return {
        **state,
        "context": context
    }


def generate_node(state: RAGState) -> RAGState:
    answer = generator.generate(state["question"], state["context"])
    return {
        **state,
        "answer": answer
    }


def evaluate_node(state: RAGState) -> RAGState:
    evaluation = evaluate_answer(
        question=state["question"],
        context=state["context"],
        answer=state["answer"]
    )
    return {
        **state,
        "evaluation": evaluation
    }


def decide_next(state: RAGState):
    evaluation = state["evaluation"]

    # SUCCESS
    if evaluation.get("grounded") is True:
        remember(state["question"], state["k"])
        return END

    # RETRY (bounded)
    if state["attempts"] >= 1:
        return END

    # Retry with higher k
    return "retry"


def retry_node(state: RAGState) -> RAGState:
    return {
        **state,
        "k": 6,
        "attempts": state["attempts"] + 1
    }


# -------- Graph --------

def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("retry", retry_node)

    graph.set_entry_point("retrieve")

    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "evaluate")

    graph.add_conditional_edges(
        "evaluate",
        decide_next,
        {
            "retry": "retry",
            END: END
        }
    )

    graph.add_edge("retry", "retrieve")

    return graph.compile()
