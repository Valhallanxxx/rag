from graph import build_graph

def ask(question: str):
    graph = build_graph()

    final_state = graph.invoke({
        "question": question,
        "context": None,
        "answer": None,
        "evaluation": None,
        "k": 3,
        "attempts": 0
    })

    return {
        "answer": final_state["answer"],
        "evaluation": final_state["evaluation"]
    }


if __name__ == "__main__":
    print(ask("What are supervised learning algorithms?"))
