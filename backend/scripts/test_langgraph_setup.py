from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class TestState(TypedDict):
    message: str
    processed: bool


def process_message(state: TestState) -> dict:
    return {
        "message": state["message"].upper(),
        "processed": True,
    }


def main() -> None:
    builder = StateGraph(TestState)

    builder.add_node(
        "process_message",
        process_message,
    )

    builder.add_edge(START, "process_message")
    builder.add_edge("process_message", END)

    graph = builder.compile()

    result = graph.invoke({
        "message": "langgraph operational",
        "processed": False,
    })

    print("\n=== GRAPH RESULT ===")
    print(result)

    print("\n=== GRAPH STRUCTURE ===")
    print(graph.get_graph().draw_mermaid())

    assert result["processed"] is True
    assert result["message"] == "LANGGRAPH OPERATIONAL"

    print("\nLangGraph setup test passed.")


if __name__ == "__main__":
    main()