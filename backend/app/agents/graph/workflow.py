from langgraph.graph import END, START, StateGraph

from app.agents.graph.nodes import AgentNodes
from app.agents.graph.routing import (
    route_after_decision,
    route_after_tool_execution,
)
from app.agents.graph.state import AgentState
from app.llm.base import LLMProvider
from app.tools.executor import ToolExecutor


def build_agent_graph(
    provider: LLMProvider,
    executor: ToolExecutor,
):
    """Build and compile the agent execution graph."""

    nodes = AgentNodes(
        provider=provider,
        executor=executor,
    )

    builder = StateGraph(AgentState)

    builder.add_node(
        "decision",
        nodes.decision_node,
    )

    builder.add_node(
        "execute_tools",
        nodes.tool_execution_node,
    )

    builder.add_node(
        "final_answer",
        nodes.final_answer_node,
    )

    builder.add_edge(
        START,
        "decision",
    )

    builder.add_conditional_edges(
        "decision",
        route_after_decision,
        {
            "execute_tools": "execute_tools",
            "final_answer": "final_answer",
            "end": END,
        },
    )

    builder.add_conditional_edges(
        "execute_tools",
        route_after_tool_execution,
        {
            "decision": "decision",
            "final_answer": "final_answer",
            "end": END,
        },
    )

    builder.add_edge(
        "final_answer",
        END,
    )

    return builder.compile()