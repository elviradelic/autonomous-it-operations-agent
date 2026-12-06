from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.agents.graph.agent import LangGraphAgent
from app.agents.schemas import AgentRequest, AgentResponse
from app.llm.ollama_provider import OllamaProvider
from app.tools.factory import create_tool_executor


router = APIRouter(
    prefix="/api/agent",
    tags=["Agent"],
)


class AgentGraphResponse(BaseModel):
    engine: str
    format: str
    definition: str


def get_agent() -> LangGraphAgent:
    """Create a configured LangGraph agent."""

    return LangGraphAgent(
        provider=OllamaProvider(),
        executor=create_tool_executor(),
        max_iterations=1,
        max_tool_calls=2,
        timeout_seconds=180.0,
    )


@router.post(
    "/run",
    response_model=AgentResponse,
    summary="Execute the LangGraph agent",
)
async def run_agent(
    request: AgentRequest,
    agent: LangGraphAgent = Depends(get_agent),
) -> AgentResponse:

    return await agent.run(request)


@router.get(
    "/graph",
    response_model=AgentGraphResponse,
    summary="Retrieve the agent workflow definition",
)
def get_agent_graph(
    agent: LangGraphAgent = Depends(get_agent),
) -> AgentGraphResponse:

    return AgentGraphResponse(
        engine="langgraph",
        format="mermaid",
        definition=agent.get_graph_definition(),
    )