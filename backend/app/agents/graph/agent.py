import asyncio
import logging
import math
from time import perf_counter

from langgraph.errors import GraphRecursionError

from app.agents.graph.state import create_initial_state
from app.agents.graph.workflow import build_agent_graph
from app.agents.schemas import AgentRequest, AgentResponse
from app.llm.base import LLMProvider
from app.tools.executor import ToolExecutor


logger = logging.getLogger(__name__)


class LangGraphAgent:
    """LangGraph-based agent with bounded execution."""

    def __init__(
        self,
        provider: LLMProvider,
        executor: ToolExecutor,
        max_iterations: int = 3,
        max_tool_calls: int = 4,
        timeout_seconds: float = 300.0,
    ) -> None:

        if max_iterations < 1:
            raise ValueError(
                "Maximum iterations must be positive."
            )

        if max_tool_calls < 1:
            raise ValueError(
                "Maximum tool calls must be positive."
            )

        if (
            not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError(
                "Agent timeout must be finite and positive."
            )

        self.provider = provider
        self.executor = executor

        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.timeout_seconds = timeout_seconds

        self.recursion_limit = (
            max_iterations * 2 + 4
        )

        self.graph = build_agent_graph(
            provider=provider,
            executor=executor,
        )

    def get_graph_definition(self) -> str:
        """Return the Mermaid representation of the graph."""

        return self.graph.get_graph().draw_mermaid()

    async def run(
        self,
        request: AgentRequest,
    ) -> AgentResponse:

        started_at = perf_counter()

        state = create_initial_state(
            request=request,
            max_iterations=self.max_iterations,
            max_tool_calls=self.max_tool_calls,
        )

        def elapsed() -> float:
            return round(
                perf_counter() - started_at,
                3,
            )

        logger.info(
            "Starting LangGraph agent. "
            "Iterations: %s. Tool budget: %s. "
            "Timeout: %s seconds.",
            self.max_iterations,
            self.max_tool_calls,
            self.timeout_seconds,
        )

        try:
            async with asyncio.timeout(
                self.timeout_seconds
            ):
                result = await self.graph.ainvoke(
                    state,
                    config={
                        "recursion_limit": (
                            self.recursion_limit
                        ),
                    },
                )

        except TimeoutError:
            logger.warning(
                "Agent exceeded global execution timeout."
            )

            return AgentResponse(
                status="failed",
                answer=(
                    "Agent execution exceeded "
                    "the global timeout."
                ),
                duration_seconds=elapsed(),
            )

        except GraphRecursionError:
            logger.warning(
                "Agent exceeded graph recursion limit."
            )

            return AgentResponse(
                status="limit_reached",
                answer=(
                    "Maximum graph execution "
                    "steps reached."
                ),
                duration_seconds=elapsed(),
            )

        except Exception:
            logger.exception(
                "Unexpected LangGraph execution failure."
            )

            return AgentResponse(
                status="failed",
                answer="Agent execution failed.",
                duration_seconds=elapsed(),
            )

        status = result["status"]

        if status not in (
            "completed",
            "failed",
            "limit_reached",
        ):
            logger.error(
                "Unexpected terminal agent status: %s",
                status,
            )

            status = "failed"
            result["answer"] = (
                "Agent ended in an unexpected state."
            )

        response = AgentResponse(
            status=status,
            answer=result["answer"],
            tool_results=result["tool_results"],
            iterations=result["iterations"],
            total_input_tokens=(
                result["total_input_tokens"]
            ),
            total_output_tokens=(
                result["total_output_tokens"]
            ),
            duration_seconds=elapsed(),
        )

        logger.info(
            "LangGraph agent finished. "
            "Status: %s. Duration: %s seconds.",
            response.status,
            response.duration_seconds,
        )

        return response