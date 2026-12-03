import asyncio
import logging

from app.agents.schemas import AgentRequest
from app.agents.tool_agent import ToolAgent
from app.llm.ollama_provider import OllamaProvider
from app.tools.factory import create_tool_executor


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


async def main() -> None:

    provider = OllamaProvider()
    executor = create_tool_executor()

    if not await provider.health_check():
        raise RuntimeError("Ollama model is unavailable.")

    agent = ToolAgent(
        provider=provider,
        executor=executor,
        max_iterations=1,
        max_tool_calls=2,
    )

    request = AgentRequest(
        prompt=(
            "What operating system and CPU architecture "
            "is this machine using? "
            "Use the appropriate tool."
        )
    )

    print("Starting agent execution...", flush=True)

    response = await agent.run(request)

    print("\n=== AGENT RESPONSE ===")
    print(response.model_dump_json(indent=2))

    if response.status != "completed":
        raise RuntimeError("Agent execution failed.")

    if not any(
        result.success
        and result.tool_name == "get_system_info"
        for result in response.tool_results
    ):
        raise RuntimeError(
            "Expected system information was not collected."
        )

    print("\nAgent integration test completed successfully.")


if __name__ == "__main__":
    asyncio.run(main())