import asyncio

from app.llm.ollama_provider import OllamaProvider
from app.llm.schemas import (
    DiagnosticResponse,
    LLMMessage,
    LLMRequest,
)


async def main() -> None:
    provider = OllamaProvider()

    if not await provider.health_check():
        raise RuntimeError("Ollama model is unavailable.")

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="system",
                content=(
                    "You are an IT operations assistant. "
                    "Analyze only the supplied incident evidence. "
                    "Do not invent logs or metrics. "
                    "Distinguish suspected causes from facts. "
                    "Recommend diagnostic steps only. "
                    "Keep all fields concise."
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    "Analyze this simulated Kubernetes incident:\n"
                    "Pod: payments-api-01\n"
                    "Status: CrashLoopBackOff\n"
                    "Restart count: 7\n"
                    "Last termination reason: OOMKilled\n"
                    "Memory limit: 128Mi\n"
                    "Observed memory usage before termination: "
                    "127Mi\n"
                ),
            ),
        ],
        temperature=0.0,
        max_tokens=512,
        json_schema=DiagnosticResponse.model_json_schema(),
    )

    print("Sending diagnostic request to Ollama...")

    response = await provider.generate(request)

    diagnosis = DiagnosticResponse.model_validate_json(
        response.content
    )

    print("\n=== DIAGNOSTIC RESPONSE ===")
    print(diagnosis.model_dump_json(indent=2))

    print("\n=== PERFORMANCE METRICS ===")
    print(f"Provider: {response.provider}")
    print(f"Model: {response.model}")
    print(f"Completed: {response.completed}")
    print(f"Finish reason: {response.finish_reason}")
    print(f"Input tokens: {response.input_tokens}")
    print(f"Output tokens: {response.output_tokens}")
    print(f"Latency: {response.latency_seconds} seconds")
    print(f"Tokens per second: {response.tokens_per_second}")

    print("\nLLM integration test completed successfully.")


if __name__ == "__main__":
    asyncio.run(main())