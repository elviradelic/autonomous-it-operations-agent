import asyncio

from app.llm.ollama_provider import OllamaProvider
from app.llm.prompts import (
    DIAGNOSTIC_PROMPT_VERSION,
    build_diagnostic_request,
)
from app.llm.schemas import DiagnosticResponse


async def main() -> None:

    provider = OllamaProvider()

    if not await provider.health_check():
        raise RuntimeError("Ollama model is unavailable.")

    incident_description = (
        "Diagnose this Kubernetes incident:\n"
        "Pod: payments-api-01\n"
        "Status: CrashLoopBackOff\n"
        "Restart count: 7\n"
        "Last termination reason: OOMKilled\n"
        "Memory limit: 128Mi\n"
        "Observed memory usage: 127Mi"
    )

    request = build_diagnostic_request(
        incident_description=incident_description,
    )

    print(f"Model: {provider.model}")
    print(
        f"Prompt version: "
        f"{DIAGNOSTIC_PROMPT_VERSION}"
    )

    print(
        "\nSending diagnostic request to Ollama...",
        flush=True,
    )

    response = await provider.generate(request)

    print("\n=== RAW RESPONSE ===")
    print(response.content)

    diagnosis = DiagnosticResponse.model_validate_json(
        response.content
    )

    diagnosis.requires_approval = True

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