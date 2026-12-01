import asyncio
import json

import httpx2

from app.core.config import settings
from app.llm.base import LLMProvider
from app.llm.exceptions import (
    LLMConnectionError,
    LLMIncompleteResponseError,
    LLMResponseError,
    LLMTimeoutError,
)
from app.llm.schemas import LLMRequest, LLMResponse


class OllamaProvider(LLMProvider):

    def __init__(self) -> None:
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self.timeout = settings.ollama_timeout_seconds
        self.context_window = settings.ollama_context_window
        self.think = settings.ollama_think

    @property
    def provider_name(self) -> str:
        return "ollama"

    async def health_check(self) -> bool:
        try:
            async with httpx2.AsyncClient(
                timeout=5.0,
                trust_env=False,
            ) as client:

                response = await client.get(
                    f"{self.base_url}/api/tags"
                )

                response.raise_for_status()

                models = response.json().get("models", [])

                return any(
                    model.get("name") == self.model
                    for model in models
                )

        except (httpx2.HTTPError, ValueError):
            return False

    async def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:

        payload = {
            "model": self.model,
            "messages": [
                message.model_dump()
                for message in request.messages
            ],
            "stream": False,
            "think": self.think,
            "options": {
                "temperature": request.temperature,
                "num_ctx": self.context_window,
                "num_predict": request.max_tokens,
            },
        }

        if request.json_schema is not None:
            payload["format"] = request.json_schema

        try:
            async with asyncio.timeout(self.timeout):

                async with httpx2.AsyncClient(
                    timeout=self.timeout,
                    trust_env=False,
                ) as client:

                    response = await client.post(
                        f"{self.base_url}/api/chat",
                        json=payload,
                    )

                    response.raise_for_status()

                    data = response.json()

        except (httpx2.TimeoutException, TimeoutError) as exc:
            raise LLMTimeoutError(
                "Ollama request timed out."
            ) from exc

        except httpx2.HTTPStatusError as exc:
            raise LLMResponseError(
                f"Ollama returned HTTP "
                f"{exc.response.status_code}."
            ) from exc

        except httpx2.RequestError as exc:
            raise LLMConnectionError(
                "Unable to communicate with Ollama."
            ) from exc

        except ValueError as exc:
            raise LLMResponseError(
                "Ollama returned an invalid JSON response."
            ) from exc

        if not isinstance(data, dict):
            raise LLMResponseError(
                "Unexpected Ollama response format."
            )

        completed = data.get("done") is True
        finish_reason = data.get("done_reason")

        if not completed or finish_reason != "stop":
            raise LLMIncompleteResponseError(
                f"Generation did not finish normally: "
                f"{finish_reason}."
            )

        message = data.get("message")

        if not isinstance(message, dict):
            raise LLMResponseError(
                "Missing or invalid assistant message."
            )

        content = message.get("content")

        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError(
                "Ollama returned an empty response."
            )

        if request.json_schema is not None:
            try:
                json.loads(content)

            except json.JSONDecodeError as exc:
                raise LLMResponseError(
                    "Model output is not valid JSON."
                ) from exc

        input_tokens = data.get("prompt_eval_count", 0)
        output_tokens = data.get("eval_count", 0)

        total_duration = data.get("total_duration", 0)
        eval_duration = data.get("eval_duration", 0)

        latency_seconds = total_duration / 1e9

        tokens_per_second = (
            output_tokens / (eval_duration / 1e9)
            if eval_duration > 0
            else 0.0
        )

        return LLMResponse(
            model=data.get("model", self.model),
            provider=self.provider_name,
            content=content,
            completed=completed,
            finish_reason=finish_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_seconds=round(latency_seconds, 3),
            tokens_per_second=round(tokens_per_second, 2),
        )