import asyncio
import json

import httpx2
from pydantic import ValidationError

from app.core.config import settings
from app.llm.base import LLMProvider
from app.llm.exceptions import (
    LLMConnectionError,
    LLMIncompleteResponseError,
    LLMResponseError,
    LLMTimeoutError,
)
from app.llm.schemas import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMToolCall,
)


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

    @staticmethod
    def _serialize_message(message: LLMMessage) -> dict:
        payload = {
            "role": message.role,
            "content": message.content,
        }

        if message.tool_calls:
            payload["tool_calls"] = []

            for call in message.tool_calls:
                tool_call = {
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                }

                if call.call_id is not None:
                    tool_call["id"] = call.call_id

                payload["tool_calls"].append(tool_call)

        if message.tool_name is not None:
            payload["tool_name"] = message.tool_name

        return payload

    @staticmethod
    def _parse_tool_calls(
        message: dict,
    ) -> list[LLMToolCall]:

        raw_calls = message.get("tool_calls", [])

        if not isinstance(raw_calls, list):
            raise LLMResponseError(
                "Invalid tool calls format."
            )

        tool_calls = []

        for raw_call in raw_calls:

            if not isinstance(raw_call, dict):
                raise LLMResponseError(
                    "Invalid tool call."
                )

            function = raw_call.get("function")

            if not isinstance(function, dict):
                raise LLMResponseError(
                    "Missing tool function definition."
                )

            try:
                call = LLMToolCall(
                    call_id=raw_call.get("id"),
                    name=function.get("name"),
                    arguments=function.get("arguments", {}),
                )

            except ValidationError as exc:
                raise LLMResponseError(
                    "Invalid tool call arguments."
                ) from exc

            tool_calls.append(call)

        return tool_calls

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

                data = response.json()

                if not isinstance(data, dict):
                    return False

                models = data.get("models", [])

                if not isinstance(models, list):
                    return False

                return any(
                    isinstance(model, dict)
                    and model.get("name") == self.model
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
                self._serialize_message(message)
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

        if request.tools:
            payload["tools"] = request.tools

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

        content = message.get("content", "")

        if not isinstance(content, str):
            raise LLMResponseError(
                "Invalid assistant message content."
            )

        tool_calls = self._parse_tool_calls(message)

        if not content.strip() and not tool_calls:
            raise LLMResponseError(
                "Ollama returned an empty response."
            )

        if tool_calls and not request.tools:
            raise LLMResponseError(
                "Unexpected tool calls in the response."
            )

        if request.json_schema is not None:
            if tool_calls:
                raise LLMResponseError(
                    "Expected a structured JSON response."
                )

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
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_seconds=round(latency_seconds, 3),
            tokens_per_second=round(tokens_per_second, 2),
        )