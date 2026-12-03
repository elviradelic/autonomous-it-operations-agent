import asyncio
import logging
import math
from time import perf_counter

from pydantic import ValidationError

from app.tools.exceptions import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolPermissionError,
    ToolTimeoutError,
    ToolValidationError,
)
from app.tools.registry import ToolRegistry
from app.tools.schemas import (
    ToolCall,
    ToolPermission,
    ToolResult,
)


logger = logging.getLogger(__name__)


class ToolExecutor:
    """Validate and execute registered read-only tools."""

    def __init__(
        self,
        registry: ToolRegistry,
        timeout_seconds: float = 10.0,
        allowed_tools: set[str] | None = None,
    ) -> None:

        if (
            not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError(
                "Tool timeout must be finite and positive."
            )

        self.registry = registry
        self.timeout_seconds = timeout_seconds

        self.allowed_tools = (
            frozenset(allowed_tools)
            if allowed_tools is not None
            else frozenset()
        )

    async def execute(
        self,
        call: ToolCall,
    ) -> ToolResult:

        started_at = perf_counter()

        tool = self.registry.get(call.name)

        if call.name not in self.allowed_tools:
            raise ToolPermissionError(
                f"Tool '{call.name}' is not allowlisted."
            )

        if tool.permission != ToolPermission.READ_ONLY:
            raise ToolPermissionError(
                f"Tool '{call.name}' requires write permissions."
            )

        try:
            arguments = tool.input_schema.model_validate(
                call.arguments,
                strict=True,
            )

        except ValidationError as exc:
            raise ToolValidationError(
                f"Invalid arguments for tool '{call.name}'."
            ) from exc

        try:
            async with asyncio.timeout(
                self.timeout_seconds
            ):
                output = await tool.execute(arguments)

            if not isinstance(output, dict):
                raise ToolExecutionError(
                    "Tool output must be a dictionary."
                )

        except TimeoutError as exc:
            raise ToolTimeoutError(
                f"Tool '{call.name}' exceeded its timeout."
            ) from exc

        except ToolExecutionError:
            raise

        except Exception as exc:
            logger.error(
                "Tool execution failed: %s (%s)",
                call.name,
                type(exc).__name__,
            )

            raise ToolExecutionError(
                f"Tool '{call.name}' execution failed."
            ) from exc

        duration = perf_counter() - started_at

        return ToolResult(
            tool_name=call.name,
            success=True,
            output=output,
            duration_seconds=round(duration, 4),
        )

    async def execute_safe(
        self,
        call: ToolCall,
    ) -> ToolResult:
        """Return a structured result for expected tool failures."""

        started_at = perf_counter()

        try:
            return await self.execute(call)

        except (
            ToolNotFoundError,
            ToolPermissionError,
            ToolValidationError,
            ToolExecutionError,
        ) as exc:

            return ToolResult(
                tool_name=call.name,
                success=False,
                error=str(exc),
                duration_seconds=round(
                    perf_counter() - started_at,
                    4,
                ),
            )