import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from app.tools.executor import ToolExecutor
from app.tools.factory import (
    create_tool_executor,
    create_tool_registry,
)
from app.tools.schemas import (
    ToolCall,
    ToolPermission,
)
from app.tools.system import SystemInfoTool


def test_system_info_execution():
    executor = create_tool_executor()

    result = asyncio.run(
        executor.execute_safe(
            ToolCall(name="get_system_info")
        )
    )

    assert result.success is True
    assert result.error is None
    assert result.output is not None

    assert "operating_system" in result.output
    assert "architecture" in result.output
    assert "logical_cpu_count" in result.output


def test_current_time_execution():
    executor = create_tool_executor()

    result = asyncio.run(
        executor.execute_safe(
            ToolCall(name="get_current_time")
        )
    )

    assert result.success is True

    timestamp = datetime.fromisoformat(
        result.output["timestamp"]
    )

    assert timestamp.utcoffset() == timedelta(0)
    assert result.output["timezone"] == "UTC"


def test_unknown_tool_is_rejected():
    executor = create_tool_executor()

    result = asyncio.run(
        executor.execute_safe(
            ToolCall(name="unknown_tool")
        )
    )

    assert result.success is False
    assert result.output is None
    assert "not registered" in result.error


def test_invalid_arguments_are_rejected():
    executor = create_tool_executor()

    result = asyncio.run(
        executor.execute_safe(
            ToolCall(
                name="get_system_info",
                arguments={"command": "test"},
            )
        )
    )

    assert result.success is False
    assert "Invalid arguments" in result.error


def test_default_deny_policy():
    executor = ToolExecutor(
        registry=create_tool_registry()
    )

    result = asyncio.run(
        executor.execute_safe(
            ToolCall(name="get_system_info")
        )
    )

    assert result.success is False
    assert "not allowlisted" in result.error


def test_explicit_allowlist():
    executor = ToolExecutor(
        registry=create_tool_registry(),
        allowed_tools={"get_current_time"},
    )

    result = asyncio.run(
        executor.execute_safe(
            ToolCall(name="get_system_info")
        )
    )

    assert result.success is False
    assert "not allowlisted" in result.error


def test_write_tool_is_rejected(monkeypatch):
    monkeypatch.setattr(
        SystemInfoTool,
        "permission",
        property(lambda self: ToolPermission.WRITE),
    )

    mock_execute = AsyncMock()

    monkeypatch.setattr(
        SystemInfoTool,
        "execute",
        mock_execute,
    )

    executor = create_tool_executor()

    result = asyncio.run(
        executor.execute_safe(
            ToolCall(name="get_system_info")
        )
    )

    assert result.success is False
    assert "write permissions" in result.error

    mock_execute.assert_not_awaited()


def test_tool_execution_failure(monkeypatch):
    monkeypatch.setattr(
        SystemInfoTool,
        "execute",
        AsyncMock(
            side_effect=RuntimeError("Internal error")
        ),
    )

    executor = create_tool_executor()

    result = asyncio.run(
        executor.execute_safe(
            ToolCall(name="get_system_info")
        )
    )

    assert result.success is False
    assert "execution failed" in result.error


def test_tool_timeout(monkeypatch):

    async def slow_execute(self, arguments):
        await asyncio.sleep(1)
        return {}

    monkeypatch.setattr(
        SystemInfoTool,
        "execute",
        slow_execute,
    )

    executor = ToolExecutor(
        registry=create_tool_registry(),
        timeout_seconds=0.01,
        allowed_tools={"get_system_info"},
    )

    result = asyncio.run(
        executor.execute_safe(
            ToolCall(name="get_system_info")
        )
    )

    assert result.success is False
    assert "timeout" in result.error


@pytest.mark.parametrize(
    "timeout",
    [0, -1, float("inf"), float("nan")],
)
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError):
        ToolExecutor(
            registry=create_tool_registry(),
            timeout_seconds=timeout,
        )