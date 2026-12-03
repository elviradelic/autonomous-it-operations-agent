import pytest

from app.tools.exceptions import (
    DuplicateToolError,
    ToolNotFoundError,
)
from app.tools.factory import create_tool_registry
from app.tools.registry import ToolRegistry
from app.tools.system import SystemInfoTool


def test_empty_registry():
    registry = ToolRegistry()

    assert len(registry) == 0


def test_register_tool():
    registry = ToolRegistry()
    registry.register(SystemInfoTool())

    assert len(registry) == 1
    assert registry.contains("get_system_info")


def test_get_registered_tool():
    registry = create_tool_registry()

    tool = registry.get("get_system_info")

    assert isinstance(tool, SystemInfoTool)


def test_duplicate_registration():
    registry = create_tool_registry()

    with pytest.raises(DuplicateToolError):
        registry.register(SystemInfoTool())


def test_unknown_tool():
    registry = create_tool_registry()

    with pytest.raises(ToolNotFoundError):
        registry.get("unknown_tool")


def test_default_registry():
    registry = create_tool_registry()

    names = {
        tool.name
        for tool in registry.list_tools()
    }

    assert names == {
        "get_system_info",
        "get_current_time",
    }


def test_function_schemas():
    registry = create_tool_registry()
    schemas = registry.get_function_schemas()

    assert len(schemas) == 2

    for schema in schemas:
        assert schema["type"] == "function"
        assert "name" in schema["function"]
        assert "description" in schema["function"]
        assert "parameters" in schema["function"]
        assert "permission" not in schema["function"]

        assert (
            schema["function"]["parameters"]
            ["additionalProperties"]
            is False
        )


def test_empty_permission_filter():
    registry = create_tool_registry()

    schemas = registry.get_function_schemas(
        allowed_permissions=frozenset()
    )

    assert schemas == []