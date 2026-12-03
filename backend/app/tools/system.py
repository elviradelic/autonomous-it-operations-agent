import asyncio
import os
import platform
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.tools.base import BaseTool
from app.tools.schemas import ToolPermission


class EmptyArguments(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )


class SystemInfoTool(BaseTool):

    @property
    def name(self) -> str:
        return "get_system_info"

    @property
    def description(self) -> str:
        return (
            "Retrieve basic information about the host "
            "operating system, CPU architecture, and "
            "available logical processors."
        )

    @property
    def input_schema(self) -> type[BaseModel]:
        return EmptyArguments

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.READ_ONLY

    @staticmethod
    def _collect_system_info() -> dict[str, Any]:
        return {
            "operating_system": platform.system(),
            "os_release": platform.release(),
            "os_version": platform.version(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        }

    async def execute(
        self,
        arguments: BaseModel,
    ) -> dict[str, Any]:

        return await asyncio.to_thread(
            self._collect_system_info
        )


class CurrentTimeTool(BaseTool):

    @property
    def name(self) -> str:
        return "get_current_time"

    @property
    def description(self) -> str:
        return (
            "Retrieve the current UTC timestamp "
            "for operational events and incident analysis."
        )

    @property
    def input_schema(self) -> type[BaseModel]:
        return EmptyArguments

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.READ_ONLY

    async def execute(
        self,
        arguments: BaseModel,
    ) -> dict[str, Any]:

        return {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "timezone": "UTC",
        }