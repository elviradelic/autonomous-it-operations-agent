from fastapi import FastAPI

from app.api.agent import router as agent_router
from app.api.health import router as health_router
from app.api.llm import router as llm_router
from app.core.config import settings


app = FastAPI(
    title=settings.app_name,
    description=(
        "AI-powered infrastructure monitoring, incident diagnosis, "
        "root cause analysis, and controlled remediation."
    ),
    version=settings.app_version,
    debug=settings.debug,
)

app.include_router(health_router)
app.include_router(llm_router)
app.include_router(agent_router)


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "documentation": "/docs",
        "health_check": "/health",
    }