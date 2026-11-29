# Autonomous IT Operations Agent

An agentic AI system for infrastructure monitoring, incident
investigation, and controlled remediation, combining AI
engineering with DevOps and Site Reliability Engineering.

## Project Scope

The project aims to develop an autonomous IT operations agent
capable of monitoring Linux, Docker, and Kubernetes environments,
analyzing logs and system metrics, detecting infrastructure
anomalies, and investigating the root causes of incidents.

The agent will use local language models, structured tool calling,
and retrieval-augmented generation (RAG) to investigate incidents
and propose remediation strategies based on operational evidence
and technical documentation. Planned capabilities also include
MCP integration, human-in-the-loop approval, controlled execution,
post-remediation verification, incident reporting, persistent
agent memory, audit logging, and an interactive monitoring dashboard.

## Technology Stack

- **Backend:** Python, FastAPI, Pydantic, SQLAlchemy, Alembic
- **AI Engineering:** Ollama, LangGraph, RAG, MCP
- **Infrastructure:** Linux, Docker, Kubernetes
- **Database:** PostgreSQL, pgvector
- **Observability:** Prometheus, Grafana
- **Frontend:** React, Vite
- **Testing & CI/CD:** Pytest, GitHub Actions

## Getting Started

```bash
git clone https://github.com/elviradelic/autonomous-it-operations-agent.git
cd autonomous-it-operations-agent/backend
python -m venv .venv
```

Activate the virtual environment and install dependencies:

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

API documentation: http://localhost:8000/docs

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

## Development Status

The project is under active development.

The initial FastAPI backend, health check endpoint,
centralized configuration, and 13 automated tests
have been implemented and successfully tested.

The technology stack includes both implemented and
planned integrations.
