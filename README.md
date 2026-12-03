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

Install [Ollama](https://ollama.com/download) and download
the local language model:

```bash
ollama pull qwen3:4b
```

API documentation: http://localhost:8000/docs

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

## Development Status

The system currently supports local LLM inference,
structured incident diagnostics, native tool calling,
and controlled execution of read-only system tools.

The agent can independently select registered tools,
collect system information, and generate answers based
on retrieved operational data. Tool execution is
restricted through explicit allowlists, permission
checks, argument validation, and execution limits.

The implementation includes 69 passing automated tests.

LangGraph orchestration, infrastructure monitoring,
RAG, persistent memory, and controlled remediation
are planned for subsequent development phases.