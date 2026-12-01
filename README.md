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

The backend foundation and local LLM integration are complete.
The system can analyze supplied infrastructure incident data
using Qwen3:4b through Ollama, generate structured diagnostic
responses, validate outputs, and report inference performance
metrics.

The current implementation includes asynchronous LLM
communication, timeout handling, response validation, and
38 passing automated tests.

Live infrastructure diagnostics, agent orchestration,
RAG, and controlled remediation are planned for subsequent
development phases.