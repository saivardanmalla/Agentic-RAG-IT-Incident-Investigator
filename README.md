# Agentic RAG IT Incident Investigator

### AI-Powered Agentic System for Intelligent IT Incident Investigation and Root Cause Analysis

## Project Overview

Agentic RAG IT Incident Investigator is an AI-powered IT operations investigation platform designed to identify, analyze, and investigate IT incidents by combining Retrieval-Augmented Generation (RAG), hybrid information retrieval, Agentic AI, and Model Context Protocol (MCP).

The platform integrates historical incident knowledge with operational monitoring information to support intelligent incident investigation. It provides infrastructure for retrieving historical incidents, searching application logs, analyzing system metrics, querying Prometheus monitoring data, and investigating Grafana dashboards and alerts.

The primary objective is to develop an intelligent investigation platform that can correlate multiple sources of operational evidence and generate structured incident analysis and root cause investigation reports.


### Incident Dataset

The project includes a sample incident dataset at
`backend/data/incidents/historical_incidents.json`.

- Contains 10 synthetic incident records.
- Covers representative IT operational failure scenarios.
- Supports RAG ingestion, retrieval validation, and testing.
- These records are synthetic examples, not actual production incident history.

## 1. RAG-Based Knowledge Retrieval System

Implemented a Retrieval-Augmented Generation foundation for investigating historical IT incidents.

Major capabilities include:

- Document ingestion and processing.
- Text extraction and chunking.
- Embedding-based semantic search.
- BM25 keyword-based retrieval.
- Hybrid retrieval combining keyword and semantic search.
- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- ChromaDB vector storage.
- Retriever management.
- RAG chain integration.
- Historical incident knowledge retrieval.

This component establishes the knowledge retrieval foundation for evidence-based incident investigation.

## 2. Centralized MCP Infrastructure

Developed a centralized Model Context Protocol infrastructure to connect and manage multiple monitoring and investigation servers.

Implemented capabilities include:

- MCP server configuration and connection management.
- Server lifecycle management.
- MCP tool discovery and pagination.
- Server-scoped tool registration.
- Centralized MCP client manager.
- Tool metadata management.
- Centralized tool execution.
- Execution timeout handling.
- Typed exception handling.
- Connection status tracking.
- Sensitive-data sanitization.
- MCP subprocess lifecycle and shutdown management.

The centralized architecture allows the application to interact with multiple operational systems through a consistent tool execution interface.

## 3. Four Specialized MCP Servers

### A. Logs MCP Server

Developed a JSONL-based application log investigation server.

Implemented tools:

- `search_logs`
- `get_recent_logs`
- `filter_logs_by_level`
- `get_logs_by_service`
- `get_logs_by_time_range`

Features include case-insensitive log searching, log-level and service-based filtering, time-range filtering, pagination, timestamp validation, malformed JSONL record handling, and sensitive-data redaction.

### B. Metrics MCP Server

Developed a metrics investigation server for analyzing application and service performance.

Implemented tools:

- `get_metrics`
- `get_metric_history`
- `get_average_metric`
- `detect_metric_anomalies`
- `compare_metrics`
- `get_service_health`

Features include historical metric retrieval, metric aggregation and averages, anomaly detection using Median Absolute Deviation, service health evaluation, and metric comparison across services and time windows.

### C. Prometheus MCP Server

Developed a Prometheus integration for monitoring and querying infrastructure metrics.

Implemented tools:

- `query_prometheus`
- `query_prometheus_range`
- `get_metric_labels`
- `get_metric_metadata`
- `get_target_health`
- `get_prometheus_health`

Features include PromQL instant and range queries, metric metadata retrieval, label discovery, scrape target health monitoring, bounded query responses, and Prometheus readiness checking.

### D. Grafana MCP Server

Developed a Grafana integration for dashboard and alert investigation.

Implemented tools:

- `get_grafana_health`
- `list_dashboards`
- `get_dashboard`
- `get_dashboard_panels`
- `get_alert_rules`
- `get_alert_instances`

Features include dashboard discovery and metadata retrieval, panel metadata extraction, alert rule investigation, active alert instance retrieval, Grafana health checking, and bounded responses.

## 4. FastAPI Backend and MCP Execution API

Developed a FastAPI backend to expose the MCP infrastructure through HTTP APIs.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Root endpoint |
| GET | `/health` | Application health check |
| GET | `/mcp/status` | MCP server connection status |
| GET | `/mcp/tools` | Discover available MCP tools |
| POST | `/mcp/execute` | Execute discovered MCP tools |

Additional capabilities include:

- FastAPI application lifespan management.
- Automatic MCP server connection during startup.
- MCP manager shutdown during application shutdown.
- Pydantic request validation.
- Centralized MCP tool execution.
- Structured execution responses.
- HTTP exception mapping.
- Timeout and unavailable-server handling.
- Swagger UI and OpenAPI documentation.

## 5. Automated Testing

The automated test suite covers the existing RAG, MCP, and API implementations, including:

- Document ingestion and text processing.
- BM25, semantic, and hybrid retrieval.
- Vector database operations and RAG integration.
- Logs, metrics, Prometheus, and Grafana MCP tools.
- MCP client lifecycle, registry, and tool discovery.
- Tool execution, FastAPI endpoints, error handling, and timeout behavior.

The project previously achieved **382 passing automated tests** in its configured development environment. This is a historical result; rerun the suite in the current environment to confirm it.

## 6. Verified Integration Progress

The following integration behavior was previously manually verified:

- Four MCP servers successfully connected.
- 23 MCP tools successfully discovered.
- Grafana health tool successfully executed through the FastAPI API.
- Logs `get_recent_logs` successfully executed after creating the required JSONL log file.
- Structured MCP execution responses successfully returned through Swagger.

Grafana's health tool reported that its external URL was not configured. Successful tool execution confirmed the MCP execution path, not the availability of a configured Grafana instance.

## 7. Current Development Stage

The project has completed its foundational RAG implementation, four specialized MCP servers, centralized MCP client infrastructure, and FastAPI MCP execution API.

API documentation enhancements are in progress. The next development stages are:

- Restore and validate the Python dependency environment.
- Verify the actual project and Git repository structure.
- Run the complete automated test suite again.
- Complete verification of all 23 MCP tools.
- Stabilize FastAPI and MCP server lifecycle management.
- Develop Agentic AI investigation orchestration.
- Integrate historical knowledge and live operational evidence retrieval.
- Implement evidence-based root cause analysis.
- Generate structured incident investigation reports.
- Add authentication, authorization, deployment, and production observability.

## Technology Stack

- **Language:** Python
- **Backend:** FastAPI, Pydantic, Uvicorn
- **RAG:** BM25, semantic search, hybrid retrieval, Reciprocal Rank Fusion, ChromaDB, embeddings
- **MCP:** Model Context Protocol, FastMCP, centralized MCP client, tool registry
- **Monitoring:** Prometheus, Grafana, JSONL application logs
- **Testing:** Pytest, async testing, mocking
- **Development:** Git, GitHub, VS Code, Windows PowerShell

## Project Objective

To develop a reliable, modular, and production-oriented Agentic AI platform that combines historical knowledge retrieval with live IT monitoring and investigation capabilities, enabling intelligent incident analysis, evidence correlation, and automated root cause investigation.

## Project Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
```

### 2. Activate the environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```
