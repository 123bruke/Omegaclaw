# OmegaClaw Local Multi-Agent System

A production-ready, fully local AI agent platform built with **LangGraph**, **LangChain**, **Ollama**, and **FastAPI**. No OpenAI, no cloud APIs — everything runs on your machine.

---

## Architecture

```
User Query
    ↓
Supervisor Agent  (llama3)    — Analyzes intent, creates execution plan
    ↓
Research Agent    (mistral)   — Gathers and synthesizes information
    ↓
Writer Agent      (llama3)    — Produces structured, professional response
    ↓
Reviewer Agent    (qwen3)     — Reviews, refines, and improves the draft
    ↓
Memory Agent      (mistral)   — Stores interaction in ChromaDB + conversation history
    ↓
Final Response
```

---

## Prerequisites

1. **Python 3.11+**
2. **[Ollama](https://ollama.ai)** installed and running
3. Required models pulled:

```bash
ollama pull llama3
ollama pull mistral
ollama pull qwen3
```

---

## Setup

```bash
# 1. Clone and enter project
git clone <repo-url>
cd OmegaClaw-Local

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env as needed (defaults work out of the box)

# 5. Start the server
python main.py
```

The API will be live at `http://localhost:8000`.

---

## API Endpoints

### `POST /chat`
Run the full multi-agent pipeline.

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain Machine Learning", "session_id": "my-session"}'
```

**Response:**
```json
{
  "session_id": "my-session",
  "query": "Explain Machine Learning",
  "final_response": "# Machine Learning\n\n...",
  "agent_outputs": {
    "intent": "Explain what machine learning is",
    "research": "...",
    "draft": "...",
    "reviewed": "...",
    "memory_summary": "..."
  },
  "error": null
}
```

### `POST /memory`
Query long-term vector memory.

```bash
curl -X POST http://localhost:8000/memory \
  -H "Content-Type: application/json" \
  -d '{"query": "machine learning", "top_k": 3}'
```

### `GET /health`
System health check.

```bash
curl http://localhost:8000/health
```

### Interactive Docs
Visit `http://localhost:8000/docs` for the Swagger UI.

---

## Project Structure

```
OmegaClaw-Local/
├── agents/
│   ├── supervisor_agent.py   # Intent analysis & execution planning
│   ├── research_agent.py     # Information gathering
│   ├── writer_agent.py       # Response writing
│   ├── reviewer_agent.py     # Quality review & improvement
│   └── memory_agent.py       # Memory management
├── core/
│   ├── agent_manager.py      # Agent registry & dispatcher
│   ├── task_router.py        # Routes subtasks to agents
│   ├── workflow.py           # LangGraph pipeline definition
│   └── config.py             # Environment-based configuration
├── llm/
│   ├── ollama_client.py      # Ollama LLM wrapper
│   └── prompt_templates.py   # Per-agent prompt templates
├── memory/
│   ├── conversation_memory.py # Short-term sliding-window history
│   └── vector_store.py        # ChromaDB long-term memory
├── tools/
│   ├── web_search.py         # Web search tool (stub, extend as needed)
│   ├── file_reader.py        # Local file reader
│   └── file_writer.py        # Output file writer
├── api/
│   ├── routes.py             # FastAPI route handlers
│   └── schemas.py            # Pydantic request/response models
├── tests/
│   ├── test_agents.py        # Agent unit tests
│   └── test_workflow.py      # Workflow & integration tests
├── main.py                   # Application entry point
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Customization

### Swap models
Edit `.env` to change which Ollama model each agent uses:
```
SUPERVISOR_MODEL=llama3
RESEARCH_MODEL=mistral
REVIEWER_MODEL=qwen3
```

### Add web search
Edit `tools/web_search.py` and replace `_search_backend()` with DuckDuckGo, Tavily, or SerpAPI.

### Extend the pipeline
Add new nodes in `core/workflow.py` using the existing pattern — define a function that takes and returns `OmegaClawState`, then wire it into the graph.

---

## License

MIT
