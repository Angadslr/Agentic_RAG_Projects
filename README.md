# Agentic RAG Projects — laptop setup

## Root scripts and RAG experiments

From the repo root, use [Python 3.14](https://www.python.org/downloads/) and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install openai-agents openai python-dotenv pydantic typing_extensions
python -m pip install numpy scikit-learn plotly chromadb
python -m pip install "mcp[cli]==2.3.0"
```

On macOS/Linux, create the venv with `python3` and activate it with `source .venv/bin/activate`. The first install line is for the agents, the second for RAG, and the third supplies the `mcp` CLI and `MCPServer` used by the local MCP examples. Python standard-library modules don't need installing.

Install [Ollama](https://ollama.com/download) for the local models. Start the Ollama app (or run `ollama serve` in another terminal if the service isn't already running), then pull whichever models you need:

```powershell
ollama pull gemma3:4b
ollama pull qwen3:4b
ollama pull qwen3-embedding:4b
```

| Scripts | Model / extra setup |
| --- | --- |
| [first_agent.py](first_agent.py) | Hosted OpenAI agent; set `$env:OPENAI_API_KEY = "your-key"` in PowerShell, then run `python first_agent.py`. This script doesn't actually call `load_dotenv()`. |
| [first_agent_ollama.py](first_agent_ollama.py), [temperature_agent.py](temperature_agent.py), [output_JSON_agent.py](output_JSON_agent.py), [output_list_agent.py](output_list_agent.py) | [`gemma3:4b`](https://ollama.com/library/gemma3:4b) |
| [output_tools_agent.py](output_tools_agent.py), [sushil_output_tools.py](sushil_output_tools.py) | [`qwen3:4b`](https://ollama.com/library/qwen3:4b) |
| [MCP_server_sources.py](MCP_server_sources.py) | Local MCP server, no model. The client scripts start it with `mcp run MCP_server_sources.py`. |
| [MCP_agent_stdio_server.py](MCP_agent_stdio_server.py) | `qwen3:4b` + local `mcp` CLI |
| [MCP_agent_server.py](MCP_agent_server.py) | `qwen3:4b` + Node.js/`npx` filesystem server |
| [agent_to_agent.py](agent_to_agent.py), [multi_test.py](multi_test.py), [multiple_MCP_agent.py](multiple_MCP_agent.py) | `qwen3:4b` + local `mcp` CLI + Node.js/`npx` filesystem and sequential-thinking servers |
| [document_query_chromadb.py](RAG/document_query_chromadb.py), [document_visualizing_embeddings.py](RAG/document_visualizing_embeddings.py) | [`qwen3-embedding:4b`](https://ollama.com/library/qwen3-embedding:4b) |
| [document_vector_database.py](RAG/document_vector_database.py), [document_vector_similarity.py](RAG/document_vector_similarity.py) | No model for the active TF-IDF code. The former has a disabled `text-embedding-ada-002` experiment; that is a hosted OpenAI model, not an Ollama download. |

Install [Node.js LTS](https://nodejs.org/en/download) for the `npx` examples. They download their servers automatically on first run; to cache the two root packages ahead of time:

```powershell
npm cache add @modelcontextprotocol/server-filesystem
npm cache add @modelcontextprotocol/server-sequential-thinking
```

For the three multi-MCP scripts, create `C:/junk` on Windows (`New-Item -ItemType Directory -Force C:/junk`) or change the hard-coded paths to a writable folder on the new laptop.

## Bundled AI Agent Workflows examples

Use the [extracted copy](AI-Agent-Workflows-main/AI-Agent-Workflows-main/README.md); the ZIP doesn't need a separate setup. Use a **separate virtual environment** so the book examples keep their pinned MCP 1.x version for `FastMCP`.

```powershell
# Start from a fresh terminal at the outer repo root.
cd AI-Agent-Workflows-main/AI-Agent-Workflows-main
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Fill in OPENAI_API_KEY and, for Brave Search examples, BRAVE_API_KEY.
python -m dotenv run -- python chapter_02/01_first_agent.py
```

The [pinned requirements](AI-Agent-Workflows-main/AI-Agent-Workflows-main/requirements.txt) install the Agents SDK with visualization support, OpenAI, Pydantic, dotenv CLI, MCP CLI, uv/`uvx`, typing-extensions, NumPy, scikit-learn, Plotly, Matplotlib, ChromaDB, tiktoken, Phoenix/OpenInference, FastAPI, Uvicorn, Requests, and the lint tools. The Chapter 8 web proxy's [own requirements](AI-Agent-Workflows-main/AI-Agent-Workflows-main/chapter_08/microservices/web/requirements.txt) also pin HTTPX.

| Examples | Extra setup |
| --- | --- |
| MCP examples (Chapters 3–6, 9–11 and bonus demos) | Install Node.js 20+ for `npx`. From the bundled repo root run `python tools/check_repo.py --servers` to prefetch the pinned filesystem, memory, sequential-thinking, Brave Search, and `chroma-mcp` servers. Local SSE clients need their matching server script running first. |
| Chapter 4 agent graphs | Install [Graphviz](https://graphviz.org/download/) and make sure `dot -V` works. |
| Chapter 6 hybrid memory | Run `python -m dotenv run -- python chapter_06/02_RAG_agent_vector.py` first to build the Chroma store. Chroma downloads its default embedding model automatically. |
| Phoenix tracing (Chapters 7, 8 and 11) | Run `phoenix serve` in a separate terminal (the manifest installs the server on Python 3.12+), or `docker run --rm -p 6006:6006 -p 4317:4317 arizephoenix/phoenix:latest`. |
| Chapter 8 browser demos | Use a browser and mic access for voice. The pages load `@openai/agents-realtime@0.0.17` from a CDN; no npm install. The standalone samples need an ephemeral OpenAI token; the sample shell snippets that use `jq` need [jq](https://jqlang.org/download/). |
| Chapter 8 image app and microservices | See the [image app Docker commands](AI-Agent-Workflows-main/AI-Agent-Workflows-main/chapter_08/README_DOCKER.md). For the microservices, install [Docker](https://www.docker.com/get-started/), copy `.env.example` to `.env` inside `chapter_08/microservices`, set `OPENAI_API_KEY`, and run `docker compose up --build` there. The images install each service's requirements. |
| Extras: A2A consumer | Uses Requests (already installed) and expects a separate A2A server at `http://localhost:8080`. The consumer does not start that server. |

**Hosted models (no local install):** `gpt-4.1`, `gpt-4o`, `gpt-5-mini`, `gpt-5.1`, `gpt-5.2`, `o3`, `text-embedding-ada-002`, `text-embedding-3-small`, `gpt-image-1`, `gpt-image-1.5`, `gpt-4o-mini-transcribe`, and `gpt-4o-realtime-preview-2025-06-03`. These are the IDs referenced by the bundled code/config; older examples may need a supported replacement for the model or endpoint. The bundled `.env.example` sets `OPENAI_DEFAULT_MODEL=gpt-5.1` for agents that don't specify one.
