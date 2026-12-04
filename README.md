\# Local AI Reasoning \& Continual Learning Bot



!\[Python](https://img.shields.io/badge/Python-3.10%2B-blue)

!\[Ollama](https://img.shields.io/badge/LLM-Ollama%20(qwen2.5%3A7b)-black)

!\[Storage](https://img.shields.io/badge/Memory-SQLite%20%2B%20NumPy-green)

!\[Tests](https://img.shields.io/badge/Tests-pytest-orange)



A local-first conversational AI assistant built in Python that combines \*\*structured multi-step reasoning\*\* with \*\*persistent, continual learning (RAG)\*\*—engineered to run smoothly on consumer hardware (\*\*16 GB RAM, CPU-only\*\*) with zero cloud APIs and zero heavy LLM frameworks.



\---



\## Key Features



\* \*\*Continual Learning Memory:\*\* Ingest raw notes or local `.txt`/`.md` files on the fly with `/learn`. Knowledge is chunked, embedded locally (`all-MiniLM-L6-v2`, \~90 MB RAM), deduplicated via SHA-256, and persisted in SQLite.

\* \*\*Structured Reasoning:\*\* Pairs a quantized local LLM (`qwen2.5:7b` via Ollama, \~4.7 GB RAM) with a step-by-step reasoning system prompt and automatic semantic retrieval.

\* \*\*Lightweight \& Framework-Free:\*\* Built directly on `sqlite3`, `numpy`, `requests`, and `sentence-transformers`—keeping total memory footprint under \~6.5 GB RAM.

\* \*\*Production Guardrails:\*\* Includes file-size caps (2 MB), extension whitelisting, zero-norm cosine similarity protection, embedding dimension validation, HTTP timeouts, and strict context-window budgeting.

\* \*\*100% Offline Testable:\*\* Uses Python `Protocol` abstractions (`Embedder`, `LLMClient`) so the `pytest` suite runs deterministically in milliseconds without needing a live Ollama server.



\---



\## Architecture



```mermaid

flowchart TD

&#x20;   U\[User CLI Input] --> P{Command Router}

&#x20;   P -->|/learn| ING\[Ingestion \& Chunker]

&#x20;   ING --> EMB1\[Local Embedder: all-MiniLM-L6-v2]

&#x20;   EMB1 --> DB\[(SQLite WAL + Float32 Blobs)]



&#x20;   P -->|Chat Query| EMB2\[Local Embedder: all-MiniLM-L6-v2]

&#x20;   EMB2 --> RET\[NumPy Cosine Retriever]

&#x20;   DB --> RET

&#x20;   RET -->|Top-K Relevant Facts| CTX\[Context \& Budget Manager]

&#x20;   HIST\[Sliding Window History] --> CTX

&#x20;   CTX -->|System Prompt + Memory + History| LLM\[Ollama HTTP Client: qwen2.5:7b]

&#x20;   LLM -->|Reasoned Response| U

```



\---



\## Quick Start (Windows / PowerShell)



\### 1. Install Ollama \& Pull the Local Model

```powershell

\# Install Ollama

winget install Ollama.Ollama



\# Refresh PATH in the current terminal (or restart VS Code completely)

$env:Path = \[System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + \[System.Environment]::GetEnvironmentVariable("Path","User")



\# Verify and pull the 4-bit quantized reasoning model (\~4.7 GB)

ollama --version

ollama pull qwen2.5:7b

```



\### 2. Clone \& Install Python Dependencies

```powershell

git clone \[https://github.com/](https://github.com/kineticsattu)/local-ai-reasoning-bot.git

cd local-ai-reasoning-bot



python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

pip install -r requirements.txt

```



\### 3. Run the Test Suite

```powershell

pytest -v test\_local\_ai\_bot.py

```



\### 4. Launch the Bot

```powershell

python local\_ai\_bot.py

```

\*(The first run automatically downloads the \~90 MB `all-MiniLM-L6-v2` embedding model.)\*



\---



\## Interactive CLI Commands



| Command | Description |

| :--- | :--- |

| `/learn <text>` | Chunk, embed, and store a new fact or note in SQLite |

| `/learn <file\_path>` | Safely ingest a local `.txt` or `.md` file (max 2 MB) |

| `/memory` | List the most recent stored knowledge records |

| `/forget <id>` | Delete a specific knowledge record by its numeric ID |

| `/clear` | Clear the active conversation history window |

| `/quit` | Close the SQLite connection cleanly and exit |



\---



\## Repository Structure



```text

local-ai-reasoning-bot/

├── local\_ai\_bot.py          # Core bot, SQLite/NumPy RAG store, Ollama client, CLI

├── test\_local\_ai\_bot.py     # Deterministic pytest suite with mocks

├── requirements.txt         # Python dependencies

├── .gitignore               # Excludes .venv/, \*.db, \_\_pycache\_\_/

└── README.md                # Project documentation

```



\---



\## Complexity \& Engineering Limits



\* \*\*Ingestion (`add\_text`):\*\* Time $O(C \\cdot E)$, Space $O(C \\cdot d)$ where $C$ is chunk count, $E$ is embedding inference time, and $d = 384$.

\* \*\*Semantic Search (`search`):\*\* Time $O(N \\cdot d + N \\log N)$, Space $O(N \\cdot d)$ for $N$ stored chunks (<15 ms for 10,000 chunks on CPU).

\* \*\*Context Assembly (`\_build\_messages`):\*\* Time and Space $O(H)$ bounded by `max\_history\_turns` and `MAX\_CONTEXT\_CHARS`.



\### Planned Improvements

\* Live token streaming (`"stream": true` in `OllamaClient`) for faster perceived response speed.

\* PDF and DOCX ingestion support in `KnowledgeStore.add\_file`.

\* Approximate Nearest Neighbor indexing (`sqlite-vec` or `hnswlib`) for scaling beyond 100,000+ chunks.



\---



\## Troubleshooting



\* \*\*`ollama` not recognized after install:\*\* Close and reopen your terminal/VS Code completely, or run the `$env:Path` refresh command in Step 1.

\* \*\*Verbose `# cleanup\[2] removing...` output during `pytest`:\*\* Run Python with `-E` to ignore shell-level `PYTHONVERBOSE` flags:

&#x20; ```powershell

&#x20; python -E -m pytest -v test\_local\_ai\_bot.py

&#x20; python -E local\_ai\_bot.py

&#x20; ```



\---



\## License



This project is open source. \*(Add a `LICENSE` file—such as the MIT License—directly on GitHub via \*\*Add file → Create new file → `LICENSE`\*\*.)\*

