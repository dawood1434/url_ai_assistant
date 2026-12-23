# URL AI Assistant

A small web app for asking questions about a web page. Paste an HTTP or HTTPS URL, let the app extract and index the page, then ask questions in a chat. Answers are grounded in the extracted page content, and the response streams into the browser.

## How it works

1. The app fetches the page and follows redirects, validating the destination at each hop.
2. It extracts readable text from HTML with Trafilatura.
3. It splits the text into chunks, creates local embeddings with FastEmbed, and stores them in an in-memory Chroma collection.
4. For each question, it retrieves relevant chunks and sends them with the conversation history to the configured Groq model.

Sessions and vector collections are held in memory. They are lost when the process restarts, and sessions are limited by `MAX_SESSIONS`.

## Requirements

- Python 3.11 or later
- A Groq API key
- Internet access for fetching pages and calling Groq; FastEmbed may download its embedding model the first time it runs

## Run locally

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m playwright install chromium --only-shell
```

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your-groq-api-key
LLM_MODEL=your-groq-chat-model
HELPER_MODEL=your-groq-query-rewrite-model
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
```

Start the development server:

```powershell
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. The interactive API documentation is at <http://127.0.0.1:8000/docs>.

## Configuration

Settings can be provided as environment variables or in `.env`. Environment variables take precedence.

| Variable | Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | empty | API key used by the Groq client |
| `LLM_MODEL` | empty | Model used to answer questions |
| `HELPER_MODEL` | empty | Model used to rewrite follow-up questions for search |
| `EMBEDDING_MODEL` | empty | FastEmbed model name; for example `BAAI/bge-small-en-v1.5` |
| `STUFF_THRESHOLD_TOKENS` | `20000` | Present in settings; the current process route indexes every page |
| `CHUNK_TOKENS` | `600` | Target chunk size for page indexing |
| `CHUNK_OVERLAP` | `80` | Overlap between adjacent chunks |
| `TOP_K` | `5` | Number of chunks retrieved for a question |
| `FETCH_TIMEOUT` | `15` | Page fetch timeout in seconds |
| `RENDER_TIMEOUT` | `8.0` | Seconds per browser attempt, excluding queue and cleanup. Set to 0 to disable. |
| `MAX_BYTES` | `10485760` | Maximum downloaded page size |
| `MAX_REDIRECTS` | `5` | Maximum redirects followed while fetching |
| `MAX_QUESTION_CHARS` | `1000` | Maximum question length |
| `HISTORY_TURNS` | `4` | Conversation turns retained for follow-up questions |
| `MAX_SESSIONS` | `200` | Maximum in-memory sessions retained |
| `RATE_LIMIT_PER_MIN` | `20` | Requests allowed per client IP per minute |

## API

- `GET /health` — health check.
- `POST /api/process` — fetches and indexes a page. JSON body: `{"url":"https://example.com"}`. Returns a session ID, page title, token count, and mode.
- `POST /api/chat` — streams an answer as plain text. JSON body: `{"session_id":"…","question":"What is this page about?"}`.
- `GET /debug/chunks` — returns chunks and the first eight embedding values for the latest indexed session; useful for local debugging.

The `/` route serves the browser chat UI, and `/docs` exposes FastAPI's interactive API documentation.

## Docker

Build and run the image from the project root:

```sh
docker build -f DockerFile -t url-ai-assistant .
docker run --rm -p 8000:8000 \
  -e PORT=8000 \
  -e GROQ_API_KEY=your-groq-api-key \
  -e LLM_MODEL=your-groq-chat-model \
  -e HELPER_MODEL=your-groq-query-rewrite-model \
  -e EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 \
  url-ai-assistant
```

Then open <http://localhost:8000>.

## Notes

- Sparse, repetitive or JavaScript-only HTML gets a second extraction attempt in headless Chromium. A single worker reuses the browser with a fresh context per page. Linked pages use the same fallback. The Docker build installs Chromium automatically.
- The renderer supports public GET requests for scripts, styles and data. It skips images, fonts, media, redirected resources and sign-in flows. Sites requiring authentication or other browser features may still fail.
- Only HTTP and HTTPS URLs on ports 80 and 443 are accepted. Non-public IP destinations are blocked, including after redirects.
- Rate limits and sessions are held in process memory, so they reset on restart and are not shared across multiple workers.
