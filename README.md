<p align="center"><img src="static/favicon.svg" width="88" alt="Hades logo: an all-seeing eye"></p>

# Hades: a local research assistant for your own documents

Hades answers questions about your papers, reports and notes **with citations to the exact page**. It runs entirely on your own machine. Documents, search index and language model all stay local, and nothing leaves your computer unless you switch on web search for a question.

It is built to say **"I couldn't find this"** instead of making something up, and to show you when a sentence isn't backed by your sources.

![Answering a question with page-level citations](docs/images/screenshot-answer.png)

## Features

- **Grounded answers.** Every sentence cites the passage it came from. Click a citation to read the passage or open the PDF at that page.
- **Hallucination checks.** Irrelevant questions are refused without calling the LLM. Invented citations are removed, and sentences the sources don't support are highlighted (see [how answers stay grounded](#how-answers-stay-grounded)).
- **Persistent library.** Everything you upload is stored in a local database and searched together, whether you added it today or months ago.
- **Time-aware.** Ask "what did I upload yesterday?", or "what do the papers I added this week say about attention?"
- **Document summaries.** Each document gets an Overview / Approach / Key points / Limitations summary, cited and verified, written in the background.
- **Hybrid search.** BM25 keyword search plus semantic vectors, fused and reranked by a cross-encoder.
- **Practical.** PDF, TXT, Markdown and DOCX; drag-and-drop upload; duplicate detection; per-document filtering; streaming answers; a CLI for bulk imports.
- **Optional web search.** Off by default; web results are labelled separately and never mixed silently with your documents.

| Document summaries | Library awareness and refusals |
|---|---|
| ![A cited, verified document summary](docs/images/screenshot-summary.png) | ![Listing uploads and refusing an off-topic question](docs/images/screenshot-library.png) |

## Quick start

You need Linux or macOS, Python 3.11+, and [Ollama](https://ollama.com).

```bash
git clone <this-repo-url> hades && cd hades
ollama pull qwen2.5:3b     # the default model (~1.9 GB)
./start.sh                 # first run creates a virtualenv and installs dependencies
```

Open <http://127.0.0.1:8000> and drop in a PDF. To try it straight away, upload the fictional sample documents in [`examples/`](examples/).

The first start downloads three small models from Hugging Face (about 300 MB in total): an embedder, a reranker and a claim verifier. After that everything works offline.

To import a whole folder from the command line (with the server stopped):

```bash
venv/bin/python -m app.cli ingest ~/papers
```

## How answers stay grounded

![Five safeguards against made-up answers](docs/images/grounding.svg)

1. **Evidence gate.** A cross-encoder scores every retrieved passage. If none clears the relevance threshold, the answer is "not found" and the LLM is never called.
2. **Constrained prompt.** The model sees only numbered passages, must cite each sentence, and runs at temperature 0 with an explicit context window (Ollama otherwise silently truncates long prompts). A worked example in the prompt keeps small models on format.
3. **Citation check.** Citations to sources that don't exist are removed and reported.
4. **Claim verification.** A natural-language-inference model checks each cited sentence against the passage it cites, which also catches sentences that *contradict* the source. If the model leaves a factual sentence uncited, Hades adds a citation to the passage that supports it, or highlights the sentence if no passage does.
5. **Transparency.** Each answer shows a grounding label, the evidence strength, and the source passages linked to their pages.

Questions about the library itself ("what did I upload today?") are answered straight from the database, with no LLM involved.

**Limits.** No RAG system can guarantee zero hallucinations, and Hades doesn't claim to. The checks make unsupported claims rare and visible instead of silent, but they aren't perfect:

- The verifier can miss subtle errors, such as a correct number attached to the wrong group.
- It sometimes highlights fair paraphrases.

Treat a highlight as "check this", not "this is wrong".

## Architecture

![How Hades works](docs/images/architecture.svg)

| Component | Choice |
|---|---|
| API and UI | FastAPI; vanilla HTML/CSS/JS (no build step, no external requests) |
| Metadata and keyword search | SQLite with FTS5 (BM25), the source of truth |
| Vector search | ChromaDB, embeddings keyed by chunk id |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Claim verifier | `cross-encoder/nli-deberta-v3-xsmall` |
| LLM | Any Ollama model; default `qwen2.5:3b` |
| PDF parsing | PyMuPDF, keeping page numbers |

```
app/
  main.py          FastAPI app factory, security middleware
  api/             REST endpoints: documents, summaries, chat (NDJSON stream), health
  ingest.py        upload validation → hashing → background indexing → crash recovery
  extract.py       PDF / DOCX / text extraction with page numbers
  chunking.py      sentence-aware chunking with overlap
  db.py            SQLite store and schema migrations
  vectors.py       ChromaDB vector index
  ml.py            embedder, reranker, claim verifier
  retrieval.py     hybrid search, rank fusion, reranking, evidence gate
  answer.py        prompting, citation checks, claim verification
  library.py       upload-time scoping and the library catalog
  summarize.py     background per-document summaries
  llm.py           Ollama client with priority and cancellation
  cli.py           command-line interface
static/            the web UI
tests/             pytest suite (fake models: runs offline in seconds)
examples/          fictional sample documents to try Hades with
```

All data lives in `storage/`: the original files, `library.sqlite3` and `vectors/`. Back up that folder to back up your library. It is git-ignored.

## Usage notes

- **Restrict a question.** Tick documents in the sidebar, or mention a time ("papers I uploaded yesterday"). Supported phrases include *today*, *yesterday*, *N days ago*, *last N days*, *this/last week*, *this month* and dates like *2026-12-01*.
- **Follow-up questions** use the previous question for context.
- **Summaries** are written in the background after indexing. They pause whenever you ask a question, and resume after a restart or once Ollama becomes reachable.
- **CLI:** `ingest`, `list`, `ask`, `summary`, `summarize`, `delete`. Run `python -m app.cli --help`. The CLI and the server can't use the same library at the same time; a lock prevents it.

## Configuration

Every setting in [`app/config.py`](app/config.py) can be overridden with a `PKS_` environment variable or a `.env` file (see [`.env.example`](.env.example)).

| Variable | Default | Notes |
|---|---|---|
| `PKS_LLM_MODEL` | `qwen2.5:3b` | Any Ollama model. Larger models (e.g. `llama3.1`) give better answers but need a capable GPU |
| `PKS_STORAGE_DIR` | `./storage` | Where the library lives |
| `PKS_PORT` | `8000` | |
| `PKS_MIN_RELEVANCE` | `0.1` | Raise it for stricter "not found" behaviour |
| `PKS_TOP_K` | `6` | Passages given to the model per question |
| `PKS_AUTO_SUMMARIZE` | `true` | Write a summary for every new document |
| `PKS_VERIFIER_MODEL` | `cross-encoder/nli-deberta-v3-xsmall` | Set it empty to disable claim verification |
| `PKS_ML_DEVICE` | `cpu` | Device for the embedder, reranker and verifier. The GPU is left to the LLM |

## Privacy and security

- The server listens on `127.0.0.1` only. It rejects requests whose `Host` header isn't localhost, which blocks DNS-rebinding attacks from websites open in your browser.
- Uploads are validated by size, extension and file signature, and stored under their content hash, so filenames can never escape the storage folder.
- ChromaDB telemetry is disabled and the UI loads no external resources.
- The only outgoing network calls are optional per-question web search and the one-time model downloads.

## Troubleshooting

**Answers take 30 seconds or more.** Ollama is probably running on the CPU. `ollama ps` can report "100% GPU" even when CUDA failed to initialise, so check the log:

```bash
journalctl -u ollama -n 200 | grep -i cuda   # "failed to initialize CUDA" = CPU fallback
sudo systemctl restart ollama                 # often enough on hybrid-graphics laptops
```

On hybrid-graphics laptops the NVIDIA GPU may be powered down when Ollama starts. `sudo systemctl enable --now nvidia-persistenced` keeps it available.

**"Model not installed".** Run `ollama pull <model>`; the UI's status line shows which model is expected.

**A scanned PDF is rejected.** OCR isn't supported yet. Run the file through a tool such as [OCRmyPDF](https://github.com/ocrmypdf/OCRmyPDF) first.

## Development

```bash
python -m venv venv && venv/bin/pip install -r requirements-dev.txt
venv/bin/python -m pytest          # 100+ tests, no Ollama or GPU needed
venv/bin/ruff check . && venv/bin/ruff format --check .
```

CI runs the linters and tests on every push (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

## Roadmap

- Section-aware indexing (chapter/section paths on every chunk, section-scoped questions)
- Section-by-section summaries for long documents
- OCR for scanned PDFs

## License

[MIT](LICENSE)
