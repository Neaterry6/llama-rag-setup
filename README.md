# llama-rag-setup

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/) [![Ollama](https://img.shields.io/badge/runs%20on-Ollama-black.svg)](https://ollama.com) [![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE) [![No dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](pyproject.toml)

**Chat with your own documents, fully local.** Chunk your `.txt`/`.md` files, embed them with Ollama's `nomic-embed-text`, search by meaning, and get answers from a local Llama model **with citations** - no cloud, no API keys, your documents never leave the machine.

## Quickstart

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
pip install git+https://github.com/Neaterry6/llama-rag-setup

llama-rag index ./docs -o index.json
llama-rag search "how does deployment work"
llama-rag ask "How do I deploy the app?"
llama-rag stats

# Offline demo (hash embeddings, no Ollama needed):
llama-rag --mock index examples -o /tmp/index.json
llama-rag --mock search "local AI privacy" --index /tmp/index.json
```

## How it works

1. **Chunk** - documents split into ~1200-char chunks with 200-char overlap, cut on sentence boundaries
2. **Embed** - each chunk embedded by `nomic-embed-text` via Ollama's `/api/embeddings`, saved to a plain JSON index you can inspect/backup
3. **Retrieve** - your question is embedded and matched by cosine similarity (top-k)
4. **Answer** - the local chat model answers **from the retrieved context only** and cites sources like `[1]`

## Commands

```bash
llama-rag index <file-or-folder> [-o index.json] [--size N] [--overlap N]
llama-rag search "query" [--index index.json] [--top-k 4]
llama-rag ask "question" [--index index.json] [--top-k 4]
llama-rag stats
```

Env: `OLLAMA_HOST`, `OLLAMA_MODEL` (default `llama3.1:8b`), `OLLAMA_EMBED_MODEL` (default `nomic-embed-text`). On 8 GB RAM use `--model llama3.2:3b`.

## Honest limits

The index is a JSON file with brute-force cosine search - perfect for personal docs (thousands of chunks), not a million-document vector database. Answer quality depends on the chat model; small models cite less reliably.

## The Llama / Ollama suite

| Repo | What it does |
|---|---|
| [ollama-agent-setup](https://github.com/Neaterry6/ollama-agent-setup) | Install Ollama, pick models for your RAM, custom agent Modelfiles, Docker |
| [llama-agent-cli](https://github.com/Neaterry6/llama-agent-cli) | Chat + agent CLI with tools and memory, powered by Ollama |
| [llama-model-router](https://github.com/Neaterry6/llama-model-router) | Route tasks to the right local model, OpenAI-compatible proxy |
| [llama-rag-setup](https://github.com/Neaterry6/llama-rag-setup) | Chat with your own docs - local embeddings + retrieval |

Start with **ollama-agent-setup**, then add the others as you need them.

## Development

```bash
python3 -m unittest discover -s tests -v   # mock embeddings, no server needed
```

MIT licensed.
