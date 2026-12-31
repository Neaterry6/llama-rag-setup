import argparse, json, os, sys, urllib.request
from .core import Index, OllamaEmbedder, hash_embed, load_documents, ask

def main(argv=None):
    ap = argparse.ArgumentParser(prog="llama-rag", description="Chat with your docs, fully local via Ollama")
    ap.add_argument("--url", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    ap.add_argument("--embed-model", default=os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text"))
    ap.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"))
    ap.add_argument("--mock", action="store_true", help="offline hash embeddings + mock answers (demo/tests)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index", help="index a file or folder of .txt/.md docs")
    i.add_argument("path"); i.add_argument("-o", "--out", default="index.json")
    i.add_argument("--size", type=int, default=1200); i.add_argument("--overlap", type=int, default=200)
    s = sub.add_parser("search", help="semantic search over the index")
    s.add_argument("query", nargs="+"); s.add_argument("--index", default="index.json"); s.add_argument("--top-k", type=int, default=4)
    a = sub.add_parser("ask", help="ask a question, answer cites your docs")
    a.add_argument("question", nargs="+"); a.add_argument("--index", default="index.json"); a.add_argument("--top-k", type=int, default=4)
    st = sub.add_parser("stats", help="index statistics"); st.add_argument("--index", default="index.json")
    args = ap.parse_args(argv)
    embedder = OllamaEmbedder(args.url, args.embed_model,
                              transport=(lambda t: hash_embed(t)) if args.mock else None)
    if args.cmd == "index":
        idx = Index(embedder)
        n = idx.add_documents(load_documents(args.path), args.size, args.overlap)
        idx.save(args.out); print(f"indexed {n} chunks -> {args.out}")
    elif args.cmd == "stats":
        idx = Index.load(args.index, embedder)
        print(f"{len(idx.entries)} chunks from {len({e['source'] for e in idx.entries})} files")
    elif args.cmd == "search":
        idx = Index.load(args.index, embedder)
        for h in idx.search(" ".join(args.query), args.top_k):
            print(f"{h['score']:.3f}  {h['source']}#{h['chunk']}  {h['text'][:120]}")
    elif args.cmd == "ask":
        idx = Index.load(args.index, embedder)
        def chat(prompt):
            if args.mock: return "[mock answer] Based on the context: " + prompt.split("Question:")[-1].strip()
            req = urllib.request.Request(args.url.rstrip("/") + "/api/chat",
                data=json.dumps({"model": args.model, "stream": False,
                                 "messages": [{"role": "user", "content": prompt}]}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read().decode())["message"]["content"]
        out = ask(idx, " ".join(args.question), chat, args.top_k)
        print(out["answer"]); print("\nSources:")
        for i, h in enumerate(out["sources"], 1):
            print(f"[{i}] {h['source']}#{h['chunk']} (score {h['score']})")
    return 0
if __name__ == "__main__":
    sys.exit(main())
