# Local RAG: chunk -> embed (Ollama nomic-embed-text) -> cosine search -> cited chat.
import hashlib, json, math, pathlib, re, urllib.request

def chunk_text(text, size=1200, overlap=200):
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text: return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
            if cut > start + size // 2: end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text): break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]

def load_documents(path):
    root = pathlib.Path(path)
    files = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if p.suffix.lower() in (".txt", ".md", ".markdown"))
    return [(str(p), p.read_text(errors="replace")) for p in files]

def hash_embed(text, dims=128):
    # Deterministic offline embedding for demos/tests. Real use: nomic via Ollama.
    vec = [0.0] * dims
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        h = int(hashlib.sha256(word.encode()).hexdigest(), 16)
        vec[h % dims] += 1.0
    return vec

class OllamaEmbedder:
    def __init__(self, base_url="http://localhost:11434", model="nomic-embed-text", transport=None):
        self.base_url, self.model, self.transport = base_url.rstrip("/"), model, transport
    def embed(self, text):
        if self.transport: return self.transport(text)
        req = urllib.request.Request(self.base_url + "/api/embeddings",
            data=json.dumps({"model": self.model, "prompt": text}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read().decode())["embedding"]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0

class Index:
    def __init__(self, embedder):
        self.embedder, self.entries = embedder, []
    def add_documents(self, docs, size=1200, overlap=200):
        for source, text in docs:
            for i, chunk in enumerate(chunk_text(text, size, overlap)):
                self.entries.append({"source": source, "chunk": i, "text": chunk,
                                     "embedding": self.embedder.embed(chunk)})
        return len(self.entries)
    def save(self, path):
        pathlib.Path(path).write_text(json.dumps({"entries": self.entries}))
    @classmethod
    def load(cls, path, embedder):
        idx = cls(embedder)
        idx.entries = json.loads(pathlib.Path(path).read_text())["entries"]
        return idx
    def search(self, query, top_k=4):
        q = self.embedder.embed(query)
        scored = sorted(self.entries, key=lambda e: cosine(q, e["embedding"]), reverse=True)
        return [{"source": e["source"], "chunk": e["chunk"], "text": e["text"],
                 "score": round(cosine(q, e["embedding"]), 4)} for e in scored[:top_k]]

def ask(index, question, chat_fn, top_k=4):
    hits = index.search(question, top_k)
    context = "\n\n".join(f"[{i+1}] ({h['source']}) {h['text']}" for i, h in enumerate(hits))
    prompt = ("Answer using only the context below. Cite sources like [1]. "
              "If the context does not contain the answer, say so.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    return {"answer": chat_fn(prompt), "sources": hits}
