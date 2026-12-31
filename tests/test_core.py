import sys, pathlib, unittest, tempfile, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from llama_rag.core import Index, OllamaEmbedder, hash_embed, chunk_text, cosine, ask
def mock_index():
    idx = Index(OllamaEmbedder(transport=lambda t: hash_embed(t)))
    idx.add_documents([("cats.md", "Cats sleep for sixteen hours a day. Cats groom themselves often."),
                       ("dogs.md", "Dogs need daily walks and training. Dogs are loyal companions.")])
    return idx
class T(unittest.TestCase):
    def test_chunking(self):
        chunks = chunk_text("word " * 500, size=200, overlap=50)
        self.assertGreater(len(chunks), 3); self.assertTrue(all(chunks))
        self.assertEqual(chunk_text("   "), [])
    def test_cosine(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)
    def test_search_finds_relevant_doc(self):
        hits = mock_index().search("how long do cats sleep", top_k=1)
        self.assertEqual(hits[0]["source"], "cats.md")
    def test_index_save_load_and_ask(self):
        idx = mock_index()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "index.json"); idx.save(p)
            loaded = Index.load(p, OllamaEmbedder(transport=lambda t: hash_embed(t)))
            self.assertEqual(len(loaded.entries), len(idx.entries))
        out = ask(idx, "cats sleep", chat_fn=lambda prompt: "answer [1]")
        self.assertEqual(out["answer"], "answer [1]"); self.assertTrue(out["sources"])
if __name__ == "__main__": unittest.main()
