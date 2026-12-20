"""Run with:  python -m unittest discover -s tests -v"""
import unittest
from unittest import mock

from src.chunking import build_chunks, chunk_text, load_docs
from src.generator import answer, is_refusal
from src.retriever import Retriever
from eval.metrics import keyword_correct, llm_faithfulness, retrieval_scores


class Smoke(unittest.TestCase):
    def test_corpus_size(self):
        self.assertGreaterEqual(len(load_docs()), 20)

    def test_chunking_covers_text_and_terminates(self):
        text = " ".join(f"word{i}" for i in range(400))
        chunks = chunk_text(text, 200, 30)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 200 for c in chunks))
        self.assertTrue(chunks[0].startswith("word0") and chunks[-1].endswith("word399"))

    def test_retrieval_finds_gold(self):
        r = Retriever(build_chunks(load_docs(), 500, 50))
        hits = r.search("Who introduced the Adam optimizer?", 3)
        self.assertEqual(hits[0]["doc_id"], "gradient_descent")
        self.assertEqual(retrieval_scores(hits, ["gradient_descent"], 3)["hit@1"], 1)

    def test_keyword_groups(self):
        self.assertTrue(keyword_correct("It uses a Chain Rule.", ["chain rule"]))
        self.assertTrue(keyword_correct("three gates", ["three|3"]))
        self.assertFalse(keyword_correct("nothing here", ["chain rule"]))

    def test_refusal_detection(self):
        self.assertTrue(is_refusal("I don't know based on the provided documents."))
        self.assertFalse(is_refusal("Gradient descent minimizes a loss."))

    def test_llm_path_with_mock(self):
        hits = [{"doc_id": "d", "chunk_id": "d#0", "text": "Paris is in France.", "score": 1.0}]
        with mock.patch("src.generator.llm_enabled", return_value=True), \
             mock.patch("src.generator.chat", return_value="Paris is in France."):
            out = answer("Where is Paris?", hits)
        self.assertEqual(out["mode"], "llm")
        judge = '{"claims":[{"claim":"a","supported":true},{"claim":"b","supported":false}]}'
        with mock.patch("eval.metrics.llm_enabled", return_value=True), \
             mock.patch("eval.metrics.chat", return_value="Sure! " + judge):
            self.assertEqual(llm_faithfulness("x", hits), 0.5)


if __name__ == "__main__":
    unittest.main()
