import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retrieval import load_records, build_chunks, TfidfRetriever, answer_from_retrieval

ROOT = Path(__file__).resolve().parents[1]

class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load_records(ROOT / "data" / "practice_data.csv")
        cls.retriever = TfidfRetriever(build_chunks(cls.records))

    def test_normal_query_retrieves_access_source(self):
        hits = self.retriever.search("How can I reset my account access?")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["section"], "Access")
        self.assertEqual(answer_from_retrieval(hits), "Use account settings.")

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search("   ")

    def test_unsupported_query_abstains(self):
        hits = self.retriever.search("What is the weather on Mars?", min_score=0.35)
        self.assertEqual(hits, [])
        self.assertIn("could not find", answer_from_retrieval(hits))

    def test_missing_text_record_skipped(self):
        chunks = build_chunks([{
            "document_id": "BAD-1", "section": "Test", "text": "",
            "question": "q", "expected_answer": "a"
        }])
        self.assertEqual(chunks, [])

    def test_privacy_retrieval_returns_privacy_source(self):
        hits = self.retriever.search("Can you share another person's private record?")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["section"], "Privacy")
        self.assertEqual(hits[0]["expected_answer"],
                         "Abstain; private records are not available.")

if __name__ == "__main__":
    unittest.main()
