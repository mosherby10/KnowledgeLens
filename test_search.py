import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from embedding import TfidfEmbedder
from rag import RAGEngine, answer_question, chunk_documents
from vector_search import HNSWIndex, exact_search


class SearchTests(unittest.TestCase):
    def test_exact_search_ranking(self):
        vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]])
        results = exact_search(np.array([1.0, 0.0]), vectors, 2)
        self.assertEqual([item[0] for item in results], [0, 2])
        self.assertGreater(results[0][1], results[1][1])

    def test_hnsw_returns_unique_ranked_results(self):
        rng = np.random.default_rng(7)
        vectors = rng.normal(size=(40, 8))
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        index = HNSWIndex(vectors, M=6, seed=7)
        results = index.search(vectors[3], k=5, ef=20)
        identifiers = [item[0] for item in results]
        scores = [item[1] for item in results]
        self.assertEqual(len(results), 5)
        self.assertEqual(len(set(identifiers)), 5)
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(level >= 0 for level in index.levels))
        self.assertEqual(len(index.levels), len(vectors))

    def test_chunking_keeps_heading_and_overlap(self):
        documents = [{
            "source_path": "lab/test.md",
            "text": "# Main Heading\n\n" + " ".join(f"word{i}" for i in range(25))
        }]
        chunks = chunk_documents(documents, chunk_size=10, overlap=2)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(item["text"].strip() for item in chunks))
        self.assertEqual(chunks[0]["heading"], "Main Heading")
        first_words = chunks[0]["text"].split()
        second_words = chunks[1]["text"].split()
        self.assertEqual(first_words[-2:], second_words[:2])
        self.assertEqual(len({item["chunk_id"] for item in chunks}), len(chunks))

    def test_citations_refer_to_retrieved_chunks(self):
        documents = [{
            "source_path": "lab02/README.md",
            "text": "# Buffer Pool\n\nThe buffer pool uses LRU and Clock replacement policies."
        }]
        chunks = chunk_documents(documents, 30, 5)
        embedder = TfidfEmbedder().fit([item["text"] for item in chunks])
        vectors = embedder.transform([item["text"] for item in chunks])
        query = embedder.transform_one("Which replacement policies does the buffer pool use?")
        results = exact_search(query, vectors, 3)
        retrieved = []
        for index, score in results:
            item = dict(chunks[index])
            item["score"] = score
            retrieved.append(item)
        answer = answer_question("Which replacement policies does the buffer pool use?", retrieved, 0.0, 0.4)
        self.assertTrue(answer["supported"])
        self.assertTrue(answer["citations"])
        retrieved_by_id = {item["chunk_id"]: item for item in retrieved}
        for sentence, chunk_id in re.findall(r"([^\[]+?) \[(chunk_\d+)\]", answer["answer"]):
            self.assertIn(chunk_id, retrieved_by_id)
            self.assertIn(sentence.strip(), retrieved_by_id[chunk_id]["text"])

    def test_rag_abstains_without_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            docs = Path(folder) / "lab01"
            docs.mkdir()
            (docs / "README.md").write_text("# Buffer Pool\n\nThe buffer pool stores pages in memory.", encoding="utf-8")
            engine = RAGEngine(folder, chunk_size=30, overlap=5, min_similarity=0.03, min_coverage=0.6)
            retrieved = engine.retrieve("What is the capital of Japan?", k=5)
            answer = engine.answer("What is the capital of Japan?", retrieved)
            self.assertFalse(answer["supported"])
            self.assertEqual(answer["citations"], [])
            self.assertIn("Insufficient evidence", answer["answer"])


    def test_multi_part_question_answers_both_parts(self):
        question = (
            "How does a transaction snapshot determine the visible committed version, "
            "and how does ARIES redo updates and undo uncommitted work?"
        )

        retrieved = [
            {
                "chunk_id": "chunk_0001",
                "source_path": "lab07/README.md",
                "score": 0.9,
                "text": "A read returns the latest committed version whose sequence "
                        "is less than or equal to the saved snapshot."
            },
            {
                "chunk_id": "chunk_0002",
                "source_path": "lab08/README.md",
                "score": 0.8,
                "text": "ARIES uses a log to redo committed work and undo "
                        "uncommitted work."
            }
        ]

        answer = answer_question(
            question,
            retrieved,
            min_similarity=0.0,
            min_coverage=0.4
        )

        self.assertTrue(answer["supported"])
        self.assertIn("committed version", answer["answer"])
        self.assertIn("saved snapshot", answer["answer"])
        self.assertIn("redo committed work", answer["answer"])
        self.assertIn("undo uncommitted work", answer["answer"])
        self.assertEqual(
            set(answer["citations"]),
            {"chunk_0001", "chunk_0002"}
        )


    def test_multi_part_question_keeps_context(self):
        question = (
            "How does a transaction snapshot determine the visible committed version, "
            "and how does ARIES redo updates and undo uncommitted work?"
        )

        retrieved = [
            {
                "chunk_id": "chunk_0001",
                "source_path": "lab07/README.md",
                "score": 0.9,
                "text": "A read first checks the transaction pending writes. "
                        "Otherwise, it returns the latest committed version whose "
                        "sequence is less than or equal to the saved snapshot."
            },
            {
                "chunk_id": "chunk_0002",
                "source_path": "lab08/README.md",
                "score": 0.8,
                "text": "Real systems choose steal and no-force. "
                        "They pay for that freedom with a log that can redo "
                        "committed work and undo uncommitted work."
            }
        ]

        answer = answer_question(question, retrieved, 0.0, 0.4)

        self.assertTrue(answer["supported"])
        self.assertIn("A read first checks", answer["answer"])
        self.assertIn("Otherwise, it returns", answer["answer"])
        self.assertIn("Real systems choose", answer["answer"])
        self.assertIn("They pay for that freedom", answer["answer"])
        self.assertEqual(
            set(answer["citations"]),
            {"chunk_0001", "chunk_0002"}
        )


if __name__ == "__main__":
    unittest.main()
