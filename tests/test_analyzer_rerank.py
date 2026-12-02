import unittest
from unittest.mock import patch

from analyzevectors.analyzer import LogAnalyzer


class FixedReranker:
    def predict(self, pairs):
        return [0.9, 0.8, 0.1]


class LogAnalyzerRerankTests(unittest.TestCase):
    def test_rerank_blends_cross_encoder_and_hybrid_scores(self):
        analyzer = LogAnalyzer(vector_store=None, embedder=None)
        candidates = [
            ("cross-encoder favorite", 0.2),
            ("hybrid favorite", 0.9),
            ("low ranked", 0.1),
        ]

        with patch.object(analyzer, "_get_reranker", return_value=FixedReranker()):
            results = analyzer.rerank("query", candidates)

        self.assertEqual(results[0], ("hybrid favorite", 0.8))


if __name__ == "__main__":
    unittest.main()
