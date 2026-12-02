import unittest

from retrievalvectorsdb.vector_store import VectorStore, _tokenize


class VectorStoreTokenizationTests(unittest.TestCase):
    def test_timestamps_match_with_or_without_fractional_seconds(self):
        self.assertIn("17:50:09.815", _tokenize("17:50:09.815"))
        self.assertIn("17:50:09", _tokenize("17:50:09.815"))
        self.assertIn("17:50:09", _tokenize("17:50:09?"))
        self.assertIn("2021-04-28", _tokenize("2021-04-28"))

    def test_sparse_search_prefers_the_matching_fractional_second(self):
        chunks = [
            "2021-04-28 17:50:09.815 cinder volume manager heartbeat failed",
            "2021-04-28 17:50:09.455 cinder volume manager heartbeat failed",
            "2021-04-28 17:55:09.815 glance image metadata request completed",
            "2021-04-28 18:00:09.815 cinder volume audit started",
        ]
        store = VectorStore()
        store.build(chunks, [[0.0] * 384 for _ in chunks])

        results = store.search_sparse(
            "2021-04-28 17:50:09.815 cinder volume manager heartbeat failed",
            top_k=1,
        )

        self.assertEqual(results[0][0], chunks[0])

    def test_sparse_search_prefers_the_matching_second(self):
        chunks = [
            "2021-04-28 17:50:09.815 cinder volume manager heartbeat failed",
            "2021-04-28 17:51:09.815 cinder volume manager heartbeat failed",
            "unrelated image service started successfully",
        ]
        store = VectorStore()
        store.build(chunks, [[0.0] * 384 for _ in chunks])

        results = store.search_sparse(
            "2021-04-28 17:50:09 cinder volume manager heartbeat failed",
            top_k=1,
        )

        self.assertEqual(results[0][0], chunks[0])


if __name__ == "__main__":
    unittest.main()
