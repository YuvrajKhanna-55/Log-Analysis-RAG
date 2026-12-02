import unittest

from evaluate_retrieval import calculate_metrics, find_relevant_chunks


class CalculateMetricsTests(unittest.TestCase):
    def test_metrics_use_top_k_for_recall_and_hit_rate(self):
        metrics = calculate_metrics(
            ["relevant-a", "other", "relevant-b"],
            {"relevant-a", "relevant-b", "relevant-c"},
            k=2,
        )

        self.assertAlmostEqual(metrics["recall_at_k"], 1 / 3)
        self.assertEqual(metrics["mrr"], 1.0)
        self.assertEqual(metrics["hit_rate_at_k"], 1.0)

    def test_mrr_uses_rank_of_first_relevant_result(self):
        metrics = calculate_metrics(
            ["other", "relevant"],
            {"relevant"},
            k=2,
        )

        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertEqual(metrics["mrr"], 0.5)
        self.assertEqual(metrics["hit_rate_at_k"], 1.0)

    def test_no_relevant_result_returns_zero_metrics(self):
        metrics = calculate_metrics(["other"], {"relevant"}, k=1)

        self.assertEqual(metrics["recall_at_k"], 0.0)
        self.assertEqual(metrics["mrr"], 0.0)
        self.assertEqual(metrics["hit_rate_at_k"], 0.0)

    def test_invalid_cutoff_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_metrics([], {"relevant"}, k=0)

    def test_evidence_anchors_resolve_case_insensitively(self):
        chunks = ["[cinder] found 0 snapshots", "[glance] deprecated option"]

        self.assertEqual(
            find_relevant_chunks(chunks, ["FOUND 0 SNAPSHOTS"], "snapshot query"),
            {"[cinder] found 0 snapshots"},
        )

    def test_missing_evidence_anchor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Re-ingest the logs"):
            find_relevant_chunks(["[cinder] no matches"], ["not indexed"], "query")


if __name__ == "__main__":
    unittest.main()
