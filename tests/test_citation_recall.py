import unittest
from unittest.mock import Mock

from open_rag_eval.data_classes import rag_results
from open_rag_eval.metrics import citation_metric


class TestCitationRecall(unittest.TestCase):
    def test_count_parts_with_only_missing_passages(self) -> None:
        judge = Mock()
        judge.parse.return_value = {
            "response": citation_metric.CitationSupport(support="full_support"),
            "metadata": {"input_tokens": 10, "output_tokens": 2},
        }
        result = rag_results.RAGResult(
            rag_results.RetrievalResult("q", {"[1]": "Paris is in France."}),
            rag_results.AugmentedGenerationResult(
                "q",
                [
                    rag_results.GeneratedAnswerPart("Paris is in France.", ["[1]"]),
                    rag_results.GeneratedAnswerPart("It is on the Seine.", ["[2]"]),
                ],
            ),
        )

        with self.assertLogs(level="ERROR"):
            scores = citation_metric.CitationMetric(judge).compute(result)

        self.assertEqual(scores["weighted_recall"], 0.5)
        self.assertEqual(scores["part_score_2"], 0.0)
        self.assertEqual(scores["weighted_precision"], 1.0)
        self.assertAlmostEqual(scores["f1"], 2 / 3)
        self.assertNotIn("citation_score_[2]", scores)
        judge.parse.assert_called_once()
