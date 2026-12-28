import unittest
from unittest.mock import MagicMock

from open_rag_eval.metrics.autonugget_metric import (
    AutoNuggetMetric,
    Nuggets,
    NuggetImportance,
    NuggetAssignment,
    NuggetImportanceValues,
    NuggetAssignmentValues
)
from open_rag_eval.models.llm_judges import OpenAIModel
from open_rag_eval.data_classes.rag_results import GeneratedAnswerPart

class TestAutoNuggetMetric(unittest.TestCase):

    def setUp(self):
        self.model = MagicMock(spec=OpenAIModel)
        self.metric = AutoNuggetMetric(model=self.model)

    def test_create_nuggets(self):
        query = "test query"
        retrieved_passages = {"1": "passage one", "2": "passage two", "3": "passage 3"}
        umbrela_scores = {"1": 2, "2": 1 ,"3": 0}

        mock_response = Nuggets(nuggets=["nugget1", "nugget2"])
        self.model.parse.return_value = {
            "response": mock_response,
            "metadata": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
        }

        nuggets, token_usage = self.metric._create_nuggets(query, retrieved_passages, umbrela_scores)
        self.assertEqual(nuggets, ["nugget1", "nugget2"])
        # 5 iterations (default nugget_creation_iters) * 150 tokens each = 750
        self.assertEqual(token_usage["total_tokens"], 750)

    def test_score_and_sort_nuggets(self):
        query = "test query"
        nuggets = ["nugget1", "nugget2", "nugget3"]

        mock_response = NuggetImportance(importance=[
            NuggetImportanceValues.VITAL,
            NuggetImportanceValues.OKAY,
            NuggetImportanceValues.VITAL
        ])
        self.model.parse.return_value = {
            "response": mock_response,
            "metadata": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
        }

        (sorted_nuggets, sorted_labels), token_usage = self.metric._score_and_sort_nuggets(query, nuggets)
        self.assertEqual(sorted_nuggets, ["nugget1", "nugget3", "nugget2"])
        self.assertEqual(sorted_labels, ["vital", "vital", "okay"])
        self.assertEqual(token_usage["total_tokens"], 150)

    def test_assign_nuggets(self):
        query = "test query"
        generated_answer = [GeneratedAnswerPart(text="generated passage", citations=["1"])]
        nuggets = ["nugget1", "nugget2"]

        mock_response = NuggetAssignment(assignment=[
            NuggetAssignmentValues.SUPPORT,
            NuggetAssignmentValues.PARTIAL_SUPPORT
        ])
        self.model.parse.return_value = {
            "response": mock_response,
            "metadata": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
        }

        assignments, token_usage = self.metric._assign_nuggets(query, generated_answer, nuggets)
        self.assertEqual(assignments, ["support", "partial_support"])
        self.assertEqual(token_usage["total_tokens"], 150)

    def test_evaluate_answer(self):
        nuggets = ["nugget1", "nugget2"]
        labels = ["vital", "okay"]
        nugget_assignments = ["support", "partial_support"]

        scores = self.metric._evaluate_answer(nuggets, labels, nugget_assignments)
        expected_scores = {
            "All": 0.75,
            "All Strict": 0.5,
            "Vital": 1.0,
            "Vital Strict": 1.0,
            "Weighted": 0.83333,
            "Weighted Strict": 0.66666,
        }

        for key in expected_scores:
            self.assertAlmostEqual(
                scores[key],
                expected_scores[key],
                places=3,  # Number of decimal places to check
                msg=f"Mismatch for {key}"
            )

    def test_evaluate_answer_only_vital_nuggets(self):
        nuggets = ["nugget1", "nugget2"]
        labels = ["vital", "vital"]
        nugget_assignments = ["support", "support"]

        scores = self.metric._evaluate_answer(nuggets, labels, nugget_assignments)
        expected_scores = {
            "All": 1.0,
            "All Strict": 1.0,
            "Vital": 1.0,
            "Vital Strict": 1.0,
            "Weighted": 1.0,
            "Weighted Strict": 1.0,
        }

        for key in expected_scores:
            self.assertAlmostEqual(
                scores[key], expected_scores[key], places=3, msg=f"Mismatch for {key}"
            )

    def test_evaluate_answer_only_okay_nuggets(self):
        nuggets = ["nugget1", "nugget2"]
        labels = ["okay", "okay"]
        nugget_assignments = ["support", "support"]

        scores = self.metric._evaluate_answer(nuggets, labels, nugget_assignments)
        expected_scores = {
            "All": 1.0,
            "All Strict": 1.0,
            "Vital": 0.0,
            "Vital Strict": 0.0,
            "Weighted": 1.0,
            "Weighted Strict": 1.0,
        }

        for key in expected_scores:
            self.assertAlmostEqual(
                scores[key], expected_scores[key], places=3, msg=f"Mismatch for {key}"
            )

    def test_evaluate_answer_only_okay_nuggets_partial_support(self):
        nuggets = ["nugget1", "nugget2"]
        labels = ["okay", "okay"]
        nugget_assignments = ["support", "partial_support"]

        scores = self.metric._evaluate_answer(nuggets, labels, nugget_assignments)
        expected_scores = {
            "All": 0.75,
            "All Strict": 0.5,
            "Vital": 0.0,
            "Vital Strict": 0.0,
            "Weighted": 0.75,
            "Weighted Strict": 0.5,
        }

        for key in expected_scores:
            self.assertAlmostEqual(
                scores[key], expected_scores[key], places=3, msg=f"Mismatch for {key}"
            )

    def test_evaluate_answer_no_nuggets(self):
        scores = self.metric._evaluate_answer([], [], [])

        for key in [
            "All",
            "All Strict",
            "Vital",
            "Vital Strict",
            "Weighted",
            "Weighted Strict",
        ]:
            self.assertEqual(scores[key], 0.0, msg=f"Mismatch for {key}")


if __name__ == "__main__":
    unittest.main()
