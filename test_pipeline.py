
import unittest
import hashlib
import json
import httpx

from unittest.mock import patch, MagicMock
from pathlib import Path

from search import search_notes, MIN_SIMILARITY
from load import get_document_id

from ask import (
    answer_question,
    validate_citations,
    build_prompt,
    UNKNOWN_ANSWER,
    TOP_K
)


class TestRAGPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.results = search_notes(
            "What is a neural network?",
            top_k=5,
            verbose=False
        )

        cls.mock_results = {
            "documents": [[
                "A neural network consists of artificial neurons.",
                "Neural networks learn from data."
            ]],
            "metadatas": [[
                {
                    "filename": "test_notes.pdf",
                    "page": 1
                },
                {
                    "filename": "test_notes.pdf",
                    "page": 2
                }
            ]]
        }

    # Test 1: Hybrid retrieval
    def test_hybrid_search(self):

        self.assertIsNotNone(self.results)

        self.assertTrue(
            self.results["documents"][0]
        )

    # Test 2: Top K retrieval
    def test_top_k_results(self):

        documents = self.results["documents"][0]

        self.assertGreater(len(documents), 0)
        self.assertLessEqual(len(documents), 5)

    # Test 3: Hybrid retrieval scores
    def test_hybrid_scores(self):

        self.assertIn("rrf_scores", self.results)
        self.assertIn("bm25_scores", self.results)
        self.assertIn("similarities", self.results)

        documents = self.results["documents"][0]

        self.assertEqual(
            len(documents),
            len(self.results["rrf_scores"][0])
        )

        self.assertEqual(
            len(documents),
            len(self.results["bm25_scores"][0])
        )

        self.assertEqual(
            len(documents),
            len(self.results["similarities"][0])
        )

    # Test 4: Unique retrieved chunks
    def test_unique_chunk_ids(self):

        ids = self.results["ids"][0]

        self.assertEqual(
            len(ids),
            len(set(ids))
        )

    # Test 5: Source metadata
    def test_source_metadata(self):

        metadatas = self.results["metadatas"][0]

        for metadata in metadatas:

            self.assertIn("filename", metadata)
            self.assertIn("page", metadata)

            self.assertTrue(metadata["filename"])
            self.assertIsInstance(metadata["page"], int)
            self.assertGreater(metadata["page"], 0)

    # Test 6: Document ID metadata
    def test_document_id_metadata(self):

        metadatas = self.results["metadatas"][0]

        for metadata in metadatas:

            self.assertIn("document_id", metadata)

            self.assertRegex(
                metadata["document_id"],
                r"^[a-f0-9]{64}$"
            )

    # Test 7: Document hash consistency
    def test_document_hash(self):

        data_folder = Path(__file__).parent / "data"

        pdf_files = sorted(
            data_folder.glob("*.pdf")
        )

        self.assertTrue(pdf_files)

        pdf = pdf_files[0]

        expected_hash = hashlib.sha256(
            pdf.read_bytes()
        ).hexdigest()

        self.assertEqual(
            get_document_id(pdf),
            expected_hash
        )

    # Test 8: Relevance threshold
    def test_relevance_threshold(self):

        similarities = self.results["similarities"][0]

        for similarity in similarities:

            self.assertGreaterEqual(
                similarity,
                MIN_SIMILARITY
            )

            self.assertLessEqual(similarity, 1.0)

    # Test 9: Real off-topic retrieval
    def test_off_topic_retrieval(self):

        results = search_notes(
            "What is the capital of Japan?",
            top_k=5,
            verbose=False
        )

        self.assertIsNone(results)

    # Test 10: Individual citation
    def test_individual_citation(self):

        self.assertTrue(
            validate_citations(
                "Neural networks learn [1].",
                5
            )
        )

    # Test 11: Grouped citations
    def test_grouped_citations(self):

        self.assertTrue(
            validate_citations(
                "Neural networks learn [1, 3, 5].",
                5
            )
        )

    # Test 12: Invalid citation
    def test_invalid_citation(self):

        self.assertFalse(
            validate_citations(
                "Neural networks learn [9].",
                5
            )
        )

    # Test 13: Invalid grouped citation
    def test_invalid_grouped_citation(self):

        self.assertFalse(
            validate_citations(
                "Neural networks learn [1, 9].",
                5
            )
        )

    # Test 14: Missing citations
    def test_missing_citations(self):

        self.assertFalse(
            validate_citations(
                "Neural networks learn from data.",
                5
            )
        )

    # Test 15: Structured prompt construction
    def test_prompt_construction(self):

        question = "What is a neural network?"

        documents = self.mock_results["documents"][0]

        metadatas = self.mock_results["metadatas"][0]

        prompt, sources = build_prompt(
            question,
            documents,
            metadatas
        )

        payload = json.loads(prompt)

        self.assertEqual(
            payload["student_question"],
            question
        )

        self.assertEqual(
            len(payload["reference_material"]),
            2
        )

        self.assertEqual(
            payload["reference_material"][0]["source_id"],
            1
        )

        self.assertEqual(
            payload["reference_material"][0]["text"],
            documents[0]
        )

        self.assertEqual(len(sources), 2)

    # Test 16: Empty question
    def test_empty_question(self):

        answer, sources = answer_question("   ")

        self.assertEqual(
            answer,
            "Please enter a question."
        )

        self.assertEqual(sources, [])

    # Test 17: Missing API key
    @patch("ask.client", None)
    def test_missing_api_key(self):

        answer, sources = answer_question(
            "What is a neural network?"
        )

        self.assertIn(
            "Gemini API key is missing",
            answer
        )

        self.assertEqual(sources, [])

    # Test 18: Early rejection without API call
    @patch("ask.search_notes")
    @patch("ask.client")
    def test_early_off_topic_rejection(
        self,
        mock_client,
        mock_search
    ):

        mock_search.return_value = None

        answer, sources = answer_question(
            "How to cook biryani?"
        )

        self.assertEqual(answer, UNKNOWN_ANSWER)
        self.assertEqual(sources, [])

        mock_client.models.generate_content.assert_not_called()

    # Test 19: Gemini unsupported-answer fallback
    @patch("ask.search_notes")
    @patch("ask.client")
    def test_unsupported_answer(
        self,
        mock_client,
        mock_search
    ):

        mock_search.return_value = self.mock_results

        mock_client.models.generate_content.return_value = (
            MagicMock(text=UNKNOWN_ANSWER)
        )

        answer, sources = answer_question(
            "Explain an unsupported academic topic."
        )

        self.assertEqual(answer, UNKNOWN_ANSWER)
        self.assertEqual(sources, [])

        mock_client.models.generate_content.assert_called_once()

    # Test 20: Successful answer generation
    @patch("ask.search_notes")
    @patch("ask.client")
    def test_successful_answer(
        self,
        mock_client,
        mock_search
    ):

        mock_search.return_value = self.mock_results

        mock_client.models.generate_content.return_value = (
            MagicMock(
                text="Neural networks learn from data [1, 2]."
            )
        )

        question = "What is a neural network?"

        answer, sources = answer_question(question)

        self.assertIn("Neural networks", answer)
        self.assertEqual(len(sources), 2)

        mock_search.assert_called_once_with(
            question,
            top_k=TOP_K,
            verbose=False
        )

        mock_client.models.generate_content.assert_called_once()

    # Test 21: Reject fabricated citation
    @patch("ask.search_notes")
    @patch("ask.client")
    def test_reject_invalid_answer_citation(
        self,
        mock_client,
        mock_search
    ):

        mock_search.return_value = self.mock_results

        mock_client.models.generate_content.return_value = (
            MagicMock(
                text="Neural networks learn [99]."
            )
        )

        answer, sources = answer_question(
            "What is a neural network?"
        )

        self.assertIn(
            "valid source citations",
            answer
        )

        self.assertEqual(sources, [])

    # Test 22: API retry integration
    @patch("ask.time.sleep")
    @patch("ask.search_notes")
    @patch("ask.client")
    def test_api_retry(
        self,
        mock_client,
        mock_search,
        mock_sleep
    ):

        mock_search.return_value = self.mock_results

        mock_client.models.generate_content.side_effect = [
            httpx.ConnectError(
                "Temporary connection error"
            ),
            MagicMock(
                text="A neural network processes information [1]."
            )
        ]

        answer, sources = answer_question(
            "What is a neural network?"
        )

        self.assertIn("neural network", answer)
        self.assertTrue(sources)

        self.assertEqual(
            mock_client.models.generate_content.call_count,
            2
        )

        mock_sleep.assert_called_once_with(5)


if __name__ == "__main__":

    unittest.main(verbosity=2)
