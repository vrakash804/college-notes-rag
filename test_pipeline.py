
import unittest
import hashlib

from unittest.mock import patch, MagicMock
from pathlib import Path

import httpx

from search import search_notes
from load import get_document_id
from ask import answer_question, UNKNOWN_ANSWER


class TestRAGPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.results = search_notes(
            "What is a neural network?",
            top_k=3,
            verbose=False
        )

    # Test 1: Semantic search
    def test_search_returns_three_results(self):

        self.assertIsNotNone(self.results)

        documents = self.results["documents"][0]

        self.assertEqual(len(documents), 3)

    # Test 2: Source metadata
    def test_source_metadata(self):

        self.assertIsNotNone(self.results)

        metadatas = self.results["metadatas"][0]

        self.assertEqual(len(metadatas), 3)

        for metadata in metadatas:

            self.assertIn("filename", metadata)
            self.assertIn("page", metadata)

            self.assertTrue(metadata["filename"])
            self.assertIsInstance(metadata["page"], int)
            self.assertGreater(metadata["page"], 0)

    # Test 3: Document ID metadata
    def test_document_id_metadata(self):

        metadatas = self.results["metadatas"][0]

        for metadata in metadatas:

            self.assertIn("document_id", metadata)

            self.assertRegex(
                metadata["document_id"],
                r"^[a-f0-9]{64}$"
            )

    # Test 4: Document hash consistency
    def test_document_hash(self):

        data_folder = Path(__file__).parent / "data"

        pdf_files = sorted(data_folder.glob("*.pdf"))

        self.assertTrue(pdf_files)

        pdf = pdf_files[0]

        expected_hash = hashlib.sha256(
            pdf.read_bytes()
        ).hexdigest()

        self.assertEqual(
            get_document_id(pdf),
            expected_hash
        )

    # Test 5: Off-topic question handling
    @patch("ask.search_notes")
    @patch("ask.client")
    def test_off_topic_question(
        self, mock_client, mock_search
    ):

        mock_search.return_value = self.results

        mock_response = MagicMock()

        mock_response.text = UNKNOWN_ANSWER

        mock_client.models.generate_content.return_value = (
            mock_response
        )

        answer, sources = answer_question(
            "How does SQL INNER JOIN work?"
        )

        self.assertEqual(answer, UNKNOWN_ANSWER)

        self.assertEqual(sources, [])

        mock_client.models.generate_content.assert_called_once()

    # Test 6: Empty question validation
    def test_empty_question(self):

        answer, sources = answer_question("   ")

        self.assertEqual(
            answer,
            "Please enter a question."
        )

        self.assertEqual(sources, [])

    # Test 7: Missing API key handling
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

    # Test 8: API retry handling
    @patch("ask.time.sleep")
    @patch("ask.search_notes")
    @patch("ask.client")
    def test_api_retry(
        self,
        mock_client,
        mock_search,
        mock_sleep
    ):

        mock_search.return_value = self.results

        mock_response = MagicMock()

        mock_response.text = (
            "A neural network processes information [1]."
        )

        mock_client.models.generate_content.side_effect = [
            httpx.ConnectError("Temporary connection error"),
            mock_response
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
