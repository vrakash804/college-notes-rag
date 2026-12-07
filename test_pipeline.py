
import unittest

from search import search_notes


class TestRAGPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.results = search_notes(
            "What is a neural network?",
            top_k=3,
            verbose=False
        )

    def test_search_returns_three_results(self):
        self.assertIsNotNone(self.results)

        documents = self.results["documents"][0]

        self.assertEqual(len(documents), 3)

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

    def test_off_topic_question(self):
        from ask import answer_question

        answer, sources = answer_question(
            "How does SQL INNER JOIN work?"
        )

        self.assertEqual(
            answer.strip().lower(),
            "i don't know based on the provided notes."
        )

        self.assertEqual(sources, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

