
import unittest
import httpx

from unittest.mock import patch, MagicMock
from google.genai import errors

from ask import generate_answer


class TestAPIErrorHandling(unittest.TestCase):

    def setUp(self):

        self.client_patcher = patch("ask.client")
        self.mock_client = self.client_patcher.start()

        self.sleep_patcher = patch("ask.time.sleep")
        self.mock_sleep = self.sleep_patcher.start()

        self.addCleanup(self.client_patcher.stop)
        self.addCleanup(self.sleep_patcher.stop)

        self.mock_generate = (
            self.mock_client.models.generate_content
        )

    def create_api_error(self, code):

        error_class = (
            errors.ServerError
            if code >= 500
            else errors.ClientError
        )

        return error_class(
            code,
            {
                "error": {
                    "code": code,
                    "message": "Simulated API error"
                }
            }
        )

    # Test 1: Successful response
    def test_successful_response(self):

        self.mock_generate.return_value = MagicMock(
            text="A neural network learns from data [1]."
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNotNone(answer)
        self.assertIsNone(error)
        self.mock_sleep.assert_not_called()

    # Test 2: Empty response
    def test_empty_response(self):

        self.mock_generate.return_value = MagicMock(
            text=""
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertEqual(error, "No answer generated.")

    # Test 3: Temporary network failure
    def test_network_retry_success(self):

        self.mock_generate.side_effect = [
            httpx.ConnectError("Connection failed"),
            MagicMock(text="Recovered answer [1].")
        ]

        answer, error = generate_answer("Test prompt")

        self.assertEqual(
            answer,
            "Recovered answer [1]."
        )

        self.assertIsNone(error)
        self.assertEqual(self.mock_generate.call_count, 2)
        self.mock_sleep.assert_called_once_with(5)

    # Test 4: Persistent network failure
    def test_persistent_network_failure(self):

        self.mock_generate.side_effect = (
            httpx.ConnectError("Connection failed")
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("Unable to connect", error)
        self.assertEqual(self.mock_generate.call_count, 3)
        self.assertEqual(self.mock_sleep.call_count, 2)

    # Test 5: Request timeout
    def test_timeout_failure(self):

        self.mock_generate.side_effect = (
            httpx.ReadTimeout("Request timed out")
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("Unable to connect", error)
        self.assertEqual(self.mock_generate.call_count, 3)

    # Test 6: Gemini server unavailable
    def test_server_error(self):

        self.mock_generate.side_effect = (
            self.create_api_error(503)
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("temporarily unavailable", error)
        self.assertEqual(self.mock_generate.call_count, 3)

    # Test 7: API rate limit
    def test_rate_limit(self):

        self.mock_generate.side_effect = (
            self.create_api_error(429)
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("rate limit", error)
        self.assertEqual(self.mock_generate.call_count, 3)

    # Test 8: Authentication failure
    def test_authentication_failure(self):

        self.mock_generate.side_effect = (
            self.create_api_error(401)
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("authentication failed", error)
        self.assertEqual(self.mock_generate.call_count, 1)
        self.mock_sleep.assert_not_called()

    # Test 9: Permission denied
    def test_permission_denied(self):

        self.mock_generate.side_effect = (
            self.create_api_error(403)
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("access denied", error)
        self.assertEqual(self.mock_generate.call_count, 1)
        self.mock_sleep.assert_not_called()

    # Test 10: Invalid model
    def test_invalid_model(self):

        self.mock_generate.side_effect = (
            self.create_api_error(404)
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("not found", error)
        self.assertEqual(self.mock_generate.call_count, 1)
        self.mock_sleep.assert_not_called()

    # Test 11: Invalid API request
    def test_invalid_request(self):

        self.mock_generate.side_effect = (
            self.create_api_error(400)
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("Invalid Gemini API request", error)
        self.assertEqual(self.mock_generate.call_count, 1)
        self.mock_sleep.assert_not_called()


if __name__ == "__main__":

    unittest.main(verbosity=2)
