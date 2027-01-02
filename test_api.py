
import unittest
import httpx

from types import SimpleNamespace
from unittest.mock import patch

from groq import (
    APIStatusError,
    APIConnectionError,
    APITimeoutError
)

from ask import generate_answer, MAX_RETRIES


# Create a mock Groq response
def mock_response(text):

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=text
                )
            )
        ]
    )


# Create a mock API status error
def mock_api_error(status_code):

    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions"
    )

    response = httpx.Response(
        status_code,
        request=request
    )

    return APIStatusError(
        f"Mock API error {status_code}",
        response=response,
        body=None
    )


# Create a mock network error
def mock_network_error():

    return APIConnectionError(
        request=httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions"
        )
    )


class TestAPIErrorHandling(unittest.TestCase):

    def setUp(self):

        client_patcher = patch("ask.client")
        sleep_patcher = patch("ask.time.sleep")

        self.client = client_patcher.start()
        self.sleep = sleep_patcher.start()

        self.addCleanup(client_patcher.stop)
        self.addCleanup(sleep_patcher.stop)

        self.create = self.client.chat.completions.create


    def test_successful_response(self):

        self.create.return_value = mock_response(
            "Neural networks learn patterns [1]."
        )

        answer, error = generate_answer("Test prompt")

        self.assertEqual(
            answer,
            "Neural networks learn patterns [1]."
        )

        self.assertIsNone(error)
        self.create.assert_called_once()
        self.sleep.assert_not_called()


    def test_empty_response(self):

        self.create.return_value = mock_response("")

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertEqual(error, "No answer generated.")
        self.create.assert_called_once()


    def test_network_retry_success(self):

        self.create.side_effect = [
            mock_network_error(),
            mock_response("Recovered answer [1].")
        ]

        answer, error = generate_answer("Test prompt")

        self.assertEqual(
            answer,
            "Recovered answer [1]."
        )

        self.assertIsNone(error)
        self.assertEqual(self.create.call_count, 2)
        self.sleep.assert_called_once_with(2)


    def test_persistent_network_failure(self):

        self.create.side_effect = mock_network_error()

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("Unable to connect to Groq", error)

        self.assertEqual(
            self.create.call_count,
            MAX_RETRIES
        )

        self.assertEqual(
            self.sleep.call_count,
            MAX_RETRIES - 1
        )


    def test_timeout_failure(self):

        self.create.side_effect = APITimeoutError(
            request=httpx.Request(
                "POST",
                "https://api.groq.com/openai/v1/chat/completions"
            )
        )

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("Unable to connect to Groq", error)

        self.assertEqual(
            self.create.call_count,
            MAX_RETRIES
        )


    def test_server_error(self):

        self.create.side_effect = mock_api_error(503)

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("temporarily unavailable", error)

        self.assertEqual(
            self.create.call_count,
            MAX_RETRIES
        )


    def test_rate_limit(self):

        self.create.side_effect = mock_api_error(429)

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("rate limit or quota", error)

        self.assertEqual(
            self.create.call_count,
            MAX_RETRIES
        )


    def test_authentication_failure(self):

        self.create.side_effect = mock_api_error(401)

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("authentication failed", error)

        self.create.assert_called_once()
        self.sleep.assert_not_called()


    def test_permission_denied(self):

        self.create.side_effect = mock_api_error(403)

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("access denied", error)

        self.create.assert_called_once()
        self.sleep.assert_not_called()


    def test_invalid_model(self):

        self.create.side_effect = mock_api_error(404)

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("model or endpoint not found", error)

        self.create.assert_called_once()
        self.sleep.assert_not_called()


    def test_invalid_request(self):

        self.create.side_effect = mock_api_error(400)

        answer, error = generate_answer("Test prompt")

        self.assertIsNone(answer)
        self.assertIn("Invalid Groq API request", error)

        self.create.assert_called_once()
        self.sleep.assert_not_called()


if __name__ == "__main__":

    unittest.main(verbosity=2)
