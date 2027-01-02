
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq, APIError

load_dotenv(Path(__file__).parent / ".env")

api_key = os.getenv("GROQ_API_KEY", "").strip()

if not api_key or api_key == "your_groq_api_key":
    raise SystemExit("GROQ_API_KEY is missing.")

client = Groq(api_key=api_key)

try:
    models = client.models.list()

    print("\nAvailable Groq models:\n")

    for model in sorted(models.data, key=lambda m: m.id):
        print(model.id)

    print(f"\nTotal models: {len(models.data)}")

    print(
        "\nConfigured model:",
        os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    )

except APIError as error:
    print("Unable to retrieve Groq models:", type(error).__name__)
    raise SystemExit(1)
