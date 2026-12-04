
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(
        api_version="v1beta"
    )
)

print("\nAvailable Gemini models:\n")

for model in client.models.list():
    if "generateContent" in (model.supported_actions or []):
        print(model.name)
