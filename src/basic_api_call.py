import os
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing.")

client = OpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

results = []

for temperature in [0.7, 0.0, 1.0]:

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant."
            },
            {
                "role": "user",
                "content": "Suggest three creative AI startup names."
            }
        ],
        temperature=temperature,
        max_tokens=1024
    )

    result = {
        "temperature": temperature,
        "response": response.choices[0].message.content,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens
    }

    results.append(result)

    print("\n==============================")
    print("Temperature:", temperature)
    print("==============================")
    print("Response:", result["response"])
    print("Input Tokens:", result["prompt_tokens"])
    print("Output Tokens:", result["completion_tokens"])
    print("Total Tokens:", result["total_tokens"])

output_dir = ROOT / "outputs"
output_dir.mkdir(exist_ok=True)

with open(
    output_dir / "activity_02_results.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(results, file, indent=4)

print("\nResults saved successfully!")