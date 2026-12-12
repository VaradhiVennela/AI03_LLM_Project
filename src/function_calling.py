
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

MODEL = os.getenv("GEMINI_MODEL")


# Define the Python function
def get_exchange_rate(currency: str):

    rates = {
        "USD": 85.0,
        "EUR": 95.0,
        "GBP": 110.0
    }

    currency = currency.upper()

    if currency not in rates:
        return {"error": "Unsupported currency"}

    return {
        "currency": currency,
        "target_currency": "INR",
        "rate": rates[currency],
        "source": "simulated_demo_data"
    }


# Define the tool schema
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "Get a simulated exchange rate to INR.",
            "parameters": {
                "type": "object",
                "properties": {
                    "currency": {
                        "type": "string",
                        "enum": ["USD", "EUR", "GBP"]
                    }
                },
                "required": ["currency"]
            }
        }
    }
]


# Define messages
messages = [
    {
        "role": "system",
        "content": (
            "You are a currency conversion assistant. "
            "Use the provided exchange rate tool. "
            "Mention that the rate is simulated."
        )
    },
    {
        "role": "user",
        "content": "Convert 500 USD into INR using the exchange rate tool."
    }
]

execution_log = []

# Tool calling loop
for step in range(5):

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )

    message = response.choices[0].message

    messages.append(
        message.model_dump(exclude_none=True)
    )

    # Check whether the model requested a tool
    if not message.tool_calls:

        print("\n===== FINAL RESPONSE =====")
        print(message.content)

        execution_log.append({
            "type": "final_response",
            "content": message.content
        })

        break

    # Execute requested functions
    for tool_call in message.tool_calls:

        function_name = tool_call.function.name

        arguments = json.loads(
            tool_call.function.arguments
        )

        print("\n===== TOOL REQUEST =====")
        print("Function:", function_name)
        print("Arguments:", arguments)

        if function_name == "get_exchange_rate":
            result = get_exchange_rate(**arguments)
        else:
            result = {"error": "Unknown function"}

        print("\n===== TOOL RESULT =====")
        print(result)

        execution_log.append({
            "type": "tool_call",
            "function": function_name,
            "arguments": arguments,
            "result": result
        })

        # Return the function result to the LLM
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result)
        })

else:
    raise RuntimeError("Maximum tool iterations reached.")


# Save results
output_dir = ROOT / "outputs"
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "activity_03_tool_calls.json"

output_file.write_text(
    json.dumps(execution_log, indent=4),
    encoding="utf-8"
)

print("\nTool execution logs saved successfully!")
