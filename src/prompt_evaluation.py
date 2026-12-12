
import os
import json
import time
from pathlib import Path
from xml.sax.saxutils import escape

from dotenv import load_dotenv
from openai import OpenAI

# Project configuration
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

MODEL = os.getenv("GEMINI_MODEL")

PROMPT_DIR = ROOT / "prompts"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Five synthetic invoice test cases
TEST_CASES = [
    {
        "id": 1,
        "input": """
        Invoice INV-101 from TechNova Solutions
        to ABC Enterprises, December 12, 2026.
        Software development services.
        Total: 500 USD.
        """,
        "expected": {
            "invoice_number": "INV-101",
            "vendor": "TechNova Solutions",
            "customer": "ABC Enterprises",
            "invoice_date": "2026-12-12",
            "description": "software development services",
            "currency": "USD",
            "total_amount": 500.0
        }
    },
    {
        "id": 2,
        "input": """
        Invoice INV-102.
        Vendor: Cloud Systems.
        Customer: Digital Corp.
        Date: 10 December 2026.
        Service: cloud hosting.
        Amount: INR 25000.
        """,
        "expected": {
            "invoice_number": "INV-102",
            "vendor": "Cloud Systems",
            "customer": "Digital Corp",
            "invoice_date": "2026-12-10",
            "description": "cloud hosting",
            "currency": "INR",
            "total_amount": 25000.0
        }
    },
    {
        "id": 3,
        "input": """
        Invoice INV-103 issued by DataWorks
        to Global Enterprises on 2026-12-08.
        Description: database maintenance.
        Total payable: 750 EUR.
        """,
        "expected": {
            "invoice_number": "INV-103",
            "vendor": "DataWorks",
            "customer": "Global Enterprises",
            "invoice_date": "2026-12-08",
            "description": "database maintenance",
            "currency": "EUR",
            "total_amount": 750.0
        }
    },
    {
        "id": 4,
        "input": """
        Invoice INV-104 from SecureNet.
        Issued on December 5, 2026.
        Service: security audit.
        Total: 1200 USD.
        Customer information is unavailable.
        """,
        "expected": {
            "invoice_number": "INV-104",
            "vendor": "SecureNet",
            "customer": None,
            "invoice_date": "2026-12-05",
            "description": "security audit",
            "currency": "USD",
            "total_amount": 1200.0
        }
    },
    {
        "id": 5,
        "input": """
        Supplier: Quantum Software
        Client: Apex Technologies
        Reference: INV-105
        Issued: 02-Dec-2026
        Work completed: application testing
        Final amount payable: $350.50 USD
        """,
        "expected": {
            "invoice_number": "INV-105",
            "vendor": "Quantum Software",
            "customer": "Apex Technologies",
            "invoice_date": "2026-12-02",
            "description": "application testing",
            "currency": "USD",
            "total_amount": 350.50
        }
    }
]


# Load a versioned prompt template
def load_prompt(version):

    path = PROMPT_DIR / f"invoice_{version}.txt"

    return path.read_text(encoding="utf-8")


# Remove optional Markdown formatting
def parse_json(text):

    text = text.strip()

    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1])

    try:
        data = json.loads(text)

        if isinstance(data, dict):
            return data

        return {}

    except json.JSONDecodeError:
        return {}


# Compare extracted values against expected values
def calculate_accuracy(actual, expected):

    correct = 0
    field_results = {}

    for key, expected_value in expected.items():

        actual_value = actual.get(key)

        if isinstance(expected_value, str):
            is_correct = (
                isinstance(actual_value, str)
                and actual_value.strip().lower()
                == expected_value.strip().lower()
            )

        elif expected_value is None:
            is_correct = (
                key in actual and actual_value is None
            )

        else:
            is_correct = (
                type(actual_value) in (int, float)
                and actual_value == expected_value
            )

        if is_correct:
            correct += 1

        field_results[key] = is_correct

    accuracy = correct / len(expected) * 100

    return round(accuracy, 2), field_results


# Execute a prompt against one test case
def run_test(version, test_case):

    system_prompt = load_prompt(version)

    if version == "v2":
        user_prompt = (
            "<invoice_context>\n"
            + escape(test_case["input"])
            + "\n</invoice_context>"
        )
    else:
        user_prompt = test_case["input"]

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0,
        max_tokens=1024
    )

    latency = round(
        time.perf_counter() - start_time, 3
    )

    raw_output = (
        response.choices[0].message.content or ""
    )

    extracted_data = parse_json(raw_output)

    accuracy, field_results = calculate_accuracy(
        extracted_data,
        test_case["expected"]
    )

    result = {
        "test_id": test_case["id"],
        "prompt_version": version,
        "model": response.model,
        "input": test_case["input"],
        "expected": test_case["expected"],
        "raw_output": raw_output,
        "extracted": extracted_data,
        "field_results": field_results,
        "accuracy": accuracy,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
        "latency_seconds": latency
    }

    print(
        f"Test {test_case['id']} | "
        f"Prompt {version} | "
        f"Accuracy: {accuracy}% | "
        f"Tokens: {result['total_tokens']} | "
        f"Latency: {latency}s"
    )

    return result


# Compare both versions
def main():

    results = []
    summary = {}

    for version in ["v1", "v2"]:

        print(f"\n===== TESTING PROMPT {version} =====")

        version_results = []

        for test_case in TEST_CASES:

            result = run_test(version, test_case)

            version_results.append(result)
            results.append(result)

        count = len(version_results)

        summary[version] = {
            "total_tests": count,
            "average_accuracy": round(
                sum(r["accuracy"] for r in version_results)
                / count, 2
            ),
            "average_tokens": round(
                sum(r["total_tokens"] for r in version_results)
                / count, 2
            ),
            "average_latency": round(
                sum(r["latency_seconds"] for r in version_results)
                / count, 3
            )
        }

    print("\n===== PROMPT COMPARISON =====")

    for version, metrics in summary.items():

        print(f"\nPrompt: {version}")
        print("Tests:", metrics["total_tests"])
        print("Average Accuracy:", metrics["average_accuracy"], "%")
        print("Average Tokens:", metrics["average_tokens"])
        print("Average Latency:", metrics["average_latency"], "seconds")

    report = {
        "model": MODEL,
        "summary": summary,
        "detailed_results": results
    }

    output_file = (
        OUTPUT_DIR / "activity_04_prompt_comparison.json"
    )

    output_file.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nPrompt evaluation report saved successfully!")


if __name__ == "__main__":
    main()
