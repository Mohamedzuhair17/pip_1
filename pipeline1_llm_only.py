import json
import os
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY not found. Add it to your .env file.")

client = Groq(api_key=api_key)

MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 240


def run_pipeline1(query: str, system_prompt: str = None) -> dict:
    if system_prompt is None:
        system_prompt = (
            "You are a precise assistant. Give direct, factual answers in 1-2 complete sentences. "
            "Include the core definition first, then one key detail. Avoid filler and avoid bullet lists."
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    start = time.time()

    request_args = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.1,
        "top_p": 0.9,
        "max_tokens": MAX_TOKENS,
    }
    try:
        response = client.chat.completions.create(**request_args)
    except Exception as e:
        raise

    latency_ms = round((time.time() - start) * 1000)

    answer = response.choices[0].message.content
    usage = response.usage
    cost_usd = usage.total_tokens * 0.00059 / 1e6

    result = {
        "pipeline": "Pipeline 1 - LLM-Only",
        "query": query,
        "answer": answer,
        "metrics": {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "latency_ms": latency_ms,
            "model": MODEL,
            "cost_usd": round(cost_usd, 10),
        },
    }

    return result


def pretty_print(result: dict):
    print("\n" + "=" * 60)
    print(f"  {result['pipeline']}")
    print("=" * 60)
    print(f"\nQuery: {result['query']}\n")
    print(f"Answer:\n{result['answer']}\n")
    print("-" * 60)
    m = result["metrics"]
    print(f"  Prompt tokens    : {m['prompt_tokens']}")
    print(f"  Completion tokens: {m['completion_tokens']}")
    print(f"  Total tokens     : {m['total_tokens']}")
    print(f"  Latency          : {m['latency_ms']} ms")
    print(f"  Model            : {m['model']}")
    print(f"  Cost (USD)       : {m['cost_usd']}")
    print("=" * 60 + "\n")


def save_results(results: list, filepath: str = "pipeline1_results.json"):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} results to {filepath}")


if __name__ == "__main__":
    test_queries = [
        "What is the capital of France?",
        "Explain transformer architecture in 3 sentences.",
        "What are the main causes of inflation?",
    ]

    all_results = []
    for q in test_queries:
        result = run_pipeline1(q)
        all_results.append(result)
        pretty_print(result)

    save_results(all_results)
