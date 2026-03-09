import argparse
import os
import random

import pandas as pd
import requests

from lost_found_reunion.config import ENRICHED_PRODUCTS_CSV, SCRAPED_PRODUCTS_CSV
from lost_found_reunion.utils.logging import setup_logger

logger = setup_logger()


LOST_PREFIXES = [
    "Lost this yesterday near the library:",
    "I misplaced this item on campus:",
    "Found missing after class:",
    "I think I left this near the canteen:",
    "Missing since last evening:",
]

LOCATION_HINTS = [
    "near the central library",
    "around the canteen",
    "in seminar hall block",
    "near parking area",
    "close to admin office",
]


def generate_lost_text_template(title: str, category: str, description: str, brand: str) -> str:
    prefix = random.choice(LOST_PREFIXES)
    location = random.choice(LOCATION_HINTS)
    brand_text = f" from {brand}" if brand and brand.lower() != "unknown" else ""
    return (
        f"{prefix} {title}{brand_text}. "
        f"It seems to be in category '{category}'. "
        f"Short details: {description}. "
        f"Last seen {location}."
    )


def generate_lost_text_llm(
    title: str,
    category: str,
    description: str,
    brand: str,
    base_url: str,
    model: str,
    timeout_seconds: float,
) -> str | None:
    prompt = (
        "Write one realistic lost-and-found complaint in plain English, 30-55 words.\n"
        "Make it sound like a student report on campus.\n"
        "Include color/brand/category cues when available.\n"
        "Do not use bullet points.\n"
        f"Product title: {title}\n"
        f"Brand: {brand or 'Unknown'}\n"
        f"Category: {category}\n"
        f"Reference details: {description}\n"
        "Lost report:"
    )
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.6},
            },
            timeout=timeout_seconds,
        )
        response.raise_for_status()
        text = response.json().get("response", "").strip()
        return " ".join(text.split()) if text else None
    except Exception:
        return None


def run(
    seed: int = 42,
    use_ollama: bool = True,
    ollama_model: str = "llama3.2:3b",
    ollama_base_url: str = "http://127.0.0.1:11434",
    timeout_seconds: float = 12.0,
) -> None:
    random.seed(seed)
    df = pd.read_csv(SCRAPED_PRODUCTS_CSV)
    descriptions: list[str] = []
    llm_count = 0
    fallback_count = 0

    for _, row in df.iterrows():
        title = str(row.get("title", ""))
        category = str(row.get("category", ""))
        description = str(row.get("description", ""))
        brand = str(row.get("brand", ""))

        text = None
        if use_ollama:
            text = generate_lost_text_llm(
                title=title,
                category=category,
                description=description,
                brand=brand,
                base_url=ollama_base_url,
                model=ollama_model,
                timeout_seconds=timeout_seconds,
            )

        if text:
            descriptions.append(text)
            llm_count += 1
        else:
            descriptions.append(generate_lost_text_template(title, category, description, brand))
            fallback_count += 1

    df["lost_item_description"] = descriptions
    df.to_csv(ENRICHED_PRODUCTS_CSV, index=False)
    logger.info("Lost descriptions generated with LLM: %s | fallback template: %s", llm_count, fallback_count)
    logger.info("Saved enriched dataset: %s (%s rows)", ENRICHED_PRODUCTS_CSV, len(df))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate lost-item descriptions using Ollama with fallback.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-ollama", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ollama-model", default=os.getenv("OLLAMA_MODEL", "llama3.2:3b"))
    parser.add_argument("--ollama-base-url", default=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--timeout-seconds", type=float, default=12.0)
    args = parser.parse_args()
    run(
        seed=args.seed,
        use_ollama=args.use_ollama,
        ollama_model=args.ollama_model,
        ollama_base_url=args.ollama_base_url,
        timeout_seconds=args.timeout_seconds,
    )


if __name__ == "__main__":
    main()
