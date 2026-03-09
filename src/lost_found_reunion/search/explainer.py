import os
from functools import lru_cache
from typing import Optional

import requests


def deterministic_explanation(
    query_text: Optional[str],
    title: str,
    category: str,
    score: float,
    brand: str = "",
) -> str:
    parts: list[str] = []
    if query_text:
        q = query_text.lower()
        if any(token in q for token in title.lower().split()[:4]):
            parts.append("title has direct keyword overlap")
        if category and category.lower() in q:
            parts.append("category alignment detected")
        if brand and brand.lower() in q:
            parts.append("brand mention matched")
    parts.append(f"overall semantic similarity: {score:.2f}")
    return "; ".join(parts)


class OllamaExplainer:
    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        self.timeout = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "8"))

    def _build_prompt(
        self,
        query_text: Optional[str],
        title: str,
        category: str,
        score: float,
        brand: str,
        description: str,
    ) -> str:
        return (
            "You explain why a lost-item search result is relevant.\n"
            "Write one short sentence, maximum 30 words, plain English.\n"
            f"Query: {query_text or 'N/A'}\n"
            f"Candidate title: {title}\n"
            f"Candidate category: {category}\n"
            f"Candidate brand: {brand or 'N/A'}\n"
            f"Candidate description: {description or 'N/A'}\n"
            f"Semantic confidence (0-1): {score:.2f}\n"
            "Explanation:"
        )

    @lru_cache(maxsize=512)
    def _generate_cached(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()

    def build_explanation(
        self,
        query_text: Optional[str],
        title: str,
        category: str,
        score: float,
        brand: str = "",
        description: str = "",
        use_llm: bool = True,
    ) -> str:
        if not use_llm:
            return deterministic_explanation(
                query_text=query_text,
                title=title,
                category=category,
                score=score,
                brand=brand,
            )

        prompt = self._build_prompt(
            query_text=query_text,
            title=title,
            category=category,
            score=score,
            brand=brand,
            description=description,
        )

        try:
            text = self._generate_cached(prompt)
            if text:
                return " ".join(text.split())[:260]
        except Exception:
            pass

        return deterministic_explanation(
            query_text=query_text,
            title=title,
            category=category,
            score=score,
            brand=brand,
        )
