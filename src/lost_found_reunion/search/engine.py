from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from lost_found_reunion.config import IMAGE_INDEX_FILE, METADATA_FILE, MULTIMODAL_INDEX_FILE, TEXT_INDEX_FILE
from lost_found_reunion.schemas import SearchResult
from lost_found_reunion.search.explainer import OllamaExplainer
from lost_found_reunion.utils.logging import setup_logger

logger = setup_logger()


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=1, keepdims=True) + 1e-12
    return vector / norm


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class SearchEngine:
    def __init__(
        self,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        text_weight: float = 0.65,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.text_weight = text_weight
        self.metadata = pd.read_csv(METADATA_FILE)
        self.text_index = faiss.read_index(str(TEXT_INDEX_FILE))
        self.image_index = faiss.read_index(str(IMAGE_INDEX_FILE))
        self.multimodal_index = faiss.read_index(str(MULTIMODAL_INDEX_FILE))
        self.index_dim = self.multimodal_index.d
        self.clip_model = CLIPModel.from_pretrained(clip_model_name).to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
        self.explainer = OllamaExplainer()
        self.llm_explain_top_k = max(0, int(os.getenv("OLLAMA_EXPLAIN_TOP_K", "2")))

    def _project_dim(self, emb: np.ndarray) -> np.ndarray:
        if emb.shape[1] == self.index_dim:
            return emb.astype(np.float32)
        out = np.zeros((emb.shape[0], self.index_dim), dtype=np.float32)
        width = min(self.index_dim, emb.shape[1])
        out[:, :width] = emb[:, :width]
        return out

    def encode_text(self, query: str) -> np.ndarray:
        inputs = self.clip_processor(text=[query], return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            emb = self.clip_model.get_text_features(**inputs).cpu().numpy().astype(np.float32)
        emb = self._project_dim(emb)
        return l2_normalize(emb)

    def encode_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.clip_processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            emb = self.clip_model.get_image_features(**inputs).cpu().numpy().astype(np.float32)
        emb = self._project_dim(emb)
        return l2_normalize(emb)

    def _run_search(
        self,
        index: faiss.Index,
        query_emb: np.ndarray,
        top_k: int,
        query_text: Optional[str],
        require_image: bool = False,
        text_rerank: bool = False,
    ) -> list[SearchResult]:
        # Over-fetch so filtering still returns top_k.
        candidate_k = max(top_k * 8, top_k)
        scores, indices = index.search(query_emb.astype(np.float32), candidate_k)
        candidates: list[tuple[float, int, float]] = []
        query_tokens = _tokenize(query_text or "") if text_rerank else set()

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            row = self.metadata.iloc[idx]
            if require_image and not bool(row.get("has_valid_image", row.get("has_image", True))):
                continue
            semantic = float(max(0.0, min(1.0, (score + 1) / 2)))
            if text_rerank and query_tokens:
                doc_text = " ".join(
                    [
                        str(row.get("title", "")),
                        str(row.get("brand", "")),
                        str(row.get("category_std", "")),
                        str(row.get("search_text", "")),
                    ]
                )
                doc_tokens = _tokenize(doc_text)
                overlap = len(query_tokens & doc_tokens)
                keyword = overlap / max(len(query_tokens), 1)
                hybrid = 0.75 * semantic + 0.25 * keyword
            else:
                hybrid = semantic
            candidates.append((hybrid, idx, semantic))

        candidates.sort(key=lambda x: x[0], reverse=True)
        selected = candidates[:top_k]

        results: list[SearchResult] = []
        for rank, (hybrid, idx, semantic) in enumerate(selected, start=1):
            row = self.metadata.iloc[idx]
            first_image = str(row.get("image_paths", "")).split("|")[0].strip() or None
            results.append(
                SearchResult(
                    item_id=str(row.get("item_id", "")),
                    title=str(row.get("title", "")),
                    category=str(row.get("category_std", "")),
                    brand=str(row.get("brand", "")),
                    price=float(row.get("price", 0.0)),
                    score=float(max(0.0, min(1.0, hybrid))),
                    explanation=self.explainer.build_explanation(
                        query_text=query_text,
                        title=str(row.get("title", "")),
                        category=str(row.get("category_std", "")),
                        score=float(max(0.0, min(1.0, semantic))),
                        brand=str(row.get("brand", "")),
                        description=str(row.get("description", "")),
                        use_llm=rank <= self.llm_explain_top_k,
                    ),
                    image_path=first_image,
                )
            )
        return results

    def search_text(self, query: str, top_k: int = 5) -> list[SearchResult]:
        query_emb = self.encode_text(query)
        return self._run_search(
            index=self.text_index,
            query_emb=query_emb,
            top_k=top_k,
            query_text=query,
            text_rerank=True,
        )

    def search_multimodal(
        self,
        query_text: Optional[str] = None,
        image_path: Optional[str] = None,
        top_k: int = 5,
    ) -> list[SearchResult]:
        text_emb = None
        image_emb = None

        if query_text:
            text_emb = self.encode_text(query_text)

        if image_path:
            image = Image.open(Path(image_path)).convert("RGB")
            image_emb = self.encode_image(image)

        if text_emb is not None and image_emb is not None:
            query_emb = l2_normalize(self.text_weight * text_emb + (1.0 - self.text_weight) * image_emb)
            search_index = self.multimodal_index
            require_image = True
        elif text_emb is not None:
            query_emb = text_emb
            search_index = self.text_index
            require_image = False
            text_rerank = True
        elif image_emb is not None:
            query_emb = image_emb
            search_index = self.image_index
            require_image = True
            text_rerank = False
        else:
            raise ValueError("Provide at least one query mode: text or image.")

        if text_emb is not None and image_emb is not None:
            text_rerank = False

        return self._run_search(
            index=search_index,
            query_emb=query_emb,
            top_k=top_k,
            query_text=query_text,
            require_image=require_image,
            text_rerank=text_rerank,
        )
