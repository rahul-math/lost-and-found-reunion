import argparse
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from lost_found_reunion.config import (
    ARTIFACTS_DIR,
    CLEAN_DATASET_CSV,
    IMAGE_INDEX_FILE,
    IMAGE_EMBEDDINGS_NPY,
    INDEX_FILE,
    METADATA_FILE,
    MULTIMODAL_INDEX_FILE,
    MULTIMODAL_EMBEDDINGS_NPY,
    TEXT_INDEX_FILE,
    TEXT_EMBEDDINGS_NPY,
)
from lost_found_reunion.utils.logging import setup_logger

logger = setup_logger()


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    return embeddings / norms


def load_images(image_paths: str) -> list[Image.Image]:
    images: list[Image.Image] = []
    for path in str(image_paths).split("|"):
        cleaned = path.strip()
        if not cleaned:
            continue
        p = Path(cleaned)
        if p.exists():
            try:
                images.append(Image.open(p).convert("RGB"))
            except Exception:
                continue
    return images


def encode_images(df: pd.DataFrame, clip_model_name: str, device: str) -> tuple[np.ndarray, np.ndarray]:
    model = CLIPModel.from_pretrained(clip_model_name).to(device)
    processor = CLIPProcessor.from_pretrained(clip_model_name)

    vectors: list[np.ndarray] = []
    valid_mask: list[bool] = []
    for _, row in df.iterrows():
        images = load_images(row.get("image_paths", ""))
        if not images:
            vectors.append(np.zeros((512,), dtype=np.float32))
            valid_mask.append(False)
            continue
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = model.get_image_features(**inputs).cpu().numpy().astype(np.float32)
        feat = feats.mean(axis=0).astype(np.float32)
        vectors.append(feat)
        valid_mask.append(True)
    return np.vstack(vectors), np.array(valid_mask, dtype=bool)


def encode_texts(df: pd.DataFrame, clip_model_name: str, device: str) -> np.ndarray:
    model = CLIPModel.from_pretrained(clip_model_name).to(device)
    processor = CLIPProcessor.from_pretrained(clip_model_name)

    vectors: list[np.ndarray] = []
    for _, row in df.iterrows():
        text = str(row.get("clip_text", row.get("search_text", ""))).strip()
        if not text:
            vectors.append(np.zeros((512,), dtype=np.float32))
            continue
        inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feat = model.get_text_features(**inputs).cpu().numpy()[0].astype(np.float32)
        vectors.append(feat)
    return np.vstack(vectors)


def run(
    clip_model_name: str = "openai/clip-vit-base-patch32",
    text_weight: float = 0.65,
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_DATASET_CSV)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    text_embeddings = encode_texts(df, clip_model_name=clip_model_name, device=device)
    text_embeddings = l2_normalize(text_embeddings)

    image_embeddings, image_valid_mask = encode_images(df, clip_model_name=clip_model_name, device=device)
    image_embeddings = l2_normalize(image_embeddings.astype(np.float32))

    # CLIP text/image embeddings are in the same semantic space.
    multimodal = l2_normalize(text_weight * text_embeddings + (1.0 - text_weight) * image_embeddings)

    np.save(TEXT_EMBEDDINGS_NPY, text_embeddings)
    np.save(IMAGE_EMBEDDINGS_NPY, image_embeddings)
    np.save(MULTIMODAL_EMBEDDINGS_NPY, multimodal)

    text_index = faiss.IndexFlatIP(text_embeddings.shape[1])
    text_index.add(text_embeddings)
    faiss.write_index(text_index, str(TEXT_INDEX_FILE))

    image_index = faiss.IndexFlatIP(image_embeddings.shape[1])
    image_index.add(image_embeddings)
    faiss.write_index(image_index, str(IMAGE_INDEX_FILE))

    multimodal_index = faiss.IndexFlatIP(multimodal.shape[1])
    multimodal_index.add(multimodal)
    faiss.write_index(multimodal_index, str(MULTIMODAL_INDEX_FILE))
    faiss.write_index(multimodal_index, str(INDEX_FILE))

    metadata_cols = [
        "item_id",
        "title",
        "brand",
        "category_std",
        "price",
        "description",
        "lost_item_description",
        "image_paths",
        "search_text",
        "clip_text",
    ]
    present_cols = [c for c in metadata_cols if c in df.columns]
    metadata = df[present_cols].copy()
    metadata["has_image"] = metadata["image_paths"].fillna("").str.strip().str.len() > 0
    metadata["has_valid_image"] = image_valid_mask
    metadata.to_csv(METADATA_FILE, index=False)
    logger.info("Embeddings + index saved under %s", ARTIFACTS_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CLIP multimodal embeddings and FAISS index.")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--text-weight", type=float, default=0.65)
    args = parser.parse_args()
    run(clip_model_name=args.clip_model, text_weight=args.text_weight)


if __name__ == "__main__":
    main()
