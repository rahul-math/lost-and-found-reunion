import argparse
import random
from typing import Any

import pandas as pd

from lost_found_reunion.config import CLEAN_DATASET_CSV, ENRICHED_PRODUCTS_CSV
from lost_found_reunion.utils.logging import setup_logger

logger = setup_logger()


CATEGORY_MAP = {
    "smartphones": "electronics",
    "laptops": "electronics",
    "tablets": "electronics",
    "mobile-accessories": "electronics",
    "womens-bags": "bags",
    "mens-shirts": "clothing",
    "mens-shoes": "footwear",
    "womens-shoes": "footwear",
    "womens-watches": "accessories",
    "mens-watches": "accessories",
    "sunglasses": "accessories",
    "beauty": "personal-care",
    "groceries": "daily-use",
}


def normalize_category(value: str) -> str:
    v = str(value).strip().lower()
    return CATEGORY_MAP.get(v, v if v else "unknown")


def build_search_text(row: pd.Series) -> str:
    return " ".join(
        [
            str(row.get("title", "")),
            str(row.get("brand", "")),
            str(row.get("category_std", "")),
            str(row.get("description", "")),
            str(row.get("lost_item_description", "")),
            str(row.get("tags", "")),
        ]
    ).strip()


def build_clip_text(row: pd.Series) -> str:
    # Keep this concise for CLIP's token limit and better semantic alignment.
    return " ".join(
        [
            str(row.get("title", "")),
            str(row.get("brand", "")),
            str(row.get("category_std", "")),
            str(row.get("tags", "")),
            str(row.get("description", ""))[:180],
        ]
    ).strip()


def augment_row(row: pd.Series, seq_id: int) -> dict[str, Any]:
    new_row = row.to_dict()
    new_row["item_id"] = f"{row['item_id']}-AUG-{seq_id}"
    new_row["lost_item_description"] = (
        f"{row['lost_item_description']} Additional note: It has minor usage marks."
    )
    return new_row


def run(target_size: int, seed: int = 42) -> None:
    random.seed(seed)
    df = pd.read_csv(ENRICHED_PRODUCTS_CSV)

    df = df.drop_duplicates(subset=["title", "brand", "description"]).copy()
    df["category_std"] = df["category"].apply(normalize_category)
    df = df[df["image_paths"].fillna("").str.len() > 0].copy()
    df["search_text"] = df.apply(build_search_text, axis=1)
    df["clip_text"] = df.apply(build_clip_text, axis=1)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)

    if len(df) < target_size:
        needed = target_size - len(df)
        sampled = df.sample(n=needed, replace=True, random_state=seed).reset_index(drop=True)
        aug_rows = [augment_row(row, i + 1) for i, row in sampled.iterrows()]
        df = pd.concat([df, pd.DataFrame(aug_rows)], ignore_index=True)

    if len(df) > target_size:
        df = df.sample(n=target_size, random_state=seed).reset_index(drop=True)

    df.to_csv(CLEAN_DATASET_CSV, index=False)
    logger.info("Saved cleaned dataset: %s (%s rows)", CLEAN_DATASET_CSV, len(df))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare cleaned lost-and-found dataset.")
    parser.add_argument("--target-size", type=int, default=550)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(target_size=args.target_size, seed=args.seed)


if __name__ == "__main__":
    main()
