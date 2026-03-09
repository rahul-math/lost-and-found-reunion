import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from lost_found_reunion.config import DUMMYJSON_PRODUCTS_URL, IMAGE_DIR, RAW_DIR, SCRAPED_PRODUCTS_CSV
from lost_found_reunion.utils.logging import setup_logger

logger = setup_logger()


def fetch_products(limit: int = 180) -> list[dict[str, Any]]:
    products: list[dict[str, Any]] = []
    skip = 0
    while len(products) < limit:
        page_size = min(100, limit - len(products))
        url = f"{DUMMYJSON_PRODUCTS_URL}?limit={page_size}&skip={skip}"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()
        chunk = data.get("products", [])
        if not chunk:
            break
        products.extend(chunk)
        skip += page_size
    return products[:limit]


def download_image(url: str, destination: Path) -> bool:
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        destination.write_bytes(response.content)
        return True
    except Exception:
        return False


def run(limit: int, images_per_item: int) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    products = fetch_products(limit=limit)
    logger.info("Fetched %s products from DummyJSON", len(products))

    rows: list[dict[str, Any]] = []
    for product in products:
        pid = str(product["id"])
        title = product.get("title", "")
        images = product.get("images", [])[:images_per_item]
        image_paths: list[str] = []
        for idx, image_url in enumerate(images, start=1):
            out_path = IMAGE_DIR / f"{pid}_{idx}.jpg"
            if download_image(image_url, out_path):
                image_paths.append(str(out_path))
        if not image_paths and product.get("thumbnail"):
            thumb_path = IMAGE_DIR / f"{pid}_thumb.jpg"
            if download_image(product["thumbnail"], thumb_path):
                image_paths.append(str(thumb_path))

        row = {
            "item_id": f"ITEM-{pid}",
            "product_id": pid,
            "title": title,
            "brand": product.get("brand", ""),
            "category": product.get("category", ""),
            "description": product.get("description", ""),
            "price": product.get("price", 0.0),
            "rating": product.get("rating", 0.0),
            "stock": product.get("stock", 0),
            "tags": ", ".join(product.get("tags", [])),
            "image_paths": " | ".join(image_paths),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(SCRAPED_PRODUCTS_CSV, index=False)
    logger.info("Saved scraped dataset: %s (%s rows)", SCRAPED_PRODUCTS_CSV, len(df))


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape product data from DummyJSON.")
    parser.add_argument("--limit", type=int, default=180)
    parser.add_argument("--images-per-item", type=int, default=4)
    args = parser.parse_args()
    run(limit=args.limit, images_per_item=args.images_per_item)


if __name__ == "__main__":
    main()

