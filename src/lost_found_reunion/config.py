from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGE_DIR = DATA_DIR / "images"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

SCRAPED_PRODUCTS_CSV = RAW_DIR / "scraped_products.csv"
ENRICHED_PRODUCTS_CSV = RAW_DIR / "scraped_products_enriched.csv"
CLEAN_DATASET_CSV = DATA_DIR / "lost_found_dataset_cleaned.csv"

TEXT_EMBEDDINGS_NPY = ARTIFACTS_DIR / "text_embeddings.npy"
IMAGE_EMBEDDINGS_NPY = ARTIFACTS_DIR / "image_embeddings.npy"
MULTIMODAL_EMBEDDINGS_NPY = ARTIFACTS_DIR / "multimodal_embeddings.npy"
INDEX_FILE = ARTIFACTS_DIR / "lost_found.faiss"
TEXT_INDEX_FILE = ARTIFACTS_DIR / "lost_found_text.faiss"
IMAGE_INDEX_FILE = ARTIFACTS_DIR / "lost_found_image.faiss"
MULTIMODAL_INDEX_FILE = ARTIFACTS_DIR / "lost_found_multimodal.faiss"
METADATA_FILE = ARTIFACTS_DIR / "metadata.csv"

DUMMYJSON_PRODUCTS_URL = "https://dummyjson.com/products"
