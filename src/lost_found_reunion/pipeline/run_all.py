import argparse

from lost_found_reunion.pipeline.build_embeddings import run as build_embeddings_run
from lost_found_reunion.pipeline.generate_descriptions import run as generate_descriptions_run
from lost_found_reunion.pipeline.prepare_dataset import run as prepare_dataset_run
from lost_found_reunion.pipeline.scrape_dummyjson import run as scrape_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Lost & Found Reunion pipeline.")
    parser.add_argument("--limit", type=int, default=180)
    parser.add_argument("--images-per-item", type=int, default=4)
    parser.add_argument("--target-size", type=int, default=550)
    args = parser.parse_args()

    scrape_run(limit=args.limit, images_per_item=args.images_per_item)
    generate_descriptions_run(seed=42)
    prepare_dataset_run(target_size=args.target_size, seed=42)
    build_embeddings_run()


if __name__ == "__main__":
    main()

