import json

from services.crawler_service import (
    crawl_website
)

if __name__ == "__main__":

    with open(
        "temp_url.txt",
        "r",
        encoding="utf-8"
    ) as f:

        url = f.read().strip()

    documents = crawl_website(
        url,
        max_pages=60
    )

    with open(
        "documents.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            documents,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\nSaved {len(documents)} pages!"
    )