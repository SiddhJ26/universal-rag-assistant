import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import json

# Starting website
base_url = "https://fastapi.tiangolo.com/"

# Track visited pages
visited = set()

# Queue for pages to crawl
to_visit = [base_url]

# Limit number of pages
max_pages = 5

# Store extracted documents
documents = []

# Crawl pages
while to_visit and len(visited) < max_pages:

    # Get next URL
    current_url = to_visit.pop(0)

    # Skip already visited pages
    if current_url in visited:
        continue

    print(f"\nCrawling: {current_url}")

    visited.add(current_url)

    try:

        # Download webpage
        response = requests.get(current_url)

        # Parse HTML
        soup = BeautifulSoup(response.text, "html.parser")

        print("Page Title:", soup.title.text)

        # -------------------------------
        # REMOVE UNWANTED TAGS
        # -------------------------------
        for script in soup(["script", "style", "nav", "footer"]):
            script.extract()

        # -------------------------------
        # EXTRACT INTERNAL LINKS
        # -------------------------------
        links = soup.find_all("a")

        for link in links:

            href = link.get("href")

            if href:

                # Convert relative URLs to full URLs
                full_url = urljoin(base_url, href)

                # Keep only internal FastAPI links
                if (
                    "fastapi.tiangolo.com" in full_url
                    and full_url not in visited
                ):

                    to_visit.append(full_url)

        # Remove duplicate URLs
        to_visit = list(set(to_visit))

        # -------------------------------
        # EXTRACT CLEAN TEXT
        # -------------------------------
        page_text = soup.get_text(separator="\n")

        # Split into lines
        lines = page_text.splitlines()

        cleaned_lines = []

        for line in lines:

            # Remove extra spaces
            line = line.strip()

            # Keep meaningful lines only
            if len(line) > 30:
                cleaned_lines.append(line)

        # Combine cleaned text
        page_text = "\n".join(cleaned_lines)

        # -------------------------------
        # PRINT SAMPLE
        # -------------------------------
        print("\nPAGE TEXT SAMPLE:\n")
        print(page_text[:500])

        # -------------------------------
        # STORE DOCUMENT
        # -------------------------------
        documents.append({
            "url": current_url,
            "content": page_text
        })

    except Exception as e:
        print("Error:", e)

# -------------------------------
# SAVE DOCUMENTS TO JSON
# -------------------------------
with open("documents.json", "w", encoding="utf-8") as f:

    json.dump(
        documents,
        f,
        indent=2,
        ensure_ascii=False
    )

# -------------------------------
# FINAL OUTPUT
# -------------------------------
print("\nTOTAL DOCUMENTS SAVED:")
print(len(documents))

print("\nDocuments saved successfully!")