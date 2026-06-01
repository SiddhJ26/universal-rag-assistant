import json
import requests

from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

from collections import deque


# -----------------------------------
# EXTRACT CLEAN TEXT
# -----------------------------------

def extract_text(url):

    try:

        headers = {
            "User-Agent":
            "Mozilla/5.0"
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=10
        )

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        # -----------------------------------
        # REMOVE NOISY TAGS
        # -----------------------------------

        for tag in soup([

            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "noscript",
            "svg",
            "img",
            "button",
            "form"

        ]):

            tag.decompose()

        # -----------------------------------
        # PRESERVE HTML STRUCTURE
        # -----------------------------------

        text = soup.get_text(
            separator="\n"
        )

        # -----------------------------------
        # CLEAN TEXT
        # -----------------------------------

        lines = text.splitlines()

        cleaned_lines = []

        for line in lines:

            line = line.strip()

            if not line or len(line) < 3:
                continue

            cleaned_lines.append(line)

        cleaned_text = "\n\n".join(cleaned_lines)

        return cleaned_text

    except Exception as e:

        print(f"Failed to crawl {url}")

        print(e)

        return ""


# -----------------------------------
# EXTRACT INTERNAL LINKS
# -----------------------------------

def extract_links(base_url, soup):

    links = set()

    parsed_base = urlparse(
        base_url
    ).netloc

    for a_tag in soup.find_all(
        "a",
        href=True
    ):

        href = a_tag["href"]

        full_url = urljoin(
            base_url,
            href
        )

        parsed = urlparse(
            full_url
        )

        # -----------------------------------
        # INTERNAL LINKS ONLY
        # -----------------------------------

        if parsed.netloc == parsed_base:

            # Remove URL fragments

            clean_url = (
                parsed.scheme
                + "://"
                + parsed.netloc
                + parsed.path
            )

            links.add(clean_url)

    return links


# -----------------------------------
# BFS RECURSIVE CRAWLER
# -----------------------------------

def crawl_website(
    start_url,
    max_pages=60
):

    visited = set()

    queue = deque([start_url])

    documents = []

    while queue and len(visited) < max_pages:

        url = queue.popleft()

        if url in visited:

            continue

        print(f"\nCrawling: {url}")

        visited.add(url)

        try:

            headers = {
                "User-Agent":
                "Mozilla/5.0"
            }

            response = requests.get(
                url,
                headers=headers,
                timeout=10
            )

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            # -----------------------------------
            # EXTRACT CLEAN TEXT
            # -----------------------------------

            text = extract_text(url)

            if len(text) > 200:

                documents.append({

                    "url": url,

                    "content": text

                })

            # -----------------------------------
            # EXTRACT INTERNAL LINKS
            # -----------------------------------

            links = extract_links(
                url,
                soup
            )

            # -----------------------------------
            # PRIORITY CRAWLING
            # -----------------------------------

            priority_links = []

            normal_links = []

            for link in links:

                if link in visited:

                    continue

                lower_link = link.lower()

                # Prioritize important AI docs

                if any(keyword in lower_link for keyword in [

                    "langgraph",
                    "agent",
                    "memory",
                    "retrieval",
                    "tool",
                    "overview"

                ]):

                    priority_links.append(link)

                else:

                    normal_links.append(link)

            # Add priority links first

            for link in priority_links:

                queue.appendleft(link)

            for link in normal_links:

                queue.append(link)

        except Exception as e:

            print(f"Error: {e}")

    return documents


# -----------------------------------
# MAIN
# -----------------------------------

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