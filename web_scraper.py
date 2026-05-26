import requests
from bs4 import BeautifulSoup

url = "https://fastapi.tiangolo.com/"

response = requests.get(url)

# Parse HTML
soup = BeautifulSoup(response.text, "html.parser")

print(soup.title.text)
paragraphs = soup.find_all("p")

for p in paragraphs[:10]:
    print(p.get_text())
    print()