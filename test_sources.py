import requests
urls = [
    "https://www.gutenberg.org/cache/epub/24264/pg24264.txt",
    "https://www.gutenberg.org/cache/epub/23962/pg23962.txt",
]
for url in urls:
    try:
        r = requests.get(url, timeout=15)
        print(f"OK: {len(r.text):,} chars, code {r.status_code}")
    except Exception as e:
        print(f"FAIL: {type(e).__name__}: {e}")
