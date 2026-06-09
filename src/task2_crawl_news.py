"""Task 2 - Crawl real news articles and store JSON with metadata."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from html import unescape
from pathlib import Path

import requests
from urllib3.exceptions import InsecureRequestWarning

requests.packages.urllib3.disable_warnings(category=InsecureRequestWarning)

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "news"

ARTICLE_URLS = [
	"https://arxiv.org/html/2505.06633v1",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; Day08RAG/1.0)",
}


def setup_directory():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for old_file in DATA_DIR.glob("article_*.json"):
        old_file.unlink()


def _strip_tags(html: str) -> str:
    html = re.sub(r"<script[\s\S]*?</script>", " ", html, flags=re.IGNORECASE)
    html = re.sub(r"<style[\s\S]*?</style>", " ", html, flags=re.IGNORECASE)
    html = re.sub(r"<br\s*/?>", "\n", html, flags=re.IGNORECASE)
    html = re.sub(r"</p\s*>", "\n\n", html, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", html)
    text = unescape(text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _extract_title(html: str, fallback: str) -> str:
    patterns = [
        r"<h1[^>]*>([\s\S]*?)</h1>",
        r"<meta[^>]+property=[\"']og:title[\"'][^>]+content=[\"']([^\"']+)",
        r"<title[^>]*>([\s\S]*?)</title>",
    ]
    for pattern in patterns:
        match = re.search(pattern, html, flags=re.IGNORECASE)
        if match:
            return _strip_tags(match.group(1)).strip()
    return fallback


def _extract_article_text(html: str) -> str:
    candidates = []
    for pattern in [
        r"<article[^>]*>([\s\S]*?)</article>",
        r"<div[^>]+class=[\"'][^\"']*(?:article|detail|content|maincontent|fck_detail)[^\"']*[\"'][^>]*>([\s\S]*?)</div>",
    ]:
        candidates.extend(re.findall(pattern, html, flags=re.IGNORECASE))

    raw = max(candidates, key=len) if candidates else html
    text = _strip_tags(raw)
    if len(text) < 500:
        text = _strip_tags(html)
    if len(text) < 500:
        raise RuntimeError("Article text is too short after extraction")
    return text


async def crawl_article(url: str) -> dict:
    response = requests.get(url, headers=HEADERS, timeout=30, verify=False)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or response.encoding
    html = response.text
    title = _extract_title(html, url)
    content = _extract_article_text(html)
    return {
        "url": url,
        "title": title,
        "date_crawled": datetime.now().isoformat(),
        "content_markdown": f"# {title}\n\n{content}",
    }


async def crawl_all():
    setup_directory()
    saved = []
    for i, url in enumerate(ARTICLE_URLS, 1):
        print(f"[{i}/{len(ARTICLE_URLS)}] Crawling: {url}")
        try:
            article = await crawl_article(url)
        except Exception as exc:
            print(f"Skip failed URL: {url} ({exc})")
            continue
        filepath = DATA_DIR / f"article_{i:02d}.json"
        filepath.write_text(json.dumps(article, ensure_ascii=False, indent=2), encoding="utf-8")
        saved.append(filepath)
        print(f"Saved: {filepath}")
    return saved


if __name__ == "__main__":
    asyncio.run(crawl_all())
