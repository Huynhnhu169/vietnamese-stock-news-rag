"""VnExpress crawler for stock-market news articles.

The crawler reads URLs from data/sample_urls.txt and writes local JSONL output to
ignored folders such as data/raw/. Full crawled article text should not be
committed to GitHub.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import time
from typing import Iterable

import requests
from bs4 import BeautifulSoup

from .utils import ensure_dir, load_config, read_lines, resolve_path, write_jsonl


def fetch_html(url: str, timeout: int = 20, user_agent: str | None = None) -> str:
    headers = {"User-Agent": user_agent or "Mozilla/5.0 (compatible; VietnameseStockNewsRAG/0.1)"}
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.text


def parse_vnexpress_article(html: str, url: str) -> dict[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title_tag = soup.find("h1", class_="title-detail")
    description_tag = soup.find("p", class_="description")
    content_tag = soup.find("article", class_="fck_detail")
    paragraphs = content_tag.find_all("p") if content_tag else []
    content = "\n".join(p.get_text(" ", strip=True) for p in paragraphs)
    return {
        "url": url,
        "title": title_tag.get_text(" ", strip=True) if title_tag else "",
        "description": description_tag.get_text(" ", strip=True) if description_tag else "",
        "content": content,
        "crawled_at": datetime.now(timezone.utc).isoformat(),
    }


def crawl_urls(urls: Iterable[str], delay_seconds: float = 1.0, timeout: int = 20) -> list[dict[str, str]]:
    articles = []
    for url in urls:
        try:
            html = fetch_html(url, timeout=timeout)
            article = parse_vnexpress_article(html, url)
            if article["content"]:
                articles.append(article)
        except Exception as exc:  # keep crawling other URLs in a reproducible batch
            articles.append({"url": url, "error": str(exc), "crawled_at": datetime.now(timezone.utc).isoformat()})
        time.sleep(delay_seconds)
    return articles


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl VnExpress stock news URLs into ignored local JSONL files.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--urls", default=None, help="Optional URL list file. Defaults to config paths.sample_urls.")
    args = parser.parse_args()

    config = load_config(args.config)
    root = config["_project_root"]
    paths = config.get("paths", {})
    crawler_cfg = config.get("crawler", {})
    urls_path = resolve_path(args.urls or paths.get("sample_urls", "data/sample_urls.txt"), root)
    raw_dir = ensure_dir(resolve_path(paths.get("raw_dir", "data/raw"), root))
    output_path = raw_dir / "articles.jsonl"

    urls = read_lines(urls_path)
    articles = crawl_urls(
        urls,
        delay_seconds=float(crawler_cfg.get("delay_seconds", 1.0)),
        timeout=int(crawler_cfg.get("timeout", 20)),
    )
    write_jsonl(output_path, articles)
    print(f"Saved {len(articles)} crawled records to {output_path}")


if __name__ == "__main__":
    main()
