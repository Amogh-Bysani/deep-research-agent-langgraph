"""
Fetch the pages a report cites

Reports can come from anywhere, so their URLs are untrusted: only public http(s)
addresses are fetched, every redirect is checked, and size and time are capped.
"""

import ipaddress
import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from .origins import Page, normalize_url
from .report import ReportSource

MAX_BYTES = 5_000_000
MAX_REDIRECTS = 5
TIMEOUT_SECONDS = 20
USER_AGENT = "Mozilla/5.0 (compatible; research-audit/0.2; citation checker)"


class PageError(Exception):
    """A page could not be read; the message says why in plain words."""


def check_public_url(url: str) -> None:
    # refuse addresses that point inside the machine or local network
    try:
        parts = urlsplit(url)
    except ValueError:
        raise PageError("not a web address") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise PageError("not a web address")

    host = parts.hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise PageError("points to a private address")

    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            port = parts.port or (443 if parts.scheme == "https" else 80)
            found = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        except (OSError, ValueError):
            if _uses_proxy(parts.scheme):
                return  # the proxy resolves names for us
            raise PageError("address not found") from None
        addresses = [ipaddress.ip_address(info[4][0].split("%")[0]) for info in found]

    if not all(address.is_global for address in addresses):
        raise PageError("points to a private address")


def _uses_proxy(scheme: str) -> bool:
    names = (f"{scheme}_proxy", "all_proxy")
    return any(os.getenv(n) or os.getenv(n.upper()) for n in names)


def _download(url: str, client: httpx.Client) -> tuple[str, bytes, str, str | None]:
    # returns the final address, the body, its content type and its text encoding
    for _ in range(MAX_REDIRECTS + 1):
        check_public_url(url)
        with client.stream("GET", url) as response:
            if response.is_redirect:
                url = next(iter(_absolute(url, [response.headers.get("location", "")])), "")
                continue
            if response.status_code >= 400:
                raise PageError(f"the site answered with error {response.status_code}")

            kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if kind and kind not in ("text/html", "application/xhtml+xml", "text/plain"):
                raise PageError(f"not a web page ({kind})")

            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > MAX_BYTES:
                    raise PageError("page is too large")
            return url, bytes(body), kind, response.charset_encoding
    raise PageError("too many redirects")


def _absolute(base: str, hrefs: list[str]) -> list[str]:
    # full web addresses for a page's links, skipping malformed ones
    found = []
    for href in hrefs:
        try:
            link = urljoin(base, href)
        except ValueError:
            continue
        if link.startswith("http"):
            found.append(link)
    return found


def read_html(html: bytes | str, url: str) -> dict:
    # article text and metadata, without menus, ads and footers
    import trafilatura
    from lxml import html as lxml_html

    document = trafilatura.bare_extraction(html, url=url, with_metadata=True)
    if document is None or not (document.text or "").strip():
        raise PageError("no readable text (it may need a browser or a login)")

    tree = trafilatura.load_html(html)
    links, canonical = [], None
    if isinstance(tree, lxml_html.HtmlElement):
        links = _absolute(url, tree.xpath("//a/@href"))
        canonical = next(iter(_absolute(url, tree.xpath("//link[@rel='canonical']/@href"))), None)

    return {
        "title": document.title or "",
        "text": document.text,
        "published": document.date,
        "canonical": canonical,
        "links": sorted(set(links)),
    }


def fetch_page(source: ReportSource, client: httpx.Client) -> Page:
    try:
        final_url, body, kind, encoding = _download(source.url, client)
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        raise PageError(f"could not connect ({type(error).__name__})") from error

    if kind == "text/plain":
        text = body.decode("utf-8", errors="replace")
        if not text.strip():
            raise PageError("the page is empty")
        return Page(source.number, source.url, source.title, text)

    html = body
    if encoding:
        try:
            html = body.decode(encoding, errors="replace")
        except LookupError:
            pass  # unknown charset name; let the parser guess

    details = read_html(html, final_url)
    details["title"] = details["title"] or source.title
    return Page(number=source.number, url=source.url, **details)


def load_pages(
    sources: list[ReportSource],
    cache_path: str | None = None,
    client: httpx.Client | None = None,
) -> tuple[list[Page], dict[int, str]]:
    """
    Read every source; returns the pages plus {number: reason} for the unreadable ones

    With cache_path, pages saved there are reused and new ones are added to it, so an
    audit can be repeated later against exactly the same text.
    """
    cache: dict[str, dict] = {}
    if cache_path and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))

    pages: list[Page] = []
    failures: dict[int, str] = {}
    missing = []
    for source in sources:
        if saved := cache.get(normalize_url(source.url)):
            pages.append(Page(**{**saved, "number": source.number, "url": source.url}))
        else:
            missing.append(source)

    if missing:
        own_client = client or httpx.Client(
            timeout=TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT}, follow_redirects=False,
        )

        def attempt(source: ReportSource) -> Page | str:
            try:
                return fetch_page(source, own_client)
            except PageError as error:
                return str(error)

        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(attempt, missing))
        finally:
            if client is None:
                own_client.close()

        for source, result in zip(missing, results):
            if isinstance(result, Page):
                pages.append(result)
                saved = asdict(result)
                del saved["number"]
                cache[normalize_url(source.url)] = saved
            else:
                failures[source.number] = result

        if cache_path and len(failures) < len(missing):
            Path(cache_path).write_text(
                json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

    return sorted(pages, key=lambda p: p.number), failures
